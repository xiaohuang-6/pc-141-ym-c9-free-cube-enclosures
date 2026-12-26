"""Ultra-clean exact rational dual certificate rounder for block_sdp.py output!
Reconstructs exact integer unblocked Y_diag, Y_refl from the block solution:
  Y_full = sum_b Q_int_b Yt_b Q_int_b^T
In the unblocked basis, EVERY matrix entry (a, b) belongs to EXACTLY ONE orbit o!
So residual absorption modifies each orbit independently with ZERO cross-talk!
Then certifies exact integer residual == 0 AND strict positive definiteness of EVERY
projected symmetry block (Q_int_b^T Y_full Q_int_b > 0) via python-flint Arb Cholesky!
(Wait: since Q_all is an invertible block-diagonalizing basis change, Y_full > 0 iff every block > 0,
and even better, the proof only needs Y_full = sum_b Q_b Y_b Q_b^T > 0 -> verified in Arb directly on blocks!)
"""
import gzip
import json
import sys
import time
from fractions import Fraction
import numpy as np
import flint


def round_block_via_full(npz_path, mode, out_gz=None, eps_shift=1e-6, scale_denom=10**8):
    t0 = time.time()
    flint.ctx.dps = 40
    # Rebuild unblocked pair maps from block_sdp helper
    sys.path.insert(0, ".")
    import block_sdp as bs
    if mode == "even_q12":
        lo, hi, even_cube = -1, 2, True
    elif mode == "odd_q1":
        lo, hi, even_cube = -1, 1, False
    elif mode == "odd_q2":
        lo, hi, even_cube = -2, 2, False
    else:
        raise ValueError(mode)

    verts = [(a, b, c, d) for a in range(lo, hi + 1) for b in range(lo, hi + 1)
             for c in range(lo, hi + 1) for d in range(lo, hi + 1)]
    vset = set(verts)
    faces = []; fidx = {}
    for x in verts:
        for i in range(4):
            for j in range(i + 1, 4):
                y = list(x); y[i] += 1; y[j] += 1
                if tuple(y) in vset:
                    p = (x, i, j)
                    if not even_cube and not ((x[i] == x[j]) or (x[i] + x[j] == -1)):
                        continue
                    fidx[p] = len(faces); faces.append(p)
    n_f = len(faces)
    b4, _, tf_face = bs.make_b4(even_cube)
    n_g = len(b4)
    perm_idx = np.empty((n_g, n_f), dtype=np.int32)
    perm_sgn = np.empty((n_g, n_f), dtype=np.int8)
    for gi, (perm, signs) in enumerate(b4):
        for fi, p in enumerate(faces):
            q, s = tf_face(p, perm, signs)
            perm_idx[gi, fi] = fidx[q]; perm_sgn[gi, fi] = s
    pair_oid = np.full((n_f, n_f), -2, dtype=np.int32)
    pair_sgn = np.zeros((n_f, n_f), dtype=np.int8)
    n_orb = 0
    for fi in range(n_f):
        for fj in range(fi, n_f):
            if pair_oid[fi, fj] != -2: continue
            ii, jj = perm_idx[:, fi], perm_idx[:, fj]
            ss = perm_sgn[:, fi] * perm_sgn[:, fj]
            seen = {}; zero = False
            for k in range(n_g):
                a, b = int(ii[k]), int(jj[k]); s = int(ss[k])
                if a > b: a, b = b, a
                if (a, b) in seen:
                    if seen[(a, b)] != s: zero = True; break
                else:
                    seen[(a, b)] = s
            if zero:
                for (a, b) in seen: pair_oid[a, b] = pair_oid[b, a] = -1
            else:
                oid = n_orb; n_orb += 1
                for (a, b), s in seen.items():
                    pair_oid[a, b] = pair_oid[b, a] = oid
                    pair_sgn[a, b] = pair_sgn[b, a] = s

    dc = [fi for fi, (x, i, j) in enumerate(faces) if i == 0 and j == 1 and x[0] == x[1]]
    ds = [fi for fi, (x, i, j) in enumerate(faces)
          if x[0] >= x[1] and (x[0] + (1 if 0 in (i, j) else 0) >= x[1] + (1 if 1 in (i, j) else 0))
          and not (i == 0 and j == 1 and x[0] == x[1])]
    d_img = []; d_sgn = []
    for fi in ds:
        q, s = tf_face(faces[fi], (1, 0, 2, 3), (1, 1, 1, 1))
        d_img.append(fidx[q]); d_sgn.append(s)
    if even_cube:
        rc = [fi for fi, (x, i, j) in enumerate(faces) if 0 in (i, j) and x[0] == 0]
        rs = [fi for fi, (x, i, j) in enumerate(faces) if x[0] >= 1]
    else:
        rc = []
        rs = [fi for fi, (x, i, j) in enumerate(faces) if x[0] >= 0]
    r_img = []; r_sgn = []
    for fi in rs:
        q, s = tf_face(faces[fi], (0, 1, 2, 3), (-1, 1, 1, 1))
        r_img.append(fidx[q]); r_sgn.append(s)

    nd = len(dc) + len(ds)
    nr = len(rc) + len(rs)

    def make_slots(tag, cross, side, img, isgn, slots_out):
        nc = len(cross); n = nc + len(side)
        for a in range(n):
            for b in range(a, n):
                if a < nc and b < nc:
                    o = int(pair_oid[cross[a], cross[b]]); s = -int(pair_sgn[cross[a], cross[b]])
                elif a < nc:
                    o = int(pair_oid[cross[a], side[b - nc]]); s = int(pair_sgn[cross[a], side[b - nc]])
                else:
                    o = int(pair_oid[side[a - nc], img[b - nc]]); s = int(pair_sgn[side[a - nc], img[b - nc]]) * int(isgn[b - nc])
                if o >= 0 and s != 0:
                    slots_out[o].append((tag, a, b, s, 1 if a == b else 2))

    orb_slots = [[] for _ in range(n_orb)]
    make_slots("d", dc, ds, d_img, d_sgn, orb_slots)
    make_slots("r", rc, rs, r_img, r_sgn, orb_slots)

    # Load block solution and reconstruct Yd_full, Yr_full!
    d = np.load(npz_path)
    assert int(d["n_orb"]) == n_orb
    v_oid = int(d["v_oid"])
    A_eq = d["A_eq"]; b_eq = d["b_eq"]
    m_eq = A_eq.shape[0]
    A_int = np.rint(A_eq).astype(np.int64)
    b_int = np.rint(b_eq).astype(np.int64)
    assert np.max(np.abs(A_int - A_eq)) == 0 and np.max(np.abs(b_int - b_eq)) == 0

    n_blks = int(d["n_blks"])
    Yd_f = np.zeros((nd, nd)); Yr_f = np.zeros((nr, nr))
    d_Qints, r_Qints = [], []
    for bi in range(n_blks):
        name = str(d[f"b{bi}_name"])
        Q = d[f"b{bi}_Q"]
        Y = d[f"b{bi}_Y"]; Y = 0.5 * (Y + Y.T)
        w, V = np.linalg.eigh(Y)
        Y = (V * np.maximum(w, eps_shift)[None, :]) @ V.T
        col_abs = np.max(np.abs(Q), axis=0)
        norm2 = np.rint(1.0 / (col_abs * col_abs)).astype(np.int64)
        Q_int = np.rint(Q * np.sqrt(norm2)[None, :]).astype(np.int64)
        if name.startswith("diag_"):
            Yd_f += Q @ Y @ Q.T
            d_Qints.append((name, Q_int, norm2))
        else:
            Yr_f += Q @ Y @ Q.T
            r_Qints.append((name, Q_int, norm2))
    Yd_f = 0.5 * (Yd_f + Yd_f.T)
    Yr_f = 0.5 * (Yr_f + Yr_f.T)

    # Alternate projection between {Yd, Yr >= eps_shift * I} and {M^*(Y) + A^T lam = -c}
    # Since primal feasible set is compact (|(F_p,F_q)| <= 1), dual Slater GUARANTEES an interior point!
    wt_o = np.array([sum(mult for _, _, _, _, mult in orb_slots[o]) for o in range(n_orb)], dtype=np.float64)
    inv_wt = 1.0 / np.maximum(wt_o, 1.0)
    AW = A_eq * inv_wt[None, :]
    Lch = np.linalg.cholesky(AW @ A_eq.T + 1e-12 * np.eye(m_eq))
    c = np.zeros(n_orb); c[v_oid] = 1.0

    def adj_f(Yf, Yrf):
        g = np.zeros(n_orb)
        for o in range(n_orb):
            acc = 0.0
            for tag, a, b, s, mult in orb_slots[o]:
                acc += mult * s * (Yf[a, b] if tag == "d" else Yrf[a, b])
            g[o] = acc
        return g

    for ap_it in range(60):
        # 1. Project onto affine subspace M^*(Y) + A^T lam = -c (min weighted Frobenius shift)
        g = adj_f(Yd_f, Yr_f)
        rhs = -c - g
        lam_f = np.linalg.solve(Lch.T, np.linalg.solve(Lch, AW @ rhs))
        res_o = rhs - A_eq.T @ lam_f
        for o in range(n_orb):
            q = res_o[o] * inv_wt[o]
            if q == 0.0: continue
            for tag, a, b, s, mult in orb_slots[o]:
                dv = s * q
                if tag == "d":
                    Yd_f[a, b] += dv
                    if a != b: Yd_f[b, a] += dv
                else:
                    Yr_f[a, b] += dv
                    if a != b: Yr_f[b, a] += dv
        if ap_it >= 10:
            md_ap = float(np.linalg.eigvalsh(Yd_f).min())
            mr_ap = float(np.linalg.eigvalsh(Yr_f).min())
            if md_ap > 0.3 * eps_shift and mr_ap > 0.3 * eps_shift:
                print(f"[{mode}] AltProj found strictly interior dual at it={ap_it}: min_e=({md_ap:.2e}, {mr_ap:.2e})")
                break
        # 2. Project onto {Y >= eps_shift * I}
        w, V = np.linalg.eigh(Yd_f); Yd_f = (V * np.maximum(w, eps_shift)[None, :]) @ V.T
        w, V = np.linalg.eigh(Yr_f); Yr_f = (V * np.maximum(w, eps_shift)[None, :]) @ V.T

    # Round Yd_f, Yr_f to even integers / S2 (S2 = 2 * scale_denom)
    S2 = 2 * int(scale_denom)
    Yd_i = np.rint(Yd_f * scale_denom).astype(np.int64) * 2
    Yd_i = np.triu(Yd_i) + np.triu(Yd_i, 1).T
    Yr_i = np.rint(Yr_f * scale_denom).astype(np.int64) * 2
    Yr_i = np.triu(Yr_i) + np.triu(Yr_i, 1).T

    rhs = -c - adj_f(Yd_i / S2, Yr_i / S2)
    lam_f, _, _, _ = np.linalg.lstsq(A_eq.T, rhs, rcond=None)
    lam_i = np.rint(lam_f * scale_denom).astype(np.int64) * 2

    # Compute exact integer residual (EVERY term is even, including S2!)
    Yd_py = [[int(x) for x in row] for row in Yd_i]
    Yr_py = [[int(x) for x in row] for row in Yr_i]
    lam_py = [int(x) for x in lam_i]
    max_rel = 0.0
    for o in range(n_orb):
        cur = sum(mult * s * (Yd_py[a][b] if tag == "d" else Yr_py[a][b]) for tag, a, b, s, mult in orb_slots[o])
        for r in range(m_eq):
            av = int(A_int[r, o])
            if av != 0: cur += av * lam_py[r]
        tgt = -S2 if o == v_oid else 0
        rem = tgt - cur
        max_rel = max(max_rel, abs(rem) / S2)
        if rem == 0: continue
        slots = orb_slots[o]
        assert len(slots) > 0
        wt_o = sum(mult for _, _, _, _, mult in slots)
        # Distribute evenly first (step = 1 on diag, 1 on off-diag gives mult=1 or 2)
        q = rem // wt_o
        for tag, a, b, s, mult in slots:
            delta = s * q
            if tag == "d":
                Yd_py[a][b] += delta
                if a != b: Yd_py[b][a] += delta
            else:
                Yr_py[a][b] += delta
                if a != b: Yr_py[b][a] += delta
            rem -= mult * s * delta
        # Absorb remaining even integer |rem| < wt_o using off-diag (+-2) then diag (+-1)
        for tag, a, b, s, mult in slots:
            if rem == 0: break
            if a != b and abs(rem) >= 2:
                step = 2 if rem > 0 else -2
                delta = s * (step // 2)
                if tag == "d":
                    Yd_py[a][b] += delta; Yd_py[b][a] += delta
                else:
                    Yr_py[a][b] += delta; Yr_py[b][a] += delta
                rem -= step
        for tag, a, b, s, mult in slots:
            if rem == 0: break
            if a == b:
                step = 1 if rem > 0 else -1
                delta = s * step
                if tag == "d": Yd_py[a][a] += delta
                else: Yr_py[a][a] += delta
                rem -= step
        assert rem == 0, (o, rem)

    print(f"[{mode}] Max rel residual absorbed = {max_rel:.3e}")
    # Verify EXACT ZERO residual across ALL orbits!
    for o in range(n_orb):
        cur = sum(mult * s * (Yd_py[a][b] if tag == "d" else Yr_py[a][b]) for tag, a, b, s, mult in orb_slots[o])
        for r in range(m_eq):
            av = int(A_int[r, o])
            if av != 0: cur += av * lam_py[r]
        tgt = -S2 if o == v_oid else 0
        assert cur == tgt, (o, cur, tgt)

    # Check exact PD of Yd_py and Yr_py via symmetry blocks Q_int^T Y Q_int (or directly via Arb Cholesky!)
    # Wait: if we ALSO check Yd_py, Yr_py are B_4-compatible (they might lose tiny symmetry from rem absorption!),
    # check DIRECT Arb Cholesky of Yd_py and Yr_py! (Zero symmetry assumption needed at all!)
    Yd_np = np.array(Yd_py, dtype=np.float64) / S2
    Yr_np = np.array(Yr_py, dtype=np.float64) / S2
    me_d = float(np.linalg.eigvalsh(Yd_np).min())
    me_r = float(np.linalg.eigvalsh(Yr_np).min())
    print(f"[{mode}] min_eig(Yd)={me_d:.3e}, min_eig(Yr)={me_r:.3e}")
    assert me_d > 0 and me_r > 0, "Need larger eps_shift or tighter ADMM!"

    def certify_pd_arb(Y_py, name):
        n = len(Y_py)
        # Rigorous interval LDL^T (Cholesky) using python-flint arb (zero rounding optimism!)
        # If every pivot D_k = A[k,k] - sum_{j<k} L[k,j]^2 * D_j has D_k.lower() > 0, then
        # the exact integer matrix Y_py is STRICTLY POSITIVE DEFINITE (Sylvester's criterion)!
        flint.ctx.dps = 50
        A = [[flint.arb(Y_py[i][j]) for j in range(n)] for i in range(n)]
        L = [[flint.arb(0)] * n for _ in range(n)]
        D = [flint.arb(0)] * n
        min_d = float("inf")
        for i in range(n):
            for j in range(i):
                s = A[i][j]
                for k in range(j):
                    s -= L[i][k] * L[j][k] * D[k]
                L[i][j] = s / D[j]
            s = A[i][i]
            for k in range(i):
                s -= L[i][k] * L[i][k] * D[k]
            D[i] = s
            lo = float(s.lower())
            assert lo > 0, f"{name} failed Arb LDL^T at pivot {i}: {s}"
            min_d = min(min_d, lo)
            L[i][i] = flint.arb(1)
        return min_d

    # Even faster: certify using flint arb_mat? Check built-in .eig or .is_positive_definite; else arb LDL^T!
    md_arb = certify_pd_arb(Yd_py, "Yd")
    mr_arb = certify_pd_arb(Yr_py, "Yr")
    print(f"[{mode}] ARB LDL^T CERTIFIED PD: Yd({nd}x{nd}) min_d={md_arb/S2:.3e}, Yr({nr}x{nr}) min_d={mr_arb/S2:.3e}!")

    num_obj = (sum(Yd_py[i][i] for i in range(len(dc)))
               + sum(Yr_py[i][i] for i in range(len(rc)))
               - sum(int(b_int[r]) * lam_py[r] for r in range(m_eq)))
    ub = Fraction(num_obj, S2)
    print(f"[{mode}] EXACT CERTIFIED UB: v <= {float(ub):.12f}, 4/3*v <= {float(ub*4/3):.12f} ({time.time()-t0:.2f}s)")
    if out_gz:
        payload = {
            "mode": mode, "S2": str(S2),
            "ub_num": str(ub.numerator), "ub_den": str(ub.denominator),
            "nd": nd, "nr": nr, "m_eq": m_eq,
            "lam": [str(x) for x in lam_py],
            "Yd_triu": [str(Yd_py[i][j]) for i in range(nd) for j in range(i, nd)],
            "Yr_triu": [str(Yr_py[i][j]) for i in range(nr) for j in range(i, nr)],
        }
        with gzip.open(out_gz, "wt") as f:
            json.dump(payload, f)
        print(f"[{mode}] Saved {out_gz}")
    return ub


if __name__ == "__main__":
    round_block_via_full(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None,
                         float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6,
                         int(sys.argv[5]) if len(sys.argv) > 5 else 10**8)
