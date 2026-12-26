"""Exact integer symmetry block-diagonalized builder & fast ADMM SDP solver for:
  - even_q12: [-1, 2]^4 on even free cubes [-L, L+1]^4 (all L >= 1), 100% reflection-covered!
  - odd_q1:   [-1, 1]^4 on odd  free cubes [-L, L]^4   (all L >= 1), 100% reflection-covered!
  - odd_q2:   [-2, 2]^4 covered faces on odd free cubes [-L, L]^4 (all L >= 2)!

Uses exact Z_2^3 (+ tau_23 on equal-sign sectors) orthogonal symmetry basis with entries in {-1, 0, +1},
reducing 504x504 M_bond -> tiny blocks (~30x30 to ~60x60) and 474x474 M_diag -> tiny blocks (~30x30 to ~60x60)!
All matrices remain 100% exact integers (zero irrational entries)!
Also solves the dual SDP to high accuracy (with block-diagonal eigh!) and exports exact data for rounding.
"""
import sys
import time
from collections import defaultdict
from itertools import permutations, product
import numpy as np
from scipy.linalg import qr


def make_b4(even_cube: bool):
    b4 = [(perm, signs) for perm in permutations(range(4)) for signs in product((-1, 1), repeat=4)]

    def tf_edge(e, perm, signs):
        x, i = e
        C = ([2 * x[m] + (1 if m == i else 0) for m in range(4)] if not even_cube
             else [2 * x[m] if m == i else 2 * x[m] - 1 for m in range(4)])
        C2 = [signs[m] * C[perm[m]] for m in range(4)]
        inv = [0] * 4
        for m in range(4):
            inv[perm[m]] = m
        mi = inv[i]
        s = signs[mi]
        x2 = (tuple((C2[m] - 1) // 2 if m == mi else C2[m] // 2 for m in range(4)) if not even_cube
              else tuple(C2[m] // 2 if m == mi else (C2[m] + 1) // 2 for m in range(4)))
        return (x2, mi), s

    def tf_face(p, perm, signs):
        x, i, j = p
        C = ([2 * x[m] + (1 if m in (i, j) else 0) for m in range(4)] if not even_cube
             else [2 * x[m] if m in (i, j) else 2 * x[m] - 1 for m in range(4)])
        C2 = [signs[m] * C[perm[m]] for m in range(4)]
        inv = [0] * 4
        for m in range(4):
            inv[perm[m]] = m
        mi, mj = inv[i], inv[j]
        s = signs[mi] * signs[mj]
        if mi > mj:
            mi, mj = mj, mi
            s = -s
        x2 = (tuple((C2[m] - 1) // 2 if m in (mi, mj) else C2[m] // 2 for m in range(4)) if not even_cube
              else tuple(C2[m] // 2 if m in (mi, mj) else (C2[m] + 1) // 2 for m in range(4)))
        return (x2, mi, mj), s

    return b4, tf_edge, tf_face


def build_block_basis(n_dim, idx_to_face, cross_count, group_gens, tf_face, fidx, face_to_local):
    """Build exact orthogonal block-diagonalization basis for a Gram matrix using a finite abelian
    group of commuting involutions (plus optional extra swap commuting on equal-sign sectors).
    group_gens: list of (perm, signs) that commute, square to I, preserve crossing/side sets,
                and commute with the reflection theta!
    Returns list of blocks: each block is a list of basis vectors, each vector a dict {local_idx: +1/-1}.
    Note: vectors within a block are mutually orthogonal, and all vectors across blocks span R^{n_dim}
          with squared norms |orbit| (we track norm2 = len(vec) so Q^T M Q / diag is exact, or normalize
          by dividing row/col by sqrt(norm2) in float and keeping exact integer Q in rational!).
    """
    # Generate full group elements via BFS from group_gens
    # Represent group element as (perm, signs) acting on (face_local_idx) -> (local_idx, sign)
    def act_list(perm, signs):
        arr_i = [0] * n_dim
        arr_s = [0] * n_dim
        for li in range(n_dim):
            p = idx_to_face[li]
            q, s = tf_face(p, perm, signs)
            arr_i[li] = face_to_local[fidx[q]]
            arr_s[li] = s
        return arr_i, arr_s

    k = len(group_gens)
    # Build actions of the k commuting involutions
    gens_act = [act_list(perm, signs) for perm, signs in group_gens]
    # Verify involutions & commutation
    for gi, (ai, asi) in enumerate(gens_act):
        for li in range(n_dim):
            assert ai[ai[li]] == li and asi[ai[li]] * asi[li] == 1, f"Gen {gi} not involution at {li}"
        for gj in range(gi + 1, k):
            aj, asj = gens_act[gj]
            for li in range(n_dim):
                assert ai[aj[li]] == aj[ai[li]] and asi[aj[li]] * asj[li] == asj[ai[li]] * asi[li], (gi, gj, li)

    # Enumerate all 2^k character blocks
    blocks = []
    seen_total = 0
    for chi in product((1, -1), repeat=k):
        # Project standard basis vectors e_li onto chi-eigenspace: v = sum_{g in G} chi(g) g(e_li)
        vecs = []
        used = set()
        for li in range(n_dim):
            if li in used:
                continue
            acc = defaultdict(int)
            # Iterate all 2^k group elements
            orb_indices = set()
            for mask in range(1 << k):
                cur_i, cur_s = li, 1
                ch = 1
                for b in range(k):
                    if (mask >> b) & 1:
                        ai, asi = gens_act[b]
                        cur_s *= asi[cur_i]
                        cur_i = ai[cur_i]
                        ch *= chi[b]
                acc[cur_i] += ch * cur_s
                orb_indices.add(cur_i)
            used |= orb_indices
            d = {m: v for m, v in acc.items() if v != 0}
            if d:
                # Divide by gcd (which equals stabilizer size) so entries are +-1
                g = 0
                for v in d.values():
                    g = np.gcd(g, abs(v))
                d = {m: v // g for m, v in d.items()}
                # Canonical sign
                first_k = min(d.keys())
                if d[first_k] < 0:
                    d = {m: -v for m, v in d.items()}
                vecs.append(d)
        if vecs:
            blocks.append((chi, vecs))
            seen_total += len(vecs)
    assert seen_total == n_dim, (seen_total, n_dim)
    return blocks


def solve_block_sdp(mode="even_q12", max_it=1500, out_npz=None):
    t0 = time.time()
    if mode == "even_q12":
        lo, hi, even_cube, cov_only = -1, 2, True, True
    elif mode == "odd_q1":
        lo, hi, even_cube, cov_only = -1, 1, False, True
    elif mode == "odd_q2":
        lo, hi, even_cube, cov_only = -2, 2, False, True
    else:
        raise ValueError(mode)

    verts = [(a, b, c, d) for a in range(lo, hi + 1)
             for b in range(lo, hi + 1)
             for c in range(lo, hi + 1)
             for d in range(lo, hi + 1)]
    vset = set(verts)
    faces = []
    fidx = {}
    for x in verts:
        for i in range(4):
            for j in range(i + 1, 4):
                y = list(x); y[i] += 1; y[j] += 1
                if tuple(y) in vset:
                    p = (x, i, j)
                    if not even_cube and cov_only:
                        if not ((x[i] == x[j]) or (x[i] + x[j] == -1)):
                            continue
                    fidx[p] = len(faces)
                    faces.append(p)
    n_f = len(faces)
    b4, tf_edge, tf_face = make_b4(even_cube)
    n_g = len(b4)
    p0 = ((0, 0, 0, 0), 0, 1)

    perm_idx = np.empty((n_g, n_f), dtype=np.int32)
    perm_sgn = np.empty((n_g, n_f), dtype=np.int8)
    for gi, (perm, signs) in enumerate(b4):
        for fi, p in enumerate(faces):
            q, s = tf_face(p, perm, signs)
            perm_idx[gi, fi] = fidx[q]
            perm_sgn[gi, fi] = s

    pair_oid = np.full((n_f, n_f), -2, dtype=np.int32)
    pair_sgn = np.zeros((n_f, n_f), dtype=np.int8)
    n_orb = 0
    for fi in range(n_f):
        for fj in range(fi, n_f):
            if pair_oid[fi, fj] != -2:
                continue
            ii = perm_idx[:, fi]; jj = perm_idx[:, fj]; ss = perm_sgn[:, fi] * perm_sgn[:, fj]
            seen = {}; zero = False
            for k in range(n_g):
                a, b = int(ii[k]), int(jj[k]); s = int(ss[k])
                if a > b: a, b = b, a
                if (a, b) in seen:
                    if seen[(a, b)] != s:
                        zero = True; break
                else:
                    seen[(a, b)] = s
            if zero:
                for (a, b) in seen:
                    pair_oid[a, b] = pair_oid[b, a] = -1
            else:
                oid = n_orb; n_orb += 1
                for (a, b), s in seen.items():
                    pair_oid[a, b] = pair_oid[b, a] = oid
                    pair_sgn[a, b] = pair_sgn[b, a] = s
    v_oid = int(pair_oid[fidx[p0], fidx[p0]])

    # Build linear equations (curls + interior SD edges)
    raw_eqs, raw_rhs = [], []
    curl_list = []
    for x in verts:
        for d in range(4):
            dirs = [m for m in range(4) if m != d]
            d0, d1, d2 = dirs
            items = []
            for a, b, sgn in [(d1, d2, 1), (d0, d2, -1), (d0, d1, 1)]:
                c = [m for m in dirs if m not in (a, b)][0]
                xh = list(x); xh[c] += 1
                pl, ph = (x, a, b), (tuple(xh), a, b)
                if pl not in fidx or ph not in fidx:
                    items = None; break
                items.append((fidx[ph], sgn))
                items.append((fidx[pl], -sgn))
            if items is not None:
                curl_list.append(items)
    curl_reps = []; seen_c = set()
    for cl in curl_list:
        key = min(tuple(sorted((int(perm_idx[g, fi]), int(s * perm_sgn[g, fi])) for fi, s in cl)) for g in range(n_g))
        key2 = min(tuple(sorted((fi, s) for fi, s in key)), tuple(sorted((fi, -s) for fi, s in key)))
        if key2 not in seen_c:
            seen_c.add(key2); curl_reps.append(cl)
    for cl in curl_reps:
        for fq in range(n_f):
            d = defaultdict(int)
            for fi, s in cl:
                oid = int(pair_oid[fi, fq])
                if oid >= 0: d[oid] += s * int(pair_sgn[fi, fq])
            if any(v != 0 for v in d.values()):
                raw_eqs.append(dict(d)); raw_rhs.append(0)

    sd_edges = []
    for x in verts:
        for i in range(4):
            inc = []; ok = True
            for j in range(4):
                if j == i: continue
                ii, jj = (i, j) if i < j else (j, i)
                pp = (x, ii, jj)
                xm = list(x); xm[j] -= 1
                pn = (tuple(xm), ii, jj)
                if pp not in fidx or pn not in fidx:
                    ok = False; break
                s0 = 1 if i < j else -1
                inc.append((fidx[pp], s0)); inc.append((fidx[pn], -s0))
            if ok: sd_edges.append(((x, i), inc))
    e_seen = set(); sd_reps = []
    for e, inc in sd_edges:
        ekey = min(tf_edge(e, perm, signs)[0] for perm, signs in b4)
        if ekey not in e_seen:
            e_seen.add(ekey); sd_reps.append((e, inc))
    for e, inc in sd_reps:
        inc_map = dict(inc)
        for fq in range(n_f):
            d = defaultdict(int)
            for fi, s in inc:
                oid = int(pair_oid[fi, fq])
                if oid >= 0: d[oid] += s * int(pair_sgn[fi, fq])
            rhs = inc_map.get(fq, 0)
            if rhs != 0 or any(v != 0 for v in d.values()):
                raw_eqs.append(dict(d)); raw_rhs.append(rhs)

    uniq = {}
    for row, rhs in zip(raw_eqs, raw_rhs):
        if not row: continue
        items = sorted((k, v) for k, v in row.items() if v != 0)
        g = 0
        for _, v in items: g = np.gcd(g, abs(v))
        if rhs != 0: g = np.gcd(g, abs(rhs))
        items = tuple((k, v // g) for k, v in items)
        rhs2 = rhs // g
        if items[0][1] < 0:
            items = tuple((k, -v) for k, v in items); rhs2 = -rhs2
        uniq[(items, rhs2)] = True
    keys = list(uniq.keys())
    A_raw = np.zeros((len(keys), n_orb), dtype=np.float64)
    b_raw = np.zeros(len(keys), dtype=np.float64)
    for r, (items, rhs2) in enumerate(keys):
        for k, v in items: A_raw[r, k] = v
        b_raw[r] = rhs2
    _, Rmat, piv = qr(A_raw.T, pivoting=True)
    diag = np.abs(np.diag(Rmat))
    rank = int(np.sum(diag > 1e-8 * diag[0]))
    A_eq = A_raw[piv[:rank]]
    b_eq = b_raw[piv[:rank]]

    # Build Gram blocks AND block-diagonalize each via Z_2^3 (+ optional swap 2<->3!)
    dc = [fi for fi, (x, i, j) in enumerate(faces) if i == 0 and j == 1 and x[0] == x[1]]
    ds = [fi for fi, (x, i, j) in enumerate(faces)
          if x[0] >= x[1]
          and (x[0] + (1 if 0 in (i, j) else 0) >= x[1] + (1 if 1 in (i, j) else 0))
          and not (i == 0 and j == 1 and x[0] == x[1])]
    d_img, d_sgn = [], []
    for fi in ds:
        q, s = tf_face(faces[fi], (1, 0, 2, 3), (1, 1, 1, 1))
        d_img.append(fidx[q]); d_sgn.append(s)

    if even_cube:
        rc = [fi for fi, (x, i, j) in enumerate(faces) if 0 in (i, j) and x[0] == 0]
        rs = [fi for fi, (x, i, j) in enumerate(faces) if x[0] >= 1]
    else:
        rc = []
        rs = [fi for fi, (x, i, j) in enumerate(faces) if x[0] >= 0]
    r_img, r_sgn = [], []
    for fi in rs:
        q, s = tf_face(faces[fi], (0, 1, 2, 3), (-1, 1, 1, 1))
        r_img.append(fidx[q]); r_sgn.append(s)

    def make_gram_blocks(name, cross, side, img, isgn, gens):
        nc, ns = len(cross), len(side)
        n = nc + ns
        all_fi = cross + side
        idx_to_face = [faces[fi] for fi in all_fi]
        f2l = {fi: li for li, fi in enumerate(all_fi)}
        # Build dense raw M_k mapping (for fast orthogonal projection Q_blk^T M_k Q_blk)
        M0 = np.zeros(n, dtype=np.float64); M0[:nc] = 1.0
        orb_e = defaultdict(list)
        for a in range(n):
            for b in range(a, n):
                if a < nc and b < nc:
                    oid = int(pair_oid[cross[a], cross[b]])
                    s = -int(pair_sgn[cross[a], cross[b]])
                elif a < nc:
                    oid = int(pair_oid[cross[a], side[b - nc]])
                    s = int(pair_sgn[cross[a], side[b - nc]])
                else:
                    oid = int(pair_oid[side[a - nc], img[b - nc]])
                    s = int(pair_sgn[side[a - nc], img[b - nc]]) * int(isgn[b - nc])
                if oid >= 0 and s != 0:
                    orb_e[oid].append((a, b, s))
        raw_blks = build_block_basis(n, idx_to_face, nc, gens, tf_face, fidx, f2l)
        # Note: also apply swap 2<->3 inside any block where chi[1] == chi[2]!
        # Better: even Z_2^3 alone gives 8 blocks! Let's split chi[1]==chi[2] by tau_23!
        swap_act = [f2l[fidx[tf_face(p, (0, 1, 3, 2), (1, 1, 1, 1))[0]]] for p in idx_to_face]
        swap_sgn = [tf_face(p, (0, 1, 3, 2), (1, 1, 1, 1))[1] for p in idx_to_face]
        final_blks = []
        for chi, vecs in raw_blks:
            if chi[1] == chi[2]:
                # tau_23 preserves this block! Build dense tau on vecs
                m = len(vecs)
                Q = np.zeros((n, m))
                for c_i, d in enumerate(vecs):
                    inv_n = 1.0 / np.sqrt(len(d))
                    for r_i, v in d.items(): Q[r_i, c_i] = v * inv_n
                # Split into +1 and -1 eigenspaces of tau_23 using exact vector pairing
                v_to_idx = {frozenset(d.items()): i for i, d in enumerate(vecs)}
                vpos, vneg = [], []
                seen_v = set()
                for i, d in enumerate(vecs):
                    if i in seen_v: continue
                    # Apply tau_23 to d
                    d2 = {swap_act[r_i]: v * swap_sgn[r_i] for r_i, v in d.items()}
                    fk = min(d2.keys())
                    sgn_fl = -1 if d2[fk] < 0 else 1
                    d2c = {r_i: v * sgn_fl for r_i, v in d2.items()}
                    j = v_to_idx[frozenset(d2c.items())]
                    seen_v.add(i); seen_v.add(j)
                    if i == j:
                        if sgn_fl == 1: vpos.append(d)
                        else: vneg.append(d)
                    else:
                        # d + d2 (even) and d - d2 (odd), exact +-1 entries!
                        dp = defaultdict(int); dm = defaultdict(int)
                        for r_i, v in d.items(): dp[r_i] += v; dm[r_i] += v
                        for r_i, v in d2.items(): dp[r_i] += v; dm[r_i] -= v
                        dp = {r_i: v for r_i, v in dp.items() if v != 0}
                        dm = {r_i: v for r_i, v in dm.items() if v != 0}
                        if dp:
                            g = np.gcd.reduce([abs(x) for x in dp.values()])
                            vpos.append({r_i: v // g for r_i, v in dp.items()})
                        if dm:
                            g = np.gcd.reduce([abs(x) for x in dm.values()])
                            vneg.append({r_i: v // g for r_i, v in dm.items()})
                if vpos: final_blks.append((chi + (1,), vpos))
                if vneg: final_blks.append((chi + (-1,), vneg))
            else:
                final_blks.append((chi + (0,), vecs))

        # Project M0 and orb_e into each block as ORTHONORMAL Q^T M Q (remember exact integer Q_int = sqrt(norm2) Q)!
        blk_data = []
        tot_dim = 0
        for label, vecs in final_blks:
            m = len(vecs); tot_dim += m
            Q = np.zeros((n, m), dtype=np.float64)
            for ci, d in enumerate(vecs):
                inv_n = 1.0 / np.sqrt(sum(v * v for v in d.values()))
                for ri, v in d.items(): Q[ri, ci] = v * inv_n
            # Check orthogonality!
            assert np.max(np.abs(Q.T @ Q - np.eye(m))) < 1e-12
            # Project M0:
            B0 = (Q.T * M0[None, :]) @ Q
            # Project each nonzero orbit matrix M_o -> sparse dense? Wait: build list of (oid, B_o) only for nonzero!
            # Faster: store 3D array (m, m, ...) or sparse (oid, rows, cols, vals)
            # Even faster for matmul: accumulate M(x) directly in n x n? No, compute B_o = Q^T M_o Q once, keep nonzero entries!
            b_o = []
            # To make projection super fast, find which vecs touch each row a
            row_to_cols = [[] for _ in range(n)]
            for ci, d in enumerate(vecs):
                for ri, v in d.items():
                    row_to_cols[ri].append((ci, Q[ri, ci]))
            for oid, lst in orb_e.items():
                mat = defaultdict(float)
                for a, b, s in lst:
                    for ca, qa in row_to_cols[a]:
                        for cb, qb in row_to_cols[b]:
                            val = qa * qb * s
                            mat[(ca, cb)] += val
                            if a != b:
                                mat[(cb, ca)] += val
                # Keep upper triangle
                entries = [(r, c, v) for (r, c), v in mat.items() if r <= c and abs(v) > 1e-14]
                if entries:
                    b_o.append((oid, entries))
            blk_data.append({
                "name": f"{name}_{label}", "m": m, "B0": B0, "Q": Q,
                "oids": np.array([o for o, lst in b_o for _ in lst], dtype=np.int32),
                "rr": np.array([r for o, lst in b_o for r, c, v in lst], dtype=np.int32),
                "cc": np.array([c for o, lst in b_o for r, c, v in lst], dtype=np.int32),
                "vv": np.array([v for o, lst in b_o for r, c, v in lst], dtype=np.float64),
                "vecs": vecs,
            })
        assert tot_dim == n
        # Deduplicate blocks? Keep all for exactness (even faster to merge identical B_o? Wait sizes are tiny!)
        sizes = sorted([b["m"] for b in blk_data], reverse=True)
        print(f"  {name}: {n} -> {len(blk_data)} blocks, sizes={sizes}")
        return blk_data

    gens_diag = [
        ((1, 0, 2, 3), (-1, -1, 1, 1)),  # (x0,x1) -> (1-x1, 1-x0) (even) or (-x1, -x0) (odd)
        ((0, 1, 2, 3), (1, 1, -1, 1)),   # x2 -> 1-x2 (or -x2)
        ((0, 1, 2, 3), (1, 1, 1, -1)),   # x3 -> 1-x3 (or -x3)
    ]
    gens_refl = [
        ((0, 1, 2, 3), (1, -1, 1, 1)),   # x1 -> 1-x1 (or -x1)
        ((0, 1, 2, 3), (1, 1, -1, 1)),   # x2 -> 1-x2 (or -x2)
        ((0, 1, 2, 3), (1, 1, 1, -1)),   # x3 -> 1-x3 (or -x3)
    ]
    blks = (make_gram_blocks("diag", dc, ds, d_img, d_sgn, gens_diag)
            + make_gram_blocks("refl", rc, rs, r_img, r_sgn, gens_refl))
    print(f"[{mode}] Setup done in {time.time()-t0:.2f}s: n_orb={n_orb}, rank={rank}, v_oid={v_oid}, n_blks={len(blks)}")

    # Verify M_blk^T * M_blk orthogonality? Note sum_blk (Q^T M_o Q) satisfies <B_k(x), Y_k> = <M(x), sum Q Y_k Q^T>!
    # And the normal eq weight W[oid] = sum_blk sum_{(r,c) in oid} (1 if r==c else 2) * v^2!
    # Wait: IS M^* M diagonal in x after block-diagonalization?
    # YES! Because Q_all = blkdiag(Q_1, ..., Q_B) is ORTHOGONAL, so ||Q_all^T M(x) Q_all||_F^2 = ||M(x)||_F^2 = sum_o W_o x_o^2!!
    # EXACTLY DIAGONAL!! (Only blocks kept in blk_data form a full orthogonal basis of M_diag and M_refl!)
    wt = np.zeros(n_orb, dtype=np.float64)
    for bd in blks:
        bd["off"] = np.where(bd["rr"] == bd["cc"], 1.0, 2.0)
        bd["vo"] = bd["vv"] * bd["off"]
        wt += np.bincount(bd["oids"], weights=bd["vv"] * bd["vo"], minlength=n_orb)
    # Check diagonalization exactness: verify off-diag inner product of two random orbits?
    rng = np.random.default_rng(7)
    rx = rng.standard_normal(n_orb)
    frob_check = 0.0
    for bd in blks:
        M = np.zeros((bd["m"], bd["m"]))
        vals = rx[bd["oids"]] * bd["vv"]
        np.add.at(M, (bd["rr"], bd["cc"]), vals)
        mk = bd["rr"] != bd["cc"]
        np.add.at(M, (bd["cc"][mk], bd["rr"][mk]), vals[mk])
        frob_check += np.sum(M * M)
    assert abs(frob_check - np.sum(wt * rx * rx)) < 1e-8 * frob_check, (frob_check, np.sum(wt * rx * rx))
    print(f"[{mode}] Orthogonal Frobenius check PASSED! zero_wt={(wt==0).sum()}")

    # Also test on exact Maxwell kernel (just for sanity on even_q12 / odd_q1)!
    if mode in ("even_q12", "odd_q1"):
        Lfft = 12
        ks = 2 * np.pi * np.fft.fftfreq(Lfft)
        K0, K1, K2, K3 = np.meshgrid(ks, ks, ks, ks, indexing="ij")
        ls = sum(4 * np.sin(K / 2) ** 2 for K in (K0, K1, K2, K3)); ls[0, 0, 0, 0] = 1.0
        fk = [1.0 - np.exp(1j * K) for K in (K0, K1, K2, K3)]
        Km = {}
        for i in range(4):
            for j in range(i + 1, 4):
                for k in range(4):
                    for l in range(k + 1, 4):
                        num = np.zeros_like(ls, dtype=np.complex128)
                        for m in range(4):
                            dij = fk[j] if m == i else (-fk[i] if m == j else 0)
                            dkl = fk[l] if m == k else (-fk[k] if m == l else 0)
                            if isinstance(dij, np.ndarray) and isinstance(dkl, np.ndarray):
                                num += dij * np.conj(dkl)
                        Km[(i, j, k, l)] = np.fft.ifftn(num / ls).real
        xmax = np.zeros(n_orb)
        for fi in range(n_f):
            xi, i, j = faces[fi]
            for fj in range(fi, n_f):
                o = int(pair_oid[fi, fj])
                if o >= 0:
                    xj, k, l = faces[fj]
                    xmax[o] = float(pair_sgn[fi, fj]) * Km[(i, j, k, l)][tuple((xi[m] - xj[m]) % Lfft for m in range(4))]
        res_m = np.abs(A_eq @ xmax - b_eq)
        print(f"[{mode}] Maxwell (T_{Lfft}) ||Ax-b||_inf = {np.max(res_m):.3e}")
        if np.max(res_m) > 1e-3:
            ri = int(np.argmax(res_m))
            print(f"  worst row {ri}: lhs={A_eq[ri]@xmax:.6f}, rhs={b_eq[ri]:.6f}, nnz={np.sum(A_eq[ri]!=0)}")
            # Check both sign conventions for b_eq!
            print(f"  with -b_eq: {np.max(np.abs(A_eq @ xmax + b_eq)):.3e}")
        assert np.max(np.abs(A_eq @ xmax - b_eq)) < 1e-3
        me_list = []
        for bd in blks:
            M = bd["B0"].copy()
            vals = xmax[bd["oids"]] * bd["vv"]
            np.add.at(M, (bd["rr"], bd["cc"]), vals)
            mk = bd["rr"] != bd["cc"]
            np.add.at(M, (bd["cc"][mk], bd["rr"][mk]), vals[mk])
            me_list.append(float(np.linalg.eigvalsh(M).min()))
        print(f"[{mode}] Maxwell check: v={xmax[v_oid]:.8f}, min_eig={min(me_list):.3e}")
        assert min(me_list) > -1e-3
        x_init = xmax
    else:
        # Check exact A_eq consistency
        Ab = np.hstack([A_eq, b_eq[:, None]])
        assert np.linalg.matrix_rank(Ab) == rank
        x_init = np.zeros(n_orb)

    # Precompute Cholesky of A W^{-1} A^T
    inv_wt = 1.0 / np.maximum(wt, 1.0)
    AW = A_eq * inv_wt[None, :]
    Lchol = np.linalg.cholesky(AW @ A_eq.T + 1e-12 * np.eye(rank))

    def proj_eq(xr):
        res = A_eq @ xr - b_eq
        return xr - AW.T @ np.linalg.solve(Lchol.T, np.linalg.solve(Lchol, res))

    def fwd_blk(bd, x):
        M = bd["B0"].copy()
        vals = x[bd["oids"]] * bd["vv"]
        np.add.at(M, (bd["rr"], bd["cc"]), vals)
        mk = bd["rr"] != bd["cc"]
        np.add.at(M, (bd["cc"][mk], bd["rr"][mk]), vals[mk])
        return M

    def adj_all(Ys):
        g = np.zeros(n_orb, dtype=np.float64)
        for bd, Y in zip(blks, Ys):
            g += np.bincount(bd["oids"], weights=Y[bd["rr"], bd["cc"]] * bd["vo"], minlength=n_orb)
        return g

    def proj_psd(M):
        w, V = np.linalg.eigh(M)
        return (V * np.maximum(w, 0.0)[None, :]) @ V.T

    c = np.zeros(n_orb); c[v_oid] = 1.0
    x = proj_eq(x_init)
    rho = 2.0
    Zs = [proj_psd(fwd_blk(bd, x)) for bd in blks]
    Us = [np.zeros((bd["m"], bd["m"])) for bd in blks]
    t_admm = time.time()
    for it in range(1, max_it + 1):
        shifted = [Z - bd["B0"] - U for bd, Z, U in zip(blks, Zs, Us)]
        rhs = c / rho + adj_all(shifted)
        x = proj_eq(rhs * inv_wt)
        Ms = [fwd_blk(bd, x) for bd in blks]
        Zs_old = Zs
        Zs = [proj_psd(M + U) for M, U in zip(Ms, Us)]
        Rs = [M - Z for M, Z in zip(Ms, Zs)]
        Us = [U + R for U, R in zip(Us, Rs)]
        if it % 200 == 0 or it == 1 or it == max_it:
            pr = np.sqrt(sum(float(np.sum(R * R)) for R in Rs))
            dr = rho * np.sqrt(sum(float(np.sum((Z - Zo) ** 2)) for Z, Zo in zip(Zs, Zs_old)))
            Ys = [proj_psd(-rho * U) for U in Us]
            drhs = -c - adj_all(Ys)
            lam, _, _, _ = np.linalg.lstsq(A_eq.T, drhs, rcond=None)
            df = float(np.max(np.abs(A_eq.T @ lam - drhs)))
            dub = sum(float(np.sum(bd["B0"] * Y)) for bd, Y in zip(blks, Ys)) - float(b_eq @ lam)
            print(f"[{mode}] it={it:4d} p={x[v_oid]:.8f} d_ub={dub:.8f} (4/3={4*dub/3:.8f}) pr={pr:.2e} dr={dr:.2e} df={df:.2e} rho={rho:.2f} t={time.time()-t_admm:.1f}s")
            if pr > 10 * dr and rho < 100:
                rho *= 1.5; Us = [U / 1.5 for U in Us]
            elif dr > 10 * pr and rho > 0.05:
                rho /= 1.5; Us = [U * 1.5 for U in Us]
    if out_npz:
        Ys = [proj_psd(-rho * U) for U in Us]
        save_d = {"n_orb": n_orb, "v_oid": v_oid, "A_eq": A_eq, "b_eq": b_eq, "x": x, "n_blks": len(blks)}
        for bi, (bd, Y) in enumerate(zip(blks, Ys)):
            save_d[f"b{bi}_name"] = bd["name"]
            save_d[f"b{bi}_m"] = bd["m"]
            save_d[f"b{bi}_B0"] = bd["B0"]
            save_d[f"b{bi}_Q"] = bd["Q"]
            save_d[f"b{bi}_Y"] = Y
            save_d[f"b{bi}_oids"] = bd["oids"]
            save_d[f"b{bi}_rr"] = bd["rr"]
            save_d[f"b{bi}_cc"] = bd["cc"]
            save_d[f"b{bi}_vv"] = bd["vv"]
        np.savez_compressed(out_npz, **save_d)
        print(f"Saved {out_npz}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "odd_q1"
    mit = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    out = sys.argv[3] if len(sys.argv) > 3 else None
    solve_block_sdp(mode, mit, out)
