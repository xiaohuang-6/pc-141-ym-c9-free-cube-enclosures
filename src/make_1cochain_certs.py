"""Generate compact, exact integer 1-cochain certificates (verified in exact fractions.Fraction)
for:
  1. odd  [-1, 1]^4  (all L >= 1): exact global rational optimum
  2. odd  [-2, 2]^4  (all L >= 2): strict v0 + T-edge merging, cov=[-1, 1]^4
  3. even [-1, 2]^4  (all L >= 1): exact global rational optimum
  4. even [-2, 3]^4  (all L >= 2): strict v0 + T-edge merging, cov=[-1, 2]^4
Also verifies exact free-boundary Maxwell L=1 values:
  odd  [-1, 1]^4: v_1^Max  = 1999/3780,      4/3 v_1^Max  = 1999/2835
  even [-1, 2]^4: v_1^+Max = 2066161/4072656, 4/3 v_1^+Max = 2066161/3054492
"""
import json
import math
import time
from collections import defaultdict
from fractions import Fraction
from itertools import permutations, product
import numpy as np
import flint
from scipy.sparse import csr_matrix
from scipy.optimize import minimize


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


def build_exact_1cochain_data(lo, hi, cov_lo, cov_hi, even_cube, drop_swap23=False, interior_only=False):
    verts = [(a, b, c, d) for a in range(lo, hi + 1)
             for b in range(lo, hi + 1)
             for c in range(lo, hi + 1)
             for d in range(lo, hi + 1)]
    vset = set(verts)
    vcov = set((a, b, c, d) for a in range(cov_lo, cov_hi + 1)
               for b in range(cov_lo, cov_hi + 1)
               for c in range(cov_lo, cov_hi + 1)
               for d in range(cov_lo, cov_hi + 1))
    edges = [(x, i) for x in verts for i in range(4)
             if tuple(x[:i] + (x[i] + 1,) + x[i + 1:]) in vset]
    faces_int = set((x, i, j) for x in verts for i in range(4) for j in range(i + 1, 4)
                    if tuple(x[:i] + (x[i] + 1,) + x[i + 1:j] + (x[j] + 1,) + x[j + 1:]) in vset)
    p0 = ((0, 0, 0, 0), 0, 1)
    b4, tf_edge, tf_face = make_b4(even_cube)
    stab = []
    for perm, signs in b4:
        if drop_swap23 and not (perm[2] == 2 and perm[3] == 3):
            continue
        q, sp = tf_face(p0, perm, signs)
        if q == p0:
            stab.append((perm, signs, sp))
    e_orb = {}
    e_sgn = {}
    reps = []
    for e in edges:
        if e in e_orb:
            continue
        if any(tf_edge(e, perm, signs)[0] == e and sp * tf_edge(e, perm, signs)[1] == -1
               for perm, signs, sp in stab):
            continue
        oid = len(reps)
        reps.append(e)
        for perm, signs, sp in stab:
            e2, se = tf_edge(e, perm, signs)
            e_orb[e2] = oid
            e_sgn[e2] = sp * se
    n_var = len(reps)

    def in_cov_p(px, ii, jj):
        y = list(px); y[ii] += 1; y[jj] += 1
        return px in vcov and tuple(y) in vcov

    # Ordered coordinate tree (0, 1, 2, 3) rooted at 0
    inT = lambda v, k: all(v[m] == 0 for m in range(k + 1, 4))
    p_slots = defaultdict(dict)
    for e, oid in e_orb.items():
        x, i = e
        es = e_sgn[e]
        for j in range(4):
            if j == i:
                continue
            for sgn in (1, -1):
                px = list(x)
                if sgn == -1:
                    px[j] -= 1
                ii, jj = (i, j) if i < j else (j, i)
                p = (tuple(px), ii, jj)
                if interior_only and p not in faces_int:
                    continue
                inc = sgn * (1 if i < j else -1) * es
                slot = (0 if sgn == 1 else 2) if i == ii else (3 if sgn == 1 else 1)
                p_slots[p][slot] = (oid, inc)

    exact_rows = []
    l1_groups = []
    p0_row = None
    for p, dmap in p_slots.items():
        px, ii, jj = p
        if p == p0:
            p0_row = list(dmap.values())
        if interior_only or in_cov_p(px, ii, jj) or len(dmap) == 1:
            comb = defaultdict(int)
            for oid, val in dmap.values():
                comb[oid] += val
            row = [(k, v) for k, v in comb.items() if v != 0]
            if row:
                exact_rows.append(row)
        else:
            par = [0, 1, 2, 3]
            def find(a):
                while par[a] != a:
                    par[a] = par[par[a]]
                    a = par[a]
                return a
            def union(a, b):
                pa, pb = find(a), find(b)
                if pa != pb:
                    par[pa] = pb
            if inT(px, ii):
                union(0, 1)
            pxi = list(px); pxi[ii] += 1
            if inT(tuple(pxi), jj):
                union(1, 2)
            pxj = list(px); pxj[jj] += 1
            if inT(tuple(pxj), ii):
                union(3, 2)
            if inT(px, jj):
                union(0, 3)
            slot_v = {0: 0, 3: 0, 1: 1, 2: 3}
            clusters = defaultdict(lambda: defaultdict(int))
            for sl, (oid, val) in dmap.items():
                clusters[find(slot_v[sl])][oid] += val
            cl_list = [[(k, v) for k, v in d.items() if v != 0] for d in clusters.values()]
            cl_list = [cl for cl in cl_list if cl]
            if len(cl_list) == 1:
                exact_rows.append(cl_list[0])
            elif len(cl_list) > 1:
                l1_groups.append(cl_list)
    return reps, stab, e_orb, e_sgn, exact_rows, l1_groups, p0_row, n_var


def exact_eval_fraction(c_int, exact_rows, l1_groups, p0_row):
    p0_comb = defaultdict(int)
    for k, v in p0_row:
        p0_comb[k] += v
    num = sum(c_int[k] * v for k, v in p0_comb.items())
    den = 0
    for row in exact_rows:
        s = sum(c_int[k] * v for k, v in row)
        den += s * s
    for cl_list in l1_groups:
        s = sum(abs(sum(c_int[k] * v for k, v in cl)) for cl in cl_list)
        den += s * s
    return Fraction(num * num, den)


def solve_and_round(name, lo, hi, cov_lo, cov_hi, even_cube, drop_swap23=False, scale=100000, interior_only=False):
    reps, stab, e_orb, e_sgn, exact_rows, l1_groups, p0_row, n_var = build_exact_1cochain_data(
        lo, hi, cov_lo, cov_hi, even_cube, drop_swap23, interior_only
    )
    if len(l1_groups) == 0:
        G = [[0] * n_var for _ in range(n_var)]
        for row in exact_rows:
            for k1, v1 in row:
                for k2, v2 in row:
                    G[k1][k2] += v1 * v2
        b_comb = defaultdict(int)
        for k, v in p0_row:
            b_comb[k] += v
        bvec = [b_comb.get(k, 0) for k in range(n_var)]
        M = flint.fmpq_mat(n_var, n_var, [G[i][j] for i in range(n_var) for j in range(n_var)])
        R, r = M.rref()
        pivs = []
        for row in range(r):
            for col in range(n_var):
                if R[row, col] != 0:
                    pivs.append(col)
                    break
        Mp = flint.fmpq_mat(r, r, [G[i][j] for i in pivs for j in pivs])
        bp = flint.fmpq_mat(r, 1, [bvec[i] for i in pivs])
        cp = Mp.solve(bp)
        c_f = [Fraction(0)] * n_var
        for i, k in enumerate(pivs):
            c_f[k] = Fraction(int(cp[i, 0].p), int(cp[i, 0].q))
        # Exact value
        mx = max(abs(float(x)) for x in c_f)
        c_int = [int(round(float(x) / mx * scale)) for x in c_f]
        # Exact Fraction optimum
        opt_exact = sum(c_f[k] * bvec[k] for k in range(n_var))
        val_int = exact_eval_fraction(c_int, exact_rows, l1_groups, p0_row)
        print(f"[{name}] n_var={n_var} exact_opt={opt_exact if len(str(opt_exact))<40 else float(opt_exact)} ({float(opt_exact):.12f}), rounded_int={float(val_int):.12f}, 4/3={float(val_int*4/3):.12f}")
        return {"name": name, "lo": lo, "hi": hi, "cov_lo": cov_lo, "cov_hi": cov_hi,
                "even_cube": even_cube, "drop_swap23": drop_swap23,
                "reps": [list(e[0]) + [e[1]] for e in reps], "c_int": c_int,
                "v_exact_frac": [str(opt_exact.numerator), str(opt_exact.denominator)],
                "v_int_frac": [str(val_int.numerator), str(val_int.denominator)],
                "v_int_float": float(val_int)}
    else:
        er_r, er_c, er_v = [], [], []
        for r, row in enumerate(exact_rows):
            for k, v in row:
                er_r.append(r); er_c.append(k); er_v.append(v)
        Emat = csr_matrix((er_v, (er_r, er_c)), shape=(len(exact_rows), n_var), dtype=np.float64)
        lr_r, lr_c, lr_v, g_idx = [], [], [], []
        rc = 0
        for gi, cl_list in enumerate(l1_groups):
            for cl in cl_list:
                for k, v in cl:
                    lr_r.append(rc); lr_c.append(k); lr_v.append(v)
                g_idx.append(gi)
                rc += 1
        Lmat = csr_matrix((lr_v, (lr_r, lr_c)), shape=(rc, n_var), dtype=np.float64)
        g_idx = np.array(g_idx, dtype=np.int32)
        n_grp = len(l1_groups)
        b = np.zeros(n_var)
        for k, v in p0_row:
            b[k] += v
        G0 = (Emat.T @ Emat).toarray()
        Smat = np.zeros((n_grp, rc))
        Smat[g_idx, np.arange(rc)] = 1.0
        Ls = Smat @ Lmat.toarray()
        G0 = G0 + Ls.T @ Ls
        w, V = np.linalg.eigh(G0)
        keep = w > 1e-10
        c_cur = V[:, keep] @ ((V[:, keep].T @ b) / w[keep])
        c_cur /= float(b @ c_cur)
        for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
            def fg(c):
                e = Emat @ c; l = Lmat @ c; al = np.sqrt(l * l + eps * eps)
                gs = np.bincount(g_idx, weights=al, minlength=n_grp)
                rb = float(b @ c) - 1.0
                return float(e @ e + gs @ gs) + 1e4 * rb * rb, 2 * (Emat.T @ e) + Lmat.T @ (2 * gs[g_idx] * (l / al)) + 2e4 * rb * b
            c_cur = minimize(fg, c_cur, jac=True, method="L-BFGS-B", options={"maxiter": 1500, "ftol": 1e-15}).x
        mx = float(np.max(np.abs(c_cur)))
        c_int = [int(round(x / mx * scale)) for x in c_cur]
        val_int = exact_eval_fraction(c_int, exact_rows, l1_groups, p0_row)
        print(f"[{name}] n_var={n_var} exact_rows={len(exact_rows)} l1={n_grp} rounded_int={float(val_int):.12f}, 4/3={float(val_int*4/3):.12f}")
        return {"name": name, "lo": lo, "hi": hi, "cov_lo": cov_lo, "cov_hi": cov_hi,
                "even_cube": even_cube, "drop_swap23": drop_swap23,
                "reps": [list(e[0]) + [e[1]] for e in reps], "c_int": c_int,
                "v_int_frac": [str(val_int.numerator), str(val_int.denominator)],
                "v_int_float": float(val_int)}


if __name__ == "__main__":
    out = {}
    out["odd_q1_lb"] = solve_and_round("odd_q1_lb", -1, 1, -1, 1, False, False, scale=100000)
    out["odd_q2_lb"] = solve_and_round("odd_q2_lb", -2, 2, -1, 1, False, True, scale=100000)
    out["even_q12_lb"] = solve_and_round("even_q12_lb", -1, 2, -1, 2, True, False, scale=100000)
    out["even_q23_lb"] = solve_and_round("even_q23_lb", -2, 3, -1, 2, True, True, scale=100000)
    # Also exact free-Maxwell L=1 obstructions!
    out["odd_q1_maxwell"] = solve_and_round("odd_q1_maxwell", -1, 1, -1, 1, False, False, scale=10000, interior_only=True)
    out["even_q12_maxwell"] = solve_and_round("even_q12_maxwell", -1, 2, -1, 2, True, False, scale=10000, interior_only=True)
    path = "./certs_1cochain.json"
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"Saved {path}")
