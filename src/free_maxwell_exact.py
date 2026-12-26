"""Exact finite-volume weak-coupling limit lim_{b->inf} b(1 - f_L) and b(1 - f_L^+)
for 4D pure lattice Maxwell (free/Neumann BCs) on [-L, L]^4, [-L, L+1]^4, and periodic T_M.
Uses preconditioned/unpreconditioned conjugate gradient on L A = d^* u_{p0} in Landau gauge
(since d^* u_{p0} is orthogonal to ker(d) = im(d_0), the unique min-norm solution satisfies
 d^* d A = d^* u_{p0}, and (dA)_{p0} = K_{12,12}(0,0), with lim_{b->inf} b(1-P_{p0}) = (4/3)*(dA)_{p0}).
Note: on a free box of side S, using exact action S = (1/2) sum_{p subset box} (dA)_p^2,
this gives the exact Gaussian integral covariance <(dA)_{p0}^2> = u_{p0}^T d (d^T d)^+ d^T u_{p0}!
"""
import time
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg


def solve_box_maxwell(lo, hi, periodic=False):
    t0 = time.time()
    S = hi - lo + 1
    if periodic:
        # Exact 4D FFT!
        ks = 2 * np.pi * np.fft.fftfreq(S)
        K0, K1, K2, K3 = np.meshgrid(ks, ks, ks, ks, indexing="ij")
        lam = [4.0 * np.sin(K / 2.0) ** 2 for K in (K0, K1, K2, K3)]
        lam_sum = lam[0] + lam[1] + lam[2] + lam[3]
        lam_sum[0, 0, 0, 0] = 1.0
        val = float(np.sum((lam[0] + lam[1]) / lam_sum) / (S ** 4))
        return val, 4.0 * val / 3.0, time.time() - t0

    # Free cube [lo, hi]^4: build exact incidence matrix d (faces x edges)
    # Vertex index
    def vid(a, b, c, d):
        return (((a - lo) * S + (b - lo)) * S + (c - lo)) * S + (d - lo)

    # Edge list & index
    eidx = {}
    ec = 0
    for a in range(lo, hi + 1):
        for b in range(lo, hi + 1):
            for c in range(lo, hi + 1):
                for d in range(lo, hi + 1):
                    x = (a, b, c, d)
                    for i in range(4):
                        if x[i] < hi:
                            eidx[(x, i)] = ec
                            ec += 1
    rows, cols, vals = [], [], []
    fc = 0
    p0_row = None
    for a in range(lo, hi + 1):
        for b in range(lo, hi + 1):
            for c in range(lo, hi + 1):
                for d in range(lo, hi + 1):
                    x = (a, b, c, d)
                    for i in range(4):
                        if x[i] >= hi:
                            continue
                        for j in range(i + 1, 4):
                            if x[j] >= hi:
                                continue
                            if (x, i, j) == ((0, 0, 0, 0), 0, 1):
                                p0_row = fc
                            xi = list(x); xi[i] += 1; xi = tuple(xi)
                            xj = list(x); xj[j] += 1; xj = tuple(xj)
                            # (dA)_{x,i,j} = A(x,i) + A(x+ei,j) - A(x+ej,i) - A(x,j)
                            for e, s in [((x, i), 1.0), ((xi, j), 1.0), ((xj, i), -1.0), ((x, j), -1.0)]:
                                rows.append(fc)
                                cols.append(eidx[e])
                                vals.append(s)
                            fc += 1
    D = csr_matrix((vals, (rows, cols)), shape=(fc, ec), dtype=np.float64)
    # Build G = D^T D? Better: operator matvec with tiny shift or pure CG on normal eq (b in range(D^T) => CG converges to min-norm sol!)
    b = np.zeros(ec, dtype=np.float64)
    r0 = D.getrow(p0_row)
    b = r0.toarray().ravel()
    # Use LinearOperator for D^T (D x) to avoid forming D^T D if large!
    from scipy.sparse.linalg import LinearOperator
    DT = D.T.tocsr()
    # Diagonal preconditioner = diag(D^T D)
    diag = np.asarray(D.power(2).sum(axis=0)).ravel()
    M_inv = LinearOperator((ec, ec), matvec=lambda v: v / diag)
    def matvec(v):
        return DT @ (D @ v)
    Aop = LinearOperator((ec, ec), matvec=matvec)
    sol, info = cg(Aop, b, rtol=1e-13, atol=0.0, maxiter=5000, M=M_inv)
    res = np.linalg.norm(matvec(sol) - b) / np.linalg.norm(b)
    v_val = float(b @ sol)
    assert info == 0 and res < 1e-11, (info, res)
    return v_val, 4.0 * v_val / 3.0, time.time() - t0


if __name__ == "__main__":
    print("=== EXACT FREE-BOUNDARY MAXWELL lim_{b->inf} b(1-f_L) ===")
    max_L = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for L in range(1, max_L + 1):
        v, p, dt = solve_box_maxwell(-L, L, periodic=False)
        print(f"odd  [-{L},{L}]^4   (side {2*L+1:2d}): v={v:.12f}  b(1-f)={p:.12f}  diff={p-2/3:+.3e}  ({dt:.2f}s)")
    for L in range(1, max_L + 1):
        v, p, dt = solve_box_maxwell(-L, L + 1, periodic=False)
        print(f"even [-{L},{L+1}]^4 (side {2*L+2:2d}): v={v:.12f}  b(1-f+)={p:.12f}  diff={p-2/3:+.3e}  ({dt:.2f}s)")
    print("=== EXACT PERIODIC MAXWELL lim_{b->inf} b(1-p_M) ===")
    for M in [4, 5, 6, 8, 10, 12, 16, 20, 24]:
        v, p, dt = solve_box_maxwell(0, M - 1, periodic=True)
        print(f"per  T_{M:2d}: v={v:.12f}  b(1-p)={p:.12f}  diff={p-2/3:+.3e}  M^4*diff={(M**4)*(p-2/3):+.6f}")
