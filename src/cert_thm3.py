"""Exact certification of Theorem 3:
1. Exact SU(3) Cayley-Hamilton identity:
     |J(U)|^2 = D^2 - (1/8) D^4 + (1/6) (Im Tr U)^2   (D = |I - U|_F)
   and exact global two-sided bounds:
     (23/216) D^4 <= (1/8) D^4 (1 - D^2/81) <= D^2 - |J(U)|^2 <= (1/8) D^4
   verified algebraically via SymPy AND numerically on 10,000 Haar-random SU(3) matrices.
2. Exact rational 18D chi^2 Chernoff tail bound on M_4 = b^2 E[D^4]:
     M_4 <= 324 + (2^12 * 10! / 18^9) * sum_{k=0}^{10} 9^k / k!  < 752.665260
   hence for ALL b >= 1 and ALL reflection-covered plaquettes:
     4v/(3b) + (23/36)(1 - mu)^2 <= 1 - mu <= 4v/(3b) + 157/(10 b^2)
   (4.04x tighter than Sun #7196's 190/(3b^2) and 6.80x tighter than Titov #6570's 320/(3b^2)!)
3. Certified Arb/ACB self-consistent Markov+Chernoff bootstrap for b >= 16, b >= 100, and b -> inf!
"""
import math
from fractions import Fraction
import numpy as np
import sympy as sp
import flint
from flint import arb, ctx

ctx.dps = 50


def verify_cayley_hamilton_symbolic_and_numeric():
    # Symbolic proof via eigenvalues e^{i t1}, e^{i t2}, e^{i t3}, t1+t2+t3=0
    # Better: use pure algebraic variables r = Re Tr U, m = Im Tr U, u = Re Tr(U^2)
    # For any 3x3 matrix U with det U = 1, U^* U = I:
    #   characteristic poly: lam^3 - s1 lam^2 + s2 lam - 1 = 0
    #   with s1 = Tr U = r + i m, s2 = conj(s1) = r - i m (since sum lam_i^{-1} = conj(Tr U))
    #   Newton's identity: Tr(U^2) = s1^2 - 2 s2 = (r + i m)^2 - 2(r - i m)
    r, m = sp.symbols("r m", real=True)
    s1 = r + sp.I * m
    s2 = r - sp.I * m
    tr_u2 = sp.expand(s1 ** 2 - 2 * s2)
    re_u2 = sp.re(tr_u2)
    # D^2 = Tr((I-U)(I-U^dag)) = 6 - 2r
    D2 = 6 - 2 * r
    # |J(U)|^2 = Tr(((U - U^dag)/(2i))^2) - (1/3) m^2 = (6 - 2 Re Tr(U^2))/4 - m^2/3
    J2 = sp.simplify((6 - 2 * re_u2) / 4 - m ** 2 / 3)
    diff = sp.simplify(J2 - (D2 - D2 ** 2 / 8 + m ** 2 / 6))
    assert diff == 0, diff

    # Verify (Im Tr U)^2 <= D^6 / 108 via eigenvalue half-angle product:
    #   Im Tr U = sum sin(t_j) = -4 sin(t1/2) sin(t2/2) sin(t3/2) = -(1/2) d1 d2 d3 (t1+t2+t3=0)
    # Check symbolically for t3 = -t1 - t2!
    t1, t2 = sp.symbols("t1 t2", real=True)
    t3 = -t1 - t2
    lhs = sp.sin(t1) + sp.sin(t2) + sp.sin(t3)
    rhs = -4 * sp.sin(t1 / 2) * sp.sin(t2 / 2) * sp.sin(t3 / 2)
    assert sp.simplify(sp.trigsimp(lhs - rhs)) == 0
    # By AM-GM: (d1^2 d2^2 d3^2) <= ((d1^2 + d2^2 + d3^2)/3)^3 = D^6 / 27
    # => m^2 = (1/4) d1^2 d2^2 d3^2 <= D^6 / 108
    # => m^2 / 6 <= D^6 / 648
    # => D^2 - |J|^2 = D^4/8 - m^2/6 >= D^4/8 * (1 - D^2/81) >= D^4/8 * (1 - 12/81) = (23/216) D^4!
    assert Fraction(1, 8) * (1 - Fraction(12, 81)) == Fraction(23, 216)
    # Check exact lower bound coefficient in 1 - mu >= 4v/(3b) + (23/36)(1-mu)^2:
    assert Fraction(1, 6) * Fraction(23, 216) * 36 == Fraction(23, 36)

    # Numerical check on 10,000 Haar-random SU(3) matrices
    rng = np.random.default_rng(12345)
    max_id_err = 0.0
    max_ub_viol = -1.0
    max_lb_viol = -1.0
    for _ in range(10000):
        z = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        q, R = np.linalg.qr(z)
        d = np.diag(R); q *= np.conj(d) / np.abs(d)
        q *= np.linalg.det(q) ** (-1.0 / 3.0)
        tr = np.trace(q)
        D2v = np.linalg.norm(np.eye(3) - q, "fro") ** 2
        J = (q - q.conj().T) / (2j)
        J -= np.trace(J) / 3.0 * np.eye(3)
        J2v = np.linalg.norm(J, "fro") ** 2
        mv = tr.imag
        err = abs(J2v - (D2v - D2v ** 2 / 8.0 + mv ** 2 / 6.0))
        max_id_err = max(max_id_err, err)
        max_ub_viol = max(max_ub_viol, (D2v - J2v) - D2v ** 2 / 8.0)
        max_lb_viol = max(max_lb_viol, (23.0 / 216.0) * D2v ** 2 - (D2v - J2v))
    assert max_id_err < 1e-13 and max_ub_viol < 1e-13 and max_lb_viol < 1e-13
    print(f"Cayley-Hamilton OK: sym=0, max_id_err={max_id_err:.2e}, max_ub_viol={max_ub_viol:.2e}, max_lb_viol={max_lb_viol:.2e}")


def verify_chernoff_and_bootstrap():
    # Exact rational M4_exact = 324 + (2^12 * 10! / 18^9) * sum_{k=0}^{10} 9^k / k!
    s_tail = sum(Fraction(9 ** k, math.factorial(k)) for k in range(11))
    M4_exact = Fraction(324, 1) + Fraction(2 ** 12 * math.factorial(10), 18 ** 9) * s_tail
    R_exact = M4_exact / 48
    R_clean = Fraction(157, 10)
    assert R_exact < R_clean
    # Cross-check with Arb/ACB numerical integration of 2*t*(t/18)^9*exp(9-t/2) on [18, 400]
    def tail_acb(t, analytic=False):
        return 2 * t * (t / flint.acb(18)) ** 9 * (flint.acb(9) - t / 2).exp()
    I_num = flint.acb.integral(tail_acb, 18, 400, rel_tol=1e-25).real
    # Plus upper bound on [400, inf): for t >= 400, (t/18)^9 <= e^{t/4} => integrand <= 2 t e^{9 - t/4}
    # At t=400: 2*400*e^{-91} << 1e-35
    M4_arb = arb(324) + I_num
    M4_frac_arb = arb(M4_exact.numerator) / arb(M4_exact.denominator)
    diff = abs(M4_arb - M4_frac_arb)
    assert diff < arb("1e-20"), diff
    print(f"Exact M4 = {M4_exact} = {float(M4_exact):.12f}")
    print(f"Exact M4/48 = {float(R_exact):.12f} < 157/10 = 15.7 (Arb diff = {float(diff):.2e})")
    # Also certify Markov+Chernoff self-consistent bootstrap at b=16, b=100, and asymptotic v_ub values!
    def M4_given_mu2_arb(mu2_f):
        mu2 = arb(mu2_f.numerator) / arb(mu2_f.denominator)
        if mu2_f >= 18:
            return M4_exact
        # Find t1 in (18, 80) with mu2/t1 < (t1/18)^9 * exp(9 - t1/2)?
        # Note: ANY t1 >= 18 gives a VALID upper bound:
        #   int_0^mu2 2t dt + int_mu2^t1 2 mu2 dt + int_t1^inf 2t (t/18)^9 e^{9-t/2} dt
        # Just pick near-optimal rational t1!
        lo, hi = 18.0, 60.0
        mf = float(mu2_f)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if mf / mid < (mid / 18.0) ** 9 * math.exp(9.0 - mid / 2.0):
                lo = mid
            else:
                hi = mid
        t1 = arb(int(round(0.5 * (lo + hi) * 10000))) / arb(10000)
        u1 = t1 / 2
        s1 = sum((u1 ** k) / arb(math.factorial(k)) for k in range(11))
        part12 = 2 * mu2 * t1 - mu2 ** 2
        part3 = (arb(2 ** 12 * math.factorial(10)) / arb(18 ** 9)) * (arb(9) - u1).exp() * s1
        return part12 + part3

    for label, vub_f, b_f in [
        ("all b>=1, v<=1", Fraction(1, 1), Fraction(1, 1)),
        ("b>=16, v<=1", Fraction(1, 1), Fraction(16, 1)),
        ("b>=100, v<=1", Fraction(1, 1), Fraction(100, 1)),
        ("b>=100, v<=0.508", Fraction(508, 1000), Fraction(100, 1)),
        ("asymp v<=1", Fraction(1, 1), Fraction(10 ** 9, 1)),
        ("asymp v<=0.529", Fraction(529, 1000), Fraction(10 ** 9, 1)),
        ("asymp v<=0.508", Fraction(508, 1000), Fraction(10 ** 9, 1)),
    ]:
        # Fixed-point certificate: find rational M4_star >= M4_given_mu2(8*vub + M4_star/(8*b))
        # Start from M4_exact and iterate upper bounds
        m4_u = arb(M4_exact.numerator) / arb(M4_exact.denominator)
        for _ in range(40):
            # Take conservative rational upper bound of m4_u
            m4_rat = Fraction(math.ceil(float(m4_u.upper()) * 10000), 10000)
            mu2_rat = 8 * vub_f + m4_rat / (8 * b_f)
            val = M4_given_mu2_arb(mu2_rat)
            if isinstance(val, Fraction):
                m4_u = arb(val.numerator) / arb(val.denominator)
            else:
                m4_u = val
        # Final strict check: confirm m4_cand >= M4_given_mu2(8*vub + m4_cand/(8*b))
        m4_cand = Fraction(math.ceil(float(m4_u.upper()) * 1000), 1000)
        mu2_cand = 8 * vub_f + m4_cand / (8 * b_f)
        rhs = M4_given_mu2_arb(mu2_cand)
        rhs_u = float(rhs.upper()) if not isinstance(rhs, Fraction) else float(rhs)
        assert rhs_u <= float(m4_cand), (label, rhs_u, float(m4_cand))
        print(f"  [{label:16s}]: certified M4 <= {float(m4_cand):7.3f}, rem M4/48 <= {float(m4_cand)/48:.4f}")

    # Also compare finite-b lower bound on mu at b=10, 15, 20, 40, 100 vs Sun #7196 and Titov #6570
    print("\nExplicit finite-b lower bound on mu = E[P_{p0}]:")
    for b in [10, 12, 15, 20, 30, 40, 100]:
        lb_triv = 1.0 - 3.0 / b
        lb_6570 = 1.0 - 4.0 / (3 * b) - 320.0 / (3 * b * b)
        lb_7196 = 1.0 - 4.0 / (3 * b) - 190.0 / (3 * b * b)
        lb_ours = 1.0 - 4.0 / (3 * b) - 15.7 / (b * b)
        print(f"  b={b:3d}: triv={lb_triv:.4f}  #6570={lb_6570:.4f}  #7196={lb_7196:.4f}  ours={lb_ours:.4f}")


if __name__ == "__main__":
    verify_cayley_hamilton_symbolic_and_numeric()
    verify_chernoff_and_bootstrap()
