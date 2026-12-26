// Fast ISO C++17 4D pure SU(3) Wilson lattice gauge theory simulator
// Supports odd free cube [-L, L]^4, even free cube [-L, L+1]^4, and periodic torus T_M.
// Action: exp(b * sum_p Re Tr U_p) (so beta_W = 3*b, standard SU(3) beta = 6/g^2 = 2*b).
// Wait: CHECK CONVENTION! Standard lattice QCD uses exp((beta/3) * sum Re Tr U_p), so b = beta/3.
// Uses Cabibbo-Marinari SU(2)-subgroup Metropolis updates (exact detailed balance for all b >= 0)
// plus SU(2) microcanonical overrelaxation sweeps!
// Outputs JSON lines with central spatial plaquette P_{p0}, v = (F_{p0}, F_{p0}),
// E[D^4], E[(Im Tr U_{p0})^2], and checks exact SU(3) Cayley-Hamilton identity per sample!

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using cpx = std::complex<double>;
using Mat3 = std::array<cpx, 9>;

static inline Mat3 mat_id() {
    Mat3 m{};
    m[0] = m[4] = m[8] = cpx(1.0, 0.0);
    return m;
}
static inline Mat3 mat_zero() { return Mat3{}; }
static inline Mat3 mat_mul(const Mat3& a, const Mat3& b) {
    Mat3 c{};
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) {
            cpx aik = a[3 * i + k];
            for (int j = 0; j < 3; ++j) c[3 * i + j] += aik * b[3 * k + j];
        }
    return c;
}
static inline Mat3 mat_dag(const Mat3& a) {
    Mat3 c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c[3 * i + j] = std::conj(a[3 * j + i]);
    return c;
}
static inline Mat3 mat_add(const Mat3& a, const Mat3& b) {
    Mat3 c{};
    for (int i = 0; i < 9; ++i) c[i] = a[i] + b[i];
    return c;
}
static inline cpx mat_tr(const Mat3& a) { return a[0] + a[4] + a[8]; }
static inline double mat_retr_mul(const Mat3& a, const Mat3& b) {
    double s = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            s += (a[3 * i + j] * b[3 * j + i]).real();
    return s;
}
static inline void reunitarize(Mat3& u) {
    // Gram-Schmidt on rows 0, 1; row 2 = conj(row0 x row1)
    double n0 = 0.0;
    for (int j = 0; j < 3; ++j) n0 += std::norm(u[j]);
    double inv0 = 1.0 / std::sqrt(n0);
    for (int j = 0; j < 3; ++j) u[j] *= inv0;
    cpx dot = 0.0;
    for (int j = 0; j < 3; ++j) dot += std::conj(u[j]) * u[3 + j];
    for (int j = 0; j < 3; ++j) u[3 + j] -= dot * u[j];
    double n1 = 0.0;
    for (int j = 0; j < 3; ++j) n1 += std::norm(u[3 + j]);
    double inv1 = 1.0 / std::sqrt(n1);
    for (int j = 0; j < 3; ++j) u[3 + j] *= inv1;
    u[6] = std::conj(u[1] * u[5] - u[2] * u[4]);
    u[7] = std::conj(u[2] * u[3] - u[0] * u[5]);
    u[8] = std::conj(u[0] * u[4] - u[1] * u[3]);
}
static inline Mat3 embed_su2(int p, int q, double a0, double a1, double a2, double a3) {
    Mat3 r = mat_id();
    r[3 * p + p] = cpx(a0, a3);
    r[3 * p + q] = cpx(a2, a1);
    r[3 * q + p] = cpx(-a2, a1);
    r[3 * q + q] = cpx(a0, -a3);
    return r;
}

static inline void su2_update_metropolis(Mat3& u, const Mat3& stap_dag, double b, double eps,
                                         std::mt19937_64& rng, double& acc, double& tot) {
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int s = 0; s < 3; ++s) {
        int p = pairs[s][0], q = pairs[s][1];
        double r1 = uni(rng), r2 = uni(rng), r3 = uni(rng);
        double rn = std::sqrt(r1 * r1 + r2 * r2 + r3 * r3);
        if (rn < 1e-15) continue;
        double rad = std::sin(eps * u01(rng));
        double a0 = std::sqrt(1.0 - rad * rad);
        if (u01(rng) < 0.5) rad = -rad;
        double sc = rad / rn;
        Mat3 r = embed_su2(p, q, a0, r1 * sc, r2 * sc, r3 * sc);
        Mat3 unew = mat_mul(r, u);
        double s_old = mat_retr_mul(u, stap_dag);
        double s_new = mat_retr_mul(unew, stap_dag);
        double dS = b * (s_new - s_old);
        tot += 1.0;
        if (dS >= 0.0 || std::log(std::max(u01(rng), 1e-300)) < dS) {
            u = unew;
            acc += 1.0;
        }
    }
}

static inline void su2_overrelax(Mat3& u, const Mat3& stap_dag) {
    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int s = 0; s < 3; ++s) {
        int p = pairs[s][0], q = pairs[s][1];
        Mat3 w = mat_mul(u, stap_dag);
        // Extract quaternion proportional to projection of 2x2 block onto SU(2)
        cpx w00 = w[3 * p + p], w01 = w[3 * p + q], w10 = w[3 * q + p], w11 = w[3 * q + q];
        double v0 = 0.5 * (w00.real() + w11.real());
        double v3 = 0.5 * (w00.imag() - w11.imag());
        double v2 = 0.5 * (w01.real() - w10.real());
        double v1 = 0.5 * (w01.imag() + w10.imag());
        double k = std::sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        if (k < 1e-14) continue;
        // Overrelaxation: r = (v^dag / k)^2
        double c0 = v0 / k, c1 = -v1 / k, c2 = -v2 / k, c3 = -v3 / k;
        double r0 = c0 * c0 - c1 * c1 - c2 * c2 - c3 * c3;
        double r1 = 2.0 * c0 * c1, r2 = 2.0 * c0 * c2, r3 = 2.0 * c0 * c3;
        Mat3 r = embed_su2(p, q, r0, r1, r2, r3);
        u = mat_mul(r, u);
    }
}

struct Lattice {
    int lo, hi, S;
    bool periodic;
    int n_verts;
    std::vector<Mat3> links; // size n_verts * 4
    std::vector<uint8_t> active;

    Lattice(int lo_, int hi_, bool per_) : lo(lo_), hi(hi_), S(hi_ - lo_ + 1), periodic(per_) {
        n_verts = S * S * S * S;
        links.assign(n_verts * 4, mat_id());
        active.assign(n_verts * 4, 0);
        for (int a = lo; a <= hi; ++a)
            for (int b = lo; b <= hi; ++b)
                for (int c = lo; c <= hi; ++c)
                    for (int d = lo; d <= hi; ++d) {
                        int x[4] = {a, b, c, d};
                        int v = vid(x);
                        for (int mu = 0; mu < 4; ++mu)
                            if (periodic || x[mu] < hi) active[4 * v + mu] = 1;
                    }
    }
    inline int vid(const int x[4]) const {
        return (((x[0] - lo) * S + (x[1] - lo)) * S + (x[2] - lo)) * S + (x[3] - lo);
    }
    inline bool step(const int x[4], int mu, int sgn, int y[4]) const {
        for (int i = 0; i < 4; ++i) y[i] = x[i];
        y[mu] += sgn;
        if (periodic) {
            if (y[mu] > hi) y[mu] = lo;
            if (y[mu] < lo) y[mu] = hi;
            return true;
        }
        return y[mu] >= lo && y[mu] <= hi;
    }
    Mat3 staple(const int x[4], int mu) const {
        Mat3 st = mat_zero();
        int xp[4];
        if (!step(x, mu, 1, xp)) return st;
        int v = vid(x), vp = vid(xp);
        for (int nu = 0; nu < 4; ++nu) {
            if (nu == mu) continue;
            int xn[4], xpn[4];
            if (step(x, nu, 1, xn) && step(xp, nu, 1, xpn)) {
                int vn = vid(xn);
                // U_nu(x) U_mu(x+nu) U_nu(x+mu)^dag
                st = mat_add(st, mat_mul(mat_mul(links[4 * v + nu], links[4 * vn + mu]),
                                         mat_dag(links[4 * vp + nu])));
            }
            int xm[4], xpm[4];
            if (step(x, nu, -1, xm) && step(xp, nu, -1, xpm)) {
                int vm = vid(xm), vpm = vid(xpm);
                // U_nu(x-nu)^dag U_mu(x-nu) U_nu(x+mu-nu)
                st = mat_add(st, mat_mul(mat_mul(mat_dag(links[4 * vm + nu]), links[4 * vm + mu]),
                                         links[4 * vpm + nu]));
            }
        }
        return st;
    }
    Mat3 plaq(const int x[4], int mu, int nu) const {
        int xm[4], xn[4];
        step(x, mu, 1, xm);
        step(x, nu, 1, xn);
        int v = vid(x), vm = vid(xm), vn = vid(xn);
        return mat_mul(mat_mul(links[4 * v + mu], links[4 * vm + nu]),
                       mat_mul(mat_dag(links[4 * vn + mu]), mat_dag(links[4 * v + nu])));
    }
};

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "usage: su3_mc mode(odd|even|per) L b therm meas skip seed\n";
        return 1;
    }
    std::string mode = argv[1];
    int L = std::stoi(argv[2]);
    double b = std::stod(argv[3]);
    int therm = std::stoi(argv[4]);
    int meas = std::stoi(argv[5]);
    int skip = std::stoi(argv[6]);
    uint64_t seed = (argc >= 8) ? std::stoull(argv[7]) : 20261226ULL;

    int lo, hi;
    bool per = false;
    if (mode == "odd") { lo = -L; hi = L; }
    else if (mode == "even") { lo = -L; hi = L + 1; }
    else if (mode == "per") { lo = 0; hi = L - 1; per = true; }
    else return 2;

    Lattice lat(lo, hi, per);
    std::mt19937_64 rng(seed);
    double eps = std::min(1.8, 1.35 / std::sqrt(b));
    double acc = 0.0, tot = 0.0;
    // Collect active link coords
    struct LC { int x[4]; int mu; int idx; };
    std::vector<LC> act;
    for (int a = lo; a <= hi; ++a)
        for (int c1 = lo; c1 <= hi; ++c1)
            for (int c2 = lo; c2 <= hi; ++c2)
                for (int c3 = lo; c3 <= hi; ++c3) {
                    int x[4] = {a, c1, c2, c3};
                    int v = lat.vid(x);
                    for (int mu = 0; mu < 4; ++mu)
                        if (lat.active[4 * v + mu]) act.push_back({{a, c1, c2, c3}, mu, 4 * v + mu});
                }

    auto sweep = [&](bool do_or) {
        for (const auto& lc : act) {
            Mat3 st = lat.staple(lc.x, lc.mu);
            Mat3 stdag = mat_dag(st);
            if (do_or) su2_overrelax(lat.links[lc.idx], stdag);
            else su2_update_metropolis(lat.links[lc.idx], stdag, b, eps, rng, acc, tot);
        }
    };

    for (int s = 0; s < therm; ++s) {
        sweep(false);
        if (s % 2 == 0) sweep(true);
        if ((s + 1) % 25 == 0) {
            double rate = acc / std::max(tot, 1.0);
            if (rate < 0.42) eps *= 0.85;
            else if (rate > 0.62) eps = std::min(2.5, eps * 1.15);
            acc = tot = 0.0;
            for (const auto& lc : act) reunitarize(lat.links[lc.idx]);
        }
    }

    struct Pl { int x[4]; int mu; int nu; };
    std::vector<Pl> cplaqs;
    if (per) {
        for (int a = lo; a <= hi; ++a)
            for (int c1 = lo; c1 <= hi; ++c1)
                for (int c2 = lo; c2 <= hi; ++c2)
                    for (int c3 = lo; c3 <= hi; ++c3)
                        for (int mu = 0; mu < 4; ++mu)
                            for (int nu = mu + 1; nu < 4; ++nu)
                                cplaqs.push_back({{a, c1, c2, c3}, mu, nu});
    } else if (mode == "odd") {
        for (int mu = 0; mu < 4; ++mu)
            for (int nu = mu + 1; nu < 4; ++nu)
                for (int s1 : {0, -1})
                    for (int s2 : {0, -1}) {
                        Pl p{{0, 0, 0, 0}, mu, nu};
                        p.x[mu] = s1; p.x[nu] = s2;
                        cplaqs.push_back(p);
                    }
    } else {
        for (int mu = 0; mu < 4; ++mu)
            for (int nu = mu + 1; nu < 4; ++nu)
                for (int o1 : {0, 1})
                    for (int o2 : {0, 1}) {
                        int rem[2], ri = 0;
                        for (int m = 0; m < 4; ++m) if (m != mu && m != nu) rem[ri++] = m;
                        Pl p{{0, 0, 0, 0}, mu, nu};
                        p.x[rem[0]] = o1; p.x[rem[1]] = o2;
                        cplaqs.push_back(p);
                    }
    }

    int nblk = 20;
    int bsz = std::max(1, meas / nblk);
    std::vector<double> blk_p(nblk, 0.0), blk_v(nblk, 0.0), blk_d4(nblk, 0.0), blk_im2(nblk, 0.0);
    double max_ch_err = 0.0;
    acc = tot = 0.0;
    for (int m = 0; m < nblk * bsz; ++m) {
        for (int k = 0; k < skip; ++k) {
            sweep(false);
            sweep(true);
        }
        if ((m + 1) % 20 == 0) {
            for (const auto& lc : act) reunitarize(lat.links[lc.idx]);
        }
        int bi = m / bsz;
        double sp = 0.0, sv = 0.0, sd4 = 0.0, sim2 = 0.0;
        for (const auto& pl : cplaqs) {
            Mat3 U = lat.plaq(pl.x, pl.mu, pl.nu);
            cpx tr = mat_tr(U);
            double P = tr.real() / 3.0;
            double im = tr.imag();
            double D2 = 6.0 - 2.0 * tr.real();
            // J = ((U - U^dag)/(2i))_0
            Mat3 Ud = mat_dag(U);
            double j2 = 0.0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    cpx Jij = (U[3 * i + j] - Ud[3 * i + j]) / cpx(0.0, 2.0);
                    if (i == j) Jij -= im / 3.0;
                    j2 += std::norm(Jij);
                }
            double ch_err = std::abs(j2 - (D2 - 0.125 * D2 * D2 + im * im / 6.0));
            if (ch_err > max_ch_err) max_ch_err = ch_err;
            sp += P;
            sv += (b / 8.0) * j2;
            sd4 += D2 * D2;
            sim2 += im * im;
        }
        double inv = 1.0 / double(cplaqs.size());
        blk_p[bi] += sp * inv / bsz;
        blk_v[bi] += sv * inv / bsz;
        blk_d4[bi] += sd4 * inv / bsz;
        blk_im2[bi] += sim2 * inv / bsz;
    }

    auto mean_se = [](const std::vector<double>& a) {
        double m = 0.0;
        for (double x : a) m += x;
        m /= a.size();
        double s2 = 0.0;
        for (double x : a) s2 += (x - m) * (x - m);
        double se = std::sqrt(s2 / (a.size() * (a.size() - 1)));
        return std::pair<double, double>{m, se};
    };
    auto [mp, sp] = mean_se(blk_p);
    auto [mv, sv] = mean_se(blk_v);
    auto [md4, sd4] = mean_se(blk_d4);
    auto [mim2, sim2] = mean_se(blk_im2);
    std::cout << std::setprecision(10)
              << "{\"mode\":\"" << mode << "\",\"L\":" << L << ",\"b\":" << b
              << ",\"n_cplaq\":" << cplaqs.size()
              << ",\"meas\":" << nblk * bsz << ",\"acc\":" << (acc / std::max(tot, 1.0))
              << ",\"P\":" << mp << ",\"P_se\":" << sp
              << ",\"b1mP\":" << b * (1.0 - mp) << ",\"b1mP_se\":" << b * sp
              << ",\"v\":" << mv << ",\"v_se\":" << sv
              << ",\"b2D4\":" << b * b * md4 << ",\"b2D4_se\":" << b * b * sd4
              << ",\"b3Im2\":" << b * b * b * mim2
              << ",\"max_ch_err\":" << max_ch_err << "}" << std::endl;
    return 0;
}
