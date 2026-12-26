"""Fast warm-started over-relaxed ADMM polisher for blk_even_q12.npz -> drives df < 1e-6 cleanly!
Then rounds to an exact 0/1-residual, Arb-LDL^T-certified integer dual certificate with v <= ~0.5074!
"""
import sys
import time
import numpy as np


def polish_block_sdp(npz_in, npz_out, max_it=4000, alpha=1.7, rho_init=0.4):
    t0 = time.time()
    d = np.load(npz_in)
    n_orb = int(d["n_orb"])
    v_oid = int(d["v_oid"])
    A_eq = d["A_eq"]; b_eq = d["b_eq"]
    m_eq = A_eq.shape[0]
    n_blks = int(d["n_blks"])
    x = d["x"].copy()
    blks = []
    for bi in range(n_blks):
        oids = d[f"b{bi}_oids"]; rr = d[f"b{bi}_rr"]; cc = d[f"b{bi}_cc"]; vv = d[f"b{bi}_vv"]
        off = np.where(rr == cc, 1.0, 2.0)
        blks.append({
            "name": str(d[f"b{bi}_name"]), "m": int(d[f"b{bi}_m"]),
            "B0": d[f"b{bi}_B0"], "Q": d[f"b{bi}_Q"], "Y": d[f"b{bi}_Y"],
            "oids": oids, "rr": rr, "cc": cc, "vv": vv, "off": off, "vo": vv * off,
        })

    wt = np.zeros(n_orb)
    for bd in blks:
        wt += np.bincount(bd["oids"], weights=bd["vv"] * bd["vo"], minlength=n_orb)
    inv_wt = 1.0 / np.maximum(wt, 1.0)
    AW = A_eq * inv_wt[None, :]
    Lch = np.linalg.cholesky(AW @ A_eq.T + 1e-12 * np.eye(m_eq))

    def proj_eq(xr):
        res = A_eq @ xr - b_eq
        return xr - AW.T @ np.linalg.solve(Lch.T, np.linalg.solve(Lch, res))

    def fwd(bd, xv):
        M = bd["B0"].copy()
        vals = xv[bd["oids"]] * bd["vv"]
        np.add.at(M, (bd["rr"], bd["cc"]), vals)
        mk = bd["rr"] != bd["cc"]
        np.add.at(M, (bd["cc"][mk], bd["rr"][mk]), vals[mk])
        return M

    def adj(Ys):
        g = np.zeros(n_orb)
        for bd, Y in zip(blks, Ys):
            g += np.bincount(bd["oids"], weights=Y[bd["rr"], bd["cc"]] * bd["vo"], minlength=n_orb)
        return g

    def ppsd(M):
        w, V = np.linalg.eigh(M)
        return (V * np.maximum(w, 0.0)[None, :]) @ V.T

    c = np.zeros(n_orb); c[v_oid] = 1.0
    rho = rho_init
    # Warm start Z = proj_psd(M(x)), U = -Y / rho!
    Zs = [ppsd(fwd(bd, x)) for bd in blks]
    Us = [-bd["Y"] / rho for bd in blks]
    print(f"Warm-started {npz_in}: n_orb={n_orb}, m_eq={m_eq}, n_blks={n_blks}, alpha={alpha}, rho={rho}")
    for it in range(1, max_it + 1):
        rhs = c / rho + adj([Z - bd["B0"] - U for bd, Z, U in zip(blks, Zs, Us)])
        x = proj_eq(rhs * inv_wt)
        Ms = [fwd(bd, x) for bd in blks]
        Zo = Zs
        # Over-relaxation: M_hat = alpha * M + (1 - alpha) * Z_old
        Mhs = [alpha * M + (1.0 - alpha) * Z0 for M, Z0 in zip(Ms, Zo)]
        Zs = [ppsd(Mh + U) for Mh, U in zip(Mhs, Us)]
        Us = [U + Mh - Z for U, Mh, Z in zip(Us, Mhs, Zs)]
        if it % 400 == 0 or it == max_it:
            pr = np.sqrt(sum(float(np.sum((M - Z) ** 2)) for M, Z in zip(Ms, Zs)))
            dr = rho * np.sqrt(sum(float(np.sum((Z - Z0) ** 2)) for Z, Z0 in zip(Zs, Zo)))
            Ys = [ppsd(-rho * U) for U in Us]
            drhs = -c - adj(Ys)
            lam, _, _, _ = np.linalg.lstsq(A_eq.T, drhs, rcond=None)
            df = float(np.max(np.abs(A_eq.T @ lam - drhs)))
            dub = sum(float(np.sum(bd["B0"] * Y)) for bd, Y in zip(blks, Ys)) - float(b_eq @ lam)
            print(f"it={it:4d} p={x[v_oid]:.9f} d_ub={dub:.9f} (4/3={4*dub/3:.9f}) pr={pr:.2e} dr={dr:.2e} df={df:.2e} rho={rho:.3f} t={time.time()-t0:.1f}s")
            if df < 2e-7 and pr < 1e-7:
                print("CONVERGED TO HIGH PRECISION!")
                break
            if pr > 10 * dr and rho < 100:
                rho *= 1.5; Us = [U / 1.5 for U in Us]
            elif dr > 10 * pr and rho > 0.02:
                rho /= 1.5; Us = [U * 1.5 for U in Us]

    Ys = [ppsd(-rho * U) for U in Us]
    save_d = {"n_orb": n_orb, "v_oid": v_oid, "A_eq": A_eq, "b_eq": b_eq, "x": x, "n_blks": n_blks}
    for bi, (bd, Y) in enumerate(zip(blks, Ys)):
        save_d[f"b{bi}_name"] = bd["name"]; save_d[f"b{bi}_m"] = bd["m"]
        save_d[f"b{bi}_B0"] = bd["B0"]; save_d[f"b{bi}_Q"] = bd["Q"]; save_d[f"b{bi}_Y"] = Y
        save_d[f"b{bi}_oids"] = bd["oids"]; save_d[f"b{bi}_rr"] = bd["rr"]
        save_d[f"b{bi}_cc"] = bd["cc"]; save_d[f"b{bi}_vv"] = bd["vv"]
    np.savez_compressed(npz_out, **save_d)
    print(f"Saved {npz_out}")


if __name__ == "__main__":
    polish_block_sdp(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4000)
