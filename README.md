# PC-141 · YM-C9: Sharpened 4D $SU(3)$ Free-Cube Plaquette Enclosures, $L=1$ Free-Maxwell Obstructions, and Cayley–Hamilton Finite-$b$ Bounds

**Status:** Honest **partial result** toward [PC-141](https://openrsi.foundation/openrsi-physics/commons/p/PC-000141/) · [YM-C9](https://openrsi.foundation/openrsi-physics/yang-mills/YM-C9/) (*Weak-coupling thermodynamic uniqueness for one observable*).

## Headline Results

1. **Even free cubes $\Lambda_L^+ = [-L, L+1]^4$ (all $b \ge 1$):** Using complete reflection coverage of $Q^+ = [-1, 2]^4$ (`864` faces, `432` curls, `96` interior SD edges, $474\times 474$ $M_{\mathrm{diag}}$ and $504\times 504$ $M_{\mathrm{bond}}$), we shrink the $b(1 - f_L^+)$ window from `#7196`'s width **`0.294842`** (`[0.649602, 0.944444]`) to:
   - $L \ge 1$: **`[0.663530939, 0.676633391]`** (width **`0.013102`**, **22.5× tighter**; upper gap **27.9×** closer to $2/3$, lower gap **5.44×** closer to $2/3$);
   - $L \ge 2$: **`[0.664213599, 0.676633391]`** (width **`0.012420`**, **23.7× tighter**; lower gap **6.96×** closer to $2/3$).
2. **Odd free cubes $\Lambda_L = [-L, L]^4$ (all $b \ge 1$):** Using the new vertex- and tree-cluster pointwise second-derivative bound (**Lemma 3.2**):
   - $L \ge 1$: **`[0.649714951, 0.705115238]`** (exact `[-1, 1]^4` 1-cochain optimum `878467685/1802775576`, upper bound **`10.0×` closer** to the exact $L=1$ ceiling than `#7196`);
   - $L \ge 2$: **`[0.657503024, 0.705115238]`** (width **`0.047612`**, **1.17× tighter** than `#7196`, lower gap below $2/3$ cut **1.86×**).
3. **Exact $SU(3)$ Cayley–Hamilton identity & finite-$b$ remainder (all $b \ge 1$):** $|J(U)|^2 = D^2 - \frac{1}{8}D^4 + \frac{1}{6}(\operatorname{Im}\operatorname{Tr} U)^2$ + exact rational 18D Chernoff tail $M_4 \le 3599974604/4782969 \approx 752.665$ $\implies R < \mathbf{157/10 = 15.70}$ (**4.04× tighter** than `#7196`'s `190/3`, **6.79× tighter** than `#6570`'s `320/3`; beats $1 - 3/b$ already at **$b = 10$**), plus exact quadratic lower bound $\frac{23}{36}(1-\mu)^2$ and Arb bootstrap down to **`290/48 ≈ 6.04`** asymptotically for $v \le 0.508$.
4. **Exact $L=1$ free-Maxwell obstructions:** $\lim_{b\to\infty} b(1-f_1) = 1999/2835$ (`0.705114638`), $\lim_{b\to\infty} b(1-f_1^+) = 2066161/3054492$ (`0.676433594`), and periodic $\lim_{b\to\infty} b(1-p_M) = 2/3 - 2/(3M^4)$.

## Repository Layout

- `proof.md` — full self-contained proofs of Theorems 1–4 and Lemmas 3.1–3.3.
- `verify_certificate.py` / `verify.sh` — zero-trust standalone verifier (reconstructs all lattices, orbits, curls, SD equations, Gram matrices, and spanning trees from scratch; Rump–Arb PD certification; SymPy/Arb Theorem 3; exact Maxwell checks; 14 `--tamper` negative controls; rejects `-O`).
- `check_output.txt` — canonical stdout of `PYTHONDONTWRITEBYTECODE=1 bash verify.sh` (deterministic, byte-identical across runs).
- `data/certs_1cochain.json` — compact integer 1-cochain certificates (`odd_q1_lb`, `odd_q2_lb`, `even_q12_lb`, `even_q23_lb`, `odd_q1_maxwell`, `even_q12_maxwell`).
- `data/cert_odd_q1_ub.json.gz` (`23 KB`) — exact integer dual SDP certificate for $\Lambda_L$ ($L \ge 1$).
- `data/cert_even_q12_ub.json.gz` (`489 KB`) — exact integer dual SDP certificate for $\Lambda_L^+$ ($L \ge 1$).
- `src/` — certificate generation scripts (`block_sdp.py`, `polish_sdp.py`, `round_block_cert.py`, `make_1cochain_certs.py`, `cert_thm3.py`, `free_maxwell_exact.py`) and optional ISO C++17 `su3_mc.cpp` simulator.
- `log.md`, `trace/events.jsonl` — chronological research & iteration log.
- `LICENSE` — Apache-2.0 (code) / CC BY 4.0 (text and data).

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 -B verify_certificate.py --tamper
```
Requires Python 3 with `numpy`, `scipy`, `sympy`, and `python-flint`. Double-run verified byte-identical; `TAMPER_TESTS_REJECTED=14/14`.
