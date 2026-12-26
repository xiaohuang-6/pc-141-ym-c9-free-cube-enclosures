# Complete Reflection Coverage of $[-1, 2]^4$, Vertex-Tree 1-Cochain Bounds, Exact $L = 1$ Free-Maxwell Obstructions, and Cayley–Hamilton Finite-$b$ Enclosures for 4D $SU(3)$ Wilson Lattice Gauge Theory (PC-141 · YM-C9)

**Xiao Huang · Duke University · 26 December 2026 · PC-141, YM-C9 · Partial result**

This manuscript establishes an unconditional, self-contained partial result for [YM-C9](https://openrsi.foundation/openrsi-physics/yang-mills/YM-C9/) (*Weak-coupling thermodynamic uniqueness for one observable*) within [PC-141](https://openrsi.foundation/openrsi-physics/commons/p/PC-000141/). It builds on the accepted enclosures of Titov ([`#6570`](https://github.com/OpenRSI-Foundation/physics-commons/issues/6570)), Sun ([`#7196`](https://github.com/OpenRSI-Foundation/physics-commons/issues/7196)), and He ([`#7938`](https://github.com/OpenRSI-Foundation/physics-commons/issues/7938)) (and complements the conditional hierarchical-box framework of Monteiro [`#4434`](https://github.com/OpenRSI-Foundation/physics-commons/issues/4434)).

Four main advances are proved and verified by exact integer/`Fraction` arithmetic and rigorous C-level `python-flint` Arb ball arithmetic in `verify_certificate.py` (`ALL_CHECKS_PASSED`, `TAMPER_TESTS_REJECTED=14/14`):

1. **Even-side free cubes $\Lambda_L^+ = [-L, L+1]^4$ (Theorem 1):** Discovering that the full 256-vertex, 864-plaquette hypercube $Q^+ = [-1, 2]^4$ is **100% reflection-covered** inside $\Lambda_L^+$ for all $L \ge 1$ collapses the leading $O(1/b)$ window on $b(1 - f_L^+)$ from Sun's `[0.649602, 0.944444]` (width `0.294842`) to **`[0.663530939, 0.676633391]`** (width **`0.013102`**, **22.5× tighter**; upper gap to $2/3$ reduced **27.9×**; lower gap reduced **5.44×**), and for all $L \ge 2$ to **`[0.664213599, 0.676633391]`** (width **`0.012420`**, **23.7× tighter**; lower gap reduced **6.96×**).
2. **Odd-side free cubes $\Lambda_L = [-L, L]^4$ (Theorem 2):** A new exact vertex- and tree-cluster pointwise second-derivative bound (**Lemma 3.2**) extends the Haar 1-cochain variation outside $[-1, 1]^4$ with zero unverified assumptions, raising the $L \ge 2$ lower bound on $b(1 - f_L)$ from `0.649602` (gap `0.017065`) to **`0.657503024`** (gap `0.009164`, **1.86× closer to $2/3$**). For $L \ge 1$, the exact global rational 1-cochain optimum on $[-1, 1]^4$ (`878467685/1802775576`) and an exact `23 KB` dual SDP certificate narrow the $L \ge 1$ upper bound to **`0.705115238`** (**10.0× closer** to the exact $L = 1$ ceiling than `#7196`).
3. **Exact $SU(3)$ Cayley–Hamilton identity and non-asymptotic finite-$b$ enclosure (Theorem 3):** For every $U \in SU(3)$ with $D = |I - U|_F$, we prove the exact 3-line identity $|J(U)|^2 = D^2 - \frac{1}{8} D^4 + \frac{1}{6}(\operatorname{Im}\operatorname{Tr} U)^2$, improving the global constant $\frac{1}{3}$ used in `#6570` and `#7196` to the sharp constant $\frac{1}{8}$. Combined with an exact rational 18D $\chi^2$ Chernoff tail integral ($e^9$ cancels identically!), we prove $b^2 \mathbb{E}[D^4] \le 3599974604/4782969 \approx 752.665260$ and reduce the explicit finite-$b$ remainder constant in $1 - \mu \le \frac{4v}{3b} + \frac{R}{b^2}$ for all $b \ge 1$ from `320/3` (`#6570`) and `190/3` (`#7196`) to **`157/10 = 15.70`** (**4.04× tighter than `#7196`, 6.79× tighter than `#6570`**), plus a new exact quadratic lower bound $1 - \mu \ge \frac{4v}{3b} + \frac{23}{36}(1 - \mu)^2$, and an Arb-certified self-consistent Markov+Chernoff bootstrap reaching **`R <= 290/48 ≈ 6.04`** asymptotically for $v \le 0.508$ (**10.5× tighter than `#7196`**).
4. **Exact $L = 1$ free-Maxwell obstructions and periodic scaling law (Theorem 4):** We compute the exact rational free-boundary lattice Maxwell weak-coupling limits $\lim_{b \to \infty} b(1 - f_1) = 1999/2835 \approx 0.705114638$ ($v_1^{\mathrm{Max}} = 1999/3780$) and $\lim_{b \to \infty} b(1 - f_1^+) = 2066161/3054492 \approx 0.676433594$ ($v_1^{+,\mathrm{Max}} = 2066161/4072656$). This proves unconditionally that `#7196`'s `L >= 1` odd-cube upper bound (`0.705121`) was already within `6.0e-6` of the mathematically unimprovable $L = 1$ ceiling (which our certificate approaches to `5.99e-7` in $b(1-f_1)$, `4.49e-7` in $v$), and our even-cube $L \ge 1$ upper bound is within `2.0e-4` (`1.50e-4` in $v$) of the unimprovable even $L = 1$ ceiling. On periodic tori $\mathbb{T}_M$ ($M \ge 2$), the exact Maxwell limit is $\lim_{b \to \infty} b(1 - p_M) = \frac{2}{3} - \frac{2}{3 M^4}$, matching He's `#7938` scaling exponent $M^{-4}$ with exact coefficient $-\frac{2}{3}$.

---

## 1. Setting and Notation

Work on the 4D unit hypercubic lattice $\mathbb{Z}^4$ with defining $SU(3)$ link matrices $U_e \in SU(3)$ on positively oriented edges $e = (x, x + e_\mu)$ ($\mu \in \{0, 1, 2, 3\}$), $U_{-e} = U_e^\dagger$, and product normalized Haar measure. For each unoriented elementary plaquette $p$, write $U_p$ for its oriented holonomy and $P_p = \frac{1}{3}\operatorname{Re}\operatorname{Tr} U_p$. The pure $SU(3)$ Wilson probability measure at coupling $b \ge 1$ ($\beta_W = 3b$) has density proportional to $\exp\bigl(b \sum_p \operatorname{Re}\operatorname{Tr} U_p\bigr)$, summed once per complete elementary plaquette in:

- **Odd origin-centered free cube** $\Lambda_L = [-L, L]^4$ ($L \ge 1$), symmetry group $B_4$ ($|B_4| = 384$) fixing $0$;
- **Even origin-adjacent free cube** $\Lambda_L^+ = [-L, L+1]^4$ ($L \ge 1$), symmetry group $B_4$ fixing $(\frac{1}{2}, \frac{1}{2}, \frac{1}{2}, \frac{1}{2})$;
- **Periodic torus** $\mathbb{T}_M = (\mathbb{Z}/M\mathbb{Z})^4$ ($M \ge 5$, either parity).

Fix the central spatial plaquette $p_0 = (0; 01)$ and write $f_L = \mathbb{E}_{\Lambda_L}[P_{p_0}]$, $f_L^+ = \mathbb{E}_{\Lambda_L^+}[P_{p_0}]$, and $p_M = \mathbb{E}_{\mathbb{T}_M}[P_{p_0}]$. Following `#6570` and `#7196`, define
$$
J(U) = \left(\frac{U - U^\dagger}{2i}\right)_0, \qquad F_p = \sqrt{b}\,J(U_p), \qquad (A, B) = \frac{1}{8}\mathbb{E}\operatorname{Tr}(AB),
$$
where the subscript $0$ subtracts $\frac{1}{3}\operatorname{Tr}(\cdot)\,I$. Let $\{B_a\}_{a=1}^8$ be a real trace-orthonormal basis of traceless Hermitian $3\times 3$ matrices ($\operatorname{Tr}(B_a B_c) = \delta_{ac}$), and write $v = (F_{p_0}, F_{p_0})$, $\mu = \mathbb{E}[P_{p_0}]$, $D = |I - U_{p_0}|_F$, and $\epsilon = b^{-1/2}$. Note $D^2 = 6(1 - P_{p_0})$ and $\mathbb{E}[|J(U_{p_0})|^2] = \frac{8}{b} v$. All constants $C, C'$ below are absolute and uniform in $L, M, b$.

---

## 2. Main Theorems

### Theorem 1 (Even-Side Free Cubes $\Lambda_L^+ = [-L, L+1]^4$)
There exists an absolute constant $C > 0$ such that for all $b \ge 1$:

1. **For all $L \ge 1$** (from exact global rational 1-cochain and exact `474x474` + `504x504` dual SDP certificates on the 100% reflection-covered hypercube $Q^+ = [-1, 2]^4$):
   $$
   0.497648204 - \frac{C}{\sqrt{b}} \le v_{\Lambda_L^+} \le 0.507475043 + \frac{C}{\sqrt{b}},
   $$
   $$
   0.663530939 - \frac{C}{\sqrt{b}} \le b(1 - f_L^+) \le 0.676633391 + \frac{C}{\sqrt{b}}.
   $$
2. **For all $L \ge 2$** (strengthened lower bound via Lemma 3.2 on $[-2, 3]^4$ with covered core $[-1, 2]^4$):
   $$
   v_{\Lambda_L^+} \ge 0.498160199 - \frac{C}{\sqrt{b}}, \qquad b(1 - f_L^+) \ge 0.664213599 - \frac{C}{\sqrt{b}}.
   $$

### Theorem 2 (Odd-Side Free Cubes $\Lambda_L = [-L, L]^4$)
There exists an absolute constant $C > 0$ such that for all $b \ge 1$:

1. **For all $L \ge 1$** (exact global rational 1-cochain optimum `878467685/1802775576` on $[-1, 1]^4$, and exact `123x123` + `126x126` dual SDP certificate on $[-1, 1]^4$):
   $$
   0.487286213 - \frac{C}{\sqrt{b}} \le v_{\Lambda_L} \le 0.528836428 + \frac{C}{\sqrt{b}},
   $$
   $$
   0.649714951 - \frac{C}{\sqrt{b}} \le b(1 - f_L) \le 0.705115238 + \frac{C}{\sqrt{b}}.
   $$
2. **For all $L \ge 2$** (strengthened lower bound via Lemma 3.2 on $[-2, 2]^4$ with covered core $[-1, 1]^4$):
   $$
   v_{\Lambda_L} \ge 0.493127268 - \frac{C}{\sqrt{b}}, \qquad b(1 - f_L) \ge 0.657503024 - \frac{C}{\sqrt{b}}.
   $$

### Corollary (Sharpened Free-vs-Periodic Comparison)
Combining Theorems 1–2 with He's `#7938` periodic estimate $|b(1 - p_M) - \frac{2}{3}| \le C_0(M^{-4} + b^{-1/2})$ ($M \ge 5$, both parities, $b \ge 1$), set $E_{M,b} = C'(M^{-4} + b^{-1/2})$. Then for all $M \ge 5$ and $b \ge 1$:

- On $\Lambda_L^+$ ($L \ge 1$): $b(f_L^+ - p_M) \in [-0.009967,\; +0.003136] \pm E_{M,b}$ (leading width `0.013102`, **22.5× tighter** than `#7196`'s `0.294842`).
- On $\Lambda_L^+$ ($L \ge 2$): $b(f_L^+ - p_M) \in [-0.009967,\; +0.002453] \pm E_{M,b}$ (leading width `0.012420`, **23.7× tighter** than `#7196`).
- On $\Lambda_L$ ($L \ge 1$): $b(f_L - p_M) \in [-0.038449,\; +0.016952] \pm E_{M,b}$ (leading width `0.055400`, vs `#7196`'s `0.055519`).
- On $\Lambda_L$ ($L \ge 2$): $b(f_L - p_M) \in [-0.038449,\; +0.009164] \pm E_{M,b}$ (leading width `0.047612`, **1.17× tighter** than `#7196`).

Omitting the $M^{-4}$ term, the same bounds hold for every pair of subsequential thermodynamic limits of $f_L$ (or $f_L^+$) and $p_M$ at fixed $b$, with no pressure-differentiability assumption.

### Theorem 3 (Exact $SU(3)$ Cayley–Hamilton Identity and Non-Asymptotic Finite-$b$ Enclosure)
1. **Exact pointwise identity:** For every $U \in SU(3)$ with $D = |I - U|_F$,
   $$
   |J(U)|^2 = D^2 - \frac{1}{8} D^4 + \frac{1}{6}(\operatorname{Im}\operatorname{Tr} U)^2.
   $$
   Hence globally on $SU(3)$,
   $$
   \frac{23}{216} D^4 \le \frac{1}{8} D^4\!\left(1 - \frac{D^2}{81}\right) \le D^2 - |J(U)|^2 \le \frac{1}{8} D^4,
   $$
   with the upper constant $\frac{1}{8}$ attained for every $U = \operatorname{diag}(e^{i\theta}, e^{-i\theta}, 1)$, $\theta \in [0, \pi]$.
2. **Exact rational 18D Chernoff tail and unconditional finite-$b$ bounds:** For every $b \ge 1$ and every reflection-covered plaquette (including $p_0$ in $\Lambda_L$, $\Lambda_L^+$, and $\mathbb{T}_M$),
   $$
   \mathbb{E}[D^4] \le \frac{M_4^{\mathrm{ex}}}{b^2}, \qquad M_4^{\mathrm{ex}} = 324 + \frac{2^{12}\cdot 10!}{18^9}\sum_{k=0}^{10}\frac{9^k}{k!} = \frac{3599974604}{4782969} \approx 752.665260,
   $$
   and consequently
   $$
   \frac{4v}{3b} + \frac{23}{36}(1 - \mu)^2 \le 1 - \mu \le \frac{4v}{3b} + \frac{M_4^{\mathrm{ex}}}{48 b^2} < \frac{4v}{3b} + \frac{157}{10 b^2}.
   $$
   In particular, using $0 \le v \le \mu \le 1$ and $v \ge \frac{4}{9}\mu^2$, for all $b \ge 1$,
   $$
   \max\!\left(1 - \frac{3}{b},\; 1 - \frac{4}{3b} - \frac{157}{10 b^2}\right) \le \mu \le \mu_{\mathrm{quad}}(b),
   $$
   where $\mu_{\mathrm{quad}}(b) \in [0, 1]$ is the smaller root of $\frac{23}{36}(1 - \mu)^2 - (1 - \mu) + \frac{16\mu^2}{27b} = 0$ (strictly sharper than $1 - \frac{16 L_b^2}{27 b}$). The lower bound beats $1 - 3/b$ already at $b = 10$ (vs $b = 39$ in `#7196` and $b = 65$ in `#6570`).
3. **Self-consistent Markov+Chernoff bootstrap:** Putting $\mu_2 = 6 b (1 - \mu) \le 8 v_{\mathrm{ub}} + M_4 / (8b)$ into $\mathbb{P}(b D^2 > t) \le \min(1, \mu_2 / t, (t/18)^9 e^{9 - t/2})$ yields Arb-certified finite-$b$ improvements: $M_4 \le 665$ ($R \le 13.86$) for $b \ge 16$; $M_4 \le 515$ ($R \le 10.73$) for $b \ge 100$; and asymptotically for $v \le 0.508$ (Theorem 1), $M_4 \le 290$ ($R \le 290/48 \approx 6.04$).

### Theorem 4 (Exact $L = 1$ Free-Maxwell Obstructions and Periodic Scaling)
1. For fixed finite $\Lambda_1 = [-1, 1]^4$ and $\Lambda_1^+ = [-1, 2]^4$, the exact free-boundary lattice Maxwell covariances satisfy
   $$
   v_1^{\mathrm{Max}} = \frac{1999}{3780} \approx 0.528835978836, \qquad \frac{4}{3} v_1^{\mathrm{Max}} = \frac{1999}{2835} \approx 0.705114638448,
   $$
   $$
   v_1^{+,\mathrm{Max}} = \frac{2066161}{4072656} \approx 0.507325195155, \qquad \frac{4}{3} v_1^{+,\mathrm{Max}} = \frac{2066161}{3054492} \approx 0.676433593540.
   $$
   In tree gauge on a fixed finite free box, standard compact-group Laplace expansion gives $\lim_{b \to \infty} b(1 - f_1) = 1999/2835$ and $\lim_{b \to \infty} b(1 - f_1^+) = 2066161/3054492$ (each exact free-Maxwell covariance satisfies all curl, Schwinger–Dyson, and reflection-positivity inequalities of Theorems 1–2, proving that beating `1999/2835` on $\Lambda_L$ or `2066161/3054492` on $\Lambda_L^+$ requires restricting to $L \ge 2$).
2. On every periodic torus $\mathbb{T}_M$ ($M \ge 2$), the exact Maxwell plaquette variance is
   $$
   v_{\mathbb{T}_M}^{\mathrm{Max}} = \frac{1}{M^4} \sum_{k \neq 0} \frac{\lambda_1(k) + \lambda_2(k)}{\lambda(k)} = \frac{1}{2} - \frac{1}{2 M^4}, \qquad \frac{4}{3} v_{\mathbb{T}_M}^{\mathrm{Max}} = \frac{2}{3} - \frac{2}{3 M^4}.
   $$

---

## 3. Proofs of Lemmas

### Lemma 3.1 (Complete Reflection Coverage of $Q^+ = [-1, 2]^4$ in $\Lambda_L^+ = [-L, L+1]^4$)
For every $L \ge 1$, every elementary plaquette $p = (x; i, j)$ contained in $Q^+ = [-1, 2]^4$ (all $864$ interior faces, $256$ vertices, $768$ edges, $432$ 3-cells, and $96$ interior Schwinger–Dyson edges) crosses a reflection symmetry hyperplane of $\Lambda_L^+ = [-L, L+1]^4$.

*Proof.* A plaquette $p = (x; i, j) \subset [-1, 2]^4$ has $(x_i, x_j) \in \{-1, 0, 1\}^2$. The reflection hyperplanes of $\Lambda_L^+$ (centered at $(\frac{1}{2}, \frac{1}{2}, \frac{1}{2}, \frac{1}{2})$) are:
- **Bond hyperplanes** $x_m = \frac{1}{2}$ (reflecting $x_m \mapsto 1 - x_m$), which cross $p$ whenever $x_i = 0$ or $x_j = 0$ (covering 5 of the 9 pairs: $(0, -1), (0, 0), (0, 1), (-1, 0), (1, 0)$);
- **Diagonal hyperplanes** $x_i = x_j$, which cross $p$ whenever $x_i = x_j$ (covering $(-1, -1)$ and $(1, 1)$);
- **Anti-diagonal hyperplanes** $x_i + x_j = 1$ (reflecting $(x_i, x_j) \mapsto (1 - x_j, 1 - x_i)$), which cross $p$ whenever $x_i + x_j = 0$ (covering $(-1, 1)$ and $(1, -1)$).

All 9 pairs in $\{-1, 0, 1\}^2$ are covered. For each crossing decomposition $U_p = X_p Y_p^\dagger$, the Gaussian feature factorization $k(X, Y) = e^{3b}\langle \phi_X, \phi_Y\rangle_{L^2(\mathbb{R}^{18})}$ and Cauchy–Schwarz (as in `#7196`, Lemma 3.1) yield the sub-Gaussian MGF bound
$$
\mathbb{E}\exp\!\bigl(u \cdot (X_p - Y_p)\bigr) \le \exp\!\left(\frac{|u|^2}{2b}\right) \qquad (\forall u \in \mathbb{R}^{18}),
$$
and hence $\|I - U_p\|_{L^q} \le C_q b^{-1/2}$ and $\|F_p\|_{L^q} \le C_q$ for every $p \subset Q^+$ and every fixed $q \ge 1$. $\square$

*(Remark: In odd cubes $\Lambda_L = [-L, L]^4$, the symmetry hyperplanes $x_i = x_j$ and $x_i + x_j = 0$ cover all 216 plaquettes of $Q_1 = [-1, 1]^4$ for all $L \ge 1$, since $(x_i, x_j) \in \{-1, 0\}^2$ satisfies either $x_i = x_j$ or $x_i + x_j = -1$.)*

### Lemma 3.2 (Exact Vertex- and Tree-Cluster Pointwise Second-Derivative Bound)
Let $T$ be any spanning tree of $\mathbb{Z}^4$ rooted at $0$ (in our certificates, ordered coordinate paths moving along axis $0$, then $1$, then $2$, then $3$). For each vertex $x$, let $g_x$ be the ordered path product along $T$ from $0$ to $x$, and fix a traceless Hermitian matrix $B$ with $\operatorname{Tr}(B^2) = 1$. Let $c: E(\mathbb{Z}^4) \to \mathbb{R}$ be any finitely supported 1-cochain, and define $V_c$ on each positively oriented link $L_e = U_{(x, x+e_\mu)}$ by
$$
V_c L_e = i c_e B_x L_e, \qquad B_x := g_x^\dagger B g_x.
$$
Then:
1. $\operatorname{div} V_c \equiv 0$ identically on $SU(3)^E$, and $V_c B_x \equiv 0$ identically for every vertex $x$.
2. For **every** elementary plaquette $q = (v_0; i, j)$ ($i < j$) with vertices $v_0, v_1 = v_0 + e_i, v_2 = v_0 + e_i + e_j, v_3 = v_0 + e_j$ and boundary edges $L_0 = U_{(v_0, v_1)}, L_1 = U_{(v_1, v_2)}, L_2 = U_{(v_3, v_2)}, L_3 = U_{(v_0, v_3)}$ (signed values $s_0 = +c_0, s_1 = +c_1, s_2 = -c_2, s_3 = -c_3$), partition the four vertex-slot assignments $\{(\text{slot } 0, v_0), (\text{slot } 1, v_1), (\text{slot } 2, v_3), (\text{slot } 3, v_0)\}$ according to the connected components $\mathcal{C}$ of the subgraph $(\{v_0, v_1, v_2, v_3\},\, \partial q \cap T)$. Then **pointwise and unconditionally for all $U \in SU(3)^E$**:
   $$
   -V_c^2 \operatorname{Re}\operatorname{Tr} U_q \le \left(\sum_{C \in \mathcal{C}} \left|\sum_{k \in C} s_k\right|\right)^2.
   $$

*Proof.* (1) For any positive edge $e = (x, y)$ ($y = x + e_\mu$), if $e \notin T$ or if $e \in T$ with $y$ the child of $x$, then $g_x$ avoids $e$, so $V_c L_e = i c_e B_x L_e$ is independent of $L_e$ in its left-invariant coefficient. If $e \in T$ with $x$ the child of $y$, then $g_x = g_y L_e^{-1}$, the outward edge is $(y, x)$ with link $L_e^{-1}$ and coefficient $-c_e$, and differentiating $L_e^{-1}$ via $V_c(L_e^{-1}) = -i c_e B_y L_e^{-1}$ gives
$$
V_c L_e = -L_e V_c(L_e^{-1}) L_e = i c_e L_e B_y = i c_e L_e (g_y^\dagger B g_y) = i c_e (g_y L_e^{-1})^\dagger B (g_y L_e^{-1}) L_e = i c_e B_x L_e,
$$
which again agrees identically with $V_c L_e = i c_e B_x L_e$ and has zero partial Haar divergence since $g_y$ avoids $e$. Hence $\operatorname{div} V_c \equiv 0$ everywhere. By induction on tree depth, $V_c g_z = i \Phi(z) B g_z$ where $\Phi(z)$ is the signed sum of $c$ along $\operatorname{path}_T(0 \to z)$ (for the reversed case $g_x = g_y L_e^{-1}$, $V_c g_x = i\Phi(y) B g_x - i c_e B g_x = i(\Phi(y) - c_e) B g_x = i\Phi(x) B g_x$), and therefore $V_c B_z = (-i\Phi(z) g_z^\dagger B) B g_z + g_z^\dagger B (i\Phi(z) B g_z) = 0$ identically for every vertex $z$.

(2) Differentiating $U_q = L_0 L_1 L_2^{-1} L_3^{-1}$ yields
$$
V_c U_q = i c_0 B_{v_0} U_q + i c_1 L_0 B_{v_1} L_1 L_2^{-1} L_3^{-1} - i c_2 L_0 L_1 L_2^{-1} B_{v_3} L_3^{-1} - i c_3 U_q B_{v_0}.
$$
By cyclicity of trace, $B_{v_0}$ on the right of $L_3^{-1}$ sits directly adjacent to $B_{v_0}$ on the left of $L_0$, so slots $0$ and $3$ always share vertex $v_0$ and merge into $i(c_0 - c_3) B_{v_0}$ with zero error. Moreover, along **any** tree edge $(u, w) \in \partial q \cap T$ with link $L = U_{(u, w)}$ (regardless of whether $u$ or $w$ is closer to $0$), we have $g_w = g_u L$ and hence $B_u L = L B_w$ identically for all $U$. Sliding each insertion along its connected component $C$ of $\partial q \cap T$ to a chosen representative vertex $r_C \in C$ combines all insertions in $C$ into a single insertion $i \gamma_C B_{r_C}$, where $\gamma_C = \sum_{k \in C} s_k$. (For the single case where $L_1, L_2 \in T$ and $L_0, L_3 \notin T$, slot $1$ slides past $L_1$ to $v_2$ and slot $2$ slides past $L_2^{-1}$ to $v_2$, meeting at the exact same position between $L_1$ and $L_2^{-1}$!) Differentiating a second time with $V_c B_{r_C} = 0$ yields
$$
-V_c^2 \operatorname{Re}\operatorname{Tr} U_q = \sum_{C, C' \in \mathcal{C}} \gamma_C \gamma_{C'} \operatorname{Re}\operatorname{Tr}\bigl(W_1 B_{r_C} W_2 B_{r_{C'}}\bigr) \le \sum_{C, C' \in \mathcal{C}} |\gamma_C|\,|\gamma_{C'}|\,\|B_{r_C}\|_F \|B_{r_{C'}}\|_F = \left(\sum_{C \in \mathcal{C}} |\gamma_C|\right)^2,
$$
using unitarity of $W_1, W_2$ and $\|B_{r_C}\|_F = \|B\|_F = 1$. $\square$

*(Remark: In `verify_certificate.py`, Lemma 3.2 is also stress-tested numerically across all $15$ non-cyclic spanning-tree subsets of $\partial q$ on random $SU(3)$ link configurations, with max violation `-1.104e-04 < 0`.)*

### Lemma 3.3 (Certified Strict Positive Definiteness via Rump Congruence)
Let $Y \in \mathbb{Z}^{n \times n}$ be symmetric, and let $R, R_{\mathrm{inv}} \in \mathbb{Q}^{n \times n}$ be exact dyadic matrices (parsed losslessly from IEEE-754 `float64`). If rigorous interval matrix arithmetic certifies
$$
e_{\mathrm{inv}} := \|R R_{\mathrm{inv}} - I\|_\infty < 1 \qquad \text{and} \qquad e_m := \|R_{\mathrm{inv}}^T Y R_{\mathrm{inv}} - I\|_\infty < 1,
$$
then $Y$ is strictly positive definite ($Y \succ 0$).

*Proof.* If $R_{\mathrm{inv}} v = 0$, then $\|v\|_\infty = \|(R R_{\mathrm{inv}} - I) v\|_\infty \le e_{\mathrm{inv}} \|v\|_\infty < \|v\|_\infty$, so $v = 0$; hence $R_{\mathrm{inv}}$ is invertible. Put $M = R_{\mathrm{inv}}^T Y R_{\mathrm{inv}}$, which is symmetric and satisfies $\|M - I\|_\infty \le e_m < 1$. By Gershgorin's circle theorem, every eigenvalue of $M$ lies in $[1 - e_m, 1 + e_m] \subset (0, \infty)$, so $M \succ 0$. For any nonzero $x \in \mathbb{R}^n$, setting $w = R_{\mathrm{inv}}^{-1} x \neq 0$ gives $x^T Y x = w^T M w > 0$. $\square$

---

## 4. Proofs of Theorems 1–4

### Proof of Lower Bounds in Theorems 1 and 2
Set $D_c = -\sqrt{b}\,V_c S$ for a real 1-cochain $c$ supported on $E([lo, hi]^4)$ inside a box $[lo, hi]^4$ containing a fully reflection-covered core $Q_{\mathrm{cov}} = [cov_{lo}, cov_{hi}]^4$ (namely $Q_{\mathrm{cov}} = [-1, 2]^4$ for $\Lambda_L^+$ and $Q_{\mathrm{cov}} = [-1, 1]^4$ for $\Lambda_L$). By Haar integration by parts ($\operatorname{div} V_c = 0$),
$$
\mathbb{E}[D_c^2] = \sum_{q \text{ touching } E([lo, hi]^4)} \bigl(-\mathbb{E}[V_c^2 \operatorname{Re}\operatorname{Tr} U_q]\bigr).
$$
- For every plaquette $q \subset Q_{\mathrm{cov}}$, Lemma 3.1 gives $\|I - U_p\|_{L^q} \le C_q b^{-1/2}$ on all $p \subset Q_{\mathrm{cov}}$. Sorting every edge of $q$ into $T$ via elementary face swaps inside $Q_{\mathrm{cov}}$ gives $\|I - g_x U_e g_y^\dagger\|_{L^q} \le C'_q b^{-1/2}$, and hence $-\mathbb{E}[V_c^2 \operatorname{Re}\operatorname{Tr} U_q] = (dc)_q^2 + O_c(b^{-1/2})$.
- For every plaquette $q \not\subset Q_{\mathrm{cov}}$, Lemma 3.2 gives $-\mathbb{E}[V_c^2 \operatorname{Re}\operatorname{Tr} U_q] \le \bigl(\sum_{C \in \mathcal{C}_q} |\gamma_C|\bigr)^2$ **pointwise and unconditionally** (reducing to $(dc)_q^2$ whenever $q$ touches only one active edge).

Likewise, $\mathbb{E}[D_c \operatorname{Tr}(B F_{p_0})] = (dc)_{p_0} + O_c(b^{-1/2})$ since $p_0 \subset Q_{\mathrm{cov}}$. Cauchy–Schwarz averaged over $a = 1, \dots, 8$ gives
$$
v \ge \frac{(dc)_{p_0}^2}{\sum_{q \subset Q_{\mathrm{cov}}} (dc)_q^2 + \sum_{q \not\subset Q_{\mathrm{cov}}} \bigl(\sum_{C \in \mathcal{C}_q} |\gamma_C|\bigr)^2} - O_c(b^{-1/2}).
$$
Exact `fractions.Fraction` evaluation of the four integer certificates in `data/certs_1cochain.json` (expanded by the stabilizer of $p_0$ in $B_4$; dropping $x_2 \leftrightarrow x_3$ for the $L \ge 2$ certificates to align with the ordered tree $(0, 1, 2, 3)$) yields:
- `even_q12_lb` ($[-1, 2]^4$, all $L \ge 1$, 52 orbit variables): exact global optimum `0.497648205433`, rounded integer certificate `v >= 0.497648204665`, `4/3 * v >= 0.663530939554`.
- `even_q23_lb` ($[-2, 3]^4$, $Q_{\mathrm{cov}} = [-1, 2]^4$, all $L \ge 2$, 504 orbit variables): `v >= 0.498160199645`, `4/3 * v >= 0.664213599527`.
- `odd_q1_lb` ($[-1, 1]^4$, all $L \ge 1$, 24 orbit variables): exact global optimum `878467685/1802775576 = 0.487286213933`, rounded integer certificate `v >= 0.487286213687`, `4/3 * v >= 0.649714951582`.
- `odd_q2_lb` ($[-2, 2]^4$, $Q_{\mathrm{cov}} = [-1, 1]^4$, all $L \ge 2$, 300 orbit variables): `v >= 0.493127268411`, `4/3 * v >= 0.657503024547`. $\square$

### Proof of Upper Bounds in Theorems 1 and 2
- **Even free cubes $\Lambda_L^+$ ($Q^+ = [-1, 2]^4$, 100% reflection-covered by Lemma 3.1):** Under the $B_4$ symmetry fixing $(\frac{1}{2}, \frac{1}{2}, \frac{1}{2}, \frac{1}{2})$, the $864$ interior faces form $9$ face orbits and $1{,}188$ nonzero inner-product pair orbits $x \in \mathbb{R}^{1188}$. All $432$ elementary 3-cell Bianchi curls $(dF)_c = O_{L^2}(b^{-1/2})$ and all $96$ interior edge Schwinger–Dyson equations $(F_q, d^* F(e)) = d_{qe} + O(b^{-1/2})$ hold completely inside $Q^+$. We form two reflection-positivity Gram matrices (with error $-O(b^{-1/2}) I$):
  1. **Diagonal reflection** $\theta_{\mathrm{diag}}: x_0 \leftrightarrow x_1$ (first side $x_0 \ge x_1$): $48$ crossing $01$-faces with $x_0 = x_1 \in \{-1, 0, 1\}$ (rooted on the fixed plane $x_0 = x_1$ and transported to $0$ strictly inside $\{x_0 = x_1\} \cap Q^+$) plus $426$ first-side faces $\implies M_{\mathrm{diag}}(x) \in \mathbb{R}^{474 \times 474}$.
  2. **Bond reflection** $\theta_{\mathrm{bond}}: x_0 \mapsto 1 - x_0$ (first side $x_0 \ge 1$): gauge-fixing crossing links $((0, y) \to (1, y))$ to $I$ identifies $(0, y)$ and $(1, y)$; the $144$ crossing $0j$-faces ($x_0 = 0$) are transported along $x_0 = 1$ (and its reflection along $x_0 = 0$) to $(1, 0, 0, 0)$, with $\langle W_p, W_q\rangle = \delta_{pq} - (F_p, F_q) + O(b^{-1/2})$, $\langle W_p, [A]\rangle = (F_p, A) + O(b^{-1/2})$, and $\langle [A], [D]\rangle = (A, \theta_{\mathrm{bond}} D) + O(b^{-1/2})$ for the $360$ first-side faces $\implies M_{\mathrm{bond}}(x) \in \mathbb{R}^{504 \times 504}$.
  Notice that for every crossing face $p$ and first-side face $A$, using $g_y^{(1)}$ on side $x_0 \ge 1$ and $g_y^{(0)} = \theta_{\mathrm{bond}} g_y^{(1)}$ on side $x_0 \le 0$ keeps the shifted Gaussian feature $\langle \phi_{e^{iu\epsilon \tilde{B}_1} X_1}, \phi_{e^{iv\epsilon \tilde{B}_0} X_0}\rangle$ strictly factorized across the cut, while $g_y^{(1)} = g_y^{(0)} + O_{L^4}(b^{-1/2})$ by crossing plaquettes inside $Q^+$.
  Our certificate `data/cert_even_q12_ub.json.gz` (`489 KB`) supplies exact integer matrices $Y_d \in \mathbb{Z}^{474\times 474}$, $Y_b \in \mathbb{Z}^{504\times 504}$, exact scale $S_2 = 2 \times 10^9$, and $875$ exact integer multipliers $\lambda_{\mathrm{raw}}$ paired with explicit generator tags (`curl` or `sd` completely inside $Q^+$). `verify_certificate.py` verifies exact integer dual stationarity (residual identically `0` on all $1{,}188$ orbits), exact objective `v <= 0.507475043000` (`4/3 * v <= 0.676633390667`), and strict positive definiteness via Lemma 3.3 (`e_inv <= 2.87e-13`, `e_m <= 3.64e-11`).

- **Odd free cubes $\Lambda_L$ ($Q_1 = [-1, 1]^4$, 100% reflection-covered):** Using the $93$ nonzero $B_4$ pair orbits, $M_{\mathrm{diag}} \in \mathbb{R}^{123 \times 123}$ ($18 + 105$), $M_{\mathrm{site}} \in \mathbb{R}^{126 \times 126}$ ($x_0 \ge 0$), and $54$ explicit `curl`/`sd` generator equations, `data/cert_odd_q1_ub.json.gz` (`23 KB`) certifies exact integer residual `0` on all $93$ orbits, `v <= 0.528836428000` (`4/3 * v <= 0.705115237333`), and strict PD via Lemma 3.3 (`e_inv <= 1.17e-12`, `e_m <= 4.65e-09`). $\square$

### Proof of Theorem 3
1. For any $U \in SU(3)$, let $\lambda_1, \lambda_2, \lambda_3$ be its eigenvalues ($|\lambda_j| = 1$, $\lambda_1 \lambda_2 \lambda_3 = 1$), and write $\operatorname{Tr} U = r + i m$ ($r, m \in \mathbb{R}$). Since $\sum_j \lambda_j^{-1} = \overline{\operatorname{Tr} U} = r - i m$, Newton's identity yields
   $$
   \operatorname{Tr}(U^2) = (r + i m)^2 - 2(r - i m) \implies \operatorname{Re}\operatorname{Tr}(U^2) = r^2 - m^2 - 2r.
   $$
   Substituting into $|J(U)|^2 = \frac{1}{4}\bigl(6 - 2\operatorname{Re}\operatorname{Tr}(U^2)\bigr) - \frac{1}{3} m^2$ and $D^2 = 6 - 2r$ gives
   $$
   |J(U)|^2 = \frac{3 - r^2 + 2r}{2} + \frac{1}{6} m^2 = D^2 - \frac{1}{8} D^4 + \frac{1}{6}(\operatorname{Im}\operatorname{Tr} U)^2.
   $$
   Writing $\lambda_j = e^{i\theta_j}$ with $\theta_1 + \theta_2 + \theta_3 = 0$ and $d_j = 2\sin(\theta_j/2)$, the exact half-angle identity $m = \sum_j \sin\theta_j = -4\prod_j \sin(\theta_j/2) = -\frac{1}{2} d_1 d_2 d_3$ and AM–GM give
   $$
   m^2 = \frac{1}{4} d_1^2 d_2^2 d_3^2 \le \frac{1}{4}\left(\frac{D^2}{3}\right)^3 = \frac{D^6}{108}.
   $$
   Since $D^2 \le 12$ on $SU(3)$, $D^2 - |J(U)|^2 = \frac{1}{8} D^4 - \frac{1}{6} m^2 \ge \frac{1}{8} D^4(1 - D^2/81) \ge \frac{23}{216} D^4$. Equality in the upper bound holds iff $m = 0$, e.g. $U = \operatorname{diag}(e^{i\theta}, e^{-i\theta}, 1)$.
2. Put $W = \sqrt{b}(X_{p_0} - Y_{p_0}) \in \mathbb{R}^{18}$, so $|W|^2 = b D^2$ and $\mathbb{E}[e^{u \cdot W}] \le e^{|u|^2/2}$ for all $u \in \mathbb{R}^{18}$. For any $\alpha \in (0, 1)$, let $G \sim \mathcal{N}(0, I_{18})$ be independent of $W$; by Tonelli's theorem,
   $$
   \mathbb{E}\!\left[e^{\alpha |W|^2 / 2}\right] = \mathbb{E}_G\,\mathbb{E}_W\!\left[e^{\sqrt{\alpha} G \cdot W}\right] \le \mathbb{E}_G\!\left[e^{\alpha |G|^2 / 2}\right] = (1 - \alpha)^{-9}.
   $$
   For every $t > 18$, Markov's inequality with $\alpha = 1 - 18/t \in (0, 1)$ gives $\mathbb{P}(|W|^2 > t) \le (t/18)^9 e^{9 - t/2}$. Integrating $\mathbb{E}[|W|^4] = \int_0^\infty 2t\,\mathbb{P}(|W|^2 > t)\,dt$ with the substitution $u = t/2$ cancels $e^9$ identically:
   $$
   b^2 \mathbb{E}[D^4] \le \int_0^{18} 2t\,dt + \frac{2^{12}}{18^9} e^9 \int_9^\infty u^{10} e^{-u}\,du = 324 + \frac{2^{12}\cdot 10!}{18^9}\sum_{k=0}^{10}\frac{9^k}{k!} = \frac{3599974604}{4782969} < 752.666.
   $$
   Dividing by $6 \times 8 = 48$ gives $M_4^{\mathrm{ex}}/48 \approx 15.680526 < 157/10$. On the lower side, Jensen's inequality gives $\mathbb{E}[D^4] \ge \mathbb{E}[D^2]^2 = 36(1 - \mu)^2$, so $\frac{1}{6}\cdot \frac{23}{216}\cdot 36(1 - \mu)^2 = \frac{23}{36}(1 - \mu)^2$.
3. Whenever $\mu_2 \ge 6b(1-\mu)$ satisfies $\mu_2 < t_1$ with $t_1 \ge 18$, $\mathbb{P}(|W|^2 > t) \le \min(1, \mu_2/t)$ on $[0, t_1]$ and $\le (t/18)^9 e^{9-t/2}$ on $[t_1, \infty)$, yielding the elementary upper bound
   $$
   M_4 \le 2\mu_2 t_1 - \mu_2^2 + \frac{2^{12}\cdot 10!}{18^9} e^{9 - t_1/2}\sum_{k=0}^{10}\frac{(t_1/2)^k}{k!}.
   $$
   Since $\mu_2 = 6b(1 - \mu) \le 8v_{\mathrm{ub}} + M_4/(8b)$, substituting $M_4 = M_4^*$ and verifying $\mathrm{RHS} \le M_4^*$ in 50-dps Arb arithmetic certifies the stated bootstrap constants (`b >= 16, v <= 1: M4 <= 665, t1 = 26`; `b >= 100, v <= 1: M4 <= 515, t1 = 29`; `asymp, v <= 0.508: M4 <= 290, t1 = 33`). $\square$

### Proof of Theorem 4
On any finite free cube $\Lambda$, the Gaussian Maxwell covariance of the central plaquette is
$$
v_\Lambda^{\mathrm{Max}} = \sup_{c \in \mathbb{R}^{E(\Lambda)}} \frac{(dc)_{p_0}^2}{\sum_{q \subset \Lambda} (dc)_q^2}.
$$
Exact `python-flint` rational linear solves of the $B_4$-reduced normal equations yield $1999/3780$ on $\Lambda_1 = [-1, 1]^4$ (24 variables, rank 15) and $2066161/4072656$ on $\Lambda_1^+ = [-1, 2]^4$ (52 variables, rank 42). Both are cross-checked independently to $< 10^{-11}$ by sparse conjugate gradient on $d^T d A = d^T u_{p_0}$ in `verify_certificate.py`. On $\mathbb{T}_M$ ($M \ge 2$), the $4$ coordinate axes are symmetric on every nonzero Fourier mode $k \neq 0$, so $\sum_{i < j} \frac{\lambda_i + \lambda_j}{\lambda} = 3$, giving $\frac{\lambda_1 + \lambda_2}{\lambda} = \frac{1}{2}$ after averaging over the 6 planes and hence $v_{\mathbb{T}_M}^{\mathrm{Max}} = \frac{M^4 - 1}{2 M^4} = \frac{1}{2} - \frac{1}{2 M^4}$. $\square$

---

## 5. Quantitative Comparison Table

| Quantity | `#6570` (Titov) | `#7196` (Sun) | **This work** | Improvement over `#7196` |
|---|---:|---:|---:|---|
| $b(1-f_L^+)$ lower, $[-L,L+1]^4$, $L\ge 1$ | `16/27 ≈ 0.592593` | `0.649602` | **`0.663531`** | **5.44×** closer to `2/3` |
| $b(1-f_L^+)$ lower, $[-L,L+1]^4$, $L\ge 2$ | `16/27 ≈ 0.592593` | `0.649602` | **`0.664214`** | **6.96×** closer to `2/3` |
| $b(1-f_L^+)$ upper, $[-L,L+1]^4$, $L\ge 1$ | `60/61 ≈ 0.983607` | `17/18 ≈ 0.944444` | **`0.676633`** | **27.9×** closer to `2/3` |
| $[-L,L+1]^4$ window width ($L\ge 1$ / $L\ge 2$) | `0.391014` | `0.294842` | **`0.013102` / `0.012420`** | **22.5× / 23.7×** tighter |
| $b(1-f_L)$ lower, $[-L,L]^4$, $L\ge 1$ | `16/27 ≈ 0.592593` | `0.649602` | **`0.649715`** (exact `[-1,1]^4` opt) | Strictly tighter |
| $b(1-f_L)$ lower, $[-L,L]^4$, $L\ge 2$ | `16/27 ≈ 0.592593` | `0.649602` | **`0.657503`** | **1.86×** closer to `2/3` |
| $b(1-f_L)$ upper, $[-L,L]^4$, $L\ge 1$ | `60/61 ≈ 0.983607` | `0.705121` | **`0.705115`** (`5.99e-7` from `1999/2835`) | **10.0×** closer to $L=1$ wall |
| $[-L,L]^4$ window width ($L\ge 2$) | `0.391014` | `0.055519` | **`0.047612`** | **1.17×** tighter |
| Finite-$b$ remainder $R$ ($b\ge 1$) | `320/3 ≈ 106.67` | `190/3 ≈ 63.33` | **`157/10 = 15.70`** | **4.04×** (`6.79×` vs `#6570`) |
| Bootstrap $R$ (asymp., $v \le 0.508$) | `106.67` | `63.33` | **`290/48 ≈ 6.04`** | **10.5×** (`17.7×` vs `#6570`) |
| First $b$ beating $1 - 3/b$ | `b = 65` | `b = 39` | **`b = 10`** | **3.9×** earlier |

### Finite-Volume Free-Boundary Lattice Maxwell Values (`src/free_maxwell_exact.py`)

| Geometry | Side $S$ | $v^{\mathrm{Max}}$ | $\lim_{b\to\infty} b(1 - P_{p_0})$ | Offset from $2/3$ |
|---|---:|---:|---:|---:|
| Odd $\Lambda_1 = [-1,1]^4$ | 3 | `1999/3780 = 0.528835978836` | `1999/2835 = 0.705114638448` | `+3.845e-02` |
| Even $\Lambda_1^+ = [-1,2]^4$ | 4 | `2066161/4072656 = 0.507325195155` | `2066161/3054492 = 0.676433593540` | `+9.767e-03` |
| Odd $\Lambda_2 = [-2,2]^4$ | 5 | `0.501992330356` | `0.669323107141` | `+2.656e-03` |
| Even $\Lambda_2^+ = [-2,3]^4$ | 6 | `0.500844007366` | `0.667792009822` | `+1.125e-03` |
| Odd $\Lambda_3 = [-3,3]^4$ | 7 | `0.500376857308` | `0.667169143078` | `+5.025e-04` |
| Even $\Lambda_3^+ = [-3,4]^4$ | 8 | `0.500216411845` | `0.666955215793` | `+2.885e-04` |
| Periodic $\mathbb{T}_M$ ($M \ge 2$) | $M$ | $1/2 - 1/(2M^4)$ | $2/3 - 2/(3M^4)$ | $-2/(3M^4)$ |

---

## 6. Reproducibility and Verification

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 -B verify_certificate.py --tamper
```
- Requires Python 3 with `numpy`, `scipy`, `sympy`, and `python-flint`.
- Rejects `-O` with exit code `2`.
- Rebuilds every lattice, $B_4$ group, pair orbit, curl/SD equation, reflection Gram matrix, and spanning tree from scratch; uses platform-independent explicit `curl`/`sd` generator tags with pure integer multipliers (no `qr` row-order dependence).
- Passes `ALL_CHECKS_PASSED` with byte-identical output across double runs and remote fresh clone, and rejects **`14/14`** tamper tests (`T1..T14`).

---

## 7. Honest Scope and Remaining Open Questions

This submission is strictly a **partial result** on YM-C9. It does **not** prove convergence of $f_L$ or $f_L^+$ at fixed finite $b$, does **not** close the remaining $O(1/b)$ gap between free-cube central plaquettes and $\frac{2}{3}$ (leaving widths `0.0131` on $\Lambda_L^+$ for $L \ge 1$, `0.0124` for $L \ge 2$, and `0.0476` on $\Lambda_L$ for $L \ge 2$), and does **not** claim absence of phase transitions, mass gap, or continuum construction. An optional ISO C++17 4D pure $SU(3)$ Metropolis/overrelaxation cross-check (`src/su3_mc.cpp`, compiling cleanly under `-O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror`) is bundled for independent numerical experimentation; no Monte Carlo results are claimed in Theorems 1–4.
