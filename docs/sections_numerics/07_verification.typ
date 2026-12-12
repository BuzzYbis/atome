#import "../common/template.typ": *
#import "../common/notation.typ": *

= Verification, Validation & Regression Test Matrix <sec:num-vv>

This chapter defines the mathematical code verification tests, solver self-consistency checks, quantitative benchmark acceptance criteria, and the cross-document traceability matrix linking ATOME-SPEC-01 and ATOME-SPEC-02.

== Code Verification: Method of Manufactured Solutions (MMS) <sec:num-mms>

To verify bug-free discretization of all spatial and temporal operators independently of physical benchmark uncertainties, the CI regression suite executes automated *Method of Manufactured Solutions (MMS)* convergence sweeps across four successively refined meshes ($h, h/2, h/4, h/8$) and time steps ($Delta t, (Delta t)/2, (Delta t)/4, (Delta t)/8$):

1. *#SP3 & Marshak/Dirichlet Boundary Operator:* Prescribe smooth manufactured fields using Cartesian coordinates $(x, y, z)$ on `Hex2D`/`HexZ` and axisymmetric coordinates $(r, z)$ satisfying $lr(pdv(, r) bar)_(r=0) = 0$ (e.g., $phi0hatg(g)^"MMS" (r, z) = 1 + 0.3 cos(pi r / R_"max") sin(pi z / H)$) on `RZ`, with spatially varying $D0g(g)(rvec), D2g(g)(rvec)$. Substituting into Document 1, Eq. (2.5) and Eq. (2.20) yields analytical volumetric forcing $Q_"MMS"$ and boundary forcing $g_"MMS"$ (applied via `BoundaryCond::MmsFlux`), verifying observed spatial convergence order $p_"obs" = log_2 (norm(e_h)_2 / norm(e_(h/2))_2) >= 1.95$ ($O(h^2)$).
2. *1D Radial Fuel Pin TDMA Solver:* Manufacture a *piecewise* smooth profile $T^"MMS" (r, t)$ across pellet $[R_"in", R_"fo"]$ and cladding $[R_"ci", R_"co"]$ satisfying $lr(pdv(T^"MMS", r) bar)_(r=R_"in") = 0$ (e.g., $(r^2 - R_"in"^2)^2$) and the exact Robin gap jump Document 1, Eq. (5.11) at $r = R_"fo", R_"ci"$, confirming $O(Delta r^2)$ spatial and $O(Delta t^2)$ Crank--Nicolson temporal convergence.
3. *1D Axial Sodium Channel Advection--Conduction:* Manufacture $Tcool^"MMS" (z, t) = Tin + Delta T sin(pi z / (2 H)) (1 + 0.1 sin(omega t))$, confirming $O(Delta z)$ (first-order upwind advection) and $O(Delta z^2)$ in the central-conduction limit, plus exact momentum pressure-drop balance.
4. *Coupled Multiphysics Steady-State & Transient:* Verify combined $O(h, Delta t)$ convergence when first-order upwind advection and Backward Euler stepping (@eq:na-fvm) are active, and $O(h^2, Delta t^2)$ convergence in the conduction-dominated / zero-flow limit when coupled with Crank--Nicolson fuel-pin conduction and Direct BDF-2 neutronics.

== Solver Mathematical Cross-Checks <sec:num-crosschecks>

Every release build must pass six automated mathematical invariant checks (@tab:math-invariants):

#figure(
  table(
    columns: (1.3fr, 1.5fr, 1.2fr),
    [*Invariant Test*], [*Verification Procedure*], [*Pass Threshold*],
    [*#SP3 $arrow.r$ #P1 Exact Limit*], [Compare `TransportSP3` ($phi_(2,g) := 0$, Eq. 2 disabled) vs. `DiffusionP1` using matched Krylov solver at tight $10^(-13)$ inner tolerance], [$norm(Phi_"SP3|P1" - Phi_"P1")_infinity / norm(Phi_"P1")_infinity < 10^(-12)$],
    [*Discrete Adjoint Consistency*], [Verify eigenvalue agreement $abs(keffAdj - keff)$, adjoint residual $norm((Mmat^T - 1/keff Fmat^T) PhiAdj)_2 / norm(Fmat^T PhiAdj)_2$, and higher-mode biorthogonality $inner(PhiAdj_m, Fmat Phi_n) = 0$ ($m != n$)], [$abs(Delta keff) < 10^(-7)$ ($< 10^(-12)$ verif.); res. $< 10^(-8)$; biorthog. $< 10^(-10)$],
    [*Null Transient Conservation*], [Run PCQM (@alg:pcqm) and Direct BDF-2 (@eq:direct-bdf2) in verification mode ($10^(-13)$-converged steady state, $1/k_0$-normalized fission, $abs(rho_0) << 10^(-12)$, $T_"irr" -> infinity$ equilibrium decay heat or fixed TH) for $100$ steps at $rho = 0$], [$max_t abs(p(t) - 1) < 10^(-10)$; $max_t abs(P(t)/P(0) - 1) < 10^(-10)$],
    [*CRAM-16 Closed-Chain Conservation*], [Integrate a closed $beta^-$ / $(n,gamma)$ transmutation chain (no $alpha$-decay or fission) over $10^7 thin "s"$ and check $abs(sum_k N_k (t) - sum_k N_k (0)) / abs(sum_k N_k (0))$], [$< 10^(-13)$],
    [*PCQM vs. Direct BDF-2*], [Simulate fast super-prompt-critical rod-ejection ($1.15$ \$) transient using PCQM (@alg:pcqm) and Direct BDF-2 (@eq:direct-bdf2)], [Peak power error $< 0.5\%$; energy $< 0.2\%$],
    [*Global Steady Energy Balance*], [Check $abs(sum_c mdot_c (h_("out",c) - h_("in",c)) - P_"th") / abs(P_"th")$ using conservative enthalpy form @eq:na-fvm and $10^(-13)$ TH tolerance], [$< 10^(-12)$],
  ),
  caption: [Mandatory solver mathematical self-consistency checks.],
) <tab:math-invariants>

== Deductive Formal Verification (Creusot / Why3) <sec:num-creusot>

To complement floating-point MMS sweeps and analytical benchmarks, Service B isolates all discrete indexing, encoding, mesh-topology, lookup-bracketing, and algebraic-invariant logic inside a pure Rust verification crate (`atome-kernel`) checked deductively with `cargo creusot` (`creusot-std` / Pearlite $arrow.r$ Why3 $arrow.r$ Z3 / Alt-Ergo / CVC5 SMT, replayed in CI via `cargo creusot --replay`). Service A enforces physical units and group-index directionality at compile time via OxCaml phantom types paired with QCheck property tests; its ENDF/GENDF ingestion layer is declared `portable`, so the OxCaml mode checker proves that the parallel parsing domains share no mutable state (data-race freedom by typing), and its parsing and validation kernels are statically checked allocation-free (`[@zero_alloc]`) on unboxed values. Continuous PDE convergence and empirical correlations remain governed by @sec:num-mms and @sec:num-acceptance. @tab:creusot-obligations locks the Creusot proof obligations proved so far: `C1`--`C14` enforced across implementation milestones `M1`--`M6`, `C15`--`C18` plus `C22` proved ahead of the full-core (`M7a`/`M7b`), subchannel (`M8a`) and GPU (`M8b`) milestones, whose reorderings, offset tables, hexagonal numbering and triangular-solve structures they guard, `C23` and `C25` proved with `M7a` for the 120° rotational sector model and the exact five-zone axial split, `C24` with the `M7b` nodal and `odCMFD` solvers, `C21` ahead of the `M8c` batched GPU layout, `C26`--`C27` with the `M7` performance pass that runs the coarse `odCMFD` problem on hexagon-aggregated nodes with slab-parallel `ILU(0)` sweeps, `C28` with the following pass for the `odCMFD` prolongation damping ladder that also gates convergence, `C29` with the `M8a` subchannel model (flat `SoA` offsets, `i32` CSR graphs, the 1D CUDA grid and the Cheng--Todreas closure domain), `C30` with the `M8b` device-resident `odCMFD` pass for the host-side checks run before each of its CUDA launches, and `C31` with the same pass for the current-consistent face couplings that keep every coarse `odCMFD` operator an M-matrix.

#[
  // The obligation table outgrew one page: let it break across pages.
  #show figure.where(kind: table): set block(breakable: true)
  #figure(
    table(
      columns: (0.7fr, 1.0fr, 1.3fr, 1.8fr),
      [*ID*], [*Milestone*], [*`atome-kernel` Module*], [*Creusot Proof Obligation*],
      [C1--C3], [M1], [`zai`, `interp`, `csr`], [Bijective `u32` `ZAI` encode/decode with zero overflow; sorted-axis bracket bounds `axis[i] <= x <= axis[i+1]`; monotonic CSR `indptr` & `indices < G`],
      [C4--C6], [M2], [`graph`, `bsr`, `marshak`], [Distinct in-bounds interior face cells & expansion topology invariance; panic-free symmetric BSR/CSR assembly; ghost `Real` Marshak $det(Kmat) >= 1$, SPD $Wmat Hmat_(g,i,b)$ & #P1 limit (backed by rational/`f64` tests)],
      [C7--C8], [M3], [`transpose`, `wielandt`], [CSR/BSR transpose `nnz` & index invariance + reverse group sweep bounds; Wielandt shift lower clamp $k_s >= k^((m)) + delta_"min"$],
      [C9--C10], [M4], [`bateman`, `cram_ctrl`], [Sparse Bateman index bounds ($< N_"nuc"$), ghost `Real` non-negative clamped $N_k >= 0$ & atom accounting; positive substep $h = (Delta t)/M_"sub" > 0$ & loop termination (backed by bounded Kani `f64` harnesses)],
      [C11--C13], [M5], [`tdma`, `channel`, `anderson`], [TDMA index panic-freedom & ghost `Real` positive pivots under weak diagonal dominance ($b_k' >= abs(c_k) > 0, thin b_(N_r)' > 0$, paired with `f64` runtime guard $b_k' > epsilon_"pivot"$); flow-reversal upwind index safety & $Tsat$ boiling alarm; ring-buffer $m_k = min(k, m_"AA")$],
      [C14], [M6], [`pcqm_ctrl`], [Adaptive $Delta t_"shape"$ clamp in $[Delta t_"min", Delta t_"max"]$, rejection halving termination ($Delta t_"shape" < Delta t_"min"$ exit in @alg:pcqm), and non-zero denominator guard $max(eta_Psi, 10^(-8)) > 0$],
      [C15], [M7a (ahead)], [`perm`], [Mutually inverse permutation pairs ($"inv"["perm"[i]] = i$, $"perm"["inv"[j]] = j$, entries in range) and total index maps ($"map"[c] < N_"targets"$): envelope reverse Cuthill--McKee reorderings and the transient cell $arrow.r$ TH-node power map],
      [C16], [M7a (ahead)], [`prefix`], [Checked exclusive prefix sums ($"ptr"[i+1] = "ptr"[i] + "count"[i]$, non-decreasing) and envelope layouts ($"first"[i] <= i$, row segment length $= i - "first"[i]$): skyline Cholesky storage, pin and subchannel offset tables],
      [C17], [M7a/M8a (ahead)], [`hexgeom`], [Hexagonal-lattice counts $3R(R+1)+1$ (919 assemblies, 307-assembly 120° sector, 271/91-pin bundles), ring-major $("ring", "pos") arrow.l.r "index"$ bijection, subchannel counts $(6R^2, 6R, 6)$ summing to $2 N_"pins" + 4$, and the layer-major prism-cell bijection],
      [C18], [M8b (ahead)], [`split`], [Strict lower/upper row splits of diagonal-free CSR patterns (columns $< r$, then $> r$): compact #SP3 product order, strictly lower `IC(0)` factors and GPU triangular-solve scheduling],
      [C22], [M7a (ahead)], [`etree`], [Postordered elimination forests ($"parent"[s] > s$ or root) and supernodal row structures (strictly ascending, after the supernode's last column, in range): the nested-dissection multifrontal Cholesky's factor order, front layout and extend-add positions],
      [C23], [M7a], [`hexsym`], [120° rotation $R_120(q, r) = (-q - r, q)$ of order 3 preserving rings $max(|q|, |r|, |q + r|)$; the fundamental sector ($r > 0$, $q + r >= 0$, or the centre) holds exactly one image of every non-centre orbit; the sector-major $"index" arrow.l.r ("ring", "pos") arrow.l.r (q, r)$ enumeration ($2k$ hexagons on ring $k$) is a bijection, so a sector of outer ring $R$ holds $R(R+1)+1$ hexagons; total, overflow-free ring, rotation and canonicalization routines on $|q|, |r| <= 37 thin 836$],
      [C21], [M8c (ahead)], [`batch_layout`], [Replica-fastest batched GPU buffer layout `[group][cell][comp][replica]`: exact element count $G N K B$ or `None` (zero extent, $B > 64$, `usize` overflow), offsets $((g N + c) K + k) B + r$ strictly below the total for every in-range coordinate, and their mixed-radix inverse],
      [C24], [M7b], [`nodal`], [`Tri(1)` prism face slots and intra-hex adjacency involution; surjective monotone contiguous fine-to-coarse group collapse; ghost `Real` positivity of the 1D #SP3 Helmholtz roots, M-matrix margin $tau plus.minus hat(D) > 0$ for $abs(hat(D)) <= r tau$, positive bounded damped CMFD prolongation and bilinear rod-cusping weights in $[0, 1]$; checked rod-tip layers and `usize` $arrow.r$ `i32` index bounds],
      [C25], [M7a], [`axial`], [Five-zone axial split $(p, b, a, b, p)$ of $5 <= N <= 10^6$ layers summing exactly to $N$, every zone $>= 1$, symmetric plena/blankets and proportional bounds ($abs(10 p - N) <= 5$, $abs(20 b - 3 N) <= 15$)],
      [C26], [M7 (perf)], [`slab`], [Slab partition $c = ceil(n \/ S)$, $n_s = ceil(n \/ c) <= S$ with $(n_s - 1) c < n <= n_s c$ tiling $0..n$ exactly; sorted CSR row windows $[a, b)$ holding exactly the in-slab columns $[l, h)$ (sound on any row, complete on strictly ascending rows): the slab-parallel coarse `ILU(0)` factor and sweeps],
      [C27], [M7 (perf)], [`aggregate`], [Contiguous block aggregation of fine cells into coarse `odCMFD` nodes: $n = n_"agg" b$, total map $i arrow.r floor(i \/ b) < n_"agg"$ with $a b <= i < a b + b$, and members $a b + k$ round-tripping (uniform fibres of size $b$): the hexagon-aggregated condensation and multiplicative prolongation],
      [C28], [M7 (perf)], [`damping`], [`odCMFD` prolongation damping ladder $omega = 2^(-ell)$, $ell in {0, ..., 3}$: one level deeper after a fission-source spike (capped at $ell = 3$), one level back otherwise, so three calm cycles restore $omega = 1$ from any level; convergence is accepted only at $ell = 0$ (Kani: bitwise equal to the $max(omega \/ 2, 1\/8)$ / $min(2 omega, 1)$ rule)],
      [C29], [M8a/M8b], [`subchannel`], [Flat subchannel offsets $(s N_"sub" + c) N_z + z$ and pin-shell offsets strictly below their exact, overflow-checked totals, with exact inverses; signed `i32` CSR subchannel adjacency (in range, no self-loops) and pin--subchannel maps; checked 1D CUDA grid $g = ceil(n \/ b)$ with $g b >= n$ and no all-idle block; Cheng--Todreas wire-mixing closure rejecting non-finite or out-of-range $"Re"$ and $p \/ D$ (Kani)],
      [C30], [M8b], [`launch`], [Host checks before every device-resident `odCMFD` launch (`CheckedLaunch`): `256`-thread reduction grids $1 <= g <= g_"max"$ with $(g - 1) dot 256 < n$ for a fixed cap (the same partial-sum order on every device), `int` / `long long` counts that round-trip or are refused, overflow-checked extents $a b$ / $a b c$, slice coverage $"need" <= "len"$, and per-kernel block rules (any, exactly `256`, or a power of two $<= 256$)],
      [C31], [M8b], [`coupling`], [Current-consistent CMFD face couplings: for positive fluxes the upwind pair $tau' = J \/ (2 phi_i)$, $hat(D)' = -tau'$ ($J >= 0$) or $tau' = hat(D)' = -J \/ (2 phi_j)$ ($J < 0$) reproduces the face current $(tau' - hat(D)') phi_i - (tau' + hat(D)') phi_j = J$ exactly with both coefficients $>= 0$ (ghost `Real`), and the standard pair keeps them $>= 0$ inside $abs(hat(D)) <= tau$; the floating-point selector is checked by Kani (both coefficients $>= 0$, standard pair unchanged in the band)],
    ),
    caption: [Deductive Creusot (`Why3` / `Z3` / `Alt-Ergo` / `CVC5`) formal proof obligations on `atome-kernel` (`Proved (211 files)`): Milestones M1--M6, `C15`--`C18` and `C22` proved ahead of M7a--M8b, `C23`--`C25` with M7a/M7b, `C21` ahead of M8c, `C26`--`C28` with the M7 performance passes, `C29` with M8a and `C30`--`C31` with the M8b device-resident `odCMFD` pass (`C19`--`C20` remain reserved for M8c).],
  ) <tab:creusot-obligations>
]

== Physics Benchmarks Acceptance Criteria <sec:num-acceptance>

Target validation accuracy bands against the open international SFR benchmarks defined in Document 1, Chapter 7 are locked in @tab:vv-criteria.

#figure(
  table(
    columns: (1.2fr, 1.3fr, 1.5fr),
    [*Validation Observable*], [*Reference Benchmark*], [*Target Acceptance Band*],
    [Criticality $Delta keff$ (Conf1, $600 thin "K"$, rods withdrawn)], [Superphénix Part I @ponomarev2022_p1 (Serpent 2 MC ref.)], [$plus.minus 300 thin "pcm"$ (FVM-#SP3); target $plus.minus 100 thin "pcm"$ (Trigonal-#SP3 + SPH)],
    [Assembly fission power map (Conf1)], [Superphénix Part I @ponomarev2022_p1], [$plus.minus 2\%$ RMS across fissile subassemblies],
    [Control rod worth (CSD S-curve)], [Superphénix Part I @ponomarev2022_p1], [$plus.minus 3\%$--$5\%$ relative worth error with SPH equivalence],
    [Fuel Doppler constant $KD$ ($300 -> 600 / 900 thin "K"$)], [Superphénix Part I @ponomarev2022_p1 & OECD/NEA SFR @nea2016_sfr], [$plus.minus 5\%$ relative error (ref. $-1135 thin "pcm"$)],
    [Sodium void reactivity worth (fissile core)], [Superphénix Part I @ponomarev2022_p1 & OECD/NEA SFR @nea2016_sfr], [$plus.minus 5\%$--$8\%$ (or $plus.minus 100 thin "pcm"$; ref. $+853 / +968 thin "pcm"$)],
    [Kinetics parameters ($beff, LambdaGen$)], [Superphénix Part I @ponomarev2022_p1], [$plus.minus 2\%$ relative error (ref. $370.7 thin "pcm"$, $4.94 times 10^(-7) thin "s"$)],
    [Cycle burnup actinide inventories ($attach("U", tl: 238), attach("Pu", tl: 239..242)$)], [OECD/NEA SFR Benchmark @nea2016_sfr], [$plus.minus 1\%$--$2\%$ major actinides; $plus.minus 5\%$ minor actinides],
    [Transient power & peak Na/clad temperatures], [Superphénix Part II @ponomarev2022_p2 & Phénix EOL CRW @iaea2014_td1742], [$plus.minus 3\%$ peak power; $plus.minus 5 thin "K"$ outlet sodium & $plus.minus 10 thin "K"$ peak clad temperature (v2: Phénix NC @iaea2013_td1703)],
  ),
  caption: [Quantitative acceptance criteria against international SFR benchmarks.],
) <tab:vv-criteria>

== Cross-Document Traceability Matrix <sec:num-traceability>

@tab:traceability audits the correspondence between the continuous physical models in ATOME-SPEC-01, their discrete solver realizations in ATOME-SPEC-02, and their concrete representations across the OxCaml $arrow.r$ `NuclearDataBundle` $arrow.r$ Rust pipeline.

#figure(
  table(
    columns: (1.2fr, 1.3fr, 1.5fr),
    [*Document 1 Continuous Model*], [*Document 2 Discrete Algorithm*], [*`NuclearDataBundle` & Rust Trait*],
    [Domain $Omega_(R Z)$, $Omega_"hex"$, $Omega_"HexZ"$ (Sec. 1.2, Eqs. (1.1)--(1.4))], [Unified polyhedral cell-face graph (Sec. 1.1) + FVM / Trigonal-$Z$ NEM (Secs. 1.2--1.3)], [`GeometryEngine` (`RZ`, `Hex2D`, `HexZ`); `axial_buckling_sq()`],
    [Time-dep. multi-group #SP3 / #P1 (Sec. 2.2--2.3, Eqs. (2.5)--(2.9))], [Block-$2 times 2$ harmonic FVM (Eqs. (1.1)--(1.3)) + PCQM (@alg:pcqm) / BDF-2 (@eq:direct-bdf2)], [`NeutronicsOperator` & `TransientSolver` (`TransportSP3` / `DiffusionP1`); `/metadata/inv_velocity_s_per_cm`],
    [Marshak #SP3 albedo BCs (Sec. 2.6, Eq. (2.20))], [Closed-form $2 times 2$ surface elimination $Hmat_(g,i,b)$ (Sec. 1.4, Eqs. (1.4)--(1.8))], [`FaceKind::Boundary(BoundaryCond)` inside `GeometryEngine`],
    [Delayed precursors $I = 6, 8$ & ANS-5.1 decay heat (Sec. 2.4--2.5, Eqs. (2.10)--(2.11), (2.15))], [Analytical exponential weights (@eq:exp-weights) + Radau IIA PRK (@eq:prk-odes)], [`delayed_lambda_s_inv`, `/metadata/decay_heat_ans51`, `chi_delayed`, `nu_delayed`],
    [Forward & adjoint $keff$ (Sec. 2.5, Eqs. (2.12)--(2.14), (2.16)--(2.17))], [Wielandt-shifted Power (@alg:wielandt) / Krylov--Schur + transposed $Mmat^T, Fmat^T$ (Eq. (2.5))], [`solve_eigenvalue()`, `solve_adjoint()`, `kappa_prompt_ev`, `kappa_decay_ev`],
    [Bondarenko self-shielding, SPH & $sqrt(T)$ Doppler (Sec. 3.3--3.5, Eqs. (3.5)--(3.11))], [Fixed-point $sigZero$ loop, $sqrt(T)$--$ln sigZero$ interp. & external SPH scaling (@sec:num-xs-eval, Sec. 6.3)], [`sigma_inf`, `f_factors`, `/metadata/escape_xs`, `scatter_l{0..3}`, `/macro_tables/.../sph_factors`],
    [Bateman depletion, breeding metrics & Xe/Sm poisons (Sec. 4.1--4.3, Eqs. (4.1)--(4.7))], [Substepped CRAM-$K$ IPF/PFD (@alg:cram16) + CE/LI & LE/QI (@tab:burnup-coupling) + post-processing], [`DepletionEngine`, `decay_branching`, `transmutation_branching`, `fission_yields`],
    [Radial fuel pin + Ross--Stoute gap (Sec. 5.2, Eqs. (5.1)--(5.14))], [Non-uniform cylindrical FVM + Crank--Nicolson TDMA (Sec. 5.1, Eqs. (5.1)--(5.2))], [`ThermalHydraulicsModel` (Carbajo MOX + Lucuta + Kim 316 + Ross--Stoute)],
    [1D axial Na mass, enthalpy & momentum (Sec. 5.3, Eqs. (5.15)--(5.29))], [Conservative enthalpy FVM (Eq. (5.3)) + plenum $Delta P$ flow-split (Eq. (5.4)) + $Tsat$ check], [`CoolantEos` (`SodiumFinkLeibowitz`), `ThermalHydraulicsModel`],
    [Doppler, Na void & axial/diagrid/CRDL expansion (Sec. 6.1--6.3, Eqs. (6.1)--(6.9))], [Anderson-accelerated Picard (@alg:anderson-picard) + PCQM prompt $epsilon_z$ & macro-step updates], [`GeometryEngine::apply_expansion()`, `CrossSectionProvider`],
  ),
  caption: [Cross-document traceability matrix across continuous physics, discrete algorithms, and software contracts.],
) <tab:traceability>
