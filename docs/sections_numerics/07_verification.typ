#import "../common/template.typ": *
#import "../common/notation.typ": *

= Verification, Validation & Regression Test Matrix <sec:num-vv>

This chapter states how Atome is verified and validated as built: the automated suites and their gates (@sec:num-test-matrix), code verification by manufactured solutions (@sec:num-mms), solver self-consistency checks (@sec:num-crosschecks), GPU parity with the CPU oracle (@sec:num-gpu-parity), deductive and bounded proofs (@sec:num-creusot), the benchmark acceptance criteria and their status (@sec:num-acceptance), and the traceability from Document 1 to the code (@sec:num-traceability). Measured values come from `docs/results/` (Apple M2, `extreme` tier) and `docs/results_gpu/g4/` (RTX PRO 6000 Blackwell, `extreme` tier); ATOME-REPORT-01 reports them in full.

== Test Suites & Gates <sec:num-test-matrix>

@tab:test-matrix lists the automated suites, their content and their last recorded status.

#figure(
  table(
    columns: (1.05fr, 2.35fr, 1.05fr),
    [*Suite (command)*], [*Content*], [*Status*],
    [Service A (`dune runtest`)], [20 unit and bundle tests (units, ZAI, ENDF-6/GENDF/`ERRORR` parsing, pipeline, SPH, decks, covariance assembly, schema `2.0.0` round trip, compile-fail type safety), 11 QCheck properties (unit algebra, ZAI bijection, the invariants of @sec:num-oxcaml and their negative cases, ENDF float fast paths, Jacobi reconstruction, PSD clip, factor), 2 parallel-ingestion tests], [33 pass],
    [Service B (`cargo test --workspace --locked`)], [Unit and integration tests of every crate, including the cases of @tab:mms and @tab:math-invariants and the four cross-language tests of `atome-cli/tests/cross_language.rs`; 8 tests (full-core timing and profiling references, diagnostics, a large 33G benchmark, the 33G S-curve parity) run only with `--ignored`], [268 passed, 0 failed, 8 ignored (2026-12-12)],
    [Cross-language (inside the Service B suite)], [Service A writes, Service B reads: 2-group, ECCO-33 and B-10 bundles (the analytic 2-group $f$-factor interpolation matches its closed form to $10^(-15)$, $kinf$ to $10^(-12)$), with a one-byte corruption of `bundle.h5` rejected as `IntegrityError`; a `build-from-endf` bundle; a schema `1.5.0` Superphénix bundle and its 117,493-pin reconstruction (conservation $< 10^(-13)$); a schema `2.0.0` bundle whose `factor` reproduces `rel_cov` ($< 10^(-9)$ asserted)], [4 pass; $L L^T$ error $3.5 times 10^(-18)$],
    [`atome-cuda` (`make cuda-check`, `make cuda-test-gpu`)], [30 library tests including `CheckedLaunch` / `\pointer` annotation coverage and `C16`/`C29`/`C36` host guards (device tests skip without a driver; `ATOME_REQUIRE_GPU=1` turns a skip into a failure) and 8 emulation tests that compile the kernel sources as C++ and compare them bit for bit with their Rust mirrors on any host], [all pass],
    [Proofs (`make creusot`, `make kani`)], [Creusot replay of `atome-kernel` (`C1`--`C37`); Kani bounded model checking of `atome-kernel` and `atome-data` (@sec:num-creusot)], [256 proof files; 33 + 2 symbolic harnesses (CI-gated)],
    [GPU parity (`make dump-oracle`, `make cuda-verify-oracle`)], [Four SHA-256-sealed CPU-oracle suites recomputed on the device (@sec:num-gpu-parity)], [all gates pass],
    [Lint and build gates], [`cargo fmt --check`, `cargo clippy --workspace --all-targets -D warnings`, `dune build @fmt`, `make portable-check` (CPU build without macOS tools)], [clean],
  ),
  caption: [Test suites and gates. Counts and status from REVIEW §21.10 and §22.6 and ROADMAP §6.],
) <tab:test-matrix>

GitHub CI (`.github/workflows/ci.yml`) compiles the Typst documents, builds and tests Service A (`--profile release`), runs the Service B formatting, Clippy and test gates with the Service A executable wired in for the cross-language tests, replays the Creusot proofs, and gates PRs on the Kani symbolic suite (`kani-verify`). `scripts/ci.sh` (`make ci`) enforces Kani via `ATOME_REQUIRE_KANI=1`. The GPU suites run on Colab (`scripts/colab --mode gpu`), which also writes the `docs/results_gpu/<slot>/` assets.

== Code Verification: Method of Manufactured Solutions (MMS) <sec:num-mms>

Each MMS test prescribes a smooth solution, adds the analytical volume source and boundary forcing for which it solves the continuous equations (Document 1, Eqs. (2.5) and (2.20); Dirichlet forcing through `BoundaryCond::MmsFlux`), solves on four refined grids and computes the observed order $p_"obs" = ln(norm(e_h)_2 slash norm(e_(h slash r))_2) slash ln r$ of the relative $L^2$ error between successive grids (between the two finest in cases 1--2). The neutronics inner solves use PCG to $10^(-13)$. @tab:mms lists the cases. Cases 4, 6 and 7 are self-convergence studies against a finer reference run, not manufactured solutions.

#figure(
  table(
    columns: (0.25fr, 2.2fr, 1.3fr, 0.65fr),
    [*\#*], [*Case*], [*Grids*], [*Gate*],
    [1], [#SP3 ($phi_0$, $phi_2$) and #P1 on `RZ`, `Hex2D` and `HexZ` with smooth manufactured fields ($partial_r phi = 0$ on the `RZ` axis)], [`RZ` $n = 8..64$; `Hex2D` `Tri(k)`, $k = 2..16$; `HexZ` up to (`Tri(12)`, 24 layers)], [$p_"obs" >= 1.95$],
    [2], [Spatially varying $D_0$, $D_2$ (harmonic transmissibilities), a step discontinuity of $D$ across an interface, and the Marshak albedo (Robin) boundary of @sec:num-marshak-elim], [four grids each], [$>= 1.95$],
    [3], [Direct BDF-2 space--time #SP3 on `RZ`], [$(n_r, n_z, n_t) = (4, 6, 8)..(32, 48, 64)$], [$>= 1.90$],
    [4], [Three-stage Radau IIA point kinetics], [1, 2, 4, 8 steps vs. a 256-step reference], [$>= 4.7$],
    [5], [Fuel pin: piecewise pellet--gap--cladding profile with the gap jump of Document 1, Eq. (5.11), Crank--Nicolson], [$n_f = 12..96$ shells; $4..32$ steps], [$>= 1.95$ in space and time],
    [6], [Coupled pin + neutronics, conduction-dominated (zero flow), Crank--Nicolson + Direct BDF-2], [three grids vs. a $(32, 32, 48, 32)$ reference], [$>= 1.85$],
    [7], [Coupled flowing sodium, first-order upwind + Backward Euler (@eq:na-fvm)], [three grids vs. a $64 times 64$ reference], [$>= 0.85$],
  ),
  caption: [Convergence-order tests. *Implementation:* `atome-neutronics/src/sp3.rs` (1--2), `tests/m6_transients.rs` (3--4), `atome-th/tests/m5_th.rs` (5), `tests/m6_coupled_transients.rs` (6--7).],
) <tab:mms>

The axial sodium channel has no stand-alone manufactured-solution test: the planned case with a prescribed $Tcool(z, t)$ was not built. Its first-order advection is covered by case 7, and its energy conservation and flow reversal by the steady energy-balance check of @tab:math-invariants.

== Solver Mathematical Cross-Checks <sec:num-crosschecks>

Six mathematical invariants are tested with verification-grade tolerances (for eigensolves `EigenTol::verification()`: $k$ to $10^(-13)$, flux and fission source to $10^(-12)$, inner floor $10^(-13)$) and, where a driver reports them, measured on the full workloads (@tab:math-invariants).

#figure(
  table(
    columns: (0.95fr, 2.0fr, 1.15fr, 1.3fr),
    [*Invariant*], [*Procedure*], [*Gate*], [*Measured*],
    [*#SP3 $arrow.r$ #P1 limit*], [`TransportSp3` with the $phi_0$--$phi_2$ coupling removed vs. `DiffusionP1`, same PCG at $10^(-13)$, `Hex2D` mesh], [relative $L^infinity$ difference $< 10^(-12)$], [unit test only],
    [*Discrete adjoint*], [$abs(keffAdj - keff)$, adjoint residual, biorthogonality $inner(PhiAdj_m, Fmat Phi_n) = 0$ of the first two modes; at run time `solve_adjoint` fails above $min(10 k_"tol", 10^(-7))$], [$abs(Delta keff) < 10^(-12)$; residual $< 10^(-10)$; biorthogonality $< 10^(-10)$], [$abs(Delta keff) = 1.11 times 10^(-10) thin "pcm"$ (`eigen-demo`), $6.55 times 10^(-10) thin "pcm"$ (M7a 919-SA), $5.88 times 10^(-10) thin "pcm"$ (`m8b`, G4)],
    [*Null transient*], [PCQM (@alg:pcqm) and Direct BDF-2 (@eq:direct-bdf2), 100 steps at $rho = 0$ from a $10^(-13)$-converged state, with fixed and with coupled TH], [$max_t abs(p(t) - 1)$ and $max_t abs(P(t) slash P(0) - 1)$ $< 10^(-10)$], [$5.6 times 10^(-13)$ (PCQM), $4.3 times 10^(-13)$ (BDF-2), `transient-demo`],
    [*CRAM-16 closed chain*], [Closed $beta^-$ / $(n,gamma)$ chain over $10^7 thin "s"$], [relative change of $sum_k N_k$ $< 10^(-13)$], [$2.01 times 10^(-15)$: 16-nuclide closed chain, 30-day step, 16,384 zones on the device (`m8b`, G4)],
    [*PCQM vs. Direct BDF-2*], [$1.15 thin \$$ super-prompt-critical rod ejection; `transient-demo` applies the same gate], [peak power $< 0.5 %$; energy $< 0.2 %$], [peak $0.0012 %$, energy $< 0.0001 %$ (1,402 PCQM steps, 4,800 BDF-2 steps)],
    [*Global steady energy balance*], [$abs(sum_c mdot_c (h_("out",c) - h_("in",c)) - P_"th") slash P_"th"$ with the conservative enthalpy form (@eq:na-fvm), flow split and flow reversal], [$< 10^(-12)$], [$8.70 times 10^(-15)$ (`th-demo`), $5.88 times 10^(-15)$ (M7a), $1.88 times 10^(-14)$ (Tier 2b, 117,493 pins, 237,318 subchannels, G4)],
  ),
  caption: [Solver self-consistency checks. Measured values on the M2 unless marked G4. *Tests:* `atome-neutronics/src/sp3.rs` and `src/eigen.rs`, `atome-neutronics/tests/m6_transients.rs`, `atome-depletion/tests/m4_depletion.rs`, `atome-th/tests/m5_th.rs` and `tests/m6_coupled_transients.rs`.],
) <tab:math-invariants>

== GPU Parity with the CPU Oracle <sec:num-gpu-parity>

Every GPU path is checked against the `f64` CPU solvers. `atome-cli dump-oracle` writes four fixture suites and a manifest holding the SHA-256 of each (`atome-io::oracle`); `cuda-verify-oracle` refuses a suite whose digest differs from the manifest, recomputes it on the device and applies the gates of @tab:gpu-parity. The A100 and L4 runs pass the same gates (`docs/results_gpu/{a100,l4}/m8b_oracle_parity.csv`).

#figure(
  table(
    columns: (1.15fr, 1.8fr, 1.2fr, 1.1fr),
    [*Suite*], [*Content*], [*Gate*], [*G4 (`extreme`)*],
    [`spmv_1g_33g_tri1`], [`f64` $2 times 2$ BSR SpMV and `f32` diagonal-block preconditioner, 1G and 33G `Tri(1)` operators], [SpMV $<= 10^(-13)$, preconditioner $<= 10^(-5)$ (relative $L^infinity$)], [$6.56 times 10^(-16)$; $3.73 times 10^(-8)$],
    [`spx_919_steady_pins`], [919-assembly `Conf1` forward and adjoint $keff$, 117,493 pin powers], [$abs(Delta keff) <= 10^(-10)$; adjoint mismatch $<= 10^(-5) thin "pcm"$; pins $<= 10^(-8)$], [$1.64 times 10^(-14)$; $1.90 times 10^(-9) thin "pcm"$; $2.18 times 10^(-16)$],
    [`cram16_batched_64zones`], [64-zone chunked CRAM-16 (IPF)], [$<= 10^(-12)$ relative; atoms $< 10^(-13)$], [$4.03 times 10^(-15)$; $5.03 times 10^(-15)$],
    [`m8a_subchannel_slot`], [Tilted 271-pin / 546-subchannel MOX assembly], [$<= 10^(-8) thin "K"$ (sodium, pins); energy balance $< 10^(-12)$], [$2.07 times 10^(-11)$, $4.73 times 10^(-11) thin "K"$; $1.31 times 10^(-15)$],
  ),
  caption: [CPU-oracle parity gates (`atome-cuda/src/oracle_verify.rs`) and the values of `docs/results_gpu/g4/m8b_oracle_parity.csv`.],
) <tab:gpu-parity>

Two finer layers sit below the oracle suites. The emulation tests run the device-resident `odCMFD` and PCG kernels as C++ (`-ffp-contract=off`, a CUDA shim) and require bit-for-bit agreement with their Rust mirrors; `cmfd_resident` is compiled with `--fmad=false`, so the device coarse solve also equals its host mirror bit for bit. The device tests (`gpu_tests.rs`) compare the device primitives and coarse solves with these mirrors, run lockstep and end-to-end comparisons of the resident CMFD with the CPU CMFD, and inject faults. For the M8c ensembles, every batched lane reproduces its single-lane solve bit for bit on the CPU reference and on the T4 and L4, and the 21-point 33G S-curve solved as one batch agrees with the independent solves to $abs(Delta k) = 1.52 times 10^(-11)$ on the G4 (gate $10^(-10)$; @sec:num-uq).

== Formal Verification (Creusot / Why3 & Kani) <sec:num-creusot>

Service A enforces physical units and group-index directionality at compile time and checks its invariants with QCheck properties (@sec:num-oxcaml). Service B isolates the discrete indexing, encoding, mesh-topology, bracketing and control-loop logic its solvers depend on in the pure crate `atome-kernel`, proved with Creusot @denis2022 (`creusot-std` at a pinned commit; Pearlite $arrow.r$ Why3 $arrow.r$ Alt-Ergo, Z3 and CVC5 through `why3find`). The 256 proof files under `service_b/verif/` are replayed in CI by `cargo creusot --replay -p atome-kernel`: 183 cover executed Rust contracts (class G), 40 are ghost `Real` mathematical models (class M: `closures`, `marshak`, `tdma`, `bateman`, `nodal`, `coupling`, `pcqm_ctrl`, `cram_ctrl`, `wielandt`, `channel`, `interp`), and 33 are `units` newtype / toolchain smoke boilerplate. Floating-point rules that the SMT provers cannot discharge are bounded with Kani @vanhattum2022 instead and gated in CI: 33 symbolic harnesses in `atome-kernel` and 2 in `atome-data` (after pruning redundant integer-duplicate and entry-guard-only harnesses and moving concrete checks to `#[test]`, with `kani::cover!` confirming reachability of every success branch). Every CUDA kernel launch in `atome-cuda` (`71/71`) routes through `CheckedLaunch` (`C30`/`C36`), backed by unit tests linking `.cu` `\pointer(...)` annotations to host parameter counts and directions. The solvers call these kernel functions at run time (for example the `C4` mesh-graph check, the `C2`/`C37` bracket and 4D Bondarenko lookup, the `C15` permutation inverse in `sparse_lu`, the `C16` pin-offset check on GPU, and `C29` GPU subchannel validation), so the checks that guard the executed paths are the proved functions themselves, not copies of them.

The proofs cover the structure that the hot kernels index through, not their floating-point arithmetic. Not covered: the fixed-chunk parallel reductions (deterministic by construction and by test), the parallel table builds and the GPU scatter de-duplication (checked end to end and against a serial oracle), and the arithmetic of the CUDA kernels (checked by emulation and CPU-oracle parity, @sec:num-gpu-parity; full Rocq + CUDA op-graph/Faial proofs are scheduled as post-split Milestone 11). Besides C1--C37, the `closures` module proves positivity, monotonicity and domain lemmas of the material and sodium correlations on the exact rational constants the runtime evaluates; the remaining 33 goals cover the unit newtypes (`units`) and the toolchain smoke contracts. @tab:creusot-obligations lists the obligations; "ahead" marks those proved before the milestone whose code they guard.

#[
  // The obligation table outgrew one page: let it break across pages.
  #show figure.where(kind: table): set block(breakable: true)
  #figure(
    table(
      columns: (0.7fr, 1.0fr, 1.3fr, 1.8fr),
      [*ID*], [*Milestone*], [*`atome-kernel` Module*], [*Proof Obligation*],
      [--], [M0], [`closures`], [14 `Real` lemmas on the rational constants of the sodium ($rho$, $c_p$, $k$, $mu$, $p_"sat"$), MOX, $"UO"_2$ and $"PuO"_2$ ($c_p$, phonon denominator, porosity and Lucuta factors, solidus above $2500 thin "K"$), Cheng--Todreas, Schad and liquid-metal Nusselt correlations: positivity, monotonicity, validity domains (Kani bounds the `f64` evaluators)],
      [C1--C3], [M1], [`zai`, `interp`, `csr`], [Bijective `u32` `ZAI` encode/decode with zero overflow; sorted-axis bracket bounds `axis[i] <= x <= axis[i+1]`; monotonic CSR `indptr` & `indices < G`],
      [C4--C6], [M2], [`graph`, `bsr`, `marshak`], [Distinct in-bounds interior face cells & expansion topology invariance; panic-free symmetric BSR/CSR assembly; ghost `Real` Marshak $det(Kmat) >= 1$, SPD $Wmat Hmat_(g,i,b)$, rescaled-equals-factored equivalence (`marshak_rescaled_equals_factored`) & #P1 limit (backed by symbolic Kani `f64` harnesses)],
      [C7--C8], [M3], [`transpose`, `wielandt`], [CSR/BSR transpose `nnz` & index invariance + reverse group sweep bounds; Wielandt shift lower clamp $k_s >= k^((m)) + delta_"min"$],
      [C9--C10], [M4], [`bateman`, `cram_ctrl`], [Sparse Bateman index bounds ($< N_"nuc"$), ghost `Real` non-negative clamped $N_k >= 0$ & atom accounting; positive substep $h = (Delta t)/M_"sub" > 0$ & total solve count `half_order * m_sub` (backed by symbolic Kani `f64` harnesses)],
      [C11--C13], [M5], [`tdma`, `channel`, `anderson`], [TDMA index panic-freedom & ghost `Real` positive pivots under weak diagonal dominance ($b_k' >= abs(c_k) > 0, thin b_(N_r)' > 0$, paired with 3-node symbolic Kani `f64` harness and runtime guard $b_k' > epsilon_"pivot"$); flow-reversal upwind index safety & $Tsat$ boiling alarm; ring-buffer $m_k = min(k, m_"AA")$],
      [C14], [M6], [`pcqm_ctrl`], [Adaptive $Delta t_"shape"$ clamp in $[Delta t_"min", Delta t_"max"]$, strict halving decrease & budget countdown, and non-zero denominator guard $max(eta_Psi, 10^(-8)) > 0$],
      [C15], [M7a], [`perm`], [Mutually inverse permutation pairs ($"inv"["perm"[i]] = i$, $"perm"["inv"[j]] = j$, entries in range) and total index maps ($"map"[c] < N_"targets"$): envelope reverse Cuthill--McKee reorderings, `sparse_lu` CRAM column ordering, the transient cell $arrow.r$ TH-node power map and the cross-section column-to-state map],
      [C16], [M7a], [`prefix`], [Checked exclusive prefix sums ($"ptr"[i+1] = "ptr"[i] + "count"[i]$, non-decreasing) and envelope layouts ($"first"[i] <= i$, row segment length $= i - "first"[i]$): skyline Cholesky storage, CPU and GPU pin-reconstruction offsets and subchannel offset tables],
      [C17], [M7a/M8a (ahead)], [`hexgeom`], [Hexagonal-lattice counts $3R(R+1)+1$ (919 assemblies, 307-assembly 120° sector, 271/91-pin bundles), ring-major $("ring", "pos") arrow.l.r "index"$ bijection, subchannel counts $(6R^2, 6R, 6)$ summing to $2 N_"pins" + 4$, and the layer-major prism-cell bijection],
      [C18], [M8b (ahead)], [`split`], [Strict lower/upper row splits of diagonal-free CSR patterns (columns $< r$, then $> r$): compact #SP3 product order, strictly lower `IC(0)` factors and GPU triangular-solve scheduling],
      [C19], [M8c], [`uq_sampler`], [Replayable draws: the stream counter $((b P + p) D + d)$ of replica $b$, parameter $p$, draw $d$ is exact, in range and injective (inverse `stream_decode`), so no two draws share a SplitMix64 input; Fisher--Yates swap index $<= i$. Kani: the Latin-hypercube uniform lies in $(0, 1)$ and its numerator $s + v$ in $[s, s + 1]$ (so, IEEE-754 division being monotone, inside its stratum); every multiplier, NaN included, is clamped into $[ell, u]$ with $ell > 0$],
      [C20], [M8c], [`wilks`], [One-sided 95/95 Wilks order $m <= 3$ (the largest $m$ with $N_m <= n$, $N_m in {59, 93, 124}$) and the indices of the $m$-th largest and smallest of $n$ sorted values, strictly inside the sample for $1 <= m <= n$],
      [C21], [M8c (ahead, extended)], [`batch_layout`], [Replica-fastest batched layout `[group][cell][comp][replica]`: exact element count $G N K B$ or `None` (zero extent, $B > 64$, `usize` overflow), offsets $((g N + c) K + k) B + r$ strictly below the total, their mixed-radix inverse; the lane-batched PCG slots (`lane_slot`, `table_slot`) and the active-lane mask (one 0/1 flag per lane, 1 exactly for active lanes) for at most 64 lanes],
      [C22], [M7a (ahead)], [`etree`], [Postordered elimination forests ($"parent"[s] > s$ or root) and supernodal row structures (strictly ascending, after the supernode's last column, in range): the nested-dissection multifrontal Cholesky's factor order, front layout and extend-add positions],
      [C23], [M7a], [`hexsym`], [120° rotation $R_120(q, r) = (-q - r, q)$ of order 3 preserving rings $max(|q|, |r|, |q + r|)$; the fundamental sector ($r > 0$, $q + r >= 0$, or the centre) holds exactly one image of every non-centre orbit; the sector-major $"index" arrow.l.r ("ring", "pos") arrow.l.r (q, r)$ enumeration ($2k$ hexagons on ring $k$) is a bijection, so a sector of outer ring $R$ holds $R(R+1)+1$ hexagons; total, overflow-free ring, rotation and canonicalization routines on $|q|, |r| <= 37 thin 836$],
      [C24], [M7b], [`nodal`], [`Tri(1)` prism face slots and intra-hex adjacency involution; surjective monotone contiguous fine-to-coarse group collapse; ghost `Real` positivity of the 1D #SP3 Helmholtz roots, M-matrix margin $tau plus.minus hat(D) > 0$ for $abs(hat(D)) <= r tau$, positive bounded damped CMFD prolongation and bilinear rod-cusping weights in $[0, 1]$; checked rod-tip layers and `usize` $arrow.r$ `i32` index bounds],
      [C25], [M7a], [`axial`], [Five-zone axial split $(p, b, a, b, p)$ of $5 <= N <= 10^6$ layers summing exactly to $N$, every zone $>= 1$, symmetric plena/blankets and proportional bounds ($abs(10 p - N) <= 5$, $abs(20 b - 3 N) <= 15$)],
      [C26], [M7 (perf)], [`slab`], [Slab partition $c = ceil(n \/ S)$, $n_s = ceil(n \/ c) <= S$ with $(n_s - 1) c < n <= n_s c$ tiling $0..n$ exactly; sorted CSR row windows $[a, b)$ holding exactly the in-slab columns $[l, h)$ (sound on any row, complete on strictly ascending rows): the slab-parallel coarse `ILU(0)` factor and sweeps],
      [C27], [M7 (perf)], [`aggregate`], [Contiguous block aggregation of fine cells into coarse `odCMFD` nodes: $n = n_"agg" b$, total map $i arrow.r floor(i \/ b) < n_"agg"$ with $a b <= i < a b + b$, and members $a b + k$ round-tripping (uniform fibres of size $b$): the hexagon-aggregated condensation and multiplicative prolongation],
      [C28], [M7 (perf)], [`damping`], [`odCMFD` prolongation damping ladder $omega = 2^(-ell)$, $ell in {0, ..., 3}$: one level deeper after a fission-source spike (capped at $ell = 3$), one level back otherwise, so three calm cycles restore $omega = 1$ from any level; convergence is accepted only at $ell = 0$ (Kani: bitwise equal to the $max(omega \/ 2, 1\/8)$ / $min(2 omega, 1)$ rule)],
      [C29], [M8a/M8b], [`subchannel`], [Flat subchannel offsets $(s N_"sub" + c) N_z + z$ and pin-shell offsets strictly below their exact, overflow-checked totals, with exact inverses; signed `i32` CSR subchannel adjacency (in range, no self-loops) and pin--subchannel maps guarding both CPU and GPU subchannel solves (with $n_r <= 64$); checked 1D CUDA grid $g = ceil(n \/ b)$ with $g b >= n$ and no all-idle block; Cheng--Todreas wire-mixing closure rejecting non-finite or out-of-range $"Re"$ and $p \/ D$ (Kani)],
      [C30], [M8b], [`launch`], [Host checks guarding 71/71 device launches routed through `CheckedLaunch`: `256`-thread reduction grids $1 <= g <= g_"max"$ with $(g - 1) dot 256 < n$ for a fixed cap (the same partial-sum order on every device), `int` / `long long` counts that round-trip or are refused, overflow-checked extents $a b$ / $a b c$, slice coverage $"need" <= "len"$, and per-kernel block rules (any, exactly `256`, or a power of two $<= 256$)],
      [C31], [M8b], [`coupling`], [Current-consistent CMFD face couplings: for positive fluxes the upwind pair $tau' = J \/ (2 phi_i)$, $hat(D)' = -tau'$ ($J >= 0$) or $tau' = hat(D)' = -J \/ (2 phi_j)$ ($J < 0$) reproduces the face current $(tau' - hat(D)') phi_i - (tau' + hat(D)') phi_j = J$ exactly with both coefficients $>= 0$ (ghost `Real`), and the standard pair keeps them $>= 0$ inside $abs(hat(D)) <= tau$; the floating-point selector is checked by Kani (both coefficients $>= 0$, standard pair unchanged in the band)],
      [C32], [M8b], [`stall`], [CMFD no-progress record: $"best_cycle" <= "cycle"$, and after a renewal the Wielandt fallback trigger stays off for exactly `window` cycles and is on afterwards, so a solve stuck at a residual floor still falls back. Kani: a renewal needs a strictly lower residual (never a NaN); the pin Picard iteration stops at its tolerance or once an update below the TDMA round-off floor stops shrinking, never above the floor, never on a NaN, with a finite non-negative floor for up to 4,096 shells at up to $10^5 thin "K"$],
      [C33], [M9], [`aggregate`], [Variable-partition CSR aggregation (`validate_node_indptr`, `validate_cell_to_node`, `partition_node_slice`, `partition_node_of`, `build_cell_to_node`) guaranteeing total, disjoint, contiguous coverage of mixed-resolution `PinCutoutHexZMesh` fine cells over coarse CMFD nodes],
      [C34], [M9], [`cutout`], [Full and corner-truncated hexagonal pin counts, pin-matched rim slot counts, local `(pin | rim(flat, slot))` decoding, variable-cells-per-SA 3D extrusion bijections, per-SA pin count bounds, and ghost `Real` area & nuclide conservation lemmas],
      [C35], [M9], [`cutout`], [Two-pointer 1D conformal flat-interface interval overlay (`overlay_flat_intervals`) merging mismatched outer-flat discretizations with contiguous $[0, L]$ tiling and zero gaps or overlaps],
      [C36], [M10], [`batch_layout`], [Minimum device buffer extents for all 14 lane-batched vector pointer slots (`batched_vec_slot_min_len`) and 2 group-matrix pointer slots (`batched_mat_slot_min_len`) with overflow checks, paired with exact lane `row_ptr`/`col_idx`/`n_groups` matching in `atome-cuda`],
      [C37], [M10], [`interp`], [4D Bondarenko $f$-factor flat extent `bondarenko_4d_len` and overflow-free in-bounds offset `bondarenko_4d_offset` (`off < n_rx * n_t * n_s0 * n_g`), ghost `Real` Fritsch--Carlson PCHIP shape preservation (`pchip_hermite_shape_preserving_real`), paired with a symbolic Kani harness for `pchip_hermite_segment_f64`],
    ),
    caption: [Creusot (`Why3` / `Alt-Ergo` / `Z3` / `CVC5`) proof obligations on `atome-kernel`: `Proved (256 files)`, C1--C37 all proved and replayed (183 executed `G` contracts, 40 ghost `Real` models `M`, 33 `units`/smoke boilerplate). 33 + 2 CI-gated symbolic Kani harnesses back the `f64` rules marked in the table.],
  ) <tab:creusot-obligations>
]

== Physics Benchmarks Acceptance Criteria <sec:num-acceptance>

@tab:vv-criteria locks the accuracy bands against the open international SFR benchmarks of Document 1, Chapter 7. The bands are the M7a/M7b gates; Milestone 10 (Feat 1) tightens several of them and adds continuous-energy OpenMC on the same JEFF-3.3 library as the primary reference.

#figure(
  table(
    columns: (1.2fr, 1.3fr, 1.5fr),
    [*Validation Observable*], [*Reference Benchmark*], [*Target Acceptance Band*],
    [Criticality $Delta keff$ (Conf1, $600 thin "K"$, rods withdrawn)], [Superphénix Part I @ponomarev2022_p1 & APOLLO3 @schneider2016 @faure2019], [$plus.minus 300 thin "pcm"$ (FVM-#SP3, M7a); M10 Feat 1: $<= 32 thin "pcm"$ nominal, $<= 15 thin "pcm"$ voided],
    [Assembly fission power map (Conf1)], [Superphénix Part I @ponomarev2022_p1 & APOLLO3 @schneider2016 @faure2019], [$plus.minus 2 %$ RMS (M7a); M10 Feat 1: $<= 0.6 %$ mean fissile SA error, $<= 3 %$ max],
    [Reconstructed pin power (117,493 pins)], [Continuous-energy OpenMC @romano2015 (M10)], [M10: $plus.minus 2 %$--$3 %$],
    [Control rod worth (CSD S-curve)], [Superphénix Part I @ponomarev2022_p1 & APOLLO3 @schneider2016 @faure2019], [$plus.minus 3 %$--$5 %$ (M7a); M10 Feat 1: $<= 1.8 %$ relative worth error],
    [Fuel Doppler constant $KD$ ($300 -> 600 slash 900 thin "K"$)], [Superphénix Part I @ponomarev2022_p1 & OECD/NEA SFR @nea2016_sfr], [M10 Feat 1: $<= 3 %$ fissile, $<= 4 %$ fertile (ref. $-1135 thin "pcm"$)],
    [Sodium void reactivity worth (fissile core)], [Superphénix Part I @ponomarev2022_p1 & OECD/NEA SFR @nea2016_sfr], [M10 Feat 1: $<= 47 thin "pcm"$ and $<= 2.6 %$ relative (ref. $+853 slash +968 thin "pcm"$)],
    [Kinetics parameters ($beff, LambdaGen$)], [Superphénix Part I @ponomarev2022_p1], [$plus.minus 2 %$ relative error (ref. $370.7 thin "pcm"$, $4.94 times 10^(-7) thin "s"$)],
    [Cycle burnup actinide inventories ($attach("U", tl: 238), attach("Pu", tl: 239..242)$)], [OECD/NEA SFR Benchmark @nea2016_sfr], [$plus.minus 1 %$--$2 %$ major actinides (M10: $plus.minus 1 %$); $plus.minus 5 %$ minor actinides],
    [Transient power & peak Na/clad temperatures], [Superphénix Part II @ponomarev2022_p2 & Phénix EOL CRW @iaea2014_td1742], [$plus.minus 3 %$ peak power; $plus.minus 5 thin "K"$ outlet sodium & $plus.minus 10 thin "K"$ peak clad temperature (v2: Phénix NC @iaea2013_td1703)],
  ),
  caption: [Quantitative acceptance criteria against international SFR benchmarks.],
) <tab:vv-criteria>

#validity-box([Benchmark status on 2026-12-13])[
  No row of @tab:vv-criteria is measured yet. The benchmark drivers run end to end: `spx-bench`, `oecd-sfr-bench` and `phenix-crw-bench`, gathered by `m7a-scorecard`, which locks its results to the bundle digest, schema, library, NJOY and OpenMC versions, git commit, host and core-map digest. But they run on the builtin 2-group bundle `BUILTIN-SPX-V15-2G`, and the 33-group workloads on synthetic ECCO-33 tables, whose values exercise the workflow but are not comparable with the references: on the M2, for instance, the M7a scorecard gives $KD = -4038 thin "pcm"$ and $beff = 354.8 thin "pcm"$. The comparison needs a JEFF-3.3 33-group bundle (@sec:num-oxcaml) and continuous-energy OpenMC references, which is Milestone 10, Feat 1.
]

== Cross-Document Traceability Matrix <sec:num-traceability>

@tab:traceability audits the correspondence between the continuous physical models in ATOME-SPEC-01, their discrete solver realizations in ATOME-SPEC-02, and their representations in the `NuclearDataBundle` and the Rust code.

#figure(
  table(
    columns: (1.2fr, 1.3fr, 1.5fr),
    [*Document 1 Continuous Model*], [*Document 2 Discrete Algorithm*], [*`NuclearDataBundle` & Rust Code*],
    [Domain $Omega_(R Z)$, $Omega_"hex"$, $Omega_"HexZ"$ (Sec. 1.2, Eqs. (1.1)--(1.4))], [Unified polyhedral cell-face graph (@sec:num-mesh) + FVM / Trigonal-$Z$ NEM (@sec:num-fvm, @sec:num-nem)], [`GeometryEngine` (`RzMesh`, `Hex2dMesh`, `HexZMesh`), `axial_buckling_sq()`; `TrigonalNemSolver`],
    [Time-dep. multi-group #SP3 / #P1 (Sec. 2.2--2.3, Eqs. (2.5)--(2.9))], [Block-$2 times 2$ harmonic FVM (@eq:fvm-balance, @eq:face-continuity, @eq:harmonic-trans) + PCQM (@alg:pcqm) / BDF-2 (@eq:direct-bdf2)], [`NeutronicsOperator` (`FvmNeutronicsSolver`, `CudaNeutronicsOperator`), `TransientSolver` (`FvmTransientSolver`), `TransportMode`; `/metadata/inv_velocity_s_per_cm`],
    [Marshak #SP3 albedo BCs (Sec. 2.6, Eq. (2.20))], [Closed-form $2 times 2$ surface elimination $Hmat_(g,i,b)$ (@sec:num-marshak-elim)], [`BoundaryCond::Albedo` faces of `GeometryEngine`; `atome-kernel::marshak` (C6)],
    [Delayed precursors $I = 6, 8$ & ANS-5.1 decay heat (Sec. 2.4--2.5, Eqs. (2.10)--(2.11), (2.15))], [Analytical exponential weights (@eq:exp-weights) + Radau IIA PRK (@eq:prk-odes)], [`delayed_lambda_s_inv`, `/metadata/decay_heat_ans51`, `chi_delayed`, `nu_delayed`; `TransientState`],
    [Forward & adjoint $keff$ (Sec. 2.5, Eqs. (2.12)--(2.14), (2.16)--(2.17))], [Wielandt-shifted power (@alg:wielandt) / Krylov--Schur + transposed $Mmat^T, Fmat^T$ (@eq:disc-adjoint); `odCMFD` acceleration], [`NeutronicsOperator::{solve_eigenvalue, solve_adjoint}`, `solve_eigenvalue_cmfd`; `kappa_prompt_ev`, `kappa_decay_ev`],
    [Bondarenko self-shielding, SPH & $sqrt(T)$ Doppler (Sec. 3.3--3.5, Eqs. (3.5)--(3.11))], [Fixed-point $sigZero$ loop, $sqrt(T)$--$ln sigZero$ interpolation & SPH scaling (@sec:num-xs-eval)], [`BondarenkoXsProvider`; `sigma_inf`, `f_factors`, `/metadata/escape_xs`, `scatter_l{0..L}`, `/macro_tables/{region_id}/sph_factors`],
    [Bateman depletion, breeding metrics & Xe/Sm poisons (Sec. 4.1--4.3, Eqs. (4.1)--(4.7))], [Substepped CRAM-$K$ IPF/PFD (@alg:cram16) + CE/LI & LE/QI (@tab:burnup-coupling) + post-processing], [`BatemanBuilder` (`BundleBatemanBuilder`), `DepletionEngine` (`CramDepletionEngine`, `CudaDepletionEngine`); `decay_branching`, `transmutation_branching`, `fission_yields`],
    [Radial fuel pin + Ross--Stoute gap (Sec. 5.2, Eqs. (5.1)--(5.14))], [Non-uniform cylindrical FVM + Crank--Nicolson TDMA (@sec:num-pin, @eq:tdma-system)], [`atome-th::{pin, materials}` (Carbajo MOX + Lucuta + Kim 316 + Ross--Stoute) under `ThermalHydraulicsModel`],
    [1D axial Na mass, enthalpy & momentum (Sec. 5.3, Eqs. (5.15)--(5.29))], [Conservative enthalpy FVM (@eq:na-fvm) + plenum $Delta P$ flow split (@eq:na-momentum-disc) + $Tsat$ check], [`CoolantEos` (`SodiumFinkLeibowitz`), `ThermalHydraulicsModel` (`MultiChannelThModel`, `SubchannelThModel`, `CudaSubchannelTh`)],
    [Doppler, Na void & axial/diagrid/CRDL expansion (Sec. 6.1--6.3, Eqs. (6.1)--(6.9))], [Anderson-accelerated Picard (@alg:anderson-picard) + PCQM prompt $epsilon_z$ & macro-step updates], [`GeometryEngine::apply_expansion()`, `CrossSectionProvider` (strain-aware evaluation), `AndersonPicardCoupler`],
    [Evaluated-data covariances (JEFF-3.3 MF31/33/35; no Document 1 model)], [PSD clip and factor (@alg:cov-psd); seeded sampling, Wilks 95/95 bounds, batched replicas (@sec:num-uq)], [`/uq/covariances/{Z}_{A}_{M}/`, `NuclideCovariance`, `atome-uq`],
  ),
  caption: [Cross-document traceability matrix across continuous physics, discrete algorithms, and software contracts.],
) <tab:traceability>
