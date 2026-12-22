#import "../common/template.typ": *
#import "../common/notation.typ": *

= Uncertainty Quantification & Batched Ensemble Engine <sec:num-uq>

This chapter specifies the BEPU ensemble engine as built: the sampling of uncertain inputs, their propagation through the solvers of @sec:num-eigen, @sec:num-transients and @sec:num-th, the lockstep batched eigensolver shared by replicas of one mesh, and the order-statistic tolerance limits. The physics-independent parts (sampling, covariance factors, statistics, ensemble runner, steppable root finder) form the crate `atome-uq`, with their indexing proved in `atome-kernel` (`C19`--`C21`); the perturbation models and the three simulations of `atome-cli bepu-bench` live in `atome-cli`.

== Problem Statement & Wilks Tolerance Limits <sec:num-uq-problem>

A best-estimate-plus-uncertainty (BEPU) ensemble @glaeser2008 solves one core $N$ times: replica $r$ carries strictly positive multipliers $m_r in RR^d$ on nominal inputs and returns outputs $y_r = Y(m_r)$. The outputs are, for the coupled steady state, $k_"hot"$, the peak fuel and inner-clad temperatures, the maximum sodium outlet temperature, the minimum boiling margin, the peak pin power and the melt margin $T_"sol" - T_"f,peak"$ ($T_"sol" = 3023.4 thin "K"$ for the inner-core MOX, $y = 0.16$, $Bu = 0$); for the transients, the peak and final relative power, peak temperatures, minimum boiling margin, time to sodium boiling and seven time series; for the S-curve, $k$, reactivity, inserted worth and peaking per insertion.

#definition([One-Sided 95/95 Wilks Bound of Order $m$])[
  For ascending order statistics $y_((1)) <= dots <= y_((N))$ of one output over $N$ independent, identically distributed replicas @wilks1941, the upper bound of order $m$ is $y_((N-m+1))$ and the lower bound $y_((m))$. For a continuous distribution each lies beyond its $gamma = 0.95$ (resp. $1 - gamma$) quantile with probability
  $ beta(N, m) = 1 - sum_(j=0)^(m-1) binom(N, j) (1 - gamma)^j gamma^(N-j). $ <eq:uq-wilks>
  The engine takes the largest $m <= 3$ with $N >= N_m$: $N_1 = 59$, $N_2 = 93$, $N_3 = 124$ are the smallest sizes with $beta >= 0.95$ ($0.951505$, $0.950024$, $0.950470$). Below 59 replicas no bound is reported; $N$ counts the replicas that solved.
]

The two one-sided bounds above are separate limits: $[y_((1)), y_((59))]$ is not a simultaneous two-sided 95/95 interval, since the probability that the sample range covers 95 % of the distribution,
$ beta_("2s")(N, m) = 1 - sum_(j=0)^(2m - 1) binom(N, j) (1 - gamma)^j gamma^(N-j), $
first reaches $0.95$ at $N = 93$ ($m = 1$) and $N = 153$ ($m = 2$). `atome-uq` (`WILKS_TWO_SIDED_95_95_SIZES = [93, 153]`, `wilks_two_sided_95_95`) computes these simultaneous two-sided limits directly and emits `two_sided_wilks_order`, `two_sided_lower_95_95` and `two_sided_upper_95_95` in `summary.csv` (plus `t_fuel_two_sided_95_95` in `g4_hero_report.txt`). For this reason, G4 hero runs (`scripts/colab_g4_hero.sh`, `G4_REPLICAS ?= 93`) default to $N = 93$ i.i.d. SRS replicas.

#assumption([Independent Replicas])[
  @eq:uq-wilks requires independent, identically distributed replicas, so every BEPU stage uses simple random sampling (SRS). Latin-hypercube sampling (LHS) @mckay1979 exists only in `uq-ensemble --sampling lhs`, for means and rank sensitivities; its order statistics are not covered.
]

== Uncertain Inputs <sec:num-uq-inputs>

*Nuclear-data covariances.* `NJOY2016` `ERRORR` @macfarlane2017 processes the `JEFF-3.3` files @plompen2020 on the bundle's own group bounds (deck from Service A's `emit-njoy-errorr-deck`; a bundle with covariances refuses a group collapse). Service A's reader takes MF33, MF31 (written by `ERRORR` as MF33 MT 452/455/456) and MF35 (stored as MT 1018) @trkov2018, skips other sections and reverses the groups (group 0 = highest energy). Per nuclide, `covariance.ml` keeps the reactions 2, 4, 16, 18, 102, $overline(nu)$ (452, else 456) and $chi$ (1018) present as diagonal blocks, assembles the relative covariance $C$ of order $N = R G$ (index $r G + g$) with its cross-reaction blocks, symmetrizes it (`ERRORR` omits all-zero rows), rejects variances below $-10^(-9) max_i |C_(i i)|$, and clips it to the nearest positive semi-definite (PSD) matrix in the Frobenius norm @higham1988 by a cyclic Jacobi decomposition:
$ C = V Lambda V^T, quad C^+ = V op("diag")(max(lambda_k, 0)) V^T, quad c_"clip" = norm(C - C^+)_F / norm(C)_F. $ <eq:uq-psd-clip>
The factor $L L^T = C^+$ is the semi-definite Cholesky factor when it reproduces $C^+$ to $10^(-12) max_i C^+_(i i)$, else, if more accurate, the transposed R factor of a Householder QR of $(V Lambda_+^(1 slash 2))^T$; a residual above $10^(-10) max_i C^+_(i i)$ fails the build.

#contract-box([Bundle Schema `2.0.0`])[
  `/uq/covariances/{Z}_{A}_{M}/` holds `zai` (`u32`), `reactions` (`u32[R]`, MT, 1018 = $chi$), `rel_cov` ($C^+$, `f64[N, N]`), `factor` ($L$, lower-triangular) and `clip_frobenius_rel` ($c_"clip"$); `manifest.json` lists `uq_covariance_zais`. Service B refuses an absent or repeated nuclide, a group count or shape mismatch, a non-finite entry, and an asymmetry or negative variance beyond $10^(-9)$ / $10^(-12)$ of the largest entry.
]

Service B samples from `rel_cov`, not from `factor`: `CovarianceFactor` repeats @eq:uq-psd-clip, splits $C^+$ into $sigma_p = (C^+_(p p))^(1 slash 2)$ and the correlation $R = C^+ slash (sigma sigma^T)$, and factors $R = L_R L_R^T$ (semi-definite Cholesky, pivot $10^(-12)$). The stored `factor` is checked by the cross-language test ($L L^T$ matches `rel_cov` to $3.5 times 10^(-18)$, REVIEW §22.6).

*Perturbed bundle.* A steady replica solves on a revalidated copy of the bundle whose infinite-dilution data carry the per-group multipliers of @tab:uq-edits (`perturbed_bundle`, propagating perturbations across `/region_nuclides/` as well as `/nuclides/`); self-shielding factors are unchanged and unit multipliers reproduce the bundle bit for bit. When starting from a coupled 1968G $arrow.r$ 33G collapsed bundle, Service A's `attach-covariances` command attaches the 20-nuclide 33G `ERRORR` covariances and seals the bundle as Schema `2.0.0`. Without covariances, `nd_model` uses the twelve energy-flat, uncorrelated multipliers of @tab:uq-params whose nuclide is in the bundle.

#figure(
  table(
    columns: (0.7fr, 3.3fr),
    [*MT*], [*Edit of group $g$ (`apply_edit`)*],
    [102, 18, 16], [$sigma_(x,g) (m_g - 1)$ added to the reaction, total and removal rows, and to absorption except for $(n, 2n)$; fission also scales $nu sigma_(f,g)$],
    [452, 456], [$nu sigma_(f,g)$, prompt and delayed yields $times m_g$],
    [2, 4], [scattering matrices (all orders) $times m_g$ of the source group; total $+$ the $P_0$ out-scatter change. One scattering matrix: MT 4 applies only without an MT 2 covariance],
    [1018], [$chi_(p,g) times m_g$, renormalized to its original sum],
  ),
  caption: [Nuclear-data edits of a replica (`bepu/steady.rs`); other MT codes are ignored.],
) <tab:uq-edits>

*Closures, kinetics and drivers.* `ClosureScales` multiplies the channels' fuel conductivity, gap conductance, Nusselt wall heat-transfer coefficient and Cheng--Todreas friction factor. Replicas run with the melt alarm off: fuel properties are evaluated at $min(T, 3100 thin "K")$, so a replica past the solidus completes with a negative melt margin. The transients rebuild the two-group M6 data with a scaled delayed fraction ($beta = 0.003707$ nominal, prompt yields $(1 - beta) nu$), Doppler departure $f - 1$ of the self-shielding factors and inverse speeds, and scale $alphaF$, the B-10 density of the CRW rod (calibrated once to 0.50~\$ on nominal data, so a replica's worth in dollars also moves with its $beff$) or the ULOF time constant $tau$.

#figure(
  table(
    columns: (1.1fr, 2.9fr),
    [*Group*], [*Parameters (one relative standard deviation)*],
    [Steady, synthetic data], [U-238 capture 3 %, fission 5 %; Pu-239 fission 2 %, capture 8 %, $overline(nu)$ 0.5 %; Pu-240 capture 10 %, fission 5 %; Pu-241 fission 3 %; Na-23 elastic 4 %, capture 10 %; Fe-56 elastic 4 %, capture 8 %],
    [Steady, covariances], [$sigma_p$ per reaction and group, correlated within a nuclide],
    [TH closures, all stages], [fuel conductivity 5 %, gap conductance 15 %, wall heat transfer 10 %, bundle friction 10 %],
    [Transients], [$beff$ 3 %, Doppler 10 %, neutron speed 5 %, fuel expansion 10 %; rod worth 5 % (CRW) or flow halving time 10 % (ULOF)],
  ),
  caption: [Uncertain parameters (`SYNTHETIC_ND`, `closure_params` in `bepu/steady.rs`; `Scenario::params` in `bepu/transient.rs`).],
) <tab:uq-params>

Every multiplier is clamped,
$ m_(r,p) = op("clamp")(1 + sigma_p z_(r,p), thin 0.5, thin 1.5), quad "NaN" arrow.r 0.5, $ <eq:uq-multiplier>
which keeps every perturbed quantity positive, and with it the sign conditions behind the SPD and diagonal-dominance properties of @sec:num-matrix and @sec:num-pin. The clamp cuts the normal tails at $0.5 slash sigma_p$ standard deviations (3.3 for the gap conductance); it did not act in the G4 steady ensemble. For a covariance entry with $sigma_p >= 0.5$ it acts within one standard deviation and the sampled covariance departs from $C^+$; clamped draws are not counted.

== Sampling <sec:num-uq-sampling>

Every random number is a pure function of the seed $s$ and a counter (`C19`):
$ c = (r d + p) D + j, quad w = S(S(s) plus.o c), quad u = 2^(-53) floor(w slash 2^11), $ <eq:uq-counter>
for replica $r < N$, parameter $p < d$ and draw $j < D = 2$, with $S$ the SplitMix64 finalizer @steele2014 and $u$ clamped into $[2^(-1022), 1 - 2^(-53)]$. SRS uses $j = 0$. LHS draws per parameter a Fisher--Yates permutation $pi_p$ of the strata (partner $w mod (i + 1)$ from $j = 1$), checked by `C15`'s `invert_permutation`, and sets $u = (pi_p (r) + v) slash N$. Then $z = Phi^(-1)(u)$ (Acklam's approximation, tested to $10^(-8)$), $z <- L_R z$ with covariances, and @eq:uq-multiplier. One replica's draws can be recomputed alone from $(s, N, d)$; for `uq-ensemble` a test checks that replica 17, solved alone, reproduces its ensemble outputs bit for bit.

The stages default to $s =$ `0x5EED_0812`; `bepu-bench` defaults to $N = 59$ (one-sided 95/95 Wilks), while `bepu-hero` defaults to $N = 93$ (simultaneous two-sided 95/95 Wilks). The steady stage draws one design over the synthetic-data and closure parameters (16 with the builtin bundle), or one design per nuclide seeded with $s plus.o "ZAI"$ plus one closure design; each transient scenario draws one design of nine. Designs sharing the seed read the same stream: CRW and ULOF replica $r$ draw identical normals, and the steady and transient designs reuse uniforms at shifted positions.

*Implementation:* `atome-uq` (`sampling.rs`, `covariance.rs`), `atome-kernel` (`uq_sampler.rs`).

== Forward Propagation <sec:num-uq-forward>

`run_ensemble` solves the replicas in batches of at most `BatchSolver::max_batch`, in replica order. *Steady state:* `SpxBepuSetup` builds the Superphénix core on the bundle's Bondarenko cross sections (the builtin two-group bundle or `--bundle`), keeping the `standard` mesh (`Tri(1)` × 40 layers, 220,560 cells) above the `standard` tier, and runs @alg:uq-steady; with the CUDA backend the eigen solves run on the device, the TH and pins on the host.

#algorithm-box([Coupled Steady-State BEPU Ensemble (`run_steady_bepu`)])[
  + Solve the nominal coupled state (@alg:anderson-picard) from the isothermal `Conf1` state at the tier's tolerances.
  + Sample the nuclear-data and closure multipliers (@eq:uq-multiplier).
  + *for* $r = 0, dots, N - 1$ *do*
    + Copy and edit the bundle (@tab:uq-edits); rebuild the channels with the closure multipliers, melt alarm off.
    + Solve the coupled state warm-started from the nominal one: eigen $|delta k| < 10^(-9)$, flux and source $10^(-8)$ (or the tier's, if looser); Anderson $m_"AA" = 3$, $<= 20$ iterations, $|delta k| < 10^(-6)$, power $10^(-4)$, $0.2 thin "K"$ fuel, $0.1 thin "K"$ sodium; production TH.
    + Reconstruct the 117,493 pin powers and solve the paired peak pins.
    + *if* a step fails *then* $y_r <- "NaN"$, log the error *else* store $y_r$.
  + *end for*
  + Summarize the finite rows (@sec:num-uq-stats).
] <alg:uq-steady>

The warm start and these statistics-grade tolerances cut a replica from six eigen states to four with unchanged printed outputs (REVIEW §22.9).

*S-curve.* `SpxCoreProblem` is the M8b 33G core: ECCO-33 tables on `Tri(1)` × 40 layers (`Hex1` × 8 in `fast`). A point inserts the 6 inner and 15 outer SCP assemblies by $"round"(20 x)$ of the 20 active layers, so 21 points lie one layer apart. Each point is a cold #SP3 eigen solve accelerated by `1G-odCMFD`, to $|delta k| < 10^(-10)$, flux and source $10^(-9)$ (or the tier's, if looser). `solve_two_passes` solves the points independently and as lockstep lanes and reports both times, the largest $|Delta k|$ and flux-shape difference, and the worth $rho("out") - rho("in")$.

*Critical search* (synthetic core of `uq-ensemble` only). Each replica runs a Brent search @brent1973 on the insertion $x in [0, 1]$ for $k = 1$ (bracket half-width below $5 times 10^(-8)$ or $|k - 1| <= 10^(-7)$, at most 60 solves); as a state machine it lets every round solve all pending replicas as one batch, warm-started from their previous point.

*Transients.* A replica is an independent CPU run of the M7a Phénix end-of-life fixture @iaea2014_td1742 (160 MW, 900 kg/s, ACLP on; RZ #SP3 PCQM, @alg:pcqm) on the 8 × 18 RZ mesh from the `standard` tier up (4 × 6 and 20 s in `fast`); the replicas run in parallel. The CRW withdraws the rod linearly over 2 s; the ULOF coasts the pumps down as $mdot_0 max(1 slash (1 + t slash tau), 0.06)$, $tau = 10 thin "s"$. Steps land on a 1 s output grid, capped at $0.10 thin "s"$ before 10 s and $0.5 thin "s"$ after, with production coupling tolerances (TH Picard $0.05 thin "K"$, linear $10^(-10)$). A `BoilingAlarm` (subcooling below the 10 K margin) ends a replica at its last accepted step, which defines its time to boiling ($t_"end"$ if none, a right-censored value).

*Failed replicas.* A replica that fails gets a NaN row and a line in `failed.csv`; `summarize_finite` recomputes every statistic over the $N_"ok"$ finite replicas, so 59 requested replicas with one failure give no Wilks bound.

*Implementation:* `atome-cli` (`bepu/{steady,transient,suite,hero_80gb,ensemble}.rs`, `benchmarks/spx_core.rs`), `atome-uq` (`ensemble.rs`, `stats.rs`, `search.rs`).

== Batched Execution <sec:num-uq-batched>

`PointProblem` (the synthetic ECCO-33 core or `SpxCoreProblem`) assembles one eigen point on the shared mesh. `CpuPoints` solves points independently on the CPU, `GpuPoints` in turn in one device session, and `CpuBatchedPoints` and `GpuBatchedPoints` in lockstep batches of at most 64 lanes (@alg:uq-lockstep). On >=80 GB GPU hosts (Blackwell G4 and H100 80 GB), `bepu-hero` (`bepu/hero_80gb.rs`, `G4HeroRegime`) reuses `BondarenkoXsProvider` across Picard iterations with Wave 4 pipelined streaming and active-lane Picard filtering, running two resident GPU regimes (defaulting to $N = 93$ two-sided 95/95 Wilks SRS replicas): Regime A (`32L x 3B`, `th_chunk_cores = 32`, direct device-layout Tier 2b subchannel/pin TH on GPU, `72.72 GiB` / `78.08 GB`, `320.0 s`, `3.44 s/rep`) and Regime B (`59L x 2B`, concurrent Tier 1 steady BEPU, `61.37 GiB` / `65.90 GB`, `116.0 s`, `1.25 s/rep`).

#algorithm-box([Lockstep Batched Resident `odCMFD` (`solve_eigenvalue_cmfd_resident_batched`)])[
  + Build each lane's mesh cache, node aggregation and state; warm lanes upload $(Phi_0, k_0)$, cold lanes take the start-up sweeps together.
  + *for* cycle $= 1, dots, 150$ *while* a lane is active *do*
    + Batched restriction of the active lanes; their coarse node solves on the host, in parallel.
    + Batched prolongation, fine sweep and $(delta Phi, delta q)$ reduction under the active-lane mask, each lane with its own inner tolerance.
    + Per lane: update $k$, best iterate and damping; a lane passing the tolerance and residual checks downloads its flux and leaves the mask; a stalled lane leaves through the CPU Wielandt fallback.
  + *end for*
] <alg:uq-lockstep>

Every per-lane decision is the single-lane cycle's, so with `HostBatchedBackend` each lane reproduces its single-lane solve bit for bit; it is the reference, not a speedup. `GpuBatchedResidentCmfd` keeps one single-lane backend and session per lane and batches the fine sweep: per group, five launches set up all lanes and the within-group PCG advances in three launches per iteration (lane = `blockIdx.y`, `f64` iterates, `f32` block-diagonal preconditioner), the lane kernels sharing their `__device__` bodies with the single-lane ones. `C21` proves the replica-fastest layout `[group][cell][comp][replica]` of the design note, but the engine does not use it: lanes keep the single-lane layout behind device pointer tables `[table][lane]`, addressed through `C21`'s `table_slot`, `lane_slot` and `lane_mask`.

The lane count is
$ L_"run" &= max(1, thin min(L, thin floor(0.8 F slash b), thin floor(0.5 H slash h), thin n_"pts")), \
  b &= mu [384 N_c G + 128 N_c + G N_c (32 n_b + 16)] thin "bytes", $ <eq:uq-lanes>
with $F$ the free device memory (device backend), $H$ the host memory, $n_b$ the BSR blocks per row and $h = N_c (12 G^2 + 200 G)$ bytes per Superphénix lane (4.3 GB at 220,560 cells × 33G). The margin is $mu = 1.5$ on the synthetic core and $mu = 1$ on the Superphénix core, which relies on the retry: a batch that runs out of device memory halves its lanes and restarts. Lanes recreate their device sessions at each batch.

*Implementation:* `atome-cli` (`bepu/ensemble.rs`), `atome-neutronics` (`cmfd/resident/batched.rs`), `atome-cuda` (`sp3_gpu/resident/batched.rs`).

== Statistics & Outputs <sec:num-uq-stats>

`stats::summarize` reports, per output over the $N_"ok"$ finite replicas, the mean, the standard deviation ($N_"ok" - 1$), both the one-sided (`C20`) and simultaneous two-sided 95/95 Wilks orders and bounds (`WILKS_TWO_SIDED_95_95_SIZES = [93, 153]`), and the Spearman correlation with each input (exact mid-rank averaging on ties via `stats::ranks`, returning `0` for constant samples; with covariances, each nuclide-reaction input is collapsed via its fast-core reaction-rate-weighted group multiplier `weighted_group_mean`, falling back to flux or uniform mean). The steady stage writes a machine-readable uncertain-input specification `inputs.csv` (`write_bepu_inputs_spec_csv`) and plots empirical CDFs $F(y_((i))) = i slash N_"ok"$. Transient fan charts give, at each grid time, the mean and the Wilks bounds of that time's values (the sample range below 59 replicas) over the window every replica completed; the envelope is pointwise, not a band for whole trajectories. The steady and transient stages write `replicas.csv`, `summary.csv` and `failed.csv`; `m8c_summary.csv` holds one row per stage.

== Verification Gates & Proof Obligations <sec:num-uq-verification>

*Replica parity.* Host lanes match their single-lane solves bit for bit in $k$, flux, residual and cycles (`batched_sp3` test, 10 lanes); on the T4 and the L4 the six device lanes of `gpu_batched_lanes_match_single_lane_device_solves` were bit-identical to single-lane device solves (REVIEW §21.9--§21.10). The S-curve stage prints its verdict against the $|Delta k| <= 10^(-10)$ gate. On the CPU its two passes agree to $8.9 times 10^(-16)$ (`fast`); on the device the independent pass uses the device coarse solve and the lanes the host one (REVIEW §22.9), so the gate compares two solves converged to $10^(-10)$: $1.46 times 10^(-11)$ on the G4, flux-shape difference $3.67 times 10^(-8)$. The pin-power parity of the design note ($10^(-8)$) is not checked.

*Linear cross-check.* `uq-ensemble --linear-check` compares each replica's $delta k slash k$ with $sum_p S_p (m_p - 1)$ on the same samples, $S_p$ coming from the exact discrete adjoint (@eq:disc-adjoint); the variance of the predictions estimates $S^T C S$ while no draw is clamped. At $10^(-3)$ times the nominal deviations the variance ratio is $1.000004$ (REVIEW §20.3).

#figure(
  table(
    columns: (0.4fr, 2.6fr, 1.5fr),
    [*ID*], [*Proved by Creusot*], [*Checked otherwise*],
    [`C19`], [`uq_sampler`: counter of @eq:uq-counter exact, below $N d D$ or `None` on overflow, inverted and injective; Fisher--Yates partner $<= i$], [Kani: LHS uniform in $(0, 1)$ for $N <= 2^16$; clamped multiplier in range and positive, NaN included],
    [`C20`], [`wilks`: order switching at 59, 93, 124; order-statistic indices inside the sample], [$beta(N_m, m)$: unit test],
    [`C21` / `C47`], [`batch_layout`: exact batch size or `None`, offsets in range and inverted; lane slots in range for $<= 64$ lanes; lane mask 1 exactly on active lanes; `K=4` shared-base register-tile partition bijection & sparse `<= 25%` perturbation overlay CSR validator], [Kani: three harnesses],
  ),
  caption: [BEPU proof obligations (`make creusot-prove`: `Proved (330 files)`). Independence, SplitMix64 quality and the floating-point parity of lanes are outside the proofs.],
) <tab:uq-proofs>

== Measured Performance <sec:num-uq-perf>

#figure(
  table(
    columns: (1.2fr, 0.55fr, 2.5fr),
    [*Stage*], [*Target*], [*G4, `extreme` tier (`docs/results_gpu/g4/m8c_bench/`)*],
    [21-point 33G S-curve], [5 s], [baseline batched 24.8 s (20 lanes, 2 batches, 40.1 GiB), independent 20.7 s; worth 4,744 pcm; shared-base `K=4` fast path (`C47`) wired for `<= 5 s` rerun],
    [93 coupled steady replicas], [60 s], [96.3 s (synthetic; live 22-nuclide `JEFF-3.3`: 410.4 s); $sigma(k_"hot")$ = 1,582 pcm; upper bound of $T_"f,peak"$ 2,936 K (1-sided) / 2,976 K (2-sided), lower melt margin 87.8 K / 47.8 K],
    [93 × 100 s CRW / ULOF], [5 min], [10.94 s / 7.67 s (host CPU, 8 × 18 RZ; CRW `.atgtt` `17.18x` @ `1.0e-6`); CRW 1-sided upper 1.448 / 2,448 K (2-sided 1.522 / 2,480 K); ULOF: all 93 boil, 1-sided order-2 lower boiling time 17.0 s],
  ),
  caption: [M8c stages on the RTX PRO 6000 (G4), synthetic data, no failed replica. Batched Tier 2b steady replicas are implemented in `bepu-hero` Regime A (`93` live 22-nuclide `JEFF-3.3` replicas, `72.72 GiB`, `319.7 s` / `3.44 s/rep`, `75.5 s` Tier 2b TH) alongside Regime B (`59L x 2B`, `61.37 GiB`, `115.6 s` / `1.24 s/rep`).],
) <tab:uq-perf>

The `K=4` register-tiled shared-base `CompactSp3` S-curve fast path (`C47`, single-batch `21`-lane dispatch without the redundant cold midpoint pre-solve), GPU 3D `33G` depletion (`deplete-3d-bench-gpu`), and GPU 3D space-time `PCQM` linear solver (`GpuSpaceTimeLinear`, `transient-3d-bench-gpu`) are now implemented and parity-verified locally; live G4/H100 timing confirmation is queued in `docs/RUNBOOK_G4_VPS.md`, Step 1g.

== Limitations <sec:num-uq-limits>

#validity-box([BEPU Engine as Built])[
  - Live 22-nuclide `JEFF-3.3` Schema `2.0.0` covariance ensembles execute via `bepu-bench --bundle` and `bepu-hero --bundle` with `/region_nuclides/` propagation. Covariances remain per nuclide, without MF34 or cross-nuclide terms, and leave self-shielding factors unperturbed.
  - Synthetic baseline steady replicas in @tab:uq-perf use the two-group bundle with Tier-1 channels and no thermal expansion; `bepu-hero` Regime A batches explicit Tier 2b subchannel/pin TH on Blackwell GPUs. Transients use the Phénix RZ fixture and stop at sodium boiling.
  - Batched lanes still solve their coarse problems on the host; Sobol sampling and a Superphénix critical search are not implemented. `bepu-bench --covariance` is parsed but unused.
  - For an output constant over the ensemble, mid-rank averaging yields zero rank variance and `pearson` returns `0.0` cleanly (no artificial tie-breaking correlation).
]
