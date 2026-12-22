#import "../common/template.typ": *
#import "../common/notation.typ": *

= Physical Verification & Benchmark Reference Suite <sec:phys-validation>

This chapter defines the analytical verification problems and the open international Sodium-cooled Fast Reactor benchmarks against which the physical model of ATOME-SPEC-01 and its numerical implementation in ATOME-SPEC-02 are validated. It separates two tiers of evidence: (a) the synthetic-data workflow suite exercising every benchmark driver end to end (@sec:phys-current-results), and (b) the live 22-nuclide `JEFF-3.3` 1968G $arrow.r$ 33G Superphénix validation against continuous-energy OpenMC 0.15 (@sec:phys-jeff33-results).

== Analytical Verification Cases <sec:phys-analytical>

Before validating against complex 3D heterogeneous cores, every continuous physical operator must reproduce closed-form analytical solutions. Each case below is an automated test of the Service B workspace:

1. *Infinite Homogeneous Multi-Group Medium ($kinf$):*
   For spatially uniform material with $grad phi0hatg(g) = grad phi2g(g) = arrow(0)$ and zero leakage, @eq:sp3-canonical forces $phi2g(g) = 0$ identically (zero anisotropic moment in an infinite isotropic medium) and reduces @eq:keff-forward to the $G times G$ matrix eigenvalue problem:
   $ Sigmatg(g) phi0g(g) - sum_(g'=1)^G Sigmas(0, g', g) phi_(0,g') = 1 / kinf chi_g sum_(g'=1)^G nuSigmafg(g') phi_(0,g'). $ <eq:kinf-analytical>
   In the two-group no-upscatter case ($G = 2$, $Sigmas(0, 2, 1) = 0$, $chi_1 = 1, chi_2 = 0$, assuming negligible $(n,2n)$ so $Sigmatg(g) - Sigmas(0,g,g) = Sigmaag(g) + sum_(g'!=g) Sigmas(0,g,g')$), the exact closed-form eigenvalue is
   $ kinf = (nuSigmafg(1)) / (Sigmaag(1) + Sigmas(0, 1, 2)) + (Sigmas(0, 1, 2)) / (Sigmaag(1) + Sigmas(0, 1, 2)) dot.op (nuSigmafg(2)) / Sigmaag(2). $ <eq:two-group-kinf>
   Tests: `analytical_kinf_two_group_and_upscatter_multigroup` (eigensolver, including a three-group case with up-scattering) and the M0/M1 bundle check of @eq:two-group-kinf (parity below $10^(-13)$).

2. *1D Bare Homogeneous Slab & 2D Bare Finite Cylinder (#P1 and #SP3 Buckling):*
   On a bare homogeneous 1D slab of half-thickness $a$ or a 2D finite cylinder of radius $R$ and height $H$, the Helmholtz eigenfunctions satisfy $lapl phi_(m,g) = -B^2 phi_(m,g)$. Under extrapolated zero-flux Dirichlet boundaries (available as an analytical verification boundary option alongside Marshak vacuum conditions, or directly using the exact transcendental Marshak buckling condition @brantley2000), $B^2 = (pi / (2 tilde(a)))^2$ (slab) or $B^2 = (2.404826 / tilde(R))^2 + (pi / tilde(H))^2$ (cylinder). Substituting $-divg (D0g(g) grad) -> D0g(g) B^2$ and $-5 divg (D2g(g) grad) -> 5 D2g(g) B^2$ into @eq:sp3-operators yields exact analytical #SP3 vs. #P1 critical buckling eigenvalues $keff (B^2)$ for verifying transport-correction improvements over diffusion @bell1970 @brantley2000. Test: `analytical_1d_slab_and_2d_cylinder_buckling_p1_and_sp3`, in which the Richardson-extrapolated finite-volume eigenvalues match the analytical #P1 and #SP3 values to $10^(-6)$ and the #SP3 value exceeds the #P1 one; the nodal method has its own buckling tests (Document 2).

3. *Exact 3-Nuclide Bateman Chain & Step-Flux $attach("Xe", tl: 135)$ Analytical Transient:*
   For pure serial transmutation/decay $N_1 limits(arrow.r.long)^(r_(1 -> 2)) N_2 limits(arrow.r.long)^(r_(2 -> 3)) N_3$ with constant pairwise-distinct effective removal rates $lambda_("eff",k) = lambda_k + 10^(-24) sum_g sigma_("dest",k,g) phi0g(g)$ ($k in {1, 2, 3}$, $lambda_("eff",1), lambda_("eff",2), lambda_("eff",3)$ pairwise distinct), constant forward transfer rates $r_(j -> k) = b_(j -> k) lambda_j + 10^(-24) sum_g sigma_((n,gamma), j -> k, g) phi0g(g)$, and initial condition $(N_(1,0), 0, 0)^T$:
   $ N_1 (t) &= N_(1,0) e^(-lambda_("eff",1) t), \
     N_2 (t) &= N_(1,0) r_(1 -> 2) / (lambda_("eff",2) - lambda_("eff",1)) (e^(-lambda_("eff",1) t) - e^(-lambda_("eff",2) t)), \
     N_3 (t) &= N_(1,0) r_(1 -> 2) r_(2 -> 3) [ e^(-lambda_("eff",1) t)/((lambda_("eff",2) - lambda_("eff",1))(lambda_("eff",3) - lambda_("eff",1))) + e^(-lambda_("eff",2) t)/((lambda_("eff",1) - lambda_("eff",2))(lambda_("eff",3) - lambda_("eff",2))) \
     & quad + e^(-lambda_("eff",3) t)/((lambda_("eff",1) - lambda_("eff",3))(lambda_("eff",2) - lambda_("eff",3))) ], $ <eq:bateman-3nuclide>
   paired with the exact analytical post-shutdown $attach("I", tl: 135)$--$attach("Xe", tl: 135)$ peaking curve from @eq:xe-sm-chains @stacey2018. Tests: `analytical_3_nuclide_bateman_chain_stiffness_1e12` (error below $10^(-12) abs(N(0))$ for CRAM-16 and CRAM-14) and `post_shutdown_i135_xe135_peaking_and_sm149_poison_chains` (relative error below $10^(-12)$ with CRAM-16, $10^(-8)$ with CRAM-14).

4. *Steady-State 1D Radial Annular Fuel Pin Conduction:*
   For constant thermal conductivity $k_f$, uniform volumetric heat source $qtriple_0$, adiabatic inner bore $r = R_"in"$, and fixed pellet outer temperature $T(R_"fo") = T_"fo"$, integrating @eq:radial-conduction yields the exact analytical radial profile:
   $ T(r) = T_"fo" + qtriple_0 / (4 k_f) (R_"fo"^2 - r^2) - (qtriple_0 R_"in"^2) / (2 k_f) ln (R_"fo" / r), quad r in [R_"in", R_"fo"]. $ <eq:radial-pin-analytical>
   Test: `analytical_radial_pin_conduction_o2_solid_and_annular`, which requires an observed $L_2$ order of at least $1.95$ and a pin power balance to $10^(-12)$, for solid and annular pellets.

== Open International SFR & Superphénix Benchmarks <sec:phys-benchmarks>

Full-core multiphysics validation targets four international SFR benchmark specifications, extended by two thermal-hydraulic and uncertainty studies (@tab:benchmarks). The drivers reproduce the benchmark scenarios on Atome's own models; none yet reproduces a benchmark geometry and composition together with evaluated nuclear data. Full-primary-loop buoyancy tests @iaea2013_td1703 need a primary-loop model, which the roadmap defers without assigning a milestone.

#figure(
  table(
    columns: (1.05fr, 1.75fr, 1.45fr),
    [*Benchmark Suite*], [*What Atome Runs (driver)*], [*Reference Observables & Status*],
    [*Superphénix Start-Up Core Benchmark, Part I* @ponomarev2022_p1], [`spx-bench` / `spx-scorecard`: the $919$-assembly `CMP` map (@tab:spx-core), Hex-$Z$ #SP3 on `Tri(2)` $times 60$ layers ($1 thin 323 thin 360$ cells), synthetic two-group bundle `BUILTIN-SPX-V15-2G`. `Conf1` (rods out) and `Conf2` (both SCP banks $40 thin "cm"$ in) at $T_"fuel" = 900 thin "K"$, $Tcool = 720 thin "K"$; adjoint kinetics; $KD$ from $600$ to $1500 thin "K"$; active-zone sodium voiding (IC, IC + OC); $21$-point SCP S-curve; $120 degree$ sector parity; coupled hot full power with $941$ pins and $117 thin 493$ reconstructed pin powers], [Reference: critical $keff$, fission power maps, $beff = 370.7 thin "pcm"$, $LambdaGen = 4.94 times 10^(-7) thin "s"$, zone-wise Doppler ($300 -> 600 thin "K"$ and $300 -> 900 thin "K"$, rods out; $-1135 thin "pcm"$), Na void ($+853 \/ +968 thin "pcm"$), axial/diagrid coefficients, CSD S-curve ($-10\%$ to $+110\%$). Not computed: zone-wise Doppler, expansion coefficients, power-map comparison],
    [*Continuous-Energy OpenMC 0.15 Superphénix Reference* @romano2015 @faure2019], [`accuracy-pass` / `spx-ce-bench`: $919$-assembly `CMP`, `C1D`, and `Nominal` cores on the 22-nuclide `JEFF-3.3` 1968G $arrow.r$ 33G bundle (`PURR` + `iwt = -4`, default PCHIP $ln sigZero$, `current-s1`), `Tri(2)` Trigonal-$Z$ NEM and 3D `DGFEM-P1` $S_N$ $S_4 P_3$, plus `CMP` effects (`21-SCP`, Na void, Doppler $K_D$) and C3-folded fissile power maps], [APOLLO3-grade targets @faure2019: $abs(Delta k) <= 32 thin "pcm"$ nominal / $<= 15 thin "pcm"$ voided; Na void $<= 47 thin "pcm"$ & $<= 2.6 thin %$; $K_D <= 3 thin %$ fissile / $<= 4 thin %$ fertile; rod worth $<= 1.8 thin %$; power mean $<= 0.6 thin %$, max $<= 2.1 thin %$. Live results in @sec:phys-jeff33-results; 9-state (`7 hom` + `2 het`) multi-seed reference pack queued for VPS execution],
    [*Superphénix Start-Up Core Benchmark, Part II* @ponomarev2022_p2], [`phenix-crw-bench`, first leg: a $-25 thin "pcm"$ reactivity step on the $R$-$Z$ transient fixture ($100 thin "MW"_"th"$, synthetic two-group data), coupled #SP3 PCQM and multi-channel TH, without expansion feedback], [Reference: control rod withdrawal & protected/unprotected flow transients, peak fuel/clad/Na temperatures, axial/radial/CRDL reactivity components. Not run on the Superphénix core],
    [*OECD/NEA SFR Core Benchmark* @nea2016_sfr], [`oecd-sfr-bench`: three synthetic two-zone $R$-$Z$ cores (oxide, carbide, metal; $1.2 thin "GW"_"th"$) depleted with CRAM-16 on the three-nuclide chain $attach("U", tl: 238) -> attach("Pu", tl: 239) -> attach("Pu", tl: 240)$ (@sec:phys-poisons)], [Reference: BOC/EOC $keff$ burnup swing, Doppler, Na void worth, CR worth, actinide inventories ($attach("U", tl: 238)$, $attach("Pu", tl: 239..242)$, minor actinides). Benchmark cores, compositions and ECCO-33 data not modelled],
    [*IAEA PHÉNIX End-of-Life (EOL) Experiments* @iaea2014_td1742 @iaea2013_td1703], [`phenix-crw-bench`, second leg: a $0.50 thin "$"$ withdrawal over $2 thin "s"$ on the $R$-$Z$ fixture at $160 thin "MW"_"th"$ and $900 thin "kg/s"$, with ($w_"pad" = 0.5$) and without above-core load-pad expansion], [Reference: asymmetric rod-withdrawal power tilt & thermal feedback (TECDOC-1742); natural circulation (TECDOC-1703) not implemented. Phénix geometry not modelled],
    [*Superphénix KGH balance* (start-up measurements)], [`kgh-bench`: four coupled steady states of @sec:phys-kgh on the $R$-$Z$ demonstration core, synthetic two-group data], [Reference: $k = -1.41$, $g = -1.2 thin "pcm/K"$, $h = -3.1 thin "pcm/%"$ @garcia_cervantes2019],
    [*Subchannel & uncertainty studies*], [`subchannel-bench`: subchannel zoom (@sec:phys-subchannel) on the limiting assemblies; `bepu-bench` / `bepu-hero`: batched 33-group S-curve and BEPU ensembles (steady state; CRW and ULOF transients; $N = 59$ one-sided or $N = 93$ two-sided 95/95 Wilks SRS)], [No external reference: comparison with `DASSH` @atz2021 not yet run; Wilks 95/95 bounds @wilks1941 @glaeser2008 and rank sensitivities (Document 2)],
  ),
  caption: [Open international SFR verification and validation benchmark matrix: reference scope and the drivers that run today.],
) <tab:benchmarks>

== Current Results (Synthetic Nuclear Data Workflow Suite) <sec:phys-current-results>

@tab:current-results collects the outputs of the synthetic-data drivers of @tab:benchmarks: the two-group `BUILTIN-SPX-V15-2G`, demonstration bundles, and analytic 33-group tables. The differences from the reference values therefore measure the synthetic data, not the model (for example, the synthetic bundle gives a Doppler constant of $-4052 thin "pcm"$ against $-1135 thin "pcm"$, and the KGH core is supercritical at nominal state, $keff = 1.342$). Evaluated `JEFF-3.3` validation against continuous-energy OpenMC is reported separately in @sec:phys-jeff33-results.

#figure(
  table(
    columns: (1.7fr, 1.1fr, 1.5fr),
    [*Observable*], [*Reference*], [*Atome (synthetic data)*],
    [`Conf1` / `Conf2` $keff$], [---], [$1.02760832$ / $0.98688181$],
    [$beff$, $LambdaGen$ (`Conf2` adjoint)], [$370.7 thin "pcm"$, $4.94 times 10^(-7) thin "s"$], [$358.7 thin "pcm"$, $1.24 times 10^(-6) thin "s"$],
    [Doppler constant $KD$], [$-1135 thin "pcm"$], [$-3723 thin "pcm"$ ($600 -> 1500 thin "K"$)],
    [Na void, IC / IC + OC (`Conf1`)], [$+885$ / $+968 thin "pcm"$], [$+1893$ / $+2159 thin "pcm"$],
    [SCP banks, full insertion worth], [---], [$-11 thin 513 thin "pcm"$ ($21$ points)],
    [Coupled hot full power: peak fuel / inner clad / max outlet Na], [---], [$2709$ / $890.5$ / $864.3 thin "K"$; radial blanket flow $7.72 thin %$],
    [`Tri(1)` Trigonal-$Z$ NEM vs. `Tri(2)` FVM ($919$ assemblies; FVM $882 thin 240$ cells)], [---], [$Delta keff = -60.8 thin "pcm"$; assembly power $0.352 thin %$ max, $0.122 thin %$ RMS],
    [$-25 thin "pcm"$ step ($R$-$Z$)], [---], [Final relative power $0.973$],
    [Phénix-type $0.50 thin "$"$ CRW, with / without load pads], [---], [Peak relative power $1.375$ / $1.385$; outlet rise $18.7$ / $19.7 thin "K"$; peak fuel $2174 thin "K"$, inner clad $972.9 thin "K"$],
    [OECD-type cycle: oxide / carbide / metal], [---], [Burnup $34.57$ / $29.44$ / $26.40 thin "GWd/tHM"$; $Delta rho = -13 thin 267$ / $-6965$ / $-3680 thin "pcm"$; $BR$ $1.038 -> 1.133$ / $1.182 -> 1.213$ / $1.267 -> 1.258$],
    [KGH coefficients $k$, $g$ ($"pcm/K"$), $h$ ($"pcm/%"$)], [$-1.41$, $-1.2$, $-3.1$], [$-2.39$, $-0.69$, $-9.45$],
  ),
  caption: [Current benchmark outputs (`docs/results_gpu/g4/m7a_scorecard/spx_startup/spx_startup_summary.csv`, `docs/results_gpu/g4/m7b_bench/m7b_summary.csv`, and CPU `docs/results/m7a_scorecard/{phenix_crw,oecd_burnup}/` and `docs/results/kgh_bench/kgh_summary.csv`).],
) <tab:current-results>

== Live JEFF-3.3 Validation Against Continuous-Energy OpenMC <sec:phys-jeff33-results>

@tab:jeff33-results summarizes the measured `accuracy-pass` comparison on homogeneous 919-assembly Superphénix decks (`hom` mode) using the 22-nuclide `JEFF-3.3` ECCO-1968 $arrow.r$ 33G bundle (`PURR` unresolved-resonance tables, `iwt = -4` flux calculator, default Fritsch--Carlson PCHIP interpolation in $ln sigZero$, `current-s1` transport condensation, and 24-region state branches). Reactivity errors are split into nuclear-data condensation error ($Delta rho_"data"$) and deterministic solver error ($Delta rho_"solver"$), as defined in Document 2. All three core loadings satisfy the raw $abs(Delta rho_"data") <= 32 thin "pcm"$ bar without cancellation, and all three `CMP` reactivity effects pass the APOLLO3 @faure2019 gates.

#figure(
  table(
    columns: (1.5fr, 1.35fr, 1.15fr, 0.9fr),
    [*Case / Observable*], [*Solver / Value*], [*Error vs. OpenMC CE*], [*APOLLO3 Gate*],
    [`CMP` core (`Tri(2)` NEM, `nz = 18`)], [$Delta rho_"data" = +31.8 thin "pcm"$; $Delta rho_"total" = -28.3 thin "pcm"$], [$Delta k = -30.5 thin "pcm"$; C3 power $0.55 \/ 0.66 \/ 1.46 thin %$], [$abs(Delta rho) <= 32 thin "pcm"$; $0.6 \/ 1.0 \/ 2.1 thin %$ (PASS)],
    [`C1D` core (`Tri(2)` NEM, `nz = 18`)], [$Delta rho_"data" = +26.4 thin "pcm"$; $Delta rho_"total" = -25.8 thin "pcm"$], [$Delta k = -26.0 thin "pcm"$; C3 power $0.38 \/ 0.45 \/ 1.09 thin %$], [$abs(Delta rho) <= 32 thin "pcm"$; $0.6 \/ 1.0 \/ 2.1 thin %$ (PASS)],
    [`Nominal` core (`Tri(2)` NEM, `nz = 18`)], [$Delta rho_"data" = +28.5 thin "pcm"$; $Delta rho_"total" = -29.6 thin "pcm"$], [$Delta k = -33.1 thin "pcm"$ ($k^2 approx 1.12$); C3 power $0.29 \/ 0.34 \/ 0.81 thin %$], [$abs(Delta rho) <= 32 thin "pcm"$; $0.6 \/ 1.0 \/ 2.1 thin %$ (PASS)],
    [`CMP` `21-SCP` rod worth], [$-9213.9$ vs. $-9326.5 plus.minus 14.8 thin "pcm"$], [$+112.5 thin "pcm"$ ($-1.21 thin %$)], [$<= 1.8 thin %$ (PASS)],
    [`CMP` fissile Na void worth], [$+1825.9$ vs. $+1803.7 plus.minus 10.3 thin "pcm"$], [$+22.2 thin "pcm"$ ($+1.23 thin %$)], [$<= 47 thin "pcm"$ & $<= 2.6 thin %$ (PASS)],
    [`CMP` fuel Doppler $KD$], [$-1092.1$ vs. $-1077.9 plus.minus 5.5 thin "pcm"$], [$-14.2 thin "pcm"$ ($+1.32 thin %$)], [$<= 3 thin %$ (PASS)],
    [`CMP` 3D `DGFEM-P1` $S_N$ $S_4 P_3$ (`Tri(1) × 40L`)], [$k = 1.037851$ vs. $1.037808 plus.minus 8.2 thin "pcm"$ ($+35.5_"data" - 31.5_"solver"$)], [$Delta rho = +4.0$ ($Delta k = +4.3 thin "pcm"$); C3 power $0.87 \/ 0.99 \/ 2.04 thin %$], [$abs(Delta rho)$ PASS; `Tri(2)` GPU power target],
  ),
  caption: [Measured 22-nuclide `JEFF-3.3` Superphénix validation against continuous-energy OpenMC 0.15 (`hom` decks, C3-folded fissile power reported as mean / RMS / max).],
) <tab:jeff33-results>

Open reference items remaining on the multi-seed OpenMC campaign (`scripts/vps_openmc_run.sh`, $9$ states: $7$ `hom` + $2$ `het`) are the voided-$k$ gate ($<= 15 thin "pcm"$, requiring $sigma_k <= 3.75 thin "pcm"$), the separate fissile vs. fertile Doppler split ($<= 3 thin % \/ <= 4 thin %$), and the heterogeneous ARO/ARI control-rod equivalence pair.

== Subchannel Comparison & Uncertainty Ensembles <sec:phys-th-uq-results>

*Subchannel model (*`docs/results_gpu/g4/m8a_bench/m8a_summary.csv`*).* Two sets of cases are run. The first is a stand-alone MOX assembly ($8.5 thin "MW"$, $42.7 thin "kg/s"$, $1 thin "m"$ heated length, pin powers tilted linearly by $20 thin %$ across the bundle). There the flow split is $X_1 \/ X_2 \/ X_3 = 0.972 \/ 1.127 \/ 0.903$ and the mixing parameters are $epsilon_1^* = 0.0293$, $C_(1 L) = 0.126$ and $kappa_s = 1.337$. The spread of subchannel outlet temperatures falls from $157.4 thin "K"$ without inter-subchannel exchange to $131.4 thin "K"$ with wire-sweep mixing, and to $126.9 thin "K"$ with swirl and conduction added. The same tilt gives a spread of $30.9 thin "K"$ in a radial blanket assembly ($0.45 thin "MW"$, $9.2 thin "kg/s"$). The second set zooms on the $37$ highest-power fissile assemblies of the coupled hot-full-power state ($37 times 546 = 20 thin 202$ subchannels). Resolving their subchannels raises the peak fuel temperature from the paired-peak-pin estimate of $2652.0 thin "K"$ to $2699.1 thin "K"$, and the peak inner cladding temperature from $885.0$ to $910.4 thin "K"$. The minimum boiling margin is $349.7 thin "K"$, and every assembly energy balance closes to $2.4 times 10^(-14)$. These are model-to-model comparisons only; no external subchannel code or experiment has been compared.

*Uncertainty ensembles (*`docs/results_gpu/g4/m8c_bench/`*, synthetic baseline).* The ensembles sample the nuclear-data multipliers of @sec:phys-covariances and the closure multipliers of @sec:phys-closure-unc; the transient ensembles add $beff$, Doppler, neutron speed, fuel expansion, and rod worth (CRW) or flow halving time (ULOF). Production `JEFF-3.3` Schema `2.0.0` covariance ensembles also run on GPU via `bepu-bench --bundle` and `bepu-hero --bundle` (with simultaneous two-sided 95/95 Wilks SRS defaulting to $N = 93$ replicas on Blackwell G4, Document 2).
- *S-curve:* the $21$ SCP insertion points on `Tri(1)` $times 40$ layers and $33$ groups ($220 thin 560$ cells) give a worth of $4744 thin "pcm"$; the batched lanes reproduce the independent solves to $abs(Delta keff) <= 1.46 times 10^(-11)$.
- *Steady state* ($93$ replicas, `Tri(1)` $times 40$, two groups): the standard deviation of $keff$ is $1582 thin "pcm"$. The peak fuel temperature has a nominal value of $2702.1 thin "K"$, a one-sided order-2 Wilks 95/95 upper bound of $2935.5 thin "K"$, and a simultaneous two-sided 95/95 upper bound of $2975.6 thin "K"$. The margin to fuel melting has lower bounds of $87.8 thin "K"$ (one-sided) and $47.8 thin "K"$ (two-sided). The peak fuel temperature ranks first against the fuel conductivity (Spearman $-0.81$) and then the gap conductance ($-0.51$).
- *Control-rod withdrawal* ($93$ replicas of $100 thin "s"$, $R$-$Z$ $8 times 18$): one-sided order-2 upper bounds $1.448$ on the peak relative power and $2448 thin "K"$ on the peak fuel temperature (two-sided $1.522$ / $2480 thin "K"$); no replica boils.
- *Unprotected loss of flow* (same fixture, coast-down of @sec:phys-spx): all $93$ replicas reach the boiling margin; the one-sided order-2 lower bound of the time to boiling is $17.0 thin "s"$ (mean $21.9 thin "s"$), and the one-sided upper bound of the peak fuel temperature is $2107 thin "K"$ (two-sided $2126 thin "K"$).
