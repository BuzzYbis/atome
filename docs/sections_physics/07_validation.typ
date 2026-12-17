#import "../common/template.typ": *
#import "../common/notation.typ": *

= Physical Verification & Benchmark Reference Suite <sec:phys-validation>

This chapter defines the analytical verification problems and the open international Sodium-cooled Fast Reactor benchmarks against which the physical model of ATOME-SPEC-01 and its numerical implementation in ATOME-SPEC-02 are validated, and states what is run today. Every benchmark result reported so far uses synthetic nuclear data (@sec:phys-current-results). These results exercise the benchmark workflows end to end; they are not comparisons with the reference values, which require the `JEFF-3.3` bundle of Chapter 3.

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
    [*Superphénix Start-Up Core Benchmark, Part I* @ponomarev2022_p1], [`spx-bench` / `m7a-scorecard`: the $919$-assembly `CMP` map (@tab:spx-core), Hex-$Z$ #SP3 on `Tri(2)` $times 60$ layers ($1 thin 323 thin 360$ cells), synthetic two-group bundle `BUILTIN-SPX-V15-2G`. `Conf1` (rods out) and `Conf2` (both SCP banks $40 thin "cm"$ in) at $T_"fuel" = 900 thin "K"$, $Tcool = 720 thin "K"$; adjoint kinetics; $KD$ from $600$ to $1500 thin "K"$; active-zone sodium voiding (IC, IC + OC); $21$-point SCP S-curve; $120 degree$ sector parity; coupled hot full power with $941$ pins and $117 thin 493$ reconstructed pin powers], [Reference: critical $keff$, fission power maps, $beff = 370.7 thin "pcm"$, $LambdaGen = 4.94 times 10^(-7) thin "s"$, zone-wise Doppler ($300 -> 600 thin "K"$ and $300 -> 900 thin "K"$, rods out; $-1135 thin "pcm"$), Na void ($+853 \/ +968 thin "pcm"$), axial/diagrid coefficients, CSD S-curve ($-10\%$ to $+110\%$). Not computed: zone-wise Doppler, expansion coefficients, power-map comparison],
    [*Superphénix Start-Up Core Benchmark, Part II* @ponomarev2022_p2], [`phenix-crw-bench`, first leg: a $-25 thin "pcm"$ reactivity step on the $R$-$Z$ transient fixture ($100 thin "MW"_"th"$, synthetic two-group data), coupled #SP3 PCQM and multi-channel TH, without expansion feedback], [Reference: control rod withdrawal & protected/unprotected flow transients, peak fuel/clad/Na temperatures, axial/radial/CRDL reactivity components. Not run on the Superphénix core],
    [*OECD/NEA SFR Core Benchmark* @nea2016_sfr], [`oecd-sfr-bench`: three synthetic two-zone $R$-$Z$ cores (oxide, carbide, metal; $1.2 thin "GW"_"th"$) depleted with CRAM-16 on the three-nuclide chain $attach("U", tl: 238) -> attach("Pu", tl: 239) -> attach("Pu", tl: 240)$ (@sec:phys-poisons)], [Reference: BOC/EOC $keff$ burnup swing, Doppler, Na void worth, CR worth, actinide inventories ($attach("U", tl: 238)$, $attach("Pu", tl: 239..242)$, minor actinides). Benchmark cores, compositions and ECCO-33 data not modelled],
    [*IAEA PHÉNIX End-of-Life (EOL) Experiments* @iaea2014_td1742 @iaea2013_td1703], [`phenix-crw-bench`, second leg: a $0.50 thin "$"$ withdrawal over $2 thin "s"$ on the $R$-$Z$ fixture at $160 thin "MW"_"th"$ and $900 thin "kg/s"$, with ($w_"pad" = 0.5$) and without above-core load-pad expansion], [Reference: asymmetric rod-withdrawal power tilt & thermal feedback (TECDOC-1742); natural circulation (TECDOC-1703) not implemented. Phénix geometry not modelled],
    [*Superphénix KGH balance* (start-up measurements)], [`kgh-bench`: four coupled steady states of @sec:phys-kgh on the $R$-$Z$ demonstration core, synthetic two-group data], [Reference: $k = -1.41$, $g = -1.2 thin "pcm/K"$, $h = -3.1 thin "pcm/%"$ @garcia_cervantes2019],
    [*Subchannel & uncertainty studies* (M8a, M8c)], [`m8a-bench`: subchannel zoom (@sec:phys-subchannel) on the limiting assemblies; `m8c-bench`: batched 33-group S-curve and $59$-replica BEPU ensembles (steady state; CRW and ULOF transients)], [No external reference: the roadmap's comparison with the `DASSH` subchannel code @atz2021 has not been run; Wilks 95/95 bounds @wilks1941 @glaeser2008 and rank sensitivities (Document 2)],
  ),
  caption: [Open international SFR verification and validation benchmark matrix: reference scope and the drivers that run today.],
) <tab:benchmarks>

== Current Results (Synthetic Nuclear Data) <sec:phys-current-results>

@tab:current-results collects the outputs of the drivers of @tab:benchmarks. All of them use synthetic data: the two-group `BUILTIN-SPX-V15-2G`, M6 and demonstration bundles, and analytic 33-group tables. The differences from the reference values therefore measure the synthetic data, not the model. For example, the synthetic bundle gives a Doppler constant of $-4052 thin "pcm"$ against $-1135 thin "pcm"$, and the KGH core is supercritical at nominal state ($keff = 1.342$). The `JEFF-3.3` bundle (schema `2.0.0`, with covariances) is produced by `make colab-jeff33` and accepted by every driver through `--bundle`, but no reported result uses it yet. Without SPH factors (@sec:phys-sph), it would also leave the control-rod worths uncorrected. The acceptance bands of Document 2 (its benchmark acceptance-criteria table) can only be assessed on that bundle.

#figure(
  table(
    columns: (1.7fr, 1.1fr, 1.5fr),
    [*Observable*], [*Reference*], [*Atome (synthetic data)*],
    [`Conf1` / `Conf2` $keff$], [---], [$0.98747767$ / $0.97518527$],
    [$beff$, $LambdaGen$ (`Conf2` adjoint)], [$370.7 thin "pcm"$, $4.94 times 10^(-7) thin "s"$], [$354.9 thin "pcm"$, $9.84 times 10^(-7) thin "s"$],
    [Doppler constant $KD$], [$-1135 thin "pcm"$], [$-4052 thin "pcm"$ ($600 -> 1500 thin "K"$)],
    [Na void, IC / IC + OC (`Conf1`)], [$+885$ / $+968 thin "pcm"$], [$+3473$ / $+4202 thin "pcm"$],
    [SCP banks, full insertion worth], [---], [$-3598 thin "pcm"$ ($21$ points)],
    [Coupled hot full power: peak fuel / inner clad / max outlet Na], [---], [$2627$ / $883.3$ / $863.6 thin "K"$; radial blanket flow $7.72 thin %$],
    [`Tri(1)` Trigonal-$Z$ NEM vs. `Tri(2)` FVM ($919$ assemblies; FVM $882 thin 240$ cells)], [---], [$Delta keff = -37.2 thin "pcm"$; assembly power $0.257 thin %$ max, $0.121 thin %$ RMS],
    [$-25 thin "pcm"$ step ($R$-$Z$)], [---], [Final relative power $0.973$],
    [Phénix-type $0.50 thin "$"$ CRW, with / without load pads], [---], [Peak relative power $1.375$ / $1.385$; outlet rise $18.7$ / $19.7 thin "K"$; peak fuel $2174 thin "K"$, inner clad $972.9 thin "K"$],
    [OECD-type cycle: oxide / carbide / metal], [---], [Burnup $34.57$ / $29.44$ / $26.40 thin "GWd/tHM"$; $Delta rho = -13 thin 267$ / $-6965$ / $-3680 thin "pcm"$; $BR$ $1.038 -> 1.133$ / $1.182 -> 1.213$ / $1.267 -> 1.258$],
    [KGH coefficients $k$, $g$ ($"pcm/K"$), $h$ ($"pcm/%"$)], [$-1.41$, $-1.2$, $-3.1$], [$-2.39$, $-0.69$, $-9.45$],
  ),
  caption: [Current benchmark outputs (`docs/results/m7a_scorecard/spx_startup/spx_startup_summary.csv`, `phenix_crw/phenix_crw_summary.csv`, `oecd_burnup/oecd_cores_summary.csv`, `docs/results/m7b_validation/m7b_summary.csv`, `docs/results/kgh_bench/kgh_summary.csv`).],
) <tab:current-results>

== Subchannel Comparison & Uncertainty Ensembles <sec:phys-th-uq-results>

*Subchannel model (M8a,* `docs/results_gpu/m8a_bench/m8a_summary.csv`*).* Two sets of cases are run. The first is a stand-alone MOX assembly ($8.5 thin "MW"$, $42.7 thin "kg/s"$, $1 thin "m"$ heated length, pin powers tilted linearly by $20 thin %$ across the bundle). There the flow split is $X_1 \/ X_2 \/ X_3 = 0.972 \/ 1.127 \/ 0.903$ and the mixing parameters are $epsilon_1^* = 0.0293$, $C_(1 L) = 0.126$ and $kappa_s = 1.337$. The spread of subchannel outlet temperatures falls from $157.4 thin "K"$ without inter-subchannel exchange to $131.4 thin "K"$ with wire-sweep mixing, and to $126.9 thin "K"$ with swirl and conduction added. The same tilt gives a spread of $30.9 thin "K"$ in a radial blanket assembly ($0.45 thin "MW"$, $9.2 thin "kg/s"$). The second set zooms on the $37$ highest-power fissile assemblies of the coupled hot-full-power state ($37 times 546 = 20 thin 202$ subchannels). Resolving their subchannels raises the peak fuel temperature from the paired-peak-pin estimate of $2664.1 thin "K"$ to $2718.8 thin "K"$, and the peak inner cladding temperature from $879.5$ to $914.5 thin "K"$. The minimum boiling margin is $348.9 thin "K"$, and every assembly energy balance closes to $2.4 times 10^(-14)$. These are model-to-model comparisons only; no external subchannel code or experiment has been compared.

*Uncertainty ensembles (M8c,* `docs/results_gpu/g4/m8c_bench/`*, synthetic data without covariances).* The ensembles sample the nuclear-data multipliers of @sec:phys-covariances and the closure multipliers of @sec:phys-closure-unc; the transient ensembles add $beff$, Doppler, neutron speed, fuel expansion, and rod worth (CRW) or flow halving time (ULOF).
- *S-curve:* the $21$ SCP insertion points on `Tri(1)` $times 40$ layers and $33$ groups ($220 thin 560$ cells) give a worth of $4744 thin "pcm"$; the batched lanes reproduce the independent solves to $abs(Delta keff) <= 1.5 times 10^(-11)$.
- *Steady state* ($59$ replicas, `Tri(1)` $times 40$, two groups): the standard deviation of $keff$ is $1671 thin "pcm"$. The peak fuel temperature has a nominal value of $2631.6 thin "K"$ and a one-sided Wilks 95/95 upper bound of $2900.1 thin "K"$. The margin to fuel melting has a lower bound of $123.3 thin "K"$. The peak fuel temperature ranks first against the fuel conductivity (Spearman $-0.78$) and then the gap conductance ($-0.46$).
- *Control-rod withdrawal* ($59$ replicas of $100 thin "s"$, $R$-$Z$ $8 times 18$): upper bounds $1.448$ on the peak relative power and $2448 thin "K"$ on the peak fuel temperature; no replica boils.
- *Unprotected loss of flow* (same fixture, coast-down of @sec:phys-spx): all $59$ replicas reach the boiling margin; the lower bound of the time to boiling is $16.5 thin "s"$ (mean $21.8 thin "s"$), and the upper bound of the peak fuel temperature is $2126 thin "K"$.
