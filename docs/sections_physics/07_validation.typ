#import "../common/template.typ": *
#import "../common/notation.typ": *

= Physical Verification & Benchmark Reference Suite <sec:phys-validation>

This chapter defines the exact analytical verification problems and open international Sodium-cooled Fast Reactor benchmarks against which the physical model of ATOME-SPEC-01 and its numerical implementation in ATOME-SPEC-02 are validated.

== Analytical Verification Cases <sec:phys-analytical>

Before validating against complex 3D heterogeneous cores, every continuous physical operator must reproduce closed-form analytical solutions:

1. *Infinite Homogeneous Multi-Group Medium ($kinf$):*
   For spatially uniform material with $grad phi0hatg(g) = grad phi2g(g) = arrow(0)$ and zero leakage, @eq:sp3-canonical forces $phi2g(g) = 0$ identically (zero anisotropic moment in an infinite isotropic medium) and reduces @eq:keff-forward to the $G times G$ matrix eigenvalue problem:
   $ Sigmatg(g) phi0g(g) - sum_(g'=1)^G Sigmas(0, g', g) phi_(0,g') = 1 / kinf chi_g sum_(g'=1)^G nuSigmafg(g') phi_(0,g'). $ <eq:kinf-analytical>
   In the two-group no-upscatter case ($G = 2$, $Sigmas(0, 2, 1) = 0$, $chi_1 = 1, chi_2 = 0$, assuming negligible $(n,2n)$ so $Sigmatg(g) - Sigmas(0,g,g) = Sigmaag(g) + sum_(g'!=g) Sigmas(0,g,g')$), the exact closed-form eigenvalue is
   $ kinf = (nuSigmafg(1)) / (Sigmaag(1) + Sigmas(0, 1, 2)) + (Sigmas(0, 1, 2)) / (Sigmaag(1) + Sigmas(0, 1, 2)) dot.op (nuSigmafg(2)) / Sigmaag(2). $ <eq:two-group-kinf>

2. *1D Bare Homogeneous Slab & 2D Bare Finite Cylinder (#P1 and #SP3 Buckling):*
   On a bare homogeneous 1D slab of half-thickness $a$ or a 2D finite cylinder of radius $R$ and height $H$, the Helmholtz eigenfunctions satisfy $lapl phi_(m,g) = -B^2 phi_(m,g)$. Under extrapolated zero-flux Dirichlet boundaries (available as an analytical verification boundary option alongside Marshak vacuum conditions, or directly using the exact transcendental Marshak buckling condition @brantley2000), $B^2 = (pi / (2 tilde(a)))^2$ (slab) or $B^2 = (2.404826 / tilde(R))^2 + (pi / tilde(H))^2$ (cylinder). Substituting $-divg (D0g(g) grad) -> D0g(g) B^2$ and $-5 divg (D2g(g) grad) -> 5 D2g(g) B^2$ into @eq:sp3-operators yields exact analytical #SP3 vs. #P1 critical buckling eigenvalues $keff (B^2)$ for verifying transport-correction improvements over diffusion @bell1970 @brantley2000.

3. *Exact 3-Nuclide Bateman Chain & Step-Flux $attach("Xe", tl: 135)$ Analytical Transient:*
   For pure serial transmutation/decay $N_1 limits(arrow.r.long)^(r_(1 -> 2)) N_2 limits(arrow.r.long)^(r_(2 -> 3)) N_3$ with constant pairwise-distinct effective removal rates $lambda_("eff",k) = lambda_k + 10^(-24) sum_g sigma_("dest",k,g) phi0g(g)$ ($k in {1, 2, 3}$, $lambda_("eff",1), lambda_("eff",2), lambda_("eff",3)$ pairwise distinct), constant forward transfer rates $r_(j -> k) = b_(j -> k) lambda_j + 10^(-24) sum_g sigma_((n,gamma), j -> k, g) phi0g(g)$, and initial condition $(N_(1,0), 0, 0)^T$:
   $ N_1 (t) &= N_(1,0) e^(-lambda_("eff",1) t), \
     N_2 (t) &= N_(1,0) r_(1 -> 2) / (lambda_("eff",2) - lambda_("eff",1)) (e^(-lambda_("eff",1) t) - e^(-lambda_("eff",2) t)), \
     N_3 (t) &= N_(1,0) r_(1 -> 2) r_(2 -> 3) [ e^(-lambda_("eff",1) t)/((lambda_("eff",2) - lambda_("eff",1))(lambda_("eff",3) - lambda_("eff",1))) + e^(-lambda_("eff",2) t)/((lambda_("eff",1) - lambda_("eff",2))(lambda_("eff",3) - lambda_("eff",2))) \
     & quad + e^(-lambda_("eff",3) t)/((lambda_("eff",1) - lambda_("eff",3))(lambda_("eff",2) - lambda_("eff",3))) ], $ <eq:bateman-3nuclide>
   paired with the exact analytical post-shutdown $attach("I", tl: 135)$--$attach("Xe", tl: 135)$ peaking curve from @eq:xe-sm-chains @stacey2018.

4. *Steady-State 1D Radial Annular Fuel Pin Conduction:*
   For constant thermal conductivity $k_f$, uniform volumetric heat source $qtriple_0$, adiabatic inner bore $r = R_"in"$, and fixed pellet outer temperature $T(R_"fo") = T_"fo"$, integrating @eq:radial-conduction yields the exact analytical radial profile:
   $ T(r) = T_"fo" + qtriple_0 / (4 k_f) (R_"fo"^2 - r^2) - (qtriple_0 R_"in"^2) / (2 k_f) ln (R_"fo" / r), quad r in [R_"in", R_"fo"]. $ <eq:radial-pin-analytical>

== Open International SFR & Superphénix Benchmarks <sec:phys-benchmarks>

Full-core multiphysics validation targets four international SFR benchmark specifications (@tab:benchmarks), noting explicitly that full-primary-loop buoyancy tests (IAEA-TECDOC-1703) are deferred to v2 once external IHX loop coupling is added.

#figure(
  table(
    columns: (1.2fr, 1.3fr, 1.5fr),
    [*Benchmark Suite*], [*Scope & Geometry*], [*Primary Validation Observables*],
    [*Superphénix Start-Up Core Benchmark, Part I* @ponomarev2022_p1], [3D full-core hexagonal MOX (190 IC / 168 OC, 225 RB, 18 diluents) + 21 CSD / 3 DSD absorbers (Conf1 / Conf2)], [Critical $keff$, fission power maps, $beff = 370.7 thin "pcm"$, $LambdaGen = 4.94 times 10^(-7) thin "s"$, zone-wise Doppler ($300 -> 600 thin "K"$ and $300 -> 900 thin "K"$, rods out; $-1135 thin "pcm"$), Na void ($+853 / +968 thin "pcm"$), axial/diagrid coefficients, CSD S-curve ($-10\%$ to $+110\%$)],
    [*Superphénix Start-Up Core Benchmark, Part II* @ponomarev2022_p2], [3D coupled neutronics / multi-channel TH / core-expansion transients], [Control rod withdrawal & protected/unprotected flow transients, peak fuel/clad/Na temperatures, axial/radial/CRDL reactivity components],
    [*OECD/NEA SFR Core Benchmark* @nea2016_sfr], [Large $3600 thin "MW"_"th"$ (oxide, carbide) & Medium $1000 thin "MW"_"th"$ (oxide, metal) SFR cores, ECCO-33 cross-sections, cycle burnup (v1: coupled TH on oxide cores; carbide/metal in isothermal neutronics/burnup mode)], [BOC/EOC $keff$ burnup swing, Doppler, Na void worth, CR worth, actinide inventories ($attach("U", tl: 238)$, $attach("Pu", tl: 239..242)$, minor actinides)],
    [*IAEA PHÉNIX End-of-Life (EOL) Experiments* @iaea2014_td1742 @iaea2013_td1703], [v1: Control Rod Withdrawal (TECDOC-1742); v2 (primary-loop extension): Natural Circulation (TECDOC-1703)], [v1: asymmetric rod-withdrawal power tilt & thermal feedback; v2: transition from forced to loop-driven natural sodium circulation],
  ),
  caption: [Open international SFR verification and validation benchmark matrix.],
) <tab:benchmarks>
