#import "../common/template.typ": *
#import "../common/notation.typ": *

= Multi-Group Neutronics (#SP3 & Diffusion Unified Formulation) <sec:phys-neutronics>

This chapter formulates the continuous time-dependent and steady-state multi-group neutron transport model. The general Simplified #P3 (#SP3) approximation @gelbard1960 @brantley2000 @hebert2020 is adopted as the unified master operator because it captures steep flux gradients across MOX/blanket/control-rod interfaces while retaining exact runtime reducibility to standard multi-group Diffusion (#P1).

== Arbitrary $G$-Group Energy Structure <sec:phys-groups>

The continuous neutron energy variable $E in [E_G, E_0]$ is partitioned into $G >= 1$ contiguous intervals $[E_g, E_(g-1)]$ ordered from highest to lowest energy:
$ E_0 > E_1 > dots > E_(g-1) > E_g > dots > E_G. $ <eq:energy-grid>
By convention, $g = 1$ denotes the fastest group and $g = G$ the slowest (thermal) group. For SFR steady-state and depletion validation, the French *ECCO-33* energy mesh @rimpault2002 ($G = 33$, spanning $19.640 thin "MeV"$ down to $1.0 times 10^(-5) thin "eV"$) serves as the reference structure (@tab:ecco33); the `JEFF-3.3` bundle of Chapter 3 is produced directly on it. The group count is a property of the nuclear-data bundle, not of the solver: Service A can condense a bundle onto any nested coarser structure (@sec:phys-condensation), and the Superphénix results reported so far use synthetic two-group bundles and synthetic 33-group tables (@sec:phys-current-results). All governing equations retain the full $G times G$ scattering matrix $Sigmas(ell, g', g)$, so thermal up-scattering ($g' > g$) is carried whenever the data contain it; the `JEFF-3.3` build disables it (`allow_upscatter = false`).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    [*Grp $g$*], [*Upper $E_(g-1)$ [eV]*], [*Grp $g$*], [*Upper $E_(g-1)$ [eV]*], [*Grp $g$*], [*Upper $E_(g-1)$ [eV]*],
    [$1$], [$1.9640 times 10^7$], [$12$], [$6.7379 times 10^4$], [$23$], [$3.0432 times 10^2$],
    [$2$], [$1.0000 times 10^7$], [$13$], [$4.0868 times 10^4$], [$24$], [$1.4863 times 10^2$],
    [$3$], [$6.0653 times 10^6$], [$14$], [$2.4788 times 10^4$], [$25$], [$9.1661 times 10^1$],
    [$4$], [$3.6788 times 10^6$], [$15$], [$1.5034 times 10^4$], [$26$], [$6.7904 times 10^1$],
    [$5$], [$2.2313 times 10^6$], [$16$], [$9.1188 times 10^3$], [$27$], [$4.0169 times 10^1$],
    [$6$], [$1.3534 times 10^6$], [$17$], [$5.5308 times 10^3$], [$28$], [$2.2603 times 10^1$],
    [$7$], [$8.2085 times 10^5$], [$18$], [$3.3546 times 10^3$], [$29$], [$1.3710 times 10^1$],
    [$8$], [$4.9787 times 10^5$], [$19$], [$2.0347 times 10^3$], [$30$], [$8.3153 times 10^0$],
    [$9$], [$3.0197 times 10^5$], [$20$], [$1.2341 times 10^3$], [$31$], [$4.0000 times 10^0$],
    [$10$], [$1.8316 times 10^5$], [$21$], [$7.4852 times 10^2$], [$32$], [$5.4000 times 10^(-1)$],
    [$11$], [$1.1109 times 10^5$], [$22$], [$4.5400 times 10^2$], [$33$], [$1.0000 times 10^(-1)$],
  ),
  caption: [Reference ECCO-33 energy group upper boundaries ($E_33 = 1.0 times 10^(-5) thin "eV"$) @rimpault2002.],
) <tab:ecco33>

== Time-Dependent Multi-Group #SP3 Equations <sec:phys-sp3>

Consider first the 1D planar multi-group Boltzmann neutron transport equation for the angular flux $psi_g (x, mu, t)$ @bell1970 @stacey2018:
$ 1 / vg pdv(psi_g, t) + mu pdv(psi_g, x) + Sigmatg(g) psi_g = sum_(ell=0)^3 (2 ell + 1)/2 P_ell (mu) sum_(g'=1)^G Sigmas(ell, g', g) phi_(ell,g') + 1/2 Q_("fiss"+"ext", g), $ <eq:boltzmann-1d>
where $P_ell (mu)$ are Legendre polynomials and the angular moments are $phi_(ell,g) = integral_(-1)^1 P_ell (mu) psi_g (x, mu, t) thin dd(mu)$. Expanding $psi_g$ up to $N = 3$ and projecting @eq:boltzmann-1d onto $P_0, P_1, P_2, P_3$ yields the planar #P3 system:
$ 1/vg pdv(phi_(0,g), t) + pdv(phi_(1,g), x) + Sigmatg(g) phi_(0,g) &= sum_(g'=1)^G Sigmas(0, g', g) phi_(0,g') + Q_("fiss",g) + Q_("ext",g), \
  1/vg pdv(phi_(1,g), t) + 1/3 pdv(phi_(0,g), x) + 2/3 pdv(phi_(2,g), x) + Sigma_(t 1,g) phi_(1,g) &= sum_(g' != g) Sigmas(1, g', g) phi_(1,g'), \
  1/vg pdv(phi_(2,g), t) + 2/5 pdv(phi_(1,g), x) + 3/5 pdv(phi_(3,g), x) + Sigma_(t 2,g) phi_(2,g) &= sum_(g' != g) Sigmas(2, g', g) phi_(2,g'), \
  1/vg pdv(phi_(3,g), t) + 3/7 pdv(phi_(2,g), x) + Sigma_(t 3,g) phi_(3,g) &= sum_(g' != g) Sigmas(3, g', g) phi_(3,g'), $ <eq:p3-1d>
where within-group scattering has been folded into $Sigma_(t ell, g) = Sigmatg(g) - Sigmas(ell, g, g)$.

Following Gelbard @gelbard1960, Brantley and Larsen @brantley2000, and standard #SP3 practice @hebert2020:
1. Odd-moment time derivatives ($1/vg thin pdv(phi_(1,g), t)$ and $1/vg thin pdv(phi_(3,g), t)$) are neglected (equivalent to assuming instantaneous current relaxation on scales much slower than a neutron collision time $1/(vg Sigmatg(g)) tilde.op 3$--$6 times 10^(-9) thin "s"$ in fast MOX cores, valid for transients on timescales $>> 10^(-7) thin "s"$);
2. Anisotropic group-to-group scattering ($g' != g$) is folded via the standard out-scatter transport approximation for $ell = 1$ into $Sigmatrg(g) = Sigmatg(g) - sum_(g'=1)^G Sigmas(1, g, g')$, while off-diagonal group-to-group transfer terms for $ell = 2, 3$ in @eq:p3-1d are dropped (retaining only within-group scattering in $Sigma_(t 2, g) = Sigmatg(g) - Sigmas(2, g, g)$ and $Sigma_(t 3, g) = Sigmatg(g) - Sigmas(3, g, g)$, or $Sigmatg(g)$ under $P_1$-anisotropic truncation);
3. The composite zeroth-moment flux and diffusion coefficients are defined as
$ phi0hatg(g) := phi0g(g) + 2 phi2g(g), quad D0g(g) := 1 / (3 Sigmatrg(g)), quad D2g(g) := 9 / (35 Sigma_(t 3,g)). $ <eq:sp3-defs>

Eliminating the odd moments via $phi_(1,g) = -D0g(g) thin pdv(phi0hatg(g), x)$ and $3/5 phi_(3,g) = -D2g(g) thin pdv(phi2g(g), x)$, and applying Gelbard's @gelbard1960 and Brantley--Larsen's @brantley2000 variational multidimensional generalization $pdv(, x)(dots pdv(, x)) arrow.r divg (dots grad)$, we obtain the *canonical coupled time-dependent multi-group #SP3 PDEs* for $(phi0hatg(g), phi2g(g))$ on $Omega$:
$ 1/vg pdv(, t)(phi0hatg(g) - 2 phi2g(g)) - divg (D0g(g) grad phi0hatg(g)) + Sigmatg(g) (phi0hatg(g) - 2 phi2g(g)) &= Q_(0,g) (rvec, t), \
  1/vg (-2/5 pdv(phi0hatg(g), t) + 9/5 pdv(phi2g(g), t)) - divg (D2g(g) grad phi2g(g)) + (Sigma_(t 2,g) + 4/5 Sigmatg(g)) phi2g(g) - 2/5 Sigmatg(g) phi0hatg(g) &= -2/5 Q_(0,g) (rvec, t), $ <eq:sp3-canonical>
for $g = 1, dots, G$, where the zeroth- and second-moment current vectors are
$ J0g(g) = -D0g(g) grad phi0hatg(g), quad J2g(g) = -D2g(g) grad phi2g(g), $ <eq:sp3-currents>
and the isotropic group-$g$ source $Q_(0,g)$ combines full group-to-group isotropic scattering, prompt fission, delayed precursor emission, and optional external source $Q_("ext",g)$:
$ Q_(0,g) (rvec, t) &= sum_(g'=1)^G Sigmas(0, g', g) (hat(phi)_(0,g') - 2 phi_(2,g')) + (1 - beta) chiPg(g) sum_(g'=1)^G nuSigmafg(g') (hat(phi)_(0,g') - 2 phi_(2,g')) \
  & quad + sum_(i=1)^I chiDg(i, g) lambda_i C_i (rvec, t) + Q_("ext",g) (rvec, t). $ <eq:sp3-source>

Here $beta = sum_(i=1)^I beta_i$ is the total physical delayed neutron fraction (isotope-weighted locally by $nuSigmaf$), and $phi0g(g) = phi0hatg(g) - 2 phi2g(g)$ is the true physical scalar neutron flux entering all reaction rates, power densities, and Bateman depletion operators.

#assumption([Time Derivative of the Second Angular Moment $phi2g(g)$])[
  @eq:sp3-canonical retains the exact time derivatives $1/vg thin pdv(phi0g(g), t)$ and $1/vg thin pdv(phi2g(g), t)$ obtained directly from @eq:p3-1d. Multiplying the second equation of @eq:sp3-canonical by $5$ makes both the temporal mass matrix and the reaction matrix *symmetric positive-definite* (SPD) within each group:
  $ Vmat_g^(-1) = 1/vg mat(1, -2; -2, 9), quad Sigma_(R,g) = mat(Sigmatg(g), -2 Sigmatg(g); -2 Sigmatg(g), 4 Sigmatg(g) + 5 Sigma_(t 2,g)). $ <eq:sp3-spd-blocks>
  In many transient solvers, $1/vg thin pdv(phi2g(g), t) approx 0$ is neglected as a higher-order quasi-static approximation (since $|phi2g(g)| << phi0g(g)$ except within a few mean free paths of strong absorbers or voided boundaries). Retaining the full symmetric matrix $Vmat_g^(-1)$ is the default in *Atome* because it preserves exact energy/variational symmetry at zero additional algebraic cost; dropping $pdv(phi2g(g), t)$ remains a selectable diagnostic option.
]

#proof(title: [Proof P1a (SPD Property of @eq:sp3-spd-blocks)])[
  For physically positive neutron speed $vg > 0$ and positive macroscopic cross-sections $Sigmatg(g) > 0$, $Sigma_(t 2,g) > 0$, both $Vmat_g^(-1)$ and $Sigma_(R,g)$ in @eq:sp3-spd-blocks are symmetric ($2 times 2$). Evaluating their leading principal minors gives
  $ Delta_1 (Vmat_g^(-1)) = 1 / vg > 0, quad Delta_2 (Vmat_g^(-1)) = det(Vmat_g^(-1)) = (9 - 4) / vg^2 = 5 / vg^2 > 0, \
    Delta_1 (Sigma_(R,g)) = Sigmatg(g) > 0, quad Delta_2 (Sigma_(R,g)) = det(Sigma_(R,g)) = Sigmatg(g) (4 Sigmatg(g) + 5 Sigma_(t 2,g)) - 4 Sigmatg(g)^2 = 5 Sigmatg(g) Sigma_(t 2,g) > 0. $
  By Sylvester's criterion, both block operators are strictly symmetric positive-definite (SPD). (When within-group isotropic scattering $Sigmas(0, g, g)$ is kept on the left-hand side of the inner solver, $Sigmatg(g)$ is replaced by the removal cross-section $Sigma_(r,g) := Sigmatg(g) - Sigmas(0, g, g)$, and the identical Sylvester proof holds whenever $Sigma_(r,g) > 0$ and $Sigma_(t 2,g) > 0$.)
]

== Exact Diffusion (#P1) Recovery Mode <sec:phys-p1>

#theorem-box([Exact Runtime Reduction from #SP3 to Diffusion (#P1)])[
  Setting the runtime transport mode to `DiffusionP1` imposes the exact algebraic constraint $phi2g(g)(rvec, t) equiv 0$ for all $g in {1, dots, G}$ and disables the second moment equation in @eq:sp3-canonical. Under $phi2g(g) equiv 0$:
  1. The composite moment collapses identically to the physical scalar flux: $phi0hatg(g) = phi0g(g)$;
  2. The first equation of @eq:sp3-canonical reduces without modification of $D0g(g)$, scattering, fission, or precursor source operators @eq:sp3-source to the standard time-dependent multi-group neutron diffusion equation:
     $ & 1/vg pdv(phi0g(g), t) - divg (D0g(g) grad phi0g(g)) + Sigmatg(g) phi0g(g) = sum_(g'=1)^G Sigmas(0, g', g) phi_(0,g') \
       & quad + (1 - beta) chiPg(g) sum_(g'=1)^G nuSigmafg(g') phi_(0,g') + sum_(i=1)^I chiDg(i, g) lambda_i C_i + Q_("ext",g); $ <eq:p1-diffusion>
  3. The #SP3 Marshak boundary conditions (@sec:phys-bc) collapse exactly to the standard #P1 Robin/albedo boundary condition.
]

== Delayed Neutron Precursors <sec:phys-precursors>

For $I$ delayed neutron precursor groups ($I = 6$ classical Keepin/Tuttle data @keepin1965 or $I = 8$ JEFF standardized half-lives @spriggs2002; $I$ is set by the bundle, and Service A falls back to the eight JEFF decay constants $lambda_i = 0.01246, dots, 3.55460 thin "s"^(-1)$ when the data omit them), the continuous precursor concentration $C_i (rvec, t)$ satisfies
$ pdv(C_i (rvec, t), t) + underbrace(divg (uf C_i), 0 "for solid fuel;" \ "active for MSR") = beta_i sum_(g'=1)^G nuSigmafg(g') phi_(0,g')(rvec, t) - lambda_i C_i (rvec, t), quad i = 1, dots, I. $ <eq:precursor-balance>
For the Superphénix MOX baseline, fuel pellets are stationary solid pins ($uf equiv arrow(0)$); the advection term is not implemented and no milestone schedules it (an MSR would use $uf$ in $"cm/s"$ matching $grad$ and $C_i$ in $"cm"^(-3)$). In heterogeneous multi-isotope fuel, the local delayed fraction is weighted by isotope fission neutron production: $beta_i (rvec) = (sum_k N_k sum_g beta_(i,k) (nu sigma_f)_(k,g) phi0g(g)) / (sum_k N_k sum_g (nu sigma_f)_(k,g) phi0g(g))$. The implementation condenses $beta_i$ and the mixture spectra $chiPg(g)$, $chiDg(i, g)$ with unit group weights in place of $phi0g(g)$; a flux-weighted variant exists in `BondarenkoXsProvider` but no driver uses it. Using the critical steady-state adjoint flux $PhiAdj0$ defined in @sec:phys-eigen, the core-wide effective delayed neutron fraction and prompt neutron generation time are @bell1970 @stacey2018:
$ beffi(i) = (inner(PhiAdj0, cal(F)_(d,i) Phi)) / (inner(PhiAdj0, cal(F) Phi)), quad beff = sum_(i=1)^I beffi(i), quad LambdaGen = (inner(PhiAdj0, Vmat^(-1) Phi)) / (inner(PhiAdj0, cal(F) Phi)), $ <eq:kinetics-params>
where $cal(F)_(d,i)$ denotes the delayed-fission production operator with spectrum $chiDg(i, g)$ and fraction $beta_i$, and $cal(F)$ is the total fission production operator defined next.

== Steady-State Eigenvalue, Adjoint & Transient Decay Heat <sec:phys-eigen>

At steady state ($pdv(, t) = 0$, $Q_("ext",g) = 0$, $uf = arrow(0)$) under static fission-yield scaling $nu arrow.r.bar nu / keff$ (so $lambda_i C_i = (1 / keff) beta_i sum_(g') nuSigmafg(g') phi_(0,g')$), substituting the total fission spectrum $chi_g = (1 - beta) chiPg(g) + sum_(i=1)^I beta_i chiDg(i, g)$ into @eq:sp3-canonical casts the criticality problem into the generalized eigenvalue problem for the multiplication factor $keff$:
$ Lop Phi = 1 / keff Fop Phi, $ <eq:keff-forward>
where $Phi = (phi0hatg(1), phi_(2,1), dots, phi0hatg(G), phi_(2,G))^T$. Writing the #SP3 block operators in the $times 5$-scaled symmetric form (ensuring exact operator self-consistency), the group-$g$ components of $Lop Phi$ and $Fop Phi$ are:
$ (Lop Phi)_g &= mat(-divg D0g(g) grad + Sigmatg(g), -2 Sigmatg(g); -2 Sigmatg(g), -5 divg D2g(g) grad + 4 Sigmatg(g) + 5 Sigma_(t 2,g)) vec(phi0hatg(g), phi2g(g)) \
  & quad - sum_(g'=1)^G Sigmas(0, g', g) mat(1, -2; -2, 4) vec(hat(phi)_(0,g'), phi_(2,g')), \
  (Fop Phi)_g &= chi_g sum_(g'=1)^G nuSigmafg(g') mat(1, -2; -2, 4) vec(hat(phi)_(0,g'), phi_(2,g')). $ <eq:sp3-operators>
Since @eq:keff-forward is homogeneous, the steady-state eigenfunction amplitude is normalized to match the prescribed core thermal power $P_"th"$ (with volume element $dd(V)$ in $"cm"^3$ matching $Sigmafg(g)$ in $"cm"^(-1)$ and $phi0g(g)$ in $"cm"^(-2) dot.op "s"^(-1)$):
$ P_"th" = integral_Omega sum_(g=1)^G kappa_g Sigmafg(g) (rvec) phi0g(g)(rvec) thin dd(V), quad kappa_g = kappa_("prompt",g) + kappa_("decay",g), $ <eq:power-norm>
where $(kappa Sigma_f)_g := (kappa_"prompt" Sigma_f)_g + (kappa_"decay" Sigma_f)_g$ is condensed isotopically per Chapter 3 (Eq. 3.2), excluding escaping antineutrino energy and partitioning into instantaneous prompt energy $kappa_("prompt",g)$ and delayed fission-product beta/gamma decay energy $kappa_("decay",g)$ ($approx 6$--$7\%$ of total recoverable energy) @hebert2020. Service A builds both from ENDF-6 MF=1/MT=458: $kappa_"prompt" = E_"FR" + E_"NP" + E_"GP"$ (fragments, prompt neutrons, prompt gammas) and $kappa_"decay" = E_"B" + E_"GD" + E_"ND"$ (betas, delayed gammas, delayed neutrons). The radiative-capture gamma energy `kappa_capture_ev` is stored per nuclide in `NuclearDataBundle` but is not added to the power in the current implementation.

In *transients* (control rod trips, loss of flow), decay heat lags behind the instantaneous fission rate. As a v1 modeling approximation, *Atome* adopts the ANSI/ANS-5.1 exponential-group representation @ans51_2014, with normalized energy-yield fractions $alpha_(H,j) = (alpha_j^"ANS" / lambda_(H,j)) / sum_m (alpha_m^"ANS" / lambda_(H,m))$ satisfying $sum_(j=1)^J alpha_(H,j) = 1$, tracking $J = 23$ decay-heat precursor groups $H_j (rvec, t)$ in $"J/cm"^3$. The default constants $(alpha_j^"ANS", lambda_(H,j))$ are the $23$-group $attach("U", tl: 235)$ thermal-fission set of the 1979 edition of the standard (as tabulated in NUREG/CR-4356), formally an LWR fit; a bundle may replace them (`decay_heat_alpha`, `decay_heat_lambda_s_inv`). A fit weighted by the $attach("U", tl: 238)$, $attach("Pu", tl: 239)$ and $attach("Pu", tl: 241)$ fission fractions of MOX fuel is not implemented. Given prior steady irradiation duration $T_"irr" >= 0$, precursors initialize as $H_j (rvec, 0) = (alpha_(H,j) / lambda_(H,j)) (1 - e^(-lambda_(H,j) T_"irr")) sum_(g=1)^G kappa_("decay",g) Sigmafg(g) phi0g(g)$ (vanishing for a fresh start-up core $T_"irr" = 0$, and reaching equilibrium as $T_"irr" -> infinity$, the limit used by the transient drivers), and evolve the homogenized core volumetric power density $qtriple_"core" (rvec, t)$ in $"W/m"^3$ (with $10^6 thin "cm"^3/"m"^3$, mapped to local fuel-pellet power $qtriple$ via $f_"dep" (r)/f_"fuel"$ in Chapter 5, @eq:volumetric-power):
$ pdv(H_j (rvec, t), t) &= alpha_(H,j) sum_(g=1)^G kappa_("decay",g) Sigmafg(g) phi0g(g) - lambda_(H,j) H_j (rvec, t), \
  qtriple_"core" (rvec, t) &= 10^6 thin [ sum_(g=1)^G kappa_("prompt",g) Sigmafg(g) phi0g(g) + sum_(j=1)^J lambda_(H,j) H_j (rvec, t) ], $ <eq:decay-heat>
so integrating $10^(-6) thin qtriple_"core"$ over $Omega$ ($"cm"^3$) reduces identically to @eq:power-norm when $T_"irr" -> infinity$ and $pdv(H_j, t) = 0$.

For reactivity perturbation theory, kinetics parameters @eq:kinetics-params, and the Predictor-Corrector Quasi-Static Method (PCQM), we define the continuous *adjoint eigenvalue problem*:
$ Lop^dagger PhiAdj = 1 / keff Fop^dagger PhiAdj, $ <eq:keff-adjoint>
subject to identical Marshak boundary conditions (@eq:marshak-bc) on $partial Omega$ and interface continuity on $Gamma_"int"$, satisfying the Lagrange inner-product identity $inner(PhiAdj, Lop Phi) = inner(Lop^dagger PhiAdj, Phi)$ with $inner(u, v) := integral_Omega sum_(g=1)^G (u_(0,g) v_(0,g) + u_(2,g) v_(2,g)) thin dd(V)$ (where $u_(0,g), v_(0,g)$ denote the composite $hat(phi)_(0,g)$ entries). Because the within-group spatial/reaction block and the $mat(1, -2; -2, 4)$ coupling matrix in @eq:sp3-operators are symmetric, the adjoint operator $Lop^dagger$ simply transposes the energy-transfer indices ($g' <-> g$):
$ (Lop^dagger PhiAdj)_g &= mat(-divg D0g(g) grad + Sigmatg(g), -2 Sigmatg(g); -2 Sigmatg(g), -5 divg D2g(g) grad + 4 Sigmatg(g) + 5 Sigma_(t 2,g)) vec(hat(phi)_(0,g)^dagger, phi_(2,g)^dagger) \
  & quad - sum_(g'=1)^G Sigmas(0, g, g') mat(1, -2; -2, 4) vec(hat(phi)_(0,g')^dagger, phi_(2,g')^dagger), \
  (Fop^dagger PhiAdj)_g &= nuSigmafg(g) sum_(g'=1)^G chi_(g') mat(1, -2; -2, 4) vec(hat(phi)_(0,g')^dagger, phi_(2,g')^dagger). $ <eq:sp3-adjoint-ops>
Given a reference critical state $(Lop_0, Fop_0, k_0, Phi_0, PhiAdj0)$ and a perturbed state $(Lop = Lop_0 + Delta Lop, thin Fop = Fop_0 + Delta Fop, thin k, thin Phi)$, exact reactivity change $Delta rho = 1/k_0 - 1/k$ is given by @bell1970:
$ Delta rho = (inner(PhiAdj0, (1/k_0 Delta Fop - Delta Lop) Phi)) / (inner(PhiAdj0, Fop Phi)). $ <eq:exact-perturbation>

#proof(title: [Proof P1b (Exact Perturbation Formula @eq:exact-perturbation)])[
  Taking the inner product of the perturbed forward equation $(Lop_0 + Delta Lop) Phi = (1/k) (Fop_0 + Delta Fop) Phi$ with the unperturbed adjoint $PhiAdj0$ gives
  $ inner(PhiAdj0, Lop_0 Phi) + inner(PhiAdj0, Delta Lop Phi) = 1 / k inner(PhiAdj0, Fop Phi). $
  Applying the Lagrange adjoint identity and the unperturbed adjoint eigenvalue equation $Lop_0^dagger PhiAdj0 = (1/k_0) Fop_0^dagger PhiAdj0$ transforms the leading term into
  $ inner(PhiAdj0, Lop_0 Phi) = inner(Lop_0^dagger PhiAdj0, Phi) = 1 / k_0 inner(Fop_0^dagger PhiAdj0, Phi) = 1 / k_0 inner(PhiAdj0, Fop_0 Phi) = 1 / k_0 inner(PhiAdj0, (Fop - Delta Fop) Phi). $
  Substituting back and collecting terms yields $(1/k_0 - 1/k) inner(PhiAdj0, Fop Phi) = inner(PhiAdj0, ((1/k_0) Delta Fop - Delta Lop) Phi)$; dividing by $inner(PhiAdj0, Fop Phi) > 0$ proves @eq:exact-perturbation.
]

== Boundary & Interface Conditions <sec:phys-bc>

At internal material interfaces $Gamma_"int" subset Omega$, the composite moments $phi0hatg(g), phi2g(g)$ and normal currents $nhat dot.op J0g(g), nhat dot.op J2g(g)$ are continuous. At the outer core boundary $partial Omega$, we apply generalized *Marshak albedo boundary conditions* derived from the incoming partial-reflection condition $psi_g (rvec, mu) = alpha_g psi_g (rvec, -mu)$ for $mu = nhat dot.op uvec < 0$, where $alpha_g in [0, 1]$ is the group albedo @brantley2000 @beckert2008. Integrating $(psi_g (mu) - alpha_g psi_g (-mu))$ over $[-1, 0]$ weighted by the odd Legendre polynomials $P_1 (mu) = mu$ and $P_3 (mu) = (5 mu^3 - 3 mu)/2$ yields:
$ integral_0^1 mu [psi_g (-mu) - alpha_g psi_g (mu)] dd(mu) &= 0, \
  integral_0^1 (5/2 mu^3 - 3/2 mu) [psi_g (-mu) - alpha_g psi_g (mu)] dd(mu) &= 0. $ <eq:marshak-integrals>
Substituting the #P3 angular expansion and eliminating $phi0g(g) = phi0hatg(g) - 2 phi2g(g)$, $phi_(1,g) = nhat dot.op J0g(g)$, and $3/5 phi_(3,g) = nhat dot.op J2g(g)$, with $gamma_g := (1 - alpha_g) / (1 + alpha_g) in [0, 1]$, gives the exact coupled Marshak #SP3 boundary conditions @brantley2000 @beckert2008:
$ nhat dot.op J0g(g) &= -D0g(g) (nhat dot.op grad phi0hatg(g)) = gamma_g (1/2 phi0hatg(g) - 3/8 phi2g(g)), \
  nhat dot.op J2g(g) &= -D2g(g) (nhat dot.op grad phi2g(g)) = gamma_g (-3/40 phi0hatg(g) + 21/40 phi2g(g)), $ <eq:marshak-bc>
where the off-diagonal symmetry factor of $5$ appears automatically in the $times 5$ variational form ($5 times (-3/40) = -3/8$, confirming self-adjointness of the #SP3 boundary operator). Three physical regimes follow immediately:
- *Vacuum boundary ($alpha_g = 0 => gamma_g = 1$):* Full Marshak vacuum coupling at core/reflector outer surfaces;
- *Reflective / symmetry plane ($alpha_g = 1 => gamma_g = 0$):* Zero normal moments $nhat dot.op J0g(g) = 0$ and $nhat dot.op J2g(g) = 0$ (applied at $r=0$ in $R$-$Z$ and on symmetry sector planes);
- *Diffusion (#P1) limit ($phi2g(g) equiv 0$):* The first condition of @eq:marshak-bc reduces cleanly to the standard Robin albedo condition $-D0g(g) (nhat dot.op grad phi0g(g)) = (1 - alpha_g)/(2(1 + alpha_g)) phi0g(g)$.
