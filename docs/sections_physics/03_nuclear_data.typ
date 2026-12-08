#import "../common/template.typ": *
#import "../common/notation.typ": *

= Nuclear Data & Cross-Section Formalism <sec:phys-nucdata>

This chapter specifies the continuous nuclear data representation, the scope boundary between pre-processed evaluated libraries and raw ENDF-6 sub-libraries, Bondarenko resonance self-shielding and equivalence theory, Superhomogenization (SPH) for control rod assemblies, and state-space cross-section parameterization.

== Evaluated Library Scope Boundary <sec:phys-endf-scope>

The *Atome* nuclear data pipeline enforces a strict architectural boundary between resonance-processed cross-section data and raw nuclear structure/yield files:

#assumption([Pre-Processed Cross-Sections vs. Raw ENDF-6 Sub-Libraries])[
  1. *Pre-Processed Multi-Group Cross-Section Ingestion (v1 Default):* Incident-neutron multi-group cross-sections, Bondarenko self-shielding tables ($f$-factors vs. $(T, sigZero)$), and Legendre scattering matrices ($ell = 0, 1, 2, 3$) are ingested from official evaluated nuclear data libraries---locking *JEFF-3.3* @plompen2020 as the v1 baseline (with *ENDF/B-VIII.1* @nobre2026_endf81 for library cross-checks, and *JEFF-4.0* @jeff40_2025 as a future upgrade)---processed by *NJOY2016* @macfarlane2017 (GROUPR / GENDF format). The pipeline explicitly *does not* re-implement resolved/unresolved Reich--Moore or Adler--Adler resonance reconstruction from raw ENDF-6 MF=2 files.
  2. *Deferred Pointwise ACE / OpenMC HDF5 Path (post-v1):* Deferred beyond v1; if pointwise ACE or OpenMC HDF5 libraries are ingested directly instead of NJOY GENDF in a later release, the offline data pipeline must execute GROUPR-equivalent fine-group integration @eq:bondarenko-f (including unresolved-resonance probability tables) over an explicit fine-group structure and weighting spectrum $C(E)$.
  3. *Direct Raw ENDF-6 Parsing:* Radioactive decay constants, branching ratios, recoverable fission energies, and energy-dependent fission-product yields are parsed directly from raw ENDF-6 formatted files @trkov2018:
     - MF=1 / MT=458: Energy release due to fission ($E_"FR", E_"NP", E_"ND", E_"GP", E_"GD", E_"B", E_nu$, splitting prompt vs. delayed fission energy while excluding antineutrinos $E_nu$; radiative-capture gamma heat `kappa_capture_ev` is handled alongside or folded into effective prompt fission energy in `NuclearDataBundle`);
     - MF=8 / MT=454: Independent fission-product yield distributions $y_(j -> k)(E)$ at thermal, fast ($0.4 #[--] 0.5 thin "MeV"$), and high ($14 thin "MeV"$) incident energies;
     - MF=8 / MT=457: Radioactive decay half-lives $T_(1/2, k)$, decay constants $lambda_k = ln(2)/T_(1/2,k)$, decay modes, and branching ratios $b_(j -> k)$;
     - MF=8 / MT=459: Cumulative fission-product yields (used for validation cross-checks, lumped pseudo-FP generation, and reduced poison chains).
]

== Microscopic-to-Macroscopic Condensation <sec:phys-condensation>

At any spatial point $rvec in Omega$ with local nuclide number densities ${N_k (rvec)}$ and local material temperatures $T_k (rvec)$ ($Teff$ for actinide/fissile/blanket fuel isotopes, $Tclad$ for structural steel, $Tcool$ for sodium coolant, and $T_"abs"$ for $"B"_4"C"$ absorbers), macroscopic reaction cross-sections for channel $x in {t, a, c, f, (n,2n), (n,p), (n,alpha)}$ and fission neutron production are reconstructed by bilinear isotopic summation:
$ Sigma_(x,g)(rvec) = sum_k N_k (rvec) thin sigma_(x,k,g)(T_k (rvec), sigZerog(k, g)(rvec)), $ <eq:macro-xs>
$ nuSigmafg(g)(rvec) &= sum_k N_k (rvec) thin overline(nu)_(k,g) thin sigma_(f,k,g)(T_k (rvec), sigZerog(k, g)(rvec)), \
  (kappa_"prompt" Sigma_f)_g (rvec) &= sum_k N_k (rvec) thin kappa_("prompt",k) thin sigma_(f,k,g)(T_k (rvec), sigZerog(k, g)(rvec)), $ <eq:macro-nusigf>
with identical isotopic summation yielding $(kappa_"decay" Sigma_f)_g$ (and optionally capture-gamma heating $sum_k N_k kappa_("capt",k) sigma_(c,k,g)$). When collapsing from a fine library structure ($h in {1, dots, H_"fine"}$, e.g., ECCO-1968 or NJOY 640-group) to a broad core group ($g in {1, dots, G}$, e.g., ECCO-33 or $6$--$12$ transient groups), reaction-rate preservation uses scalar-flux weighting $phi_(0,h)^"ref"$ for isotropic channels ($ell = 0$ and $ell >= 2$), while $P_1$ transport/diffusion condensation preserves current via critical-buckling $B_1$/$P_1$ weighting $w_(1,h')^"ref" = J_(h')^"ref"$ (collapsing $Sigmatg(g)^((1))$ with $J_(h)^"ref"$ for consistent $Sigmatrg(g)$, or falling back to scalar-flux-weighted $D0g(g) = sum_(h in g) D_(0,h) phi_(0,h)^"ref" / sum_(h in g) phi_(0,h)^"ref"$ in zero-current 0D spectra) @hebert2020 @rimpault2002:
$ sigma_(x,k,g) = (sum_(h in g) sigma_(x,k,h) thin phi_(0,h)^"ref") / (sum_(h in g) phi_(0,h)^"ref"), quad Sigmas(ell, g', g) = (sum_(h' in g') sum_(h in g) Sigmas(ell, h', h) thin w_(ell, h')^"ref") / (sum_(h' in g') w_(ell, h')^"ref"), $ <eq:group-collapse>
where $w_(0,h')^"ref" = w_(2,h')^"ref" = w_(3,h')^"ref" = phi_(0,h')^"ref"$ avoids $0/0$ singularities when higher angular moments vanish.

== Bondarenko Resonance Self-Shielding & Equivalence Theory <sec:phys-bondarenko>

In fast-reactor MOX and blanket media, heavy-metal resonances ($attach("U", tl: 238), attach("Pu", tl: 239), attach("Pu", tl: 240)$) and intermediate-mass structural resonances ($attach("Fe", tl: 56), attach("Na", tl: 23), attach("Cr", tl: 52)$) strongly depress the fine-energy neutron flux $phi(E)$ inside energy group $g$. Under the narrow-resonance Bondarenko approximation @bondarenko1964 @hebert2020, the within-group flux spectrum around resonant isotope $k$ scales inversely with the effective total microscopic cross-section plus background:
$ phi_k (E) prop C(E) / (sigma_(t,k)(E) + sigZerog(k, g)), $ <eq:nr-flux>
where $C(E)$ is a smooth collision-density weighting function (e.g., $1/E$ slowing-down + fission spectrum tail), and the *background cross-section* $sigZerog(k, g)$ [$"b"$] seen by nuclide $k$ in heterogeneous lattice geometry is defined via equivalence theory @hebert2020:
$ sigZerog(k, g) = 1 / N_k ( sum_(j != k) N_j thin sigma_(t,j,g)(T_j, sigZerog(j, g)) + Sigmahg(g) ). $ <eq:bondarenko-sig0>

Here $Sigmahg(g)$ is the *lattice escape cross-section* [$"cm"^(-1)$] accounting for heterogeneous fuel-pin and hexagonal-wrapper geometry via the rational (Wigner--Bell--Dancoff) equivalence approximation @hebert2020:
$ Sigmahg(g) = a / overline(ell) thin (1 - C_("Dancoff",g)) / (1 + (a - 1) C_("Dancoff",g)), quad overline(ell) = (4 V_"fuel") / S_"outer" = 2 (R_"fo"^2 - R_"in"^2) / R_"fo", $ <eq:escape-xs>
where $overline(ell)$ is the mean chord length of the annular MOX pellet referred to its outer surface $S_"outer" = 2 pi R_"fo"$ (treating the central void as an internal cavity of the fuel lump), $a approx 1.16 #[--] 1.30$ is the Bell factor for cylindrical pins, and $C_("Dancoff",g) in [0, 1]$ is the group-dependent Dancoff factor quantifying the probability that a neutron escaping a fuel pin traverses coolant and cladding without collision to enter a neighboring pin (with $C_("Dancoff",g) = 1 => Sigmahg(g) = 0$ in an infinite homogeneous medium).

The self-shielded microscopic cross-section is parameterized via dimensionless *Bondarenko self-shielding factors* $f_(x,k,g)(T, sigZero)$ relative to infinite dilution ($sigZero -> infinity$):
$ sigma_(x,k,g)(T, sigZero) = f_(x,k,g)(T, sigZero) thin sigInfg(x, k, g), quad f_(x,k,g)(T, sigZero) := (integral_(E_g)^(E_(g-1)) sigma_(x,k)(E, T) / (sigma_(t,k)(E, T) + sigZero) thin C(E) dd(E)) / (sigInfg(x, k, g) integral_(E_g)^(E_(g-1)) C(E) / (sigma_(t,k)(E, T) + sigZero) thin dd(E)). $ <eq:bondarenko-f>
Because $sigZerog(k, g)$ in @eq:bondarenko-sig0 depends on the self-shielded total cross-sections $sigma_(t,j,g)$ of all other nuclides $j != k$ in the mixture, @eq:bondarenko-sig0 and @eq:bondarenko-f form a fixed-point system solved iteratively to convergence ($abs(Delta sigZerog(k, g)) / abs(sigZerog(k, g)) < 10^(-5)$ typically in $3$--$6$ iterations).

== Superhomogenization (SPH) Equivalence for Control Rod Assemblies <sec:phys-sph>

Simple flux-volume homogenization of strongly absorbing heterogeneous $"B"_4"C"$ control rod bundles ($21$ CSD and $3$ DSD assemblies in Superphénix) severely overpredicts control rod worth (typically by $5\%$--$15\%$ in fast reactors) because the homogeneous cell neglects spatial self-shielding inside the absorber pins @hebert2020 @rimpault2002. *Superhomogenization (SPH)* restores exact reaction-rate and inter-assembly leakage conservation by applying group- and region-dependent equivalence factors $mu_(m,g) > 0$ computed from an external reference heterogeneous transport supercell calculation (e.g., Monte Carlo or method-of-characteristics lattice solver) @hebert2020:
$ tilde(Sigma)_(x,m,g) &= mu_(m,g) thin Sigma_(x,m,g)^"hom", quad tilde(Sigma)_(s 0, m, g' -> g) = mu_(m,g') thin Sigma_(s 0, m, g' -> g)^"hom", \
  tilde(D)_(0,m,g) &= mu_(m,g) thin D_(0,m,g)^"hom", quad tilde(D)_(2,m,g) = mu_(m,g) thin D_(2,m,g)^"hom", $ <eq:sph-transform>
where $Sigma_(x,m,g)^"hom"$ denotes the flux-volume-homogenized macroscopic cross-section of region $m$, transfer matrices $tilde(Sigma)_(s 0, m, g' -> g)$ scale by the *source-group* factor $mu_(m,g')$ to conserve group-to-group scattering into group $g$, and $tilde(D)_(0,m,g), tilde(D)_(2,m,g)$ scale directly by $mu_(m,g)$ (equivalent to scaling $Sigma_("tr",m,g)$ and $Sigma_(t 3,m,g)$ by $1/mu_(m,g)$, while all reaction terms---including $Sigmatg(g)$ and $Sigma_(t 2,m,g)$ in the $phi_2$ balance---scale by $mu_(m,g)$). Physical depletion and reaction rates inside SPH-corrected absorber zones (e.g., $attach("B", tl: 10)$ burnup) must use the reconstructed physical flux $mu_(m,g) thin overline(phi)_(0,m,g)^"hom"$. The factors $mu_(m,g)$ are obtained by fixed-point SPH iteration on the homogenized supercell #SP3 / #P1 problem with Selengut / global multi-group normalization (anchoring $mu_("ref",g) = 1$ in the fuel driver region) @hebert2020:
$ mu_(m,g)^((k+1)) = (overline(phi)_(0,m,g)^"ref") / (overline(phi)_(0,m,g)^("hom",(k))), quad sum_m V_m thin mu_(m,g) thin overline(phi)_(0,m,g)^"hom" = sum_m V_m thin overline(phi)_(0,m,g)^"ref", $ <eq:sph-definition>
guaranteeing $tilde(Sigma)_(x,m,g) thin overline(phi)_(0,m,g)^"hom" = Sigma_(x,m,g)^"hom" thin overline(phi)_(0,m,g)^"ref"$ for every macro-region $m$ and group $g$.

== State-Space Parameterization & Doppler Interpolation <sec:phys-statespace>

During coupled multiphysics steady-state, depletion, and transient execution, macroscopic cross-sections in every spatial region depend continuously on the local core state vector:
$ s(rvec, t) = (Teff (rvec, t), thin Tclad (rvec, t), thin Tcool (rvec, t), thin rhoNa (rvec, t), thin Nvec (rvec, t), thin zCReff (t)), $ <eq:state-vector>
with absorber temperature $T_"abs" (rvec, t) := Tcool (rvec, t)$ in v1 (where absorber pins are represented without internal conduction shells). Between tabulated NJOY temperatures $T_m < T < T_(m+1)$, Doppler broadening of resonance self-shielding factors obeys the standard empirical square-root temperature interpolation rule (clamped at the tabulated grid bounds $T_1, T_(N_T)$ outside $[T_1, T_(N_T)]$) @hebert2020 @macfarlane2017:
$ f_(x,k,g)(T, sigZero) = f_(x,k,g)(T_m, sigZero) + (sqrt(T) - sqrt(T_m)) / (sqrt(T_(m+1)) - sqrt(T_m)) [f_(x,k,g)(T_(m+1), sigZero) - f_(x,k,g)(T_m, sigZero)], $ <eq:sqrt-t-doppler>
paired with cubic-spline or rational interpolation in $ln sigZero$ along the background cross-section grid ${sigma_(0,n)}$. When an absorber bank tip at $z_"tip" = H - zCReff (t)$ traverses an axial node $z in [z_j, z_(j+1)]$ with rodded volume fraction $eta = (z_(j+1) - z_"tip") / Delta z_j in [0, 1]$, simple volume-weighted cross-section mixing induces unphysical differential-worth oscillations ("rod cusping"). *Atome* mitigates rod cusping via bilinear forward--adjoint flux weighting using the reference unrodded/rodded steady-state flux profiles $(PhiAdj0, Phi_0)$ precomputed prior to rod motion over $[z_j, z_"tip"]$ and $[z_"tip", z_(j+1)]$ (or fine axial sub-meshing near $z_"tip"$) @hebert2020.
