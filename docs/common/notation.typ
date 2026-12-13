// Master Nomenclature, Units & Symbol Macros for Atome Specifications
// Shared by Document 1 (main_physics.typ) and Document 2 (main_numerics.typ).

#import "template.typ": definition

// ============================================================================
// 1. VECTOR, CALCULUS & OPERATOR MACROS
// ============================================================================
#let rvec = $arrow(r)$
#let nhat = $hat(n)$
#let uvec = $arrow(Omega)$
#let uf = $arrow(u)_f$
#let Jvec = $arrow(J)$
#let J0g(g) = $arrow(J)_(0,#g)$
#let J2g(g) = $arrow(J)_(2,#g)$
#let grad = $nabla$
#let divg = $nabla dot.op$
#let lapl = $Delta$
#let dd(x) = $dif #x$
#let dv(f, x) = $(dif #f) / (dif #x)$
#let pdv(f, x) = $(partial #f) / (partial #x)$
#let inner(a, b) = $chevron.l #a, #b chevron.r$
#let norm(x) = $lr(||#x||)$
#let RealPart = $op("Re")$

// ============================================================================
// 2. NEUTRONICS & TRANSPORT MACROS
// ============================================================================
#let SP3 = $"SP"_3$
#let P1 = $"P"_1$
#let P3 = $"P"_3$
#let phi0g(g) = $phi_(0,#g)$
#let phi2g(g) = $phi_(2,#g)$
#let phi0hatg(g) = $hat(phi)_(0,#g)$
#let Phi = $#{sym.Phi}$
#let PhiAdj = $#{sym.Phi}^dagger$
#let PhiAdj0 = $#{sym.Phi}_0^dagger$
#let Psi = $#{sym.Psi}$
#let keff = $k_"eff"$
#let keffAdj = $k_"eff"^dagger$
#let keffIter(k) = $k_"eff"^(#k)$
#let kinf = $k_infinity$
#let beff = $beta_"eff"$
#let beffi(i) = $beta_("eff",#i)$
#let LambdaGen = $Lambda$
#let nuSigmaf = $nu Sigma_f$
#let Sigmatg(g) = $Sigma_(t,#g)$
#let Sigmatr = $Sigma_"tr"$
#let Sigmatrg(g) = $Sigma_("tr",#g)$
#let Sigmaag(g) = $Sigma_(a,#g)$
#let Sigmafg(g) = $Sigma_(f,#g)$
#let nuSigmafg(g) = $nu Sigma_(f,#g)$
#let Sigmas(l, gp, g) = $Sigma_(s #l, #gp -> #g)$
#let Sigmahg(g) = $Sigma_(e,#g)$
#let sigInfg(..s) = $sigma_(#s.pos().join($,$))^infinity$
#let sigZero = $sigma_0$
#let sigZerog(..s) = $sigma_(0,#s.pos().join($,$))$
#let chiPg(g) = $chi_(p,#g)$
#let chiDg(..s) = $chi_(d,#s.pos().join($,$))$
#let vg = $v_g$
#let D0g(g) = $D_(0,#g)$
#let D2g(g) = $D_(2,#g)$
#let BzSq = $B_z^2$
#let Lop = $cal(L)$
#let Fop = $cal(F)$
#let Mmat = $cal(M)$
#let Fmat = $cal(F)$
#let Amat = $cal(A)$
#let Nvec = $N$
#let Dmat = $upright(D)$
#let Bmat = $upright(B)$
#let Hmat = $upright(H)$
#let Wmat = $upright(W)$
#let Kmat = $upright(K)$
#let Vmat = $upright(V)$
#let Imat = $upright(I)$

// ============================================================================
// 3. THERMAL-HYDRAULICS & DIMENSIONLESS MACROS
// ============================================================================
#let ReNum = $upright("Re")$
#let PeNum = $upright("Pe")$
#let PrNum = $upright("Pr")$
#let NuNum = $upright("Nu")$

#let Teff = $T_"eff"$
#let Tcool = $T_"Na"$
#let Tclad = $T_"clad"$
#let Tin = $T_"in"$
#let Tout = $T_"out"$
#let Tsat = $T_"sat"$
#let mdot = $dot(m)$
#let qtriple = $q'''$
#let qdouble = $q''$
#let hgap = $h_"gap"$
#let hconv = $h_"conv"$
#let kMOX = $k_"MOX"$
#let rhoNa = $rho_"Na"$
#let cpNa = $c_(p,"Na")$
#let kNa = $k_"Na"$
#let muNa = $mu_"Na"$

// ============================================================================
// 4. FEEDBACKS, DEPLETION & GEOMETRY MACROS
// ============================================================================
#let KD = $K_D$
#let BR = $upright("BR")$
#let IBG = $upright("IBG")$
#let EBG = $upright("EBG")$
#let Bu = $upright("Bu")$
#let OM = $upright("O/M")$
#let alphaF = $alpha_"fuel"$
#let alphaD = $alpha_"diagrid"$
#let zCR = $z_"CR"$
#let zCReff = $z_"CR"^"eff"$
#let PSA = $P_"SA"$

// ============================================================================
// 5. MASTER NOMENCLATURE & UNIT CONVENTIONS BLOCK
// ============================================================================
#let nomenclature-tables() = [
  #definition([SI Base & Nuclear Unit Conventions])[
    All governing conservation laws and software interfaces adhere to the *International System of Units (SI)* (m, kg, s, K, Pa, W, J, mol). Where nuclear-engineering legacy conventions are used in evaluated libraries or neutronics benchmarks, exact conversion factors are locked as follows:
    - *Neutronics length & macroscopic cross-sections:* $1 thin "cm" = 10^(-2) thin "m"$; $1 thin "cm"^(-1) = 10^2 thin "m"^(-1)$; scalar flux $phi0g(g)$ in $"cm"^(-2) dot.op "s"^(-1)$ ($1 thin "cm"^(-2) dot.op "s"^(-1) = 10^4 thin "m"^(-2) dot.op "s"^(-1)$).
    - *Microscopic cross-section:* $1 thin "b" = 10^(-24) thin "cm"^2 = 10^(-28) thin "m"^2$.
    - *Nuclide number density:* $1 thin "atom" / ("b" dot.op "cm") = 10^(24) thin "cm"^(-3) = 10^(30) thin "m"^(-3)$.
    - *Energy:* $1 thin "eV" = 1.602176634 times 10^(-19) thin "J"$ (exact SI definition); $1 thin "MeV" = 10^6 thin "eV"$.
    - *Reactivity:* $1 thin "pcm" = 10^(-5) thin (Delta k) / k$; $1 thin "$" = beff$ (dimensionless ratio).
    - *Specific burnup:* $1 thin "GWd/tHM" = 1 thin "MWd/kgHM" = 8.64 times 10^(10) thin "J/kgHM"$.
  ]

  == Neutronics, Transport & Kinetics Symbols
  #table(
    columns: (auto, 1fr, auto),
    [*Symbol*], [*Physical / Mathematical Meaning*], [*Units (SI / Nuclear)*],
    [$rvec, uvec, t$], [Spatial position vector, unit flight direction, and time], [$"m"$ ($"cm"$), ---, $"s"$],
    [$nhat, alpha_g, gamma_g$], [Outward boundary unit normal, group albedo, Marshak factor $(1-alpha_g)/(1+alpha_g)$], [---, ---, ---],
    [$g, G$], [Energy group index ($1$ fastest to $G$ slowest) and total group count], [---, ---],
    [$E_g, vg$], [Energy boundary ($E_0 > E_1 > dots > E_G$) and group mean neutron speed], [$"eV"$, $"cm" dot.op "s"^(-1)$],
    [$psi_g (rvec, uvec, t)$], [Group-$g$ angular neutron flux], [$"cm"^(-2) dot.op "s"^(-1) dot.op "sr"^(-1)$],
    [$phi0g(g), phi2g(g)$], [Zeroth (scalar) and second Legendre angular flux moments], [$"cm"^(-2) dot.op "s"^(-1)$],
    [$phi0hatg(g)$], [Composite #SP3 zeroth moment: $phi0hatg(g) = phi0g(g) + 2 phi2g(g)$], [$"cm"^(-2) dot.op "s"^(-1)$],
    [$J0g(g), J2g(g)$], [Zeroth- and second-moment neutron current vectors], [$"cm"^(-2) dot.op "s"^(-1)$],
    [$Phi, PhiAdj, PhiAdj0, Psi$], [Continuous or discrete forward flux, adjoint flux, critical reference adjoint, and PCQM shape vectors], [$"cm"^(-2) dot.op "s"^(-1)$],
    [$Lop, Fop$], [Continuous #SP3/#P1 loss-minus-scatter and fission operators (Document 1; distinct from discrete matrices $Mmat, Fmat$)], [$"cm"^(-1)$],
    [$D0g(g), D2g(g)$], [Diffusion coefficients: $1/(3 Sigmatrg(g))$ and $9/(35 Sigma_(t 3,g))$], [$"cm"$],
    [$Sigmatg(g), Sigmatrg(g), Sigma_(r,g), Sigma_(t 2,g)$], [Total, transport, within-group removal ($Sigmatg(g) - Sigmas(0, g, g)$), and second-moment cross-sections], [$"cm"^(-1)$],
    [$Sigmaag(g), Sigma_(c,g), Sigmafg(g)$], [Macroscopic absorption, radiative capture, and fission cross-sections], [$"cm"^(-1)$],
    [$nuSigmafg(g), kappa_g$], [Fission neutron production cross-section and total recoverable energy per fission ($kappa_("prompt",g) + kappa_("decay",g)$)], [$"cm"^(-1)$, $"J"$ ($"MeV"$)],
    [$H_j, alpha_(H,j), lambda_(H,j)$], [ANS-5.1 decay-heat precursor energy, yield fraction, and decay constant], [$"J/cm"^3$, ---, $"s"^(-1)$],
    [$Sigmas(ell, g', g)$], [Group-$g' -> g$ Legendre-order-$ell$ scattering transfer cross-section], [$"cm"^(-1)$],
    [$BzSq, delta_"ext"$], [Transverse axial buckling for 2D-Hex leakage and extrapolation distance], [$"cm"^(-2)$, $"cm"$],
    [$chiPg(g), chiDg(i, g), chi_g$], [Prompt, precursor-group-$i$ delayed, and total fission spectra], [---, ---, ---],
    [$i, I, C_i, lambda_i$], [Delayed precursor index, count ($6$ or $8$), concentration, decay constant], [---, ---, $"cm"^(-3), "s"^(-1)$],
    [$beta_i, beta, beffi(i), beff$], [Physical and adjoint-weighted effective delayed neutron fractions], [---, ---, ---, ---],
    [$uf$], [Precursor drift velocity ($arrow(0)$ in solid fuel; active in MSR)], [$"cm" dot.op "s"^(-1)$],
    [$keff, kinf, rho, LambdaGen$], [Effective/infinite multiplication factors, reactivity, generation time], [---, ---, --- ($"pcm"$), $"s"$],
    [$p(t), c_"norm", zeta_i (t), q_"ext" (t), cal(X)_(d,i)$], [PCQM amplitude, adjoint normalization, reduced precursor, adjoint external source, delayed spectrum operator], [---, ---, ---, $"s"^(-1)$, ---],
    [$P_"th"$], [Total core thermal power], [$"W"$],
  )

  == Nuclear Data, Self-Shielding & Depletion Symbols
  #table(
    columns: (auto, 1fr, auto),
    [*Symbol*], [*Physical / Mathematical Meaning*], [*Units (SI / Nuclear)*],
    [$N_k (rvec, t), Nvec, N_"nuc"$], [Nuclide-$k$ atomic number density, inventory vector, and tracked nuclide count], [$"atom" / ("b" dot.op "cm")$],
    [$sigma_(x,k,g), sigInfg(x, k, g)$], [Self-shielded and infinite-dilution microscopic cross-section (reaction $x$)], [$"b"$],
    [$sigma_("dest",k,g)$], [Total microscopic Bateman destruction cross-section (includes $(n,2n), (n,p), (n,alpha)$)], [$"b"$],
    [$sigZerog(k, g), Sigmahg(g)$], [Bondarenko background cross-section and lattice escape cross-section], [$"b"$, $"cm"^(-1)$],
    [$f_(x,k,g)(T, sigZero)$], [Bondarenko self-shielding factor $sigma_(x,k,g) / sigInfg(x, k, g)$], [---],
    [$C_("Dancoff",g), a, overline(ell)$], [Dancoff factor, Bell factor, and fuel pin mean chord length], [---, ---, $"cm"$],
    [$mu_(m,g)$], [Superhomogenization (SPH) equivalence factor for region $m$, group $g$], [---],
    [$Amat(phi), b_(j -> k), y_(j -> k, g), y_(j -> k)^"SF"$], [Bateman transition matrix, decay branching ratio, fission and spontaneous-fission yields], [$"s"^(-1)$, ---, ---, ---],
    [$BR, IBG, EBG, Bu$], [Breeding ratio, internal/external breeding gain, specific burnup], [---, ---, ---, $"GWd/tHM"$],
  )

  == Thermal-Hydraulics, Materials & Core Expansion Symbols
  #table(
    columns: (auto, 1fr, auto),
    [*Symbol*], [*Physical / Mathematical Meaning*], [*Units (SI)*],
    [$T_"fuel", Teff, Tclad, Tcool, T_"abs"$], [Fuel, effective Doppler, cladding, sodium coolant, and absorber ($:= Tcool$ in v1) temperatures], [$"K"$ ($degree "C"$)],
    [$Tin, Tout, Tsat, T_c$], [Core inlet, outlet, sodium saturation, and critical temperatures], [$"K"$],
    [$mdot, A_c, D_h, g_0$], [Channel mass flow rate, flow area, hydraulic diameter $4 A_c / P_w$, gravitational acceleration], [$"kg/s", "m"^2, "m", "m/s"^2$],
    [$P_h, P_w, P_"hex", s_"in"$], [Heated pin perimeter, total wetted perimeter, inner hexcan perimeter ($6 s_"in"$), and inner hexcan flat width], [$"m"$],
    [$N_"pin", d_"wire", p_"pin", D, H_w, PSA$], [Pins per bundle, wire diameter, pin pitch, clad OD, wire-wrap lead, hex assembly pitch], [---, $"m"$ ($"mm"$)],
    [$R_"in", R_"fo", R_"ci", R_"co"$], [Annular fuel inner bore, pellet outer, clad inner, and clad outer radii], [$"m"$],
    [$qtriple, qdouble, f_"fuel", f_"dep" (r)$], [Volumetric heat generation rate, surface heat flux, fuel volume fraction, normalized radial deposition profile], [$"W/m"^3, "W/m"^2$, ---, ---],
    [$hgap, hconv, U_"IWF"$], [Fuel--cladding gap, cladding--sodium, and inter-wrapper heat transfer coeff.], [$"W/(m"^2 dot.op "K)"$],
    [$kMOX, OM, p, y$], [MOX thermal conductivity, oxygen-to-metal ratio, porosity, Pu fraction], [$"W/(m" dot.op "K)"$, ---, ---, ---],
    [$F_"por", F_D, F_"PFP", F_R$], [Porosity, dissolved FP, precipitated FP, and radiation damage conductivity factors], [---],
    [$rhoNa, cpNa, kNa, muNa$], [Liquid sodium density, specific heat, thermal conductivity, dynamic viscosity], [$"kg/m"^3, "J/(kg" dot.op "K)", "W/(m" dot.op "K)", "Pa" dot.op "s"$],
    [$P_"sat", P, f_b$], [Sodium saturation vapor pressure, local channel pressure, Cheng--Todreas friction factor], [$"Pa"$ ($"MPa"$), $"Pa"$, ---],
    [$ReNum, PrNum, PeNum, NuNum$], [Reynolds, Prandtl, Péclet ($ReNum dot.op PrNum$), and Nusselt numbers], [---, ---, ---, ---],
    [$KD, alphaF, alphaD, alpha_"ACLP"$], [Doppler constant, fuel, diagrid, and above-core load-pad expansion coeffs.], [$"pcm", "K"^(-1)$],
    [$zCR, zCReff, epsilon_z, epsilon_r$], [Nominal/effective control rod insertion, axial fuel strain, radial pitch strain], [$"m", "m"$, ---, ---],
    [$w_"pad", L_"DL", L_"vessel"$], [ACLP cantilever ratio, driveline and reactor vessel expansion lengths], [---, $"m", "m"$],
    [$tau_"diagrid", tau_"DL", tau_"vessel"$], [Thermal inertia time constants for diagrid, driveline, and reactor vessel], [$"s"$],
  )

  == Discretization, Linear Algebra & Solver Symbols
  #table(
    columns: (auto, 1fr, auto),
    [*Symbol*], [*Physical / Mathematical Meaning*], [*Units / Type*],
    [$V_i, A_f, d_(i,f)$], [Control volume $i$, face $f$ area, and cell-center to face-centroid distance], [$"cm"^3, "cm"^2, "cm"$],
    [$tau_(m,g,f), Bmat_g, Dmat_(g,i), Hmat_(g,i,b)$], [Harmonic diffusive face transmissibility and $2 times 2$ Marshak boundary matrices ($Kmat, Wmat$)], [$"cm"^2$, ---],
    [$lambda_("NEM",m)$], [Nodal Expansion Method 1D #SP3 Helmholtz roots ($m in {0, 2}$)], [$"cm"^(-1)$],
    [$Mmat, Fmat, Vmat^(-1), r_"outer"$], [Volume-integrated discrete loss+scatter, fission, inverse-speed matrices (Document 2), and outer-step change $r_"outer" = max(delta_q, delta_Phi)$], [$"cm"^2, "cm"^2, "s" dot.op "cm"^2$, ---],
    [$epsilon_k, epsilon_Phi, epsilon_q, eta_"floor"$], [Outer stopping tolerances (eigenvalue, flux, fission source) and inner-tolerance floor], [---],
    [$tilde(D)_f, hat(D)_f$], [odCMFD diffusive and nonlinear coarse-face coupling coefficients], [$"cm"^2$],
    [$k_s, rho_d$], [Wielandt eigenvalue shift and dominance ratio $k_2 / k_1$], [---, ---],
    [$Delta t_"shape", Delta t_"pk"$], [PCQM macro-step and micro-step time increments], [$"s"$],
    [$alpha_0, alpha_k, theta_k, K$], [CRAM PFD/IPF residue, complex poles, and rational order ($14$ or $16$)], [---, ---, ---, ---],
    [$D_"ax"$], [Axial sodium diffusive conductance across channel node interface], [$"W/K"$],
    [$m_"AA", beta_"AA"$], [Anderson Acceleration history depth and mixing/damping parameter], [---, ---],
  )
]
