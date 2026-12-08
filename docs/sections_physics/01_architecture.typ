#import "../common/template.typ": *
#import "../common/notation.typ": *

= Reference Reactor & Modular Physics Architecture <sec:phys-arch>

This chapter establishes the physical scope, validation baseline, spatial domain abstractions, and modular reactor-extensibility contract governing the *Atome* simulation framework. All continuous conservation laws formulated in Chapters 2 through 6 are written in architecture-independent form so that the primary Sodium-cooled Fast Reactor (SFR) validation target---the French *Superphénix 1* start-up core---and future thermal-spectrum or fluid-fuel systems (PWR, BWR, CANDU, MSR) share a single mathematical backbone.

== Superphénix 1 Start-Up Core Baseline <sec:phys-spx>

The primary validation reference for ATOME-SPEC-01 is the *Superphénix 1* ($3000 thin "MW"_"th"$, $1240 thin "MW"_"e"$) pool-type Sodium-cooled Fast Reactor located at Creys-Malville, France, operated at zero-power start-up and nominal full-power conditions as standardized in the European ESFR-SMART Superphénix benchmarks @ponomarev2022_p1 @ponomarev2022_p2 and fast-reactor reference literature @waltar2012.

To ensure exact consistency between geometry, materials, and reference neutronic/transient observables, *Atome* adopts the *benchmark start-up core model* specified by Ponomarev et al. @ponomarev2022_p1: $190$ Inner Core (IC) and $168$ Outer Core (OC) fissile subassemblies ($358$ total; plant Table 1 footnotes report $193 / 171 = 364$ for the as-built plant), $18$ internal steel diluent subassemblies, $225$ depleted $"UO"_2$ radial fertile blanket subassemblies, and $294$ stainless-steel reflector subassemblies (with isothermal benchmark reference states `Conf1` at $600 thin "K"$ rods withdrawn, `IDCrit = 7`, and `Conf2` with CSD rods inserted $40 thin "cm"$, `IDCrit = 8`). Reactivity control and shutdown are provided by $21$ Main Control and Shutdown (CSD / SCP) and $3$ Diverse Shutdown (DSD / SAC) assemblies containing $31$ enriched boron carbide ($"B"_4"C"$) absorber pins each. Each fissile subassembly encloses a triangular bundle of $271$ helical wire-wrapped fuel pins inside a closed Type 316Ti austenitic stainless-steel hexagonal wrapper duct (hexcan) mounted on a Type 304L lower diagrid. As-fabricated ($20 degree "C"$, distinct from the $180 degree "C"$ "cold" state in @ponomarev2022_p1) benchmark geometry and nominal operating conditions are locked in @tab:spx-core.

#figure(
  table(
    columns: (1.5fr, 1.2fr, 1.3fr),
    [*Parameter*], [*Benchmark Value*], [*Notes / Reference*],
    [Nominal core thermal power, $P_"th"$], [$3000 thin "MW"_"th"$], [Full-power start-up baseline @ponomarev2022_p1],
    [Fissile subassembly count (IC / OC)], [$190 / 168$ ($358$ total)], [Benchmark model @ponomarev2022_p1 (plant: $193 / 171$)],
    [Radial blanket, diluent & steel reflector assemblies], [$225$ RB / $18$ diluents / $294$ reflectors], [Depleted $"UO"_2$ blanket and 316Ti steel zones @ponomarev2022_p1],
    [Control & shutdown assemblies (CSD / DSD)], [$21 / 3$ ($24$ total)], [$31$ enriched $"B"_4"C"$ pins per assembly (Table 4 @ponomarev2022_p1)],
    [Fissile fuel composition], [Annular MOX ($("U","Pu")"O"_(2-x)$)], [Benchmark nuclide number densities @ponomarev2022_p1 (plant Table 1: $16.0 / 19.7 thin "wt%"$)],
    [Fissile pellet dimensions ($20 degree "C"$)], [$7.14 thin "mm"$ OD / $2.0 thin "mm"$ bore], [Active fissile stack height $H = 1.00 thin "m"$ (Tables 1--2 @ponomarev2022_p1)],
    [Axial & radial blanket pellets], [Solid depleted $"UO"_2$], [Axial blanket: $7.07 thin "mm"$ OD ($0.30 thin "m"$ top/bottom); radial blanket: $14.36 thin "mm"$ OD (Tables 2--3 @ponomarev2022_p1)],
    [Diagrid hexagonal assembly pitch, $PSA$], [$179.0 thin "mm"$], [As-fabricated ($20 degree "C"$) lattice pitch @ponomarev2022_p1],
    [Hexcan outer flat-to-flat / wall / gap], [$173.0 thin "mm"$ / $4.5 thin "mm"$ / $6.0 thin "mm"$], [Full inter-wrapper Na gap $179.0 - 173.0 = 6.0 thin "mm"$ @ponomarev2022_p1],
    [Fissile bundle: pins / pitch $p_"pin"$ / clad OD $D$], [$271$ pins / $9.80 thin "mm"$ / $8.50 thin "mm"$], [Physical clad ID $7.37 thin "mm"$, $p_"pin"/D = 1.153$; wire-equivalent OD $8.584 thin "mm"$ ($p_"pin"/D_"eq" = 1.142$) @ponomarev2022_p1],
    [Radial blanket bundle geometry], [$91$ pins / pitch $16.90 thin "mm"$ / clad $14.66 / 15.835 thin "mm"$], [Wire-wrapped fertile assemblies; wire $d_"wire"$ & lead $H_w$ per @ponomarev2022_p2 @waltar2012 (Table 3 @ponomarev2022_p1)],
    [Structural steels (core / diagrid)], [AISI 316Ti / AISI 304L], [Core cladding/wrappers (316Ti); diagrid (304L) @ponomarev2022_p1 @kim1975],
    [Nominal sodium inlet / outlet temperature], [$395 degree "C"$ ($668.15 thin "K"$) / $545 degree "C"$ ($818.15 thin "K"$)], [Core $Delta T = 150 thin "K"$ @ponomarev2022_p2],
    [Nominal primary sodium mass flow rate], [$16 thin 400 thin "kg/s"$], [Core active channels + bypass flow @ponomarev2022_p2],
  ),
  caption: [Superphénix 1 benchmark start-up core reference parameters.],
) <tab:spx-core>

#assumption([Core-Only Simulation Boundary (v1 Scope)])[
  Version 1 models the *reactor core domain* $Omega$ in isolation. The Intermediate Heat Exchangers (IHX), primary/secondary sodium pumps, steam generators, and turbine-generator Balance of Plant (BoP) are explicitly *out of scope*. Consequently, the following time-dependent boundary inputs are prescribed externally as functions of time $t >= 0$:
  1. Core inlet sodium temperature $Tin (t)$ (uniform or radially zoned across the diagrid inlet plenum);
  2. Total core sodium mass flow rate $mdot_"core" (t)$ and outlet plenum pressure $P_"out" (t)$ (from which core pressure drop $Delta P_"core"$ and subassembly orifice flow splits are solved via the channel momentum balance);
  3. Control and shutdown rod bank insertion positions $zCR (t)$ (measured from the top of the active fissile column, prior to differential thermal expansion $Delta zCR$).
]

== Spatial Domain Abstractions <sec:phys-domains>

Every neutronic PDE in Chapter 2 is formulated over an abstract bounded spatial domain $Omega subset RR^d$ with piecewise-smooth boundary $partial Omega$ and outward unit normal $nhat$. At runtime, the Geometry Engine instantiates one of three coordinate realizations (with a clean extension path for 3D Cartesian $X$-$Y$-$Z$):

1. *2D Axisymmetric Cylindrical ($R$-$Z$, $d = 2$):*
   The core is homogenized into concentric radial rings of equal-volume hexagonal-equivalent radii:
   $ Omega_(R Z) = {(r, z) in RR^2 : 0 <= r <= R_"max", thin 0 <= z <= H_"tot"}, quad V_"ring" = pi (r_(k+1/2)^2 - r_(k-1/2)^2) Delta z. $ <eq:domain-rz>
   For any scalar field $f(r, z)$ and isotropic diffusion coefficient $D(r, z)$, the gradient and weighted divergence operators are
   $ grad f = (pdv(f, r), thin pdv(f, z))^T, quad divg (D grad f) = 1/r pdv(, r) (r D pdv(f, r)) + pdv(, z) (D pdv(f, z)), $ <eq:ops-rz>
   supplemented by the regularity/symmetry boundary condition $lr(pdv(f, r) bar)_(r=0) = 0$ on the centerline axis $r = 0$.

2. *2D Planar Hexagonal ($2"D-Hex"$, $d = 2$):*
   The radial plane $Omega_"hex" subset RR^2$ is tiled by regular hexagonal prisms of flat-to-flat assembly pitch $PSA$ and cross-sectional area $A_"hex" = (sqrt(3)/2) PSA^2$. Gradient and divergence operators are standard planar Euclidean operators:
   $ grad f = (pdv(f, x), thin pdv(f, y))^T, quad divg (D grad f) = pdv(, x)(D pdv(f, x)) + pdv(, y)(D pdv(f, y)). $ <eq:ops-hex2d>
   Axial neutron leakage is represented by an equivalent transverse buckling $BzSq := (pi / (H + 2 delta_"ext"))^2 > 0$, where $H$ and $delta_"ext" approx 0.7104 / Sigmatr$ (or extrapolated reflector saving) are expressed in $"cm"$ ($H = 100 thin "cm"$). In the planar PDEs, $BzSq$ augments strictly the $(1, 1)$ and $(2, 2)$ diagonal entries of $(Lop Phi)_g$ by adding $+ D0g(g) BzSq$ to the $phi0hatg(g)$ block diagonal and $+ 5 D2g(g) BzSq$ to the $times 5$-scaled $phi2g(g)$ block diagonal (without altering $D0g(g)$, $D2g(g)$, or off-diagonal $-2 Sigmatg(g)$ coupling). For 2D-Hex thermal-hydraulic coupling, axial channel profiles are collapsed onto the planar slice using fission-power-weighted axial averaging for effective fuel temperature $Teff$ and volume-weighted axial averaging for sodium temperature $Tcool$ and density $rhoNa$.

3. *3D Hexagonal-$Z$ ($3"D-Hex-"Z$, $d = 3$):*
   The full three-dimensional core is represented by the product domain $Omega_"HexZ" = Omega_"hex" times [0, H_"tot"]$, partitioned axially into material and burnup planes (active core, axial blankets, plena, and control rod follower zones) with standard 3D Euclidean operators:
   $ grad f = (pdv(f, x), thin pdv(f, y), thin pdv(f, z))^T, quad divg (D grad f) = pdv(, x)(D pdv(f, x)) + pdv(, y)(D pdv(f, y)) + pdv(, z)(D pdv(f, z)). $ <eq:ops-hexz>
   A future *3D Cartesian ($X$-$Y$-$Z$)* engine for square-lattice PWR/BWR cores shares @eq:ops-hexz directly by substituting rectangular prism cells for hexagonal prisms.

== Multi-Reactor Extensibility Contract <sec:phys-contract>

To ensure *Atome* accommodates future thermal-spectrum and fluid-fuel reactor types without rewriting core solver equations, five physical interface hooks are baked directly into the continuous formulation (@tab:reactor-contract).

#figure(
  table(
    columns: (1.1fr, 1.4fr, 1.5fr),
    [*Physical Hook*], [*Superphénix SFR Baseline (v1)*], [*Future Reactor Extensions (PWR / BWR / CANDU / MSR)*],
    [Energy group count $G$ & scattering], [ECCO $G = 33$ (or $6$--$12$ collapsed); down-scattering dominant], [Arbitrary $G$ ($2$--$69$+); full up-scattering retention for $Sigmas(0, g', g)$ when $g' > g$],
    [Neutronics angular fidelity], [Runtime toggle: #SP3 ($phi0hatg(g), phi2g(g)$) or #P1 ($phi2g(g) equiv 0$)], [Identical unified #SP3 / #P1 operator across Hex-$Z$, $R$-$Z$, and future $X$-$Y$-$Z$],
    [Precursor transport $divg (uf C_i)$], [$uf equiv arrow(0)$ (immobile solid MOX pellets)], [Active advection field $uf (rvec, t) != arrow(0)$ for circulating-fuel MSRs],
    [Coolant equation of state & phase], [Single-phase liquid Na (Fink--Leibowitz @fink1995); boiling alarm check], [Swappable EOS & closure models: subcooled water (PWR/CANDU), two-phase drift-flux (BWR), molten fluoride/chloride salt (MSR)],
    [Fuel geometry & reactivity feedback], [Annular MOX + 316Ti clad; axial, diagrid/above-core load-pad & driveline expansion], [Solid $"UO"_2$ + Zircaloy (PWR/BWR), void & moderator density feedback, off-line/on-line refueling],
  ),
  caption: [Multi-reactor physical extensibility contract embedded in the governing equations.],
) <tab:reactor-contract>
