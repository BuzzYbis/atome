#import "../common/template.typ": *
#import "../common/notation.typ": *

= Reference Reactor & Modular Physics Architecture <sec:phys-arch>

This chapter establishes the physical scope, validation baseline, spatial domain abstractions, and modular extension points of the *Atome* simulation framework. The continuous conservation laws of Chapters 2 through 6 are written in architecture-independent form. The implementation covers one reactor type, the sodium-cooled fast reactor (SFR), with the French *Superphénix 1* core as its reference; @sec:phys-contract lists which extension points exist in the code and which are formulation only.

== Superphénix 1 Start-Up Core Baseline <sec:phys-spx>

The primary validation reference for ATOME-SPEC-01 is the *Superphénix 1* ($3000 thin "MW"_"th"$, $1240 thin "MW"_"e"$) pool-type Sodium-cooled Fast Reactor located at Creys-Malville, France, operated at zero-power start-up and nominal full-power conditions as standardized in the European ESFR-SMART Superphénix benchmarks @ponomarev2022_p1 @ponomarev2022_p2 and fast-reactor reference literature @waltar2012.

The *benchmark start-up core model* of Ponomarev et al. @ponomarev2022_p1 defines the reference observables: $190$ Inner Core (IC) and $168$ Outer Core (OC) fissile subassemblies ($358$ total; plant Table 1 footnotes report $193 \/ 171 = 364$ for the as-built plant), $18$ internal steel diluent subassemblies, $225$ depleted $"UO"_2$ radial fertile blanket subassemblies, and $294$ stainless-steel reflector subassemblies (with isothermal benchmark reference states `Conf1` at $600 thin "K"$ rods withdrawn, `IDCrit = 7`, and `Conf2` with CSD rods inserted $40 thin "cm"$, `IDCrit = 8`). Reactivity control and shutdown are provided by $21$ Main Control and Shutdown (CSD / SCP) and $3$ Diverse Shutdown (DSD / SAC) assemblies containing $31$ enriched boron carbide ($"B"_4"C"$) absorber pins each. Each fissile subassembly encloses a triangular bundle of $271$ helical wire-wrapped fuel pins inside a closed Type 316Ti austenitic stainless-steel hexagonal wrapper duct (hexcan) mounted on a Type 304L lower diagrid.

*Atome* does not take its radial layout from the benchmark. Its core map (`CoreMap::superphenix_919`, file `data/core_maps/superphenix_919.json`) is the commissioning layout of Garcia, Sciora and Rimpault (2019): $919$ assemblies on hexagonal rings $0$--$17$ ($3 R (R + 1) + 1$ with $R = 17$), with IC MOX on rings $0$--$9$, OC MOX on rings $8$--$12$, radial blanket on rings $11$--$14$ and steel reflectors on rings $14$--$17$. Its inventory differs from the benchmark in one place: it counts $3$ neutron-guide channels (GDN, on ring $12$) and $291$ steel reflectors where the benchmark counts $294$ reflectors. The $21$ SCP rods form two banks, a $6$-rod inner curtain on ring $4$ and a $15$-rod outer curtain along the IC/OC interface; the $3$ SAC rods sit on ring $5$. Three presets share the map:
- `CMP` (*cœur de montée en puissance*, default): $190$ IC + $168$ OC, $18$ DIMEP steel diluents ($3$ on ring $2$ and $15$ face-adjacent to the outer SCP rods);
- `nominal`: the $18$ DIMEP positions loaded with IC MOX ($208$ IC + $168$ OC);
- `C1D` (*cœur de première divergence*): $33$ further IC positions replaced by diluents ($157$ IC + $168$ OC, $51$ DIMEP).
The builder checks each preset's inventory. A $120 degree$ rotational sector of $R (R + 1) + 1 = 307$ assemblies is available for symmetric states. As-fabricated ($20 degree "C"$, distinct from the $180 degree "C"$ "cold" state in @ponomarev2022_p1) benchmark geometry and the values the implementation uses are compared in @tab:spx-core.

#figure(
  table(
    columns: (1.25fr, 1.35fr, 1.6fr),
    [*Parameter*], [*Benchmark Value* @ponomarev2022_p1 @ponomarev2022_p2], [*Atome Implementation*],
    [Nominal core thermal power, $P_"th"$], [$3000 thin "MW"_"th"$], [$3.0 thin "GW"_"th"$ full core; $1.0 thin "GW"_"th"$ on the $120 degree$ sector],
    [Assemblies on the diagrid], [---], [$919$ on rings $0$--$17$ ($307$ in the $120 degree$ sector)],
    [Fissile subassemblies (IC / OC)], [$190 \/ 168$ ($358$; plant $193 \/ 171$)], [`CMP` $190 \/ 168$; `nominal` $208 \/ 168$; `C1D` $157 \/ 168$],
    [Radial blanket / diluents / reflectors], [$225$ RB / $18$ diluents / $294$ reflectors], [$225$ RB / $18$ DIMEP (`CMP`) / $291$ reflectors + $3$ neutron guides],
    [Control & shutdown assemblies], [$21$ CSD / $3$ DSD, $31$ enriched $"B"_4"C"$ pins each (Table 4 @ponomarev2022_p1)], [$21$ SCP ($6$ inner + $15$ outer curtain) / $3$ SAC, $31$ pins each ($744$ absorber pins)],
    [Fuel and blanket pins], [---], [$97 thin 018$ MOX + $20 thin 475$ $"UO"_2$ $= 117 thin 493$ (`CMP`); $122 thin 371$ (`nominal`); $108 thin 550$ (`C1D`)],
    [Fissile fuel composition], [Annular MOX ($("U","Pu")"O"_(2-x)$), benchmark nuclide number densities (plant Table 1: $16.0 \/ 19.7 thin "wt%"$)], [Fuel-property inputs: $"PuO"_2$ mole fraction $y = 0.16$ (IC) / $0.19$ (OC), $OM = 1.98$, porosity $0.05$, $rho = 10 thin 420 thin "kg/m"^3$],
    [Fissile pellet ($20 degree "C"$)], [$7.14 thin "mm"$ OD / $2.0 thin "mm"$ bore], [$R_"in" = 1.00 thin "mm"$, $R_"fo" = 3.57 thin "mm"$],
    [Axial column], [Active fissile height $H = 1.00 thin "m"$; $0.30 thin "m"$ axial blankets (Tables 1--2 @ponomarev2022_p1)], [$0.20 thin "m"$ lower plenum, $0.30$ + $1.00$ + $0.30 thin "m"$ blanket/active/blanket, $0.20 thin "m"$ upper plenum ($2.00 thin "m"$); radial blanket column $1.60 thin "m"$],
    [Axial & radial blanket pellets], [Solid depleted $"UO"_2$: axial $7.07 thin "mm"$ OD; radial $14.36 thin "mm"$ OD (Tables 2--3)], [Radial blanket pin $R_"fo" = 7.18$, $R_"ci" = 7.33$, $R_"co" = 7.9175 thin "mm"$; axial blankets are neutronic regions only (@sec:phys-th-mapping)],
    [Diagrid assembly pitch, $PSA$], [$179.0 thin "mm"$], [$17.90 thin "cm"$],
    [Hexcan outer flat-to-flat / wall / gap], [$173.0$ / $4.5$ / $6.0 thin "mm"$], [Inner flat-to-flat $D_("flat,in") = 164.0 thin "mm"$],
    [Fissile bundle: pins / pitch $p_"pin"$ / clad OD $D$], [$271$ / $9.80$ / $8.50 thin "mm"$; clad ID $7.37 thin "mm"$, $p_"pin" \/ D = 1.153$; wire-equivalent OD $8.584 thin "mm"$], [$R_"ci" = 3.685$, $R_"co" = 4.25 thin "mm"$; wire $d_"wire" = 1.20 thin "mm"$, lead $H_w = 300 thin "mm"$ ($H_w \/ D = 35.3$)],
    [Radial blanket bundle], [$91$ pins / pitch $16.90 thin "mm"$ / clad $14.66 \/ 15.835 thin "mm"$ (Table 3)], [$p_"pin" \/ D = 1.067$; wire $d_"wire" = 1.065 thin "mm"$, lead $H_w = 300 thin "mm"$],
    [Structural steels (core / diagrid)], [AISI 316Ti / AISI 304L @kim1975], [Type 316 properties for the cladding (@sec:phys-pin); 304L expansion law for the diagrid (@sec:phys-rad-exp)],
    [Sodium inlet / outlet temperature], [$395 degree "C"$ ($668.15 thin "K"$) / $545 degree "C"$ ($818.15 thin "K"$), $Delta T = 150 thin "K"$ @ponomarev2022_p2], [$Tin = 668.15 thin "K"$ prescribed; outlet computed],
    [Primary sodium mass flow rate], [$16 thin 400 thin "kg/s"$ (core channels + bypass) @ponomarev2022_p2], [$16 thin 400 thin "kg/s"$ split over the $919$ channels by the common-plenum pressure balance with zone orifices (@sec:phys-th-mapping)],
  ),
  caption: [Superphénix 1 start-up core: benchmark reference parameters and the values used by the implementation (`atome-data/src/core_map.rs`, `atome-mesh/src/hex.rs`, `atome-th`).],
) <tab:spx-core>

#assumption([Core-Only Simulation Boundary (v1 Scope)])[
  Version 1 models the *reactor core domain* $Omega$ in isolation. The Intermediate Heat Exchangers (IHX), primary/secondary sodium pumps, steam generators, and turbine-generator Balance of Plant (BoP) are explicitly *out of scope*. Consequently, the following time-dependent boundary inputs are prescribed externally as functions of time $t >= 0$:
  1. Core inlet sodium temperature $Tin (t)$ (one value per channel, uniform or radially zoned across the diagrid inlet plenum);
  2. Total core sodium mass flow rate $mdot_"core" (t)$ and outlet plenum pressure $P_"out" (t)$ (from which core pressure drop $Delta P_"core"$ and subassembly flow splits are solved via the channel momentum balance, or fixed orifice-zone fractions are imposed);
  3. Control and shutdown rod bank insertion positions $zCR (t)$ (measured from the top of the active fissile column, prior to differential thermal expansion $Delta zCR$).
  A loss of flow is therefore a prescribed $mdot_"core" (t)$: the unprotected-loss-of-flow case of @sec:phys-current-results imposes $mdot_"core" (t) = mdot_"core" (0) \/ (1 + t \/ tau)$ with $tau = 10 thin "s"$, floored at $6 thin %$ of nominal flow.
]

== Spatial Domain Abstractions <sec:phys-domains>

Every neutronic PDE in Chapter 2 is formulated over an abstract bounded spatial domain $Omega subset RR^d$ with piecewise-smooth boundary $partial Omega$ and outward unit normal $nhat$. The Geometry Engine (`atome-mesh`) instantiates one of three coordinate realizations:

1. *2D Axisymmetric Cylindrical ($R$-$Z$, $d = 2$):*
   The core is homogenized into concentric radial rings bounded by prescribed radii $r_(k plus.minus 1/2)$ and axial planes:
   $ Omega_(R Z) = {(r, z) in RR^2 : 0 <= r <= R_"max", thin 0 <= z <= H_"tot"}, quad V_"ring" = pi (r_(k+1/2)^2 - r_(k-1/2)^2) Delta z. $ <eq:domain-rz>
   For any scalar field $f(r, z)$ and isotropic diffusion coefficient $D(r, z)$, the gradient and weighted divergence operators are
   $ grad f = (pdv(f, r), thin pdv(f, z))^T, quad divg (D grad f) = 1/r pdv(, r) (r D pdv(f, r)) + pdv(, z) (D pdv(f, z)), $ <eq:ops-rz>
   supplemented by the regularity/symmetry boundary condition $lr(pdv(f, r) bar)_(r=0) = 0$ on the centerline axis $r = 0$.

2. *2D Planar Hexagonal ($2"D-Hex"$, $d = 2$):*
   The radial plane $Omega_"hex" subset RR^2$ is tiled by regular hexagonal prisms of flat-to-flat assembly pitch $PSA$ and cross-sectional area $A_"hex" = (sqrt(3)/2) PSA^2$. Gradient and divergence operators are standard planar Euclidean operators:
   $ grad f = (pdv(f, x), thin pdv(f, y))^T, quad divg (D grad f) = pdv(, x)(D pdv(f, x)) + pdv(, y)(D pdv(f, y)). $ <eq:ops-hex2d>
   Axial neutron leakage is represented by an equivalent transverse buckling $BzSq > 0$, an input of the planar geometry (`axial_buckling_sq`); the recommended value is $BzSq := (pi / (H + 2 delta_"ext"))^2$, where $H$ and $delta_"ext" approx 0.7104 / Sigmatr$ (or extrapolated reflector saving) are expressed in $"cm"$ ($H = 100 thin "cm"$). In the planar PDEs, $BzSq$ augments strictly the $(1, 1)$ and $(2, 2)$ diagonal entries of $(Lop Phi)_g$ by adding $+ D0g(g) BzSq$ to the $phi0hatg(g)$ block diagonal and $+ 5 D2g(g) BzSq$ to the $times 5$-scaled $phi2g(g)$ block diagonal (without altering $D0g(g)$, $D2g(g)$, or off-diagonal $-2 Sigmatg(g)$ coupling). For 2D-Hex thermal-hydraulic coupling, one prescribed normalized axial shape $w_j$ ($sum_j w_j = 1$) distributes each assembly power over the channel's axial nodes, and the same weights collapse $Teff$, $Tcool$ and $rhoNa$ back onto the planar slice.

3. *3D Hexagonal-$Z$ ($3"D-Hex-"Z$, $d = 3$):*
   The full three-dimensional core is represented by the product domain $Omega_"HexZ" = Omega_"hex" times [0, H_"tot"]$, partitioned axially into material and burnup planes (active core, axial blankets, plena, and control rod follower zones) with standard 3D Euclidean operators:
   $ grad f = (pdv(f, x), thin pdv(f, y), thin pdv(f, z))^T, quad divg (D grad f) = pdv(, x)(D pdv(f, x)) + pdv(, y)(D pdv(f, y)) + pdv(, z)(D pdv(f, z)). $ <eq:ops-hexz>
   For Superphénix, $H_"tot" = 200 thin "cm"$ with the five axial zones of @tab:spx-core; withdrawn absorbers park above the active core and a sodium follower fills the vacated length. A 3D Cartesian ($X$-$Y$-$Z$) engine for square-lattice cores would share @eq:ops-hexz; it is not implemented and no milestone schedules it.

== Multi-Reactor Extensibility Contract <sec:phys-contract>

The continuous formulation keeps five physical interface points open for other reactor types (@tab:reactor-contract). Only the SFR column is implemented. Some points exist in the code as Rust traits (`GeometryEngine`, `CrossSectionProvider`, `CoolantEos`, `ThermalHydraulicsModel`) with SFR implementations only; the thermal-spectrum and fluid-fuel extensions in the third column are formulation only, and no milestone of the roadmap schedules them.

#figure(
  table(
    columns: (1.1fr, 1.5fr, 1.4fr),
    [*Physical Hook*], [*Superphénix SFR Baseline (implemented)*], [*Other Reactor Types (formulation only)*],
    [Energy group count $G$ & scattering], [Bundle-defined $G$ (ECCO $G = 33$, or condensed); full $G times G$ matrix $Sigmas(0, g', g)$, up-scattering accepted], [Thermal up-scattering libraries ($2$--$69$+ groups) for PWR / BWR / CANDU],
    [Neutronics angular fidelity], [Runtime toggle #SP3 ($phi0hatg(g), phi2g(g)$) or #P1 ($phi2g(g) equiv 0$) on $R$-$Z$, 2D-Hex and Hex-$Z$], [The same operator on an $X$-$Y$-$Z$ geometry],
    [Precursor transport $divg (uf C_i)$], [$uf equiv arrow(0)$ (immobile solid pellets); no advection term in the code], [Advection field $uf (rvec, t) != arrow(0)$ for circulating-fuel MSRs],
    [Coolant equation of state & phase], [Single-phase liquid Na (Fink--Leibowitz @fink1995) behind the `CoolantEos` trait; boiling alarm], [Subcooled water (PWR/CANDU), two-phase drift-flux (BWR), molten salt (MSR)],
    [Fuel geometry & reactivity feedback], [Annular or solid oxide pins ($R_"in" >= 0$) + 316Ti clad; axial, diagrid/above-core load-pad & driveline expansion], [$"UO"_2$ + Zircaloy (PWR/BWR), moderator density feedback, on-line refueling],
  ),
  caption: [Multi-reactor extensibility contract: implemented SFR baseline and formulation-only extensions.],
) <tab:reactor-contract>
