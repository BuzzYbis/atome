#import "../common/template.typ": *
#import "../common/notation.typ": *

= Core Thermal-Hydraulics (Liquid-Metal Multi-Channel Model) <sec:phys-th>

This chapter defines the continuous thermal-hydraulic conservation equations, fuel-pin conduction laws, wire-wrapped hexagonal bundle closure correlations, and liquid-sodium thermophysical equations of state for the Superphénix core baseline.

== Multi-Channel Core Mapping <sec:phys-th-mapping>

Each hexagonal fuel or radial blanket subassembly $c$ (or each concentric radial ring in 2D $R$-$Z$ mode) is represented by one axially coupled 1D liquid-sodium coolant channel exchanging heat with an average representative pin scaled by the assembly pin count $N_"pin"$ ($271$ pins in Superphénix fissile subassemblies; $91$-pin radial blanket assemblies use @tab:spx-core, axial blanket planes switch pellet geometry/material to solid $7.07 thin "mm"$ OD depleted $"UO"_2$ [$R_"in" = 0$, noting $kMOX(T, 0)$ runs $approx 8\%$ below pure $"UO"_2$ unless a dedicated $"UO"_2$ conductivity switch is enabled], and $18$ steel diluents, $294$ steel reflectors, and $24$ absorber assemblies map to coolant-only/bypass channels with $T_"abs" := Tcool$ in v1). For safety margin evaluation, an optional hot-channel peaking factor $F_q >= 1$ scales the local volumetric heat source $qtriple$ of a parallel hot pin/subchannel.

#assumption([Closed Hexcan Wrapper & Inter-Wrapper Coupling Hook])[
  Because Superphénix subassemblies are enclosed in solid $4.5 thin "mm"$ Type 316Ti stainless-steel hexagonal wrappers, turbulent and convective *inter-assembly coolant cross-flow* between adjacent assemblies is neglected ($mdot_c$ is conserved axially along each channel $c$). To allow future low-flow natural-convection decay-heat studies, the coolant energy equation exposes an optional inter-wrapper radial heat flux $qdouble_"IWF"$ across the $6.0 thin "mm"$ inter-wrapper sodium gaps, defaulting to adiabatic wrapper walls ($qdouble_"IWF" = 0$) in nominal forced-convection v1 runs.
]

== 1D Radial Fuel Pin Heat Conduction & Material Laws <sec:phys-pin>

At each axial elevation $z in [0, H_"tot"]$ of channel $c$, radial heat conduction inside an axisymmetric fuel pin (neglecting axial conduction inside the ceramic pellet by the geometric aspect ratio $R_"fo" << H$, where radial gradients act over millimetres versus axial gradients over metres) obeys:
$ rho(T) c_p (T) pdv(T(r, z, t), t) = 1 / r pdv(, r) (r thin k(T) pdv(T(r, z, t), r)) + qtriple (r, z, t). $ <eq:radial-conduction>
Direct gamma and neutron heating in cladding, wrapper, and sodium (a few percent of core power in SFRs) is folded into the total recoverable fission energy $kappa_g$ in v1, so $qtriple = 0$ inside the cladding and the pellet volumetric heat source (in SI $"W/m"^3$, with $10^6 thin "cm"^3/"m"^3$ converting cm-based fission rates; transients substitute the prompt + decay-heat bracket of @eq:decay-heat) is computed from local multi-group fission rates:
$ qtriple (r, z, t) = 10^6 thin f_"dep" (r) / f_"fuel" sum_(g=1)^G kappa_g Sigmafg(g) (z, t) phi0g(g) (z, t), quad integral_(R_"in")^(R_"fo") f_"dep" (r) thin 2 pi r thin dd(r) = pi (R_"fo"^2 - R_"in"^2), $ <eq:volumetric-power>
where $f_"fuel" := V_"fuel" / V_"cell" in (0, 1]$ is the dimensionless fuel volume fraction in the homogenized neutronic cell, and $f_"dep" (r)$ is the normalized radial power-deposition profile ($equiv 1$ for uniform heating in fast spectra). The radial domain spans four sequential zones:

1. *Central Annular Void ($0 <= r < R_"in"$, Superphénix MOX pellets):*
   Adiabatic inner boundary condition at the pellet bore radius $R_"in"$:
   $ lr(pdv(T, r) bar)_(r = R_"in") = 0. $ <eq:bc-annular>
   For solid blanket $"UO"_2$ pellets (and future PWR/BWR pins), $R_"in" = 0$ and @eq:bc-annular represents radial symmetry at the centerline.

2. *MOX Fuel Pellet ($R_"in" <= r <= R_"fo"$):*
   Thermophysical properties follow the peer-reviewed evaluation of Popov et al. @popov2000 (ORNL/TM-2000/351) and Carbajo et al. @carbajo2001, IAEA-TECDOC-1496 @iaea2006_td1496, and Lucuta et al. @lucuta1996. Starting from Duriez's $95\%$ theoretical density (TD) correlation and converting via the factor $1.1579 = 1 / F_"por" (0.05)$ @popov2000 @carbajo2001, solid mixed-oxide thermal conductivity at $100\%$ TD $k_(100)(T, x)$ [$"W/(m" dot.op "K)"$] as a function of temperature $T$ [$"K"$] and hypostoichiometry deviation $x = 2.00 - OM >= 0$ is:
   $ k_(100)(T, x) = 1.1579 / (A(x) + C(x) T) + 2.3434 times 10^(11) thin T^(-5/2) exp(-16350 / T), $ <eq:kmox-100>
   with phonon-defect lattice resistance coefficients:
   $ A(x) = 2.85 x + 0.035 thin ["m" dot.op "K/W"], quad C(x) = (-7.15 x + 2.86) times 10^(-4) thin ["m/W"]. $ <eq:kmox-coeffs>
   Arbitrary as-fabricated porosity $p$ multiplies $k_(100)(T, x)$ directly by the Maxwell--Eucken porosity factor $F_"por" (p) = (1 - p) / (1 + 2 p)$ (ORNL/TM-2000/351 Eqs. 6.1 and 6.6 @popov2000 @carbajo2001, so $1.1579 dot.op F_"por" (0.05) = 1$ recovers the $95\%$ TD baseline cleanly without double-counting the density conversion) alongside the multiplicative Lucuta irradiation degradation factors @lucuta1996 @carbajo2001:
   $ kMOX (T, x, p, Bu) &= k_(100)(T, x) dot.op F_"por" (p) dot.op F_D (Bu, T) dot.op F_"PFP" (Bu, T) dot.op F_R (T), \
     F_"por" (p) &= (1 - p) / (1 + 2 p), $ <eq:kmox-irrad>
   where, with local burnup $B$ in $"at.%"$ ($B approx Bu / 9.4$ for MOX), the Lucuta factors for dissolved fission products ($F_D$, defined identically as $F_D equiv 1$ at fresh zero-burnup $Bu = 0$, and evaluated via its asymptotic limit $1 - 1/(3 omega^2)$ for $omega > 10^8$ to avoid `inf * 0 = NaN`), precipitated fission products ($F_"PFP"$), and radiation point-defect damage ($F_R$) are @lucuta1996:
   $ F_D (B, T) &= omega arctan(1 / omega) quad (F_D equiv 1 " at " Bu = 0), quad omega = 1.09 / B^(3.265) + 0.0643 (T / B)^(1/2), \
     F_"PFP" (B, T) &= 1 + (0.019 B) / (3 - 0.019 B) (1 + exp(-(T - 1200) / 100))^(-1), \
     F_R (T) &= 1 - 0.2 / (1 + exp((T - 900) / 80)) quad ("enabled for " Bu > 0; thick F_R equiv 1 " at " Bu = 0). $ <eq:lucuta-factors>

   Isobaric specific heat capacity $c_(p,"MOX")(T)$ [$"J/(kg" dot.op "K)"$] is evaluated on a *molar* basis using the Neumann--Kopp rule @carbajo2001 from the pure-oxide molar heat capacities $C_(p,"UO"_2)(T)$ and $C_(p,"PuO"_2)(T)$ divided by the MOX molar mass $M_"MOX" = (1 - y) M_("UO"_2) + y M_("PuO"_2)$ ($y$ = $"PuO"_2$ mole fraction, $M_("UO"_2) = 0.27003 thin "kg/mol"$, $M_("PuO"_2) = 0.27105 thin "kg/mol"$):
   $ c_(p,"MOX")(T) = ((1 - y) thin C_(p,"UO"_2)(T) + y thin C_(p,"PuO"_2)(T)) / M_"MOX". $ <eq:cpmox>
   Here the solid $"UO"_2$ molar heat capacity ($t = T / 1000$, $T$ in $"K"$) follows Fink's polynomial @iaea2006_td1496 @carbajo2001:
   $ C_(p,"UO"_2)(T) &= 52.1743 + 87.951 t - 84.2411 t^2 \
     & quad + 31.542 t^3 - 2.6334 t^4 - 0.71391 t^(-2) quad ["J/(mol" dot.op "K)"], $ <eq:cpuo2-fink>
   while solid $"PuO"_2$ specific heat uses Carbajo's Einstein-oscillator form @popov2000 @carbajo2001 (ORNL/TM-2000/351 Eq. 4.2 & Table 4.2: $C_1 = 322.49 thin "J/(kg" dot.op "K)"$, $C_2 = 1.4679 times 10^(-2) thin "J/(kg" dot.op "K"^2)$, $theta_E = 587.41 thin "K"$, multiplied by $M_("PuO"_2)$ for $C_(p,"PuO"_2)$, valid up to $2701 thin "K"$):
   $ c_(p,"PuO"_2)(T) = C_1 (theta_E^2 / T^2) exp(theta_E / T) / (exp(theta_E / T) - 1)^2 + 2 C_2 T quad ["J/(kg" dot.op "K)"]. $ <eq:cppuo2>

   #validity-box([MOX Thermal Conductivity, Specific Heat & Solidus Limit (Popov et al., 2000; Carbajo et al., 2001; Lucuta et al., 1996)])[
     - *Thermal conductivity #[@eq:kmox-100]--@eq:lucuta-factors:* Validated directly against Duriez's database over $T in [700, 2300] thin "K"$ ($k_(100)$ fit extended to $3100 thin "K"$), Pu fraction $3$--$15 thin "wt%"$ ($y in [0.03, 0.15]$), and $OM in [1.95, 2.00]$ (porosity $p <= 0.15$, burnup $Bu <= 80 thin "GWd/tHM"$ with $0.019 B < 3$). Stated uncertainty in ORNL/TM-2000/351 @popov2000: $plus.minus 7\%$ over $700$--$1800 thin "K"$, rising to $plus.minus 20\%$ at $3100 thin "K"$ @carbajo2001. Note that Superphénix's outer core ($y approx 0.20$) and cooler pellet rim ($< 700 thin "K"$) represent smooth extrapolations outside the primary fitted range.
     - *Specific heat #[@eq:cpmox]--@eq:cppuo2:* Valid for $T in [298.15, 2701] thin "K"$ ($"PuO"_2$ solidus limit; $3120 thin "K"$ for pure $"UO"_2$). Stated uncertainty: $plus.minus 3\%$--$5\%$ below $1500 thin "K"$, rising to $plus.minus 10\%$--$15\%$ above $2000 thin "K"$ @carbajo2001 @iaea2006_td1496.
     - *Fuel & Cladding Melt Limits:* MOX solidus limit follows ORNL/TM-2000/351 @popov2000 @carbajo2001 $T_"solidus" (y, Bu) = 3120.0 - 655.3 y + 336.4 y^2 - 99.9 y^3 - 0.5 thin Bu thin "K"$ ($Bu$ in $"GWd/tHM"$); the solver reports margin alarms whenever fuel $T_"max" >= T_"solidus"$ or cladding $T_"clad,max" >= 1683 thin "K"$.
   ]

3. *Fuel--Cladding Gas Gap ($R_"fo" <= r <= R_"ci"$):*
   Heat flux continuity across the radial gap couples the pellet outer surface temperature $T_"fo"$ and cladding inner surface temperature $T_"ci"$:
   $ -kMOX lr(pdv(T, r) bar)_(R_"fo") = hgap (T_"fo" - T_"ci") = - (R_"ci") / (R_"fo") k_"clad" lr(pdv(T, r) bar)_(R_"ci"). $ <eq:gap-bc>
   The effective gap conductance $hgap = h_s + h_f + h_r$ follows the *Ross and Stoute (1962)* correlation @ross1962 (with v1 Superphénix runs without a fuel--clad mechanical contact solver defaulting to the open-gap regime $P_c = 0 => h_s = 0$ or a configurable constant/burnup-tabulated fallback mode):
   $ h_f &= k_"gas" / (c(R_1 + R_2) + g_1 + g_2 + delta_"gap"), \
     h_s &= k_m / (a_0 R_"rough"^(1/2)) (P_c / H_"clad"), \
     h_r &= (sigma_"SB" (T_"fo"^4 - T_"ci"^4)) / ((1/epsilon_f + (R_"fo" / R_"ci")(1/epsilon_c - 1))(T_"fo" - T_"ci")), $ <eq:ross-stoute>
   using the concentric cylindrical radiation view factor, harmonic interface conductivity $k_m = 2 kMOX k_"clad" / (kMOX + k_"clad")$, RMS roughness parameter $R_"rough" = (R_1^2 + R_2^2)^(1/2)$ ($a_0 = 0.5 thin "m"^(1/2)$), jump distance $g_1 + g_2$ (standard Kennard He/Xe/Kr fill-gas values), open gap $delta_"gap"$ (zero on pellet--clad contact), contact pressure $P_c$, cladding Meyer hardness $H_"clad"$, and default emissivities $epsilon_f approx 0.80$, $epsilon_c approx 0.30$.
   #validity-box([Fuel--Cladding Gap Conductance (Ross & Stoute, 1962)])[
     Valid for ceramic oxide fuel against metallic cladding with open gaps $delta_"gap" in [0, 150] thin mu"m"$ and contact pressures $P_c <= 50 thin "MPa"$. Uncertainty in $hgap$ is typically $plus.minus 20\%$--$30\%$ due to fission-gas dilution and fuel relocation @ross1962 @todreas2021.
   ]

4. *Stainless Steel Cladding ($R_"ci" <= r <= R_"co"$, Type 316Ti / 316 Baseline):*
   Using evaluated Type 316 austenitic steel properties from Kim @kim1975 (ANL-75-55) consistent with the 316Ti benchmark core steel @ponomarev2022_p1, solid cladding thermal conductivity is
   $ k_"clad" (T) = 9.248 + 1.571 times 10^(-2) T quad ["W/(m" dot.op "K)"], $ <eq:kclad>
   with density $rho_"clad" (300 thin "K") approx 7950 thin "kg/m"^3$ and $c_(p,"clad")(T) approx 459 + 0.133 T thin ["J/(kg" dot.op "K)"]$ (valid $300 <= T <= 1683 thin "K"$ solidus, uncertainty $plus.minus 5\%$--$8\%$ @kim1975). At the outer cladding surface $r = R_"co"$, a convective Robin boundary condition couples directly to bulk coolant temperature $Tcool (z, t)$:
   $ -k_"clad" lr(pdv(T, r) bar)_(R_"co") = hconv (T_"co" - Tcool (z, t)). $ <eq:clad-conv-bc>

== 1D Axial Single-Phase Liquid Sodium Channel Equations <sec:phys-sodium>

For subassembly channel $c$ with interior hexcan flat-to-flat distance $D_("flat,in") = 173.0 - 2(4.5) = 164.0 thin "mm"$ and coolant flow area $A_c = (sqrt(3)/2) D_("flat,in")^2 - N_"pin" (pi / 4)(D^2 + d_"wire"^2)$, heated pin perimeter $P_h = N_"pin" (2 pi R_"co")$, total wetted perimeter $P_w = P_h + N_"pin" pi d_"wire" + P_"hex"$ (pins, spacer wires of diameter $d_"wire"$, and inner wrapper wall), inner hexcan perimeter $P_"hex" = 6 s_"in"$ (with flat width $s_"in"$), and hydraulic diameter $D_h = 4 A_c / P_w$, single-phase liquid sodium satisfies the 1D area-averaged mass (under the quasi-steady/Boussinesq channel assumption $pdv(mdot, z) = 0$ in the discrete solver, Document 2, Eq. (5.3)), enthalpy-energy, and momentum equations @todreas2021 @waltar2012:
$ pdv((rhoNa A_c), t) + pdv(mdot, z) &= 0, $ <eq:na-mass>
$ rhoNa A_c pdv(h, t) + mdot pdv(h, z) &= P_h thin qdouble_w (z, t) + A_c pdv(, z)(kNa pdv(Tcool, z)) - P_"hex" qdouble_"IWF" (z, t), $ <eq:na-energy>
$ 1 / A_c pdv(mdot, t) + pdv(, z)(mdot^2 / (rhoNa A_c^2)) &= -pdv(P, z) - rhoNa g_0 - (f_b / D_h + sum_k K_k delta(z - z_k)) (mdot abs(mdot)) / (2 rhoNa A_c^2), $ <eq:na-momentum>
where $qdouble_w = hconv (T_"co" - Tcool)$, $dd(h) = cpNa (Tcool) thin dd(Tcool)$, and $qdouble_"IWF" = 1/6 sum_(c' in cal(N)(c)) U_"IWF" (Tcool_(,c) - Tcool_(,c'))$ is the perimeter-averaged radial inter-wrapper heat flux (so $P_"hex" qdouble_"IWF" = sum_(c' in cal(N)(c)) s_"in" U_"IWF" (Tcool_(,c) - Tcool_(,c'))$ transfers heat per face of width $s_"in"$ to neighboring assemblies $c' in cal(N)(c)$ with effective conductance $U_"IWF"$, defaulting to zero in adiabatic wrapper mode). In @eq:na-energy, the axial molecular conduction term $A_c pdv(, z)(kNa pdv(Tcool, z))$ is negligible at nominal forced convection ($PeNum tilde.op 200$--$500$), yet is explicitly retained for low-flow regimes ($PeNum < 20$) @todreas2021.

=== Bundle Friction Factor (Cheng & Todreas, 1986) <sec:phys-cheng-todreas>

For helical wire-wrapped hexagonal pin bundles of pin pitch-to-diameter ratio $p_"pin"/D$ and wire-wrap axial lead-to-diameter ratio $H_w/D$ (for Superphénix Part I @ponomarev2022_p1, the smeared $8.584 thin "mm"$ OD against physical $8.50 thin "mm"$ OD implies fissile $d_"wire" approx 1.2 thin "mm"$, while bundle wire leads $H_w$ are supplied from Part II / design specifications @ponomarev2022_p2 @waltar2012), the bundle-averaged friction factor $f_b$ in @eq:na-momentum follows the *Cheng and Todreas (1986)* simplified bundle correlation @cheng1986 across laminar, transition, and turbulent regimes based on bundle Reynolds number $ReNum_b = (mdot D_h) / (A_c muNa)$:
$ f_b = cases(
  C_(f L) / ReNum_b & quad ReNum_b <= ReNum_(b L),
  (C_(f L) / ReNum_b) (1 - psi_b)^(1/3) + (C_(f T) / ReNum_b^(0.18)) psi_b^(1/3) & quad ReNum_(b L) < ReNum_b < ReNum_(b T),
  C_(f T) / ReNum_b^(0.18) & quad ReNum_b >= ReNum_(b T),
) $ <eq:cheng-todreas>
where the intermittency factor and regime boundaries are @cheng1986:
$ psi_b = ln(ReNum_b / ReNum_(b L)) / ln(ReNum_(b T) / ReNum_(b L)), quad ReNum_(b L) = 300 dot.op 10^(1.7 (p_"pin"/D - 1)), quad ReNum_(b T) = 10^4 dot.op 10^(0.7 (p_"pin"/D - 1)), $ <eq:cheng-bounds>
and the bundle geometry coefficients $C_(f L), C_(f T)$ are given explicitly by @cheng1986:
$ C_(f L) &= [-974.6 + 1612.0 (p_"pin"/D) - 598.5 (p_"pin"/D)^2] (H_w / D)^(0.06 - 0.085 (p_"pin"/D)), \
  C_(f T) &= [0.8063 - 0.9022 log_10 (H_w / D) + 0.3526 (log_10 (H_w / D))^2] (p_"pin"/D)^(9.7) (H_w / D)^(1.78 - 2.0 (p_"pin"/D)). $ <eq:cheng-coeffs>

#validity-box([Wire-Wrapped Bundle Friction Factor (Cheng & Todreas, 1986)])[
  Validated for triangular wire-wrapped hexagonal pin bundles over $1.067 <= p_"pin"/D <= 1.35$ (extended database $1.02 #[--] 1.42$), wire-lead ratio $4 <= H_w/D <= 52$, and $400 <= ReNum_b <= 10^5$ (covering Superphénix physical $p_"pin"/D = 9.80 / 8.50 = 1.153$ and wire-equivalent $p_"pin"/D_"eq" = 1.142$, where @eq:cheng-bounds gives $ReNum_(b L) approx 546$ and $ReNum_(b T) approx 12 thin 796$). Stated bundle friction factor uncertainty: $plus.minus 10\%$--$14\%$ @cheng1986.
]

=== Liquid-Metal Heat Transfer Correlations <sec:phys-nusselt>

#assumption([Exclusion of Dittus--Boelter for Liquid Sodium])[
  Standard turbulent water/gas correlations such as *Dittus--Boelter* ($NuNum = 0.023 thin ReNum^(0.8) PrNum^(0.4)$) are strictly invalid and *explicitly excluded* for liquid sodium. Because $PrNum_"Na" = (cpNa muNa) / kNa approx 0.004 #[--] 0.006 << 1$, molecular thermal conduction dominates turbulent eddy diffusivity across the entire boundary layer, requiring Péclet-number correlations ($PeNum = ReNum dot.op PrNum$).
]

The convective heat transfer coefficient $hconv = (NuNum thin kNa) / D_h$ in @eq:clad-conv-bc is evaluated using the *Schad-Modified (Kazimi & Carelli, 1976)* correlation @kazimi1976 as the primary closure for triangular pin bundles, with *Mikityuk (2009)* @mikityuk2009 (covering tight SFR bundles $1.1 <= p_"pin"/D <= 1.95$), *Ushakov/Subbotin* @ushakov1977 ($p_"pin"/D >= 1.2$), and *Lyon--Martinelli* @lyon1951 (circular-tube limit) as runtime-selectable alternatives:

1. *Schad-Modified (Kazimi & Carelli, 1976) [Primary Default] @kazimi1976:*
   $ NuNum = cases(
     [-16.15 + 24.96 (p_"pin"/D) - 8.55 (p_"pin"/D)^2] PeNum^(0.3), & quad 150 <= PeNum <= 1000,
     4.496 [-16.15 + 24.96 (p_"pin"/D) - 8.55 (p_"pin"/D)^2], & quad PeNum < 150.
   ) $ <eq:schad-mod>
2. *Mikityuk Triangular/Square Bundle Correlation (2009) [Alternative for Tight Lattices] @mikityuk2009:*
   $ NuNum = 0.047 (1 - e^(-3.8 (p_"pin"/D - 1))) (PeNum^(0.77) + 250). $ <eq:mikityuk>
3. *Ushakov / Subbotin Bundle Correlation (1977) [Wide-Pitch Alternative] @ushakov1977:*
   $ NuNum = 7.55 (p_"pin"/D) - 20 (p_"pin"/D)^(-13) + 3.67 / (90 (p_"pin"/D)^2) PeNum^(0.56 + 0.19 (p_"pin"/D)). $ <eq:ushakov>
4. *Lyon--Martinelli Circular-Tube Limit (1951) [Reference Check] @lyon1951 @todreas2021:*
   $ NuNum = 7.0 + 0.025 thin PeNum^(0.8). $ <eq:lyon>

#validity-box([Liquid-Metal Nusselt Correlations])[@kazimi1976 @mikityuk2009 @ushakov1977 @lyon1951
  - *Schad-Modified @eq:schad-mod:* $1.1 <= p_"pin"/D <= 1.5$, $PeNum <= 1000$ (triangular bundle); uncertainty $plus.minus 15\%$--$20\%$.
  - *Mikityuk @eq:mikityuk:* $1.1 <= p_"pin"/D <= 1.95$, $30 <= PeNum <= 5000$ (covers Superphénix $p_"pin"/D = 1.153$); uncertainty $plus.minus 10\%$--$15\%$.
  - *Ushakov/Subbotin @eq:ushakov:* $1.2 <= p_"pin"/D <= 2.0$, $1 <= PeNum <= 4000$ (note: outside Superphénix fissile pitch $p_"pin"/D = 1.153$); uncertainty $plus.minus 15\%$.
  - *Lyon--Martinelli @eq:lyon:* $10^2 <= PeNum <= 10^4$, uniform wall heat flux inside circular tubes; uncertainty $plus.minus 10\%$--$15\%$.
]

=== Sodium Thermophysical Properties (Fink & Leibowitz, ANL/RE-95/2) <sec:phys-na-props>

All thermophysical properties of saturated/subcooled liquid sodium ($T_m = 371.0 thin "K"$, normal boiling point $T_b = 1154.7 thin "K"$ at $0.101325 thin "MPa"$, critical temperature $T_c = 2503.7 thin "K"$) follow the thermodynamically consistent correlations of *Fink and Leibowitz (1995)* @fink1995:

$ rhoNa (T) &= 219.0 + 275.32 (1 - T / T_c) + 511.58 (1 - T / T_c)^(0.5) quad ["kg/m"^3], $ <eq:na-rho>
$ cpNa (T) &= 1658.2 - 0.8479 T + 4.4541 times 10^(-4) T^2 - (2.9926 times 10^6) / T^2 quad ["J/(kg" dot.op "K)"], $ <eq:na-cp>
$ kNa (T) &= 124.67 - 0.11381 T + 5.5226 times 10^(-5) T^2 - 1.1842 times 10^(-8) T^3 quad ["W/(m" dot.op "K)"], $ <eq:na-k>
$ ln muNa (T) &= -6.4406 - 0.3958 ln T + 556.835 / T quad [muNa "in Pa" dot.op "s"], $ <eq:na-mu>
$ ln P_"sat" (T) &= 11.9463 - 12633.73 / T - 0.4672 ln T quad [P_"sat" "in MPa"]. $ <eq:na-psat>

#validity-box([Liquid Sodium Properties & Single-Phase Boiling Limit (ANL/RE-95/2)])[@fink1995
  #table(
    columns: (1.1fr, 1.1fr, 1.8fr),
    [*Property*], [*Recommended Domain*], [*Stated Uncertainty (ANL/RE-95/2)*],
    [Density $rhoNa$ @eq:na-rho], [$371 #[--] 2503.7 thin "K"$], [$plus.minus 0.3\%$ ($< 866 thin "K"$); $plus.minus 0.4\%$ ($<= 1644 thin "K"$); up to $plus.minus 2\%$ near $T_c$],
    [Specific heat $cpNa$ @eq:na-cp], [$371 #[--] 1644 thin "K"$ (cap)], [$plus.minus 1\%$--$3\%$ ($371 #[--] 1300 thin "K"$); divergence $27\%$--$50\%$ above $1644 thin "K"$],
    [Thermal cond. $kNa$ @eq:na-k], [$371 #[--] 1500 thin "K"$], [$plus.minus 3\%$--$5\%$ across nominal SFR operating range],
    [Viscosity $muNa$ @eq:na-mu], [$371 #[--] 2500 thin "K"$], [$plus.minus 3\%$--$5\%$ ($<= 1200 thin "K"$); $plus.minus 10\%$ above $1500 thin "K"$],
    [Vapor pressure $P_"sat"$ @eq:na-psat], [$371 #[--] 2503.7 thin "K"$], [$plus.minus 1\%$--$3\%$ around $T_b = 1154.7 thin "K"$],
  )
  *Boiling Alarm Criterion:* Because v1 enforces a single-phase liquid-metal model, the solver evaluates $Tsat (P_"MPa" (z, t))$ by converting local hydrostatic + friction pressure $P(z, t)$ [$"Pa"$] from @eq:na-momentum via $P_"MPa" (z, t) = 10^(-6) P(z, t)$ before inverting @eq:na-psat, triggering a hard single-phase validity warning/termination whenever $Tcool (z, t) >= Tsat (P_"MPa" (z, t)) - Delta T_"margin"$ (default margin $Delta T_"margin" = 10 thin "K"$).
]
