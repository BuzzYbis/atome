#import "../common/template.typ": *
#import "../common/notation.typ": *

= Multiphysics Reactivity Feedbacks & Mechanical Core Expansion <sec:phys-feedbacks>

Sodium-cooled fast reactors exhibit a distinct balance of neutronic, thermophysical, and structural-mechanical reactivity feedbacks @waltar2012. Unlike light-water reactors governed primarily by moderator density and Doppler effects, safe self-stabilization of *Superphénix* relies critically on negative Doppler broadening paired with thermal-mechanical expansion of fuel pellets, the lower steel diagrid, above-core load pads, and control rod drivelines.

== Doppler Reactivity Feedback <sec:phys-doppler>

Resonance broadening of heavy-metal capture ($attach("U", tl: 238)$, $attach("Pu", tl: 240)$) and fission ($attach("Pu", tl: 239)$) cross-sections is evaluated locally through the $sqrt(T)$ Bondarenko self-shielding law (@eq:sqrt-t-doppler) driven by an effective fuel temperature $Teff (rvec, t)$. For an annular or solid MOX pellet discretized radially at axial node $z$, *Atome* uses the direct volume-averaged pellet temperature @hebert2020:
$ Teff (z, t) = (integral_(R_"in")^(R_"fo") T(r, z, t) thin r thin dd(r)) / (integral_(R_"in")^(R_"fo") r thin dd(r)), $ <eq:teff>
which is physically accurate in fast-spectrum SFR MOX pins because neutron mean free paths ($tilde.op "cm"$) far exceed the pellet radius ($R_"fo" = 3.57 thin "mm"$), avoiding strong radial surface-rim resonance self-shielding (unlike thermal-spectrum LWRs, where Rowlands chord weighting @rowlands1962 $4/9 T_"center" + 5/9 T_"surf"$ compensates for low-energy $attach("U", tl: 238)$ rim capture).
For integral diagnostics and benchmark comparison @ponomarev2022_p1, the core-wide *Doppler constant* $KD$ is defined as
$ KD := Teff pdv(rho, Teff) = pdv(rho, ln Teff) quad ["pcm"], quad Delta rho_D = KD ln (Teff / T_("eff",0)). $ <eq:doppler-constant>
In the Superphénix start-up benchmark core (Conf1, rods withdrawn @ponomarev2022_p1 Table 19), the separate whole-core reference Doppler constant is $KD = -1135 thin "pcm"$ (while the five individual zone-wise perturbations reported in Table 19 are IC fissile $-757 thin "pcm"$, OC fissile $-257 thin "pcm"$, radial blanket $-28 thin "pcm"$, lower axial blanket $-54 thin "pcm"$, and upper axial blanket $-19 thin "pcm"$, summing to $-1115 thin "pcm"$), because $attach("U", tl: 238)$ resonance capture broadening substantially outweighs the positive $attach("Pu", tl: 239)$ fission contribution.

== Sodium Density & Void Reactivity Effect <sec:phys-navoid>

Reduction of liquid sodium density $rhoNa (rvec, t)$ (due to thermal expansion or voiding) alters local macroscopic cross-sections via $N_"Na" (rvec, t) = 10^(-30) thin (rhoNa (rvec, t) N_A) / M_"Na"$ [$"atom" / ("b" dot.op "cm")$]. Using exact perturbation theory @eq:exact-perturbation, the total sodium density/void reactivity effect decomposes cleanly into three competing physical mechanisms @waltar2012 @stacey2018:

$ Delta rho_"Na" = underbrace(Delta rho_"scat"^(> 0 " in center"), "Spectral hardening") + underbrace(Delta rho_"leak"^(< 0 " everywhere"), "Leakage increase") + underbrace(Delta rho_"capt"^(> 0 " small"), "Capture loss"). $ <eq:navoid-decomp>

1. *Spectral Hardening ($Delta rho_"scat"$):* Removal of $attach("Na", tl: 23)$ reduces elastic and inelastic slowing-down across the $10 thin "keV"$--$2.0 thin "MeV"$ range (as well as near the $2.85 thin "keV"$ sodium elastic scattering resonance). Because the neutron reproduction factor $eta(E) = nu sigma_f / sigma_a$ of $attach("Pu", tl: 239)$ rises steeply with energy above $100 thin "keV"$ while the fraction of neutrons exceeding the $attach("U", tl: 238)$ fast-fission threshold ($approx 1 thin "MeV"$) also increases, hardening the spectrum introduces strong *positive* reactivity in the central inner core.
2. *Leakage Increase ($Delta rho_"leak"$):* Reducing $N_"Na"$ decreases $Sigmatrg(g)$, increasing $D0g(g) = 1/(3 Sigmatrg(g))$ and enhancing neutron leakage out of the core into blankets and reflectors. This term is strongly *negative* near core boundaries and in the high-leakage outer core.
3. *Capture Reduction ($Delta rho_"capt"$):* Reduced parasitic capture in $attach("Na", tl: 23)$ contributes a small positive term.

In the Superphénix benchmark model, central spectral hardening outweighs leakage, producing a positive IC + OC fissile sodium void worth of $+968 thin "pcm"$ in Conf1 with rods withdrawn ($+885 thin "pcm"$ IC, $+83 thin "pcm"$ OC; `IDCrit = 7`) and $+853 thin "pcm"$ in Conf2 with control rods inserted $40 thin "cm"$ ($+770 thin "pcm"$ IC, $+83 thin "pcm"$ OC; `IDCrit = 8`) @ponomarev2022_p1 (Table 19; $+0.206 thin "pcm/K"$ isothermal sodium density coefficient). To resolve both spectral and leakage components accurately without condensation bias (especially when using $6$--$12$ broad transient groups), macroscopic/fine-group cross-sections @eq:group-collapse must be tabulated against local $(rhoNa, Tcool)$ using voided-state weighting spectra where appropriate.

== Thermal-Mechanical Core Expansion Models <sec:phys-expansion>

Thermal expansion of core internals is essential for SFR passive stability and transient power-to-flow feedback @waltar2012 @ponomarev2022_p2. Temperature-dependent linear expansion coefficients $alpha(T)$ for MOX fuel, 316Ti cladding/wrappers ($alpha_("316Ti")(T) = 1.294 times 10^(-5) + 9.354 times 10^(-9) T - 3.314 times 10^(-12) T^2 thin "K"^(-1)$), and 304L diagrid steel follow the Ponomarev et al. @ponomarev2022_p1 correlations (evaluated via integrated secant strain $integral_(T_0)^T alpha(T') thin dd(T')$ over large temperature swings, linearized below around $(T_0)$), while structural assembly lengths ($L_"DL", L_"vessel"$), cantilever pad ratio ($w_"pad"$), and thermal inertia constants ($tau_"diagrid", tau_"DL", tau_"vessel"$) for Part II transient validation are supplied from Superphénix Part II @ponomarev2022_p2. Differential hexcan thermal bowing across wrapper radial temperature gradients is excluded in v1. Three coupled mechanisms preserve total nuclide mass while perturbing geometry and homogenized densities (applying combined dilution $[(1 + epsilon_z)(1 + epsilon_r)^2]^(-1)$ to fuel nuclide densities and $f_"fuel"$ whenever axial and radial expansion act concurrently):

=== Axial Fuel Expansion <sec:phys-ax-exp>

Depending on burnup state, axial elongation of the active fuel column $H(t) = H_0 (1 + epsilon_z (t))$ is governed either by fresh free-standing MOX pellet expansion ($alphaF$) or by burnup-locked fuel--cladding expansion ($alpha_"clad"$):
$ epsilon_z (t) = cases(
  alphaF (overline(T)_"fuel" (t) - overline(T)_("fuel",0)) & quad #[free pellet regime (fresh/BOL),],
  alpha_"clad" (overline(T)_"clad" (t) - overline(T)_("clad",0)) & quad #[pellet--clad locked regime (MOL/EOL).],
) $ <eq:axial-strain>
Conserving total heavy-metal mass ($integral_0^H N_"fuel" A_"fuel" dd(z) = "const"$) requires simultaneous adjustment of axial node heights and homogenized fuel nuclide number densities:
$ Delta z_j = Delta z_(j,0) (1 + epsilon_z), quad N_("fuel",k) = N_("fuel",k,0) / (1 + epsilon_z), $ <eq:axial-mass-cons>
shifting the active-core / upper-axial-blanket boundary rigidly upward by $+H_0 epsilon_z$ (absorbed in the upper sodium plenum extension), while non-fuel cladding and sodium densities remain fixed in the laboratory frame. In the benchmark model, pure fuel axial expansion gives $-0.186 thin "pcm/K"$ (computed with rods withdrawn to isolate geometry dilation from differential rod insertion) @ponomarev2022_p1 (Table 19).

=== Radial Core / Diagrid & Load-Pad Expansion <sec:phys-rad-exp>

Subassemblies rest in the lower Type 304L stainless-steel *diagrid* (immersed in inlet plenum sodium at $Tin (t)$) and are laterally restrained above the active core by *above-core load pads (ACLP)* exposed instantaneously in v1 to the mass-flow-weighted core outlet temperature $overline(T)_"out" (t) := (sum_c mdot_c T_("out",c)) / (sum_c mdot_c)$ @waltar2012. Radial pitch strain $epsilon_r (t)$ is modeled as:
$ epsilon_r (t) = alphaD (overline(T)_"diagrid" (t) - T_("in",0)) + alpha_"ACLP" thin w_"pad" (overline(T)_"out" (t) - T_("out",0)), $ <eq:radial-strain>
where $overline(T)_"diagrid" (t)$ tracks inlet temperature $Tin (t)$ through a structural thermal inertia lag $tau_"diagrid" thin dv(overline(T)_"diagrid", t) = Tin (t) - overline(T)_"diagrid" (t)$, and $w_"pad"$ is a dimensionless geometric cantilever lever ratio (zero if subassemblies are free-flowering at the top). Under uniform radial dilation $PSA (t) = P_("SA",0) (1 + epsilon_r)$, cross-sectional assembly area grows as $A_"hex" = A_("hex",0) (1 + epsilon_r)^2$, conserving solid fuel and structural steel mass per unit height while additional liquid sodium fills the widened inter-assembly gaps:
$ N_("solid",k) = N_("solid",k,0) / (1 + epsilon_r)^2, quad V_"Na,cell" = V_("cell",0) (1 + epsilon_r)^2 - V_("solid",0) => N_"Na"^"hom" = N_"Na"^"local" thin (1 - (1 - f_("Na",0)) / (1 + epsilon_r)^2). $ <eq:radial-mass-cons>
This radial expansion increases core leakage and dilutes fissile density, yielding a strongly negative benchmark diagrid expansion coefficient of $-0.992 thin "pcm/K"$ @ponomarev2022_p1 (Table 19).

=== Control Rod Driveline (CRDL) Differential Expansion <sec:phys-crdl>

Upper control rod driveline shafts span the hot outlet plenum above the core, whereas the reactor vessel wall supporting the diagrid is bathed in cold inlet sodium. Consequently, any rise in core outlet temperature $overline(T)_"out" (t)$ elongates the drivelines downward into the core, while upward fuel column elongation $H_0 epsilon_z (t)$ pushes the top of the active fuel stack upward past the stationary absorber tips---both effects *increase* relative absorber insertion into the active core @waltar2012 @ponomarev2022_p1 @ponomarev2022_p2:
$ Delta zCR (t) = L_"DL" thin alpha_"DL" (overline(T)_"DL" (t) - T_("out",0)) - L_"vessel" thin alpha_"vessel" (overline(T)_"vessel" (t) - T_("in",0)) + H_0 thin epsilon_z (t), $ <eq:crdl-shift>
where the driveline and vessel structural temperatures satisfy first-order thermal lag ODEs:
$ tau_"DL" dv(overline(T)_"DL", t) = overline(T)_"out" (t) - overline(T)_"DL" (t), quad tau_"vessel" dv(overline(T)_"vessel", t) = Tin (t) - overline(T)_"vessel" (t). $ <eq:crdl-lag>
To prevent double-counting, control rod bank insertion $zCReff (t) = zCR (t) + Delta zCR (t)$ in @eq:state-vector is defined in the *fuel-column-relative frame* (measured downward from the expanded top of the active fuel column; if rod tips were instead tracked in absolute laboratory elevation on the stretched mesh @eq:axial-mass-cons, the $+ H_0 epsilon_z (t)$ term in @eq:crdl-shift would be omitted). Because $Delta zCR > 0$ inserts absorber deeper into the active core upon overpower or fuel heat-up, CRDL and axial expansion provide negative safety feedbacks.
