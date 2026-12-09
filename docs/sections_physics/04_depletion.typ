#import "../common/template.typ": *
#import "../common/notation.typ": *

= Isotopic Depletion, Breeding & Fission Poisons <sec:phys-depletion>

This chapter formulates the continuous isotopic transmutation and decay equations governing fuel burnup, plutonium breeding in core and blanket zones, minor actinide accumulation, and fission-product poisoning.

== General Bateman Depletion Equation <sec:phys-bateman>

Within each homogeneous burnup zone $rvec$, the time evolution of the $N_"nuc"$-nuclide number density vector $Nvec (rvec, t) = [N_1, dots, N_(N_"nuc")]^T$ under a local multi-group scalar flux spectrum ${phi0g(g)(rvec, t)}_(g=1)^G$ is governed by the linear coupled Bateman ordinary differential system @bell1970 @pusa2011:
$ dv(Nvec (rvec, t), t) = Amat(phi(rvec, t)) thin Nvec (rvec, t), $ <eq:bateman-matrix>
where the sparse transition rate matrix $Amat in RR^(N_"nuc" times N_"nuc")$ has diagonal destruction rates and off-diagonal production rates (with conversion factor $10^(-24) thin "cm"^2/"b"$ multiplying microscopic cross-sections in barns when $phi0g(g)$ is in $"cm"^(-2) dot.op "s"^(-1)$):
$ A_(k k) &= -(lambda_k + 10^(-24) sum_(g=1)^G sigma_("dest",k,g) thin phi0g(g)), \
  A_(k j) &= b_(j -> k) thin lambda_j + y_(j -> k)^"SF" thin lambda_("SF",j) + 10^(-24) sum_(g=1)^G [ sigma_((n,gamma), j -> k, g) + sigma_((n,2n), j -> k, g) + sigma_((n,p), j -> k, g) \
  & quad + sigma_((n,alpha), j -> k, g) + sigma_((n,n'), j -> k, g) + dots + y_(j -> k, g) thin sigma_(f,j,g) ] thin phi0g(g) quad (k != j). $ <eq:bateman-entries>

Here $lambda_k$ is the total decay constant of nuclide $k$, $b_(j -> k) in [0, 1]$ is the single-daughter decay branching ratio from parent $j$ to daughter $k$ (covering $alpha$, $beta^-$, $beta^+$/electron capture, isomeric transitions, and delayed-neutron $beta^- n$ emission; spontaneous fission fragments enter separately through MF=8 yields $y_(j -> k)^"SF"$ weighted by $lambda_("SF",j)$), $sigma_((n,x), j -> k, g)$ denotes microscopic transmutation cross-sections including ground/metastable isomeric branching (e.g., $attach("Am", tl: 241)(n,gamma)attach("Am", tl: 242) / attach("Am", tl: "242m")$), and $y_(j -> k, g)$ is the *energy-dependent independent fission yield* of product $k$ from fission of actinide $j$ in group $g$, interpolated from ENDF-6 MF=8 / MT=454 yield sets (thermal, fast, and $14 thin "MeV"$ spectra) @trkov2018.

To prevent any confusion with neutronic macroscopic absorption $Sigmaag(g)$ (where $(n,2n)$ acts as a neutron multiplier rather than a sink), the Bateman destruction cross-section is explicitly denoted $sigma_("dest",k,g) = sigma_(c,k,g) + sigma_(f,k,g) + sigma_((n,2n),k,g) + sigma_((n,p),k,g) + sigma_((n,alpha),k,g) + dots$, evaluated using the locally self-shielded cross-sections from Chapter 3.

#proof(title: [Proof P2 (Positivity and Closed-Chain Atom Conservation of @eq:bateman-matrix)])[
  *Positivity:* In @eq:bateman-entries, every off-diagonal coefficient ($k != j$) is a sum of non-negative branching ratios, decay constants, microscopic cross-sections, fission yields, and scalar fluxes, so $A_(k j) >= 0$ ($Amat$ is a Metzler matrix). Choosing $mu >= max_k abs(A_(k k))$ renders $upright(B)_"sh" := Amat + mu Imat$ entrywise non-negative; hence
  $ e^(Amat t) = e^(-mu t) e^(upright(B)_"sh" t) = e^(-mu t) sum_(n=0)^infinity t^n / n! upright(B)_"sh"^n >= 0 $
  entrywise for all $t >= 0$, ensuring $Nvec (t) = e^(Amat t) Nvec (0) >= 0$ whenever $Nvec (0) >= 0$.

  *Closed-chain atom conservation:* When fission fragmentation (induced or spontaneous) and untracked particle escapes are absent, every decay or transmutation from nuclide $j$ populates a single tracked daughter ($sum_(k != j) b_(j -> k) = 1$ and $sum_(k != j) sigma_((n,x), j -> k, g) = sigma_("dest",j,g)$). Summing @eq:bateman-entries over all rows $k$ cancels $A_(j j)$ identically, yielding $sum_(k=1)^(N_"nuc") A_(k j) = 0$ for every $j$, and thus $dv(, t) sum_(k=1)^(N_"nuc") N_k (t) = sum_(j=1)^(N_"nuc") (sum_(k=1)^(N_"nuc") A_(k j)) N_j (t) = 0$.
]

== Fast-Reactor Actinide Chains & Breeding Metrics <sec:phys-breeding>

In *Superphénix* MOX fuel and depleted $"UO"_2$ radial/axial blankets, neutron capture on $attach("U", tl: 238)$ drives fissile $attach("Pu", tl: 239)$ breeding and higher-actinide buildup through the coupled transmutation--decay chain @waltar2012:
$ attach("U", tl: 238) + n -> attach("U", tl: 239) limits(arrow.r.long)^(beta^- \ T_(1/2) = 23.5 thin "min") attach("Np", tl: 239) limits(arrow.r.long)^(beta^- \ T_(1/2) = 2.36 thin "d") attach("Pu", tl: 239) limits(arrow.r.long)^(n, gamma) attach("Pu", tl: 240) limits(arrow.r.long)^(n, gamma) attach("Pu", tl: 241) limits(arrow.r.long)^(n, gamma) attach("Pu", tl: 242), $ <eq:pu-chain>
supplemented by $(n, 2n)$ reactions ($attach("U", tl: 238)(n,2n)attach("U", tl: 237) -> attach("Np", tl: 237)$) and minor actinide chains ($attach("Pu", tl: 241) limits(arrow.r.long)^(beta^-) attach("Am", tl: 241) -> attach("Am", tl: "242m") \/ attach("Cm", tl: 242) -> attach("Pu", tl: 238)$, $attach("Pu", tl: 242) -> attach("Am", tl: 243) -> attach("Cm", tl: 244)$).

Following the consistent reactivity-weighted fast-reactor breeding convention @waltar2012, *Internal Breeding Gain* ($IBG$, fissile IC + OC zones), *External Breeding Gain* ($EBG$, radial + axial blankets), *Breeding Ratio* ($BR$), and *specific burnup* ($Bu$) are defined mutually consistently as:
$ IBG = (sum_(k in "fiss") w_k thin (R_("prod",k)^"core" - R_("dest",k)^"core")) / R_("fiss,tot"), quad EBG = (sum_(k in "fiss") w_k thin (R_("prod",k)^"blanket" - R_("dest",k)^"blanket")) / R_("fiss,tot"), $ <eq:breeding-gain>
$ BR := 1 + IBG + EBG = 1 + (sum_(k in "fiss") w_k thin (R_("prod",k)^"tot" - R_("dest",k)^"tot")) / R_("fiss,tot"), $ <eq:breeding-ratio>
$ Bu(t) = 1 / (8.64 times 10^(10) thin m_("HM", 0)) integral_0^t P_"th" (t') thin dd(t') quad ["GWd/tHM"], $ <eq:burnup>
where $R_("fiss,tot")$ is the reactor-wide total fission rate (core plus blankets), $w_k$ are reactivity equivalence weights normalized to $attach("Pu", tl: 239)$ ($w_(239) = 1.0$, covering reactivity-weighted actinides in $"fiss"$, e.g., $w_(235) approx 0.77, w_(241) approx 1.4$ in fast spectra @waltar2012), and $m_("HM",0)$ is the initial heavy-metal mass in $"kg"$ (with $8.64 times 10^(10) thin "J/kgHM"$ per $"GWd/tHM"$). When explicit short-lived precursors such as $attach("U", tl: 239) (T_(1/2) = 23.5 thin "min") -> attach("Np", tl: 239) (T_(1/2) = 2.36 thin "d") -> attach("Pu", tl: 239)$ are resolved in the chain, fissile production is credited upon neutron capture entering the short-lived precursor group (backward decay weighting up to $T_(1/2) <= 30 thin "d"$, deducting non-decay precursor losses while excluding internal precursor-to-fissile decays so BOL and precursor-equilibrium breeding metrics agree). (For unweighted isotopic accounting, the simple atom ratio $BR_"atom" = R_"prod,fissile" / R_"dest,fissile"$ is also reported diagnostically.) In Superphénix-class two-zone MOX cores, $IBG < 0$ is offset by $EBG > 0$ from fertile blankets, yielding $BR approx 1.15 #[--] 1.24$ with blankets installed @waltar2012.

== Fission Product Poisons & Lumped Pseudo-FPs <sec:phys-poisons>

To guarantee seamless extensibility from fast reactors to thermal cores (PWR, BWR, CANDU, MSR), the unified Bateman matrix @eq:bateman-matrix explicitly resolves the primary saturating fission-product poison chains $attach("Te", tl: 135) -> attach("I", tl: 135) -> attach("Xe", tl: 135)$ and $attach("Nd", tl: 149) -> attach("Pm", tl: 149) -> attach("Sm", tl: 149)$. When full precursor chains ($attach("Te", tl: 135)$, $attach("Nd", tl: 149)$ and their parents) are included in the explicit multi-nuclide graph, direct independent yields $y_(j -> k, g)$ (MF=8 / MT=454) are used. When operating with a reduced 2-step poison chain omitting $attach("Te", tl: 135)$ and $attach("Nd", tl: 149)$ (which feed roughly $50\%$ of $attach("I", tl: 135)$ and nearly $100\%$ of $attach("Pm", tl: 149)$), the production yields $tilde(y)_(j -> "I135", g)$ and $tilde(y)_(j -> "Pm149", g)$ in @eq:xe-sm-chains must use *cumulative fission yields* (MF=8 / MT=459) @trkov2018:
$ dv(N_("I135"), t) &= 10^(-24) sum_(j,g) tilde(y)_(j -> "I135", g) sigma_(f,j,g) phi0g(g) N_j - (lambda_("I135") + 10^(-24) sum_g sigma_("dest","I135",g) phi0g(g)) N_("I135"), \
  dv(N_("Xe135"), t) &= lambda_("I135") N_("I135") + 10^(-24) sum_(j,g) y_(j -> "Xe135", g) sigma_(f,j,g) phi0g(g) N_j \
  & quad - (lambda_("Xe135") + 10^(-24) sum_g sigma_("dest","Xe135",g) phi0g(g)) N_("Xe135"), \
  dv(N_("Pm149"), t) &= 10^(-24) sum_(j,g) tilde(y)_(j -> "Pm149", g) sigma_(f,j,g) phi0g(g) N_j - (lambda_("Pm149") + 10^(-24) sum_g sigma_("dest","Pm149",g) phi0g(g)) N_("Pm149"), \
  dv(N_("Sm149"), t) &= lambda_("Pm149") N_("Pm149") - 10^(-24) sum_g sigma_("dest","Sm149",g) phi0g(g) N_("Sm149"). $ <eq:xe-sm-chains>

#definition([Fast-Spectrum vs. Thermal-Spectrum Poison Worth Note])[
  Although @eq:xe-sm-chains is solved identically in all reactor modes, its physical reactivity impact differs by nearly three orders of magnitude between spectrum regimes @stacey2018 @waltar2012:
  - *Superphénix SFR (Hard Spectrum):* With mean neutron energy $overline(E) approx 150 #[--] 200 thin "keV"$, the effective one-group capture cross-section of $attach("Xe", tl: 135)$ is only $sigma_(c, "Xe135") tilde.op 10^(-2) #[--] 10^(-1) thin "b"$ ($10 #[--] 100 thin "mb"$). Because neutron absorption is negligible compared to $beta^-$-decay ($lambda_("Xe135") = 2.107 times 10^(-5) thin "s"^(-1)$, $T_(1/2) = 9.14 thin "h"$), xenon stays near decay equilibrium with negligible reactivity worth ($abs(Delta rho_"Xe") < 5 thin "pcm"$) and zero spatial xenon oscillations.
  - *Thermal Reactors (PWR / BWR / CANDU):* At $0.0253 thin "eV"$, $sigma_(c, "Xe135") approx 2.65 times 10^6 thin "b"$ dominates decay, yielding equilibrium xenon worths of $-2500$ to $-3000 thin "pcm"$ and driving post-shutdown xenon peaking and axial/azimuthal spatial oscillations.
]

For remaining fission products, *Atome* supports two configurable chain fidelities in `NuclearDataBundle`:
1. *Explicit Multi-Nuclide Mode (Production Default):* Tracks $250$--$1400$+ explicit fission products and activation products directly from ENDF-6 decay/yield libraries;
2. *Lumped Pseudo-Fission Product (LFP) Mode (Rapid Prototyping):* Aggregates non-saturating fission products into actinide-specific lumped pseudo-nuclides (`LFP_U235`, `LFP_U238`, `LFP_Pu239`, `LFP_Pu241`) constructed from cumulative yields (MF=8 / MT=459) to preserve macroscopic capture per fission across the ECCO-33 spectrum @rimpault2002.
