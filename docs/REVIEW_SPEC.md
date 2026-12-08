# Atome Documentation Technical Review (`ATOME-SPEC-01`, `ATOME-SPEC-02`, `ROADMAP.md`)

> **Ledger Status:** `Closed` — All 55 specification review findings (`REV-001`–`REV-055`) were resolved and closed in Milestone 0 prior to M1 implementation (restored from `74a5ddb:docs/REVIEW.md`). See [`REVIEW.md`](REVIEW.md) for the M0/M1 codebase review (`CR-*`).

**Review Scope:** Full line-by-line audit of all 20 files under `docs/` (`ATOME-SPEC-01`, `ATOME-SPEC-02`, `ROADMAP.md`, `common/template.typ`, `common/notation.typ`, `references.yml`) and build verification of `export/*.pdf`.  
**Synthesized From:** Four specialist Phase-1 audits (`physics-neutronics`, `physics-th`, `numerics-core`, `api-roadmap-build`).  
**Toolchain Verified:** `typst 0.15.1`, `cargo-creusot 0.14.0-dev` (`nightly-2026-08-03`), `Why3 1.8.2+git`, `Z3 4.15.3`, `Alt-Ergo 2.6.2`, `CVC5 1.3.1`, OxCaml `5.4.0+ox`.

---

## 1. Executive Summary

### High-Level Technical Verdict

- **`ATOME-SPEC-01` ([main_physics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/main_physics.typ), 33 pp.):** Physically sound and mathematically rigorous across core Superphénix 1 baseline parameters, $\times 5$-scaled SPD $\mathrm{SP}_3$/$\mathrm{P}_1$ operators (`P1a`/`P1b`), Marshak boundary conditions, Bateman positivity/conservation (`P2`), Cheng–Todreas wire-wrapped hydraulics, Fink–Leibowitz sodium properties, Carbajo/Lucuta MOX laws, reactivity feedback signs, and validation benchmarks. However, it contains **1 Critical defect** in the SPH fixed-point iteration (`REV-001`, which diverges exponentially on absorbing supercells and contradicts reaction-rate conservation) and **7 Major defects** involving SPH scattering column scaling (`REV-002`), fine-to-broad $\ell \ge 1$ group collapse (`REV-003`), power/decay-heat `f_dep`/`10^6`/$\kappa_g$ definitions (`REV-004`), $^{135}\text{Xe}$ fast capture magnitude (`REV-005`), unprotected $Bu=0$ division by zero in Lucuta $F_D$ (`REV-006`), `Pa` vs `MPa` boiling alarm hazard (`REV-007`), and unsupported carbide/metal fuels in the OECD/NEA benchmark scope (`REV-008`).
- **`ATOME-SPEC-02` ([main_numerics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/main_numerics.typ), 29 pp.):** Solid discrete PDE/ODE core—polyhedral FVM/Marshak elimination (`P3`), discrete transposed adjoint (`P4`), CRAM-14/16 PFD/IPF, Radau IIA PRK, variable-step BDF-2, and conservative enthalpy FVM (`P5a`/`P5b`) are algebraically verified. However, implementation readiness is blocked by **10 Major defects**: omitted cell volume $V_k$ in discrete $V_{\text{mat}}^{-1}$ (`REV-028`), flawed Wielandt inner GS sweeps & unsafe $k_s$ lower bound (`REV-027`), omitted cladding half-cell thermal resistance in TDMA (`REV-029`), non-unboxed OxCaml `private float` representation (`REV-030`), static infinite-dilution `scatter_l{0..3}` and schema gaps in `NuclearDataBundle` v1.0 (`REV-031`, `REV-032`), non-rollbackable `&mut self` TH trait (`REV-033`), Rust API contract gaps (`REV-034`), an $O(h^2,\Delta t^2)$ coupled MMS claim contradicted by upwind/BDF-1 `eq:na-fvm` (`REV-035`), and Creusot `C11`/`C14` obligations that conflict with `f64` rounding and `@alg:pcqm` (`REV-036`).
- **`ROADMAP.md` ([ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md)):** Well-structured milestone plan aligned with the local OxCaml/Creusot/Why3/Typst toolchain, but requires fixes for a broken `zsh` glob and missing `unsat` check in the Z3 CI command (`REV-049`), stale Round 2 / `P1b` text and omitted layout entries (`REV-050`), and minor cross-spec synchronization items (`REV-051`).

### Severity Count Summary

| Document / Area | Critical | Major | Minor | Nit | Total | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ATOME-SPEC-01** (`main_physics.typ` & `sections_physics/*.typ`) | 1 | 7 | 10 | 8 | **26** | Closed |
| **ATOME-SPEC-02** (`main_numerics.typ` & `sections_numerics/*.typ`) | 0 | 10 | 8 | 4 | **22** | Closed |
| **ROADMAP.md** (`docs/ROADMAP.md`) | 0 | 1 | 1 | 1 | **3** | Closed |
| **Common & Bibliography** (`docs/common/*.typ`, `docs/references.yml`) | 0 | 0 | 2 | 2 | **4** | Closed |
| **Total** | **1** | **18** | **21** | **15** | **55** | Closed |

### Top Highest-Priority Blockers

1. **Divergent SPH fixed-point update (`REV-001`) & missing source-group scattering scaling (`REV-002`):** `@eq:sph-definition` multiplies by $\mu_{m,g}^{(k)}$, causing exponential divergence ($\mu \to 0$) instead of conserving reaction rates, while `@eq:sph-transform` omits column scaling $\mu_{m,g'}$ for $\tilde{\Sigma}_{s0,m,g'\to g}$.
2. **Discrete $V_{\text{mat}}^{-1}$ omits cell volume $V_k$ (`REV-028`):** Adding $V_{\text{mat}}^{-1}/\Delta t$ ($\text{cm}^{-1}$) directly to volume-integrated $M^{n+1}$ ($\text{cm}^2$) is dimensionally invalid and breaks PCQM/BDF-2 weighting on non-uniform grids.
3. **Static `scatter_l{0..3}` & `NuclearDataBundle` v1.0 schema omissions (`REV-031`, `REV-032`):** Lack of $(T,\sigma_0)$-dependent scattering/elastic self-shielding corrupts $\Sigma_{r,g}$ and $D_{0,g}$, while missing `lambda_sf_s_inv`/`sf_yields`, `LFP_*` ZAI encoding, lattice escape data, per-group $\kappa_g$, and `macro_tables` $\mathrm{SP}_3$/transient arrays block M1/M4/M6 implementation.
4. **Fresh-fuel $Bu=0$ `NaN` in Lucuta $F_D$ (`REV-006`) & `Pa`/`MPa` boiling alarm mismatch (`REV-007`):** Unprotected division by $B=0$ produces `NaN` on the fresh SPX-1 start-up core, and passing $P$ in `Pa` into `eq:na-psat` (`MPa`) disables single-phase boiling detection.
5. **Wielandt shifted solve GS/shift instability (`REV-027`) & TDMA outer cladding resistance omission (`REV-029`):** 2–3 GS sweeps fail to reduce dominance ratio and $k_s \ge k^{(m)}+0.02$ risks $k_s < k_1$ divergence; omitting $\Delta r_{N_r}/(2 k_{\text{clad}})$ underpredicts cladding/fuel temperatures by $5\text{--}8\text{ K}$.
6. **Non-rollbackable TH trait (`REV-033`), Rust API gaps (`REV-034`), & OxCaml `float#` mismatch (`REV-030`):** `&mut self` in `ThermalHydraulicsModel::step_implicit` corrupts $t_n$ state on PCQM Picard retries and step rejections.

---

## 2. Build, Typography & Bibliography Status

### Typst Build & PDF Freshness

- **Compiler:** `typst 0.15.1` (with vendored/cached `@preview/lovelace:0.3.1`).
- **`docs/main_physics.typ`:** Compiles cleanly with exit code `0`, `0` errors, `0` warnings; `33` pages; `145` citations (`36` unique keys); `214` cross-references (`84` unique targets).
- **`docs/main_numerics.typ`:** Compiles cleanly with exit code `0`, `0` errors, `0` warnings; `29` pages; `44` citations (`23` unique keys); `107` cross-references (`58` unique targets).
- **Cross-Reference Integrity:** Zero broken `@ref`/`@cite` targets and zero duplicate `<label>` definitions across all `.typ` files.
- **Exported PDF Freshness:** Both [main_physics.pdf](file:///Users/ugo/Info_projet_perso/projects/atome/export/main_physics.pdf) (33 pp., `1,033,072` B, Dec 8 00:22:54) and [main_numerics.pdf](file:///Users/ugo/Info_projet_perso/projects/atome/export/main_numerics.pdf) (29 pp., `1,004,299` B, Dec 8 00:09:23) were generated strictly after all `.typ` and `references.yml` edits (latest source modification Dec 8 00:09:22) and are **fresh**.

### `common/template.typ` & `common/notation.typ` Hygiene

- **Fonts & Layout (`template.typ`):** Configured cleanly for `Atkinson Hyperlegible Next`, `STIX Two Text`/`STIX Two Math`, and `JuliaMono` with clean margins, theorem/proof/contract boxes, and consistent numbering. Minor hygiene issue: `note-bar-color` and `note-fill` (`template.typ:7-8`) are defined and unused (`REV-055`).
- **Symbol Overloading & Nomenclature (`notation.typ`):**
  - `Fop` and `Fmat` (`notation.typ:85,87`) both expand to `cal(F)` despite representing distinct continuous ($\text{cm}^{-1}$) and discrete ($\text{cm}^2$) operators (`REV-052`).
  - `g` is overloaded between energy group index (`notation.typ:159`) and gravitational acceleration (`05_thermal_hydraulics.typ:76`) (`REV-024`).
  - `uf` is declared in $\text{m}\cdot\text{s}^{-1}$ (`notation.typ:176`) while `@eq:precursor-balance` uses $\text{cm}$-based coordinates (`REV-010`).
  - `nomenclature-tables()` omits 16+ active specification symbols (`Lop`, `PhiAdj0`, `Sigma_(t 2,g)`, `Sigma_(r,g)`, `f_"dep"`, `d_"wire"`, `N_"pin"`, `zCReff`, `epsilon_z`, `epsilon_r`, `alpha_"ACLP"`, `w_"pad"`, `L_"DL"`, `L_"vessel"`, `tau_"diagrid"`, `tau_"DL"`, `tau_"vessel"`), while 21 defined macros are unused in chapter text (`REV-052`).

### `references.yml` Audit

- **Validity & Coverage:** Valid Hayagriva YAML containing `46` entries; all `46` keys are cited across the two documents (`0` unused keys, `0` missing citation targets).
- **Metadata Defects:**
  - `carbajo2001` (`references.yml:478-494`) lists `date: 2002` instead of **2001** (*J. Nucl. Mater.* 299(3), 181–198), conflicting with inline `(Carbajo et al., 2001)` prose in `05_thermal_hydraulics.typ:50` (`REV-053`).
  - `ORNL/TM-2000/351` (Popov et al., 2000) is cited by report ID and equation/table numbers in `05_thermal_hydraulics.typ:30,34,47,51` and `ROADMAP.md:11,91,184` without a dedicated `popov2000` entry in `references.yml` (`REV-053`).
  - Key-year vs `date` mismatches on `gelbard1960` (`date: 1961`) and `stewart2001` (`date: 2002`) (`REV-054`).

---

## 3. Cross-Document Consistency Matrix

| Topic | Source A | Source B | Discrepancy / Gap | Linked IDs |
| :--- | :--- | :--- | :--- | :--- |
| **Fission Energy $\kappa$ & Capture Gammas** | SPEC-01 (`02_neutronics.typ:102-103`, `03_nuclear_data.typ:16`) | SPEC-02 (`06_api_software.typ:141`) | SPEC-01 defines group-dependent $\kappa_g = \kappa_{\text{prompt},g} + \kappa_{\text{decay},g}$ folding capture gammas into $\kappa_{\text{prompt},g}$ (while Ch. 3 cites ENDF-6 MF=1/MT=458 without $(\kappa\Sigma_f)_g$ condensation); Bundle v1.0 stores nuclide scalars `kappa_prompt_ev`, `kappa_decay_ev`, `kappa_capture_ev`. | `REV-004`, `REV-032` |
| **Power Density `f_dep/f_fuel` & Volume Units** | SPEC-01 Ch. 2 (`02_neutronics.typ:102,107`) | SPEC-01 Ch. 5 (`05_thermal_hydraulics.typ:21`) & `notation.typ` | `f_"dep"(r)` and `f_"fuel"` appear undefined in Ch. 2 `@eq:decay-heat` with pin radius $r$ inside $\vec{r}$-dependent equation; `@eq:power-norm` omits $10^6$ factor present in `@eq:decay-heat`. | `REV-004`, `REV-052` |
| **Elastic Diagonal Closure Formula** | SPEC-02 (`06_api_software.typ:147`) | `ROADMAP.md:120` | Both equate the within-group elastic diagonal $\sigma_{s0,g\to g}$ to $\sigma_t - \sum_{x\neq\text{el}}\sigma_x$, which is *total* elastic $\sigma_{\text{el},g}$ (erroneously folding down-scattering into the diagonal). | `REV-031` |
| **Null-Transient Initial Equilibrium** | SPEC-02 (`03_transients.typ:34,42,73`) | SPEC-02 (`07_verification.typ:27`) | `03_transients.typ` omits $1/k_0$ normalization on $F_p, F_{d,i}, F, S_{d,i}$ (yielding $\rho(0)=1-1/k_0\neq 0$); `07_verification.typ:27` omits equilibrium decay heat ($T_{\text{irr}}\to\infty$) or fixed TH to prevent $H_j(t)$ drift. | `REV-040`, `REV-044` |
| **PCQM Step-Rejection Termination (`C14`)** | SPEC-02 (`07_verification.typ:48`) & `ROADMAP.md:194` | SPEC-02 (`03_transients.typ:65-66`) | `C14` requires rejection-halving termination or min-step error, but `@alg:pcqm` `repeat ... until` loop has no $\Delta t_{\text{shape}} \le \Delta t_{\min}$ exit branch. | `REV-036` |
| **Coupled Multiphysics MMS Order** | SPEC-02 (`07_verification.typ:15`) & `ROADMAP.md:198` | SPEC-02 (`05_th_coupling.typ:31-32`) | MMS claims $O(h^2,\Delta t^2)$ coupled convergence with BDF-2 + centered conduction, but `@eq:na-fvm` only specifies 1st-order upwind advection and Backward Euler stepping. | `REV-035` |
| **Creusot `C6`/`C11` vs Zero-`#[trusted]` Claim** | `ROADMAP.md:209` | SPEC-02 (`07_verification.typ:44,47`) | `ROADMAP.md:209` asserts zero `#[trusted]`/`admit` holes in `atome-kernel`, conflicting with `C6` (`Real` ghost bridge) and `C11` (`f64` TDMA pivot inequalities). | `REV-036` |
| **Adjoint & Biorthogonality Tolerances** | SPEC-02 (`07_verification.typ:26`) | `ROADMAP.md:153` | `07_verification.typ` omits a numeric tolerance for biorthogonality and lists $\lvert \Delta k_{\text{eff}} \rvert < 10^{-7}$; `ROADMAP.md` specifies $< 10^{-10}$ biorthogonality and $< 10^{-12}$ (verification) $k_{\text{eff}}$. | `REV-044` |
| **Cross-Section Evaluation Traceability** | SPEC-01 Ch. 3 & `07_verification.typ:86` | SPEC-02 (`01`–`05` chapters) | Traceability row 6 references SPEC-01 Sec. 3.3–3.5 and Bundle datasets, but has no SPEC-02 section/equation because SPEC-02 omits the $\sigma_0$/$\sqrt{T}$/$\ln\sigma_0$ algorithm. | `REV-044` |
| **OECD/NEA SFR Benchmark Fuel Scope** | SPEC-01 (`07_validation.typ:43`) | SPEC-01 (`05_thermal_hydraulics.typ:29-70`) | `@tab:benchmarks` lists carbide and metal SFR cores, whereas Ch. 5 only provides oxide MOX/$\mathrm{UO}_2$, gas-gap, and Type 316 cladding laws. | `REV-008` |
| **Precursor Drift Velocity $\vec{u}_f$ Units** | `common/notation.typ:176` | SPEC-01 (`02_neutronics.typ:88`) | `notation.typ` declares $\vec{u}_f$ in $\text{m}\cdot\text{s}^{-1}$, whereas `@eq:precursor-balance` uses $\text{cm}$-based $\nabla$, $C_i$ ($\text{cm}^{-3}$), and $\phi_{0,g}$ ($\text{cm}^{-2}\text{s}^{-1}$). | `REV-010` |
| **Transverse Buckling $B_z^2$ & $H$ Units** | SPEC-01 (`01_architecture.typ:24,57`) | SPEC-02 (`01_discretization.typ:16`) | `01_architecture.typ:57` implies adding $D_0 B_z^2$ to $\Sigma_{t,g}$ / $\Sigma_{r,g}$ globally and mixes $H=1.00\text{ m}$ (`@tab:spx-core`) with $\text{cm}^{-2}$ $B_z^2$; `01_discretization.typ` properly adds it only to diagonal $(1,1)/(2,2)$ blocks. | `REV-009` |
| **SPX Geometry & Blanket Pin Mapping** | SPEC-01 (`01_architecture.typ:24-28`) | SPEC-01 (`05_thermal_hydraulics.typ:10,73,81`) | `@tab:spx-core` omits radial blanket $N_{\text{pin}}$ (`91`), $d_{\text{wire}}$, and wire lead $H_w$; Ch. 5 omits $A_c$ formula, diluent/reflector channel mapping, and axial-blanket solid $\mathrm{UO}_2$ switch. | `REV-014` |
| **Depletion Channels & Bundle Representation** | SPEC-01 (`04_depletion.typ:14-15,58`) | SPEC-02 (`06_api_software.typ:120-144`) | `04_depletion.typ` defines spontaneous fission ($y^{\text{SF}},\lambda_{\text{SF}}$) and `LFP_*` nuclides; Bundle v1.0 omits `lambda_sf_s_inv`, `sf_yields`, and any `ZAI` encoding for `LFP_*`. | `REV-032` |
| **`Fop` vs `Fmat` Typography** | `common/notation.typ:85,87` | SPEC-01 & SPEC-02 | Continuous `Fop` ($\text{cm}^{-1}$) and discrete `Fmat` ($\text{cm}^2$) render identically as `cal(F)`. | `REV-052` |
| **`carbajo2001` Year & `ORNL/TM-2000/351`** | `05_thermal_hydraulics.typ:30,34,47,50-51` & `ROADMAP.md:11,91,184` | `references.yml:478-494` | Inline text cites `(Carbajo et al., 2001)` and `ORNL/TM-2000/351`; `references.yml` has `date: 2002` on `carbajo2001` and no `popov2000` entry. | `REV-053` |
| **`P1b` Description** | `ROADMAP.md:12` | `ROADMAP.md:94` & `02_neutronics.typ:119` | `ROADMAP.md:12` calls `P1b` "Core SPD", whereas `ROADMAP.md:94` and `02_neutronics.typ:119` define `P1b` as the Exact Perturbation Formula. | `REV-050` |

---

## 4. Detailed Findings

### 4.1 ATOME-SPEC-01 (`docs/main_physics.typ`, `docs/sections_physics/*.typ`)

#### Critical

##### REV-001 — Divergent SPH fixed-point update contradicts reaction-rate conservation & multi-group normalization
- **Severity:** Critical
- **Status:** Closed
- **Location:** [03_nuclear_data.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/03_nuclear_data.typ#L50-L52) (`@eq:sph-definition`)
- **Verbatim Quote:**
  ```typst
  $ mu_(m,g)^((k+1)) = (overline(phi)_(0,m,g)^"ref") / (overline(phi)_(0,m,g)^("hom",(k))) thin mu_(m,g)^((k)), quad sum_m V_m thin overline(phi)_(0,m,g)^"hom" = sum_m V_m thin overline(phi)_(0,m,g)^"ref", $
  guaranteeing $tilde(Sigma)_(x,m,g) thin overline(phi)_(0,m,g)^"hom" = Sigma_(x,m,g)^"hom" thin overline(phi)_(0,m,g)^"ref"$ for every macro-region $m$ and group $g$.
  ```
- **Technical Analysis:**
  1. Including `mu_(m,g)^((k))` on the RHS is algebraically wrong. At any fixed point $\mu^{(k+1)} = \mu^{(k)}$, it forces $\bar{\phi}_{0,m,g}^{\text{hom}} = \bar{\phi}_{0,m,g}^{\text{ref}}$, which yields $\tilde{\Sigma}_{x,m,g}\bar{\phi}_{0,m,g}^{\text{hom}} = \mu_{m,g}\Sigma_{x,m,g}^{\text{hom}}\bar{\phi}_{0,m,g}^{\text{ref}} \neq \Sigma_{x,m,g}^{\text{hom}}\bar{\phi}_{0,m,g}^{\text{ref}}$ whenever $\mu_{m,g} \neq 1$, directly contradicting line 52. Worse, in an archival pre-M0 2-region absorbing supercell check (note: zero `.py` files exist anywhere in the codebase, per the repo's zero-Python policy), lowering $\mu_1 < 1$ reduces $\tilde{\Sigma}_{a,1}$, keeping $\bar{\phi}_1^{\text{ref}}/\bar{\phi}_1^{\text{hom}} < 1$ so the extra $\mu^{(k)}$ factor drives $\mu_1 \to 0$ exponentially, whereas $\mu_{m,g}^{(k+1)} = \bar{\phi}_{0,m,g}^{\text{ref}} / \bar{\phi}_{0,m,g}^{\text{hom},(k)}$ converges in 4–6 iterations to exact reaction-rate and $k_{\text{eff}}$ equivalence.
  2. In a multi-group eigenvalue supercell, the global eigenvector has only 1 scalar normalization degree of freedom across all groups, not $G$ independent per-group flux sums $\sum_m V_m \bar{\phi}_{0,m,g}^{\text{hom}} = \sum_m V_m \bar{\phi}_{0,m,g}^{\text{ref}}$. Multi-group SPH requires global normalization paired with Selengut normalization $\sum_m V_m \mu_{m,g}\bar{\phi}_{0,m,g}^{\text{hom}} = \sum_m V_m \bar{\phi}_{0,m,g}^{\text{ref}}$ (or anchoring $\mu_{\text{ref},g} = 1$).
- **Concrete Fix:** Remove `thin mu_(m,g)^((k))` from `@eq:sph-definition` so $\mu_{m,g}^{(k+1)} = \bar{\phi}_{0,m,g}^{\text{ref}} / \bar{\phi}_{0,m,g}^{\text{hom},(k)}$, and specify Selengut/global normalization for multi-group eigenvalue supercells.

---

#### Major

##### REV-002 — Missing source-group SPH scattering index (`mu_(m,g')`) and depletion/reaction-rate caveat in SPH regions
- **Severity:** Major
- **Status:** Closed
- **Location:** [03_nuclear_data.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/03_nuclear_data.typ#L49-L50) (`@eq:sph-transform`)
- **Verbatim Quote:**
  ```typst
  $ tilde(Sigma)_(x,m,g) = mu_(m,g) thin Sigma_(x,m,g)^"hom", quad tilde(D)_(0,m,g) = mu_(m,g) thin D_(0,m,g)^"hom", quad tilde(D)_(2,m,g) = mu_(m,g) thin D_(2,m,g)^"hom", $
  ```
- **Technical Analysis:** In the multi-group balance (`@eq:sp3-source`), the scattering source into group $g$ is $\sum_{g'} \tilde{\Sigma}_{s0,m,g'\to g}\phi_{0,g'}^{\text{hom}}$, which multiplies the *originating* group flux $\phi_{0,g'}^{\text{hom}} = \phi_{0,g'}^{\text{ref}}/\mu_{m,g'}$. Preserving the group-to-group transfer rate requires column scaling by the source group $\mu_{m,g'}$ ($\tilde{\Sigma}_{s0,m,g'\to g} = \mu_{m,g'}\Sigma_{s0,m,g'\to g}^{\text{hom}}$), not row scaling by $\mu_{m,g}$. Furthermore, inside SPH-corrected absorber zones ($\mu_{m,g}\neq 1$), depletion/reaction-rate evaluation in Chapter 4 (e.g., $^{10}\text{B}$ absorber burnup) must use the reconstructed physical flux $\mu_{m,g}\phi_{0,m,g}^{\text{hom}}$ rather than raw $\phi_{0,m,g}^{\text{hom}}$.
- **Concrete Fix:** Add $\tilde{\Sigma}_{s0,m,g'\to g} = \mu_{m,g'}\Sigma_{s0,m,g'\to g}^{\text{hom}}$ explicitly to `@eq:sph-transform` and note that physical reaction/depletion rates in SPH zones multiply $\phi_{0,m,g}^{\text{hom}}$ by $\mu_{m,g}$.

##### REV-003 — Fine-to-broad group condensation (`@eq:group-collapse`) has $0/0$ singularity for $\ell \ge 1$ and inconsistent-$P_1$ leakage
- **Severity:** Major
- **Status:** Closed
- **Location:** [03_nuclear_data.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/03_nuclear_data.typ#L28-L29) (`@eq:group-collapse`)
- **Verbatim Quote:**
  ```typst
  $ sigma_(x,k,g) = (sum_(h in g) sigma_(x,k,h) thin phi_(0,h)^"ref") / (sum_(h in g) phi_(0,h)^"ref"), quad Sigmas(ell, g', g) = (sum_(h' in g') sum_(h in g) Sigmas(ell, h', h) thin phi_(ell, h')^"ref") / (sum_(h' in g') phi_(ell, h')^"ref"). $
  ```
- **Technical Analysis:**
  1. In 0D/infinite-medium fine-group spectra (ECCO-1968 or NJOY weighting fluxes), $\phi_{\ell,h'}^{\text{ref}} \equiv 0$ for all $\ell \ge 1$, causing immediate $0/0$ division; even in spatial transport spectra, $\phi_{1,h'}, \phi_{2,h'}, \phi_{3,h'}$ are signed moments that can integrate to zero or change sign across $h' \in g'$.
  2. Collapsing $\Sigma_{t,g}$ with $\phi_0^{\text{ref}}$ while collapsing $\Sigma_{s1,g'\to g}$ with $\phi_1^{\text{ref}}$ and forming $\Sigma_{\text{tr},g} = \Sigma_{t,g} - \sum_{g'}\Sigma_{s1,g\to g'}$ (`02_neutronics.typ:46`) mixes two incompatible weighting spectra (inconsistent-$P_1$ approximation) and fails to preserve $D_{0,g}$.
- **Concrete Fix:** Collapse $D_{0,g}$ (or $\Sigma_{\text{tr},g}$) directly using $B_1$/$P_1$ critical-buckling current weighting $J_h^{\text{ref}}$ (or $\phi_0^{\text{ref}}$-weighted $D_{0,h}$), and use $\phi_0^{\text{ref}}$ weighting for $\ell \ge 2$ scattering (or collapse $\Sigma_{t,g}^{(1)}$ with $J_h^{\text{ref}}$ when applying out-scatter subtraction).

##### REV-004 — Undefined `f_"dep"(r) / f_"fuel"`, coordinate/`10^6` unit mismatch in `@eq:power-norm` & `@eq:decay-heat`, and missing $(\kappa\Sigma_f)_g$ condensation
- **Severity:** Major
- **Status:** Closed
- **Location:** [02_neutronics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/02_neutronics.typ#L102-L108) (`@eq:power-norm`, `@eq:decay-heat`) and [03_nuclear_data.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/03_nuclear_data.typ#L16), [L25-L26](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/03_nuclear_data.typ#L25-L26)
- **Verbatim Quote:**
  ```typst
  $ P_"th" = integral_Omega sum_(g=1)^G kappa_g Sigmafg(g) (rvec) phi0g(g)(rvec) thin dd(V), quad kappa_g = kappa_("prompt",g) + kappa_("decay",g), $
  ...
  $ qtriple (rvec, t) &= 10^6 thin f_"dep" (r) / f_"fuel" [ sum_(g=1)^G kappa_("prompt",g) Sigmafg(g) phi0g(g) + sum_(j=1)^J lambda_(H,j) H_j (rvec, t) ], $
  ```
- **Technical Analysis:**
  1. Neither `f_"dep"(r)` nor `f_"fuel"` is defined in Chapter 2 (`f_"dep"` is absent from `notation.typ` and defined only in Chapter 5, `05_thermal_hydraulics.typ:21`), and $r$ is the pin-local pellet radius $r \in [R_{\text{in}}, R_{\text{fo}}]$ rather than core coordinate $\vec{r}$. With `f_dep/f_fuel`, `q'''` is the pellet-local power density (`Eq. 5.3`), so its steady-state limit ($T_{\text{irr}}\to\infty, \partial_t H_j = 0$) does not equal `@eq:power-norm` unless integrated over fuel volume $V_{\text{fuel}} = f_{\text{fuel}} V_{\text{cell}}$.
  2. `@eq:decay-heat` includes $10^6\text{ cm}^3/\text{m}^3$ for $\text{W/m}^3$, whereas `@eq:power-norm` omits $10^6$ without stating whether $dV$ is in $\text{cm}^3$ or $\text{m}^3$.
  3. `@eq:power-norm` and `@eq:decay-heat` index $\kappa_g$ only by group $g$, whereas `NuclearDataBundle` (`06_api_software.typ:141`) stores nuclide-wise `kappa_prompt_ev`, `kappa_decay_ev`, `kappa_capture_ev`, and Chapter 3 lacks a $(\kappa\Sigma_f)_g$ isotopic condensation equation. Additionally, `02_neutronics.typ:103` folds capture gammas into $\kappa_{\text{prompt},g}$, whereas `03_nuclear_data.typ:16` attributes the prompt/decay split purely to ENDF-6 MF=1/MT=458 (which excludes radiative capture gammas).
- **Concrete Fix:** Specify $dV$ in $\text{cm}^3$ (or include $10^6$ with $dV$ in $\text{m}^3$) in `@eq:power-norm`; write homogenized core power density $q'''_{\text{core}}(\vec{r}, t)$ without `f_dep(r)/f_fuel` in `@eq:decay-heat` (keeping pin-pellet mapping in Chapter 5); add isotopic condensation for $(\kappa_{\text{prompt}}\Sigma_f)_g$ and $(\kappa_{\text{decay}}\Sigma_f)_g$ in Chapter 3, and clarify capture-gamma accounting consistently with `NuclearDataBundle` (`REV-032`).

##### REV-005 — $^{135}\text{Xe}$ fast-spectrum capture cross-section overstated by 2–4 orders of magnitude
- **Severity:** Major
- **Status:** Closed
- **Location:** [04_depletion.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/04_depletion.typ#L52)
- **Verbatim Quote:**
  ```typst
  With mean neutron energy $overline(E) approx 150 #[--] 200 thin "keV"$, the effective one-group capture cross-section of $attach("Xe", tl: 135)$ is only $sigma_(c, "Xe135") tilde.op 10^1 #[--] 10^2 thin "b"$. ... with negligible reactivity worth ($abs(Delta rho_"Xe") < 5 thin "pcm"$)
  ```
- **Technical Analysis:** In a fast-reactor spectrum ($\bar{E} \approx 150\text{--}200\text{ keV}$), $^{135}\text{Xe}$ ($N=81$) has a spectrum-averaged $(n,\gamma)$ cross-section of tens of millibarns ($\sim 10^{-2}\text{--}10^{-1}\text{ b}$, i.e., $10^1\text{--}10^2\text{ mb}$), not $10\text{--}100\text{ b}$. At SPX core-average flux $\phi \approx 2.0\times 10^{15}\text{ cm}^{-2}\text{s}^{-1}$, $\sigma_c = 100\text{ b}$ yields $|\Delta\rho_{\text{Xe}}| \approx 21\text{ pcm}$ core-averaged ($\sim 40\text{--}50\text{ pcm}$ peak), contradicting `$abs(Delta rho_"Xe") < 5 thin "pcm"$`, whereas $0.01\text{--}0.1\text{ b}$ gives $0.002\text{--}0.02\text{ pcm} \ll 5\text{ pcm}$.
- **Concrete Fix:** Change `$10^1 #[--] 10^2 thin "b"$` to `$10^(-2) #[--] 10^(-1) thin "b"$` (`$10 #[--] 100 thin "mb"$`).

##### REV-006 — Unprotected division-by-zero / `NaN` in Lucuta $F_D(B,T)$ for fresh fuel ($Bu=0$)
- **Severity:** Major
- **Status:** Closed
- **Location:** [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L37-L40) (`@eq:lucuta-factors`)
- **Verbatim Quote:**
  ```typst
  $ F_D (B, T) &= omega arctan(1 / omega), quad omega = 1.09 / B^(3.265) + 0.0643 (T / B)^(1/2), ... F_R (T) &= 1 - 0.2 / (1 + exp((T - 900) / 80)) quad ("enabled for " Bu > 0; thick F_R equiv 1 " at " Bu = 0). $
  ```
- **Technical Analysis:** The `Bu = 0` guard is attached only to $F_R(T)$, not to $F_D(B,T)$. On the fresh Superphénix start-up core ($Bu=0 \implies B=0$), both $1.09/B^{3.265}$ and $(T/B)^{1/2}$ divide by zero ($\omega = +\infty$), evaluating in IEEE-754 to `inf * atan(1/inf) = inf * 0.0 = NaN` (and for $0 < B \lesssim 10^{-95}\text{ at.}\%$, `1.09/B^3.265` overflows `f64` to `inf` with the same `NaN`).
- **Concrete Fix:** Explicitly specify $F_D \equiv 1$ at $Bu = 0$, and for $0 < B \ll 1$ (e.g., $\omega > 10^8$) use the asymptotic limit $F_D = 1 - 1/(3\omega^2)$ (or $F_D = 1$).

##### REV-007 — Pressure unit mismatch hazard in Sodium Boiling Alarm (`Pa` vs `MPa`)
- **Severity:** Major
- **Status:** Closed
- **Location:** [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L132), [L144](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L144) (`@eq:na-psat` & Boiling Alarm Criterion)
- **Verbatim Quote:**
  ```typst
  $ ln P_"sat" (T) &= 11.9463 - 12633.73 / T - 0.4672 ln T quad [P_"sat" "in MPa"]. $
  ... the solver evaluates $Tsat (P(z, t))$ by inverting @eq:na-psat at the local hydrostatic + friction pressure $P(z, t)$ from @eq:na-momentum
  ```
- **Technical Analysis:** `@eq:na-momentum` and `notation.typ` define $P(z,t)$ in $\text{Pa}$ ($\sim 10^5\text{ Pa}$), whereas `@eq:na-psat` expects $P_{\text{sat}}$ in $\text{MPa}$ ($\sim 0.1\text{ MPa}$). Passing $P$ in $\text{Pa}$ directly into `@eq:na-psat` yields $\ln(101325) = +11.526$ instead of $\ln(0.101325) = -2.289$, yielding no physical boiling root or silently disabling the boiling alarm.
- **Concrete Fix:** Explicitly state `P_"MPa"(z,t) = 10^(-6) P(z,t)` (with $P$ in $\text{Pa}$) in the boiling alarm criterion on line 144.

##### REV-008 — OECD/NEA SFR Benchmark claims carbide and metal cores unsupported by SPEC-01 TH material laws
- **Severity:** Major
- **Status:** Closed
- **Location:** [07_validation.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/07_validation.typ#L43) (`@tab:benchmarks`)
- **Verbatim Quote:**
  ```typst
  [*OECD/NEA SFR Core Benchmark* @nea2016_sfr], [Large $3600 thin "MW"_"th"$ (oxide, carbide) & Medium $1000 thin "MW"_"th"$ (oxide, metal) SFR cores, ECCO-33 cross-sections, cycle burnup]
  ```
- **Technical Analysis:** `05_thermal_hydraulics.typ` defines fuel/clad/gap laws exclusively for MOX/$\mathrm{UO}_2$ oxide pellets (`eq:kmox-100`–`eq:cppuo2`), Ross–Stoute gas gaps (`eq:ross-stoute`), and Type 316 steel cladding (`eq:kclad`). It lacks thermal conductivity, heat capacity, swelling, and liquid-Na bond models for `(U,Pu)C` carbide and `U-Pu-Zr` metal fuels (and HT9/ODS cladding), so coupled TH validation of carbide/metal cores cannot be performed in v1.
- **Concrete Fix:** Clarify in `@tab:benchmarks` that v1 covers carbide and metal OECD/NEA SFR cores in *isothermal neutronics/burnup* mode (fixed benchmark temperatures), restricting coupled TH validation to oxide cores until carbide/metal laws are added.

---

#### Minor

##### REV-009 — Ambiguous phrasing of 2D-Hex transverse buckling $B_z^2$ addition & $H$ units
- **Severity:** Minor
- **Status:** Closed
- **Location:** [01_architecture.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/01_architecture.typ#L57)
- **Verbatim Quote:**
  ```typst
  In the planar PDEs, $BzSq$ augments the group-$g$ total/removal operator by adding $+ D0g(g) BzSq$ to the $phi0hatg(g)$ removal cross-section (and $+ 5 D2g(g) BzSq$ to the $phi2g(g)$ removal cross-section in the $times 5$-scaled #SP3 form).
  ```
- **Technical Analysis:** Adding $+D_{0,g}B_z^2$ to $\Sigma_{t,g}$ or $\Sigma_{r,g}$ globally would erroneously alter the $-2\Sigma_{t,g}$ off-diagonal and $+4\Sigma_{t,g}$ blocks in `@eq:sp3-operators` (and adding $+5D_{2,g}B_z^2$ to $\Sigma_{t2,g}$ would alter $D_{2,g}$); it must augment strictly the $(1,1)$ and $(2,2)$ diagonal blocks of $(\mathcal{L}\Phi)_g$ (as `01_discretization.typ:16` does). Also, $H$ in $B_z^2 = (\pi/(H+2\delta_{\text{ext}}))^2$ must be in $\text{cm}$ ($100\text{ cm}$), whereas `@tab:spx-core` gives $H = 1.00\text{ m}$.
- **Concrete Fix:** Clarify that $+D_{0,g}B_z^2$ and $+5D_{2,g}B_z^2$ augment strictly the $(1,1)$ and $(2,2)$ diagonal entries of $(\mathcal{L}\Phi)_g$, with $H$ in $\text{cm}$.

##### REV-010 — Precursor drift velocity $\vec{u}_f$ unit mismatch in `@eq:precursor-balance`
- **Severity:** Minor
- **Status:** Closed
- **Location:** [02_neutronics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/02_neutronics.typ#L88) and [notation.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/common/notation.typ#L176)
- **Verbatim Quote:**
  ```typst
  pdv(C_i (rvec, t), t) + underbrace(divg (uf C_i), 0 "for solid fuel;" \ "active for MSR") = beta_i sum_(g'=1)^G nuSigmafg(g') phi_(0,g')(rvec, t) - lambda_i C_i (rvec, t)
  ```
- **Technical Analysis:** All spatial/flux quantities in `@eq:precursor-balance` use $\text{cm}$ ($C_i$ in $\text{cm}^{-3}$, $\nabla$ in $\text{cm}^{-1}$), whereas `notation.typ:176` defines $\vec{u}_f$ in $\text{m}\cdot\text{s}^{-1}$ (a $10^2$ discrepancy for MSR extensions).
- **Concrete Fix:** Specify $\vec{u}_f$ in $\text{cm}\cdot\text{s}^{-1}$ (or include $10^2$) in `@eq:precursor-balance` and `notation.typ:176`.

##### REV-011 — Steady-state $1/k_{\text{eff}}$ scaling, adjoint BCs, and inner-product hat notation in Chapter 2
- **Severity:** Minor
- **Status:** Closed
- **Location:** [02_neutronics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/02_neutronics.typ#L95), [L112](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/02_neutronics.typ#L112)
- **Verbatim Quote:**
  ```typst
  At steady state ($pdv(, t) = 0$, $Q_("ext",g) = 0$, and $uf = arrow(0)$ so $lambda_i C_i = beta_i sum_(g') nuSigmafg(g') phi_(0,g')$), substituting ... casts the criticality problem into the generalized eigenvalue problem for the multiplication factor $keff$:
  ...
  satisfying the Lagrange inner-product identity $inner(PhiAdj, Lop Phi) = inner(Lop^dagger PhiAdj, Phi)$ with $inner(u, v) := integral_Omega sum_(g=1)^G (u_(0,g) v_(0,g) + u_(2,g) v_(2,g)) thin dd(V)$.
  ```
- **Technical Analysis:** (a) Setting $\partial_t = 0$ alone gives $k_{\text{eff}} = 1$; obtaining `@eq:keff-forward` requires explicitly introducing static fission scaling $\nu \mapsto \nu/k_{\text{eff}}$ (so $\lambda_i C_i = \frac{1}{k_{\text{eff}}}\beta_i \sum_{g'}\nu\Sigma_{f,g'}\phi_{0,g'}$). (b) Self-adjointness of the spatial/Marshak boundary integral requires stating that $\Phi^\dagger$ satisfies the same Marshak BCs (`@eq:marshak-bc`) on $\partial\Omega$ and continuity on $\Gamma_{\text{int}}$. (c) `u_(0,g) v_(0,g)` omits the hat indicating composite moment $\hat{\phi}_{0,g}$.
- **Concrete Fix:** State $\nu \mapsto \nu/k_{\text{eff}}$ on line 95, state adjoint Marshak/interface BCs on line 112, and clarify $u_{0,g}, v_{0,g}$ denote the composite $\hat{\phi}_{0,g}$ block entries.

##### REV-012 — ANS-5.1 combined $J=23$ MOX table assumption
- **Severity:** Minor
- **Status:** Closed
- **Location:** [02_neutronics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/02_neutronics.typ#L105)
- **Verbatim Quote:**
  ```typst
  (formally standardized for LWRs and weighted across the U-235, U-238, Pu-239, and Pu-241 datasets by core-averaged MOX fission fractions into a single bundle table), tracking $J$ decay-heat precursor groups $H_j (rvec, t)$ in $"J/cm"^3$ ($j = 1, dots, J$, $J = 23$, normalized so $sum_(j=1)^J alpha_(H,j) = 1$).
  ```
- **Technical Analysis:** ANSI/ANS-5.1-2014 assigns distinct decay constants $\lambda_{i,j}$ to each actinide ($^{235}\text{U}, {}^{238}\text{U}, {}^{239}\text{Pu}, {}^{241}\text{Pu}$), so combining them into one $J=23$ table requires refitting a common 23-exponential basis (rather than linear averaging of $\alpha_{i,j}$) and converting ANS-5.1 power-impulse coefficients $\alpha_j^{\text{ANS}}$ via $\alpha_{H,j} = (\alpha_j^{\text{ANS}} / \lambda_{H,j}) / \sum_m (\alpha_m^{\text{ANS}} / \lambda_{H,m})$.
- **Concrete Fix:** State explicitly that the $J=23$ bundle table is a common-exponent fit to the fission-weighted ANS-5.1 curve with energy-yield normalization.

##### REV-013 — Missing $8.64\times 10^{10}$ unit conversion in `@eq:burnup` and omitted $(n,n')$ isomeric channel in `@eq:bateman-entries`
- **Severity:** Minor
- **Status:** Closed
- **Location:** [04_depletion.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/04_depletion.typ#L14-L15), [L38](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/04_depletion.typ#L38)
- **Verbatim Quote:**
  ```typst
  $ A_(k j) &= b_(j -> k) thin lambda_j + y_(j -> k)^"SF" thin lambda_("SF",j) + 10^(-24) sum_(g=1)^G [ sigma_((n,gamma), j -> k, g) + sigma_((n,2n), j -> k, g) + sigma_((n,p), j -> k, g) \ & quad + sigma_((n,alpha), j -> k, g) + y_(j -> k, g) thin sigma_(f,j,g) ] thin phi0g(g) quad (k != j). $
  ...
  $ Bu(t) = 1 / m_("HM", 0) integral_0^t P_"th" (t') thin dd(t') quad ["GWd/tHM"], $
  ```
- **Technical Analysis:** Under locked SI units ($P_{\text{th}}$ in $\text{W}$, $t'$ in $\text{s}$, $m_{\text{HM},0}$ in $\text{kg}$), `@eq:burnup` yields $\text{J/kgHM}$ unless divided by $8.64\times 10^{10}\text{ J/kgHM}$ per $\text{GWd/tHM}$. In `@eq:bateman-entries`, isomeric inelastic excitation/de-excitation $(n,n')$ (e.g., $^{242\text{m}}\text{Am} \leftrightarrow {}^{242\text{g}}\text{Am}$) and $(n,3n)$ are omitted from the off-diagonal bracket even though line 19 ends `sigma_dest` with `+ ...`.
- **Concrete Fix:** Add $(8.64\times 10^{10})^{-1}$ to `@eq:burnup` (or state non-SI GW/d/tHM units explicitly) and include `+ sigma_((n,n'), j->k, g) + ...` in `@eq:bateman-entries`.

##### REV-014 — Incomplete subassembly TH geometry & zone mapping (radial/axial blankets, diluents, reflectors, $H_w$, $A_c$)
- **Severity:** Minor
- **Status:** Closed
- **Location:** [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L10), [L73](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L73), [L81](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L81) (cross-ref [01_architecture.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/01_architecture.typ#L24-L28))
- **Verbatim Quote:**
  ```typst
  blanket assemblies use their geometric parameters from @tab:spx-core ... For subassembly channel c with coolant flow area A_c...
  ```
- **Technical Analysis:** `@tab:spx-core` omits radial blanket $N_{\text{pin}}$ ($91$ in SPX), $d_{\text{wire}}$, and wire lead $H_w$ (for both fissile and blanket bundles); `05_thermal_hydraulics.typ` omits the explicit formula for $A_c$, omits channel mapping for the $18$ diluents and $294$ steel reflectors, does not call out the axial blanket geometry/material switch ($R_{\text{in}}=0$, $7.07\text{ mm}$ OD solid $\mathrm{UO}_2$ vs $7.14\text{ mm}$ OD annular MOX), and applies Carbajo MOX $k(T,0)$ ($\sim 8\%$ below pure $\mathrm{UO}_2$ at $800\text{ K}$) without noting blanket $\mathrm{UO}_2$.
- **Concrete Fix:** Add the explicit $A_c$ formula, document diluent/reflector bypass mapping and axial-zone $R_{\text{in}}(z), R_{\text{fo}}(z)$ switching, and record $N_{\text{pin,RB}}$ and $H_w$ in `@tab:spx-core`.

##### REV-015 — Missing MOX solidus/melting temperature correlation & fuel/clad melt limit
- **Severity:** Minor
- **Status:** Closed
- **Location:** [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L52), [L68](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L68), [L144](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L144)
- **Verbatim Quote:**
  ```typst
  Valid for T in [298.15, 2701] K ("PuO"_2 solidus limit; 3120 K for pure "UO"_2).
  ```
- **Technical Analysis:** Unlike the sodium boiling alarm (L144), no MOX melting/solidus temperature correlation $T_{\text{melt}}(y,x,Bu)$ (e.g., Carbajo et al. 2001) or fuel/clad melting check is defined, despite Part II unprotected transients monitoring peak fuel/clad temperatures.
- **Concrete Fix:** Add a MOX solidus correlation $T_{\text{melt}}(y,x,Bu)$ in `sec:phys-pin` and define fuel/clad melting margin checks alongside the sodium boiling alarm.

##### REV-016 — Under-specified Ross–Stoute gap closure inputs and planar vs cylindrical view factor in $h_r$
- **Severity:** Minor
- **Status:** Closed
- **Location:** [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L58-L63) (`@eq:ross-stoute`)
- **Verbatim Quote:**
  ```typst
  h_f = k_"gas" / (c(R_1 + R_2) + g_1 + g_2 + delta_"gap"), quad h_s = C_s k_m / delta_"asp" (P_c / H_"clad")
  ```
- **Technical Analysis:** `@eq:ross-stoute` omits formulas/values/units for $C_s$, $\delta_{\text{asp}}$ (in Ross & Stoute 1962, $h_s = k_m P_c / (a_0 R^{1/2} H)$ uses $R^{1/2}$ with $a_0$ in $\mathrm{m}^{1/2}$ rather than length $\delta_{\text{asp}}$), $k_m$, $H_{\text{clad}}$, $g_1+g_2$, $\epsilon_f, \epsilon_c$, and how $\delta_{\text{gap}}(T,Bu)$ and $P_c$ are computed without a pellet–clad mechanical model in v1. Also `h_r` uses the planar factor $(1/\epsilon_f + 1/\epsilon_c - 1)$ instead of concentric cylindrical $1/\epsilon_f + (R_{\text{fo}}/R_{\text{ci}})(1/\epsilon_c - 1)$.
- **Concrete Fix:** Specify default correlations/values for these parameters (with $P_c=0$ in open-gap v1 mode) and cylindrical view factor in `h_r`, or state explicitly that v1 SPX runs use the configurable/burnup-tabulated $h_{\text{gap}}$ mode.

##### REV-017 — Notational typo `V_cell` vs `V_(cell,0)` in `@eq:radial-mass-cons` and combined axial+radial dilution
- **Severity:** Minor
- **Status:** Closed
- **Location:** [06_feedbacks.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/06_feedbacks.typ#L41), [L49](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/06_feedbacks.typ#L49) (`@eq:axial-mass-cons`, `@eq:radial-mass-cons`)
- **Verbatim Quote:**
  ```typst
  V_"Na,cell" = V_"cell" (1 + epsilon_r)^2 - V_("solid",0) => N_"Na"^"hom" = N_"Na"^"local" thin (1 - (1 - f_("Na",0)) / (1 + epsilon_r)^2).
  ```
- **Technical Analysis:** `V_"cell"` should be `V_("cell",0)` (unexpanded reference volume, matching `V_("solid",0)` and `f_("Na",0)`), since $V_{\text{cell}}(t) = V_{\text{cell},0}(1+\epsilon_r)^2$. Also, when both `@eq:axial-mass-cons` and `@eq:radial-mass-cons` are active simultaneously, fuel number densities dilute by $(1+\epsilon_z)(1+\epsilon_r)^2$ (and $f_{\text{fuel}}$ in `@eq:volumetric-power` scales identically).
- **Concrete Fix:** Change `V_"cell"` to `V_("cell",0)` in `@eq:radial-mass-cons` and state the combined $[(1+\epsilon_z)(1+\epsilon_r)^2]^{-1}$ factor for fuel nuclide densities and $f_{\text{fuel}}$.

##### REV-018 — Undefined $\overline{T}_{\text{out}}(t)$, missing ACLP lag, omitted thermal bowing, and CTE integration in `06_feedbacks.typ`
- **Severity:** Minor
- **Status:** Closed
- **Location:** [06_feedbacks.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/06_feedbacks.typ#L31), [L46-L57](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/06_feedbacks.typ#L46-L57) (`@eq:radial-strain`, `@eq:crdl-shift`)
- **Verbatim Quote:**
  ```typst
  epsilon_r (t) = alphaD (overline(T)_"diagrid" (t) - T_("in",0)) + alpha_"ACLP" thin w_"pad" (overline(T)_"out" (t) - T_("out",0))
  ```
- **Technical Analysis:** (a) $\overline{T}_{\text{out}}(t)$ is used in `@eq:radial-strain` and `@eq:crdl-lag` without defining whether it is mass-flow-weighted or arithmetic channel mean; (b) ACLP tracks $\overline{T}_{\text{out}}(t)$ with zero thermal lag (unlike diagrid/DL/vessel); (c) differential hexcan thermal bowing (from radial $\Delta T$ across wrapper flats) is omitted in v1; (d) `@ponomarev2022_p1`/`p2` values for $\alpha_{\text{fuel}}, \alpha_{\text{diagrid}}, L_{\text{DL}}, L_{\text{vessel}}, w_{\text{pad}}, \tau_*$ are externalized without baseline numbers, and using instantaneous $\alpha(T)(T-T_0)$ rather than $\int_{T_0}^T \alpha(T')\,dT'$ introduces a small quadratic error.
- **Concrete Fix:** Define $\overline{T}_{\text{out}}(t) := \sum_c \dot{m}_c T_{\text{out},c} / \sum_c \dot{m}_c$, state explicitly that radial hexcan bowing is excluded in v1, and write strain using integrated/secant CTE $\int_{T_0}^T \alpha(T')\,dT'$.

---

#### Nit

##### REV-019 — Redundant `#[]` content brackets around citation
- **Severity:** Nit
- **Status:** Closed
- **Location:** [03_nuclear_data.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/03_nuclear_data.typ#L13)
- **Verbatim Quote:** `with *ENDF/B-VIII.1* #[@nobre2026_endf81]`
- **Technical Analysis:** Redundant `#[]` brackets around `@nobre2026_endf81` (all neighboring citations omit them).
- **Concrete Fix:** Replace `#[@nobre2026_endf81]` with `@nobre2026_endf81`.

##### REV-020 — Unspecified out-of-grid clamping vs extrapolation in `@eq:sqrt-t-doppler`
- **Severity:** Nit
- **Status:** Closed
- **Location:** [03_nuclear_data.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/03_nuclear_data.typ#L59)
- **Verbatim Quote:** `Between tabulated NJOY temperatures $T_m < T < T_(m+1)$...`
- **Technical Analysis:** Behavior outside $[T_1, T_{N_T}]$ (e.g., if peak transient MOX exceeds $2500\text{ K}$) is unstated here (though `C2` in `07_verification.typ`/`ROADMAP.md` assumes endpoint clamping).
- **Concrete Fix:** State explicitly that temperatures outside $[T_1, T_{N_T}]$ are clamped to $[T_1, T_{N_T}]$ (or specify linear-in-$\sqrt{T}$ extrapolation bounds).

##### REV-021 — Breeding gain/ratio reactor-wide scope and fertile-isotope reactivity weights
- **Severity:** Nit
- **Status:** Closed
- **Location:** [04_depletion.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/04_depletion.typ#L36-L39)
- **Verbatim Quote:** `R_("fiss,tot")`
- **Technical Analysis:** Does not clarify explicitly that `R_("fiss,tot")` in `@eq:breeding-gain`–`@eq:breeding-ratio` is reactor-wide (core + blankets) or whether fertile isotopes with non-zero reactivity weights (e.g., $^{240}\text{Pu}$) are included in `fiss`.
- **Concrete Fix:** Clarify reactor-wide integration and fissile vs fertile index sets in `@eq:breeding-gain`–`@eq:breeding-ratio`.

##### REV-022 — Quasi-steady $\dot{m}_c$ vs transient $\partial(\rho_{\text{Na}} A_c)/\partial t$ in `@eq:na-mass`
- **Severity:** Nit
- **Status:** Closed
- **Location:** [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L13), [L74-L75](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L74-L75)
- **Verbatim Quote:** `@eq:na-mass` retains `pdv((rhoNa A_c), t)` while line 13 states `mdot_c` is axially conserved.
- **Technical Analysis:** `@eq:na-mass` reduces to $\partial\dot{m}_c/\partial z = 0$ under the quasi-steady/Boussinesq channel-flow approximation used in v1 (`05_th_coupling.typ` `@eq:na-fvm`).
- **Concrete Fix:** Add a one-line remark stating that v1 uses the quasi-steady $\partial\dot{m}_c/\partial z = 0$ approximation.

##### REV-023 — Steady vs transient $q'''$ notation between `@eq:volumetric-power` and `@eq:decay-heat`
- **Severity:** Nit
- **Status:** Closed
- **Location:** [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L20-L21)
- **Verbatim Quote:** Line 20 cites `@eq:decay-heat`, while `@eq:volumetric-power` (L21) writes only `sum_(g=1)^G kappa_g Sigmafg(g) phi0g(g)`.
- **Technical Analysis:** `@eq:volumetric-power` shows the steady-state form; transients replace the bracket with the prompt + decay-heat sum of `@eq:decay-heat`.
- **Concrete Fix:** Note explicitly in `@eq:volumetric-power` that transients substitute the prompt + decay-heat bracket.

##### REV-024 — Missing $10^{-30}$ unit factor in $N_{\text{Na}}$ and symbol `g` overloading
- **Severity:** Nit
- **Status:** Closed
- **Location:** [06_feedbacks.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/06_feedbacks.typ#L19) and [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L76)
- **Verbatim Quote:** `$ N_"Na" = rhoNa N_A / M_"Na" $` (`06_feedbacks.typ:19`); `g = 9.80665 "m/s"^2` (`05_thermal_hydraulics.typ:76`).
- **Technical Analysis:** $N_{\text{Na}} = \rho_{\text{Na}} N_A / M_{\text{Na}}$ yields $\text{m}^{-3}$ unless multiplied by $10^{-30}$ for $\text{atom}/(\text{b}\cdot\text{cm})$; additionally `g` is overloaded between gravitational acceleration and energy group index (`notation.typ:159`).
- **Concrete Fix:** Include the $10^{-30}$ factor in $N_{\text{Na}}$ and use $g_{\text{acc}}$ (or $g_0$) for gravity.

##### REV-025 — Axial mesh stretching boundary behavior
- **Severity:** Nit
- **Status:** Closed
- **Location:** [06_feedbacks.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/06_feedbacks.typ#L41) (`@eq:axial-mass-cons`)
- **Verbatim Quote:** `Delta z_k (t) = Delta z_(k,0) (1 + epsilon_z (t))`
- **Technical Analysis:** Does not state whether active-core elongation $H_0 \epsilon_z$ compresses the upper gas plenum or shifts total mesh height $H_{\text{tot}}$.
- **Concrete Fix:** State whether the upper axial blanket/plenum boundary shifts rigidly with $+H_0\epsilon_z$ or is absorbed by the plenum.

##### REV-026 — Buckling $\times 5$ factor and two-group $(n,2n)$ assumption in `@sec:phys-val`
- **Severity:** Nit
- **Status:** Closed
- **Location:** [07_validation.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/07_validation.typ#L16), [L19](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/07_validation.typ#L19)
- **Verbatim Quote:** `Substituting -divg(D_(m,g) grad) -> D_(m,g) B^2 into @eq:sp3-operators`
- **Technical Analysis:** The scaled second row of `@eq:sp3-operators` carries $-5\nabla\cdot(D_{2,g}\nabla) \to +5 D_{2,g} B^2$ (matching `01_architecture.typ:57`), and `@eq:two-group-kinf` (L16) implicitly assumes negligible $(n,2n)$ so $\Sigma_{t,g}-\Sigma_{s0,g\to g} = \Sigma_{a,g}+\sum_{g'\ne g}\Sigma_{s0,g\to g'}$.
- **Concrete Fix:** Note the $\times 5$ factor on $D_{2,g} B^2$ and state the negligible-$(n,2n)$ assumption in `@eq:two-group-kinf`.

---

### 4.2 ATOME-SPEC-02 (`docs/main_numerics.typ`, `docs/sections_numerics/*.typ`)

#### Major

##### REV-027 — Wielandt shifted solve with "2–3 Gauss–Seidel sweeps" & $k_s < k_1$ singularity/divergence risk
- **Severity:** Major
- **Status:** Closed
- **Location:** [02_eigenvalue.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/02_eigenvalue.typ#L33), [L40-L43](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/02_eigenvalue.typ#L40-L43)
- **Verbatim Quote:**
  ```typst
  the shifted operator $Mmat - 1/k_s Fmat$ couples all groups simultaneously and is solved using a brief inner group Gauss--Seidel sweep (2--3 sweeps) or matrix-free GMRES over the full multigroup vector. To prevent singularity as $k^((m)) -> k_1$, the shift $k_s = k^((m)) + delta_s$ is safely bounded *below* by $k^((m)) + delta_"min"$ ($delta_"min" = 0.02$).
  ```
- **Technical Analysis:**
  1. A group Gauss–Seidel sweep on $(M - \frac{1}{k_s} F)$ lags fission feedback across groups, giving an iteration spectral radius $\approx k_1/k_s \approx 0.98$ at $\delta_{\min} = 0.02$; 2–3 sweeps reduce error by only $\sim 0.94$, failing to realize Wielandt dominance-ratio reduction $\rho_d^{\text{eff}} \ll \rho_d$.
  2. Bounding $k_s \ge k^{(m)} + 0.02$ bounds $k_s$ relative to the *iterate* $k^{(m)}$, not the true $k_1$. After $m_{\text{warm}} = 3$ unshifted steps from $k^{(0)} = 1.0$, a high-$\rho_d$ or supercritical core ($k_1 = 1.15$) can have $k_s < k_1$, making $M - \frac{1}{k_s} F$ indefinite/near-singular, causing GS to diverge ($k_1/k_s > 1$) and potentially flipping $\langle q^{(m)}, \tilde{q}\rangle$.
- **Concrete Fix:** Require matrix-free GMRES preconditioned by an $M^{-1}$ sweep (drop the 2–3 GS sweep option for shifted solves), and add a dynamic shift safeguard (raise $k_s$ if $\langle q^{(m)}, \tilde{q}\rangle \le 0$ or start with larger $\delta_s$ until $k^{(m)}$ stabilizes).

##### REV-028 — Discrete $V_{\text{mat}}^{-1}$ omits cell-volume factor $V_k$
- **Severity:** Major
- **Status:** Closed
- **Location:** [03_transients.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L26-L28), [L32](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L32), [L34-L36](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L34-L36), [L42-L43](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L42-L43), [L47](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L47), [L74](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L74)
- **Verbatim Quote:**
  ```typst
  where $Vmat^(-1)$ is the block-diagonal inverse-speed matrix (Document 1, Eq. (2.8)).
  $(Vmat^(-1) / (Delta t_"shape") + Mmat^(n+1) - ...) tilde(Phi)^(n+1) = Vmat^(-1) / (Delta t_"shape") Phi^n + ...$
  ```
- **Technical Analysis:** Document 1 Eq. (2.8) defines the pointwise block $V_g^{-1} = \frac{1}{v_g}\begin{pmatrix} 1 & -2 \\ -2 & 9 \end{pmatrix}$ ($\text{s/cm}$). However, `Mmat`, `Fmat`, and `cal(X)_(d,i)` (line 22 explicitly includes $V_k$) are volume-integrated ($\text{cm}^2$ and $\text{cm}^3$), and inner products use the unweighted dot product (`02_eigenvalue.typ` Eq. (2.4)). Adding $V_{\text{mat}}^{-1}/\Delta t$ directly to $M^{n+1}$ without $V_k$ is dimensionally inconsistent ($\text{cm}^{-1}$ vs $\text{cm}^2$) and breaks volume weighting across non-uniform cells (`RZ` rings, hex/triangle cells) in `@eq:pcqm-norm`, `@eq:pcqm-zeta`, `@eq:pcqm-params`, `@eq:pcqm-predictor`, `@eq:pcqm-shape`, and `@eq:direct-bdf2`.
- **Concrete Fix:** Define the discrete block per cell $k$, group $g$ as $V_{\text{mat},g,k}^{-1} := \frac{V_k}{v_g}\begin{pmatrix} 1 & -2 \\ -2 & 9 \end{pmatrix}$ (and clarify whether $c_{\text{norm}}$ freezes $V_k = V_{k,0}$ under axial expansion so $\langle \Phi_0^\dagger, V_{\text{mat}}^{-1}\dot{\Psi}\rangle = 0$ holds strictly).

##### REV-029 — Outer cladding half-cell conduction resistance omitted in TDMA convective BC
- **Severity:** Major
- **Status:** Closed
- **Location:** [05_th_coupling.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/05_th_coupling.typ#L19-L21)
- **Verbatim Quote:**
  ```typst
  $ b_k = (rho_k c_(p,k) A_k) / (Delta t) + abs(a_k) + abs(c_k) + delta_(k, N_r) thin theta_"th" (2 pi R_"co" hconv). $
  ```
- **Technical Analysis:** Unlike `@eq:tdma-gap` (line 15), which includes both adjacent half-shell resistances, line 20 applies $2\pi R_{\text{co}} h_{\text{conv}}$ directly to cell-center $T_{N_r}$, omitting the outer cladding half-cell resistance $\Delta r_{N_r}/(2 k_{\text{clad}})$. Because sodium $h_{\text{conv}} \sim 10^5\text{ W/(m}^2\cdot\text{K)}$ is comparable to $2 k_{\text{clad}}/\Delta r_{N_r}$ (for $N_{r,\text{clad}} = 3$ in SPX, $\Delta r_{N_r}/2 \approx 0.094\text{ mm}$, $k_{\text{clad}} \approx 20\text{ W/(m}\cdot\text{K)} \implies h_{\text{conv}}\Delta r_{N_r}/(2 k_{\text{clad}}) \approx 0.56$), this underpredicts cladding and fuel temperatures by $\sim 5\text{--}8\text{ K}$ at $31\text{--}45\text{ kW/m}$ and degrades spatial convergence to $O(\Delta r)$.
- **Concrete Fix:** Replace $2\pi R_{\text{co}} h_{\text{conv}}$ in $b_{N_r}$ (and convective RHS) with $G_{\text{conv}} = \frac{2\pi R_{\text{co}} h_{\text{conv}}}{1 + h_{\text{conv}} \Delta r_{N_r}/(2 k_{\text{clad}})}$ (or cylindrical log form) and reconstruct wall $T_{\text{co}}$ via flux continuity for $q''_w$.

##### REV-030 — OxCaml `type 'u qty = private float` is boxed (`value`), not unboxed `float#`
- **Severity:** Major
- **Status:** Closed
- **Location:** [06_api_software.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/06_api_software.typ#L47-L49), [L88-L102](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/06_api_software.typ#L88-L102)
- **Verbatim Quote:**
  ```ocaml
  (* Exposed as private float (or OxCaml float#) to prevent cross-module boxing *)
  type 'u qty = private float
  ...
  target_groups_ev:Units.ev Units.qty array
  ```
- **Technical Analysis:** In OCaml/OxCaml, `private float` has standard boxed `value` representation, whereas `float#` has unboxed `float64` layout and cannot be placed in a plain `'u qty array` or substituted for `private float` without explicit OxCaml layout annotations (`('u : value)` / `: float64` and unboxed array types).
- **Concrete Fix:** Either specify `type 'u qty = private float` with `[@@unboxed]` wrapper / Flambda unboxing, or write valid OxCaml `float64` layout signatures consistently across `Units` and `Pipeline`.

##### REV-031 — Static infinite-dilution `scatter_l{0..3}` breaks self-shielded scattering/transport consistency & lacks CSR orientation
- **Severity:** Major
- **Status:** Closed
- **Location:** [06_api_software.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/06_api_software.typ#L147) (cross-ref [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L120))
- **Verbatim Quote:**
  ```typst
  `/nuclides/{Z}_{A}_{M}/scatter_l{0..3}`: sparse CSR groups `indptr: u32[G+1]`, `indices: u32[nnz]`, `values: f64[nnz]` (barn, evaluated at infinite dilution / reference self-shielding, with elastic diagonal consistency enforced via $sigma_t - sum_(x != "el") sigma_x$ so $Sigmatr$ uses the out-scatter approximation $Sigma_t - Sigma_(s 1)$);
  ```
- **Technical Analysis:**
  1. `sigma_inf` + `f_factors` vary $\sigma_{t,g}, \sigma_{c,g}, \sigma_{f,g}$ with $(T, \sigma_0)$, whereas static `scatter_l0..3` stays fixed at infinite dilution/reference $\sigma_0$. Thus $\sigma_{t,g}(T,\sigma_0) \neq \sigma_{a,g}(T,\sigma_0) + \sum_{g'} \sigma_{s0,g\to g'}$ whenever $f \neq 1$, corrupting within-group removal $\Sigma_{r,g}$ and omitting elastic resonance self-shielding in $D_{0,g} = 1/(3\Sigma_{\text{tr},g})$ and $D_{2,g}$ (critical for $^{23}\text{Na}$ $2.85\text{ keV}$ and $^{56}\text{Fe}$/$^{238}\text{U}$ Na-void/Doppler feedbacks).
  2. The formula $\sigma_t - \sum_{x \neq \text{el}} \sigma_x$ (repeated at `ROADMAP.md:120`) equals *total* elastic $\sigma_{\text{el},g}$, not the *within-group* diagonal $\sigma_{s0,g\to g}$ (putting elastic down-scattering into the diagonal).
  3. CSR row/column orientation (`row = dst g` vs `row = src g'`) is unspecified.
- **Concrete Fix:** Include elastic/scattering $f$-factors (or $(T,\sigma_0)$-tabulated elastic diagonal/P1 transport correction) in `f_factors`, state the true within-group identity $\sigma_{s0,g\to g} = \sigma_{t,g} - \sigma_{a,g} - \sum_{g'\neq g}\sigma_{s0,g\to g'} - \dots$ (and align `ROADMAP.md:120`), and lock CSR axis convention (`row = dst g`, `col = src g'`).

##### REV-032 — `NuclearDataBundle` v1.0 schema omissions vs SPEC-01 / SPEC-02 & `ROADMAP.md`
- **Severity:** Major
- **Status:** Closed
- **Location:** [06_api_software.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/06_api_software.typ#L120-L150)
- **Verbatim Quote:**
  ```typst
  "nuclide_zais": [922350, ...]
  ...
  `/nuclides/{Z}_{A}_{M}/scalars`: ... `decay_lambda_s_inv: f64`, `kappa_prompt_ev: f64`, `kappa_decay_ev: f64`, `kappa_capture_ev: f64`
  `/macro_tables/{region_id}/`: ... `macro_sigma[N_state, N_rx, G]`, `diff_coeff[N_state, 2, G]`, `macro_scatter_l0_csr[N_state, nnz]`, `sph_factors[N_state, G]`
  ```
- **Technical Analysis:** Six SPEC-01/02 and `ROADMAP.md` requirements cannot be represented in `NuclearDataBundle` v1.0:
  1. **Spontaneous fission (SPEC-01 Eq. 4.2):** No `lambda_sf_s_inv` in `scalars` and no `sf_yields` ($y_{j\to k}^{\text{SF}}$) in `fission_yields`.
  2. **Lumped FPs (SPEC-01 Sec. 4.3):** `Nuclide_id` restricts `ZAI = 10000*Z + 10*A + M` (`isomer in 0..9`), leaving no encoding for `LFP_U235`/`LFP_U238`/`LFP_Pu239`/`LFP_Pu241`.
  3. **Lattice escape / Dancoff data (SPEC-01 Eq. 3.6):** No $\Sigma_{e,g}$ or $(C_{\text{Dancoff},g}, a, \overline{\ell})$ dataset for runtime Bondarenko $\sigma_{0,k,g}$ updates in `CrossSectionProvider`.
  4. **Energy per fission (`kappa_*`):** `06_api_software.typ:141` adds `kappa_capture_ev` and stores scalars, whereas SPEC-01 Eqs. (2.14)–(2.15) define per-group $\kappa_g = \kappa_{\text{prompt},g} + \kappa_{\text{decay},g}$ with capture gammas folded into $\kappa_{\text{prompt},g}$.
  5. **Manifest metadata & integrity:** Missing `bundle_sha256` (for `bundle.h5`, needed by `ROADMAP.md:121`; `sha256_provenance` only hashes inputs), missing `njoy_version`/`openmc_version`/`hdf5_version` (`ROADMAP.md:111,236`), missing `region_ids` mapping for `inv_velocity_s_per_cm[N_reg, G]`, and missing reaction/mode enum tables (`N_rx`, `N_rx_ss`, `mode_id`, `rx_id`).
  6. **`macro_tables` mode:** Lacks $\Sigma_{t2,g}$ (or `scatter_l{1..3}`), `chi_p`, `chi_d`, `nu_fission`, and `beta_i` needed for $\mathrm{SP}_3$ and transients.
- **Concrete Fix:** Add `lambda_sf_s_inv` + `sf_yields`, a reserved ZAI convention for `LFP_*`, `/metadata/escape_xs` (or lattice Dancoff params), `region_ids` + `rx_names`/`rx_ss_names`/`bundle_sha256`/tool versions in `manifest.json`, align `kappa_*` with SPEC-01 (`REV-004`), and add `sig_t2` + fission spectra/yields to `macro_tables`.

##### REV-033 — Stateful `ThermalHydraulicsModel::step_implicit(&mut self, ...)` cannot roll back on PCQM retries
- **Severity:** Major
- **Status:** Closed
- **Location:** [06_api_software.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/06_api_software.typ#L220-L223)
- **Verbatim Quote:**
  ```rust
  fn step_implicit(&mut self, power: &[f64], bc: &CoreBoundaryInputs, dt: f64) -> Result<ThField, SolverErr>;
  ```
- **Technical Analysis:** In `@alg:pcqm` (`03_transients.typ:55-66`), `step_implicit` is called up to 4 times per inner Picard loop and must restart from $t_n$ if shape distortion $\eta_\Psi > \eta_{\text{tol}}$ halves $\Delta t_{\text{shape}}$. Mutating `&mut self` without explicit `ThField` state input or `commit()`/`rollback()` corrupts $T^n, h^n, \dot{m}^n$ on retries.
- **Concrete Fix:** Pass `prev: &ThField` cleanly as an immutable input (`fn step_implicit(&self, prev: &ThField, ...) -> Result<ThField, SolverErr>`) or provide explicit `commit_step(&mut self, next: &ThField)`.

##### REV-034 — Multiple Rust API contract defects (`Copy` missing on newtypes, incomplete traits/fields)
- **Severity:** Major
- **Status:** Closed
- **Location:** [06_api_software.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/06_api_software.typ#L157-L232)
- **Verbatim Quote:**
  ```rust
  pub struct CmInv(f64); pub struct Kelvin(f64); ...
  pub struct CoreBoundaryInputs { pub t_in: Kelvin, pub mdot_core: f64, ... }
  fn apply_expansion(&mut self, eps_r: f64, eps_z: &[f64]);
  fn evaluate_macro_xs(&self, th: &ThField, n_dens: &[f64], z_cr_eff: &[f64]) -> MacroXsField;
  fn solve_adjoint(&self, op: &BlockLinearOp, keff: f64) -> Result<(f64, FluxVec), SolverErr>;
  fn assemble_csr(&self, zone_flux: &[f64]) -> ...
  ```
- **Technical Analysis:** (a) Value-consuming `get(self)` without `#[derive(Clone, Copy)]` moves newtypes on first read; (b) `CoreBoundaryInputs` uses scalar `t_in` (SPEC-01 L38 permits radially zoned $T_{\text{in}}$) and raw `f64` for `mdot_core`; (c) `apply_expansion(&mut self, ...)` compounds strains across Picard iterates unless explicitly defined relative to stored cold geometry; (d) `evaluate_macro_xs` lacks mesh/channel-to-cell mapping, and `MacroXsField` omits `chi`, `beta_i`, `inv_vel`, `kappa_prompt`, `kappa_decay`; (e) `solve_adjoint` omits `tol: &EigenTol`; (f) `CoolantEos` methods lack `Result<..., SolverErr>` for out-of-domain $T/h$; (g) `BatemanBuilder::assemble_csr` omits local $(T, \sigma_0)$ / self-shielded XS required by SPEC-01 Sec. 4.1.
- **Concrete Fix:** Add `#[derive(Clone, Copy, Debug, PartialEq)]` to unit newtypes (plus `KgPerS`), pass `&dyn GeometryEngine` and cell-to-TH mapping to `evaluate_macro_xs`, add `EigenTol` to `solve_adjoint`, return `Result` on `CoolantEos`, and pass zone XS/temperature to `BatemanBuilder`.

##### REV-035 — Claimed $O(h^2, \Delta t^2)$ coupled multiphysics MMS convergence conflicts with `eq:na-fvm`
- **Severity:** Major
- **Status:** Closed
- **Location:** [07_verification.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/07_verification.typ#L15) (cross-ref [05_th_coupling.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/05_th_coupling.typ#L31-L32), [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L198))
- **Verbatim Quote:**
  ```typst
  Verify combined $O(h, Delta t)$ convergence when first-order upwind advection and Backward Euler PCQM predictor are active (and $O(h^2, Delta t^2)$ when coupled with second-order BDF-2 and centered conduction).
  ```
- **Technical Analysis:** In `05_th_coupling.typ:31-32` (`@eq:na-fvm`), the sodium channel energy equation only specifies first-order upwind advection ($O(\Delta z)$) and Backward Euler time-stepping ($O(\Delta t)$). Even with Direct BDF-2 neutronics and Crank–Nicolson pin conduction, coupled full-physics transients with non-zero flow remain first-order unless second-order advection and BDF-2/Crank–Nicolson channel stepping are specified.
- **Concrete Fix:** Scope the $O(h^2, \Delta t^2)$ coupled MMS test to the conduction-dominated / zero-flow limit (with Crank–Nicolson/BDF-2), or specify an optional second-order channel scheme in `05_th_coupling.typ`.

##### REV-036 — Creusot `C11` (`tdma`) pivot positivity & `C14` (`pcqm_ctrl`) termination claims conflict with `f64` / `@alg:pcqm`
- **Severity:** Major
- **Status:** Closed
- **Location:** [07_verification.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/07_verification.typ#L47-L48) (cross-ref [03_transients.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L65), [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L179), [L194](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L194), [L209](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L209))
- **Verbatim Quote:**
  ```typst
  [C11--C13] ... [TDMA panic-freedom & strictly positive pivots under weak diagonal dominance ($b_k' >= abs(c_k) > 0, thin b_(N_r)' > 0$); ...]
  [C14] ... [Adaptive $Delta t_"shape"$ clamp in $[Delta t_"min", Delta t_"max"]$, rejection halving termination, ...]
  ```
- **Technical Analysis:** (a) Unlike `C6` (`ghost Real`, L44), `C11` states exact real-number pivot preservation ($b_k' \ge |c_k| > 0$) for TDMA directly in `atome-kernel`. In IEEE-754 `f64`, when $b_1 = |c_1|$ in steady state, 1-ULP rounding in `b_k - a_k*(c_{k-1}/b_{k-1}')` can violate `b_k' >= |c_k|` and `creusot-std` does not axiomatize real-field inequalities on `f64`. (b) `C14` requires rejection-halving termination, yet `@alg:pcqm` (`03_transients.typ:65`) has no `dt_shape <= dt_min` exit branch inside its `repeat ... until` loop. (c) `ROADMAP.md:209` claims zero `#[trusted]`/`admit` holes in `atome-kernel`, conflicting with `C6` needing an `f64 -> Real` ghost bridge unless `C6`/`C11` are purely algebraic `Real`/rational ghost models paired with runtime `f64` pivot guards.
- **Concrete Fix:** Restrict `C11` (like `C6`) to a ghost `Real` proof paired with an explicit `f64` runtime pivot floor (`b_k' > eps_pivot`), add `if dt_shape <= dt_min then return Err` to `@alg:pcqm`, and qualify `ROADMAP.md:209` accordingly.

---

#### Minor

##### REV-037 — Composite moment $\hat{\phi}_{0,g}$ vs scalar flux $\phi_{0,g}$ in FVM face continuity
- **Severity:** Minor
- **Status:** Closed
- **Location:** [01_discretization.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/01_discretization.typ#L25-L28)
- **Verbatim Quote:**
  ```typst
  $ J_(m,g,f) = D_(m,g,i) (phi_(m,g,i) - phi_(m,g,f)) / d_(i,f) = D_(m,g,j) (phi_(m,g,f) - phi_(m,g,j)) / d_(j,f). $
  ```
- **Technical Analysis:** `common/notation.typ` defines $\phi_{0,g} = \hat{\phi}_{0,g} - 2\phi_{2,g}$ as the physical scalar flux, whereas $J_{0,g} = -D_{0,g}\nabla\hat{\phi}_{0,g}$ and interface continuity (`02_neutronics.typ` Eq. (2.6), §2.6) hold for the composite moment $\hat{\phi}_{0,g}$.
- **Concrete Fix:** Define $\tilde{\phi}_{0,g} := \hat{\phi}_{0,g}, \tilde{\phi}_{2,g} := \phi_{2,g}$ or write $m=0$ and $m=2$ explicitly with $\hat{\phi}_{0,g}$.

##### REV-038 — Trigonal-$Z$ NEM transverse leakage closure omitted & imprecise normal wording
- **Severity:** Minor
- **Status:** Closed
- **Location:** [01_discretization.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/01_discretization.typ#L34-L38)
- **Verbatim Quote:**
  ```typst
  the 3D #SP3 PDEs are transverse-integrated onto the axial coordinate $z$ and the orthogonal normal directions of the three triangle side faces @duerigen2012.
  ```
- **Technical Analysis:** The three side-face normals of an equilateral triangle are at $120^\circ$, not mutually orthogonal (integration is over the coordinate orthogonal to each normal). Also, the polynomial expansion order and transverse leakage reconstruction (flat vs quadratic) needed to close the 1D transverse-integrated equations are unspecified.
- **Concrete Fix:** Clarify transverse-integration wording and specify the polynomial order and transverse leakage approximation per `@duerigen2012`.

##### REV-039 — Within-group scattering removal $\Sigma_{r,g}$ & thermal upscatter tolerance consistency
- **Severity:** Minor
- **Status:** Closed
- **Location:** [02_eigenvalue.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/02_eigenvalue.typ#L12-L16), [L81-L82](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/02_eigenvalue.typ#L81-L82)
- **Verbatim Quote:**
  ```typst
  $ Mmat_(g g) Phi_g = b_g^"src", quad b_g^"src" = sum_(g' != g) cal(S)_(g' -> g) Phi_(g') + 1 / keff Fmat_(g) (Phi) $
  ... until thermal flux convergence ($< 10^(-6)$)
  ```
- **Technical Analysis:** (a) Excluding $g'=g$ from $b_g^{\text{src}}$ implies replacing $\Sigma_{t,g,i}$ in `@eq:fvm-balance` with $\Sigma_{r,g,i} = \Sigma_{t,g,i} - \Sigma_{s0,g\to g,i}$, and SPD requires $\Sigma_{r,g,i} > 0$ (`02_neutronics.typ` Proof P1a). (b) A fixed $10^{-6}$ thermal upscatter tolerance when `allow_upscatter = true` limits outer flux convergence ($< 10^{-6}$) and verification inner tolerances ($10^{-13}$).
- **Concrete Fix:** State $\Sigma_{t,g,i} \to \Sigma_{r,g,i} > 0$ explicitly in $M_{gg}$ and couple thermal upscatter tolerance to $\eta_{\text{in}}$ (or $\le 10^{-8}$).

##### REV-040 — Missing $1/k_0$ critical normalization of fission operator at transient start
- **Severity:** Minor
- **Status:** Closed
- **Location:** [03_transients.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L34), [L42](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L42), [L73](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L73)
- **Verbatim Quote:**
  ```typst
  $ rho(t) &= (inner(PhiAdj0, (Fmat_p (t) + sum_(i=1)^I Fmat_(d,i)(t) - Mmat(t)) Psi(t))) / (inner(PhiAdj0, Fmat(t) Psi(t))) $
  ... from a $10^(-13)$-converged steady state with $|rho_0| << 10^(-12)$
  ```
- **Technical Analysis:** Unless the initial steady state has $k_0 = 1$ or fission operators are divided by $k_0$ at $t=0$, unadjusted benchmarks yield $\rho(0) = 1 - 1/k_0 \neq 0$, failing the null-transient test.
- **Concrete Fix:** State explicitly that $F_p, F_{d,i}, F, S_{d,i}$ are normalized by $1/k_0$ during transient initialization.

##### REV-041 — `@eq:direct-bdf2` RHS operator notation and variable-step BDF-2 bounds
- **Severity:** Minor
- **Status:** Closed
- **Location:** [03_transients.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L74-L75)
- **Verbatim Quote:**
  ```typst
  $ Vmat^(-1) (alpha_0 Phi^(n+1) + alpha_1 Phi^n + alpha_2 Phi^(n-1)) / (Delta t) + Mmat^(n+1) Phi^(n+1) = Q_(0)^(n+1)(Phi^(n+1), C^n), $ with ... $r = (Delta t_n) / (Delta t_(n-1))$.
  ```
- **Technical Analysis:** In the $\times 5$-scaled $\mathrm{SP}_3$ system, the RHS must carry the $\begin{pmatrix} 1 \\ -2 \end{pmatrix} V_k$ projection operator and depends on $\Phi^n$ via `@eq:exp-weights`. Also $\Delta t := \Delta t_n$ is unstated, and variable-step BDF-2 requires $r < 1 + \sqrt{2}$ (plus BDF-1 startup) for zero-stability.
- **Concrete Fix:** Write the RHS explicitly using $(F_p^{n+1} + \sum_i w_{i,1} F_{d,i}^{n+1})\Phi^{n+1} + \sum_i \mathcal{X}_{d,i}(\lambda_i e^{-\lambda_i \Delta t_n} C_i^n + w_{i,0} S_{d,i}^n) + Q_{\text{ext}}^{n+1}$ with $\Delta t = \Delta t_n$, and specify BDF-1 startup and $r \le 2.0 < 1+\sqrt{2}$.

##### REV-042 — CRAM LU reuse scope in `CE/LI`–`LE/QI` substeps & `LE/QI` startup fallback
- **Severity:** Minor
- **Status:** Closed
- **Location:** [04_depletion_solver.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/04_depletion_solver.typ#L30-L32), [L64-L65](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/04_depletion_solver.typ#L64-L65)
- **Verbatim Quote:**
  ```typst
  reuse all $K/2$ factorizations across every substep $s = 1, dots, M_"sub"$
  ... Corrector: linear interpolation $Amat(t) = (1 - tau) Amat(phi_n) + tau Amat(phi^"pred"_(n+1))$ via midpoint/substeps
  ```
- **Technical Analysis:** When `CE/LI` or `LE/QI` integrates over time-varying quadrature substeps, $A(t_{n,s+1/2})$ varies per substep so numeric LU cannot be reused across quadrature substeps (only across constant-$A$ internal CRAM substeps $M_{\text{sub}}$). Also `LE/QI` has no $\phi_{n-1}$ at step $n=0$ or after discontinuous control/power changes.
- **Concrete Fix:** Distinguish constant-$A$ internal CRAM substeps $M_{\text{sub}}$ from time-varying predictor-corrector quadrature substeps, and specify `CE/LI` fallback for $n=0$ and discontinuities.

##### REV-043 — `Hex2D` axial power mapping & Anderson Acceleration scaling, $k=0$ guard, and residual definition
- **Severity:** Minor
- **Status:** Closed
- **Location:** [05_th_coupling.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/05_th_coupling.typ#L50), [L60](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/05_th_coupling.typ#L60), [L62-L63](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/05_th_coupling.typ#L62-L63)
- **Verbatim Quote:**
  ```typst
  (or fission-power-weighted onto Hex2D per Document 1, Section 1.2)
  ... Form scaled residual $f^((k)) = G(x^((k))) - x^((k))$. *if* $abs(keffIter((k)) - keffIter((k-1))) < 10^(-8)$ *and* $norm(Delta qtriple)_2 slash norm(qtriple)_2 < 10^(-6)$ *and* $max abs(Delta Teff) < 0.01 thin "K"$ *and* $max abs(Delta Tcool) < 0.01 thin "K"$
  ```
- **Technical Analysis:** (a) Line 50 omits how 2D `Hex2D` assembly power is reconstructed axially to drive 1D TH channels. (b) Line 62 calls $f^{(k)}$ "scaled" without defining scaling weights (unscaled $(T_{\text{eff}}, T_{\text{Na}}, \rho_{\text{Na}})$ weights $T_{\text{eff}}$ $\sim 100\times$ above $\rho_{\text{Na}}$ in QR, and $\rho_{\text{Na}}$ is collinear with $T_{\text{Na}}$ in v1). (c) Lines 60 & 63 reference $k-1$ at $k=0$ and do not distinguish fixed-point residual $G(x^{(k)}) - x^{(k)}$ from iterate step $x^{(k)} - x^{(k-1)}$ in $\Delta q''', \Delta T_{\text{eff}}, \Delta T_{\text{Na}}$.
- **Concrete Fix:** Specify the `Hex2D` $\to$ TH axial power shape, define diagonal scaling weights for $f^{(k)}$ (or drop redundant $\rho_{\text{Na}}$ from $x$), guard $k \ge 1$, and state that convergence checks use the fixed-point residual $G(x^{(k)}) - x^{(k)}$.

##### REV-044 — V&V threshold/specification gaps across `07_verification.typ` and `ROADMAP.md`
- **Severity:** Minor
- **Status:** Closed
- **Location:** [07_verification.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/07_verification.typ#L26-L27), [L68](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/07_verification.typ#L68), [L86](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/07_verification.typ#L86) (cross-ref [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L153))
- **Verbatim Quote:**
  ```typst
  [*Discrete Adjoint Consistency*], [... higher-mode biorthogonality $inner(PhiAdj_m, Fmat Phi_n) = 0$ ($m != n$)], [$abs(Delta keff) < 10^(-7)$; residual $< 10^(-8)$]
  [Transient power & peak Na/clad temperatures], [...], [$plus.minus 3\%$ peak power; $plus.minus 5 thin "K"$ outlet sodium temperature ...]
  ```
- **Technical Analysis:** (a) `@tab:math-invariants` L26 lacks a numeric tolerance for biorthogonality (unlike `ROADMAP.md:153` $< 10^{-10}$) and lists $< 10^{-7}$ while `ROADMAP.md:153` adds $< 10^{-12}$ (verification). (b) Null transient (L27) should specify equilibrium initial decay heat ($T_{\text{irr}} \to \infty$) or fixed TH so growing $H_j(t)$ does not drift $T_{\text{eff}}(t)$ and $\rho(t)$. (c) L68 omits a numeric tolerance for peak fuel/cladding temperature despite `07_validation.typ:42` tracking them. (d) Traceability row 6 (L86) col 2 has no SPEC-02 section/equation reference because SPEC-02 lacks a cross-section evaluation section.
- **Concrete Fix:** Harmonize tolerances between `07_verification.typ` and `ROADMAP.md`, specify $T_{\text{irr}} \to \infty$ (or fixed TH) for the null transient, add a peak clad/fuel temperature band (or rename row 8), and document the $\sigma_0$/interpolation loop in SPEC-02.

---

#### Nit

##### REV-045 — `RZ` logarithmic face weighting sign & heterogeneous harmonic combination; MMS surface forcing $W$
- **Severity:** Nit
- **Status:** Closed
- **Location:** [01_discretization.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/01_discretization.typ#L15), [L53](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/01_discretization.typ#L53)
- **Verbatim Quote:** `$2 pi Delta z D_(m,g,i) / ln(r_f / r_i)$`; `$Q_"MMS"$ and $A_b g_"MMS"$`
- **Technical Analysis:** Inner radial faces ($r_f < r_i$) require $|\ln(r_f/r_i)|$ and harmonic combination across heterogeneous interfaces; line 53 should clarify whether $A_b g_{\text{MMS}}$ assumes $W$-pre-multiplied $g_{\text{MMS}}$ or should read $A_b W g_{\text{MMS}}$.
- **Concrete Fix:** Write $|\ln(r_f/r_i)|$ with harmonic interface combination on L15 and clarify $W$ pre-multiplication on L53.

##### REV-046 — Cancellation guard for small $\tau_i = \lambda_i \Delta t \ll 1$ in `@eq:exp-weights`
- **Severity:** Nit
- **Status:** Closed
- **Location:** [03_transients.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ#L45)
- **Verbatim Quote:** `w_(i,0), w_(i,1)` (`@eq:exp-weights`)
- **Technical Analysis:** Direct evaluation of $(1 - e^{-\tau_i})/\tau_i$ suffers subtractive cancellation for $\tau_i = \lambda_i \Delta t \ll 1$ (e.g., $\Delta t_{\text{shape}} \sim 10^{-3}\text{ s}$).
- **Concrete Fix:** Note using `expm1` or Taylor series ($\tau_i/2 - \tau_i^2/3$, $\tau_i/2 - \tau_i^2/6$) for $\tau_i < 10^{-4}$.

##### REV-047 — Inner channel Picard/Newton iteration on sodium EOS in `@eq:na-fvm`
- **Severity:** Nit
- **Status:** Closed
- **Location:** [05_th_coupling.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/05_th_coupling.typ#L31-L32)
- **Verbatim Quote:** `@eq:na-fvm`
- **Technical Analysis:** Does not explicitly note the inner channel Picard/Newton iteration on temperature-dependent sodium EOS $(T_{\text{Na}}(h), \rho_{\text{Na}}, k_{\text{Na}})$ (whereas `@eq:tdma-system` line 16 notes material updates).
- **Concrete Fix:** Add a note specifying inner channel EOS iteration in `@eq:na-fvm`.

##### REV-048 — Empty-string SHA-256 placeholder in `manifest.json` example
- **Severity:** Nit
- **Status:** Closed
- **Location:** [06_api_software.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/06_api_software.typ#L124)
- **Verbatim Quote:** `"sha256_provenance": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"`
- **Technical Analysis:** `e3b0c442...` is the SHA-256 digest of the empty string `""`; benign as an example, though an explicitly labeled placeholder avoids confusion.
- **Concrete Fix:** Label it as an example placeholder or substitute a non-empty synthetic digest.

---

### 4.3 `ROADMAP.md` (`docs/ROADMAP.md`)

#### Major

##### REV-049 — Broken `zsh` glob & missing `unsat` check in `ROADMAP.md` CI commands
- **Severity:** Major
- **Status:** Closed
- **Location:** [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L251)
- **Verbatim Quote:**
  ```zsh
  for f in docs/checks/*.smt2; do z3 "$f"; done
  ```
- **Technical Analysis:** `docs/checks/` does not exist in the repository; in `zsh`, an unmatched glob aborts immediately (`zsh: no matches found`), and `z3 "$f"` exits `0` even if it prints `sat` or `unknown` instead of `unsat`.
- **Concrete Fix:** Guard for empty/missing globs (`docs/checks/*.smt2(N)` in `zsh`) and assert output equals `unsat` (e.g., `test "$(z3 "$f")" = "unsat"`).

---

#### Minor

##### REV-050 — Misdescribed `P1b`, stale Round 2 / `REVIEW.md` text, and layout omissions in `ROADMAP.md`
- **Severity:** Minor
- **Status:** Closed
- **Location:** [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L12), [L40-L48](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L40-L48), [L87-L90](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L87-L90)
- **Verbatim Quote:**
  ```markdown
  Core SPD (P1a, P1b) ... Close all High and Medium findings from the Round 2 specification review ([REVIEW.md](REVIEW.md))
  ```
- **Technical Analysis:** `P1b` is the Exact Perturbation Formula (`02_neutronics.typ:119`), not Core SPD (contradicting `ROADMAP.md:94`); `docs/REVIEW.md` was empty before this review and `P1`–`P5` / `C1`–`C14` are already integrated in the specs; Section 2 tree (`L41-48`) omits `docs/references.yml`, `docs/checks/`, and `export/`.
- **Concrete Fix:** Fix L12 (`Core SPD (P1a), exact perturbation (P1b)`), update M0 status/text for this `REVIEW.md`, and add `references.yml`, `checks/`, and `export/` to the repo layout tree.

---

#### Nit

##### REV-051 — Minor `ROADMAP.md` citation & naming inconsistencies
- **Severity:** Nit
- **Status:** Closed
- **Location:** [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L23), [L62](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L62), [L151](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L151), [L233](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L233)
- **Verbatim Quote:** `Spec 01 Eq. 7.2` (L151); `CRAM-16` (L23, L233) vs `CRAM-14/16` (L62, L77, L157, L160).
- **Technical Analysis:** L151 cites only `Eq. 7.2` (2-group $k_\infty$) instead of `Eqs. 7.1–7.2` ($G$-group + 2-group); L23 & L233 write `CRAM-16` while L62, L77, L157, L160 write `CRAM-14/16`.
- **Concrete Fix:** Cite `Spec 01 Eqs. 7.1–7.2` on L151 and standardize `CRAM-14/16` wording.

---

### 4.4 Common & Bibliography (`docs/common/*.typ`, `docs/references.yml`)

#### Minor

##### REV-052 — Symbol overloading (`Fop` vs `Fmat`) and incomplete nomenclature / unused macros in `notation.typ`
- **Severity:** Minor
- **Status:** Closed
- **Location:** [notation.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/common/notation.typ#L14-L106), [L85-L87](file:///Users/ugo/Info_projet_perso/projects/atome/docs/common/notation.typ#L85-L87), [L142-L231](file:///Users/ugo/Info_projet_perso/projects/atome/docs/common/notation.typ#L142-L231)
- **Verbatim Quote:**
  ```typst
  #let Fop = $cal(F)$
  #let Fmat = $cal(F)$
  ```
- **Technical Analysis:** Both continuous fission operator `Fop` ($\text{cm}^{-1}$) and discrete fission matrix `Fmat` ($\text{cm}^2$) expand to identical `cal(F)`. Moreover, `nomenclature-tables()` omits active spec symbols (`Lop`, `PhiAdj0`, `Sigma_(t 2,g)`, `Sigma_(r,g)`, `f_"dep"`, `d_"wire"`, `N_"pin"`, `zCReff`, `epsilon_z`, `epsilon_r`, `alpha_"ACLP"`, `w_"pad"`, `L_"DL"`, `L_"vessel"`, `tau_"diagrid"`, `tau_"DL"`, `tau_"vessel"`), while 21 macros (`J0`, `J2`, `TrOp`, `phi0`–`phi3`, `phi0hat`, `Sigmat`, `Sigmaa`, `Sigmaf`, `Sigmac`, `Sigmacg`, `Sigmah`, `sigInf`, `chiP`, `chiD`, `D0`, `D2`, `Bz`, `Tfuel`) are unused in all chapters (`Sigmacg` and `Tfuel` appear only in nomenclature).
- **Concrete Fix:** Differentiate `Fop` vs `Fmat` (e.g., `upright(bold(F))` or `sf(F)` for discrete `Fmat`, matching `Dmat`/`Bmat`/`Hmat`), document missing symbols in `nomenclature-tables()`, and prune unused macros.

##### REV-053 — Wrong publication year for `carbajo2001` (`2002` vs `2001`) + missing `ORNL/TM-2000/351` entry
- **Severity:** Minor
- **Status:** Closed
- **Location:** [references.yml](file:///Users/ugo/Info_projet_perso/projects/atome/docs/references.yml#L478-L494) (cross-ref [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L30), [L34](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L34), [L47](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L47), [L50-L51](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ#L50-L51), [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md#L11))
- **Verbatim Quote:**
  ```yaml
  carbajo2001: ... date: 2002 ... doi: "10.1016/S0022-3115(01)00692-4" ... volume: "299" issue: "3"
  ```
- **Technical Analysis:** *J. Nucl. Mater.* 299(3), 181–198 (`10.1016/S0022-3115(01)00692-4`) was published in **2001** (and `05_thermal_hydraulics.typ:50` writes `(Carbajo et al., 2001; Lucuta et al., 1996)`, conflicting with the generated `2002` bibliography). Additionally, `05_thermal_hydraulics.typ:30,34,47,51` and `ROADMAP.md:11,91,184` cite `ORNL/TM-2000/351` (Popov et al., 2000) Eq./Table numbers without a corresponding bibliography entry.
- **Concrete Fix:** Change `carbajo2001` `date` to `2001` and add `popov2000` (`ORNL/TM-2000/351`) to `references.yml`.

---

#### Nit

##### REV-054 — Bibliography key-year vs `date` mismatches
- **Severity:** Nit
- **Status:** Closed
- **Location:** [references.yml](file:///Users/ugo/Info_projet_perso/projects/atome/docs/references.yml#L55-L63), [L449-L454](file:///Users/ugo/Info_projet_perso/projects/atome/docs/references.yml#L449-L454)
- **Verbatim Quote:** `gelbard1960` (`date: 1961`); `stewart2001` (`date: 2002`)
- **Technical Analysis:** `WAPD-T-1182` was published in 1961 and SIMAX 23(3) print year is 2002, creating minor key-vs-date dissonance.
- **Concrete Fix:** Align key names or add an explanatory note on online/print publication dates.

##### REV-055 — Unused variables in `template.typ`
- **Severity:** Nit
- **Status:** Closed
- **Location:** [template.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/common/template.typ#L7-L8)
- **Verbatim Quote:** `note-bar-color`, `note-fill`
- **Technical Analysis:** Both variables are defined and never referenced in `note-box` or elsewhere.
- **Concrete Fix:** Remove unused variables or wire them into `note-box` defaults.

---

## 5. Coverage & Verified-Clean Summary

All **20** source files under `docs/` (excluding this `REVIEW.md`) were read line-by-line and audited:

| # | File | Reviewer(s) | Major Equations / Sections Verified Clean |
| :-: | :--- | :--- | :--- |
| 1 | [main_physics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/main_physics.typ) | `physics-neutronics`, `api-roadmap-build` | Document metadata, abstract, nomenclature inclusion, chapter includes, `plos` bibliography block; compiles 33 pp. with 0 warnings. |
| 2 | [01_architecture.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/01_architecture.typ) | `physics-neutronics`, `physics-th` | SPX-1 3000 MWth / 1240 MWe start-up baseline (`190/168` IC/OC, `225` RB, `18` diluents, `294` reflectors, `21/3` CSD/DSD, 271-pin geometry, $p_{\text{pin}}/D=1.153$, $395/545^\circ\text{C}$, $16\,400\text{ kg/s}$), $A_{\text{hex}} = \frac{\sqrt{3}}{2}P_{\text{SA}}^2$, 5-hook multi-reactor contract. |
| 3 | [02_neutronics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/02_neutronics.typ) | `physics-neutronics` | ECCO-33 boundaries (`tab:ecco33`), 1D $\mathrm{P}_3$ streaming coefficients (`1`, `1/3, 2/3`, `2/5, 3/5`, `3/7`), canonical $\mathrm{SP}_3$ PDEs, $\times 5$-scaled SPD blocks (`P1a`), exact $\mathrm{P}_1$ recovery, kinetics parameters, adjoint operators & `P1b`, Marshak albedo BCs (`1/2, -3/8; -3/40, 21/40`). |
| 4 | [03_nuclear_data.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/03_nuclear_data.typ) | `physics-neutronics` | ENDF-6 MF/MT scope boundary, Bondarenko background cross-section units, annular pellet outer-surface mean chord length $\overline{\ell} = 2(R_{\text{fo}}^2-R_{\text{in}}^2)/R_{\text{fo}}$, Wigner–Bell–Dancoff rational equivalence, $\sqrt{T}$ Doppler interpolation, rod-tip coordinate $z_{\text{tip}} = H - z_{\text{CR}}^{\text{eff}}$. |
| 5 | [04_depletion.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/04_depletion.typ) | `physics-neutronics` | Bateman matrix units ($10^{-24}\text{ cm}^2/\text{b}\times\text{b}\times\text{cm}^{-2}\text{s}^{-1}=\text{s}^{-1}$), Metzler positivity & closed-chain conservation (`P2`), actinide chains (`23.5 min`, `2.36 d`), reactivity-weighted `IBG`/`EBG`/`BR`, $\lambda_{\text{Xe135}} = 2.1066\times 10^{-5}\text{ s}^{-1}$. |
| 6 | [05_thermal_hydraulics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/05_thermal_hydraulics.typ) | `physics-th` | SPX-1 energy balance ($3122.8\text{ MW}_{\text{th}}$ total vs $3000\text{ MW}_{\text{th}}$ active $\implies 3.93\%$ bypass); radial pin PDE & BCs; Carbajo MOX $k_{100}$ & Neumann–Kopp $c_{p,\text{MOX}}$; Kim 316 clad laws; Cheng–Todreas (1986) friction; Schad-Modified/Mikityuk/Ushakov/Lyon Nu; Fink–Leibowitz Na EOS (`673 K`/`823 K` verified). |
| 7 | [06_feedbacks.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/06_feedbacks.typ) | `physics-th` | Doppler (`K_D = -1135 pcm`), Na void (`+968/+853 pcm`, `+0.206 pcm/K`), axial expansion (`-0.186 pcm/K`), diagrid (`-0.992 pcm/K`), 316Ti CTE, and CRDL fuel-relative signs (`+L_DL*alpha_DL*dT - L_vessel*alpha_vessel*dT + H_0*eps_z`). |
| 8 | [07_validation.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_physics/07_validation.typ) | `physics-th` | Analytical $k_\infty$, slab/cylinder buckling, 3-nuclide Bateman ($7.55\times 10^{-15}$ vs RK4), analytical radial pin temperature, SPX Part I/II & Phénix EOL observables. |
| 9 | [main_numerics.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/main_numerics.typ) | `numerics-core`, `api-roadmap-build` | Consistent scope, notation, and parameters; compiles 29 pp. with 0 warnings. |
| 10 | [01_discretization.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/01_discretization.typ) | `numerics-core` | `RZ`/`Hex2D`/`HexZ` volumes & face areas, 6/24-triangle distances, 2D axial leakage, $\times 5$-scaled FVM balance, exact $2\times 2$ Marshak elimination ($K$, $\det K$, $H_{g,i,b}$, SPD `W H`, $\mathrm{P}_1$/reflective limits; verified initially in archival pre-M0 exact-rational checks and now proved in Rust `atome-kernel`). |
| 11 | [02_eigenvalue.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/02_eigenvalue.typ) | `numerics-core` | Down-scattering lower-triangular structure, reversed $g=G\to 1$ adjoint sweep, Wielandt eigenvalue update formula, unweighted Euclidean inner product, exact discrete transpose adjoint spectral equality & biorthogonality (`P4`). |
| 12 | [03_transients.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/03_transients.typ) | `numerics-core` | PRK projection ($\rho, \beta_{\text{eff}}, \Lambda, \zeta_i$), exact exponential-differencing weights $w_{i,0}, w_{i,1}$, Radau IIA / BDF-4 micro-stepping, variable-step BDF-2 coefficients $\alpha_0,\alpha_1,\alpha_2$ (archival pre-M0 exact-rational check; zero `.py` files exist in-repo). |
| 13 | [04_depletion_solver.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/04_depletion_solver.typ) | `numerics-core` | CRAM-14/16 PFD & IPF factorizations (archival pre-M0 exact-rational check; zero `.py` files exist in-repo), complex conjugate folding, symbolic permutation reuse, clamping warning & $\sim 1.05\text{ g/MWd}$ check. |
| 14 | [05_th_coupling.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/05_th_coupling.typ) | `numerics-core` | TDMA gap conductance $G_{\text{gap}}$ (with $R_{\text{fo}}/R_{\text{ci}}$ ratio), conservative enthalpy FVM (`@eq:na-fvm`), $D_{\text{ax}}$, global energy balance (`P5b`), momentum pressure-drop closure, Anderson Acceleration update algebra, transient PCQM–TH/CRDL coupling. |
| 15 | [06_api_software.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/06_api_software.typ) | `api-roadmap-build` | OxCaml module boundary concepts (`Units`, `Group_idx`, `Nuclide_id`, `Pipeline`), ZAI formula (`10000*Z + 10*A + M`), SoA/BSR/CSR Rust architecture. |
| 16 | [07_verification.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/sections_numerics/07_verification.typ) | `api-roadmap-build` | 10-row traceability matrix correspondence (save row 6 SPEC-02 column), Creusot `C1`–`C10` & `C12`–`C13` obligations, acceptance criteria alignment with SPEC-01 Ch. 7. |
| 17 | [ROADMAP.md](file:///Users/ugo/Info_projet_perso/projects/atome/docs/ROADMAP.md) | `api-roadmap-build` | Toolchain version pins match local host (`cargo-creusot 0.14.0-dev`, `nightly-2026-08-03`, `Why3 1.8.2+git`, `Z3 4.15.3`, `Alt-Ergo 2.6.2`, `CVC5 1.3.1`, OxCaml `5.4.0+ox`, `typst 0.15.1`), M0–M7b dependency structure. |
| 18 | [template.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/common/template.typ) | `api-roadmap-build` | Macros, typography (`Atkinson Hyperlegible Next`, `STIX Two`, `JuliaMono`), theorem/proof/contract boxes, page numbering. |
| 19 | [notation.typ](file:///Users/ugo/Info_projet_perso/projects/atome/docs/common/notation.typ) | `api-roadmap-build` | SI/nuclear conversion factors ($10^{-24}$, $10^{30}$, $1.602176634\times 10^{-19}$, $8.64\times 10^{10}$) and majority of physics macros. |
| 20 | [references.yml](file:///Users/ugo/Info_projet_perso/projects/atome/docs/references.yml) | `api-roadmap-build` | Valid Hayagriva YAML; all 46 entries cited across `main_physics.typ` and `main_numerics.typ` (0 unused, 0 missing). |

---

## 6. Prioritized Action Plan

### Must Fix Before Implementation (`Critical` + `Major` Blockers — 19 Items)

1. **Fix SPH equation & multi-group normalization (`REV-001`, `REV-002`):** Remove $\mu_{m,g}^{(k)}$ from `@eq:sph-definition`, specify Selengut/global normalization, add source-group column scaling $\mu_{m,g'}$ for scattering in `@eq:sph-transform`, and document $\mu_{m,g}\phi_{0,m,g}^{\text{hom}}$ reconstruction for depletion.
2. **Fix group condensation & power/fission-energy definitions (`REV-003`, `REV-004`, `REV-005`):** Replace $\ell \ge 1$ flux-moment denominators in `@eq:group-collapse` with $B_1$/$P_1$ current / $\phi_0$ weighting; unify `@eq:power-norm`, `@eq:decay-heat`, isotopic $(\kappa\Sigma_f)_g$ condensation, and capture-gamma accounting; correct $^{135}\text{Xe}$ fast capture cross-section to $10^{-2}\text{--}10^{-1}\text{ b}$.
3. **Fix TH numerical guards & unit conversions (`REV-006`, `REV-007`, `REV-029`):** Guard Lucuta $F_D(B,T) \equiv 1$ at $Bu=0$ (and small-$B$ asymptote); add $10^{-6}\text{ MPa/Pa}$ conversion in the sodium boiling alarm; include outer cladding half-cell resistance $\Delta r_{N_r}/(2 k_{\text{clad}})$ in TDMA $b_{N_r}$.
4. **Fix transient & eigensolver operators (`REV-027`, `REV-028`):** Include cell volume $V_k$ inside discrete $V_{\text{mat}}^{-1}$ across `@eq:pcqm-norm`–`@eq:direct-bdf2`; mandate $M^{-1}$-preconditioned GMRES and dynamic shift safeguarding in `@alg:wielandt`.
5. **Fix `NuclearDataBundle` v1.0 & Service A/B API contracts (`REV-030`, `REV-031`, `REV-032`, `REV-033`, `REV-034`):** Support self-shielded elastic/scattering $f$-factors, fix the within-group elastic diagonal formula, lock CSR orientation; add `lambda_sf_s_inv`, `sf_yields`, `LFP_*` ZAI encoding, escape/Dancoff data, aligned per-group $\kappa_g$, manifest metadata, and `macro_tables` $\mathrm{SP}_3$/transient datasets; make `ThermalHydraulicsModel::step_implicit` pure/rollback-safe; fix OxCaml `float#` vs `private float` signatures and Rust trait/newtype defects (`Copy`, `KgPerS`, `Result`, `EigenTol`, non-compounding expansion).
6. **Align verification, benchmark & CI claims (`REV-008`, `REV-035`, `REV-036`, `REV-049`):** Scope OECD/NEA carbide/metal cores to isothermal neutronics/burnup; scope $O(h^2,\Delta t^2)$ coupled MMS to conduction/zero-flow (or add 2nd-order channel stepping); qualify `C11`/`C6` as ghost `Real` + runtime `f64` guards, add $\Delta t_{\text{shape}} \le \Delta t_{\min}$ exit to `@alg:pcqm`, and fix `zsh` glob + `unsat` check in `ROADMAP.md:251`.

### Should Fix (`Minor` — 21 Items)

- **SPEC-01 Neutronics & Depletion (`REV-009`, `REV-010`, `REV-011`, `REV-012`, `REV-013`):** Clarify diagonal-only $B_z^2$ addition and $H$ in $\text{cm}$; unify $\vec{u}_f$ to $\text{cm}\cdot\text{s}^{-1}$; state $\nu \mapsto \nu/k_{\text{eff}}$, adjoint Marshak BCs, and $\hat{\phi}_{0,g}$ inner-product notation; clarify ANS-5.1 common-exponent refit; add $(8.64\times 10^{10})^{-1}$ to `@eq:burnup` and $(n,n')$/$(n,3n)$ to `@eq:bateman-entries`.
- **SPEC-01 TH, Feedbacks & Geometry (`REV-014`, `REV-015`, `REV-016`, `REV-017`, `REV-018`):** Complete subassembly geometry ($A_c$, $N_{\text{pin,RB}}$, $H_w$, diluents/reflectors, axial blanket $\mathrm{UO}_2$); add MOX $T_{\text{melt}}$ limit; complete Ross–Stoute inputs and cylindrical $h_r$; fix `V_("cell",0)` typo and combined $(1+\epsilon_z)(1+\epsilon_r)^2$ dilution; define $\overline{T}_{\text{out}}$ mass-flow weighting, ACLP/bowing scope, and secant CTE integration.
- **SPEC-02 Numerics & V&V (`REV-037`, `REV-038`, `REV-039`, `REV-040`, `REV-041`, `REV-042`, `REV-043`, `REV-044`):** Distinguish $\hat{\phi}_{0,g}$ in FVM continuity; fix Trigonal-$Z$ normal wording & transverse leakage closure; state $\Sigma_{r,g} > 0$ in $M_{gg}$ and couple upscatter tol to $\eta_{\text{in}}$; normalize fission operators by $1/k_0$ at transient start; complete `@eq:direct-bdf2` RHS and $r < 1+\sqrt{2}$ bounds; clarify CRAM LU reuse scope & `LE/QI` $n=0$ fallback; specify `Hex2D` axial power mapping, Anderson scaling, $k\ge 1$ guard, and fixed-point residual check; harmonize `07_verification.typ` vs `ROADMAP.md` tolerances, $T_{\text{irr}}\to\infty$ null transient, and SPEC-02 $\sigma_0$ interpolation section.
- **`ROADMAP.md`, `notation.typ` & `references.yml` (`REV-050`, `REV-052`, `REV-053`):** Fix `P1b` description, M0 `REVIEW.md` text, and repo layout tree in `ROADMAP.md`; separate `Fop` vs `Fmat` symbols, document missing nomenclature symbols, and prune unused macros in `notation.typ`; fix `carbajo2001` year (`2001`) and add `popov2000` (`ORNL/TM-2000/351`) in `references.yml`.

### Polish / Nit (`Nit` — 15 Items)

- **SPEC-01 (`REV-019`, `REV-020`, `REV-021`, `REV-022`, `REV-023`, `REV-024`, `REV-025`, `REV-026`):** Remove `#[]` around `@nobre2026_endf81` (`REV-019`); state `@eq:sqrt-t-doppler` clamping (`REV-020`); clarify reactor-wide `R_("fiss,tot")` (`REV-021`); note quasi-steady $\partial\dot{m}/\partial z = 0$ in `@eq:na-mass` (`REV-022`); clarify transient $q'''$ bracket in `@eq:volumetric-power` (`REV-023`); add $10^{-30}$ factor in $N_{\text{Na}}$ and rename gravity `g` (`REV-024`); specify axial stretching plenum behavior (`REV-025`); note $\times 5$ factor and negligible $(n,2n)$ in `07_validation.typ` (`REV-026`).
- **SPEC-02 (`REV-045`, `REV-046`, `REV-047`, `REV-048`):** Use $|\ln(r_f/r_i)|$ & clarify $W g_{\text{MMS}}$ in `01_discretization.typ` (`REV-045`); add `expm1`/Taylor note for small $\tau_i$ (`REV-046`); note inner EOS iteration in `@eq:na-fvm` (`REV-047`); label SHA-256 placeholder in `06_api_software.typ` (`REV-048`).
- **`ROADMAP.md` & Common (`REV-051`, `REV-054`, `REV-055`):** Cite `Eqs. 7.1–7.2` and standardize `CRAM-14/16` in `ROADMAP.md` (`REV-051`); align/annotate `gelbard1960`/`stewart2001` dates in `references.yml` (`REV-054`); clean up unused `note-bar-color`/`note-fill` in `template.typ` (`REV-055`).
