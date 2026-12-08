# Code Review — Implementation Audit (Milestone M4: CRAM Depletion & Burnup Coupling)

**Scope:** Adversarial review of the Milestone 4 implementation against [ROADMAP.md](ROADMAP.md#L169-L182), `ATOME-SPEC-01` §4 ([04_depletion.typ](sections_physics/04_depletion.typ)) and `ATOME-SPEC-02` §4 ([04_depletion_solver.typ](sections_numerics/04_depletion_solver.typ)):

- `atome-kernel`: [bateman.rs](../service_b/crates/atome-kernel/src/bateman.rs) (`C9`, 262 LOC), [cram_ctrl.rs](../service_b/crates/atome-kernel/src/cram_ctrl.rs) (`C10`, 113 LOC), and the new Kani harnesses in [lib.rs](../service_b/crates/atome-kernel/src/lib.rs#L992-L1028).
- `atome-depletion` (2,664 LOC of source): [bateman.rs](../service_b/crates/atome-depletion/src/bateman.rs), [cram.rs](../service_b/crates/atome-depletion/src/cram.rs), [sparse_lu.rs](../service_b/crates/atome-depletion/src/sparse_lu.rs), [c64.rs](../service_b/crates/atome-depletion/src/c64.rs), [coupling.rs](../service_b/crates/atome-depletion/src/coupling.rs), [metrics.rs](../service_b/crates/atome-depletion/src/metrics.rs), and [lib.rs](../service_b/crates/atome-depletion/src/lib.rs). Tests: [m4_depletion.rs](../service_b/crates/atome-depletion/tests/m4_depletion.rs) (1,506 LOC, 7 tests).
- `atome-neutronics`: `ShieldedMicroXs` and `evaluate_cell_shielded_micro_xs` in [xs.rs](../service_b/crates/atome-neutronics/src/xs.rs#L811) (+173 LOC).
- `atome-cli`: `deplete-demo` ([lib.rs](../service_b/crates/atome-cli/src/lib.rs#L700-L1168)).

**Snapshot:** Uncommitted working tree on `main` (HEAD `52d86c4`), 2026-12-08 around 21:45 CET. The `atome-depletion` sources were last modified at 21:22, before every test and probe below. A parallel session was editing other files during this review:
- CLI `report-assets`, `docs/main_results.typ` and `docs/results/`;
- `atome-viz` heatmaps;
- CI scripts;
- the test and proof counts in README, ROADMAP and OVERVIEW.

Those edits are out of scope, except for `deplete-demo` and the M4 status claims.

**Ledger note:** The M0–M3 implementation audit (`IMP-*`) remains in git history (`git show HEAD:docs/REVIEW.md`). The spec ledger is [REVIEW_SPEC.md](REVIEW_SPEC.md). This file tracks M4 only: `M4-Mxx` (Major), `M4-mxx` (Minor), `M4-Nxx` (Nit).

---

## 1. Verified Baseline Checks

| Check | Result | Observed Details |
|---|---|---|
| `cargo test -p atome-depletion` (debug, then `--release --locked`) | **PASS** | `7/7` (0.47 s debug; 0.06 s release, re-run at 21:44 on the current tree) |
| `cargo test --workspace` | **PASS** (at 21:27) | `63/63`. README and ROADMAP now say `64` after the parallel CLI edits; not re-run on the moving tree |
| `cargo fmt -p atome-depletion -p atome-kernel -- --check` | **PASS** | Clean |
| `cargo clippy -p atome-depletion --all-targets --locked -- -D warnings` | **PASS** | `0` warnings |
| `cargo creusot --replay -p atome-kernel` | **PASS** | `Proved (95 files)`, including the 9 new `bateman` and 4 `cram_ctrl` sessions under [service_b/verif/](../service_b/verif) |
| `cargo kani -p atome-kernel --harness check_bateman_clamp_f64 --harness check_cram_substep_f64` | **PASS** | `2/2` harnesses; `0/321` and `0/297` checks failed (Kani 0.68.0, CBMC 6.11.0). The other 23 harnesses were not re-run |
| CRAM coefficient audit: exact rational arithmetic on the stored constants, 422 points over z ∈ {0} ∪ [−10¹⁵, −10⁻⁶] | **PASS** | See [§7](#7-verified-correct-no-change-needed) |
| Scratch probe crate (path dependencies on the M4 crates, built outside the repo) | **5 probes** | P1–P5, see [§9](#9-reproduction-notes-scratch-probes) |

---

## 2. Executive Summary & M4 Gate Matrix

The numerical core of M4 is sound and carefully built:

- CRAM-14 and CRAM-16 in both IPF and PFD forms, with correct constants.
- A Gilbert–Peierls complex sparse LU, with each pole's factorization reused across substeps.
- A correctly weighted fourth-order commutator-free Magnus integrator (CF4) under the CE/LI and LE/QI predictor-corrector schemes.
- Clean handling of spontaneous fission (SF), isomeric branching and fission-yield interpolation in the Bateman assembly.
- `C9` validators guarding every assembled and combined matrix.

The probes confirm CRAM-16 per-nuclide accuracy of ≤ 2.6e-15 on the stiffness-10¹² chain. They also confirm coupled convergence orders of **1.98** (CE/LI) and **3.00** (LE/QI) at N = 16→32.

The defects sit in the physics bookkeeping on top of that core, and in the gates:

- LFP mode overcounts lumped fission-product production by about 2.5× ([M4-M01](#m4-maj-01)).
- The breeding ratio comes out as **−0.05 at BOL** for any explicit U-239/Np-239 chain ([M4-M02](#m4-maj-02)).
- Automatic poison substepping skips start-up, yet turns a 30-day thermal step into **720 flux solves** ([M4-M03](#m4-maj-03)).
- Two roadmap gates are checked by tests that cannot fail for the property the roadmap states ([M4-M04](#m4-maj-04)).

**Totals: 0 Critical, 4 Major, 10 Minor, 3 Nit.** M4 should not be labelled "verified" until the four Major findings are closed ([M4-m10](#m4-min-10)).

| M4 Item (ROADMAP) | Evidence | Status |
|---|---|---|
| Bateman matrix from `NuclearDataBundle`; SF yields; σ_dest kept separate from Σ_a | Builder test covers: λ_SF not double counted, 0.75/0.25 isomeric split, ln(E) yield weight 0.5, zero-density daughters shielded | **Done**, with open [M4-M01](#m4-maj-01), [M4-m02](#m4-min-02), [M4-m03](#m4-min-03) |
| Substepped CRAM-14/16 (`IPF` default, `PFD` option), cached LU, `rayon` | Constants verified (§7); LU reused across `m_sub`; rayon output = sequential to < 1e-14 | **Done**; ordering reuse partial ([M4-m07](#m4-min-07)) |
| AMD/COLAMD ordering | Custom minimum-degree ordering (clique cap 48); beats natural ordering in the test | **Deviation** ([M4-m07](#m4-min-07)) |
| CE/LI and LE/QI predictor-corrector | CF4 weights correct; coupled to the M3 SP3 solver; LE/QI falls back to CE/LI after `reset_history` | **Done** |
| Xe/Sm chains | Te/I/Xe and Nd/Pm/Sm chains; cumulative yields auto-selected for reduced chains | **Done** |
| Automatic > 50 pcm poison substepping | Triggered on the poison worth present at BOC; estimator ignores zone volumes | **Not to spec** ([M4-M03](#m4-maj-03)) |
| Lumped LFP mode | Cumulative yields summed along decay chains; mapping keyed by product only | **Defective** ([M4-M01](#m4-maj-01)) |
| IBG, EBG, BR, Bu | Bu and HM mass correct; fissile production counted at precursor decay | **Defective at BOL** ([M4-M02](#m4-maj-02)) |
| Gate: 3-nuclide chain < 1e-12 ‖N(0)‖₂, extended precision, stiffness 10¹² | Test passes against an `f64` closed form; the norm metric cannot see the stiff nuclide (P1) | **Partial** ([M4-M04](#m4-maj-04)) |
| Gate: I-135/Xe-135 post-shutdown peaking < 1e-8 | CRAM-16 < 1e-12; CRAM-14 < 1e-8 | **Pass** |
| Gate: closed chain < 1e-13 over 10⁷ s; HM ≈ 1.05 g/MWd | CRAM run on a hand-written 4×4 generator, not an assembled chain; HM within 5 % | **Partial** ([M4-M04](#m4-maj-04)) |
| Gate: CE/LI O(Δt²) and LE/QI O(Δt³), coupled with M3 | Passes; the CE/LI check passes by a 0.01 margin; P5 measures 1.98 and 3.00 | **Pass**, fragile threshold ([M4-m05](#m4-min-05)) |
| `C9` (`bateman`) | Index validators proven and used; N_k ≥ 0 and clamp accounting proven on `Real`; `f64` clamp Kani-checked for n = 2 | **Pass with caveat** ([M4-m08](#m4-min-08)) |
| `C10` (`cram_ctrl`) | Counting model and a `Real` lemma; the `f64` guard is Kani-checked | **Pass with caveat** ([M4-m08](#m4-min-08)) |

---

## 3. Critical Findings

None.

---

## 4. Major Findings (`M4-M01` – `M4-M04`)

<a id="m4-maj-01"></a>
- **M4-M01 · Major · Bateman/LFP · LFP mode overcounts lumped fission-product production (cumulative yields summed along decay chains)**
  - **Component & Lines:** [bateman.rs](../service_b/crates/atome-depletion/src/bateman.rs#L83-L104) (`should_use_cumulative_yield`; `is_lfp_zai(product_zai) → true` at [L94](../service_b/crates/atome-depletion/src/bateman.rs#L94)); `resolve_target` at [L187-L194](../service_b/crates/atome-depletion/src/bateman.rs#L187-L194); yield selection at [L294-L303](../service_b/crates/atome-depletion/src/bateman.rs#L294-L303); option docs at [L37-L42](../service_b/crates/atome-depletion/src/bateman.rs#L37-L42).
  - **Spec Reference:** LFP mode, [04_depletion.typ](sections_physics/04_depletion.typ#L58): lumps "constructed from cumulative yields (MF=8/MT=459) to preserve macroscopic capture per fission", actinide-specific (`LFP_U235`, `LFP_U238`, `LFP_Pu239`, `LFP_Pu241`).
  - **Evidence & Impact:**
    - When `lfp_mapping` routes a raw fission-product ZAI into an LFP, `resolve_target` returns the LFP ZAI. `should_use_cumulative_yield(LFP)` then returns `true`, so the **cumulative** yield of every mapped product is added to the LFP row.
    - A cumulative yield counts the same fragment once for each member of its decay chain.
    - Probe P2 uses the repo test's own A = 135 yields (independent/cumulative): Te-135 0.032/0.032, I-135 0.029/0.061, Xe-135 0.002/0.063. Mapping all three into one LFP gives **0.156 LFP atoms per fission**, against **0.063** fragments actually born (×2.48). With `auto_poison_cumulative = false` the result is the correct 0.063.
    - With full ENDF yield sets (4–6 members per mass chain), the LFP inventory and its capture would be inflated 3–5×.
    - The repo test sets cumulative = independent for its LFP-mapped I-135 ([m4_depletion.rs](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L826-L828)), so it cannot detect this.
    - `lfp_mapping: HashMap<u32, u32>` is keyed by product ZAI only. It therefore cannot send U-235 fragments to `LFP_U235` and Pu-239 fragments to `LFP_Pu239`, as the spec requires.
  - **Fix:**
    - For LFP-mapped products, use **independent** yields. Their sum equals the fragments born, and decays between mapped members become self-loops, which the `dst_row != j` check already skips. Alternatively, use cumulative yields only for chain-terminal (stable) members.
    - Key the mapping per parent actinide: `(parent ZAI, product ZAI) → LFP`.
    - Add a test with cumulative ≠ independent yields asserting that the LFP yield equals 2 minus the independent yields of tracked products.

<a id="m4-maj-02"></a>
- **M4-M02 · Major · Breeding metrics · Fissile production is credited at precursor decay, so BOL breeding metrics are wrong for explicit U-239/Np-239 chains**
  - **Component & Lines:** [metrics.rs](../service_b/crates/atome-depletion/src/metrics.rs#L144-L186): production is counted only for decays into weighted fissile daughters, or transmutations whose direct target is fissile.
  - **Spec Reference:** `eq:breeding-gain` / `eq:breeding-ratio` ([04_depletion.typ](sections_physics/04_depletion.typ#L35-L39)), Waltar convention; Superphénix BR ≈ 1.15–1.24.
  - **Evidence & Impact:**
    - Pu-239 production is credited only through `λ_Np239 · N_Np239`. U-238 (n,γ) → U-239 has weight 0.
    - Fresh fuel has N_Np239 = 0, so fissile production is zero at BOL.
    - Probe P4 uses an explicit chain U-238 → U-239 → Np-239 → Pu-239 with the repo test's core/blanket data:
      - **BOL:** IBG = −1.048, EBG = 0.000, **BR = −0.048**.
      - **After 30 d** (Np-239 at equilibrium): IBG = −0.377, EBG = +0.574, BR = 1.198.
      - U-238 captures / R_fiss,tot are 0.667 (core) and 0.575 (blanket) at both times; crediting them gives BR ≈ 1.19 at BOL.
    - The metric also lags any composition change by the Np-239 half-life (2.36 d), for example in blanket assemblies after reload.
    - The repo test and `deplete-demo` both use a direct U-238(n,γ) → Pu-239 proxy ([m4_depletion.rs](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L794), [cli lib.rs](../service_b/crates/atome-cli/src/lib.rs#L717-L719)), which hides the problem. Real explicit-mode bundles (the production default) carry U-239 and Np-239.
  - **Fix:**
    - Credit production when atoms enter the short-lived precursor group of a fissile nuclide. Propagate weights back through decays with T½ below a cutoff (e.g. 30 d): w_eff(Np-239) = w(Pu-239), w_eff(U-239) = w_eff(Np-239).
    - Count precursor losses other than decay as destruction, and stop crediting the precursor decay itself.
    - State the convention in the spec.
    - Add a test asserting that BR from an explicit precursor chain at BOL matches BR at precursor equilibrium within 1e-3.

<a id="m4-maj-03"></a>
- **M4-M03 · Major · Burnup coupling · Automatic Xe/Sm substepping fires on the wrong condition, and its estimator is not a core-wide worth**
  - **Component & Lines:** estimator in [coupling.rs](../service_b/crates/atome-depletion/src/coupling.rs#L409-L459) (reaction rates at [L444](../service_b/crates/atome-depletion/src/coupling.rs#L444)); trigger at [L520-L541](../service_b/crates/atome-depletion/src/coupling.rs#L520-L541).
  - **Spec Reference:** [04_depletion_solver.typ](sections_numerics/04_depletion_solver.typ#L70): above 50 pcm of poison worth, use "fine 1–2 h predictor-corrector substeps **during initial start-up or power ramps**".
  - **Evidence & Impact:**
    1. **Start-up is missed.** The trigger uses the worth present at BOC. Fresh fuel has Xe = Sm = 0, so the estimate is 0 pcm and no substeps are taken during the very transient the spec targets. Probe P3: a fresh-fuel 2-day step gives `0.0 pcm`, 1 substep.
    2. **Steady state explodes in cost.** At Xe/Sm equilibrium the worth stays above 50 pcm permanently, so every long step is cut into 2-h pieces. Probe P3: a 30-day step gives `4982.8 pcm`, **360 substeps and 720 neutronics solves** (instead of 2).
    3. **The estimator is not a worth.**
       - It sums reaction-rate densities N·σ·φ (per cm³) over zones with no zone volumes, so a small zone weighs as much as a large one.
       - It treats σ_dest, which includes fission and (n,2n), as absorption.
       - It returns 1e5 × an absorption fraction, not a Δρ.
       - It cannot detect power ramps, because power normalization happens inside the callback.
    4. **The estimator is never exercised.** The only test injects `poison_worth_pcm: Some(250.0)` ([m4_depletion.rs](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L724)), and `deplete-demo` passes `Some(0.0)` ([cli lib.rs](../service_b/crates/atome-cli/src/lib.rs#L1061)).
  - **Fix:**
    - Decide *whether* fine substeps apply from the **equilibrium** poison worth (from N_Xe^eq = (γ_I + γ_Xe) Σ_f φ / (λ_Xe + σ_Xe φ), and likewise for Sm), not the instantaneous one.
    - Decide *when* from events: start-up, power change, or `reset_history`. Apply fine substeps only within a transient window (about 3 × T½(Xe), 30–50 h), then return to macro steps.
    - Add zone volumes to the estimator, and either compute an importance-weighted worth or rename the result to an absorption fraction.
    - Add tests with `poison_worth_pcm: None` covering start-up, equilibrium and a power ramp.

<a id="m4-maj-04"></a>
- **M4-M04 · Major · Verification gates · Two M4 gate tests do not exercise the property the roadmap states**
  - **Component & Lines:** 3-nuclide chain test in [m4_depletion.rs](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L392-L456); closed-chain test at [L735-L776](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L735-L776).
  - **Spec Reference:** [ROADMAP.md](ROADMAP.md#L179) (extended-precision reference, < 1e-12 ‖N(0)‖₂, stiffness 10¹²); [ROADMAP.md](ROADMAP.md#L181) (closed decay/capture chains); closed-chain identity Σ_k A_kj = 0 in [04_depletion.typ](sections_physics/04_depletion.typ#L25).
  - **Evidence & Impact:**
    - **3-nuclide chain.**
      - The reference is the `f64` closed form, not extended precision. It happens to be well-conditioned here.
      - The metric is normalized by ‖N(0)‖₂, which makes it blind to the stiff nuclide: N₂/‖N(0)‖ = 8.0e-13 and N₃/‖N(0)‖ = 6.9e-7 at Δt = 100 s. A solver returning **N₂ = 0 scores 8.0e-13 < 1e-12 and passes** (P1).
      - The actual per-nuclide errors are excellent (CRAM-16 IPF ≤ 2.6e-15, CRAM-14 ≤ 1.7e-13); the test just does not show them.
    - **Closed chain.**
      - The test builds a 4×4 generator by hand and never assembles a chain from `NuclearDataBundle`.
      - So the column-sum identity of `assemble_bateman_from_micro_xs` is untested. It can fail silently, because reaction ids without daughters and residual destruction channels drop atoms ([M4-m03](#m4-min-03)).
  - **Fix:**
    - Compute the 3-nuclide reference in extended precision (double-double, or a checked-in table generated offline at 50 digits) and assert per-nuclide relative errors (e.g. < 1e-12 for CRAM-16 IPF and < 1e-11 for CRAM-14).
    - Add a closed chain assembled from a bundle, with decay branching, (n,γ), (n,2n) and isomeric ratios. Assert |Σ_k A_kj| ≤ 1e-15 |A_jj| and atom drift < 1e-13.

---

## 5. Minor Findings (`M4-m01` – `M4-m10`)

<a id="m4-min-01"></a>
- **M4-m01 · Minor · API · The `DepletionEngine` path (`CramDepletionEngine`) silently differs from `BurnupStepper`**
  - **Component & Lines:** `BatemanBuilder` impl in [bateman.rs](../service_b/crates/atome-depletion/src/bateman.rs#L489-L515); `deplete_zone` in [coupling.rs](../service_b/crates/atome-depletion/src/coupling.rs#L297-L382).
  - **Evidence & Impact:**
    - (a) `assemble_csr` evaluates self-shielding with the frozen `zone_initial_densities` ([L510](../service_b/crates/atome-depletion/src/bateman.rs#L510)). `BurnupStepper` uses the current densities.
    - (b) Temperature comes from `th.t_eff[zone_id]`, which conflates the thermal-hydraulics index with the depletion-zone index. It silently falls back to `t_eff[0]` or **600 K** ([L506](../service_b/crates/atome-depletion/src/bateman.rs#L506)).
    - (c) The snapshot contract is undocumented. CE/LI and LE/QI interpolate across `[t_0, t_1]` of the last snapshots ([L371](../service_b/crates/atome-depletion/src/coupling.rs#L371)) but integrate over `dt_s`, with no check that `dt_s == t_1 − t_0`. A caller passing a history of past fluxes gets an operator lagged by one step.
    - The test feeds two identical snapshots ([m4_depletion.rs](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L1479-L1490)), so none of this is exercised.
  - **Fix:** Pass densities (or a `ZoneState`) through the trait. Require an explicit zone-to-thermal-hydraulics mapping and return an error instead of falling back to 600 K. Assert `|dt_s − (t_1 − t_0)| ≤ ε·dt_s`, and document that the last snapshot is the end-of-step (predicted) flux.

<a id="m4-min-02"></a>
- **M4-m02 · Minor · Bateman yields · Yield-mode selection can double count, or silently drop precursor feed**
  - **Component & Lines:** [bateman.rs](../service_b/crates/atome-depletion/src/bateman.rs#L83-L104).
  - **Evidence & Impact:**
    - `YieldMode::Cumulative` applies cumulative yields to *every* product, even when its precursors are tracked. With Te-135 and I-135 both tracked, I-135 receives 0.061 directly plus the Te-135 decay feed: a double count.
    - Auto mode only corrects I-135 (when Te-135 is absent) and Pm-149 (when Nd-149 is absent). Tracking Xe-135 without I-135, or truncating any decay chain, silently loses the precursor feed.
  - **Fix:** For each tracked product, use its cumulative yield minus the cumulative yields of its tracked precursors (OpenMC-style chain reduction). Otherwise, reject `Cumulative` mode when precursors are tracked, and warn on tracked fission products with untracked precursors.

<a id="m4-min-03"></a>
- **M4-m03 · Minor · Bateman assembly · Reaction channels without daughters lose atoms silently**
  - **Component & Lines:** [bateman.rs](../service_b/crates/atome-depletion/src/bateman.rs#L236-L263) (`_ => 0.0` at [L254](../service_b/crates/atome-depletion/src/bateman.rs#L254)); [metrics.rs](../service_b/crates/atome-depletion/src/metrics.rs#L172-L179); residual terms in [xs.rs](../service_b/crates/atome-neutronics/src/xs.rs#L913-L917) summed into `sigma_dest` at [L936-L937](../service_b/crates/atome-neutronics/src/xs.rs#L936-L937); bundle validation in [atome-data lib.rs](../service_b/crates/atome-data/src/lib.rs#L864-L880).
  - **Spec Reference:** `eq:bateman-entries` includes σ_(n,n′), j→k ([04_depletion.typ](sections_physics/04_depletion.typ#L15)).
  - **Evidence & Impact:**
    - Bundle validation checks only shapes and target ZAIs, so `rx_id = 4` ((n,n′) per the code comment) and any `rx_id ≥ 6` are accepted. They then contribute 0 to the matrix and to the metrics.
    - `sigma_dest` also includes the `other_abs` and `other_dest` residuals, which have no daughter, so those atoms vanish.
    - Whenever the data carry these channels, the closed-chain identity breaks.
  - **Fix:** Either implement σ_(n,n′) (add a `ShieldedMicroXs` field) or reject unknown `rx_id` at load. Add a debug check of the per-column balance (excluding fission terms), and cover it in the bundle-assembled conservation test ([M4-M04](#m4-maj-04)).

<a id="m4-min-04"></a>
- **M4-m04 · Minor · Diagnostics · The relative-clamp warning threshold is never surfaced**
  - **Component & Lines:** `exceeds_warn_threshold` in [kernel bateman.rs](../service_b/crates/atome-kernel/src/bateman.rs#L209-L262), merged in [coupling.rs](../service_b/crates/atome-depletion/src/coupling.rs#L204-L217); `BurnupStepStats` at [L396-L407](../service_b/crates/atome-depletion/src/coupling.rs#L396-L407).
  - **Spec Reference:** [04_depletion_solver.typ](sections_numerics/04_depletion_solver.typ#L52) ("raising a warning if relative clamped density exceeds 1e-10").
  - **Evidence & Impact:** The flag is computed and merged, but nothing logs or returns it. `BurnupStepStats` exposes only `max_rel_clamped`, and the CLI ignores that too.
  - **Fix:** Add a warning count or flag to `BurnupStepStats`, print it in the CLI, and test it with a deliberately non-Metzler matrix.

<a id="m4-min-05"></a>
- **M4-m05 · Minor · Tests · Fragile convergence threshold; poison and breeding tests are indirect**
  - **Component & Lines:** convergence assertions in [m4_depletion.rs](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L1218-L1259); injected poison worth at [L724](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L724); breeding assertions at [L932-L942](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L932-L942).
  - **Evidence & Impact:**
    - The CE/LI order is asserted only between N = 4 and N = 8. The measured value is **1.91 against a 1.90 threshold** (P5); the asymptotic value is 1.98 at 16→32. LE/QI measures 2.94 against 2.85.
    - The breeding test asserts BR = 1 + IBG + EBG (a definition), EBG > 0 and BR > 1, and nothing numeric.
  - **Fix:** Fit the order over N = 8/16/32 by least squares, with thresholds of 1.85 and 2.8. Add a hand-computed IBG/EBG case, and the poison-estimator tests from [M4-M03](#m4-maj-03).

<a id="m4-min-06"></a>
- **M4-m06 · Minor · Coupling · The Metzler guard and its fallback in the CF4 path are ineffective and misdocumented**
  - **Component & Lines:** [coupling.rs](../service_b/crates/atome-depletion/src/coupling.rs#L143-L165) (tolerance at [L149](../service_b/crates/atome-depletion/src/coupling.rs#L149)), [L196-L245](../service_b/crates/atome-depletion/src/coupling.rs#L196-L245), [L689-L699](../service_b/crates/atome-depletion/src/coupling.rs#L689-L699).
  - **Evidence & Impact:**
    - The tolerance is 1e-14 · max|A_ij|. With λ = 1e5 s⁻¹ in the chain (within the spec range), negative off-diagonals up to 1e-9 s⁻¹ pass. That is the size of a 1-barn reaction rate at 1e15 n/cm²/s.
    - For CE/LI, the CF4 exponents reduce exactly to 5/12·A_n + 1/12·A_pred and 1/12·A_n + 5/12·A_pred, which are always Metzler. The fallback can never trigger there.
    - For the LE/QI corrector, the Lagrange weight on A_{n−1} is negative on (t_n, t_{n+1}). The "convex midpoint" fallback therefore does **not** guarantee non-negative weights, contrary to the comment at [L228](../service_b/crates/atome-depletion/src/coupling.rs#L228). It is also only second order, so it silently degrades LE/QI's O(Δt³).
    - `n_quad_substeps` values below 8 are silently raised to 8.
  - **Fix:** Form the CE/LI exponents directly with the 5/12–1/12 weights. Check signs relative to each entry's reaction-rate scale, or drop the guard and rely on clamp accounting. Fix the comment, and log when the fallback runs.

<a id="m4-min-07"></a>
- **M4-m07 · Minor · Performance/spec · The symbolic ordering is not reused in the predictor-corrector path, and "AMD" is a minimum-degree heuristic**
  - **Component & Lines:** `cram_expm_vec` calls `factorize(…, None)` in [cram.rs](../service_b/crates/atome-depletion/src/cram.rs#L375-L384); call sites in [coupling.rs](../service_b/crates/atome-depletion/src/coupling.rs#L202-L203) and [L237](../service_b/crates/atome-depletion/src/coupling.rs#L237); `compute_amd` in [sparse_lu.rs](../service_b/crates/atome-depletion/src/sparse_lu.rs#L38-L123).
  - **Spec Reference:** [04_depletion_solver.typ](sections_numerics/04_depletion_solver.typ#L31-L32): permutation computed "once at solver initialization"; time-varying quadrature substeps "re-factorize numerically while reusing P_perm".
  - **Evidence & Impact:**
    - Every `cram_expm_vec` call recomputes the ordering. `integrate_time_varying_bateman` makes 2 such calls per zone per step (at least 8 in the fallback, and ×360 under poison substepping).
    - `BurnupStepper::shared_ordering` is passed only to the CE predictor.
    - `compute_amd` is a minimum-degree heuristic with a clique cap of 48, not AMD or COLAMD as the spec and OVERVIEW say.
  - **Fix:** Pass `Option<&SymbolicOrdering>` through `integrate_time_varying_bateman` and `cram_expm_vec`. Rename the function `compute_min_degree`, or update the spec wording.

<a id="m4-min-08"></a>
- **M4-m08 · Minor · Verification · C9/C10 prove models; the running `f64` code is covered by bounded Kani harnesses**
  - **Component & Lines:** [kernel bateman.rs](../service_b/crates/atome-kernel/src/bateman.rs#L122-L190), [cram_ctrl.rs](../service_b/crates/atome-kernel/src/cram_ctrl.rs#L50-L91), [lib.rs](../service_b/crates/atome-kernel/src/lib.rs#L992-L1028).
  - **Spec Reference:** [ROADMAP.md](ROADMAP.md#L176-L177).
  - **Evidence & Impact:**
    - **C9:** N_k ≥ 0 and the clamp accounting are proven on `Real`/`Seq<Real>`. `clamp_nuclide_densities_f64` is `cfg(not(creusot))` and is covered by `check_bateman_clamp_f64` for 2-element arrays (PASS in this review).
    - **C10:** The loop proof in `cram_schedule_step_count` is never called by `cram.rs`, only by a kernel unit test. The runtime h > 0 guard is Kani-checked for dt ∈ [1e-6, 1e9] and m_sub ∈ [1, 64] (PASS).
    - The `validate_bateman_*` validators are genuinely enforced on every assembled and combined matrix.
  - **Fix:** Reword C9/C10 in the roadmap as "Real model + bounded Kani on f64", or drive the CRAM loops through the verified schedule. Extend the clamp harness to lengths up to 4.

<a id="m4-min-09"></a>
- **M4-m09 · Minor · CLI · `deplete-demo` writes placeholder thermal-hydraulics telemetry into report data, and solves the flux three times per step**
  - **Component & Lines:** [cli lib.rs](../service_b/crates/atome-cli/src/lib.rs#L1037-L1047), [L1002](../service_b/crates/atome-cli/src/lib.rs#L1002); output in `docs/results/deplete_demo/timeseries.csv`.
  - **Evidence & Impact:**
    - `t_fuel_max_k = temps[0]` (a constant 900 K), `t_clad_max_k = t_na_max_k = temps[1]`, `min_boil_margin_k = 450.0` and `power_rel = 1.0` are inputs, not computed values (there is no thermal-hydraulics until M5). They nonetheless feed the new `ATOME-REPORT-01` CSVs.
    - Each step calls `solve_state` itself, and the stepper then makes its own BOC and predictor solves: three eigensolves where two would do.
  - **Fix:** Write NaN, or leave the thermal-hydraulics columns empty, until M5. Reuse the stepper's BOC evaluation.

<a id="m4-min-10"></a>
- **M4-m10 · Minor · Docs · Status claims are ahead of verification**
  - **Component & Lines:** [README.md](../README.md#L5), [ROADMAP.md](ROADMAP.md#L261), and the `atome-depletion` bullet in [OVERVIEW.md](OVERVIEW.md) ("AMD/Gilbert–Peierls", "auto Xe/Sm > 50 pcm substepping", "LFP mapping").
  - **Evidence & Impact:**
    - The docs say "M0–M4 implemented and verified" and advertise features that have open Major findings ([M4-M01](#m4-maj-01)–[M4-M03](#m4-maj-03)) or only partially met gates ([M4-M04](#m4-maj-04)).
    - The docs now say 64 Service B tests; 63 passed at 21:27, and a test has since been added in the parallel CLI edits.
  - **Fix:** Label M4 "implemented; verification open (REVIEW.md M4-*)" until the Major findings close, and recount tests at commit time.

---

## 6. Nits (`M4-N01` – `M4-N03`)

<a id="m4-nit-01"></a>
- **M4-N01 · Nit · CRAM provenance:**
  - The doc comment ([cram.rs](../service_b/crates/atome-depletion/src/cram.rs#L4-L5)) cites Pusa 2012 Table 1, which gives the PFD form only. The CRAM-14 IPF residues ([L43-L64](../service_b/crates/atome-depletion/src/cram.rs#L43-L64)) are derived from it.
  - They are numerically correct (§7). Document the derivation, and add an IPF ≡ PFD equivalence test.
  - Also document why the CRAM-16 PFD tolerance is looser: as stored, the PFD-16 residues reach 3.5e-15 at z = 0, against 3.8e-16 for IPF-16.

<a id="m4-nit-02"></a>
- **M4-N02 · Nit · Stats semantics:**
  - `BurnupStepStats::k_eff_eoc` is k at the *predicted* composition ([coupling.rs](../service_b/crates/atome-depletion/src/coupling.rs#L561), [L783](../service_b/crates/atome-depletion/src/coupling.rs#L783)), not at the corrected end-of-cycle state.
  - The CF4 path reports `substep_dt_s = 0.5·dt` ([L223](../service_b/crates/atome-depletion/src/coupling.rs#L223)), although each exponential spans the full dt.

<a id="m4-nit-03"></a>
- **M4-N03 · Nit · Repo hygiene:** An untracked `runs/viz_demo/` appeared at the repo root. No test code writes to `runs/`, so it is likely manual `viz-demo` output. Add `/runs/` to `.gitignore`, or write demo output under `export/`.

---

## 7. Verified Correct (No Change Needed)

- **CRAM constants.**
  - CRAM-16 θ_k and IPF α̃_k, and α₀ = 2.124853710495224e-16, match OpenMC `cram.py`. The PFD residues pair correctly with θ₁₆.
  - CRAM-14 PFD constants follow Pusa 2012, with α₀ = 1.8321743782540413e-14.
  - Exact-arithmetic audit, max|r(z) − eᶻ|:

    | Form | Max error | Theoretical ε |
    |---|---|---|
    | CRAM-14 IPF | 1.85e-14 | 1.83e-14 |
    | CRAM-14 PFD | 1.93e-14 | 1.83e-14 |
    | CRAM-16 IPF | 3.8e-16 | 2.1e-16 |
    | CRAM-16 PFD | 3.5e-15 | 2.1e-16 |

    IPF and PFD agree to 8.0e-16 (CRAM-14) and 3.5e-15 (CRAM-16), and the pole sets are identical.
- **CRAM algorithm.** The IPF and PFD loops match spec Alg. 4 and OpenMC's `IPFCramSolver` ([cram.rs](../service_b/crates/atome-depletion/src/cram.rs#L328-L357)). There is one LU per pole, reused across all `m_sub` substeps, and the clamp runs after the last substep with full accounting.
- **Sparse LU.** Gilbert–Peierls DFS reach, threshold pivoting (0.1, diagonal preferred) and permuted triangular solves give a relative residual < 1e-13 on the 400-nuclide stiff graph. Complex division uses Smith's algorithm.
- **CF4 and predictor-corrector.**
  - Nodes c₁,₂ = ½ ∓ √3/6 and weights ¼ ± √3/6 are applied in the right order: BCH yields −(√3/12)h²[A₁, A₂].
  - With linear interpolation they reduce to the CE/LI CFQ4 exponents (5/12 and 1/12).
  - The LE/QI extrapolation uses h/h_prev and handles variable steps.
  - `reset_history` falls back to CE/LI, as in spec Table 4.1, and each step costs 2 neutronics solves.
- **Coupled orders (P5, LE/QI ×256 reference; a CE/LI ×256 reference gives the same).** Observed over N = 2…32: constant Euler 1.02 → 1.01; CE/LI 1.82 → 1.98; LE/QI 2.79 → 3.00.
- **Bateman details.**
  - λ_SF is not double counted on the diagonal, and SF fragments enter via λ_SF·y_SF (decay mode 5 skipped).
  - Isomeric ratios are applied per group, and fission-yield energy bins are accumulated once per energy point.
  - `validate_bateman_triplets` and `validate_bateman_csr` run on every assembled and combined matrix, and the CSR is canonical with explicit diagonals.
  - In reduced chains, I-135 and Pm-149 switch to cumulative yields; Xe equilibrium in the explicit and reduced chains agrees within 2 %.
- **Units.** BARN_TO_CM2 = 1e-24 with densities in atom/(b·cm); HM mass for Z ≥ 90; Bu = E / (8.64e10 · m_HM0) GWd/t; g/MWd using 8.64e10 J/MWd.

---

## 8. Needed Changes (Ordered)

**Before marking M4 verified:**

1. [M4-M01](#m4-maj-01): independent yields for LFP-mapped products (or cumulative for chain-terminal members only); a parent-keyed LFP map; a test with cumulative ≠ independent.
2. [M4-M02](#m4-maj-02): credit production on entry into the short-lived precursor group; state the convention in the spec; a test comparing BOL with precursor equilibrium.
3. [M4-M03](#m4-maj-03): equilibrium-worth classification plus event-driven, windowed 1–2 h substeps; a volume-weighted estimator; tests with `poison_worth_pcm: None`.
4. [M4-M04](#m4-maj-04): an extended-precision 3-nuclide reference with per-nuclide assertions; a bundle-assembled closed chain with column-sum and drift assertions.

**Next:**

5. [M4-m01](#m4-min-01): densities and explicit temperature through the `DepletionEngine` trait; a checked snapshot contract.
6. [M4-m02](#m4-min-02) and [M4-m03](#m4-min-03): yield-mode guards, and reject or implement unknown reaction ids.
7. [M4-m04](#m4-min-04) and [M4-m05](#m4-min-05): surface clamp warnings; robust order fits; poison and breeding numeric tests.

**Cleanup:**

8. [M4-m06](#m4-min-06) through [M4-m10](#m4-min-10), then [M4-N01](#m4-nit-01) through [M4-N03](#m4-nit-03).

---

## 9. Reproduction Notes (Scratch Probes)

The probes ran in a throwaway crate outside the repo. It had path dependencies on `atome-{depletion,data,kernel,neutronics,mesh}` and reused the helpers from [m4_depletion.rs](../service_b/crates/atome-depletion/tests/m4_depletion.rs#L1-L227) plus `pack_zone_xs_on_rz_mesh`. To rebuild one, copy those helpers and the setup described below.

- **P1:** The 3-nuclide chain from the repo test. Prints per-nuclide relative errors for CRAM-16/14 in IPF/PFD at Δt = 1e2 s and 1e5 s, then the gate metric with N₂ forced to 0.
- **P2:** U-235 with A = 135 yields (Te/I/Xe, cumulative ≠ independent), all mapped to one LFP. Measures A[LFP, U235] / fission rate with `auto_poison_cumulative` = true and false.
- **P3:** The thermal Xe/Sm bundle from the repo test with `poison_worth_pcm: None`: fresh fuel over a 2-day step, then equilibrium (after 20 d) over a 30-day step.
- **P4:** The explicit U-238 → U-239 → Np-239 → Pu-239 chain with the repo's core/blanket data. Breeding metrics at BOL and after 30 d at constant flux.
- **P5:** The repo's coupled RZ SP3 convergence case, N = 2…32, against LE/QI ×256 and CE/LI ×256 references.
- **CRAM audit:** The constants are parsed from `cram.rs` and evaluated with exact rational arithmetic (Python `fractions`, 60-digit `decimal`) at z = 0 plus 421 log-spaced points over [−10¹⁵, −10⁻⁶].

---

## 10. Sources

- M. Pusa, "Rational approximations to the matrix exponential in burnup calculations", *Nucl. Sci. Eng.* 169 (2011); "Correction to partial fraction decomposition coefficients for Chebyshev rational approximation on the negative real axis", arXiv:1206.2880 (2012).
- A. Isotalo, M. Pusa, "Improving the accuracy of the Chebyshev rational approximation method using substeps", *Nucl. Sci. Eng.* 183 (2016).
- A. Isotalo, P. Aarnio, "Higher order methods for burnup calculations with Bateman solutions", *Ann. Nucl. Energy* 38 (2011).
- S. Blanes, P. C. Moan, "Fourth- and sixth-order commutator-free Magnus integrators for linear and non-linear dynamical systems", *Appl. Numer. Math.* 56 (2006).
- C. Josey, B. Forget, K. Smith, "High order methods for the integration of the Bateman equations and other problems of the form y′ = F(y,t)y", *J. Comput. Phys.* 350 (2017); OpenMC `openmc.deplete` (`IPFCramSolver`, `CELIIntegrator`).
- A. Waltar, D. Todd, P. Tsvetkov, *Fast Spectrum Reactors*, Springer (2012).
