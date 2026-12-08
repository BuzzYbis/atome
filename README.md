# Atome

> **A formally specified, verification-driven nuclear reactor core simulation suite (`OxCaml → HDF5/JSON → Rust`).**

Atome is under active development. The continuous physics specification (`ATOME-SPEC-01`), numerical and software API specification (`ATOME-SPEC-02`), compiled PDFs, technical review ledger, and Milestone 0 monorepo scaffolds ([`service_a/`](service_a) and [`service_b/`](service_b)) are in place, with solver implementation proceeding across Milestones `M0`–`M7b` ([`docs/ROADMAP.md`](docs/ROADMAP.md)).

---

## Objective & Physics Scope

Atome simulates coupled neutron transport, isotopic depletion, liquid-metal thermal-hydraulics, reactivity feedbacks, and stiff fast-reactor transients across a reactor's life cycle.

- **Primary Validation Baseline:** French **Superphénix 1** ($3000\;\text{MW}_{\text{th}}$ pool-type MOX Sodium-cooled Fast Reactor), alongside the OECD/NEA SFR benchmark and IAEA PHÉNIX End-of-Life experiments.
- **Modular Multi-Reactor Extensibility:** Core abstractions (`GeometryEngine`, `CoolantEos`, `NeutronicsOperator`, `DepletionEngine`) are structured so thermal-spectrum and fluid-fuel architectures (PWR, BWR, CANDU, MSR) plug in cleanly.
- **Core Capabilities:**
  - Multi-group Simplified $\mathrm{P}_3$ ($\mathrm{SP}_3$) transport with exact Diffusion ($\mathrm{P}_1$) recovery and Marshak boundary conditions on `RZ`, `Hex2D`, and 3D `HexZ` meshes (plus Level 2 Trigonal-$Z$ NEM).
  - Bondarenko resonance self-shielding ($\sqrt{T}$ Doppler, $\ln\sigma_0$), Superhomogenization (SPH) for control rods, and general Bateman depletion via substepped `CRAM-14/16` (`IPF`/`PFD`) with `CE/LI`–`LE/QI` flux coupling.
  - Multi-channel 1D liquid-sodium thermal-hydraulics (Fink–Leibowitz EOS, Cheng–Todreas wire-wrapped bundle friction, Schad-Modified / Mikityuk liquid-metal heat transfer, Carbajo/Lucuta MOX fuel pin conduction).
  - Stiff fast-reactor transient integration ($\Lambda \approx 4.94 \times 10^{-7}\;\text{s}$) via Predictor-Corrector Quasi-Static Method (`PCQM` + Radau IIA) and `DirectImplicit` BDF-1/BDF-2 fallback.

---

## Architecture & Verification Strategy

Atome decouples nuclear data processing from numerical linear algebra across an immutable, SHA-256-verified HDF5/JSON contract (`NuclearDataBundle` v1.0):

```text
JEFF-3.3 / ENDF-6 ──▶ service_a/ (OxCaml 5.4.0+ox) ──▶ NuclearDataBundle v1.0 ──▶ service_b/ (Rust + Creusot)
```

1. **Layer 0 — Formula & Closure Verification:** Rust regression tests against primary literature tables (`ORNL/TM-2000/351`, `IAEA-TECDOC-1496`, `ANL/RE-95/2`, `DASSH`) paired with pure SMT-LIB2 Z3 closure proofs.
2. **Layer 1 — Analytical Specification Proofs (`P1`–`P5`):** Core SPD (`P1a`), exact perturbation (`P1b`), Bateman Metzler positivity & atom conservation (`P2`), Marshak invertibility/SPD (`P3`), discrete transposed adjoint (`P4`), and TDMA weak diagonal dominance / telescoping enthalpy conservation (`P5a`, `P5b`).
3. **Layer 2 — Code-Level Deductive Proofs & V&V:**
   - **Service A ([`service_a/`](service_a)):** Compile-time phantom-typed units and `src`/`dst` group-index directionality in OxCaml, backed by compile-fail and QCheck property tests.
   - **Service B ([`service_b/`](service_b)):** Pure discrete indexing, `ZAI` bijections, topology, and algebraic invariants isolated in [`atome-kernel`](service_b/crates/atome-kernel) and verified with `cargo creusot` (`Why3` → `Z3` / `Alt-Ergo` / `CVC5`, obligations `C1`–`C14`), alongside MMS $O(h^2, \Delta t^2)$ convergence sweeps and international SFR benchmarks.

---

## Repository & Documentation Index

| Path | Description |
| :--- | :--- |
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | Repository architecture, crate/module layout & layering boundaries |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Engineering milestones (`M0`–`M7b`), proof gates & execution strategy |
| [`docs/REVIEW.md`](docs/REVIEW.md) | Technical specification review ledger (`REV-001`–`REV-055`) |
| [`docs/main_physics.typ`](docs/main_physics.typ) · [PDF](export/main_physics.pdf) | **ATOME-SPEC-01:** Continuous Physical & Mathematical Model Specification |
| [`docs/main_numerics.typ`](docs/main_numerics.typ) · [PDF](export/main_numerics.pdf) | **ATOME-SPEC-02:** Numerical Methods, Solver Architecture & Data–Solver API |
| [`docs/references.yml`](docs/references.yml) | Hayagriva bibliography of primary physics and numerical literature |
| [`service_a/`](service_a) | OxCaml Nuclear Data Pipeline (`atome_units`, `atome_endf`, `atome_bundle`) |
| [`service_b/`](service_b) | Rust Core Physics Solver workspace (`atome-kernel`, `atome-{mesh,neutronics,depletion,th,cli}`) |

---

## Building & Verification Commands

> **Pinned Toolchain:** OxCaml `5.4.0+ox`; Rust `nightly-2026-08-03` with `cargo-creusot 0.14.0-dev` (`creusot-std`), `Why3 1.8.2+git`, `why3find v1.3.0+dev`, `Z3 4.15.3`, `Alt-Ergo 2.6.2`, `CVC5 1.3.1` (excluding `cvc4` on Apple Silicon); Typst `0.15.1` with cached `@preview/lovelace:0.3.1`.

```zsh
# 1. Compile Typst specifications to PDF
mkdir -p export && typst compile docs/main_physics.typ export/main_physics.pdf && typst compile docs/main_numerics.typ export/main_numerics.pdf

# 2. Run pure SMT-LIB2 Z3 closure proofs (zero Python)
for f in docs/checks/*.smt2(N); do
  out="$(z3 "$f")"
  [[ "$out" == "unsat" ]] || { echo "FAIL $f: $out" >&2; exit 1; }
done

# 3. Build and test Service A (OxCaml Nuclear Data Pipeline)
(cd service_a && dune build && dune runtest)

# 4. Test Service B and replay Creusot formal proofs (Rust Core Physics Solver)
(cd service_b && cargo test --workspace)
(cd service_b && cargo creusot --replay -p atome-kernel)
```

---

## Author & Licenses

Authored by **BuzzY_** (`[contact at buzzybis.com]`) — [https://github.com/BuzzYbis/atome](https://github.com/BuzzYbis/atome).

- **Source code:** MIT License ([`LICENSE`](LICENSE))
- **Documentation & non-code assets:** CC-BY-4.0 License ([`docs/LICENSE`](docs/LICENSE))
