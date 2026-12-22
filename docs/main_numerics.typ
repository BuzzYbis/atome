#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Numerical Methods, Solver Architecture & Data--Solver API Specification],
  subtitle: [Unified Polyhedral FVM / Hexagonal Nodal #SP3 & 3D $S_N P_3$ Transport, FP64-on-Throttled-GPU Solvers, PCQM Transients, CRAM-16 Depletion & OxCaml--Rust Contract],
  doc-id: "ATOME-SPEC-02",
  short-title: "Numerical Methods & Software API",
  version: "v2.1",
  metadata-line: [ATOME-SPEC-02 (v2.1) · Superphénix $3000 thin "MW"_"th"$ SFR · OxCaml $arrow.r$ Rust],
  authors: ("Ugo Gosso",),
  abstract: [
    This specification translates every continuous partial differential, ordinary differential, and constitutive relation defined in Document 1 (ATOME-SPEC-01) into exact discrete numerical algorithms, stability and convergence criteria, parallel data layouts, and a formal cross-language software boundary. It specifies the geometry-agnostic Finite Volume and Trigonal-$Z$ Nodal Expansion Method (NEM) discretizations for #SP3 and #P1 transport alongside the Level 3 3D extruded `DGFEM-P1` discrete ordinates ($S_N$ $P_0$--$P_3$) transport solver, algebraic elimination of Marshak boundary couplings, Wielandt-shifted power iteration with 1-/2-group odCMFD acceleration (Krylov--Schur as an option), device-resident CUDA execution---including a roofline and precision trade-off analysis for running FP64 sparse neutronics on 1:32 and 1:64 FP64-throttled GPUs---and exact discrete adjoint consistency, Predictor-Corrector Quasi-Static Method (PCQM) transient integration for stiff fast-reactor kinetics ($LambdaGen = 4.94 times 10^(-7) thin "s"$), Chebyshev Rational Approximation Method (CRAM-16) depletion with substepping and CE/LI--LE/QI flux coupling, Anderson-accelerated Picard multiphysics coupling, $N = 93$ two-sided 95/95 Wilks SRS BEPU ensembles, an Arithmetic Tensor Geometry (ATG) layer (multi-slice `INT8 -> i64 -> FP64` Tensor-Core GEMM, Cauchy--Crofton `TT-SVD` with $0.85 times$ anti-bloat gating, PAV-monotone 4D Bondarenko tables, zero-surrogate high-$N$ BEPU screening, and binary `.atgtt` trajectory archival), and the versioned Schema `2.0.0` `NuclearDataBundle` contract bridging the *OxCaml* Nuclear Data Pipeline (`PURR` + `iwt = -4` ECCO-1968 condensation, whole-core 18-layer `Core_spectrum` solver with non-cancelling 3D face-resolved RMS current weighting for single-assembly channels, default PCHIP $ln sigZero$, `chi_matrix` CSR persistence, `attach-covariances`, and C23 HDF5 bindings) to the *Rust* Core Physics Solver (per-crate `thiserror` diagnostics and Tokio `tracing` logging).
  ],
  nomenclature: nomenclature-tables(),
)

#include "sections_numerics/01_discretization.typ"
#include "sections_numerics/02_eigenvalue.typ"
#include "sections_numerics/03_transients.typ"
#include "sections_numerics/04_depletion_solver.typ"
#include "sections_numerics/05_th_coupling.typ"
#include "sections_numerics/05b_uq_bepu.typ"
#include "sections_numerics/05c_atg_tensor_geometry.typ"
#include "sections_numerics/06_api_software.typ"
#include "sections_numerics/07_verification.typ"

#pagebreak(weak: true)
#heading(level: 1, numbering: none, outlined: true)[References]
#block[
  #set text(size: 9pt)
  #set par(justify: false)
  #bibliography("references.yml", title: none, style: "plos")
]
