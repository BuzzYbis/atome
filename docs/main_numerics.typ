#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Numerical Methods, Solver Architecture & Data--Solver API Specification],
  subtitle: [Unified Polyhedral FVM / Hexagonal Nodal #SP3, Wielandt-Shifted Eigenvalue & Adjoint Solvers, PCQM Transients, CRAM-16 Depletion & OxCaml--Rust Contract],
  doc-id: "ATOME-SPEC-02",
  short-title: "Numerical Methods & Software API",
  version: "v2.0",
  metadata-line: [ATOME-SPEC-02 (v2.0) · Superphénix $3000 thin "MW"_"th"$ SFR · OxCaml $arrow.r$ Rust],
  authors: ("BuzzY_",),
  abstract: [
    This specification translates every continuous partial differential, ordinary differential, and constitutive relation defined in Document 1 (ATOME-SPEC-01) into exact discrete numerical algorithms, stability and convergence criteria, parallel data layouts, and a formal cross-language software boundary. It specifies the geometry-agnostic Finite Volume and Trigonal-$Z$ Nodal Expansion Method (NEM) discretizations for #SP3 and #P1 transport, algebraic elimination of Marshak boundary couplings, Wielandt-shifted power iteration with 1-/2-group odCMFD acceleration (Krylov--Schur as an option), device-resident CUDA execution, and exact discrete adjoint consistency, Predictor-Corrector Quasi-Static Method (PCQM) transient integration for stiff fast-reactor kinetics ($LambdaGen = 4.94 times 10^(-7) thin "s"$), Chebyshev Rational Approximation Method (CRAM-16) depletion with substepping and CE/LI--LE/QI flux coupling, Anderson-accelerated Picard multiphysics coupling, and the versioned `NuclearDataBundle` schema bridging the *OxCaml* Nuclear Data Pipeline to the *Rust* Core Physics Solver.
  ],
  nomenclature: nomenclature-tables(),
)

#include "sections_numerics/01_discretization.typ"
#include "sections_numerics/02_eigenvalue.typ"
#include "sections_numerics/03_transients.typ"
#include "sections_numerics/04_depletion_solver.typ"
#include "sections_numerics/05_th_coupling.typ"
#include "sections_numerics/05b_uq_bepu.typ"
#include "sections_numerics/06_api_software.typ"
#include "sections_numerics/07_verification.typ"

#pagebreak(weak: true)
#heading(level: 1, numbering: none, outlined: true)[References]
#block[
  #set text(size: 9pt)
  #set par(justify: false)
  #bibliography("references.yml", title: none, style: "plos")
]
