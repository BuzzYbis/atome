#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Continuous Physical & Mathematical Model Specification],
  subtitle: [Neutronics (#SP3 / #P1), Nuclear Data, Isotopic Depletion, Liquid-Metal Thermal-Hydraulics & Core Reactivity Feedbacks],
  doc-id: "ATOME-SPEC-01",
  short-title: "Continuous Physical Model",
  version: "v2.0",
  metadata-line: [ATOME-SPEC-01 (v2.0) · Superphénix $3000 thin "MW"_"th"$ SFR · OxCaml $arrow.r$ Rust],
  authors: ("BuzzY_",),
  abstract: [
    This specification defines the complete continuous physical and mathematical formulation for the *Atome* nuclear reactor core simulation suite. The primary validation baseline is the French *Superphénix 1* ($3000 thin "MW"_"th"$ pool-type Sodium-cooled Fast Reactor with MOX fuel and hexagonal subassemblies), while every governing equation is structured modularly so thermal-spectrum and fluid-fuel architectures (PWR, BWR, CANDU, MSR) plug into unified geometric, neutronic, and thermal-hydraulic abstractions. The document establishes the time-dependent multi-group Simplified #P3 (#SP3) equations with exact Diffusion (#P1) recovery, Marshak vacuum/albedo boundary conditions, Bondarenko resonance self-shielding and Superhomogenization (SPH) equivalence, general Bateman depletion chains, multi-channel liquid-sodium thermal-hydraulics with Fink--Leibowitz properties and Carbajo MOX fuel laws, multiphysics core expansion feedbacks, and the open international verification benchmark suite.
  ],
  nomenclature: nomenclature-tables(),
)

#include "sections_physics/01_architecture.typ"
#include "sections_physics/02_neutronics.typ"
#include "sections_physics/03_nuclear_data.typ"
#include "sections_physics/04_depletion.typ"
#include "sections_physics/05_thermal_hydraulics.typ"
#include "sections_physics/06_feedbacks.typ"
#include "sections_physics/07_validation.typ"

#pagebreak(weak: true)
#heading(level: 1, numbering: none, outlined: true)[References]
#block[
  #set text(size: 9pt)
  #set par(justify: false)
  #bibliography("references.yml", title: none, style: "plos")
]
