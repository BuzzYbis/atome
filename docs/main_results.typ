#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Simulation Verification & #linebreak() Demonstration Report],
  subtitle: [Milestones M0--M4 · Hex-Z / RZ #SP3 Transport, Discrete Adjoint, Kinetics & Coupled CRAM-16 Depletion],
  doc-id: "ATOME-REPORT-01",
  short-title: "Simulation Verification Report",
  version: "v1.0",
  metadata-line: [ATOME-REPORT-01 (v1.0) · Live Simulation Outputs (`atome-cli report-assets`)],
  authors: ("BuzzY_",),
  abstract: [
    This report presents reproducible vector visualizations and quantitative observables generated directly by the *Atome* core physics solver (`atome-cli`, Milestones `M0`--`M4`). Every plot and table in Sections 2--4 is compiled directly from pure-Rust SVG/CSV outputs under `docs/results/` covering: (i) 3D Hex-Z and 2D cylindrical `RZ` fixed-source #SP3 transport, (ii) 2-group heterogeneous Hex-Z #SP3 forward criticality, exact discrete adjoint (#keffAdj), kinetics (#beff, #LambdaGen), and 3.0 GW#sub[th] power density maps, and (iii) a 120-EFPD coupled 2-zone MOX core plus depleted $attach("U", tl: 238)$ blanket #SP3 + `CRAM-16` (`IPF`) `CE/LI` depletion and breeding cycle.
  ],
  nomenclature: none,
)

#let kinetics-rows = csv("results/eigen_demo/kinetics.csv")
#let breeding-rows = csv("results/deplete_demo/breeding.csv")
#let ts-rows = csv("results/deplete_demo/timeseries.csv")

= Solver Milestone Status & Reproducibility

All physics demonstrations reported here run on the pure-Rust simulation pipeline (`service_b/`) verified at Milestones `M0`--`M4`. Quantitative inputs use synthetic 1- and 2-group fast-reactor cross sections for fast regression execution pending full 33-group `JEFF-3.3` + OpenMC SPH data generation on Colab High-RAM CPU.

To regenerate every SVG heatmap, line chart, and CSV table embedded in this document from clean build outputs, run from the repository root:

```zsh
(cd service_b && cargo run --release -p atome-cli -- report-assets ../docs/results)
mkdir -p export && typst compile docs/main_results.typ export/main_results.pdf
```

#definition([Report Asset Coverage (`docs/results/`)])[
  - *`viz_demo` (`RZ` & `HexZ` fixed-source #SP3):* Midplane hexagonal `phi0` (`Viridis`) & anisotropic moment `phi2` (`RdBu`), cylindrical `RZ` field maps, and radial midplane slice (`radial_flux.svg`).
  - *`eigen_demo` (2-group 3D `HexZ` criticality & adjoint):* Forward/adjoint criticality (`kinetics.csv`), midplane fast flux `phi0_g0`, adjoint importance `adj0_g0` (`Plasma`), normalized fission power density (`Inferno`), and axial flux profile (`axial_flux.svg`).
  - *`deplete_demo` (120-EFPD MOX + blanket cycle):* Coupled `CE/LI` + `CRAM-16` `IPF` depletion across a `10x8` `RZ` core/blanket mesh exporting `breeding.csv`, `timeseries.csv`, $keff(t)$, #IBG, #EBG, #BR curves, and BOC vs. EOC 2D fission power density heatmaps.
]

= Fixed-Source #SP3 Spatial Transport (`viz-demo`)

Two heterogeneous fixed-source problems exercise the unified FVM-#SP3 discretization on both extruded 3D hexagonal wedges (`7` hex assemblies subdivided at `Tri(2)` $times 4$ axial layers = `672` cells, central MOX driver ringed by outer blanket) and a `16x16` cylindrical `RZ` mesh (`256` cells, inner core cylinder surrounded by radial/axial reflector).

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 10pt,
    image("results/viz_demo/hexz_midplane_phi0.svg", width: 100%),
    image("results/viz_demo/hexz_midplane_phi2.svg", width: 100%),
  ),
  caption: [3D Hex-Z midplane (`Tri(2)` sub-mesh, isotropic `1:1` axes) scalar flux $phi_0$ (left) and anisotropic transport correction $phi_2$ (right, zero-centered `RdBu`). Heavy black lines mark assembly material zone boundaries.],
) <fig:viz-hex-maps>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 10pt,
    image("results/viz_demo/rz_phi0_heatmap.svg", width: 100%),
    image("results/viz_demo/rz_phi2_heatmap.svg", width: 100%),
  ),
  caption: [2D cylindrical `RZ` longitudinal maps (`16x16`) of scalar flux $phi_0(r, z)$ (left) and boundary/interface-driven #SP3 second moment $phi_2(r, z)$ (right).],
) <fig:viz-rz-maps>

#figure(
  image("results/viz_demo/radial_flux.svg", width: 82%),
  caption: [Midplane radial scalar flux profile $phi_0(r, z_"mid")$ extracted from the `16x16` `RZ` solve.],
) <fig:viz-radial>

= 3D Hex-Z Multi-Group Criticality, Discrete Adjoint & Kinetics (`solve-eigen-demo`)

A 2-group `TransportSP3` forward and transposed discrete adjoint solve is executed on a 7-hex (`Tri(1)` $times 6$ axial layers = `252` wedge cells, `120 cm` active height, pitch `18 cm`) heterogeneous core normalized to $P_"th" = 3.0 thin "GW"_"th"$. Exact discrete transpose parity ($cal(M)^T, cal(F)^T$) yields machine-tight forward--adjoint eigenvalue agreement and effective point-kinetics parameters (@tab:eigen-kinetics).

#let kr = kinetics-rows.at(1)
#figure(
  table(
    columns: (1.5fr, 1.2fr, 1.3fr),
    [*Observable*], [*Value*], [*Notes / Gate*],
    [Forward criticality #keff], [#kr.at(0)], [2-group `HexZ` `TransportSP3`],
    [Discrete adjoint #keffAdj], [#kr.at(1)], [Transposed $(cal(M)^T, cal(F)^T)$],
    [Adjoint mismatch $abs(#keffAdj - #keff)$ (pcm)], [#kr.at(2)], [Production gate $< 10^(-7)$ abs.],
    [Effective delayed fraction #beff (pcm)], [#kr.at(3)], [Adjoint-weighted #beff],
    [Prompt generation time #LambdaGen (s)], [#kr.at(4)], [Adjoint $1/v_g$ weighting],
    [Normalized thermal power (W)], [#kr.at(5)], [3.0 GW#sub[th] SFR scale],
  ),
  caption: [Live forward criticality, discrete adjoint, and kinetics observables from `docs/results/eigen_demo/kinetics.csv`.],
) <tab:eigen-kinetics>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 10pt,
    image("results/eigen_demo/hexz_midplane_phi0_g0.svg", width: 100%),
    image("results/eigen_demo/hexz_midplane_adj0_g0.svg", width: 100%),
  ),
  caption: [3D Hex-Z midplane fast-group ($g = 0$) forward scalar flux #phi0g(0) (left, `Viridis`) and discrete adjoint importance $PhiAdj0_(0)$ (right, `Plasma`).],
) <fig:eigen-hex-flux-adj>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 10pt,
    image("results/eigen_demo/hexz_midplane_power.svg", width: 100%),
    image("results/eigen_demo/axial_flux.svg", width: 100%),
  ),
  caption: [3.0 GW#sub[th]-normalized Hex-Z midplane fission power density (left, `Inferno`) and axial layer-averaged fast scalar flux profile (right).],
) <fig:eigen-power-axial>

= Coupled MOX Core + Blanket Depletion & Breeding (`deplete-demo`)

A `10x8` axisymmetric `RZ` fast core ($r in [0, 60] thin "cm", z in [12.5, 87.5] thin "cm"$ MOX driver surrounded by radial and axial depleted-$attach("U", tl: 238)$ blankets out to $r = 100 thin "cm", z in [0, 100] thin "cm"$) is depleted for `120 EFPD` at $P_"th" = 1.0 thin "GW"_"th"$ using coupled `TransportSP3` + `BondarenkoXsProvider` + substepped `CRAM-16` (`IPF`, `CE/LI` predictor-corrector). Negative core internal breeding gain ($#IBG < 0$) is more than offset by positive blanket plutonium breeding ($#EBG > 0$), maintaining net breeder performance $#BR = 1 + #IBG + #EBG > 1.0$ across the cycle (@tab:deplete-cycle).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    [*EFPD*], [*Burnup (GWd/tHM)*], [*#keff*], [*#IBG*], [*#EBG*], [*#BR*], [*HM Mass (kg)*],
    ..for i in range(1, breeding-rows.len()) {
      let br = breeding-rows.at(i)
      let tr = ts-rows.at(i)
      (
        [#str(calc.round(float(br.at(0)), digits: 1))],
        [#str(calc.round(float(br.at(1)), digits: 3))],
        [#str(calc.round(float(tr.at(1)), digits: 6))],
        [#str(calc.round(float(br.at(2)), digits: 4))],
        [#str(calc.round(float(br.at(3)), digits: 4))],
        [#str(calc.round(float(br.at(4)), digits: 4))],
        [#str(calc.round(float(br.at(6)), digits: 2))],
      )
    },
  ),
  caption: [Live burnup, reactivity, breeding decomposition (`BR = 1 + IBG + EBG`), and heavy-metal mass trajectory from `docs/results/deplete_demo/`.],
) <tab:deplete-cycle>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 10pt,
    image("results/deplete_demo/burnup_keff.svg", width: 100%),
    image("results/deplete_demo/burnup_breeding.svg", width: 100%),
  ),
  caption: [Cycle evolution of multiplication factor #keff (left) and breeding decomposition #BR, #EBG, #IBG (right) over 120 EFPD.],
) <fig:deplete-curves>

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 10pt,
    image("results/deplete_demo/rz_boc_power_heatmap.svg", width: 100%),
    image("results/deplete_demo/rz_eoc_power_heatmap.svg", width: 100%),
  ),
  caption: [2D `RZ` volumetric fission power density (`W/cm^3`) at BOC (`0 EFPD`, left) and EOC (`120 EFPD`, right), showing fissile $attach("Pu", tl: 239)$ buildup elevating power output in the radial and axial blankets.],
) <fig:deplete-power-maps>
