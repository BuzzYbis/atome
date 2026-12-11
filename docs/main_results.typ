#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Simulation Verification & #linebreak() Demonstration Report],
  subtitle: [Milestones M0--M7b · Hex-Z / RZ #SP3 Transport, Trigonal-Z Nodal #SP3, odCMFD, Adjoint, CRAM-16 Depletion, Multiphysics, Stiff Transients & 919-SA Full-Core Validation],
  doc-id: "ATOME-REPORT-01",
  short-title: "Simulation Verification Report",
  version: "v1.3",
  metadata-line: [ATOME-REPORT-01 (v1.3) · Live Simulation Outputs (`atome-cli report-assets`)],
  authors: ("BuzzY_",),
  abstract: [
    This report presents reproducible vector visualizations and quantitative observables generated directly by the *Atome* core physics solver (`atome-cli`, Milestones `M0`--`M7b`) running in full-precision M2 CPU verification configuration prior to Blackwell GPU scaling. Every plot and table in Sections 2--8 is compiled directly from pure-Rust SVG/CSV outputs under `docs/results/` covering: (i) 3D Hex-Z (`Tri(8) × 120` = 322,560 cells) and 2D cylindrical `RZ` (`80 × 160` = 12,800 cells) fixed-source #SP3 transport, (ii) 2-group heterogeneous Hex-Z #SP3 forward criticality (`Tri(8) × 120` = 322,560 cells), exact discrete adjoint (#keffAdj), kinetics (#beff, #LambdaGen), and $3.0 thin "GW"_"th"$ power density maps, (iii) a 120-EFPD coupled 2-zone MOX core plus depleted $attach("U", tl: 238)$ blanket #SP3 + `CRAM-16` (`IPF`) `LE/QI` depletion (`100 × 100` RZ, 120 daily steps) and breeding cycle, (iv) coupled multi-channel liquid-sodium thermal-hydraulics (`20 × 400` RZ, 104-shell `TDMA` annular/solid pins, Cheng--Todreas + Schad/Lyon--Martinelli closures, Anderson-accelerated steady-state equilibrium), (v) stiff coupled transients (`8 × 20` RZ, 44-shell pins, 2,400 `Direct BDF-2` vs. adaptive `PCQM` + 3-stage 5th-order `Radau IIA` PRK + 23-group `ANSI/ANS-5.1` decay heat, 100-step null conservation, calibrated \$1.15 rod ejection) plus the Superphénix `KGH` stationary feedback benchmark, and (vi) Milestone `M7a` Tier 1 (`v1.5`) full-core 919-assembly Superphénix 3D validation (`Tri(1) × 40` = 220,560 3D cells, `117,493`-pin power reconstruction, `941` explicit 32-shell `TDMA` pins, 4-zone `MOX` + 3-zone `RB` graded orificing, exact 1/3 sector parity, 11-point `21-SCP` S-curve, `OECD/NEA` 60 × 60 48-step `LE/QI` 3-core SFR burnup, Superphénix `-25 pcm` `NRI` macro-step relaxation, and Phénix EOL `CRW` `ACLP` comparison at `8 × 18`), and (vii) Milestone `M7b` (`v1.5+`) Level 2 Trigonal-$Z$ Nodal #SP3 (`NEM`/`NLI` with exact discrete adjoint $< 1.0 times 10^(-6) thin "pcm"$ vs. `120`-plane continuum references), `1G`/`2G` `odCMFD` acceleration on 2-group & 33-group `ECCO-33` 3D cores, full 919-SA Superphénix `18L` Level 2 vs. `18L`/`40L` & `Tri(2)` oracles, and 51-point bilinear flux-weighted `AxialRodWeights` rod-cusping mitigation. For a plain-language visual explanation of every diagram, see the companion guide `ATOME-GUIDE-01` (`main_guide.pdf`).
  ],
  nomenclature: none,
  compact-layout: true,
  list-of-figures: true,
)

#let kinetics-rows = csv("results/eigen_demo/kinetics.csv")
#let breeding-rows = csv("results/deplete_demo/breeding.csv")
#let ts-rows = csv("results/deplete_demo/timeseries.csv")
#let th-summary = csv("results/th_demo/th_summary.csv").at(1)
#let th-channels = csv("results/th_demo/channels.csv")
#let trans-summary = csv("results/transient_demo/transient_summary.csv").at(1)
#let kgh-summary = csv("results/kgh_bench/kgh_summary.csv").at(1)
#let m7a-card = csv("results/m7a_scorecard/scorecard.csv").at(1)
#let spx-summary = csv("results/m7a_scorecard/spx_startup/spx_startup_summary.csv").at(1)
#let spx-pin-recon = csv("results/m7a_scorecard/spx_startup/spx_pin_recon_summary.csv")
#let oecd-rows = csv("results/m7a_scorecard/oecd_burnup/oecd_burnup.csv")
#let oecd-cores = csv("results/m7a_scorecard/oecd_burnup/oecd_cores_summary.csv")
#let phenix-summary = csv("results/m7a_scorecard/phenix_crw/phenix_crw_summary.csv").at(1)
#let viz-meta = csv("results/viz_demo/run_meta.csv").at(1)
#let eigen-meta = csv("results/eigen_demo/run_meta.csv").at(1)
#let deplete-meta = csv("results/deplete_demo/run_meta.csv").at(1)
#let th-meta = csv("results/th_demo/run_meta.csv").at(1)
#let trans-meta = csv("results/transient_demo/run_meta.csv").at(1)
#let kgh-meta = csv("results/kgh_bench/run_meta.csv").at(1)
#let spx-meta = csv("results/m7a_scorecard/spx_startup/run_meta.csv").at(1)
#let oecd-meta = csv("results/m7a_scorecard/oecd_burnup/run_meta.csv").at(1)
#let phenix-meta = csv("results/m7a_scorecard/phenix_crw/run_meta.csv").at(1)
#let m7a-meta = csv("results/m7a_scorecard/run_meta.csv").at(1)
#let m7b-conv-rows = csv("results/m7b_validation/m7b_convergence.csv")
#let m7b-cmfd-rows = csv("results/m7b_validation/m7b_cmfd_bench.csv")
#let m7b-summary = csv("results/m7b_validation/m7b_summary.csv").at(1)
#let m7b-cusp-rows = csv("results/m7b_validation/m7b_cusping_scurve.csv")
#let m7b-meta = csv("results/m7b_validation/run_meta.csv").at(1)
#let m7b-cusp-max-art = calc.max(..range(1, m7b-cusp-rows.len()).map(i => float(m7b-cusp-rows.at(i).at(5))))

#let deplete-n-states = breeding-rows.len() - 1
#let deplete-stride = if deplete-n-states <= 13 {
  1
} else {
  int(calc.ceil((deplete-n-states - 1) / 12))
}
#let deplete-indices = {
  let idxs = ()
  let i = 1
  while i < breeding-rows.len() {
    idxs.push(i)
    i += deplete-stride
  }
  if idxs.last() != breeding-rows.len() - 1 {
    idxs.push(breeding-rows.len() - 1)
  }
  idxs
}

#let hw-strip(m) = block(
  width: 100%,
  inset: (x: 9pt, y: 6pt),
  radius: 3pt,
  fill: luma(248),
  stroke: (left: 2.5pt + luma(90), rest: 0.5pt + luma(210)),
  text(size: 8.4pt)[
    *Execution Hardware (`run_meta.csv`):* #m.at(1) · *CPU:* #m.at(2) (#m.at(3) threads, #sci(m.at(4), sig: 3) GiB) · *GPU:* #m.at(5) · *Backend:* #m.at(6) (#m.at(7)) · *Solver Wall Time:* #sci(m.at(8), sig: 3) ms
    #if m.len() >= 18 and m.at(9) != "N/A" [
      #linebreak()
      *GPU Telemetry (`M8b`/`M10`):* Arch #m.at(9) · Driver #m.at(10) / CUDA #m.at(11) · ECC #m.at(12) · Peak VRAM #m.at(13) MiB · GDDR BW #m.at(14) GB/s · Energy #m.at(15) J · Oracle $Delta k$ #m.at(16) pcm / pin #m.at(17)
    ]
  ],
)

= Solver Milestone Status & Reproducibility

All physics demonstrations reported here run on the pure-Rust simulation pipeline (`service_b/`) verified through Milestone `M7b` (Level 2 Trigonal-$Z$ `v1.5+`), backed by Creusot deductive replay (`Proved (190 files)` in `atome-kernel`, `C1`--`C18` and `C21`--`C28`) and Kani bounded model checking (`63/63` harnesses in `atome-kernel` plus `2/2` in `atome-data`). Quantitative inputs use synthetic 1-, 2-, and 33-group fast-reactor cross sections for fast local regression execution pending full 33-group `JEFF-3.3` + OpenMC `SPH` + pin form-factor bundle generation (`--bundle <dir>`) on Colab High-RAM CPU. All continuous physical and measured quantities in tables are reported in normalized scientific notation with coherent significant figures (7 significant figures for multiplication factors #keff to resolve sub-pcm reactivity; 5 significant figures for breeding ratio #BR, heavy-metal mass, and reactivity defect; 4 significant figures for kinetics, fluxes, temperatures, pressures, strains, and KGH/transient/M7a observables; 3 significant figures for wall-clock timings, RAM capacity, and machine-precision residuals), while exact discrete integers (CPU thread counts, assembly/pin/cell counts, solver iteration/step/rejection counts, and channel indices) remain plain integers.

To regenerate every SVG heatmap, line chart, and CSV table embedded in this document from clean build outputs, run from the repository root:

```zsh
(cd service_b && cargo run --release -p atome-cli -- report-assets ../docs/results)
mkdir -p export && typst compile docs/main_results.typ export/main_results.pdf
```

#definition([Report Asset Coverage (`docs/results/`)])[
  - *`viz_demo` (`RZ` & `HexZ` fixed-source #SP3):* Midplane hexagonal $phi_0$ (`Viridis`) & anisotropic moment $phi_2$ (`RdBu`) on `Tri(8)` $times 120$ (322,560 cells, $approx 0.75 thin "cm"$ centroid / $Delta z = 0.83 thin "cm"$, 2,688 midplane triangles), $80 times 160$ ($0.625 thin "cm" times 0.625 thin "cm"$, 12,800 cells) isotropic cylindrical `RZ` field maps, 80-point radial midplane slice (`radial_flux.svg`), and `run_meta.csv`.
  - *`eigen_demo` (2-group 3D `HexZ` criticality & adjoint):* Forward/adjoint criticality (`kinetics.csv`), midplane fast flux #phi0g(1), adjoint importance $phi_(0,1)^dagger$ (`Plasma`), normalized fission power density (`Inferno`) on `Tri(8)` $times 120$ (322,560 cells, $approx 0.75 thin "cm"$ centroid / $Delta z = 1.0 thin "cm"$), 120-point axial flux profile (`axial_flux.svg`), Verification Mode (`k_tol` $= 1.0 times 10^(-12)$), and `run_meta.csv`.
  - *`deplete_demo` (120-EFPD MOX + blanket cycle):* Coupled $O(Delta t^3)$ `LE/QI` + `CRAM-16` `IPF` depletion across a $100 times 100$ ($1.0 thin "cm" times 1.0 thin "cm"$, 10,000 cells) `RZ` mesh over 120 fine daily steps ($Delta t = 1.0 thin "EFPD"$, 121 states, Verification Mode $k_"tol" = 1.0 times 10^(-12)$) exporting `breeding.csv`, `timeseries.csv`, `run_meta.csv`, $keff(t)$, #IBG, #EBG, #BR curves, and BOC vs. EOC 2D fission power density heatmaps.
  - *`th_demo` (20-ring `RZ` coupled #SP3 + multi-channel liquid-sodium TH):* Coupled `TransportSP3` + `BondarenkoXsProvider` + common-plenum sodium flow-split on $20 times 400$ ($Delta z = 0.25 thin "cm"$, 8,000 cells) + 104-shell (80 MOX + 24 clad) radial `TDMA` pins ($1.0 thin "GW"_"th"$, $5300 thin "kg/s"$) with Verification Mode neutronics + $1.0 times 10^(-5) thin "K"$ Anderson gate, exporting `th_summary.csv`, `channels.csv`, `timeseries.csv`, `run_meta.csv`, $Teff(r, z)$ / $Tcool(r, z)$ heatmaps, radial pin profile, and Anderson vs. Picard convergence.
  - *`transient_demo` (`RZ` stiff coupled #SP3 + TH transients):* Runs (i) a 100-step Verification-mode coupled null transient ($< 1.0 times 10^(-10)$ power drift) and (ii) a calibrated $+1.15 thin #beff$ super-prompt-critical $1.0 thin "ms"$ rod-ejection excursion over $12.0 thin "ms"$ on an $8 times 20$ `RZ` mesh with 44-shell (`32 + 12`) pins and `ThModelConfig::verification()` comparing adaptive `PCQM` (`Radau IIA` 5th-order PRK + 23-group `ANSI/ANS-5.1` decay heat) against 2,400-step `Direct BDF-2` ($Delta t = 5 thin mu"s"$) using exact radial-`TDMA` Schur-complement Robin TH coupling, exporting `transient_summary.csv`, synchronized `timeseries.csv`, linear/log power overlays, reactivity, peak thermal trajectories, and `run_meta.csv`.
  - *`kgh_bench` (Superphénix `KGH` stationary feedback benchmark):* Solves 4 coupled Anderson--Picard steady states across the $20 times 400$ (`104`-shell pin) 20-ring Superphénix-scale `RZ` core (nominal $1.0 thin "GW"_"th"$, $+10 thin "K"$ inlet, $-10\%$ coolant flow, $+5\%$ power + flow) with active diagrid, Superphénix preset ($w_"pad" = 0.0$, disabling ACLP flowering per Garcia-Cervantes p. 225 while retaining configurable $w_"pad" > 0$ in the solver for Phénix-class cores), and differential `CRDL` insertion, inverting the exact $3 times 3$ system for $(k, g, h)$ in `kgh_summary.csv` and `run_meta.csv`.
  - *`m7a_scorecard` (Tier 1 full-core 919-SA Superphénix + international SFR matrix):* Combines full 919-hex `Tri(1) × 40`-layer (`220,560`-cell) 3D `SP3` + `941` explicit 32-shell `TDMA` pins + `117,493`-pin power reconstruction (`spx_startup/`), `OECD/NEA` `60 × 60` commensurate 48-step `LE/QI` 3-core burnup (`oecd_burnup/`), and Superphénix `-25 pcm` `NRI` + Phénix EOL `CRW` `ACLP` transients on `8 × 18` RZ / 44-shell pins (`phenix_crw/`), locking `scorecard.json` / `scorecard.csv` to bundle Schema `1.5.0` SHA-256 and `git` provenance.
  - *`m7b_validation` (Level 2 Trigonal-$Z$ Nodal #SP3, `odCMFD` & rod-cusping mitigation):* Benchmarks (i) 7-hex `Tri(1)` proportional axial/blanket refinement (`(4,1)..(20,5)` vs. `120`-plane `(80,20)` `Tri(1)` and `Tri(3)` `FVM`-Verification / `1e-11` `NEM` references) plus bare-core Richardson convergence (`p = 3.54..3.84`, `SP3` Albedo `4.30x`), (ii) `1G`/`2G` `odCMFD` vs. `Wielandt` (`k_tol = 1e-10`, `fiss_tol = 1e-9`) on `2G` (`307`-hex), `33G` `ECCO-33` (`91`-hex), and full `919`-SA `SPX-919-33G` (`16,542` cells $times$ `33` groups, $#keff approx 1.00$), (iii) full `919`-SA Superphénix `Conf1` fine-mesh oracle comparing `Hex1` and `Tri(1)` `FVM`/`NEM` (`Full3d`, `AxialOnly`, and `RadialOnly` axis modes) against full-core `18L` `Tri(2)` `FVM` (`397,008` cells) and a `60`-layer `Tri(1)` `FVM` axial continuum check (`330,840` cells), and (iv) 51-point (`2%` step) `21-SCP` stair-stepped vs. bilinear `AxialRodWeights` rod-cusping S-curves.
]

#figure(
  block[
    #set text(size: 8.2pt)
    #set table(inset: (x: 4.5pt, y: 4.5pt))
    #table(
      columns: (0.95fr, 1.05fr, 1.05fr, 0.72fr, 0.95fr, 1.2fr, 0.78fr),
      align: (left, left, left, right, left, left, right),
      table.header(
        [*Simulation*], [*Platform*], [*CPU (Threads)*], [*RAM (GiB)*], [*GPU*], [*Backend*], [*Solver (ms)*],
      ),
      ..for m in (viz-meta, eigen-meta, deplete-meta, th-meta, trans-meta, kgh-meta, spx-meta, oecd-meta, phenix-meta, m7a-meta, m7b-meta) {
        (
          [#raw(m.at(0))],
          [#m.at(1)],
          [#m.at(2) (#m.at(3))],
          [#sci(m.at(4), sig: 3)],
          [#m.at(5)],
          [#m.at(6) (#m.at(7))],
          [#sci(m.at(8), sig: 3)],
        )
      },
    )
  ],
  caption: [Measured hardware environment and pure-solver wall-clock times from each simulation's `run_meta.csv` (automatically detects local macOS/Linux CPUs and Google Colab NVIDIA Blackwell RTX GPUs). CPU thread counts are exact discrete integers. Formal assurance gate: Creusot `Proved (187 files)` and Kani `62/62` harnesses in `atome-kernel` (`2/2` in `atome-data`).],
) <tab:hw-provenance>

= Fixed-Source #SP3 Spatial Transport (`viz-demo`)

#hw-strip(viz-meta)

Two heterogeneous fixed-source problems exercise the unified FVM-#SP3 discretization on both extruded 3D hexagonal wedges (7 hex assemblies subdivided at `Tri(8)` $times 120$ axial layers $=$ 322,560 cells, $approx 0.75 thin "cm"$ centroid spacing, $Delta z = 0.833 thin "cm"$, 2,688 midplane triangles; central MOX driver ringed by outer blanket) and a fine $80 times 160$ cylindrical `RZ` mesh (12,800 cells at isotropic $0.625 thin "cm" times 0.625 thin "cm"$ resolution; inner core cylinder surrounded by radial and axial reflectors).

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/viz_demo/hexz_midplane_phi0.svg", width: 100%),
    image("results/viz_demo/hexz_midplane_phi2.svg", width: 100%),
  ),
  caption: [3D Hex-Z midplane (`Tri(8)` sub-mesh, 2,688 triangles, isotropic 1:1 axes) scalar flux $phi_0$ (left) and anisotropic transport correction $phi_2$ (right, zero-centered `RdBu`). Heavy black lines mark assembly material zone boundaries.],
) <fig:viz-hex-maps>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/viz_demo/rz_phi0_heatmap.svg", width: 100%),
    image("results/viz_demo/rz_phi2_heatmap.svg", width: 100%),
  ),
  caption: [2D cylindrical `RZ` longitudinal maps ($80 times 160$, exact $0.625 thin "cm" times 0.625 thin "cm"$ cells) of scalar flux $phi_0(r, z)$ (left) and boundary/interface-driven #SP3 second moment $phi_2(r, z)$ (right).],
) <fig:viz-rz-maps>

#figure(
  image("results/viz_demo/radial_flux.svg", width: 84%),
  caption: [Midplane radial scalar flux profile $phi_0(r, z_"mid")$ (80 radial points at $Delta r = 0.625 thin "cm"$) extracted from the $80 times 160$ `RZ` solve.],
) <fig:viz-radial>

= 3D Hex-Z Multi-Group Criticality, Discrete Adjoint & Kinetics (`solve-eigen-demo`)

#hw-strip(eigen-meta)

A 2-group `TransportSP3` forward and transposed discrete adjoint solve is executed in Verification Mode ($k_"tol" = 1.0 times 10^(-12)$) on a 7-hex (`Tri(8)` $times 120$ axial layers $=$ 322,560 wedge cells, $approx 0.75 thin "cm"$ centroid spacing, $Delta z = 1.0 thin "cm"$, $120 thin "cm"$ active height, pitch $18 thin "cm"$) heterogeneous core normalized to $P_"th" = 3.0 thin "GW"_"th"$. Concentrating full $3.0 thin "GW"_"th"$ plant power into a single 7-assembly sub-core gives central peak power density $approx 1.17 times 10^5 thin "W/cm"^3$ (vs. $100$--$500 thin "W/cm"^3$ across a full 364-fissile-assembly Superphénix core). Exact discrete transpose parity ($cal(M)^T, cal(F)^T$) yields machine-tight forward--adjoint eigenvalue agreement and effective point-kinetics parameters (@tab:eigen-kinetics).

#let kr = kinetics-rows.at(1)
#figure(
  table(
    columns: (1.6fr, 1.15fr, 1.25fr),
    align: (left, right, left),
    table.header([*Observable*], [*Value*], [*Notes / Gate*]),
    [Forward criticality #keff], [#sci(kr.at(0), sig: 7)], [2-group `HexZ` `TransportSP3`],
    [Discrete adjoint #keffAdj], [#sci(kr.at(1), sig: 7)], [Transposed $(cal(M)^T, cal(F)^T)$],
    [Adjoint mismatch $abs(#keffAdj - #keff)$ (pcm)], [#sci(kr.at(2), sig: 4)], [Verification gate $< 1.0 times 10^(-11)$ abs.],
    [Effective delayed fraction #beff (pcm)], [#sci(kr.at(3), sig: 4)], [Adjoint-weighted #beff],
    [Prompt generation time #LambdaGen (s)], [#sci(kr.at(4), sig: 4)], [Adjoint $1 \/ v_g$ weighting],
    [Normalized thermal power $P_"th"$ (W)], [#sci(kr.at(5), sig: 4)], [Superphénix thermal scale],
  ),
  caption: [Live forward criticality, discrete adjoint, and kinetics observables from `docs/results/eigen_demo/kinetics.csv`.],
) <tab:eigen-kinetics>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/eigen_demo/hexz_midplane_phi0_g0.svg", width: 100%),
    image("results/eigen_demo/hexz_midplane_adj0_g0.svg", width: 100%),
  ),
  caption: [3D Hex-Z midplane fast-group ($g = 1$) forward scalar flux #phi0g(1) (left, `Viridis`) and discrete adjoint importance $phi_(0,1)^dagger$ (right, `Plasma`).],
) <fig:eigen-hex-flux-adj>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    align: horizon,
    image("results/eigen_demo/hexz_midplane_power.svg", width: 100%),
    image("results/eigen_demo/axial_flux.svg", width: 100%),
  ),
  caption: [$3.0 thin "GW"_"th"$-normalized Hex-Z midplane fission power density (`Tri(8)`, 2,688 triangles, left, `Inferno`) and 120-layer ($Delta z = 1.0 thin "cm"$) axial layer-averaged fast scalar flux profile $chevron.l phi_(0,1) chevron.r (z)$ (right).],
) <fig:eigen-power-axial>

= Coupled MOX Core + Blanket Depletion & Breeding (`deplete-demo`)

#hw-strip(deplete-meta)

A $100 times 100$ axisymmetric `RZ` fast core (10,000 cells at isotropic $1.0 thin "cm" times 1.0 thin "cm"$; $r in [0, 60] thin "cm", z in [12.5, 87.5] thin "cm"$ MOX driver surrounded by radial and axial depleted-$attach("U", tl: 238)$ blankets out to $r = 100 thin "cm", z in [0, 100] thin "cm"$) is depleted for $120 thin "EFPD"$ across 120 daily time steps ($Delta t = 1.0 thin "EFPD"$, 121 states) at $P_"th" = 1.0 thin "GW"_"th"$ using coupled `TransportSP3` (Verification Mode $k_"tol" = 1.0 times 10^(-12)$) + `BondarenkoXsProvider` + substepped `CRAM-16` (`IPF`, third-order `LE/QI` predictor-corrector). Negative core internal breeding gain ($#IBG < 0$) is more than offset by positive blanket plutonium breeding ($#EBG > 0$), maintaining net breeder performance $#BR = 1 + #IBG + #EBG > 1.0$ across the cycle (@tab:deplete-cycle).

#figure(
  kind: table,
  block[
    #set text(size: 8.3pt)
    #set table(inset: (x: 4pt, y: 4.2pt))
    #table(
      columns: (0.82fr, 1.44fr, 1.22fr, 0.92fr, 0.90fr, 0.92fr, 1.03fr),
      align: (right, right, right, right, right, right, right),
      table.header(
        [*EFPD*], [*Burnup (GWd/tHM)*], [*#keff*], [*#IBG*], [*#EBG*], [*#BR*], [*HM Mass (kg)*],
      ),
      ..for i in deplete-indices {
        let br = breeding-rows.at(i)
        let tr = ts-rows.at(i)
        (
          [#sci(br.at(0), sig: 4)],
          [#sci(br.at(1), sig: 4)],
          [#sci(tr.at(1), sig: 7)],
          [#sci(br.at(2), sig: 4)],
          [#sci(br.at(3), sig: 4)],
          [#sci(br.at(4), sig: 5)],
          [#sci(br.at(6), sig: 5)],
        )
      },
    )
  ],
  caption: [Live burnup, reactivity, breeding decomposition ($BR = 1 + IBG + EBG$), and heavy-metal mass trajectory from `docs/results/deplete_demo/`. #if deplete-stride > 1 [Showing #deplete-indices.len() evenly spaced milestone rows sampled from #deplete-n-states fine depletion states (the curves below plot all #deplete-n-states states).] else [All #deplete-n-states depletion states shown.]],
) <tab:deplete-cycle>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/deplete_demo/burnup_keff.svg", width: 100%),
    image("results/deplete_demo/burnup_breeding.svg", width: 100%),
  ),
  caption: [Cycle evolution of multiplication factor #keff (left) and breeding decomposition #BR, #EBG, #IBG (right) across all 121 daily depletion states ($Delta t = 1.0 thin "EFPD"$ over $120 thin "EFPD"$).],
) <fig:deplete-curves>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/deplete_demo/rz_boc_power_heatmap.svg", width: 100%),
    image("results/deplete_demo/rz_eoc_power_heatmap.svg", width: 100%),
  ),
  caption: [2D `RZ` ($100 times 100$, $1.0 thin "cm" times 1.0 thin "cm"$) volumetric fission power density ($"W/cm"^3$) at BOC ($0 thin "EFPD"$, left) and EOC ($120 thin "EFPD"$, right), showing fissile $attach("Pu", tl: 239)$ buildup elevating power output in the radial and axial blankets.],
) <fig:deplete-power-maps>

#figure(
  kind: image,
  image("results/deplete_demo/rz_delta_power_heatmap.svg", width: 74%),
  caption: [2D `RZ` volumetric fission power density shift $Delta P = P_"EOC" - P_"BOC"$ ($"W/cm"^3$, zero-centered `RdBu` palette), highlighting central MOX core power flattening (blue) and radial/axial blanket power gain from bred $attach("Pu", tl: 239)$ (red).],
) <fig:deplete-delta-power>

= Coupled Multi-Channel Thermal-Hydraulics & Multiphysics Feedbacks (`th-demo`)

#hw-strip(th-meta)

A $20 times 400$ axisymmetric `RZ` Superphénix-scale fast core (8,000 cells: 10 inner MOX rings at $Delta r = 8.8 thin "cm"$, 5 outer MOX rings at $Delta r = 8.0 thin "cm"$, 5 depleted-$attach("U", tl: 238)$ radial blanket rings at $Delta r = 10.0 thin "cm"$, and 400 axial layers at exact $Delta z = 0.25 thin "cm"$; $P_"th" = 1.0 thin "GW"_"th"$, $T_"in" = 668.15 thin "K"$, $mdot_"core" = 5300 thin "kg/s"$, $P_"out" = 200 thin "kPa"$) couples `TransportSP3` (Verification Mode), `BondarenkoXsProvider` (including resonant $attach("Fe", tl: 56)$ steel shielding), mass-conserving axial/radial mesh dilation (`apply_expansion`), common-plenum Cheng--Todreas flow splitting (`SchadModified` on 271-pin MOX rings; gagged low-$PeNum$ conductive liquid-sodium limit `ConstantH(8.5e4)` $"W"/("m"^2 dot.op "K")$, $NuNum approx 5$, on 91-pin $p\/D = 1.0673$ radial blanket rings), conservative liquid-sodium FVM enthalpy transport, and 104-shell (80 MOX + 24 Type 316Ti cladding) radial `TDMA` pins with Ross--Stoute gap conductance (@tab:th-summary).

#figure(
  table(
    columns: (1.58fr, 1.32fr, 1.10fr),
    align: (left, right, left),
    table.header([*Observable*], [*Value*], [*Model / Gate*]),
    [Isothermal cold #keff / Hot #keff], [#sci(th-summary.at(0), sig: 7) / #sci(th-summary.at(1), sig: 7)], [Doppler + $attach("Na", tl: 23)$ + $epsilon_z$ feedback],
    [Net power reactivity defect $Delta rho$ (pcm)], [#sci(th-summary.at(2), sig: 5)], [Stabilizing negative feedback],
    [Doppler component $Delta rho_"Dopp"$ (pcm)], [#sci(th-summary.at(17), sig: 5)], [Fuel + resonant $attach("Fe", tl: 56)$ steel],
    [Sodium density: whole-core / central IC (pcm)], [#sci(th-summary.at(18), sig: 4, plus: true) / #sci(th-summary.at(19), sig: 4, plus: true)], [IC spectral hardening vs. leakage],
    [Fuel thermal expansion component $Delta rho_"exp"$ (pcm)], [#sci(th-summary.at(20), sig: 4)], [Mass-conserving mesh dilation],
    [Anderson ($m_"AA" = 4$) vs. Picard ($m_"AA" = 0$) iters], [#th-summary.at(3) vs. #th-summary.at(4)], [$k_"tol" < 1.0 times 10^(-10)$, $Delta T < 1.0 times 10^(-5) thin "K"$],
    [Global steady energy balance rel. error], [#sci(th-summary.at(5), sig: 3)], [Conservative FVM gate $< 1.0 times 10^(-12)$],
    [Peak fuel / inner / outer clad temp. (K)], [#sci(th-summary.at(6), sig: 4) #linebreak() #sci(th-summary.at(15), sig: 4) / #sci(th-summary.at(7), sig: 4)], [316Ti solidus $1.683 times 10^3 thin "K"$],
    [Mean / peak sodium outlet temp. (K)], [#sci(th-summary.at(8), sig: 4) / #sci(th-summary.at(9), sig: 4)], [ANL/RE-95/2 EOS],
    [Radial blanket flow share (% of core)], [#sci(th-summary.at(16), sig: 3)%], [3-zone graded `RB UO2` ($K_"orif" = 280 \/ 475 \/ 2850$)],
    [Minimum boiling margin $Delta T_"sub"$ (K)], [#sci(th-summary.at(10), sig: 4)], [Local $Tsat (P_j) - Tcool > 1.0 times 10^1 thin "K"$],
    [Core pressure drop $Delta P_"core"$ (kPa)], [#sci(th-summary.at(11), sig: 4)], [Cheng--Todreas bundle loss],
    [Axial / radial thermal strain ($epsilon_z, epsilon_r$, %)], [#sci(th-summary.at(12), sig: 4) / #sci(th-summary.at(13), sig: 4)], [Mass-conserving mesh dilation],
    [Fuel-relative control rod shift $Delta z_"CR"$ (cm)], [#sci(th-summary.at(14), sig: 4, plus: true)], [Diagnostic driveline shift (rods out)],
  ),
  caption: [Coupled multiphysics steady-state equilibrium and individual single-perturbation reactivity observables from `docs/results/th_demo/th_summary.csv`. Outer iteration counts are exact discrete integers.],
) <tab:th-summary>

#figure(
  kind: table,
  block[
    #set text(size: 8.0pt)
    #set table(inset: (x: 3.2pt, y: 3.5pt))
    #pad(bottom: 4pt)[
      #table(
        columns: (0.42fr, 0.78fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
        align: (center, left, right, right, right, right, right, right, right),
        table.header(
          [*Ch*], [*Zone*], [*$mdot_c$ (kg/s)*], [*Power (MW)*], [*$T_"out"$ (K)*], [*$T_"eff,max"$ (K)*], [*$T_"fuel,max"$ (K)*], [*$T_"clad,max"$ (K)*], [*$Delta T_"boil"$ (K)*],
        ),
        ..for i in range(1, th-channels.len()) {
          let ch = th-channels.at(i)
          (
            [#ch.at(0)],
            [#ch.at(1)],
            [#sci(ch.at(2), sig: 4)],
            [#sci(ch.at(3), sig: 4)],
            [#sci(ch.at(4), sig: 4)],
            [#sci(ch.at(5), sig: 4)],
            [#sci(ch.at(6), sig: 4)],
            [#sci(ch.at(7), sig: 4)],
            [#sci(ch.at(8), sig: 4)],
          )
        },
      )
    ]
  ],
  caption: [Per-ring common-plenum mass flow, thermal power, outlet sodium temperature, peak pellet/clad temperatures, and subcooling margin from `docs/results/th_demo/channels.csv`. Channel indices (`Ch`) are discrete radial ring identifiers.],
) <tab:th-channels>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/th_demo/rz_t_fuel_heatmap.svg", width: 100%),
    image("results/th_demo/rz_t_na_heatmap.svg", width: 100%),
  ),
  caption: [2D `RZ` ($20 times 400$, exact $Delta z = 0.25 thin "cm"$) converged effective Doppler fuel temperature $Teff(r, z)$ (left, `Inferno`) and liquid-sodium temperature $Tcool(r, z)$ (right, `Viridis`) at $1.0 thin "GW"_"th"$.],
) <fig:th-rz-maps>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/th_demo/pin_radial_temp.svg", width: 100%),
    image("results/th_demo/picard_convergence.svg", width: 100%),
  ),
  caption: [Peak-node 104-shell (80 MOX + 24 clad) radial pin profile $T(r)$ across the central bore, annular MOX pellet, Ross--Stoute gas gap, and Type 316Ti cladding (left), and Anderson-accelerated ($m_"AA" = 4$) vs. plain Picard residual decay (right).],
) <fig:th-pin-conv>

= Stiff Fast-Reactor Transients & `KGH` Feedback Verification (`transient-demo` & `kgh-bench`)

#hw-strip(trans-meta)

Two coupled multiphysics time-domain and stationary perturbation gates validate Milestone `M6` on CPU prior to 3D `Blackwell` GPU deployment: (i) a 100-step Verification-mode coupled null transient starting from $1\/k_0$-normalized critical equilibrium (`IrradiationHistory::Equilibrium`, 23-group `ANSI/ANS-5.1` decay heat), and (ii) a calibrated $+1.15 thin #beff$ super-prompt-critical rod-ejection excursion ($1.0 thin "ms"$ linear central-bank withdrawal over $12.0 thin "ms"$, $P_"th" (0) = 4.00 times 10^7 thin "W"$) on a refined $8 times 20$ `RZ` mesh (160 cells, 44-shell `32 MOX + 12 clad` pins, `ThModelConfig::verification()`) cross-checking adaptive `PCQM` (3-stage 5th-order `Radau IIA` PRK micro-stepping, Creusot `C14` macro-step controller, `eta_tol = 1e-4`) against 2,400-step ($Delta t = 5 thin mu"s"$) un-factored `Direct BDF-2`, with exact radial-`TDMA` Schur-complement Robin linearization stabilizing implicit pin--sodium coupling across all time steps (@tab:transient-summary).

#figure(
  table(
    columns: (1.62fr, 1.30fr, 1.08fr),
    align: (left, right, left),
    table.header([*Observable*], [*Value*], [*Model / Gate*]),
    [Null-transient max drift (PCQM / BDF-2)], [#sci(trans-summary.at(0), sig: 3) / #sci(trans-summary.at(1), sig: 3)], [Gate $< 1.0 times 10^(-10)$ over 100 steps],
    [Calibrated static rod worth (\$)], [#sci(trans-summary.at(2), sig: 4)], [Central $attach("B", tl: 10)$ curtain ($1.15 thin beta_"eff"$)],
    [Peak power (PCQM / Direct BDF-2, W)], [#sci(trans-summary.at(3), sig: 4) / #sci(trans-summary.at(4), sig: 4)], [Prompt excursion burst],
    [Peak power mismatch (`PCQM` vs. `BDF-2`, %)], [#sci(trans-summary.at(5), sig: 3)%], [Cross-check gate $< 5.0 times 10^(-1)%$],
    [Integrated energy (PCQM / Direct BDF-2, MJ)], [#sci(trans-summary.at(6), sig: 4) / #sci(trans-summary.at(7), sig: 4)], [Over $1.20 times 10^1 thin "ms"$ excursion],
    [Total energy mismatch (`PCQM` vs. `BDF-2`, %)], [#sci(trans-summary.at(8), sig: 3)%], [Cross-check gate $< 2.0 times 10^(-1)%$],
    [Macro-steps (`PCQM` (rej.) vs. `BDF-2`)], [#trans-summary.at(9) (#trans-summary.at(10)) vs. #trans-summary.at(11)], [Exact discrete step counts],
    [Peak fuel / outer clad / sodium temp. (K)], [#sci(trans-summary.at(12), sig: 4) / #sci(trans-summary.at(13), sig: 4) / #sci(trans-summary.at(14), sig: 4)], [Within solidus limits],
    [Minimum sodium boiling margin $Delta T_"sub"$ (K)], [#sci(trans-summary.at(15), sig: 4)], [Well above boiling alarm],
  ),
  caption: [Null-transient conservation and calibrated $+1.15 thin #beff$ rod-ejection cross-check observables from `docs/results/transient_demo/transient_summary.csv`. Step and rejection counts are exact discrete integers.],
) <tab:transient-summary>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/transient_demo/power_pcqm_vs_bdf2.svg", width: 100%),
    image("results/transient_demo/power_log_pcqm_vs_bdf2.svg", width: 100%),
  ),
  caption: [Calibrated $+1.15 thin #beff$ super-prompt-critical rod-ejection power excursion $P(t) \/ P_0$ comparing solid blue `PCQM` (`Radau IIA`) overlapped by dashed red `Direct BDF-2` on linear scale (left) and base-10 logarithmic scale $log_(10)(P(t) \/ P_0)$ (right).],
) <fig:transient-power>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/transient_demo/reactivity_pcm.svg", width: 100%),
    image("results/transient_demo/peak_temps_k.svg", width: 100%),
  ),
  caption: [Dynamic reactivity trajectory $rho(t)$ (`pcm`, left, crossing the dashed red $1.00 thin #beff = #sci(trans-summary.at(17), sig: 4) thin "pcm"$ prompt-critical line to peak near $#sci(trans-summary.at(18), sig: 4) thin "pcm"$ at $t approx 1.0 thin "ms"$ before Doppler quenching pulls $rho(t)$ back below $#beff$ to $#sci(trans-summary.at(19), sig: 4) thin "pcm"$ per Nordheim--Fuchs burst symmetry) and core-wide peak fuel, cladding, and sodium temperatures (right, with dashed blue $T_"Na,max"$ drawn over solid amber $T_"clad,max"$ along the $approx 708 thin "K"$ baseline over the brief millisecond burst).],
) <fig:transient-rho-temp>

== Stationary Superphénix `KGH` Feedback Benchmark (`kgh-bench`)

#hw-strip(kgh-meta)

Four coupled Anderson--Picard steady states on the $20 times 400$ (104-shell pin) 20-ring Superphénix-scale `RZ` core (nominal $1.0 thin "GW"_"th"$, $+10 thin "K"$ inlet temperature $T_"in"$, $-10\%$ core mass flow changing core $Delta T_c$, and simultaneous $+5\%$ power $+$ $+5\%$ flow) quantify the stationary reactivity balance $Delta rho = k thin Delta T_"in" + g thin Delta(Delta T_c) + h thin Delta P$ with active diagrid, Superphénix preset ($w_"pad" = 0.0$, disabling cantilever above-core load-pad flowering per Garcia-Cervantes p. 225 while keeping $w_"pad"$ configurable for Phénix-class cores), and differential `CRDL` control-rod insertion (@tab:kgh-summary). Because this benchmark currently runs on the fast synthetic 2-group cross-section deck (`KGH-BENCH-M6`) rather than full-core 33-group `JEFF-3.3` (`M7a`), magnitude discrepancies vs. Garcia-Cervantes Table 9.7 plant values reflect the 2-group synthetic core enrichment and Doppler/rod weights, while verifying negative reactivity signs across all three channels ($k < 0$, $g < 0$, $h < 0$).

#figure(
  table(
    columns: (1.58fr, 1.18fr, 1.24fr),
    align: (left, right, left),
    table.header([*Observable*], [*ATOME (2-grp RZ)*], [*Superphénix Ref. / Notes*]),
    [Inlet coefficient $k$ ($"pcm/K"$)], [#sci(kgh-summary.at(0), sig: 4)], [#sci(kgh-summary.at(3), sig: 3) (Table 9.7 Ref.)],
    [Core temperature-rise coeff. $g$ ($"pcm/K"$)], [#sci(kgh-summary.at(1), sig: 4)], [#sci(kgh-summary.at(4), sig: 3) (Table 9.7 Ref.)],
    [Power coefficient $h$ ($"pcm/%"$)], [#sci(kgh-summary.at(2), sig: 4)], [#sci(kgh-summary.at(5), sig: 3) (Table 9.7 Ref.)],
    [Nominal criticality $k_0$ / $Delta T_c$ (K)], [#sci(kgh-summary.at(6), sig: 7) / #sci(kgh-summary.at(7), sig: 4)], [$P_"nom" = #sci(kgh-summary.at(8), sig: 4) thin "MW"_"th"$],
    [$Delta rho(+10 thin "K" thin T_"in")$ (pcm)], [#sci(kgh-summary.at(9), sig: 4)], [Diagrid + `CRDL` + Doppler ($w_"pad" = 0$)],
    [$Delta rho(-10\% thin mdot_"core")$ (pcm)], [#sci(kgh-summary.at(10), sig: 4)], [`CRDL` + core heating ($w_"pad" = 0$)],
    [$Delta rho(+5\% thin P, +5\% thin mdot)$ (pcm)], [#sci(kgh-summary.at(11), sig: 4)], [Doppler + $epsilon_z$ + prompt $+H_0 epsilon_z$ `CRDL` ($h = "FC"_"Dop" + "FC"_"Fuel" + "FC"_"Cr"$)],
  ),
  caption: [3-perturbation `KGH` stationary reactivity feedback coefficients and perturbation shifts from `docs/results/kgh_bench/kgh_summary.csv` compared with Superphénix start-up measurements (Garcia-Cervantes Table 9.7).],
) <tab:kgh-summary>

= Full-Core 919-Hex 3D SFR Validation & Pin Power Reconstruction (`m7a-scorecard`)

#hw-strip(m7a-meta)

Milestone `M7a` (Tier 1 `v1.5`) scales *Atome* from 7-hex and 20-ring `RZ` reduced cores to the full canonical 919-assembly Superphénix honeycomb (`data/core_maps/superphenix_919.json`: 190 `IC` MOX, 168 `OC` MOX, 225 `RB` $attach("U", tl: 238)$ blanket, 21 `SCP` main control rods in `6+15` curtains, 3 `SAC` backup shutdown rods, 18 `DIMEP` diluents, and 294 steel reflectors) extruded across a $2.00 thin "m"$ 5-zone axial column (lower/upper plena, $0.30 thin "m"$ lower/upper axial blankets, and $1.00 thin "m"$ active MOX) resolved here at full Tier-1 `Tri(1) × 40`-layer resolution (`220,560` 3D wedge cells across `(4,6,20,6,4)` axial zones, $k_"tol" = 1.0 times 10^(-10)$). Coupled ARO Hot Full Power ($3.00 thin "GW"_"th"$, $16 thin 400 thin "kg/s"$) `TransportSP3` + Anderson-TH (`1.0e-3 K` convergence gate) drives `941` explicit 32-shell (`24 + 8`) radial `TDMA` pins (358 average MOX + 358 paired peak MOX + 225 average `RB`) with 4-zone graded fissile MOX (`ASS1`--`ASS4`, $K_"orif" = 10.0\/16.5\/13.5\/38.0$) plus 3-zone graded radial blanket orificing ($K_"orif" = 280\/660\/3400$, matched to `superphenix_919.json`) and reconstructs individual pin powers across all `117,493` fuel and blanket pins via Schema `1.5.0` `/pin_recon` form factors, alongside `Conf1`/`Conf2` isothermal start-up physics, exact `Tri(1)` $C_3$ $120 degree$ sector (`307`-SA × `40L`) parity, $K_D = Delta rho \/ ln(T_2 \/ T_1)$, and Na-void diagnostics on the builtin `BUILTIN-SPX-V15-2G` synthetic 2-group bundle (`--bundle <dir>` drops in Colab `JEFF-3.3` ECCO-33 data without code changes) (@tab:m7a-spx-summary, @tab:m7a-pin-recon). Every forward eigensolve of the run (`Conf1`/`Conf2`, Doppler, Na void, the 11 S-curve states and each Anderson-TH iterate) is accelerated by 1-group `odCMFD` whose coarse problem lives on one node per hexagon and axial layer (`36,760` nodes for the `220,560` wedges; Creusot `C27` block aggregation), condensed exactly from the fine #SP3 reaction rates and face currents and solved with slab-parallel `ILU(0)` sweeps (`C26`); the converged fine-mesh eigenpair is the same fixed point (reported observables unchanged to their printed digits, residual-level diagnostics below $10^(-6) thin "pcm"$), while the end-to-end wall time drops about threefold. The `Conf2` discrete adjoint behind #beff and $Lambda$ runs on the same aggregated `odCMFD` applied to the transposed problem (reverse-order adjoint group sweeps, $F^T$ sources, coarse tables collapsed from $S_0^T$ with $chi$ and $nu Sigma_f$ swapped, exact because the within-group #SP3 blocks are symmetric), gated on $abs(#keffAdj - #keff) < 10^(-7)$.

#figure(
  table(
    columns: (1.62fr, 1.18fr, 1.20fr),
    align: (left, right, left),
    table.header([*Observable*], [*Value*], [*Model / Gate*]),
    [3D core geometry (SAs / 3D cells / axial)], [#spx-summary.at(0) / #spx-summary.at(1) / #spx-summary.at(2)], [Canonical 919-hex `Tri(1)` `2.00 m` stack],
    [Reconstructed pins / Explicit `TDMA` pins], [#spx-summary.at(3) / #spx-summary.at(4)], [`C16`/`C17`-verified indexing],
    [Start-up #keff (`Conf1` ARO / `Conf2` 40% `SCP`)], [#sci(spx-summary.at(5), sig: 7) / #sci(spx-summary.at(6), sig: 7)], [Synthetic 2-group Schema `1.5.0`],
    [Adjoint mismatch $abs(keffAdj - #keff)$ (pcm)], [#sci(spx-summary.at(7), sig: 4)], [Gate $< 1.0 times 10^(-4) thin "pcm"$],
    [1/3 sector (`307`-SA) vs. `919`-SA parity (pcm)], [#sci(spx-summary.at(22), sig: 3)], [Exact $C_3$ quotient $< 1.0 times 10^(-3) thin "pcm"$],
    [Kinetics (#beff `pcm` / #LambdaGen `s`)], [#sci(spx-summary.at(8), sig: 4) / #sci(spx-summary.at(9), sig: 4)], [Discrete adjoint bilinear weights],
    [Doppler constant $K_D$ (pcm)], [#sci(spx-summary.at(10), sig: 4)], [$Delta rho \/ ln(T_2\/T_1)$, fuel + $attach("Fe", tl: 56)$ (`2G` XS)],
    [Na void worth: whole core / `IC` (pcm)], [#sci(spx-summary.at(11), sig: 4, plus: true) / #sci(spx-summary.at(12), sig: 4, plus: true)], [Positive spectral hardening (`2G` XS)],
    [`21-SCP` full-insertion bank worth (pcm)], [#sci(spx-summary.at(13), sig: 4)], [11-point `S`-curve (`0%..100%`)],
    [Radial blanket coolant flow share (%)], [#sci(spx-summary.at(15), sig: 3)%], [4-zone MOX + 3-zone `RB` (`5--15%` gate)],
    [Peak fuel avg / hotspot pin temp. (K)], [#sci(spx-summary.at(16), sig: 4) / #sci(spx-summary.at(17), sig: 4)], [Margin below $3.023 times 10^3 thin "K"$ solidus],
    [Peak inner clad / max Na outlet temp. (K)], [#sci(spx-summary.at(18), sig: 4) / #sci(spx-summary.at(19), sig: 4)], [Well within 316Ti / Na limits],
    [TH energy balance / Pin-recon rel. err.], [#sci(spx-summary.at(14), sig: 3) / #sci(spx-summary.at(20), sig: 3)], [Both $< 1.0 times 10^(-12)$],
  ),
  caption: [Full-core 919-assembly Superphénix Start-Up Part I (`Tri(1) × 40L` = `220,560` cells) and coupled 3D ARO Hot Full Power (`3.00 GWth`, 32-shell `TDMA` pins) observables from `docs/results/m7a_scorecard/spx_startup/spx_startup_summary.csv`. Discrete assembly, cell, layer, and pin counts are exact integers.],
) <tab:m7a-spx-summary>

#figure(
  table(
    columns: (0.85fr, 0.70fr, 0.85fr, 0.90fr, 1.00fr, 1.00fr, 1.10fr),
    align: (left, right, right, right, right, right, right),
    table.header(
      [*Core Zone*], [*SAs*], [*Pins*], [*Max $F_q$*], [*Peak Pin (kW)*], [*Zone Power (MW)*], [*Max Cons. Err.*],
    ),
    ..for i in range(1, spx-pin-recon.len()) {
      let r = spx-pin-recon.at(i)
      (
        [#r.at(0)],
        [#r.at(1)],
        [#r.at(2)],
        [#sci(r.at(3), sig: 5)],
        [#sci(r.at(4), sig: 4)],
        [#sci(r.at(5), sig: 5)],
        [#sci(r.at(6), sig: 3)],
      )
    },
  ),
  caption: [Tier 1 Schema `1.5.0` pin-power reconstruction inventory, intra-assembly peaking, zone power split, and per-assembly energy conservation across all `117,493` pins from `docs/results/m7a_scorecard/spx_startup/spx_pin_recon_summary.csv`. Assembly and pin counts are exact discrete integers.],
) <tab:m7a-pin-recon>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7a_scorecard/spx_startup/spx_core_zones.svg", width: 100%),
    image("results/m7a_scorecard/spx_startup/spx_assembly_power.svg", width: 100%),
  ),
  caption: [Canonical 919-assembly Superphénix core map with discrete 7-color categorical legend (left: `IC MOX` (190), `OC MOX` (168), `RB UO2` (225), `SCP` (21), `SAC` (3), `DIMEP` (18), `Refl` (294)) and coupled 3D ARO Hot Full Power assembly distribution (right, showing flattened two-zone `IC`/`OC` MOX radial power matching #sci(spx-pin-recon.at(1).at(4), sig: 4) vs. #sci(spx-pin-recon.at(2).at(4), sig: 4) kW peak pins).],
) <fig:m7a-core-power>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7a_scorecard/spx_startup/spx_peak_pin_fq.svg", width: 100%),
    image("results/m7a_scorecard/spx_startup/spx_t_na_outlet.svg", width: 100%),
  ),
  caption: [Reconstructed intra-assembly hot-pin peaking factor $F_q$ across all 358 MOX and 225 radial blanket subassemblies (left) and subassembly liquid-sodium outlet temperatures $T_"Na,out"$ under 4-zone graded fissile MOX (`ASS1`--`ASS4`), 3-zone graded `RB` orificing, and 919-channel plenum flow splitting (right).],
) <fig:m7a-pin-tna>

== Control Rod Worth, `OECD/NEA` Burnup & Phénix EOL `CRW`

Beyond the 3D Superphénix Start-Up Part I core, `m7a-scorecard` runs two international SFR benchmark suites under identical provenance tracking: the `OECD/NEA` SFR 3-core burnup benchmark (`oecd_sfr_bench`, 365-EFPD 48-step `LE/QI` + `CRAM-16` on commensurate `60 × 60 RZ` in Verification Mode) and the Superphénix `-25 pcm` negative reactivity insertion (`NRI`) + Phénix End-of-Life (`TECDOC-1742`) control-rod withdrawal (`CRW`) transient suite on `8 × 18 RZ` (44-shell pins) with toggleable above-core load-pad (`ACLP`) flowering $w_"pad"$ (@tab:m7a-oecd-phenix, @fig:m7a-csd-oecd, @fig:m7a-nri-phenix).

#let oecd-boc = oecd-rows.at(1)
#let oecd-eoc = oecd-rows.last()

#figure(
  table(
    columns: (1.50fr, 1.22fr, 1.28fr),
    align: (left, right, left),
    table.header([*Observable / Benchmark Core*], [*Value*], [*Cycle Scope / Gate*]),
    ..for i in range(1, oecd-cores.len()) {
      let r = oecd-cores.at(i)
      (
        [`OECD/NEA` #r.at(0) (#r.at(1))],
        [#sci(r.at(3), sig: 6) / #sci(r.at(4), sig: 6)],
        [#sci(r.at(5), sig: 4) pcm · #BR #sci(r.at(6), sig: 4) / #sci(r.at(7), sig: 4)],
      )
    },
    [`OECD/NEA` `Oxide` burnup (`GWd/tHM`)], [#sci(m7a-card.at(13), sig: 4)], [`365 EFPD`, 48 `LE/QI` + `CRAM-16` steps],
    [Superphénix `-25 pcm` `NRI` max $Delta t_"shape"$ (ms)], [#sci(m7a-card.at(16), sig: 4)], [Gate $>= 5.00 times 10^1 thin "ms"$ (`pcqm_ctrl` C14)],
    [Phénix `CRW` ($w_"pad" = 0.5$ `ACLP` on)], [#sci(phenix-summary.at(2), sig: 5) $P\/P_0$], [$Delta T_"out" = #sci(phenix-summary.at(4), sig: 4) thin "K"$ · $T_"fuel" = #sci(phenix-summary.at(6), sig: 4) thin "K"$],
    [Phénix `CRW` ($w_"pad" = 0.0$ `ACLP` off)], [#sci(phenix-summary.at(3), sig: 5) $P\/P_0$], [$Delta T_"out" = #sci(phenix-summary.at(5), sig: 4) thin "K"$ (flowering off)],
    [Full `m7a-scorecard` end-to-end wall time (s)], [#sci(m7a-card.at(18), sig: 3)], [`919`-SA 3D + 3-core `OECD` + `NRI`/`CRW`],
  ),
  caption: [`OECD/NEA` 3-core SFR burnup (`Oxide`, `Carbide`, `Metallic`, `60 × 60 RZ`, 48 `LE/QI` steps; `BOC` / `EOC` #keff in Value column) and Superphénix `NRI` / Phénix EOL `CRW` (`160 MW` scaled `8 × 18` model, `100 cm` bank) observables from `docs/results/m7a_scorecard/oecd_burnup/oecd_cores_summary.csv`, `phenix_crw/phenix_crw_summary.csv`, and `scorecard.csv`.],
) <tab:m7a-oecd-phenix>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7a_scorecard/spx_startup/spx_csd_scurve.svg", width: 100%),
    image("results/m7a_scorecard/oecd_burnup/oecd_keff_burnup.svg", width: 100%),
  ),
  caption: [Warm-started 11-point `21-SCP` main control-rod bank integral reactivity worth S-curve (left, `0%--100%`, `spx_startup/spx_csd_scurve.svg`) and `OECD/NEA` 365-EFPD 3-core (`Oxide`, `Carbide`, `Metallic`) cycle #keff evolution (right, `oecd_burnup/oecd_keff_burnup.svg`).],
) <fig:m7a-csd-oecd>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7a_scorecard/phenix_crw/spx_nri_step_relaxation.svg", width: 100%),
    image("results/m7a_scorecard/phenix_crw/phenix_crw_power_temp.svg", width: 100%),
  ),
  caption: [Adaptive `PCQM` macro-step relaxation $Delta t_"shape"$ up to `500 ms` after a `-25 pcm` Superphénix negative reactivity insertion (left) and Phénix EOL control-rod withdrawal relative power with `ACLP` flowering ($w_"pad" = 0.5$, red) vs. disabled `ACLP` ($w_"pad" = 0.0$, dashed blue) (right).],
) <fig:m7a-nri-phenix>

= Level 2 Trigonal-$Z$ Nodal #SP3, `1G`/`2G` `odCMFD` & Rod-Cusping Re-Validation (`m7b-bench`)

#hw-strip(m7b-meta)

Milestone `M7b` (`v1.5+`) upgrades the neutronics engine with three complementary capabilities proved against Creusot `C24`--`C28` invariants (`atome_kernel::{nodal, axial, slab, aggregate, damping}`; `Proved (190 files)` and `63/63` Kani harnesses in `atome-kernel`): (1) a CMFD-accelerated Level 2 Trigonal-$Z$ Nodal Expansion Method (`TrigonalNemSolver`, zero-alloc `BiCgStab`, `use_cmfd_accel: true`, and `NodalAxisMode::{Full3d, AxialOnly, RadialOnly}`) combining analytical 1D #SP3 two-node hyperbolic + quadratic polynomial solutions, Nonlinear Nodal-Equivalence Iteration (`NLI` via $hat(D)$), quadratic transverse leakage, and exact algebraic discrete transpose adjoints (`< 1.0e-6 pcm`); (2) 1-group and 2-group Optimally Damped Coarse-Mesh Finite Difference (`odCMFD`) acceleration (`1G-CMFD` / `2G-CMFD`) atop multi-group #SP3/`P1` sweeps; and (3) continuous partial-node control-rod weighting (`AxialRodWeights` + `blend_partial_rod_macro_xs`) eliminating axial rod-cusping steps. The fine-mesh `Tri(1)`/`Tri(2)` `FVM` oracles converge on hexagon-aggregated `1G-CMFD` (`C27`), and the `NLI` loop releases its $hat(D)$ under-relaxation ($omega = 0.5 arrow.r 1$) once the nodal current residual falls below $10^(-3)$ (the fixed point does not depend on $omega$), roughly halving the nodal updates with identical converged #keff. The `odCMFD` prolongation follows the `C28` damping ladder ($omega in {1, 1\/2, 1\/4, 1\/8}$, halved after a fission-source spike and restored after every other cycle, convergence accepted only from an $omega = 1$ cycle), which takes the `SPX-919-33G` `1G-CMFD` and `2G-CMFD` rows of @tab:m7b-cmfd from 82 and 111 cycles to about 40 with flux errors against a $10^(-12)$-residual reference on par with `Wielandt` ($approx 4 times 10^(-9)$).

== Axial Refinement: Trigonal-$Z$ `NEM` vs. Level 1 `FVM-SP3`

On a 7-hex `Tri(1)` heterogeneous 3D core (`MOX` driver, upper/lower blankets, and perimeter `B4C` absorber), sweeping active and blanket axial planes proportionally at $N_z^"act" \/ N_z^"blk" = 4$ across $(N_z^"act", N_z^"blk") in {(4,1), (8,2), (12,3), (16,4), (20,5)}$ (`6..30` total planes) against ultra-fine `120`-plane `(80, 20)` `Tri(1)` and `Tri(3)` `FVM-SP3` (Verification Mode) / `NEM` ($k_"tol" = 1.0 times 10^(-11)$, $hat(D)_"tol" = 1.0 times 10^(-10)$) references confirms smooth, monotonic multi-fold axial and radial error reduction (@tab:m7b-convergence, @fig:m7b-conv-cmfd). On homogeneous 3D bare-core verification (`m7b_nem`), `TrigonalNemSolver` achieves Richardson convergence orders $p = 3.54$ (`SP3` DirichletZero), $p = 3.57$ (`P1` DirichletZero), and $p = 3.84$ (`P1` Albedo `0.0`), with `4.30x` axial error reduction at 8 planes under `SP3` Albedo `0.0` (`15.91` vs. `68.47 pcm` for `FVM`).

#figure(
  block[
    #set text(size: 7.7pt)
    #set table(inset: (x: 3.0pt, y: 4.0pt))
    #table(
      columns: (0.62fr, 0.54fr, 1.06fr, 1.06fr, 0.96fr, 0.96fr, 0.78fr, 0.96fr, 0.96fr, 0.78fr),
      align: (right, right, right, right, right, right, right, right, right, right),
      table.header(
        [*$N_z^"act"\/"tot"$*], [*Cells*], [*`FVM` #keff*], [*`NEM` #keff*], [*`FVM` ax. (pcm)*], [*`NEM` ax. (pcm)*], [*Ax. Red. ($times$)*], [*`FVM` Tri3 (pcm)*], [*`NEM` Tri3 (pcm)*], [*Tri3 Red. ($times$)*],
      ),
      ..for i in range(1, m7b-conv-rows.len()) {
        let r = m7b-conv-rows.at(i)
        (
          [#r.at(0)/#r.at(1)],
          [#r.at(2)],
          [#sci(r.at(3), sig: 7)],
          [#sci(r.at(4), sig: 7)],
          [#sci(r.at(5), sig: 4)],
          [#sci(r.at(6), sig: 4)],
          [#sci(r.at(7), sig: 3)],
          [#sci(r.at(8), sig: 4)],
          [#sci(r.at(9), sig: 4)],
          [#sci(r.at(10), sig: 3)],
        )
      },
    )
  ],
  caption: [7-hex `Tri(1)` 3D #SP3 proportional blanket refinement sweep (`(4,1)..(20,5)` active/blanket planes) comparing Level 1 `FVM-SP3` and Level 2 `TrigonalNemSolver` against `120`-plane (`(80,20)`) `Tri(1)` axial and `Tri(3)` reference eigenvalues (`docs/results/m7b_validation/m7b_convergence.csv`). Reported pcm discrepancies here are eigenvalue shifts $abs(Delta k) times 10^5$ (unlike reactivity shifts $Delta rho = (1\/k_1 - 1\/k_2) times 10^5$ in @tab:m7b-spx-summary, differing by $1\/k^2 approx 6 times$ at $k approx 0.41$). Plane and cell counts are exact discrete integers.],
) <tab:m7b-convergence>

== `1G` & `2G` `odCMFD` Acceleration on `2G`, `33G` `91-SA` & `33G` `919-SA` Cores

Pairing fine-group #SP3 transport sweeps with 1-group (`1G-CMFD`) or 2-group (`2G-CMFD`, `fast_split = 11` on `ECCO-33`) coarse-mesh finite-difference acceleration preserves exact fixed-point eigenvalues ($abs(Delta #keff) < 1.0 times 10^(-11)$ at tightened verification tolerances $k_"tol" = 1.0 times 10^(-10)$, $"fiss_tol" = 1.0 times 10^(-9)$) across `2G-HexZ` (`307`-hex $times 6$), `ECCO-33-HexZ` (`91`-hex $times 6$), and full 919-assembly `SPX-919-33G` (`16,542` cells $times$ `33` groups, $#keff = #sci(m7b-cmfd-rows.at(7).at(4), sig: 7)$) (@tab:m7b-cmfd, @fig:m7b-conv-cmfd). On `SPX-919-33G`, `1G-CMFD` cuts fine sweeps by #sci(m7b-cmfd-rows.at(8).at(9), sig: 3)-fold (#m7b-cmfd-rows.at(7).at(8) $->$ #m7b-cmfd-rows.at(8).at(8)) and converges cleanly below `max_cycles` to $abs(Delta #keff) = #sci(m7b-cmfd-rows.at(8).at(5), sig: 3)$ ($L_2 = #sci(m7b-cmfd-rows.at(8).at(6), sig: 3)$) in $#sci(float(m7b-cmfd-rows.at(8).at(10)) / 1000, sig: 3) thin "s"$ (#sci(m7b-cmfd-rows.at(8).at(11), sig: 3)-fold wall speedup), while `2G-CMFD` (Pass 3 symmetric backward-sweep `SBGS`, stabilized local `ILU(0)`, and adaptive coarse tolerance) cuts sweeps by #sci(m7b-cmfd-rows.at(9).at(9), sig: 3)-fold (#m7b-cmfd-rows.at(7).at(8) $->$ #m7b-cmfd-rows.at(9).at(8)) in $#sci(float(m7b-cmfd-rows.at(9).at(10)) / 1000, sig: 3) thin "s"$ ($abs(Delta #keff) = #sci(m7b-cmfd-rows.at(9).at(5), sig: 3)$).

#figure(
  block[
    #set text(size: 7.5pt)
    #set table(inset: (x: 3.0pt, y: 4.0pt))
    #table(
      columns: (1.05fr, 0.36fr, 0.56fr, 0.88fr, 1.12fr, 0.96fr, 0.94fr, 0.62fr, 0.68fr, 0.86fr, 0.70fr),
      align: (left, right, right, left, right, right, right, right, right, right, right),
      table.header(
        [*Case*], [*$G$*], [*Cells*], [*Solver*], [*#keff*], [*$abs(Delta #keff)$*], [*#Phi $L_2$*], [*Sweeps*], [*Red. ($times$)*], [*Wall (ms)*], [*Speedup ($times$)*],
      ),
      ..for i in range(1, m7b-cmfd-rows.len()) {
        let r = m7b-cmfd-rows.at(i)
        (
          [#raw(r.at(0))],
          [#r.at(1)],
          [#r.at(2)],
          [#raw(r.at(3))],
          [#sci(r.at(4), sig: 7)],
          [#sci(r.at(5), sig: 3)],
          [#sci(r.at(6), sig: 3)],
          [#r.at(8)],
          [#sci(r.at(9), sig: 3)],
          [#sci(r.at(10), sig: 3)],
          [#sci(r.at(11), sig: 3)],
        )
      },
    )
  ],
  caption: [Baseline `Wielandt` vs. `1G-CMFD` and `2G-CMFD` #SP3 eigenvalue convergence, sweep reduction, and wall-clock speedup on `2G` (`307`-hex $times 6$), `33G` `ECCO-33` (`91`-hex $times 6$), and full `919`-SA `SPX-919-33G` (`16,542` cells $times$ `33` groups) 3D Hex-Z cores (`docs/results/m7b_validation/m7b_cmfd_bench.csv`).],
) <tab:m7b-cmfd>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7b_validation/m7b_nem_vs_fvm_convergence.svg", width: 100%),
    image("results/m7b_validation/m7b_cmfd_speedup.svg", width: 100%),
  ),
  caption: [Proportional axial/blanket refinement convergence of Level 2 Trigonal-$Z$ `NEM` vs. Level 1 `FVM-SP3` against `120`-plane `Tri(1)` and `Tri(3)` references on the 7-hex `Tri(1)` core (left) and fine-group sweep reduction plus `log10`-scale wall-clock speedup of `1G-CMFD` and `2G-CMFD` across `2G`, `33G` `91-SA`, and `33G` `919-SA` Superphénix cores (right).],
) <fig:m7b-conv-cmfd>

== Full 919-SA Superphénix Re-Validation, `Tri(2)` Oracle & Rod-Cusping S-Curve

Evaluating the coarse 18-layer 919-assembly Superphénix Start-Up model (`Conf1` ARO and `Conf2` 40% `SCP` insertion across #m7b-summary.at(2) axial layers, #m7b-summary.at(1) `Hex1` cells at tightened $k_"tol" = 1.0 times 10^(-10)$) directly compares `FVM-SP3` (`0.9976530` / `0.9877330`), `1G-CMFD`, and CMFD-accelerated Level 2 `NEM-SP3` ($#sci(float(m7b-summary.at(16)) / 1000, sig: 3) thin "s"$ for `Conf1` + `Conf2` + adjoint) against Section 7's full `Tri(1) × 40`-layer reference (`0.9887800` / `0.9779729`) (@tab:m7b-spx-summary). Notice that 18-layer `Hex1 NEM` (`0.9875627` / `0.9766573`) lands close to the `220,560`-cell `Tri(1) × 40L` core by capturing steep radial/axial leakage that coarse `Hex1 FVM` misses. Level 2 `NEM` maintains exact algebraic discrete adjoint parity ($abs(#keffAdj - #keff) = #sci(m7b-summary.at(10), sig: 3) thin "pcm" < 1.0 times 10^(-6) thin "pcm"$), reproduces #beff within $0.39 thin "pcm"$ ($#sci(m7b-summary.at(13), sig: 4)$ vs. $#sci(m7b-summary.at(12), sig: 4) thin "pcm"$), and captures radial flux redistribution across MOX/blanket interfaces (`RMS` $#sci(m7b-summary.at(18), sig: 3)%$, max $#sci(m7b-summary.at(17), sig: 3)%$, @fig:m7b-spx-cusp left). Extending the `Conf1` oracle directly onto the full #m7b-summary.at(19)-SA 18-layer core against a fine `18L` `Tri(2)` `FVM` reference (#m7b-summary.at(20) full-core cells, $#keff = #sci(m7b-summary.at(21), sig: 7)$ in $#sci(float(m7b-summary.at(22)) / 1000, sig: 3) thin "s"$), CMFD-accelerated `Tri(1)` `Full3d` `NEM` (`99,252` cells) solves in $#sci(float(m7b-summary.at(42)) / 1000, sig: 3) thin "s"$ and slashes fueled-assembly power discrepancy from `Hex1` `FVM`'s $#sci(m7b-summary.at(25), sig: 3)%$ max / $#sci(m7b-summary.at(26), sig: 3)%$ `RMS` down to $#sci(m7b-summary.at(40), sig: 3)%$ max / $#sci(m7b-summary.at(41), sig: 3)%$ `RMS`. Splitting `NEM` by `NodalAxisMode` alongside a full #m7b-summary.at(19)-SA `60`-layer (`axial_zone_layers(60) = (6,9,30,9,6)`) `Tri(1)` `FVM` axial continuum check (#m7b-summary.at(63) cells, $#keff = #sci(m7b-summary.at(64), sig: 7)$, $#sci(float(m7b-summary.at(68)) / 1000, sig: 3) thin "s"$) reconciles the $#sci(m7b-summary.at(39), sig: 4, plus: true) thin "pcm"$ offset against `18L` `Tri(2)` `FVM` and restores strict axial monotonicity across Tables 8 and 13 on the identical `919`-SA core (`18L` `Tri(1)` #sci(m7b-summary.at(33), sig: 7) $>$ `40L` `Tri(1)` `0.9887800` $>$ `60L` `Tri(1)` #sci(m7b-summary.at(64), sig: 7)): `18L` `Tri(1)` `FVM` carries a $#sci(m7b-summary.at(69), sig: 4, plus: true) thin "pcm"$ coarse-axial over-reactivity bias relative to `60L` `Tri(1)`, which `AxialOnly` `NEM` ($#sci(float(m7b-summary.at(57)) / 1000, sig: 3) thin "s"$) removes to within $#sci(m7b-summary.at(70), sig: 4, plus: true) thin "pcm"$ ($#sci(m7b-summary.at(55), sig: 3)%$ max / $#sci(m7b-summary.at(56), sig: 3)%$ `RMS` vs. `18L` `Tri(2)`), while `RadialOnly` `NEM` ($#sci(float(m7b-summary.at(62)) / 1000, sig: 3) thin "s"$) improves radial accuracy to $#sci(m7b-summary.at(59), sig: 4, plus: true) thin "pcm"$ and $#sci(m7b-summary.at(61), sig: 3)%$ `RMS` (`Full3d` lands within $#sci(m7b-summary.at(71), sig: 4, plus: true) thin "pcm"$ of `60L` `Tri(1)`). On the 51-point `21-SCP` bank stroke (`0%..100%` in `2%` steps, @fig:m7b-spx-cusp right), `AxialRodWeights` + `blend_partial_rod_macro_xs` eliminates stair-stepped plateaus of up to $#sci(m7b-cusp-max-art, sig: 4) thin "pcm"$ while reproducing exact integer-node endpoints (`0, 10, ..., 100%`).

#figure(
  block[
    #set text(size: 8.1pt)
    #set table(inset: (x: 4.0pt, y: 3.4pt))
    #table(
      columns: (1.60fr, 1.18fr, 1.22fr),
      align: (left, right, left),
      table.header([*Observable*], [*Value*], [*Solver / Gate*]),
      [Superphénix 3D mesh (SAs / cells / axial)], [#m7b-summary.at(0) / #m7b-summary.at(1) / #m7b-summary.at(2)], [Synced 18-layer `2.00 m` stack],
      [`Conf1` ARO #keff (`FVM` / `1G-CMFD` / `NEM`)], [#sci(m7b-summary.at(3), sig: 7) / #sci(m7b-summary.at(5), sig: 7) / #sci(m7b-summary.at(7), sig: 7)], [18L `Hex1`; `CMFD` $#sci(m7b-summary.at(11), sig: 3) thin "pcm"$],
      [`Conf2` 40% `SCP` #keff (`FVM` / `1G-CMFD` / `NEM`)], [#sci(m7b-summary.at(4), sig: 7) / #sci(m7b-summary.at(6), sig: 7) / #sci(m7b-summary.at(8), sig: 7)], [Consistent `-1007` to `-1131 pcm` $Delta rho$],
      [Discrete adjoint mismatch (`FVM` / `NEM`, pcm)], [#sci(m7b-summary.at(9), sig: 3) / #sci(m7b-summary.at(10), sig: 3)], [Gate $< 1.0 times 10^(-6) thin "pcm"$],
      [Kinetics #beff (`FVM` / `NEM`, pcm)], [#sci(m7b-summary.at(12), sig: 4) / #sci(m7b-summary.at(13), sig: 4)], [Adjoint-weighted bilinear functional],
      [919-SA power diff `NEM` vs. `FVM` (max / `RMS`)], [#sci(m7b-summary.at(17), sig: 3)% / #sci(m7b-summary.at(18), sig: 3)%], [583 fueled SAs (`Conf1` ARO)],
      [Full `18L` `Tri(2)` `FVM` ref. #keff (#m7b-summary.at(20) cells)], [#sci(m7b-summary.at(21), sig: 7)], [919-SA 18-layer `Conf1` (#sci(float(m7b-summary.at(22)) / 1000, sig: 3) s)],
      [Full `Hex1` `FVM` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(24), sig: 4, plus: true) pcm / #sci(m7b-summary.at(25), sig: 3)% / #sci(m7b-summary.at(26), sig: 3)%], [`16,542` full-core cells (#sci(m7b-summary.at(27), sig: 3) ms)],
      [Full `Hex1` `NEM` `Full3d` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(29), sig: 4, plus: true) pcm / #sci(m7b-summary.at(30), sig: 3)% / #sci(m7b-summary.at(31), sig: 3)%], [`16,542` full-core cells (#sci(float(m7b-summary.at(32)) / 1000, sig: 3) s)],
      [Full `Hex1` `NEM` `AxialOnly` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(44), sig: 4, plus: true) pcm / #sci(m7b-summary.at(45), sig: 3)% / #sci(m7b-summary.at(46), sig: 3)%], [`16,542` full-core cells (#sci(float(m7b-summary.at(47)) / 1000, sig: 3) s)],
      [Full `Hex1` `NEM` `RadialOnly` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(49), sig: 4, plus: true) pcm / #sci(m7b-summary.at(50), sig: 3)% / #sci(m7b-summary.at(51), sig: 3)%], [`16,542` full-core cells (#sci(float(m7b-summary.at(52)) / 1000, sig: 3) s)],
      [Full `Tri(1)` `FVM` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(34), sig: 4, plus: true) pcm / #sci(m7b-summary.at(35), sig: 3)% / #sci(m7b-summary.at(36), sig: 3)%], [`99,252` full-core cells (#sci(float(m7b-summary.at(37)) / 1000, sig: 3) s)],
      [Full `Tri(1)` `NEM` `Full3d` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(39), sig: 4, plus: true) pcm / #sci(m7b-summary.at(40), sig: 3)% / #sci(m7b-summary.at(41), sig: 3)%], [`99,252` full-core cells (#sci(float(m7b-summary.at(42)) / 1000, sig: 3) s)],
      [Full `Tri(1)` `NEM` `AxialOnly` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(54), sig: 4, plus: true) pcm / #sci(m7b-summary.at(55), sig: 3)% / #sci(m7b-summary.at(56), sig: 3)%], [`99,252` full-core cells (#sci(float(m7b-summary.at(57)) / 1000, sig: 3) s)],
      [Full `Tri(1)` `NEM` `RadialOnly` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(59), sig: 4, plus: true) pcm / #sci(m7b-summary.at(60), sig: 3)% / #sci(m7b-summary.at(61), sig: 3)%], [`99,252` full-core cells (#sci(float(m7b-summary.at(62)) / 1000, sig: 3) s)],
      [Full `60L` `Tri(1)` `FVM` vs. `18L` `Tri(2)` (#keff / $Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(64), sig: 7) (#sci(m7b-summary.at(65), sig: 4, plus: true) pcm / #sci(m7b-summary.at(66), sig: 3)% / #sci(m7b-summary.at(67), sig: 3)%)], [#m7b-summary.at(63) cells (`60L`, #sci(float(m7b-summary.at(68)) / 1000, sig: 3) s)],
      [`60L` `Tri(1)` axial check (`18L` `FVM` / `AxialOnly` / `Full3d`, pcm)], [#sci(m7b-summary.at(69), sig: 4, plus: true) / #sci(m7b-summary.at(70), sig: 4, plus: true) / #sci(m7b-summary.at(71), sig: 4, plus: true)], [Signed $Delta rho$ vs. `60L` `Tri(1)` `FVM`],
      [51-point `21-SCP` worth / max cusping artifact (pcm)], [#sci(m7b-cusp-rows.last().at(4), sig: 5) / #sci(m7b-cusp-max-art, sig: 4)], [`AxialRodWeights` (`2%` stroke steps)],
      [919-SA solve time (`FVM` / `1G-CMFD` / `NEM`, ms)], [#sci(m7b-summary.at(14), sig: 3) / #sci(m7b-summary.at(15), sig: 3) / #sci(m7b-summary.at(16), sig: 3)], [`Conf1` + `Conf2` + adjoint (`919` SAs)],
    )
  ],
  caption: [Milestone `M7b` full-core 18-layer 919-SA Superphénix Start-Up validation (`FVM-SP3` vs. `1G-CMFD` vs. Level 2 `TrigonalNemSolver`), full `919`-SA oracle comparison against `18L` `Tri(2)` `FVM` (`397,008` cells) and `60L` `Tri(1)` `FVM` (`330,840` cells, signed reactivity $Delta rho = (1\/k_"ref" - 1\/k) times 10^5$ [pcm]) with `Full3d`/`AxialOnly`/`RadialOnly` nodal splits, and 51-point (`2%` step) `21-SCP` rod-cusping S-curve summary from `docs/results/m7b_validation/m7b_summary.csv` and `m7b_cusping_scurve.csv`.],
) <tab:m7b-spx-summary>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7b_validation/m7b_spx_nem_power_diff.svg", width: 100%),
    image("results/m7b_validation/m7b_cusping_scurve.svg", width: 100%),
  ),
  caption: [Relative assembly power difference $(P_"NEM" - P_"FVM") \/ P_"FVM" times 100$ (%) across all 919 Superphénix assemblies using diverging `RdBu` (left) and 51-point (`2%` step) `21-SCP` rod-cusping comparison between stair-stepped snapping and bilinear `AxialRodWeights` blending (right).],
) <fig:m7b-spx-cusp>
