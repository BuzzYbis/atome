#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Simulation Verification & #linebreak() Demonstration Report],
  subtitle: [Milestones M0--M6 · Hex-Z / RZ #SP3 Transport, Adjoint, CRAM-16 Depletion, Liquid-Sodium Multiphysics & Stiff Transients],
  doc-id: "ATOME-REPORT-01",
  short-title: "Simulation Verification Report",
  version: "v1.1",
  metadata-line: [ATOME-REPORT-01 (v1.1) · Live Simulation Outputs (`atome-cli report-assets`)],
  authors: ("BuzzY_",),
  abstract: [
    This report presents reproducible vector visualizations and quantitative observables generated directly by the *Atome* core physics solver (`atome-cli`, Milestones `M0`--`M6`). Every plot and table in Sections 2--6 is compiled directly from pure-Rust SVG/CSV outputs under `docs/results/` covering: (i) 3D Hex-Z and 2D cylindrical `RZ` fixed-source #SP3 transport, (ii) 2-group heterogeneous Hex-Z #SP3 forward criticality, exact discrete adjoint (#keffAdj), kinetics (#beff, #LambdaGen), and $3.0 thin "GW"_"th"$ power density maps, (iii) a 120-EFPD coupled 2-zone MOX core plus depleted $attach("U", tl: 238)$ blanket #SP3 + `CRAM-16` (`IPF`) `LE/QI` depletion and breeding cycle, (iv) coupled multi-channel liquid-sodium thermal-hydraulics (`TDMA` annular/solid pins, Cheng--Todreas + Schad/Lyon--Martinelli closures, Anderson-accelerated steady-state equilibrium), and (v) stiff coupled transients (`PCQM` + 3-stage 5th-order `Radau IIA` PRK + 23-group `ANSI/ANS-5.1` decay heat vs. `Direct BDF-2`, 100-step null conservation, calibrated \$1.15 rod ejection) plus the Superphénix `KGH` stationary feedback benchmark. For a plain-language visual explanation of every diagram, see the companion guide `ATOME-GUIDE-01` (`main_guide.pdf`).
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
#let viz-meta = csv("results/viz_demo/run_meta.csv").at(1)
#let eigen-meta = csv("results/eigen_demo/run_meta.csv").at(1)
#let deplete-meta = csv("results/deplete_demo/run_meta.csv").at(1)
#let th-meta = csv("results/th_demo/run_meta.csv").at(1)
#let trans-meta = csv("results/transient_demo/run_meta.csv").at(1)
#let kgh-meta = csv("results/kgh_bench/run_meta.csv").at(1)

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
  ],
)

= Solver Milestone Status & Reproducibility

All physics demonstrations reported here run on the pure-Rust simulation pipeline (`service_b/`) verified at Milestones `M0`--`M6`. Quantitative inputs use synthetic 1- and 2-group fast-reactor cross sections for fast regression execution pending full 33-group `JEFF-3.3` + OpenMC SPH data generation on Colab High-RAM CPU. All continuous physical and measured quantities in tables are reported in normalized scientific notation with coherent significant figures (7 significant figures for multiplication factors #keff to resolve sub-pcm reactivity; 5 significant figures for breeding ratio #BR, heavy-metal mass, and reactivity defect; 4 significant figures for kinetics, fluxes, temperatures, pressures, strains, and KGH/transient observables; 3 significant figures for wall-clock timings, RAM capacity, and machine-precision residuals), while exact discrete integers (CPU thread counts, solver iteration/step/rejection counts, and channel indices) remain plain integers.

To regenerate every SVG heatmap, line chart, and CSV table embedded in this document from clean build outputs, run from the repository root:

```zsh
(cd service_b && cargo run --release -p atome-cli -- report-assets ../docs/results)
mkdir -p export && typst compile docs/main_results.typ export/main_results.pdf
```

#definition([Report Asset Coverage (`docs/results/`)])[
  - *`viz_demo` (`RZ` & `HexZ` fixed-source #SP3):* Midplane hexagonal $phi_0$ (`Viridis`) & anisotropic moment $phi_2$ (`RdBu`) on `Tri(6)` $times 100$ (151,200 cells, $1.0 thin "cm"$ centroid / isotropic $Delta z = 1.0 thin "cm"$), $50 times 100$ ($1.0 thin "cm" times 1.0 thin "cm"$) cylindrical `RZ` field maps, 50-point radial midplane slice (`radial_flux.svg`), and `run_meta.csv`.
  - *`eigen_demo` (2-group 3D `HexZ` criticality & adjoint):* Forward/adjoint criticality (`kinetics.csv`), midplane fast flux #phi0g(1), adjoint importance $phi_(0,1)^dagger$ (`Plasma`), normalized fission power density (`Inferno`) on `Tri(6)` $times 60$ (90,720 cells, $1.0 thin "cm"$ centroid / $Delta z = 2.0 thin "cm"$), 60-point axial flux profile (`axial_flux.svg`), Verification Mode (`k_tol` $= 1.0 times 10^(-12)$), and `run_meta.csv`.
  - *`deplete_demo` (120-EFPD MOX + blanket cycle):* Coupled $O(Delta t^3)$ `LE/QI` + `CRAM-16` `IPF` depletion across a $100 times 80$ ($1.0 thin "cm" times 1.25 thin "cm"$, 8,000 cells) `RZ` mesh over 60 fine steps ($Delta t = 2.0 thin "EFPD"$, 61 states) exporting `breeding.csv`, `timeseries.csv`, `run_meta.csv`, $keff(t)$, #IBG, #EBG, #BR curves, and BOC vs. EOC 2D fission power density heatmaps.
  - *`th_demo` (20-ring `RZ` coupled #SP3 + multi-channel liquid-sodium TH):* Coupled `TransportSP3` + `BondarenkoXsProvider` + common-plenum sodium flow-split on $20 times 200$ ($Delta z = 0.5 thin "cm"$, 4,000 cells) + 64-shell (48 MOX + 16 clad) radial `TDMA` pins ($1.0 thin "GW"_"th"$, $5300 thin "kg/s"$) with Verification Mode neutronics + $1.0 times 10^(-5) thin "K"$ Anderson gate, exporting `th_summary.csv`, `channels.csv`, `timeseries.csv`, `run_meta.csv`, $Teff(r, z)$ / $Tcool(r, z)$ heatmaps, radial pin profile, and Anderson vs. Picard convergence.
  - *`transient_demo` (`RZ` stiff coupled #SP3 + TH transients):* Runs (i) a 100-step Verification-mode coupled null transient ($\< 1.0 times 10^(-10)$ power drift) and (ii) a calibrated $+1.15 thin #beff$ super-prompt-critical $1.0 thin "ms"$ rod-ejection excursion over $12.0 thin "ms"$ comparing adaptive `PCQM` (`Radau IIA` 5th-order PRK + 23-group `ANSI/ANS-5.1` decay heat) against `Direct BDF-2` using exact radial-`TDMA` Schur-complement Robin TH coupling, exporting `transient_summary.csv`, synchronized `timeseries.csv`, linear/log power overlays, reactivity, peak thermal trajectories, and `run_meta.csv`.
  - *`kgh_bench` (Superphénix `KGH` stationary feedback benchmark):* Solves 4 coupled Anderson--Picard steady states across the 20-ring Superphénix-scale `RZ` core (nominal $1.0 thin "GW"_"th"$, $+10 thin "K"$ inlet, $-10\%$ coolant flow, $+5\%$ power + flow) with active diagrid, Superphénix preset ($w_"pad" = 0.0$, disabling ACLP flowering per Garcia-Cervantes p. 225 while retaining configurable $w_"pad" > 0$ in the solver for Phénix-class cores), and differential `CRDL` insertion, inverting the exact $3 times 3$ system for $(k, g, h)$ in `kgh_summary.csv` and `run_meta.csv`.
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
      ..for m in (viz-meta, eigen-meta, deplete-meta, th-meta, trans-meta, kgh-meta) {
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
  caption: [Measured hardware environment and pure-solver wall-clock times from each simulation's `run_meta.csv` (automatically detects local macOS/Linux CPUs and Google Colab NVIDIA Blackwell RTX GPUs). CPU thread counts are exact discrete integers.],
) <tab:hw-provenance>

= Fixed-Source #SP3 Spatial Transport (`viz-demo`)

#hw-strip(viz-meta)

Two heterogeneous fixed-source problems exercise the unified FVM-#SP3 discretization on both extruded 3D hexagonal wedges (7 hex assemblies subdivided at `Tri(6)` $times 100$ axial layers $=$ 151,200 cells, $1.0 thin "cm"$ centroid spacing, isotropic $Delta z = 1.0 thin "cm"$, 1,512 midplane triangles; central MOX driver ringed by outer blanket) and a fine $50 times 100$ cylindrical `RZ` mesh (5,000 cells at exact $1.0 thin "cm" times 1.0 thin "cm"$ resolution; inner core cylinder surrounded by radial and axial reflectors).

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/viz_demo/hexz_midplane_phi0.svg", width: 100%),
    image("results/viz_demo/hexz_midplane_phi2.svg", width: 100%),
  ),
  caption: [3D Hex-Z midplane (`Tri(6)` sub-mesh, 1,512 triangles, isotropic 1:1 axes) scalar flux $phi_0$ (left) and anisotropic transport correction $phi_2$ (right, zero-centered `RdBu`). Heavy black lines mark assembly material zone boundaries.],
) <fig:viz-hex-maps>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/viz_demo/rz_phi0_heatmap.svg", width: 100%),
    image("results/viz_demo/rz_phi2_heatmap.svg", width: 100%),
  ),
  caption: [2D cylindrical `RZ` longitudinal maps ($50 times 100$, exact $1.0 thin "cm" times 1.0 thin "cm"$ cells) of scalar flux $phi_0(r, z)$ (left) and boundary/interface-driven #SP3 second moment $phi_2(r, z)$ (right).],
) <fig:viz-rz-maps>

#figure(
  image("results/viz_demo/radial_flux.svg", width: 84%),
  caption: [Midplane radial scalar flux profile $phi_0(r, z_"mid")$ (50 radial points at $Delta r = 1.0 thin "cm"$) extracted from the $50 times 100$ `RZ` solve.],
) <fig:viz-radial>

= 3D Hex-Z Multi-Group Criticality, Discrete Adjoint & Kinetics (`solve-eigen-demo`)

#hw-strip(eigen-meta)

A 2-group `TransportSP3` forward and transposed discrete adjoint solve is executed in Verification Mode ($k_"tol" = 1.0 times 10^(-12)$) on a 7-hex (`Tri(6)` $times 60$ axial layers $=$ 90,720 wedge cells, $1.0 thin "cm"$ centroid spacing, $Delta z = 2.0 thin "cm"$, $120 thin "cm"$ active height, pitch $18 thin "cm"$) heterogeneous core normalized to $P_"th" = 3.0 thin "GW"_"th"$. Concentrating full $3.0 thin "GW"_"th"$ plant power into a single 7-assembly sub-core gives central peak power density $approx 1.17 times 10^5 thin "W/cm"^3$ (vs. $100$--$500 thin "W/cm"^3$ across a full 364-fissile-assembly Superphénix core). Exact discrete transpose parity ($cal(M)^T, cal(F)^T$) yields machine-tight forward--adjoint eigenvalue agreement and effective point-kinetics parameters (@tab:eigen-kinetics).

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
  caption: [$3.0 thin "GW"_"th"$-normalized Hex-Z midplane fission power density (`Tri(6)`, 1,512 triangles, left, `Inferno`) and 60-layer ($Delta z = 2.0 thin "cm"$) axial layer-averaged fast scalar flux profile $chevron.l phi_(0,1) chevron.r (z)$ (right).],
) <fig:eigen-power-axial>

= Coupled MOX Core + Blanket Depletion & Breeding (`deplete-demo`)

#hw-strip(deplete-meta)

A $100 times 80$ axisymmetric `RZ` fast core (8,000 cells at $1.0 thin "cm" times 1.25 thin "cm"$; $r in [0, 60] thin "cm", z in [12.5, 87.5] thin "cm"$ MOX driver surrounded by radial and axial depleted-$attach("U", tl: 238)$ blankets out to $r = 100 thin "cm", z in [0, 100] thin "cm"$) is depleted for $120 thin "EFPD"$ across 60 fine time steps ($Delta t = 2.0 thin "EFPD"$, 61 states) at $P_"th" = 1.0 thin "GW"_"th"$ using coupled `TransportSP3` + `BondarenkoXsProvider` + substepped `CRAM-16` (`IPF`, third-order `LE/QI` predictor-corrector). Negative core internal breeding gain ($#IBG < 0$) is more than offset by positive blanket plutonium breeding ($#EBG > 0$), maintaining net breeder performance $#BR = 1 + #IBG + #EBG > 1.0$ across the cycle (@tab:deplete-cycle).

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
  caption: [Cycle evolution of multiplication factor #keff (left) and breeding decomposition #BR, #EBG, #IBG (right) across all 61 fine depletion states ($Delta t = 2.0 thin "EFPD"$ over $120 thin "EFPD"$).],
) <fig:deplete-curves>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/deplete_demo/rz_boc_power_heatmap.svg", width: 100%),
    image("results/deplete_demo/rz_eoc_power_heatmap.svg", width: 100%),
  ),
  caption: [2D `RZ` ($100 times 80$, $1.0 thin "cm" times 1.25 thin "cm"$) volumetric fission power density ($"W/cm"^3$) at BOC ($0 thin "EFPD"$, left) and EOC ($120 thin "EFPD"$, right), showing fissile $attach("Pu", tl: 239)$ buildup elevating power output in the radial and axial blankets.],
) <fig:deplete-power-maps>

#figure(
  kind: image,
  image("results/deplete_demo/rz_delta_power_heatmap.svg", width: 74%),
  caption: [2D `RZ` volumetric fission power density shift $Delta P = P_"EOC" - P_"BOC"$ ($"W/cm"^3$, zero-centered `RdBu` palette), highlighting central MOX core power flattening (blue) and radial/axial blanket power gain from bred $attach("Pu", tl: 239)$ (red).],
) <fig:deplete-delta-power>

= Coupled Multi-Channel Thermal-Hydraulics & Multiphysics Feedbacks (`th-demo`)

#hw-strip(th-meta)

A $20 times 200$ axisymmetric `RZ` Superphénix-scale fast core (4,000 cells: 10 inner MOX rings at $Delta r = 8.8 thin "cm"$, 5 outer MOX rings at $Delta r = 8.0 thin "cm"$, 5 depleted-$attach("U", tl: 238)$ radial blanket rings at $Delta r = 10.0 thin "cm"$, and 200 axial layers at exact $Delta z = 0.5 thin "cm"$; $P_"th" = 1.0 thin "GW"_"th"$, $T_"in" = 668.15 thin "K"$, $mdot_"core" = 5300 thin "kg/s"$, $P_"out" = 200 thin "kPa"$) couples `TransportSP3` (Verification Mode), `BondarenkoXsProvider` (including resonant $attach("Fe", tl: 56)$ steel shielding), mass-conserving axial/radial mesh dilation (`apply_expansion`), common-plenum Cheng--Todreas flow splitting (`SchadModified` on 271-pin MOX rings; gagged low-$PeNum$ conductive liquid-sodium limit `ConstantH(8.5e4)` $"W"/("m"^2 dot.op "K")$, $NuNum approx 5$, on 91-pin $p\/D = 1.0673$ radial blanket rings), conservative liquid-sodium FVM enthalpy transport, and 64-shell (48 MOX + 16 Type 316Ti cladding) radial `TDMA` pins with Ross--Stoute gap conductance (@tab:th-summary).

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
  caption: [2D `RZ` ($20 times 200$, exact $Delta z = 0.5 thin "cm"$) converged effective Doppler fuel temperature $Teff(r, z)$ (left, `Inferno`) and liquid-sodium temperature $Tcool(r, z)$ (right, `Viridis`) at $1.0 thin "GW"_"th"$.],
) <fig:th-rz-maps>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/th_demo/pin_radial_temp.svg", width: 100%),
    image("results/th_demo/picard_convergence.svg", width: 100%),
  ),
  caption: [Peak-node 64-shell (48 MOX + 16 clad) radial pin profile $T(r)$ across the central bore, annular MOX pellet, Ross--Stoute gas gap, and Type 316Ti cladding (left), and Anderson-accelerated ($m_"AA" = 4$) vs. plain Picard residual decay (right).],
) <fig:th-pin-conv>

= Stiff Fast-Reactor Transients & `KGH` Feedback Verification (`transient-demo` & `kgh-bench`)

#hw-strip(trans-meta)

Two coupled multiphysics time-domain and stationary perturbation gates validate Milestone `M6` on CPU prior to 3D `Blackwell` GPU deployment: (i) a 100-step Verification-mode coupled null transient starting from $1\/k_0$-normalized critical equilibrium (`IrradiationHistory::Equilibrium`, 23-group `ANSI/ANS-5.1` decay heat), and (ii) a calibrated $+1.15 thin #beff$ super-prompt-critical rod-ejection excursion ($1.0 thin "ms"$ linear central-bank withdrawal over $12.0 thin "ms"$, $P_"th"(0) = 4.00 times 10^7 thin "W"$) cross-checking adaptive `PCQM` (3-stage 5th-order `Radau IIA` PRK micro-stepping, Creusot `C14` macro-step controller) against un-factored `Direct BDF-2`, with exact radial-`TDMA` Schur-complement Robin linearization stabilizing implicit pin--sodium coupling across all time steps (@tab:transient-summary).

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
  caption: [Dynamic reactivity trajectory $rho(t)$ (`pcm`, left, crossing the dashed red $1.00 thin #beff = #sci(trans-summary.at(17), sig: 4) thin "pcm"$ prompt-critical line to peak near $#sci(trans-summary.at(18), sig: 4) thin "pcm"$ at $t approx 1.0 thin "ms"$ before Doppler quenching pulls $rho(t)$ back below $#beff$ to $#sci(trans-summary.at(19), sig: 4) thin "pcm"$ per Nordheim--Fuchs burst symmetry) and core-wide peak fuel, cladding, and sodium temperatures (right, with dashed blue $T_"Na,max"$ drawn over solid amber $T_"clad,max"$ along the $approx 704 thin "K"$ baseline over the brief millisecond burst).],
) <fig:transient-rho-temp>

== Stationary Superphénix `KGH` Feedback Benchmark (`kgh-bench`)

#hw-strip(kgh-meta)

Four coupled Anderson--Picard steady states on the 20-ring Superphénix-scale `RZ` core (nominal $1.0 thin "GW"_"th"$, $+10 thin "K"$ inlet temperature $T_"in"$, $-10\%$ core mass flow changing core $Delta T_c$, and simultaneous $+5\%$ power $+$ $+5\%$ flow) quantify the stationary reactivity balance $Delta rho = k thin Delta T_"in" + g thin Delta(Delta T_c) + h thin Delta P$ with active diagrid, Superphénix preset ($w_"pad" = 0.0$, disabling cantilever above-core load-pad flowering per Garcia-Cervantes p. 225 while keeping $w_"pad"$ configurable for Phénix-class cores), and differential `CRDL` control-rod insertion (@tab:kgh-summary). Because this benchmark currently runs on the fast synthetic 2-group cross-section deck (`KGH-BENCH-M6`) rather than full-core 33-group `JEFF-3.3` (`M7a`), magnitude discrepancies vs. Garcia-Cervantes Table 9.7 plant values reflect the 2-group synthetic core enrichment and Doppler/rod weights, while verifying negative reactivity signs across all three channels ($k < 0$, $g < 0$, $h < 0$).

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
