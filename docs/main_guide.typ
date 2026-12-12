#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Novice Visual Guide to #linebreak() Atome Simulation Diagrams],
  subtitle: [Plain-Language Walkthrough of Every Reactor Schema · Spatial Transport, Nodal #SP3, odCMFD, Criticality, Breeding, Thermal-Hydraulics, Fast Transients, Full-Core 919-SA & Tier 2 Subchannel Benchmarks],
  doc-id: "ATOME-GUIDE-01",
  short-title: "Novice Diagram Guide",
  version: "v1.4",
  metadata-line: [ATOME-GUIDE-01 (v1.4) · Companion Visual Guide to `ATOME-REPORT-01`],
  authors: ("BuzzY_",),
  abstract: [
    This companion handbook explains every diagram and schema produced by the *Atome* nuclear reactor simulation suite (`docs/results/` & `docs/results_gpu/`, compiled quantitatively in `ATOME-REPORT-01`) for readers without a prior background in nuclear engineering. Section 1 introduces how a Sodium-cooled Fast Reactor (SFR) works, how to read top-down hexagonal (`Hex-Z`) and vertical cross-section (`RZ`) slices, how scientific color scales encode physical fields, and what key nuclear units mean. Sections 2--10 then walk through all 37 live simulation diagrams one by one—explaining what each picture shows, how to read its axes and colors, and what reactor physics stands out visually, through the Milestone `M7a` full 919-assembly Superphénix core, Milestone `M7b` Level 2 Trigonal-$Z$ Nodal #SP3 / `odCMFD` / rod-cusping suite, Milestone `M8a` Tier 2a `546`-subchannel wire-wrap mixing & `37`-SA zoom, and Milestone `M8b` full-core GPU `117,493`-pin / `237,318`-subchannel Tier 2b thermal-hydraulics.
  ],
  nomenclature: none,
  compact-layout: true,
  list-of-figures: true,
  chapter-pagebreaks: false,
)

#let kinetics-rows = csv("results/eigen_demo/kinetics.csv")
#let kr = kinetics-rows.at(1)
#let breeding-rows = csv("results/deplete_demo/breeding.csv")
#let br-boc = breeding-rows.at(1)
#let br-eoc = breeding-rows.last()
#let ts-deplete = csv("results/deplete_demo/timeseries.csv")
#let tr-boc = ts-deplete.at(1)
#let tr-eoc = ts-deplete.last()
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
#let oecd-boc = oecd-rows.at(1)
#let oecd-eoc = oecd-rows.last()
#let m7b-conv-rows = csv("results/m7b_validation/m7b_convergence.csv")
#let m7b-cmfd-rows = csv("results/m7b_validation/m7b_cmfd_bench.csv")
#let m7b-summary = csv("results/m7b_validation/m7b_summary.csv").at(1)
#let m7b-cusp-rows = csv("results/m7b_validation/m7b_cusping_scurve.csv")
#let m7b-cusp-max-art = calc.max(..range(1, m7b-cusp-rows.len()).map(i => float(m7b-cusp-rows.at(i).at(5))))

#let kv-map(rows) = {
  let d = (:)
  for i in range(1, rows.len()) {
    let r = rows.at(i)
    d.insert(r.at(0), r.at(1))
  }
  d
}
#let is-kv-pending(kv) = kv.at("gpu_name", default: "PENDING_").starts-with("PENDING_")
#let tier-rank(t) = {
  if t == "extreme" { 5 }
  else if t == "ultra" { 4 }
  else if t == "fine" { 3 }
  else if t == "standard" { 2 }
  else if t == "fast" { 1 }
  else { 0 }
}

#let m8a-summary = csv("results_gpu/m8a_bench/m8a_summary.csv").at(1)
#let best-m8b-slot = {
  let picked = none
  let best-rank = -1
  for s in ("h100", "g4", "a100", "l4") {
    let kv = kv-map(csv("results_gpu/" + s + "/m8b_summary.csv"))
    if not is-kv-pending(kv) {
      let r = tier-rank(kv.at("precision_tier", default: "standard"))
      if r > best-rank {
        best-rank = r
        picked = s
      }
    }
  }
  if picked == none { "l4" } else { picked }
}
#let m8b-kv = kv-map(csv("results_gpu/" + best-m8b-slot + "/m8b_summary.csv"))
#let m8b-pending = is-kv-pending(m8b-kv)

#let colormap-swatch(stops) = box(
  width: 3.4cm,
  height: 0.34cm,
  radius: 2pt,
  stroke: 0.4pt + luma(140),
  fill: gradient.linear(..stops),
)

#let schema-entry(
  img-path,
  img-height: 6.9cm,
  caption-text,
  what-it-shows,
  how-to-read,
  physics-to-notice,
) = {
  block(breakable: false, width: 100%, above: 2pt, below: 6pt)[
    #figure(
      image(img-path, height: img-height),
      caption: caption-text,
    )
    #v(1pt)
    #block(
      width: 100%,
      stroke: (left: 2.2pt + luma(75), rest: 0.4pt + luma(205)),
      fill: luma(249),
      radius: (right: 4pt),
      inset: (x: 10pt, y: 6pt),
      [
        #set text(size: 9.0pt)
        #set par(leading: 0.50em, justify: true)
        *What it shows:* #what-it-shows
        #v(2.5pt)
        *How to read the axes, scale & colors:* #how-to-read
        #v(2.5pt)
        *What physics to notice in the picture:* #physics-to-notice
      ],
    )
  ]
}

= How to Read This Guide

Before looking at individual plots, this short primer gives you the mental model needed to read every diagram in *Atome* effortlessly—even if this is your very first encounter with nuclear reactor physics.

== What Kind of Reactor Does Atome Simulate?

*Atome* models a *Sodium-cooled Fast Reactor (SFR)* inspired by France's *Superphénix* ($3.0 times 10^3 thin "MW"_"th"$ thermal power). Three ideas explain almost every visual pattern you will see:

- *Fast neutrons (no water moderator):* Conventional reactors use water to slow neutrons down. A fast reactor keeps neutrons moving near their birth speed so they can both split plutonium fuel cleanly and convert abundant, otherwise unused uranium ($attach("U", tl: 238)$) into fresh plutonium fuel ($attach("Pu", tl: 239)$).
- *Core + breeding blanket layout:* The hot center of the reactor contains *MOX* (mixed uranium--plutonium oxide) *driver fuel* where most fission heat is generated. Surrounding the driver fuel—both radially around the sides and axially above/below—sits a *blanket* of depleted $attach("U", tl: 238)$ that catches escaping neutrons and breeds new fissile $attach("Pu", tl: 239)$.
- *Liquid sodium coolant:* Instead of pressurized water, molten metallic sodium flows upward from bottom ($z = 0$) to top through narrow channels between thin steel-clad fuel rods. Sodium stays liquid at atmospheric pressure up to roughly $1.15 times 10^3 thin "K"$ ($approx 880 degree "C"$), conducts heat extraordinarily well, and barely slows neutrons down.

== Two Ways to Slice a 3D Reactor: `Hex-Z` vs. `RZ`

A real fast reactor core is a tall cylinder packed with hundreds of hexagonal fuel bundles ("subassemblies"). Visualizing a 3D volume on a flat page uses two complementary 2D slices:

#figure(
  table(
    columns: (0.9fr, 1.35fr, 1.35fr, 1.4fr),
    align: (left, left, left, left),
    table.header([*Geometry*], [*Analogy / Camera View*], [*Axes Shown*], [*What It Reveals Best*]),
    [*`Hex-Z` Midplane*], [Looking *straight down* onto a horizontal slice cut through the reactor's waist (like slicing a beehive horizontally).], [Horizontal coordinates $x$ and $y$ ($"cm"$), isotropic 1:1 scale centered at $(0, 0)$.], [Exact hexagonal subassembly layout, sharp jumps between the central MOX assembly and the 6 surrounding blanket assemblies, resolved with smooth fine triangular sub-cells inside each hexagon.],
    [*`RZ` Longitudinal*], [Looking *sideways* at a vertical half-slice from the reactor's vertical symmetry axis out to its outer rim.], [Radial distance $r$ ($"cm"$) from center ($r = 0$, left) to outer edge (right); vertical height $z$ ($"cm"$) from coolant inlet ($z = 0$, bottom) to outlet (top).], [Vertical heat-up of rising sodium coolant, top/bottom axial blankets and reflectors, and radial core-to-blanket transitions simultaneously.],
  ),
  caption: [How the two 2D slice conventions (`Hex-Z` and `RZ`) map the 3D reactor geometry onto flat diagrams.],
) <tab:guide-geom>

== How to Read Colormaps (Color Scales)

Every 2D heatmap pairs each pixel's color with a vertical *colorbar* on the right. *Atome* uses four scientifically designed, colorblind-friendly palettes—each reserved for a specific kind of physical quantity:

#figure(
  table(
    columns: (0.85fr, 1.15fr, 1.5fr, 1.5fr),
    align: (left, center, left, left),
    table.header([*Palette*], [*Color Progression*], [*Used For*], [*Visual Reading Cue*]),
    [*Viridis*], [#colormap-swatch((rgb("#440154"), rgb("#3b528b"), rgb("#21918c"), rgb("#5ec962"), rgb("#fde725")))], [Scalar neutron flux ($phi_0$) and liquid-sodium temperature ($Tcool$).], [Dark purple = low value; teal/green = intermediate; bright yellow = peak value.],
    [*Inferno*], [#colormap-swatch((rgb("#000004"), rgb("#57106e"), rgb("#bc3754"), rgb("#f98e09"), rgb("#fcffa4")))], [Fission power density ($"W/cm"^3$) and fuel temperature ($Teff$).], [Intuitive "glowing metal" scale: near-black = cold/unpowered; bright yellow-white = hottest peak.],
    [*Plasma*], [#colormap-swatch((rgb("#0d0887"), rgb("#7e03a8"), rgb("#cc4778"), rgb("#f89540"), rgb("#f0f921")))], [Adjoint neutron importance ($PhiAdj0$).], [Deep indigo = low chain-reaction leverage; magenta/orange $arrow.r$ yellow = highest importance.],
    [*RdBu* (Diverging)], [#colormap-swatch((rgb("#2166ac"), rgb("#92c5de"), rgb("#f7f7f7"), rgb("#f4a582"), rgb("#b2182b")))], [Anisotropic #SP3 transport correction ($phi_2$).], [*Zero-centered:* white = $0$ (isotropic neutrons), blue = negative ($phi_2 < 0$), red = positive ($phi_2 > 0$).],
  ),
  caption: [Colormap conventions across all *Atome* heatmaps.],
) <tab:guide-colormaps>

== Reading Scientific Notation & Nuclear Units

Reactor quantities span over twenty orders of magnitude—from microsecond neutron lifetimes to billions of watts of heat—so tables and axis/colorbar ticks use *scientific notation* $m times 10^e$ with true superscript exponents (e.g., $1.5 times 10^(15)$). Positive exponents move the decimal point right (big numbers); negative exponents move it left (tiny numbers).

#figure(
  table(
    columns: (0.95fr, 1.25fr, 1.2fr, 1.6fr),
    align: (left, left, left, left),
    table.header([*Symbol / Unit*], [*Plain Name*], [*Reference Scale*], [*Intuitive Meaning*]),
    [$"cm"$, $"mm"$], [Centimeter, millimeter], [$1.0 times 10^(-2) thin "m"$, $1.0 times 10^(-3) thin "m"$], [Core dimensions span tens to hundreds of $"cm"$; a single fuel pin radius is a few $"mm"$.],
    [$"K"$ (Kelvin)], [Absolute temperature], [$T(degree "C") = T("K") - 2.7315 times 10^2$], [Sodium enters near $6.68 times 10^2 thin "K"$ ($395 degree "C"$); MOX fuel centers reach $approx 2.0 times 10^3 thin "K"$ ($approx 1730 degree "C"$).],
    [$"n" \/ ("cm"^2 dot.op "s")$], [Neutron scalar flux ($phi_0$)], [$approx 1.0 times 10^(15) thin "n" \/ ("cm"^2 dot.op "s")$], [Total track length swept by neutrons per cubic centimeter each second—a measure of neutron crowd intensity.],
    [$"W/cm"^3$], [Volumetric power density], [$1.0 times 10^2$--$5.0 times 10^2 thin "W/cm"^3$], [Thermal heat generated inside a sugar-cube-sized ($1 thin "cm"^3$) volume of reactor core.],
    [#keff], [Multiplication factor], [$1.000000 times 10^0$ (critical)], [Ratio of neutrons in one fission generation to the previous one: $< 1$ dies out, $= 1$ steady, $> 1$ grows.],
    [$"pcm"$], [Per cent mille (reactivity)], [$1.0 times 10^(-5)$ in $(Delta k) \/ k$], [Fine reactivity unit used by reactor operators: $1.0 times 10^3 thin "pcm"$ equals a $1\%$ reactivity shift.],
    [$"EFPD"$], [Effective Full-Power Days], [$8.640 times 10^4 thin "s/day"$], [Operating calendar time measured at steady $100\%$ rated reactor power.],
    [$"GWd/tHM"$], [Specific fuel burnup], [$8.640 times 10^(10) thin "J/kgHM"$], [Total thermal energy extracted per metric tonne of initial heavy metal (uranium + plutonium).],
  ),
  caption: [Quick-reference glossary of scientific units and nuclear quantities used throughout the diagrams.],
) <tab:guide-units>

= Spatial Neutron Transport Schemas (`viz_demo`)

*Big picture:* Before simulating a self-sustaining chain reaction, `viz_demo` tests how neutrons travel through heterogeneous materials when driven by a known steady neutron source ("fixed-source problem")—strong inside the central fuel region and weak outside.

Simple textbook diffusion theory (#P1) assumes neutrons fly equally in all directions like ink diffusing in water. Near sharp core-to-blanket walls or vacuum edges, however, neutrons stream preferentially outward. *Atome* solves the higher-order *Simplified #P3 (#SP3)* equations, which compute two coupled spatial fields: the familiar *scalar flux* $phi_0$ (how many neutrons are present) and a *second angular moment* $phi_2$ (how strongly their flight directions are skewed away from uniform).

== Hex-Z Midplane #SP3 Scalar Flux (`hexz_midplane_phi0.svg`)

#schema-entry(
  "results/viz_demo/hexz_midplane_phi0.svg",
  img-height: 7.3cm,
  [Top-down midplane slice of the 7-assembly hexagonal core showing scalar neutron flux $phi_0(x, y)$.],
  [A horizontal cross-section through the middle of a 7-hexagon mini-core: one central MOX fuel assembly surrounded by a ring of six outer blanket assemblies. Colors show the local neutron population $phi_0$ generated by the fixed neutron source.],
  [Both $x$ and $y$ axes are in centimeters ($"cm"$) at true 1:1 geometric aspect ratio so hexagons are undistorted. Bold black outlines trace material boundaries between the central MOX assembly and the six outer blanket assemblies, while the ultra-fine internal `Tri(8)` triangular mesh (2,688 midplane triangles, $approx 0.75 thin "cm"$ centroid spacing) renders smoothly without grid clutter. The `Viridis` colorbar runs from dark purple (few neutrons near the outer vacuum edge) to bright yellow (highest neutron concentration at the center).],
  [Flux peaks cleanly at the center of the central hexagon and falls smoothly with hexagonal six-fold symmetry toward the six flat outer faces, where vacuum boundary conditions let neutrons escape without returning. Notice how smoothly the gradient bends across the bold material interface between the strong central driver and the weaker surrounding ring.],
)

== Hex-Z Midplane #SP3 Second Moment (`hexz_midplane_phi2.svg`)

#schema-entry(
  "results/viz_demo/hexz_midplane_phi2.svg",
  img-height: 7.1cm,
  [Top-down midplane slice showing the anisotropic #SP3 second angular moment $phi_2(x, y)$ on a zero-centered diverging color scale.],
  [The *directional transport correction* $phi_2$ that distinguishes #SP3 transport from basic diffusion theory (#P1). Wherever $phi_2$ is far from zero, neutrons are streaming preferentially in one direction rather than bouncing randomly in all directions.],
  [Same 1:1 $(x, y)$ geometry as Section 2.1, but colored with the zero-centered `RdBu` (Red--White--Blue) palette. Pure white means $phi_2 = 0$ (nearly isotropic neutrons); deep red marks positive $phi_2$ and deep blue marks negative $phi_2$.],
  [Instead of peaking smoothly at the center like $phi_0$, the strongest blue and red lobes hug the *material interface* around the central hexagon and the *outer vacuum perimeter*. That dipole-like sign flip right across the assembly wall is the unmistakable visual fingerprint of high-order transport corrections acting where material properties change abruptly.],
)

== Cylindrical RZ #SP3 Scalar Flux (`rz_phi0_heatmap.svg`)

#schema-entry(
  "results/viz_demo/rz_phi0_heatmap.svg",
  img-height: 7.0cm,
  [Side-view axisymmetric `RZ` cross-section of scalar neutron flux $phi_0(r, z)$.],
  [A vertical slice from the cylinder's centerline ($r = 0$ on the left) to its outer edge ($r = 50 thin "cm"$ on the right), and from bottom ($z = 0$) to top ($z = 100 thin "cm"$). An inner cylindrical core containing the strong neutron source sits wrapped in radial and top/bottom reflectors.],
  [Horizontal axis: radius $r$ ($"cm"$); vertical axis: axial height $z$ ($"cm"$) across a crisp $80 times 160$ mesh ($0.625 thin "cm" times 0.625 thin "cm"$ cells). The `Viridis` colorbar indicates scalar flux intensity in arbitrary fixed-source units (a.u.). Because the left border ($r = 0$) is a mirror symmetry axis, the full 3D cylinder is obtained by spinning this rectangle $360 degree$ around the left edge.],
  [The bright yellow core glow is centered on the symmetry axis at mid-height ($r = 0, z = 50 thin "cm"$), where neutrons are farthest from all leaking walls. Moving radially right or vertically toward $z = 0$ and $z = 100 thin "cm"$, the flux drops steadily into dark purple inside the surrounding reflector as neutrons leak out of the outer boundaries.],
)

== Cylindrical RZ #SP3 Second Moment (`rz_phi2_heatmap.svg`)

#schema-entry(
  "results/viz_demo/rz_phi2_heatmap.svg",
  img-height: 7.0cm,
  [Side-view axisymmetric `RZ` cross-section of the directional #SP3 moment $phi_2(r, z)$.],
  [The companion directional correction $phi_2(r, z)$ for the same cylindrical core-and-reflector geometry shown in Section 2.3.],
  [Horizontal axis $r$ ($"cm"$), vertical axis $z$ ($"cm"$), and diverging `RdBu` colorbar centered at $0$ (white).],
  [Look at the crisp rectangular "frame" traced by opposing red and blue bands right along the inner core boundary ($r = 25 thin "cm"$ and $z = 25, 75 thin "cm"$). Inside the uniform deep core interior and far out in the quiet outer corners, $phi_2$ fades toward pale white—confirming visually that transport anisotropy is localized sharply at physical interfaces and corners.],
)

== Midplane Radial Scalar Flux Profile (`radial_flux.svg`)

#schema-entry(
  "results/viz_demo/radial_flux.svg",
  img-height: 6.9cm,
  [One-dimensional radial line slice of scalar flux $phi_0(r, z_"mid")$ extracted horizontally across the midplane of Section 2.3.],
  [A 1D graph slicing straight across the horizontal midplane ($z approx 50 thin "cm"$) of the `RZ` heatmap in Section 2.3, turning color shades into exact numerical heights so you can inspect the curve's slope and smoothness directly.],
  [Horizontal axis: radial position $r$ from the centerline ($0 thin "cm"$) to the outer boundary ($50 thin "cm"$), sampled smoothly at 80 points ($0.625 thin "cm"$ spacing). Vertical axis: scalar neutron flux $phi_0(r, z_"mid")$ (a.u.).],
  [Notice three textbook physics features: (1) the curve starts completely flat at $r = 0$ (zero slope due to cylindrical symmetry—no net neutron current crosses the centerline), (2) the downward curvature changes inflection around $r = 25 thin "cm"$ where the strong core source ends and the reflector begins, and (3) the flux approaches zero smoothly at the outer vacuum edge ($r = 50 thin "cm"$).],
)

= Criticality, Neutron Importance & Power Schemas (`eigen_demo`)

*Big picture:* Now we remove the external neutron lamp and ask a real reactor question: *if fission produces its own neutrons, what shape does the self-sustaining population naturally settle into?* That natural shape is the *forward eigenmode*, and its multiplication factor is #keff (for this small 7-assembly 2-group demo, $#keff = #sci(kr.at(0), sig: 7)$ because high leakage out of a tiny 7-hex cluster makes it strongly subcritical without a full-size core).

`eigen_demo` also solves the mathematically transposed *adjoint problem*, which produces the *neutron importance map* ($PhiAdj0$)—answering the intuitive question: *"If I drop one extra neutron at spot $(x, y)$, how strongly will it amplify the future chain reaction?"* Exact discrete transpose parity guarantees $#keffAdj = #keff$ to within $#sci(kr.at(2), sig: 4) thin "pcm"$!

== Hex-Z Midplane Fast Scalar Flux (`hexz_midplane_phi0_g0.svg`)

#schema-entry(
  "results/eigen_demo/hexz_midplane_phi0_g0.svg",
  img-height: 7.3cm,
  [Top-down midplane map of fast-energy-group ($g = 1$) forward scalar flux scaled to $3.0 times 10^9 thin "W"$ total core power.],
  [The actual spatial distribution of high-energy ("fast") neutrons in the 7-hex critical eigenmode once the entire core's fission output is scaled to a full Superphénix-class thermal power of $3.0 thin "GW"_"th"$.],
  [Isotropic 1:1 $(x, y)$ slice in $"cm"$ (`Tri(8)`, 2,688 fine midplane triangles) with bold black outlines separating the central MOX driver assembly from the six outer blanket assemblies. The `Viridis` colorbar reports physical flux in neutrons per square centimeter per second ($"n" \/ ("cm"^2 dot.op "s")$).],
  [Fast neutron flux peaks strongly inside the central MOX driver—where most fissions born at MeV energies occur—and drops sharply across the outer blanket assemblies as neutrons either slow down into the lower energy group or leak out the outer hexagon faces. Notice the six-fold symmetry reflecting the identical outer assemblies.],
)

== Hex-Z Midplane Fast Adjoint Importance (`hexz_midplane_adj0_g0.svg`)

#schema-entry(
  "results/eigen_demo/hexz_midplane_adj0_g0.svg",
  img-height: 7.1cm,
  [Top-down midplane map of fast-group ($g = 1$) discrete adjoint importance $phi_(0,1)^dagger (x, y)$.],
  [How "valuable" a fast neutron placed at position $(x, y)$ is to sustaining the reactor's chain reaction. Reactor physicists use this importance map as a weighting function to compute safety-critical kinetic parameters like the effective delayed neutron fraction ($#beff = #sci(kr.at(3), sig: 4) thin "pcm"$) and prompt neutron lifetime ($#LambdaGen = #sci(kr.at(4), sig: 4) thin "s"$).],
  [Same 1:1 $(x, y)$ geometry as Section 3.1, now using the `Plasma` palette (deep indigo = low importance, warm yellow = maximum importance) in normalized arbitrary units (a.u.).],
  [A neutron born deep in the central MOX hexagon (bright yellow) is surrounded by fissile plutonium on all sides and has a high chance of triggering another fission. A neutron placed near the outer rim of a blanket assembly (deep indigo) is very likely to escape into empty space without causing a single fission—so its importance drops dramatically toward the perimeter.],
)

== Hex-Z Midplane Fission Power Density (`hexz_midplane_power.svg`)

#schema-entry(
  "results/eigen_demo/hexz_midplane_power.svg",
  img-height: 7.1cm,
  [Top-down midplane volumetric fission heat generation ($"W/cm"^3$) normalized to $3.0 thin "GW"_"th"$.],
  [Where thermal heat is actually produced inside the reactor slice. Unlike flux (which spreads smoothly even into weakly fissile regions), power density multiplies neutron flux by each zone's local fission cross-section ($kappa Sigma_f$).],
  [Isotropic 1:1 $(x, y)$ geometry in $"cm"$, colored with the `Inferno` heat palette (near-black = very low heat, fiery orange/yellow = intense heat production) in watts per cubic centimeter ($"W/cm"^3$).],
  [Compare this directly with Section 3.1! While neutron flux $phi_0$ transitions fairly smoothly from center to outer assemblies, fission *power* plunges abruptly like a cliff right at the bold hexagonal wall separating the central MOX driver from the outer blanket. Because the blanket contains far less fissile material, the central MOX hexagon carries the overwhelming share of heat generation (note: concentrating full $3.0 thin "GW"_"th"$ plant power into this single 7-hex cluster pushes central peak power density to $approx 1.17 times 10^5 thin "W/cm"^3$, compared with $100$--$500 thin "W/cm"^3$ spread across a full 364-assembly Superphénix core).],
)

== Axial Layer-Averaged Fast Scalar Flux (`axial_flux.svg`)

#schema-entry(
  "results/eigen_demo/axial_flux.svg",
  img-height: 6.9cm,
  [Vertical (axial) profile of layer-averaged fast scalar flux $chevron.l phi_(0,1) chevron.r (z)$ from bottom ($z = 0$) to top ($z = 120 thin "cm"$).],
  [How the neutron population varies with height from the bottom of the $120 thin "cm"$ active core to the top. Each point averages the fast flux across all 7 hexagonal assemblies at that vertical elevation $z$.],
  [Horizontal axis: elevation $z$ ($"cm"$) from $0$ to $120 thin "cm"$ across 120 fine axial layers ($Delta z = 1.0 thin "cm"$). Vertical axis: layer-averaged fast scalar flux in $"n" \/ ("cm"^2 dot.op "s")$.],
  [The curve forms a classic symmetric *chopped cosine* arch—peaking right at the vertical midplane ($z = 60 thin "cm"$) and curving gracefully downward toward the top and bottom boundaries where neutrons escape axially. Because this demo uses uniform axial fuel properties and symmetric top/bottom boundaries, the arch is mirror-symmetric around $z = 60 thin "cm"$.],
)

= Fuel Burnup & Plutonium Breeding Schemas (`deplete_demo`)

*Big picture:* A reactor does not stay chemically frozen while it produces power. Over 120 Effective Full-Power Days ($"EFPD"$) at $1.0 thin "GW"_"th"$, `deplete_demo` alternates between solving #SP3 neutron transport and evolving the isotopic inventory ($attach("U", tl: 238)$, $attach("Pu", tl: 239)$, $attach("Pu", tl: 240)$) with the high-precision `CRAM-16` matrix exponential solver.

As the core burns fissile $attach("Pu", tl: 239)$, the surrounding depleted-$attach("U", tl: 238)$ blanket captures escaping neutrons and transmutes into fresh $attach("Pu", tl: 239)$. Engineers track this fuel balance with three linked metrics:
- *Internal Breeding Gain (#IBG):* net fissile gain inside the MOX core (negative because the core consumes more fissile plutonium than it creates internally).
- *External Breeding Gain (#EBG):* fissile plutonium created inside the surrounding uranium blankets (strongly positive).
- *Breeding Ratio ($#BR = 1 + #IBG + #EBG$):* total fissile atoms produced per fissile atom destroyed. Whenever $#BR > 1$, the reactor is a net *breeder*—creating more nuclear fuel than it burns!

== Multiplication Factor Evolution over Time (`burnup_keff.svg`)

#schema-entry(
  "results/deplete_demo/burnup_keff.svg",
  img-height: 6.8cm,
  [Cycle trajectory of the core multiplication factor $keff(t)$ over 120 Effective Full-Power Days.],
  [How the reactor's reactivity drifts as fuel is consumed over 120 days of continuous $1.0 thin "GW"_"th"$ operation (accumulating $#sci(br-eoc.at(1), sig: 4) thin "GWd/tHM"$ of burnup).],
  [Horizontal axis: operating time in Effective Full-Power Days ($"EFPD"$) from Beginning of Cycle (`BOC`, $0$) to End of Cycle (`EOC`, $120$), resolved across 120 daily `LE/QI` steps ($Delta t = 1.0 thin "EFPD"$, 121 smooth states). Vertical axis: dimensionless multiplication factor #keff.],
  [The curve slopes smoothly and monotonically downward from $#sci(tr-boc.at(1), sig: 7)$ at BOC to $#sci(tr-eoc.at(1), sig: 7)$ at EOC. Why does #keff drop even though the whole reactor has $#BR > 1$? Because fissile $attach("Pu", tl: 239)$ is being destroyed in the *high-importance central core* while replacement $attach("Pu", tl: 239)$ is being bred in the *low-importance outer blanket* (remember Section 3.2!). In a real reactor, control rods are gradually withdrawn over the cycle to compensate for this burnup reactivity swing.],
)

== Breeding Ratio & Gain Decomposition (`burnup_breeding.svg`)

#schema-entry(
  "results/deplete_demo/burnup_breeding.svg",
  img-height: 6.8cm,
  [Simultaneous 120-EFPD evolution of total Breeding Ratio (#BR, blue), External Breeding Gain (#EBG, green), and Internal Breeding Gain (#IBG, red).],
  [A three-curve breakdown revealing *where* new fissile fuel is won or lost across the core-plus-blanket system over the operating cycle.],
  [Horizontal axis: time in $"EFPD"$ ($0$ to $120$). Vertical axis: dimensionless breeding metrics. The legend distinguishes the three colored curves: blue = total $#BR = 1 + #IBG + #EBG$, green = blanket #EBG (positive), and red = core #IBG (negative, below zero).],
  [Look at three striking physical trends: (1) red #IBG starts negative ($#sci(br-boc.at(2), sig: 4)$) because the MOX core is a net consumer of plutonium; (2) green #EBG sits higher in magnitude ($#sci(br-boc.at(3), sig: 4)$) because the $attach("U", tl: 238)$ blanket captures escaping neutrons efficiently; and (3) blue #BR stays strictly above $1.0$ the entire time—climbing from $#sci(br-boc.at(4), sig: 5)$ at BOC to $#sci(br-eoc.at(4), sig: 5)$ at EOC as core plutonium depletes and the relative capture-to-fission balance shifts in favor of breeding.],
)

== Beginning-of-Cycle (BOC) RZ Power Density (`rz_boc_power_heatmap.svg`)

#schema-entry(
  "results/deplete_demo/rz_boc_power_heatmap.svg",
  img-height: 7.0cm,
  [2D `RZ` volumetric fission power density ($"W/cm"^3$) at Beginning of Cycle ($0 thin "EFPD"$).],
  [A vertical center-to-edge snapshot of where heat is generated on Day 0, when the central MOX core ($r <= 60 thin "cm"$, $12.5 <= z <= 87.5 thin "cm"$) is fresh and the surrounding blanket contains almost pure depleted $attach("U", tl: 238)$.],
  [Horizontal axis: radius $r$ ($0$ to $100 thin "cm"$); vertical axis: height $z$ ($0$ to $100 thin "cm"$) resolved on a crisp $100 times 100$ mesh (isotropic $1.0 thin "cm" times 1.0 thin "cm"$ cells). The `Inferno` colorbar maps volumetric heat generation in $"W/cm"^3$.],
  [Virtually all heat production is tightly boxed inside the glowing central MOX rectangle, peaking on the centerline at mid-height ($r = 0, z = 50 thin "cm"$). The outer radial blanket ($r > 60 thin "cm"$) and top/bottom axial blankets ($z < 12.5 thin "cm"$ or $z > 87.5 thin "cm"$) appear almost pitch-black because fresh $attach("U", tl: 238)$ barely fissions at all.],
)

== End-of-Cycle (EOC) RZ Power Density (`rz_eoc_power_heatmap.svg`)

#schema-entry(
  "results/deplete_demo/rz_eoc_power_heatmap.svg",
  img-height: 7.0cm,
  [2D `RZ` volumetric fission power density ($"W/cm"^3$) at End of Cycle ($120 thin "EFPD"$).],
  [The exact same core cross-section 120 full-power days later, after continuous neutron irradiation has converted part of the depleted-$attach("U", tl: 238)$ blanket into freshly bred fissile $attach("Pu", tl: 239)$.],
  [Identical `RZ` axes ($r$ and $z$ in $"cm"$) and `Inferno` power density scale ($"W/cm"^3$) as Section 4.3, inviting direct side-by-side comparison.],
  [Compare the colorbar ceiling and the core--blanket boundary against Section 4.3: while total reactor power remains fixed at $1.0 thin "GW"_"th"$, the peak power density inside the central MOX core softens visibly (from $approx 2.10 times 10^3 thin "W/cm"^3$ at BOC down to $approx 2.02 times 10^3 thin "W/cm"^3$ at EOC) as newly bred $attach("Pu", tl: 239)$ begins carrying a larger fraction of fission heat in the surrounding radial and axial blankets (raising the outer blanket floor from $3$ to $4 thin "W/cm"^3$). That gradual *outward power shift into the blanket* is why fast-reactor engineers must provide growing cooling capacity for blanket assemblies over their lifetime.],
)

== Net RZ Power Shift Map ($Delta P = P_"EOC" - P_"BOC"$) (`rz_delta_power_heatmap.svg`)

#schema-entry(
  "results/deplete_demo/rz_delta_power_heatmap.svg",
  img-height: 7.0cm,
  [Zero-centered diverging `RdBu` difference map $Delta P(r, z) = P_"EOC" (r, z) - P_"BOC" (r, z)$ in $"W/cm"^3$.],
  [Instead of comparing Section 4.3 and Section 4.4 side by side by eye, this map subtracts Day 0 directly from Day 120 in every single mesh cell—revealing *exactly where* local fission heat rose or fell over the cycle.],
  [Identical `RZ` axes ($r$ and $z$ in $"cm"$) as Sections 4.3--4.4, using a white-centered diverging red--blue (`RdBu`) palette where zero sits at pure white: *red* marks cells gaining power over time ($Delta P > 0$) and *blue* marks cells losing power ($Delta P < 0$).],
  [Notice how unmistakable the breeding wave becomes: the entire surrounding radial and axial blanket frame lights up solid *red* as bred $attach("Pu", tl: 239)$ builds up, while the high-burnup central MOX region turns deep *blue* as its plutonium depletes and overall reactor power stays normalized at $1.0 thin "GW"_"th"$.],
)

= Heat Removal, Fuel Pin Internals & Multiphysics Schemas (`th_demo`)

*Big picture:* In a real reactor, neutrons and heat continuously talk to each other. Fission heats the MOX fuel pellets, steel cladding, and rising liquid sodium. When the core heats up from isothermal cold inlet temperature ($668.15 thin "K"$) to full power ($1.0 thin "GW"_"th"$), three physical feedbacks immediately push back on the chain reaction:
1. *Doppler broadening ($#sci(th-summary.at(17), sig: 5) thin "pcm"$):* hotter $attach("U", tl: 238)$, $attach("Pu", tl: 239)$, and structural $attach("Fe", tl: 56)$ nuclei jiggle faster and broaden resonance capture.
2. *Sodium thermal expansion ($#sci(th-summary.at(18), sig: 4, plus: true) thin "pcm"$ whole-core, $#sci(th-summary.at(19), sig: 4, plus: true) thin "pcm"$ central IC):* hotter sodium becomes slightly less dense—hardening the neutron spectrum positively in the central IC while increasing outward neutron leakage around the perimeter.
3. *Fuel & driveline thermal expansion ($#sci(th-summary.at(20), sig: 4) thin "pcm"$):* the heated fuel stack stretches axially ($epsilon_z = #sci(th-summary.at(12), sig: 4)\%$ here), lowering fissile density; the diagnostic control-rod shift $Delta z_"CR" = #sci(th-summary.at(14), sig: 4, plus: true) thin "cm"$ tracks differential driveline motion while rods are withdrawn.

Together, these feedbacks drop reactivity by $#sci(th-summary.at(2), sig: 5) thin "pcm"$ (from cold $#keff = #sci(th-summary.at(0), sig: 7)$ down to hot $#keff = #sci(th-summary.at(1), sig: 7)$)—a crucial *inherent negative feedback* that naturally stabilizes the reactor against overheating!

== RZ Effective Fuel Temperature Map (`rz_t_fuel_heatmap.svg`)

#schema-entry(
  "results/th_demo/rz_t_fuel_heatmap.svg",
  img-height: 7.1cm,
  [2D `RZ` map of converged effective Doppler fuel temperature $Teff(r, z)$ ($"K"$) at $1.0 thin "GW"_"th"$.],
  [The effective ceramic fuel temperature inside every ring and axial slice of the Superphénix-scale core at full-power equilibrium. This radial-weighted average temperature $Teff$ governs Doppler neutron absorption in the nuclear cross-section solver.],
  [Horizontal axis: radius $r$ ($"cm"$) across 20 parallel radial rings covering three material zones—10 Inner Core MOX (`IC MOX`), 5 higher-enrichment Outer Core MOX (`OC MOX`), and 5 depleted-$attach("U", tl: 238)$ Radial Blanket (`RB UO2`). Vertical axis: active core height $z$ ($"cm"$) resolved in 400 exact $0.25 thin "cm"$ slices, with cold sodium entering at the bottom ($z = 0$) and exiting at the top. The `Inferno` colorbar gives temperature in Kelvin ($"K"$).],
  [Notice two classic fast-reactor signatures! First, the hottest bright-yellow band is *not* only at $r = 0$, but also flares up in the higher-plutonium `OC MOX` enrichment zone (engineers deliberately boost outer-core enrichment to flatten the radial power profile across the reactor). Second, vertically the hot spot sits *above* mid-height because rising sodium is already warmer in the upper half of the core, pushing the fuel temperature peak upward! Meanwhile, the outer radial blanket stays dramatically cooler (dark purple).],
)

== RZ Liquid-Sodium Coolant Temperature Map (`rz_t_na_heatmap.svg`)

#schema-entry(
  "results/th_demo/rz_t_na_heatmap.svg",
  img-height: 7.0cm,
  [2D `RZ` map of liquid-sodium coolant temperature $Tcool(r, z)$ ($"K"$) under common-plenum flow splitting.],
  [How the liquid sodium warms up as it travels vertically upward through parallel cooling channels from bottom ($z = 0$) to top, driven by a shared pressure drop across all assemblies (`common plenum`, total flow $5.30 times 10^3 thin "kg/s"$).],
  [Same `RZ` axes as Section 5.1, colored with `Viridis` in Kelvin ($"K"$) from cold inlet temperature ($668.15 thin "K"$, dark purple at bottom) to the hottest channel outlet ($#sci(th-summary.at(9), sig: 4) thin "K"$, bright yellow at top).],
  [Unlike the fuel temperature (which peaks near mid-upper height and drops back down near the top), coolant temperature rises *monotonically from bottom to top* in every single channel because sodium keeps accumulating heat all the way up the fuel rod! Also notice how inlet flow gagging (3-zone graded $K_"orif" = 280 \/ 475 \/ 2850$ across the radial blanket rings, matching Superphénix's inner-to-outer flow grading and steering only $#sci(th-summary.at(16), sig: 3)\%$ of core flow through `RB UO2`) concentrates cooling through the hot MOX core (mean outlet $#sci(th-summary.at(8), sig: 4) thin "K"$) while leaving the peak sodium temperature safely $#sci(th-summary.at(10), sig: 4) thin "K"$ below boiling.],
)

== Peak-Node Radial Fuel Pin Temperature Profile (`pin_radial_temp.svg`)

#schema-entry(
  "results/th_demo/pin_radial_temp.svg",
  img-height: 6.5cm,
  [Radial temperature slice $T(r)$ inside the hottest single MOX fuel pin, from its central hole out to the steel cladding wall.],
  [Zooming in by a factor of $1000$ from the meter-scale reactor down to a *single pencil-thin fuel rod* (radius just $4.25 thin "mm"$!) at the hottest node in the core. The curve shows how heat flows radially outward from the ceramic MOX pellet to the liquid sodium outside.],
  [Horizontal axis: radial distance $r$ from the pin's center in *millimeters* ($"mm"$), starting at the hollow inner bore ($1.00 thin "mm"$) and ending at the outer steel cladding surface ($4.25 thin "mm"$), resolved with 104 fine radial shells (80 MOX + 24 Type 316Ti cladding). Vertical axis: local material temperature in Kelvin ($"K"$).],
  [Every bend in this curve reveals a distinct physical layer of a fast-reactor fuel pin:
    (1) *Hollow bore ($r < 1.00 thin "mm"$):* left empty on purpose to keep the center cooler and give fission gases room to escape;
    (2) *Annular MOX ceramic ($1.00$--$3.57 thin "mm"$):* a steep downward dome dropping from $#sci(th-summary.at(6), sig: 4) thin "K"$ down toward $approx 1.1 times 10^3 thin "K"$ because oxide ceramic conducts heat poorly;
    (3) *Helium gas gap ($3.57$--$3.685 thin "mm"$):* $115 thin mu"m"$ nominal cold gap ($45 thin mu"m"$ hot gap in the Ross--Stoute closure), yet it creates a dramatic vertical temperature *cliff* because gas insulates far more than solid metal;
    (4) *Type 316Ti steel cladding ($3.685$--$4.25 thin "mm"$):* $0.565 thin "mm"$-thick steel conducts heat briskly, so temperature slopes gently across the wall at this mid-core peak-fuel elevation (while the core-wide hottest cladding near the top sodium outlet reaches $#sci(th-summary.at(15), sig: 4) thin "K"$ inner / $#sci(th-summary.at(7), sig: 4) thin "K"$ outer—safely below steel's $1.683 times 10^3 thin "K"$ melting point).],
)

== Multiphysics Solver Convergence: Anderson vs. Picard (`picard_convergence.svg`)

#schema-entry(
  "results/th_demo/picard_convergence.svg",
  img-height: 6.6cm,
  [Logarithmic decay of the maximum temperature mismatch between successive neutronics--thermal-hydraulics iterations for Anderson Acceleration (`blue`) vs. plain Picard fixed-point iteration (`red`).],
  [A behind-the-scenes "health monitor" of the numerical algorithm finding the coupled equilibrium. Because neutron power depends on temperature and temperature depends on neutron power, the solver alternates back and forth—measuring after each loop how much the hottest temperature anywhere in the core still changed ($max abs(Delta T)$).],
  [Horizontal axis: outer iteration number $k = 0, 1, 2, dots$ Vertical axis: *base-10 logarithm* $log_(10)(max abs(Delta T))$ in Kelvin—so each step of $-2$ on the vertical axis means the error shrank by a factor of $100$ ($0 -> 1 thin "K"$, $-2 -> 10^(-2) thin "K"$, $-5 -> 10^(-5) thin "K"$ convergence gate). Blue curve: *Anderson Acceleration* ($m_"AA" = 4$, smartly blends the last 4 iterations); red curve: *Plain Picard* ($m_"AA" = 0$, naive back-and-forth substitution).],
  [Both curves plummet steeply across seven orders of magnitude—proving that the multiphysics coupling is numerically stable and converges cleanly to machine-tight equilibrium ($< 1.0 times 10^(-5) thin "K"$ temperature residual and $#sci(th-summary.at(5), sig: 3)$ global energy conservation error). Notice how blue Anderson Acceleration bends downward faster than plain Picard (#th-summary.at(3) vs. #th-summary.at(4) outer iterations here), demonstrating why accelerated fixed-point coupling saves expensive 3D transport solves on larger full-core runs.],
)

= Fast-Reactor Transients & Inherent Safety Schemas (`transient_demo` & `kgh_bench`)

*Big picture:* Everything in Sections 2--5 was either a steady snapshot or a slow weeks-long burnup cycle. In `transient_demo` and `kgh_bench`, *Atome* answers the ultimate reactor safety question: *what happens second-by-second—and even millisecond-by-millisecond—if a control rod suddenly shoots out of the core?*

Two physics ideas make fast-reactor transients both dramatic and remarkably safe:
- *The Dollar Reactivity Scale (\$1.00 = #beff):* Roughly $0.37\%$ of fast-fission neutrons are born "delayed" (seconds after fission), acting like a gentle brake on chain-reaction speed. Reactors count reactivity in *dollars*: below \$1.00, delayed neutrons pace power changes safely; above \$1.00 (*prompt supercritical*), fission multiplies purely on microsecond prompt neutrons.
- *Self-Quenching Doppler Brake (`kgh_bench`):* Even without scramming control rods, heating the fuel widens resonance capture in $attach("U", tl: 238)$ and expands core structures ($k = #sci(kgh-summary.at(0), sig: 4) thin "pcm/K"$, $g = #sci(kgh-summary.at(1), sig: 4) thin "pcm/K"$, $h = #sci(kgh-summary.at(2), sig: 4) thin "pcm/%"$). Notice all three `KGH` coefficients are strictly negative: hotter coolant or higher power automatically pushes reactivity *down*.

To prove the transient solver is mathematically rock-solid, `transient_demo` compares two completely independent time-integration methods on the exact same $+1.15 thin #beff$ (\$1.15) rod ejection: fast adaptive `PCQM` (`Radau IIA`, solid blue) vs. brute-force full-space `Direct BDF-2` (dashed red overlay), agreeing to within $#sci(trans-summary.at(5), sig: 3)\%$ in peak power and $#sci(trans-summary.at(8), sig: 3)\%$ in total energy!

== Prompt Burst Power Excursion: Linear Scale (`power_pcqm_vs_bdf2.svg`)

#schema-entry(
  "results/transient_demo/power_pcqm_vs_bdf2.svg",
  img-height: 6.7cm,
  [Relative core power $P(t) \/ P_0$ during a calibrated $+1.15 thin #beff$ control-rod ejection comparing solid blue `PCQM` and dashed red `Direct BDF-2`.],
  [How reactor power skyrockets into a sharp spike when a control rod worth $+1.15 thin #beff$ (\$1.15) is pulled linearly out over $1.0 thin "ms"$, and then slams right back down on its own within a few milliseconds.],
  [Horizontal axis: elapsed transient time in *milliseconds* ($0$ to $12 thin "ms"$). Vertical axis: dimensionless relative power $P(t) \/ P_0$ (how many times higher power rises compared to initial power $P_0 = 4.00 times 10^7 thin "W"$). The solid blue `PCQM` curve sits directly underneath the dashed red `Direct BDF-2` curve so both solvers remain simultaneously visible.],
  [Power stays almost flat until the rod passes $+1.00 thin #beff$ near $t approx 0.9 thin "ms"$, surges to a sharp peak as prompt neutrons multiply, and then drops precipitously back down as heated fuel creates negative Doppler reactivity. Seeing the dashed red curve trace cleanly over the solid blue curve confirms `PCQM` matches full direct integration without bias.],
)

== Prompt Burst Power Excursion: Log Scale (`power_log_pcqm_vs_bdf2.svg`)

#schema-entry(
  "results/transient_demo/power_log_pcqm_vs_bdf2.svg",
  img-height: 6.7cm,
  [Base-10 logarithm $log_(10)(P(t) \/ P_0)$ of the same $+1.15 thin #beff$ power excursion shown in Section 6.1.],
  [The exact same rod-ejection curve, plotted logarithmically so each `+1` tick means $10 times$ higher power (`0` $= 1 times$, `2` $= 100 times$, `4` $= "10,000" times$). Whereas linear scale squashes everything before and after the peak flat against zero, log scale reveals the entire rise and cooling tail.],
  [Horizontal axis: time in milliseconds ($0$ to $12 thin "ms"$). Vertical axis: $log_(10)(P(t) \/ P_0)$ comparing solid blue `PCQM` vs. dashed red `Direct BDF-2`.],
  [Look at the straight diagonal climb following rod ejection: a straight line on a log plot means pure *exponential growth* at the prompt reactor period! After the rounded apex, notice the curve drops steeply and flattens onto a gentler decay-heat and delayed-neutron tail—still tracked identically across orders of magnitude by both solvers.],
)

== Dynamic Reactivity Turnaround (`reactivity_pcm.svg`)

#schema-entry(
  "results/transient_demo/reactivity_pcm.svg",
  img-height: 6.7cm,
  [Dynamic core reactivity $rho(t)$ in `pcm` across the $+1.15 thin #beff$ rod ejection and self-quenching Doppler turnaround (vs. dashed red $1.00 thin #beff$ prompt-critical threshold).],
  [The tug-of-war between external reactivity *pushed in* by the ejected control rod and negative reactivity *pushing back* from heating fuel (`Doppler`).],
  [Horizontal axis: time in milliseconds ($0$ to $12 thin "ms"$). Vertical axis: dynamic reactivity $rho(t)$ in `pcm` ($+1.0 times 10^2 thin "pcm"$ $= 0.1\%$). The horizontal dashed red reference line marks the prompt-critical threshold $1.00 thin #beff = #sci(trans-summary.at(17), sig: 4) thin "pcm"$ (\$1.00).],
  [Three clear stages jump right off the graph: (1) from $0$ to $1.0 thin "ms"$, reactivity climbs across the dashed red $1.00 thin #beff$ line to peak near $#sci(trans-summary.at(18), sig: 4) thin "pcm"$ as early Doppler feedback subtracts slightly from the $+426 thin "pcm"$ static rod worth; (2) during the prompt burst, massive fuel heating drives $rho(t)$ steeply *downward*, crossing back *below* $1.00 thin #beff$ precisely as power peaks in Section 6.1; (3) per Nordheim--Fuchs prompt-burst symmetry, Doppler only needs to pull $rho(t)$ below prompt-critical ($#beff$)—settling near $#sci(trans-summary.at(19), sig: 4) thin "pcm"$ ($approx$ +\$0.81)—to terminate the burst onto the gentle delayed-neutron tail.],
)

== Peak Core Thermal Response (`peak_temps_k.svg`)

#schema-entry(
  "results/transient_demo/peak_temps_k.svg",
  img-height: 6.7cm,
  [Peak MOX fuel temperature ($T_"fuel,max"$, solid dark red), outer steel cladding ($T_"clad,max"$, solid amber), and liquid sodium coolant ($T_"Na,max"$, dashed blue) during the $+1.15 thin #beff$ excursion.],
  [How much heat actually reaches the fuel, cladding, and sodium coolant during the brief millisecond power burst.],
  [Horizontal axis: time in milliseconds ($0$ to $12 thin "ms"$). Vertical axis: maximum temperature anywhere in the core in Kelvin ($"K"$). Three curves separate the thermal layers—and because thermal inertia holds cladding and sodium nearly flat at $approx 708 thin "K"$ over just $12 thin "ms"$, $T_"Na,max"$ uses dashed blue so solid amber $T_"clad,max"$ peeks cleanly through every gap.],
  [Because the power spike deposits energy so quickly inside oxide ceramic pellets, *red fuel temperature* shoots up sharply from around $8.9 times 10^2 thin "K"$ to $#sci(trans-summary.at(12), sig: 4) thin "K"$ right during the burst—delivering the instant Doppler braking seen in Section 6.3—while thermal inertia across the gas gap and steel wall keeps *amber cladding* ($#sci(trans-summary.at(13), sig: 4) thin "K"$) and *blue sodium* ($#sci(trans-summary.at(14), sig: 4) thin "K"$) barely disturbed and $#sci(trans-summary.at(15), sig: 4) thin "K"$ below boiling!],
)

= Full-Core 919-Assembly 3D Superphénix & International SFR Schemas (`m7a_scorecard`)

*Big picture:* Until Section 6, *Atome* verified its solvers on simplified 7-hexagon clusters and smooth 2D cylindrical `RZ` slices. In Milestone `M7a` (`m7a_scorecard`), every solver comes together at *full commercial reactor scale*: all *919 individual hexagonal assemblies* of France's `3.0 GWth` *Superphénix* plant stacked `2.00 m` tall (`220,560` 3D `Tri(1)` wedge cells across `40` axial layers), tracking temperatures in *941 explicit 32-shell fuel-pin models* and reconstructing local heat output for every single one of the reactor's *117,493 physical fuel and blanket pins*, plus the `60 × 60` commensurate 48-step `OECD/NEA` burnup benchmark and `8 × 18` *Phénix* transient checks.

== Canonical 919-Assembly Core Blueprint (`spx_core_zones.svg`)

#schema-entry(
  "results/m7a_scorecard/spx_startup/spx_core_zones.svg",
  img-height: 6.9cm,
  [Top-down map of all 919 hexagonal subassemblies inside the full-scale *Superphénix* core with a discrete 7-color categorical legend.],
  [The real honeycomb floorplan of *Superphénix*: what sits inside every single hexagonal slot from the core center (`0, 0`) out to the outer steel shielding boundary.],
  [Horizontal and vertical axes measure position $(x, y)$ in centimeters (`cm`, $plus.minus 300 thin "cm"$ span). Seven discrete color swatches identify each assembly family cleanly without a continuous colorbar: *crimson* = Inner MOX (`190` SAs, 271 pins each); *amber* = higher-enrichment Outer MOX (`168` SAs, 271 pins); *olive* = depleted-$attach("U", tl: 238)$ Radial Blanket (`225` SAs, 91 pins); *charcoal* = 21 main `SCP` control rods; *purple* = 3 backup `SAC` shutdown rods; *cream* = 18 `DIMEP` steel diluents; *light grey* = 294 outer 316Ti steel reflectors.],
  [Notice how carefully engineered a real fast reactor is! Rather than a uniform block of fuel, designers tuck 21 charcoal `SCP` control rods into an inner (`6`) + outer (`15`) ring, place cream `DIMEP` steel diluents inside the inner core to flatten flux, wrap two olive breeding blanket rings around the amber outer MOX, and surround everything with thick light-grey steel reflector rings to bounce escaping neutrons back inside.],
)

== Full-Core Assembly Power Distribution (`spx_assembly_power.svg`)

#schema-entry(
  "results/m7a_scorecard/spx_startup/spx_assembly_power.svg",
  img-height: 6.9cm,
  [3D #SP3 + Thermal-Hydraulics equilibrium thermal power $P_"SA"$ (`MW`) produced by each of the 919 assemblies at `3.00 GWth` Hot Full Power.],
  [How the total `3,000 MW` of nuclear heat splits across individual assemblies across the entire core footprint when neutrons and sodium cooling reach steady state.],
  [Isotropic $(x, y)$ honeycomb in centimeters (`cm`). The `Inferno` colorbar reads megawatts thermal (`MW`) per assembly—bright yellow (`> 10 MW`) marks the hardest-working MOX assemblies, deep purple marks low-power blanket assemblies, and black slots (`0 MW`) are non-fissile control rods, diluents, and reflectors.],
  [Compare the inner crimson vs. outer amber zones from Section 7.1! Even near the edge of the active core, outer MOX assemblies pull almost equal duty with the center (peak pin power $#sci(spx-pin-recon.at(2).at(4), sig: 4) thin "kW"$ in outer MOX vs. $#sci(spx-pin-recon.at(1).at(4), sig: 4) thin "kW"$ in inner MOX)—proving that two-zone plutonium enrichment successfully *flattens radial power* so the outer core pulls its weight without overheating the center. Meanwhile, control-rod and diluent slots stamp dark non-fissile cutouts right inside the honeycomb.],
)

== Intra-Assembly Reconstructed Pin Peaking $F_q$ (`spx_peak_pin_fq.svg`)

#schema-entry(
  "results/m7a_scorecard/spx_startup/spx_peak_pin_fq.svg",
  img-height: 6.9cm,
  [Hottest-to-average pin power ratio $F_q$ inside every MOX (`271` pins) and Radial Blanket (`91` pins) assembly, spanning `117,493` reconstructed fuel pins.],
  [Even inside *one single hexagonal bundle*, not all 271 pins generate identical heat: pins closer to an adjacent high-flux neighbor run hotter than average. $F_q$ measures that local hot-pin multiplier ($F_q = P_"pin,max" \/ P_"pin,avg"$).],
  [Identical $(x, y)$ honeycomb map colored with `Viridis` showing the dimensionless peaking ratio $F_q >= 1.0$.],
  [Notice how $F_q$ climbs systematically toward the outer MOX ring and especially inside the radial blanket edge (`teal`/`bright green`, up to $approx 1.14$), where steep neutron flux gradients across a blanket bundle drive asymmetric plutonium breeding and power on its core-facing side! Non-fissile rods and reflectors sit flat at `1.00`.],
)

== Full-Core Liquid-Sodium Outlet Temperatures (`spx_t_na_outlet.svg`)

#schema-entry(
  "results/m7a_scorecard/spx_startup/spx_t_na_outlet.svg",
  img-height: 6.9cm,
  [Top-of-core sodium exit temperature $T_"Na,out"$ (`K`) across all 919 parallel assembly channels with 4-zone MOX (`ASS1`--`ASS4`) and 3-zone radial blanket orificing.],
  [How hot the molten liquid sodium leaves the top of each assembly after absorbing fission heat along the `2.00 m` stack—directly governing thermal stress on upper steel structures and margin below sodium boiling.],
  [Same $(x, y)$ core map colored with `Plasma` in Kelvin (`K`), from cold `668.15 K` inlet sodium inside zero-power steel reflectors (deep purple) up to #sci(spx-summary.at(19), sig: 4) K at the hottest MOX outlets (bright yellow).],
  [Look at two realistic plant-design features working together: (1) graded multi-zone flow gagging (4-zone fissile MOX `ASS1`--`ASS4` + 3-zone radial blanket $K_"orif"$) matches coolant flow to radial power—keeping blanket cooling at #sci(spx-summary.at(15), sig: 3)% while flattening sodium exit temperatures across the MOX honeycomb, and (2) zero-power steel reflectors, `DIMEP` diluents, and withdrawn control rods remain cool (`purple`) near core inlet temperature.],
)

== 21-SCP Control Rod Bank Integral Worth Curve (`spx_csd_scurve.svg`)

#schema-entry(
  "results/m7a_scorecard/spx_startup/spx_csd_scurve.svg",
  img-height: 6.5cm,
  [Integral reactivity inserted $Delta rho$ (`pcm`) as all 21 main `SCP` (`CSD`) control rods move smoothly from 0% withdrawn (`ARO`) to 100% fully inserted.],
  [How strongly the reactor's 21 main boron-carbide control rods shut the chain reaction down at every percentage of downward stroke.],
  [Horizontal axis: bank insertion from `0%` (completely out) to `100%` (fully in, sampled across 11 smooth insertion steps). Vertical axis: negative reactivity worth $Delta rho$ in `pcm`, reaching #sci(spx-summary.at(13), sig: 4) pcm at full insertion.],
  [Notice why engineers call this an *`S`-curve*! Moving the rods through the first `0--20%` near the top blanket/plenum boundary barely absorbs neutrons (`shallow slope`); once the tips enter the high-flux mid-core (`25--75%`), the curve plunges steeply (`maximum differential worth`); and near `80--100%` it flattens out again as the bottom of the rods approaches low-flux lower fuel.],
)

== OECD/NEA 365-EFPD 3-Core Fast-Reactor Burnup Curves (`oecd_keff_burnup.svg`)

#schema-entry(
  "results/m7a_scorecard/oecd_burnup/oecd_keff_burnup.svg",
  img-height: 6.5cm,
  [Cycle multiplication factor $keff(t)$ over a 365-day (`1.0 year`) irradiation campaign across all three `OECD/NEA` SFR fuel families (`Oxide`, `Carbide`, `Metallic`).],
  [A long-duration "fuel mileage" check: starting with fresh fuel on Day 0 and burning through `365 EFPD` (#sci(m7a-card.at(13), sig: 4) `GWd/tHM` on the reference `Oxide` core), comparing how different fast-reactor fuel types hold reactivity over a full reactor year.],
  [Horizontal axis: irradiation time in Effective Full-Power Days (`0` to `365 EFPD`) across 48 `LE/QI` + `CRAM-16` steps on a commensurate `60 × 60 RZ` mesh. Vertical axis: dimensionless #keff comparing `Oxide (MOX)` (#sci(oecd-boc.at(1), sig: 6) to #sci(oecd-eoc.at(1), sig: 6), #sci(m7a-card.at(15), sig: 4) pcm swing) alongside denser `Carbide (MC)` and harder-spectrum `Metallic (U-Pu-Zr)` cores.],
  [Notice how smooth and distinct the three reactivity curves stay across 365 days—with denser/harder-spectrum `Carbide` and `Metallic` fuels sustaining higher internal breeding and flatter reactivity loss, while the `Oxide` core steadily breeds plutonium so its breeding ratio #BR rises from #sci(oecd-boc.at(2), sig: 4) to #sci(oecd-eoc.at(2), sig: 4).],
)

== Superphénix `-25 pcm` NRI Adaptive Macro-Step Relaxation (`spx_nri_step_relaxation.svg`)

#schema-entry(
  "results/m7a_scorecard/phenix_crw/spx_nri_step_relaxation.svg",
  img-height: 6.5cm,
  [Adaptive `PCQM` neutronic shape macro-step size $Delta t_"shape"$ (`ms`) relaxing smoothly over a 20-second Superphénix `-25 pcm` step transient.],
  [Why *Atome* can run slow reactor transients *faster than real time*: instead of staying locked to tiny microsecond time steps forever, the `pcqm_ctrl` controller checks when the spatial neutron shape settles down and automatically stretches its macro-step size.],
  [Horizontal axis: transient time in seconds (`0` to `20 s`). Vertical axis: macro-step duration $Delta t_"shape"$ in milliseconds (`ms`), climbing stepwise from the prompt-jump disturbance up to #sci(m7a-card.at(16), sig: 4) ms.],
  [Right after the `-25 pcm` control-rod step at $t = 0$, the solver takes tiny crisp steps (`~50 ms`) to capture the fast flux rearrangement cleanly. Once the prompt jump settles onto slow thermal cooling, each accepted step doubles/scales upward until reaching the `500 ms` ceiling—saving orders of magnitude of CPU work without losing accuracy!],
)

== Phénix EOL Control-Rod Withdrawal: `ACLP` Flowering Test (`phenix_crw_power_temp.svg`)

#schema-entry(
  "results/m7a_scorecard/phenix_crw/phenix_crw_power_temp.svg",
  img-height: 6.5cm,
  [Relative reactor power $P(t) \/ P_0$ during the *Phénix* End-of-Life (`IAEA-TECDOC-1742`, `160 MW` scaled model) control-rod withdrawal benchmark comparing `ACLP` structural flowering on ($w_"pad" = 0.5$, red) vs. off ($w_"pad" = 0.0$, dashed blue).],
  [A direct validation of a crucial structural-physics toggle in *Atome*: *Phénix*'s fuel wrappers bowed outward at the above-core load pads (`ACLP`, $w_"pad" = 0.5$) as coolant warmed, whereas *Superphénix* was designed without that pad flowering ($w_"pad" = 0.0$).],
  [Horizontal axis: transient time (`0` to `8 s`) while a control rod bank withdraws continuously over a realistic `100 cm` bank stroke. Vertical axis: dimensionless relative power $P(t) \/ P_0$ climbing from `1.00` to #sci(phenix-summary.at(2), sig: 5) with `ACLP` active vs. #sci(phenix-summary.at(3), sig: 5) without `ACLP`.],
  [As core outlet coolant warms by $approx #sci(phenix-summary.at(4), sig: 3) thin "K"$, the solid red trajectory ($w_"pad" = 0.5$) bends noticeably *below* the dashed blue baseline ($w_"pad" = 0.0$): extra radial splay of the fuel wrappers at the above-core load pads adds strong negative expansion feedback, proving multi-reactor structural configuration in one verified solver!],
)

= Level 2 Trigonal-$Z$ Nodal #SP3, `odCMFD` & Rod-Cusping Schemas (`m7b_validation`)

*Big picture:* In Milestone `M7b` (`m7b-bench`), *Atome* upgrades from Level 1 cell-averaged finite volumes (`FVM`) to Level 2 *Nodal Expansion Method (`NEM`)* #SP3 transport, adds *1-group and 2-group `odCMFD` acceleration* to slash 33-group solver cost on full `919`-assembly cores, re-validates the 18-layer *Superphénix* core against fine-mesh `Tri(2)` FVM and `Tri(1)` NEM references, and eliminates artificial control-rod "cusping" jumps during partial insertion.

== Axial Mesh Convergence: Nodal `NEM` vs. Finite-Volume `FVM` (`m7b_nem_vs_fvm_convergence.svg`)

#schema-entry(
  "results/m7b_validation/m7b_nem_vs_fvm_convergence.svg",
  img-height: 6.5cm,
  [Logarithmic eigenvalue error $log_(10)(abs(Delta k) thin ["pcm"])$ as active and blanket axial slices refine proportionally from `6/1` (`8` total planes) to `30/7` (`44` total planes) on a 7-hex `Tri(1)` 3D core.],
  [How accurately a coarse proportional axial grid (`6` to `30` active slices) predicts criticality when solved with Level 2 `NEM` (solid curves) versus Level 1 `FVM` (dashed curves), measured against ultra-fine `180`-plane (`120` active $+$ `30+30` blanket) references.],
  [Horizontal axis: number of active core slices (`6` to `30`, refining blankets proportionally at $N_z^"act" \/ N_z^"blk" = 4$). Vertical axis: $log_(10)$ of $abs(Delta k) times 10^5$ in `pcm`—remember each `-1` drop on a log scale means *$10 times$ smaller error*! Blue and red compare against an `180`-plane `Tri(1)` reference; green and amber compare against a radially and axially refined `180`-plane `Tri(4)` reference.],
  [Look at the massive vertical gap between dashed red (`FVM`) and solid blue (`NEM`): by `18--30` active planes, `NEM` shrinks axial discretization error smoothly down to $#sci(m7b-conv-rows.at(3).at(6), sig: 3)$--$#sci(m7b-conv-rows.at(5).at(6), sig: 3) thin "pcm"$—achieving up to a factor of $#sci(m7b-conv-rows.at(5).at(7), sig: 3)$ smaller axial error than `FVM` on the exact same mesh, while cutting total `Tri(4)` discrepancy by factors of $#sci(m7b-conv-rows.at(1).at(10), sig: 3)$--$#sci(m7b-conv-rows.at(5).at(10), sig: 3)$!],
)

== `1G` & `2G` `odCMFD` Solver Speedup (`m7b_cmfd_speedup.svg`)

#schema-entry(
  "results/m7b_validation/m7b_cmfd_speedup.svg",
  img-height: 6.5cm,
  [Comparison of fine-group transport sweeps (left) and pure-solver wall-clock time on a `log10` scale (right) for baseline `Wielandt` (slate) vs. `1G-CMFD` (blue) and `2G-CMFD` (green) across `2G`, `33G` `91-SA`, and full `33G` `919-SA` `Superphénix` cores.],
  [How much work `odCMFD` saves by solving a tiny 1- or 2-group coarse energy model between full 33-group transport sweeps—like checking a zoomed-out roadmap so you take far fewer expensive fine-scale steps.],
  [Left panel: total fine-group transport sweeps (#m7b-cmfd-rows.at(1).at(8) down to #m7b-cmfd-rows.at(3).at(8) on `2G`; #m7b-cmfd-rows.at(4).at(8) down to #m7b-cmfd-rows.at(6).at(8) on `33G` `91-SA`; #m7b-cmfd-rows.at(7).at(8) down to #m7b-cmfd-rows.at(8).at(8) on full `33G` `919-SA`). Right panel: pure-solver runtime on a `log10` axis (`1 ms` to `100 s`), with exact wall times and speedup multipliers printed above each bar.],
  [Both `1G-CMFD` and `2G-CMFD` match the baseline eigenvalue to $abs(Delta #keff) < 10^(-11)$ while slashing fine sweeps by up to #sci(m7b-cmfd-rows.at(2).at(9), sig: 3)-fold. On full 919-SA 33-group `SPX-919-33G` (`16,542` cells $times$ `33` groups, $#keff approx 1.00$), under tightened verification tolerances ($k_"tol" = 10^(-10)$, $"fiss"_"tol" = 10^(-9)$), `1G-CMFD` cuts sweeps by #sci(m7b-cmfd-rows.at(8).at(9), sig: 3)-fold (#m7b-cmfd-rows.at(7).at(8) $->$ #m7b-cmfd-rows.at(8).at(8)) and converges cleanly below `max_cycles` to $abs(Delta #keff) = #sci(m7b-cmfd-rows.at(8).at(5), sig: 3)$ in $#sci(float(m7b-cmfd-rows.at(8).at(10)) / 1000, sig: 3) thin "s"$ (#sci(m7b-cmfd-rows.at(8).at(11), sig: 3)-fold speedup), while `2G-CMFD` reaches $abs(Delta #keff) = #sci(m7b-cmfd-rows.at(9).at(5), sig: 3)$ in $#sci(float(m7b-cmfd-rows.at(9).at(10)) / 1000, sig: 3) thin "s"$!],
)

== Full 919-SA Superphénix Power Difference: `NEM` vs. `FVM` (`m7b_spx_nem_power_diff.svg`)

#schema-entry(
  "results/m7b_validation/m7b_spx_nem_power_diff.svg",
  img-height: 6.9cm,
  [Relative assembly power difference $(P_"NEM" - P_"FVM") \/ P_"FVM" times 100$ (%) across all 919 *Superphénix* subassemblies at `Conf1` ARO (`RdBu` diverging colormap centered at `0%`).],
  [Where Level 2 `NEM` redistributes predicted reactor power relative to Level 1 `FVM` on the full 18-layer 919-assembly *Superphénix* honeycomb.],
  [Isotropic $(x, y)$ core map in `cm` using the zero-centered `RdBu` scale (`blue` = `NEM` predicts lower local power than `FVM`; `white` = `0%` agreement; `red` = `NEM` predicts higher local power, up to $plus.minus #sci(m7b-summary.at(17), sig: 3)%$).],
  [Notice the concentric ring pattern! With continuous cubic/hyperbolic intra-node flux profiles instead of flat cell-centered finite differences, `NEM` resolves steep leakage gradients across the inner-to-outer MOX and outer-MOX-to-blanket interfaces—shifting power slightly (`RMS` $#sci(m7b-summary.at(18), sig: 3)%$) from the inner/blanket boundary into the outer MOX ring while keeping exact discrete adjoint parity at $#sci(m7b-summary.at(10), sig: 3) thin "pcm"$ and running in $#sci(float(m7b-summary.at(16)) / 1000, sig: 3) thin "s"$ via CMFD-accelerated `BiCgStab` (vs. `45.6 s` previously). Against a fine full-core `18L` `Tri(2)` `FVM` oracle (#m7b-summary.at(20) cells), CMFD-accelerated `Tri(1)` `NEM` (`99,252` cells) agrees within $#sci(m7b-summary.at(41), sig: 3)%$ `RMS` ($#sci(m7b-summary.at(40), sig: 3)%$ max) in $#sci(float(m7b-summary.at(42)) / 1000, sig: 3) thin "s"$, while `AxialOnly` `NEM` reconciles within $#sci(m7b-summary.at(70), sig: 4, plus: true) thin "pcm"$ of the full `60`-layer `Tri(1)` `FVM` axial continuum (#m7b-summary.at(63) cells).],
)

== Smooth vs. Stair-Stepped Control-Rod Cusping (`m7b_cusping_scurve.svg`)

#schema-entry(
  "results/m7b_validation/m7b_cusping_scurve.svg",
  img-height: 6.5cm,
  [Fine 51-point `21-SCP` bank reactivity worth curve (`0%` to `100%` in `2%` steps) comparing naive stair-stepped layer snapping (dashed red) against bilinear `AxialRodWeights` mitigation (solid blue).],
  [Why control rods seem to "stutter" in naive reactor meshes when a rod tip stops halfway inside a grid cell—and how *Atome*'s flux-weighted blending restores a smooth physical S-curve.],
  [Horizontal axis: `21-SCP` bank insertion (`0%` out to `100%` fully inserted) over a 10-active-layer axial stack. Vertical axis: reactivity worth $Delta rho$ in `pcm`, reaching $#sci(m7b-cusp-rows.last().at(4), sig: 5) thin "pcm"$ at `100%`.],
  [Look at the dashed red staircase: because each active layer spans `10%` of core height, naive snapping freezes reactivity completely inside every coarse layer (`0%..8%`, `10%..18%`, etc.), creating artificial cusping errors up to $#sci(m7b-cusp-max-art, sig: 4) thin "pcm"$! Solid blue (`AxialRodWeights` + `blend_partial_rod_macro_xs`) tracks the smooth physical worth continuously at every `2%` step while landing identically on every integer mesh node.],
)

= Subchannel Wire-Wrap Mixing & Hot-Assembly Zoom (`m8a_bench`)

*Big picture:* Up through Milestone `M7b`, thermal-hydraulics treated each fuel assembly as just one or two lumped sodium channels. In Milestone `M8a` (`m8a-bench`), *Atome* zooms inside the hottest `271`-pin `IC_MOX` assemblies (#m8a-summary.at(11) zoomed assemblies, #m8a-summary.at(13) explicit coolant subchannels and #m8a-summary.at(12) explicit radial `TDMA` pins) to resolve every triangular interior, flat wall, and $120 degree$ corner coolant channel wrapped by helical spacer wires.

== Limiting MOX Assembly `546`-Subchannel Outlet Temperature Map (`m8a_hot_sa_subchannels.svg`)

#schema-entry(
  "results_gpu/m8a_bench/m8a_hot_sa_subchannels.svg",
  img-height: 6.7cm,
  [Pin-by-pin `546`-subchannel outlet liquid-sodium temperature map across the hottest zoomed `IC_MOX` assembly (`#459`), pairing `486` interior, `54` edge, and `6` corner subchannels around `271` annular MOX pins.],
  [Where sodium runs hottest inside a single real hexagonal fuel wrapper instead of averaging all 271 pins into a single assembly-mean temperature.],
  [Each colored triangle or perimeter cell is an individual coolant subchannel between neighboring fuel rods (gray circles show pin positions). The color scale gives sodium outlet temperature $T_"Na,out"$ in Kelvin, peaking around #sci(m8a-summary.at(19), sig: 4) K ($approx #sci(float(m8a-summary.at(19)) - 273.15, sig: 3) degree "C"$).],
  [Because subchannels near the hexagonal duct walls and corners have different hydraulic diameters ($x_1, x_2, x_3$ flow split) and lower neutron-power tilt than the hotter side of the interior bundle, an unmixed model would create sharp temperature spikes. Helical wire-wrap cross-flow washes heat outward toward the cooler hexcan flats, lowering intra-bundle spread while lifting zoomed peak inner cladding from Tier 1's #sci(m8a-summary.at(17), sig: 4) K to the true pin-resolved #sci(m8a-summary.at(18), sig: 4) K (leaving #sci(m8a-summary.at(20), sig: 4) K sodium boiling margin).],
)

== Wire-Wrap Turbulent Mixing & Edge Swirl Attenuation (`m8a_mixing_comparison.svg`)

#schema-entry(
  "results_gpu/m8a_bench/m8a_mixing_comparison.svg",
  img-height: 6.5cm,
  [Axial evolution of intra-bundle outlet sodium spread $Delta T_"out" (z)$ across the `20%` power-tilted MOX verification assembly comparing unmixed isolated subchannels, turbulent mixing + sodium conduction, and full Cheng--Todreas mixing + edge swirl ($C_(1L)$).],
  [How much helical spacer wires actually flatten hot streaks as liquid sodium rises from the bottom of the core ($z = 0$) to the top outlet.],
  [Horizontal axis: axial height $z$ along the fuel column (`cm`). Vertical axis: temperature spread $Delta T_"out" (z) = T_"max" (z) - T_"min" (z)$ across the `546` subchannels (`K`). Higher curves mean stronger hot spots; lower curves mean better thermal homogenization.],
  [Without cross-flow mixing, a `20%` radial tilt balloons the outlet spread to #sci(m8a-summary.at(6), sig: 4) K! Turning on Cheng--Todreas wire-wrap sweeping ($epsilon_1^* = #sci(m8a-summary.at(3), sig: 3)$) and sodium thermal conduction drops the outlet spread to #sci(m8a-summary.at(7), sig: 4) K, and adding directional perimeter swirl ($C_(1L) = #sci(m8a-summary.at(4), sig: 3)$) tightens it further to #sci(m8a-summary.at(8), sig: 4) K while shifting perimeter sodium by #sci(m8a-summary.at(9), sig: 4) K.],
)

#if not m8b-pending [
  = Full-Core GPU `117,493`-Pin Tier 2b Thermal-Hydraulics (`m8b_bench`)

  *Big picture:* While `M8a` zooms into the hottest assemblies on CPU, Milestone `M8b` (`--features cuda`, displayed below from active GPU slot #raw(best-m8b-slot): #m8b-kv.at("gpu_name", default: "GPU") at tier #raw(m8b-kv.at("precision_tier", default: "standard"))) launches one GPU thread-block per fueled assembly and solves *all #m8b-kv.at("tier2b_th_pins") fuel & blanket pins* and *#m8b-kv.at("tier2b_th_subchannels") subchannels* simultaneously across the entire 919-assembly Superphénix core in #sci(m8b-kv.at("tier2b_th_wall_s", default: "0"), sig: 3) s.

  == Full-Core GPU `546`-Subchannel MOX Outlet Temperature Map (`m8b_gpu_subchannel_outlet.svg`)

  #schema-entry(
    "results_gpu/" + best-m8b-slot + "/m8b_gpu_subchannel_outlet.svg",
    img-height: 6.7cm,
    [Full-core Tier 2b GPU subchannel sodium outlet map (#m8b-kv.at("gpu_name", default: "GPU"), tier #raw(m8b-kv.at("precision_tier", default: "standard")), #raw(m8b-kv.at("th_nz", default: "0") + "L") axial planes) generated from all #m8b-kv.at("tier2b_th_pins") explicit pins and #m8b-kv.at("tier2b_th_subchannels") subchannels.],
    [The exact same `546`-subchannel pin-by-pin outlet sodium picture as `M8a`, now computed across *every* `MOX` and `RB` assembly in the whole 919-SA core on the GPU and verified against the CPU oracle.],
    [Each hexagonal/triangular coolant channel inside the peak MOX bundle is shaded by outlet sodium temperature $T_"Na,out"$ (`K`), reaching a full-core Tier 2b peak of #sci(m8b-kv.at("tier2b_t_na_out_max_k", default: "0"), sig: 4) K with global GPU enthalpy conservation error #sci(m8b-kv.at("tier2b_energy_bal_err", default: "0"), sig: 3).],
    [Look closely at the radial temperature gradient across the cladding-limiting tilted MOX assembly (`SA #327`, `(q=-4, r=2)`): driven by real `SP3` neighbor-gradient pin tilts (`C_3`-consistent) toward the hotter interior flats, GPU `subchannel_axial_march_block_f64` preserves the exact Cheng--Todreas cross-flow, swirl advection, and CPU-oracle temperatures (within $10^(-10) thin "K"$) across all 583 fueled assemblies at once while keeping total VRAM at #sci(m8b-kv.at("peak_vram_mib", default: "0"), sig: 4) MiB ($< 6 thin "GiB"$).],
  )

  == Limiting Fuel Pin Axial Profile Across Fuel, Cladding & Adjacent Sodium (`m8b_gpu_hot_pin_axial.svg`)

  #schema-entry(
    "results_gpu/" + best-m8b-slot + "/m8b_gpu_hot_pin_axial.svg",
    img-height: 6.5cm,
    [Axial temperature trajectories from inlet ($z = 0$) to top ($z = 200 thin "cm"$) on the cladding-limiting fuel pin solved by the GPU radial `TDMA` kernel (#raw(m8b-kv.at("th_nz", default: "0") + "L"), #raw(m8b-kv.at("th_pin_shells", default: "N/A")) fuel+clad shells).],
    [Walking up the cladding-limiting fuel rod (`SA #327`, `(q=-4, r=2)`) from bottom to top while tracking five nested thermal curves at every elevation: peak centerline fuel ($T_"f,max"$), volume-averaged fuel ($T_"f,avg"$), inner steel cladding ($T_"ci"$), outer cladding ($T_"co"$), and the adjacent sodium subchannel ($T_"Na,adj"$).],
    [Horizontal axis: axial height $z$ (`cm`) spanning lower axial plenum/blanket, active MOX core, and upper blanket/plenum. Vertical axis: temperature (`K`). Notice the strict thermodynamic ordering from top curve to bottom curve: $T_"f,max" > T_"f,avg" > T_"ci" > T_"co" > T_"Na,adj"$ at every elevation where power is generated.],
    [Fuel centerline temperature tracks the cosine-shaped axial power profile—peaking near midplane at #sci(m8b-kv.at("tier2b_t_fuel_max_k", default: "0"), sig: 4) K—whereas coolant and cladding temperatures peak near the upper core exit (#sci(m8b-kv.at("tier2b_t_clad_in_max_k", default: "0"), sig: 4) K inner clad, #sci(m8b-kv.at("tier2b_t_na_out_max_k", default: "0"), sig: 4) K adjacent sodium) because sodium accumulates heat all the way up the channel before cooling off inside the upper axial blanket.],
  )
]
