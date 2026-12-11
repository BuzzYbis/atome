#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [GPU Acceleration & Tier 2 #linebreak() Verification Report],
  subtitle: [Milestones M8a--M8b · M2 CPU Reference vs. Colab L4 (`sm_89`), A100 (`sm_80`), G4 (`sm_120`) & H100 (`sm_90`)],
  doc-id: "ATOME-REPORT-01-GPU",
  short-title: "GPU & Tier 2 Verification Report",
  version: "v1.0",
  metadata-line: [ATOME-REPORT-01-GPU (v1.0) · Live CPU Oracle & CUDA M8b Telemetry (`make report-gpu`)],
  authors: ("BuzzY_",),
  abstract: [
    This companion verification report isolates the Milestone `M8a` Tier 2a CPU subchannel reference (`SubchannelThModel`, `546`-subchannel / `271`-pin `MOX` wire-wrap mixing + `7`-SA hot-assembly zoom) alongside the isolated Milestone `M8b` `--features cuda` (`cudarc >= 0.19.10`) multi-architecture GPU scorecard comparing *Google Colab L4* (NVIDIA L4 Ada Lovelace, `sm_89`, `24 GB GDDR6`, ECC), *Google Colab A100* (NVIDIA A100-SXM4 Ampere, `sm_80`, `40/80 GB HBM2e`, `1.55-2.0 TB/s`, native 1:2 FP64, ECC), *Google Colab G4* (NVIDIA RTX PRO 6000 Blackwell, `sm_120`, `96 GB GDDR7`, ECC, 1:64 throttled FP64 bypassed via narrowed `f32` within-group preconditioning), and *Google Colab H100* (NVIDIA H100 SXM5, `sm_90`, `80 GB HBM3`, `3.35 TB/s`, native 1:2 FP64) against the Apple M2 CPU reference baseline from `ATOME-REPORT-01` (`main_results.pdf`). Every GPU slot auto-updates directly from `docs/results_gpu/{l4,a100,g4,h100}/{m8b_summary,m8b_oracle_parity,run_meta}.csv` while pending slots degrade gracefully before execution.
  ],
  nomenclature: none,
  compact-layout: true,
  list-of-figures: true,
)

#let m7a-spx-meta = csv("results/m7a_scorecard/spx_startup/run_meta.csv").at(1)
#let m7b-meta = csv("results/m7b_validation/run_meta.csv").at(1)
#let m8a-meta = csv("results_gpu/m8a_bench/run_meta.csv").at(1)
#let l4-meta = csv("results_gpu/l4/run_meta.csv").at(1)
#let a100-meta = csv("results_gpu/a100/run_meta.csv").at(1)
#let g4-meta = csv("results_gpu/g4/run_meta.csv").at(1)
#let h100-meta = csv("results_gpu/h100/run_meta.csv").at(1)

#let m8a-summary = csv("results_gpu/m8a_bench/m8a_summary.csv").at(1)
#let m8a-zoom-rows = csv("results_gpu/m8a_bench/m8a_zoom_assemblies.csv")

#let l4-parity-rows = csv("results_gpu/l4/m8b_oracle_parity.csv")
#let a100-parity-rows = csv("results_gpu/a100/m8b_oracle_parity.csv")
#let g4-parity-rows = csv("results_gpu/g4/m8b_oracle_parity.csv")
#let h100-parity-rows = csv("results_gpu/h100/m8b_oracle_parity.csv")

#let kv-map(rows) = {
  let d = (:)
  for i in range(1, rows.len()) {
    let r = rows.at(i)
    d.insert(r.at(0), r.at(1))
  }
  d
}

#let l4-kv = kv-map(csv("results_gpu/l4/m8b_summary.csv"))
#let a100-kv = kv-map(csv("results_gpu/a100/m8b_summary.csv"))
#let g4-kv = kv-map(csv("results_gpu/g4/m8b_summary.csv"))
#let h100-kv = kv-map(csv("results_gpu/h100/m8b_summary.csv"))

#let l4-prec = kv-map(csv("results_gpu/l4/precision_config.csv"))
#let a100-prec = kv-map(csv("results_gpu/a100/precision_config.csv"))
#let g4-prec = kv-map(csv("results_gpu/g4/precision_config.csv"))
#let h100-prec = kv-map(csv("results_gpu/h100/precision_config.csv"))

#let l4-suite = csv("results_gpu/l4/m0_m8_suite.csv")
#let a100-suite = csv("results_gpu/a100/m0_m8_suite.csv")
#let g4-suite = csv("results_gpu/g4/m0_m8_suite.csv")
#let h100-suite = csv("results_gpu/h100/m0_m8_suite.csv")

#let has-full-suite(suite-rows) = {
  let ok = false
  for i in range(1, suite-rows.len()) {
    if suite-rows.at(i).at(2) == "OK" {
      ok = true
    }
  }
  ok
}

#let find-suite-row(suite-rows, stage-name) = {
  let found = none
  for i in range(1, suite-rows.len()) {
    let r = suite-rows.at(i)
    if r.at(0) == stage-name and r.at(2) == "OK" {
      found = r
    }
  }
  found
}

#let is-meta-pending(m) = m.at(0).starts-with("PENDING_")
#let is-kv-pending(kv) = kv.at("gpu_name", default: "PENDING_").starts-with("PENDING_")

#let sci-or-pending(val, pending, sig: 4) = {
  if pending or val == "N/A" or val == "PENDING" {
    [_Pending_]
  } else {
    sci(val, sig: sig)
  }
}

#let num-or-pending(val, pending) = {
  if pending or val == "N/A" or val == "PENDING" {
    [_Pending_]
  } else {
    [#val]
  }
}

#let hw-strip(m) = block(
  width: 100%,
  inset: (x: 9pt, y: 6pt),
  radius: 3pt,
  fill: luma(248),
  stroke: (left: 2.5pt + luma(90), rest: 0.5pt + luma(210)),
  text(size: 8.4pt)[
    #if is-meta-pending(m) [
      *Execution Hardware (`run_meta.csv`):* #raw(m.at(0)) — #m.at(1) · *Target GPU:* #m.at(5) (#m.at(9)) · *Status:* _Awaiting Colab execution (`make report-gpu`)_
    ] else [
      *Execution Hardware (`run_meta.csv`):* #m.at(1) · *CPU:* #m.at(2) (#m.at(3) threads, #sci(m.at(4), sig: 3) GiB) · *GPU:* #m.at(5) · *Backend:* #m.at(6) (#m.at(7)) · *Solver Wall Time:* #sci(m.at(8), sig: 3) ms
      #if m.len() >= 18 and m.at(9) != "N/A" [
        #linebreak()
        *GPU Telemetry (`M8b`):* Arch #m.at(9) · Driver #m.at(10) / CUDA #m.at(11) · ECC #m.at(12) · Peak VRAM #sci(m.at(13), sig: 3) MiB · GDDR/HBM BW #sci(m.at(14), sig: 3) GB/s · Energy #if m.at(15) == "N/A" [N/A] else [#sci(m.at(15), sig: 3) J] · Oracle $Delta k$ #if m.at(16) == "N/A" [N/A] else [#sci(m.at(16), sig: 3) pcm]
      ]
    ]
  ],
)

= Hardware Provenance & Multi-GPU Scorecard

Milestone `M8b` compiles identical self-contained CUDA C++17 NVRTC kernels (`sp3_bsr_kernels.cu`, `cram16_batched.cu`, `subchannel_th.cu`) dynamically to `compute_{major}{minor}` (`sm_89` on Colab L4 Ada, `sm_80` on Colab A100 Ampere, `sm_120` on Colab G4 Blackwell, `sm_90` on Colab H100 Hopper) behind `--no-default-features --features cuda`, ensuring strict feature isolation from the verified pure-Rust CPU baseline. Continuous observables are formatted in normalized scientific notation with coherent significant figures while discrete counts (threads, cells, pins, zones) and pass/fail flags remain exact integers or text.

#figure(
  block[
    #set text(size: 7.9pt)
    #set table(inset: (x: 4.0pt, y: 4.0pt))
    #table(
      columns: (0.95fr, 0.98fr, 0.95fr, 0.70fr, 1.05fr, 1.12fr, 0.78fr),
      align: (left, left, left, right, left, left, right),
      table.header(
        [*Run Slot*], [*Platform*], [*CPU (Threads)*], [*RAM (GiB)*], [*GPU (Arch)*], [*Backend*], [*Wall (ms)*],
      ),
      ..for (label, m) in (
        ("M7a CPU SPX", m7a-spx-meta),
        ("M7b CPU NEM", m7b-meta),
        ("M8a CPU Tier 2a", m8a-meta),
        ("M8b Colab L4", l4-meta),
        ("M8b Colab A100", a100-meta),
        ("M8b Colab G4", g4-meta),
        ("M8b Colab H100", h100-meta),
      ) {
        let pend = is-meta-pending(m)
        let arch-txt = if m.len() > 9 and m.at(9) != "N/A" { " (" + m.at(9) + ")" } else { "" }
        (
          [#label],
          [#m.at(1)],
          if pend { [_Pending_] } else { [#m.at(2) (#m.at(3))] },
          sci-or-pending(m.at(4), pend, sig: 3),
          [#m.at(5)#arch-txt],
          [#m.at(6) (#m.at(7))],
          sci-or-pending(m.at(8), pend, sig: 3),
        )
      },
    )
  ],
  caption: [Cross-architecture hardware provenance comparing M2 CPU baselines (`docs/results/` and `docs/results_gpu/m8a_bench/run_meta.csv`) against Colab L4 (`sm_89`), A100 (`sm_80`), G4 Blackwell (`sm_120`), and H100 Hopper (`sm_90`) `M8b` runs.],
) <tab:gpu-hw-provenance>

#v(4pt)
#hw-strip(l4-meta)
#v(4pt)
#hw-strip(a100-meta)
#v(4pt)
#hw-strip(g4-meta)
#v(4pt)
#hw-strip(h100-meta)

= 4-Suite CPU-Oracle Parity Gates (L4, A100, G4 & H100)

Before any full-core `JEFF-3.3` claim is accepted on GPU, `make cuda-verify-oracle` and `make report-gpu` verify all four mathematical parity suites against SHA-256-sealed FP64 CPU fixtures (`export/cpu_oracle/`): Suite 1 (`1G`/`33G` `Tri(1)` `2x2` BSR `SpMV` + narrowed `f32` diagonal preconditioner), Suite 2 (`919`-SA Superphénix `Conf1` forward #keff & discrete adjoint #keffAdj plus `117,493`-pin reconstruction), Suite 3 (`64`-zone `CRAM-16` `IPF` depletion), and Suite 4 (`M8a` `546`-subchannel / `271`-pin MOX bundle).

#figure(
  block[
    #set text(size: 7.3pt)
    #set table(inset: (x: 3.2pt, y: 3.4pt))
    #table(
      columns: (0.78fr, 1.15fr, 0.78fr, 0.78fr, 0.78fr, 0.78fr, 0.75fr),
      align: (left, left, right, right, right, right, left),
      table.header(
        [*Suite*], [*Observable*], [*L4 (`sm_89`)*], [*A100 (`sm_80`)*], [*G4 (`sm_120`)*], [*H100 (`sm_90`)*], [*Gate*],
      ),
      ..for i in range(1, l4-parity-rows.len()) {
        let l = l4-parity-rows.at(i)
        let a = a100-parity-rows.at(i)
        let g = g4-parity-rows.at(i)
        let h = h100-parity-rows.at(i)
        let l-pend = l.at(4) == "PENDING" or l.at(2) == "N/A"
        let a-pend = a.at(4) == "PENDING" or a.at(2) == "N/A"
        let g-pend = g.at(4) == "PENDING" or g.at(2) == "N/A"
        let h-pend = h.at(4) == "PENDING" or h.at(2) == "N/A"
        (
          [#raw(l.at(0))],
          [#raw(l.at(1))],
          if l-pend { [_Pending_] } else { [#sci(l.at(2), sig: 3) (#l.at(4))] },
          if a-pend { [_Pending_] } else { [#sci(a.at(2), sig: 3) (#a.at(4))] },
          if g-pend { [_Pending_] } else { [#sci(g.at(2), sig: 3) (#g.at(4))] },
          if h-pend { [_Pending_] } else { [#sci(h.at(2), sig: 3) (#h.at(4))] },
          [#raw(l.at(3))],
        )
      },
    )
  ],
  caption: [Side-by-side 4-suite CPU-oracle parity gates across Colab L4 (`sm_89`), A100 (`sm_80`), G4 Blackwell (`sm_120`), and H100 Hopper (`sm_90`) read from `docs/results_gpu/{l4,a100,g4,h100}/m8b_oracle_parity.csv`.],
) <tab:gpu-oracle-parity>

= M8a Tier 2a CPU Reference (`SubchannelThModel`, 546-Subchannel Mixing & 7-SA Zoom)

#hw-strip(m8a-meta)

The pure-Rust flat-`SoA` + signed `i32` CSR subchannel solver (`atome-th::subchannel`) solves `546` coupled interior/edge/corner subchannels (`486` + `54` + `6`) per `271`-pin MOX bundle and `186` subchannels (`150` + `30` + `6`) per `91`-pin radial blanket bundle. Across the standalone `20%` tilted MOX verification bundle, Cheng--Todreas turbulent wire-wrap mixing ($x_1, x_2, x_3$ flow split, $epsilon_1^*$, edge swirl $C_(1L)$, conduction shape factor $kappa_s$) cuts intra-bundle outlet $Delta T_"out"$ from #sci(m8a-summary.at(6), sig: 4) K (unmixed) down to #sci(m8a-summary.at(7), sig: 4) K (mix + conduction) and #sci(m8a-summary.at(8), sig: 4) K (full mix + conduction + edge swirl), while shifting peripheral outlet sodium by #sci(m8a-summary.at(9), sig: 4) K. Coupling top `7` limiting MOX assemblies (`3,822` subchannels, `2,838` total explicit radial `TDMA` pins) atop the 919-SA Tier 1 core completes in #sci(m8a-summary.at(21), sig: 3) s on Apple M2 with maximum enthalpy balance error #sci(m8a-summary.at(14), sig: 3) ($< 1.0 times 10^(-12)$).

#figure(
  block[
    #set text(size: 8.1pt)
    #set table(inset: (x: 4.5pt, y: 3.6pt))
    #table(
      columns: (0.45fr, 0.72fr, 0.80fr, 0.90fr, 0.95fr, 0.95fr, 0.90fr, 0.90fr, 0.90fr),
      align: (right, left, right, right, right, right, right, right, right),
      table.header(
        [*Rank*], [*SA `(q,r)`*], [*Power (MW)*], [*Tier 1 $T_"f,max"$ (K)*], [*Tier 2a $T_"f,max"$ (K)*], [*Tier 1 $T_"ci,max"$ (K)*], [*Tier 2a $T_"ci,max"$ (K)*], [*Out Max $T_"Na"$ (K)*], [*$Delta T_"out"$ (K)*],
      ),
      ..for i in range(1, m8a-zoom-rows.len()) {
        let r = m8a-zoom-rows.at(i)
        (
          [#r.at(0)],
          [#r.at(4) (#r.at(2),#r.at(3))],
          [#sci(r.at(5), sig: 4)],
          [#sci(r.at(8), sig: 4)],
          [#sci(r.at(9), sig: 4)],
          [#sci(r.at(10), sig: 4)],
          [#sci(r.at(11), sig: 4)],
          [#sci(r.at(13), sig: 4)],
          [#sci(r.at(14), sig: 4)],
        )
      },
    )
  ],
  caption: [Top 7 limiting `IC_MOX` assemblies zoomed from Tier 1 single-channel pins to `546`-subchannel / `271`-pin Tier 2a resolution in `make m8a-bench` (`docs/results_gpu/m8a_bench/m8a_zoom_assemblies.csv`).],
) <tab:m8a-zoom-cpu>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results_gpu/m8a_bench/m8a_hot_sa_subchannels.svg", width: 100%),
    image("results_gpu/m8a_bench/m8a_mixing_comparison.svg", width: 100%),
  ),
  caption: [Limiting MOX assembly (`#459`) `546`-subchannel outlet sodium temperature map (left) and axial Cheng--Todreas wire-wrap attenuation of intra-bundle $Delta T_"out"(z)$ across mixing/swirl toggles (right).],
) <fig:m8a-subchannel>

= M8b Full-Core GPU Benchmark: L4 (`sm_89`) vs. A100 (`sm_80`) vs. G4 (`sm_120`) vs. H100 (`sm_90`)

Executing `make report-gpu GPU_SLOT=a100 FULL_117K=1` (and identically for `l4` / `g4` / `h100`) populates @tab:m8b-gpu-compare and renders the live GPU Tier 2b subchannel and axial pin temperature figures directly from CUDA device outputs (`m8b_summary.csv`), comparing `SP3` (`< 6 GiB` single-group reusable BSR + `f32` preconditioning + `117,493`-pin reconstruction), chunked `2,048`-zone batched `CRAM-16`, and Tier 2b GPU full-core wire-wrapped subchannel + radial pin `TDMA` (`1` block/SA fluid march + `1` thread/pin `TDMA`).

#figure(
  block[
    #set text(size: 7.4pt)
    #set table(inset: (x: 3.4pt, y: 3.4pt))
    #table(
      columns: (1.40fr, 0.78fr, 0.78fr, 0.78fr, 0.78fr),
      align: (left, right, right, right, right),
      table.header(
        [*Observable (`m8b_summary.csv`)*], [*L4 (`sm_89`)*], [*A100 (`sm_80`)*], [*G4 (`sm_120`)*], [*H100 (`sm_90`)*],
      ),
      ..{
        let lp = is-kv-pending(l4-kv)
        let ap = is-kv-pending(a100-kv)
        let gp = is-kv-pending(g4-kv)
        let hp = is-kv-pending(h100-kv)
        (
          [Nuclear data library ID],
          num-or-pending(l4-kv.at("library_id", default: "N/A"), lp),
          num-or-pending(a100-kv.at("library_id", default: "N/A"), ap),
          num-or-pending(g4-kv.at("library_id", default: "N/A"), gp),
          num-or-pending(h100-kv.at("library_id", default: "N/A"), hp),
          [Energy groups $G$ / 3D cells],
          if lp { [_Pending_] } else { [#l4-kv.at("n_groups") / #l4-kv.at("n_cells_3d")] },
          if ap { [_Pending_] } else { [#a100-kv.at("n_groups") / #a100-kv.at("n_cells_3d")] },
          if gp { [_Pending_] } else { [#g4-kv.at("n_groups") / #g4-kv.at("n_cells_3d")] },
          if hp { [_Pending_] } else { [#h100-kv.at("n_groups") / #h100-kv.at("n_cells_3d")] },
          [Forward criticality #keff (`Conf1`)],
          sci-or-pending(l4-kv.at("keff_fwd", default: "N/A"), lp, sig: 7),
          sci-or-pending(a100-kv.at("keff_fwd", default: "N/A"), ap, sig: 7),
          sci-or-pending(g4-kv.at("keff_fwd", default: "N/A"), gp, sig: 7),
          sci-or-pending(h100-kv.at("keff_fwd", default: "N/A"), hp, sig: 7),
          [Discrete adjoint #keffAdj (`Conf1`)],
          sci-or-pending(l4-kv.at("keff_adj", default: "N/A"), lp, sig: 7),
          sci-or-pending(a100-kv.at("keff_adj", default: "N/A"), ap, sig: 7),
          sci-or-pending(g4-kv.at("keff_adj", default: "N/A"), gp, sig: 7),
          sci-or-pending(h100-kv.at("keff_adj", default: "N/A"), hp, sig: 7),
          [Adjoint mismatch $abs(#keffAdj - #keff)$ (pcm)],
          sci-or-pending(l4-kv.at("adj_mismatch_pcm", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("adj_mismatch_pcm", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("adj_mismatch_pcm", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("adj_mismatch_pcm", default: "N/A"), hp, sig: 3),
          [Reconstructed core pins (`SP3`)],
          num-or-pending(l4-kv.at("reconstructed_pins", default: "N/A"), lp),
          num-or-pending(a100-kv.at("reconstructed_pins", default: "N/A"), ap),
          num-or-pending(g4-kv.at("reconstructed_pins", default: "N/A"), gp),
          num-or-pending(h100-kv.at("reconstructed_pins", default: "N/A"), hp),
          [Tier 2b 33G scale (cells / unknowns)],
          if lp or l4-kv.at("spx33g_cells", default: "N/A") == "N/A" { [_Pending_] } else { [#l4-kv.at("spx33g_cells") / #l4-kv.at("spx33g_unknowns")] },
          if ap or a100-kv.at("spx33g_cells", default: "N/A") == "N/A" { [_Pending_] } else { [#a100-kv.at("spx33g_cells") / #a100-kv.at("spx33g_unknowns")] },
          if gp or g4-kv.at("spx33g_cells", default: "N/A") == "N/A" { [_Pending_] } else { [#g4-kv.at("spx33g_cells") / #g4-kv.at("spx33g_unknowns")] },
          if hp or h100-kv.at("spx33g_cells", default: "N/A") == "N/A" { [_Pending_] } else { [#h100-kv.at("spx33g_cells") / #h100-kv.at("spx33g_unknowns")] },
          [Tier 2b 33G `SP3` `CMFD` time / BW (s / GB/s)],
          if lp or l4-kv.at("spx33g_wall_s", default: "N/A") == "N/A" { [_Pending_] } else { [#sci(l4-kv.at("spx33g_wall_s"), sig: 3) / #sci(l4-kv.at("spx33g_bw_gbps"), sig: 3)] },
          if ap or a100-kv.at("spx33g_wall_s", default: "N/A") == "N/A" { [_Pending_] } else { [#sci(a100-kv.at("spx33g_wall_s"), sig: 3) / #sci(a100-kv.at("spx33g_bw_gbps"), sig: 3)] },
          if gp or g4-kv.at("spx33g_wall_s", default: "N/A") == "N/A" { [_Pending_] } else { [#sci(g4-kv.at("spx33g_wall_s"), sig: 3) / #sci(g4-kv.at("spx33g_bw_gbps"), sig: 3)] },
          if hp or h100-kv.at("spx33g_wall_s", default: "N/A") == "N/A" { [_Pending_] } else { [#sci(h100-kv.at("spx33g_wall_s"), sig: 3) / #sci(h100-kv.at("spx33g_bw_gbps"), sig: 3)] },
          [Batched `CRAM-16` zones / chunks],
          if lp { [_Pending_] } else { [#l4-kv.at("cram_zones") / #l4-kv.at("cram_chunks")] },
          if ap { [_Pending_] } else { [#a100-kv.at("cram_zones") / #a100-kv.at("cram_chunks")] },
          if gp { [_Pending_] } else { [#g4-kv.at("cram_zones") / #g4-kv.at("cram_chunks")] },
          if hp { [_Pending_] } else { [#h100-kv.at("cram_zones") / #h100-kv.at("cram_chunks")] },
          [`CRAM-16` max atom conservation error],
          sci-or-pending(l4-kv.at("cram_atom_err", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("cram_atom_err", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("cram_atom_err", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("cram_atom_err", default: "N/A"), hp, sig: 3),
          [Tier 2b TH pins / subchannels solved],
          if lp { [_Pending_] } else { [#l4-kv.at("tier2b_th_pins") / #l4-kv.at("tier2b_th_subchannels")] },
          if ap { [_Pending_] } else { [#a100-kv.at("tier2b_th_pins") / #a100-kv.at("tier2b_th_subchannels")] },
          if gp { [_Pending_] } else { [#g4-kv.at("tier2b_th_pins") / #g4-kv.at("tier2b_th_subchannels")] },
          if hp { [_Pending_] } else { [#h100-kv.at("tier2b_th_pins") / #h100-kv.at("tier2b_th_subchannels")] },
          [Tier 2b peak fuel / inner-clad temp (K)],
          if lp { [_Pending_] } else { [#sci(l4-kv.at("tier2b_t_fuel_max_k"), sig: 4) / #sci(l4-kv.at("tier2b_t_clad_in_max_k"), sig: 4)] },
          if ap { [_Pending_] } else { [#sci(a100-kv.at("tier2b_t_fuel_max_k"), sig: 4) / #sci(a100-kv.at("tier2b_t_clad_in_max_k"), sig: 4)] },
          if gp { [_Pending_] } else { [#sci(g4-kv.at("tier2b_t_fuel_max_k"), sig: 4) / #sci(g4-kv.at("tier2b_t_clad_in_max_k"), sig: 4)] },
          if hp { [_Pending_] } else { [#sci(h100-kv.at("tier2b_t_fuel_max_k"), sig: 4) / #sci(h100-kv.at("tier2b_t_clad_in_max_k"), sig: 4)] },
          [Tier 2b peak outlet sodium temp (K)],
          sci-or-pending(l4-kv.at("tier2b_t_na_out_max_k", default: "N/A"), lp, sig: 4),
          sci-or-pending(a100-kv.at("tier2b_t_na_out_max_k", default: "N/A"), ap, sig: 4),
          sci-or-pending(g4-kv.at("tier2b_t_na_out_max_k", default: "N/A"), gp, sig: 4),
          sci-or-pending(h100-kv.at("tier2b_t_na_out_max_k", default: "N/A"), hp, sig: 4),
          [Tier 2b TH enthalpy balance rel. err.],
          sci-or-pending(l4-kv.at("tier2b_energy_bal_err", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("tier2b_energy_bal_err", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("tier2b_energy_bal_err", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("tier2b_energy_bal_err", default: "N/A"), hp, sig: 3),
          [`SP3` + pin-recon stage time (s)],
          sci-or-pending(l4-kv.at("sp3_wall_s", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("sp3_wall_s", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("sp3_wall_s", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("sp3_wall_s", default: "N/A"), hp, sig: 3),
          [Batched `CRAM-16` stage time (s)],
          sci-or-pending(l4-kv.at("cram_wall_s", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("cram_wall_s", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("cram_wall_s", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("cram_wall_s", default: "N/A"), hp, sig: 3),
          [Tier 2b subchannel + pin `TDMA` time (s)],
          sci-or-pending(l4-kv.at("tier2b_th_wall_s", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("tier2b_th_wall_s", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("tier2b_th_wall_s", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("tier2b_th_wall_s", default: "N/A"), hp, sig: 3),
          [Pure GPU solver wall time (s)],
          sci-or-pending(l4-kv.at("solver_wall_s", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("solver_wall_s", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("solver_wall_s", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("solver_wall_s", default: "N/A"), hp, sig: 3),
          [Oracle / CPU setup / NVRTC init (s)],
          if lp or l4-kv.at("oracle_wall_s", default: "N/A") == "N/A" { [_Pending_] } else { [#sci(l4-kv.at("oracle_wall_s"), sig: 2) / #sci(l4-kv.at("host_setup_s"), sig: 2) / #sci(l4-kv.at("nvrtc_init_s"), sig: 2)] },
          if ap or a100-kv.at("oracle_wall_s", default: "N/A") == "N/A" { [_Pending_] } else { [#sci(a100-kv.at("oracle_wall_s"), sig: 2) / #sci(a100-kv.at("host_setup_s"), sig: 2) / #sci(a100-kv.at("nvrtc_init_s"), sig: 2)] },
          if gp or g4-kv.at("oracle_wall_s", default: "N/A") == "N/A" { [_Pending_] } else { [#sci(g4-kv.at("oracle_wall_s"), sig: 2) / #sci(g4-kv.at("host_setup_s"), sig: 2) / #sci(g4-kv.at("nvrtc_init_s"), sig: 2)] },
          if hp or h100-kv.at("oracle_wall_s", default: "N/A") == "N/A" { [_Pending_] } else { [#sci(h100-kv.at("oracle_wall_s"), sig: 2) / #sci(h100-kv.at("host_setup_s"), sig: 2) / #sci(h100-kv.at("nvrtc_init_s"), sig: 2)] },
          [Total end-to-end GPU suite wall time (s)],
          sci-or-pending(l4-kv.at("wall_time_s", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("wall_time_s", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("wall_time_s", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("wall_time_s", default: "N/A"), hp, sig: 3),
          [Peak resident VRAM (MiB, gate $< 6144$)],
          sci-or-pending(l4-kv.at("peak_vram_mib", default: "N/A"), lp, sig: 4),
          sci-or-pending(a100-kv.at("peak_vram_mib", default: "N/A"), ap, sig: 4),
          sci-or-pending(g4-kv.at("peak_vram_mib", default: "N/A"), gp, sig: 4),
          sci-or-pending(h100-kv.at("peak_vram_mib", default: "N/A"), hp, sig: 4),
          [Effective memory throughput (GB/s)],
          sci-or-pending(l4-kv.at("gddr_bw_gbps", default: "N/A"), lp, sig: 4),
          sci-or-pending(a100-kv.at("gddr_bw_gbps", default: "N/A"), ap, sig: 4),
          sci-or-pending(g4-kv.at("gddr_bw_gbps", default: "N/A"), gp, sig: 4),
          sci-or-pending(h100-kv.at("gddr_bw_gbps", default: "N/A"), hp, sig: 4),
        )
      },
    )
  ],
  caption: [Full-core `M8b` GPU benchmark comparison across Google Colab L4 (`sm_89`), A100 (`sm_80`), G4 Blackwell (`sm_120`), and H100 Hopper (`sm_90`) populated from `docs/results_gpu/{l4,a100,g4,h100}/m8b_summary.csv`.],
) <tab:m8b-gpu-compare>

#for (slot, label, kv) in (
  ("l4", "Colab L4 (sm_89)", l4-kv),
  ("a100", "Colab A100 Ampere (sm_80)", a100-kv),
  ("g4", "Colab G4 Blackwell (sm_120)", g4-kv),
  ("h100", "Colab H100 Hopper (sm_90)", h100-kv),
) {
  if not is-kv-pending(kv) [
    #figure(
      kind: image,
      grid(
        columns: (1fr, 1fr),
        gutter: 6pt,
        image("results_gpu/" + slot + "/m8b_gpu_subchannel_outlet.svg", width: 100%),
        image("results_gpu/" + slot + "/m8b_gpu_hot_pin_axial.svg", width: 100%),
      ),
      caption: [Live Tier 2b GPU results on #label: `546`-subchannel MOX outlet sodium temperature map (left) and hot MOX pin axial thermal profile from GPU `TDMA` (`subchannel_pin_tdma_f64`) across #kv.at("tier2b_th_pins") explicit pins (right).],
    )
  ]
}

= Full M0--M8b CPU vs. GPU Precision & Performance Suite

Executing `make report-assets-gpu GPU_SLOT=<l4|a100|g4|h100> GPU_PRECISION=ultra` (or `make report-gpu`) runs the entire M0--M8b software stack sequentially atop one shared CUDA session, dramatically increasing mesh resolution, shell counts, time steps, and criticality tolerances relative to the CPU `Standard` baseline while logging hardware telemetry and `precision_config.csv` into `docs/results_gpu/<slot>/`.

#let cpu-prec-cell(key) = {
  if key == "tier" { [`standard`] }
  else if key == "k_tol" { sci("1.0e-12", sig: 2) }
  else if key == "flux_tol" { sci("1.0e-11", sig: 2) }
  else if key == "m2_viz_hexz" { [`Tri(8)x120`] }
  else if key == "m2_viz_rz" { [`80x160`] }
  else if key == "m3_eigen_hexz" { [`Tri(8)x120`] }
  else if key == "m4_deplete" { [`100x100x120_LEQI`] }
  else if key == "m5_th_rz" { [`(10+5+5)x400_(80+24)`] }
  else if key == "m6_transient" { [`8x20_2400`] }
  else if key == "m7a_spx" { [`Tri(1)x40_sc=11`] }
  else if key == "m7a_oecd" { [`60x60x48`] }
  else if key == "m7b_nem" { [`Tri(3) 18L/60L 2%`] }
  else if key == "m8a_subchannel" { [`nhot=7 nz=16 (20+8)`] }
  else { [`Hex1x18 cram=2048`] }
}

#let prec-val(pkv, key) = {
  let v = pkv.at(key, default: "PENDING")
  if v == "PENDING" or v == "N/A" {
    [_Pending_]
  } else if key == "k_tol" or key == "flux_tol" {
    sci(v, sig: 2)
  } else {
    raw(v)
  }
}

#figure(
  block[
    #set text(size: 6.3pt)
    #set table(inset: (x: 2.5pt, y: 2.8pt))
    #table(
      columns: (0.94fr, 1.02fr, 1.12fr, 0.72fr, 0.72fr, 0.72fr),
      align: (left, left, left, left, left, left),
      table.header(
        [*Precision Parameter*], [*CPU (`Standard`)*], [*L4 (`sm_89`)*], [*A100 (`sm_80`)*], [*G4 (`sm_120`)*], [*H100 (`sm_90`)*],
      ),
      ..for (label, key) in (
        ([Preset tier], "tier"),
        ([Criticality tol. $k_"tol"$], "k_tol"),
        ([Flux tol. $phi_"tol"$], "flux_tol"),
        ([M2 Hex-Z mesh], "m2_viz_hexz"),
        ([M2 RZ grid], "m2_viz_rz"),
        ([M3 Eigen 7-hex mesh], "m3_eigen_hexz"),
        ([M4 Burnup RZ x steps], "m4_deplete"),
        ([M5 TH channels x shells], "m5_th_rz"),
        ([M6 Transient mesh x BDF-2], "m6_transient"),
        ([M7a SPX grid & S-curve], "m7a_spx"),
        ([M7a OECD RZ x steps], "m7a_oecd"),
        ([M7b NEM / CMFD oracle], "m7b_nem"),
        ([M8a Subchannel zoom], "m8a_subchannel"),
        ([M8b GPU mesh / CRAM / TH], "m8b_gpu"),
      ) {
        (
          label,
          cpu-prec-cell(key),
          prec-val(l4-prec, key),
          prec-val(a100-prec, key),
          prec-val(g4-prec, key),
          prec-val(h100-prec, key),
        )
      },
    )
  ],
  caption: [CPU `Standard` preset vs. GPU parameterized precision configurations read from `docs/results_gpu/{l4,a100,g4,h100}/precision_config.csv`.],
) <tab:gpu-precision-config>

#let cpu-viz-meta = csv("results/viz_demo/run_meta.csv").at(1)
#let cpu-eig-meta = csv("results/eigen_demo/run_meta.csv").at(1)
#let cpu-dep-meta = csv("results/deplete_demo/run_meta.csv").at(1)
#let cpu-th-meta = csv("results/th_demo/run_meta.csv").at(1)
#let cpu-tr-meta = csv("results/transient_demo/run_meta.csv").at(1)
#let cpu-kgh-meta = csv("results/kgh_bench/run_meta.csv").at(1)
#let cpu-m7a-meta = csv("results/m7a_scorecard/run_meta.csv").at(1)

#let cpu-stage-s(meta) = str(float(meta.at(8)) / 1000.0)

#let suite-wall-cell(suite-rows, stage-name) = {
  let r = find-suite-row(suite-rows, stage-name)
  if r == none {
    [_Pending_]
  } else {
    [#sci(r.at(5), sig: 3) (#r.at(3))]
  }
}

#figure(
  block[
    #set text(size: 6.7pt)
    #set table(inset: (x: 2.8pt, y: 3.0pt))
    #table(
      columns: (0.76fr, 0.46fr, 0.76fr, 1.12fr, 0.96fr, 0.96fr, 0.96fr),
      align: (left, center, right, left, left, left, left),
      table.header(
        [*Stage*], [*Mile.*], [*CPU (s)*], [*L4 (`sm_89`) Wall & Scale*], [*A100 (`sm_80`)*], [*G4 (`sm_120`)*], [*H100 (`sm_90`)*],
      ),
      ..for (stage, mile, cpu-cell) in (
        ("m0_m1", "M0-M1", [Contract + XS]),
        ("viz_demo", "M2", sci(cpu-stage-s(cpu-viz-meta), sig: 3)),
        ("eigen_demo", "M3", sci(cpu-stage-s(cpu-eig-meta), sig: 3)),
        ("deplete_demo", "M4", sci(cpu-stage-s(cpu-dep-meta), sig: 3)),
        ("th_demo", "M5", sci(cpu-stage-s(cpu-th-meta), sig: 3)),
        ("transient_demo", "M6", sci(cpu-stage-s(cpu-tr-meta), sig: 3)),
        ("kgh_bench", "M6", sci(cpu-stage-s(cpu-kgh-meta), sig: 3)),
        ("m7a_scorecard", "M7a", sci(cpu-stage-s(cpu-m7a-meta), sig: 3)),
        ("m7b_bench", "M7b", sci(cpu-stage-s(m7b-meta), sig: 3)),
        ("m8a_bench", "M8a", sci(cpu-stage-s(m8a-meta), sig: 3)),
        ("m8b_bench", "M8b", [CPU Oracle]),
      ) {
        (
          [#raw(stage)],
          [#mile],
          cpu-cell,
          suite-wall-cell(l4-suite, stage),
          suite-wall-cell(a100-suite, stage),
          suite-wall-cell(g4-suite, stage),
          suite-wall-cell(h100-suite, stage),
        )
      },
    )
  ],
  caption: [Full `M0`--`M8b` pipeline comparison between CPU baselines (`docs/results/*/run_meta.csv` & `docs/results_gpu/m8a_bench/run_meta.csv`) and complete CUDA suite runs (`docs/results_gpu/{l4,a100,g4,h100}/m0_m8_suite.csv`).],
) <tab:m0-m8-gpu-suite>

#for (slot, label, suite-rows) in (
  ("l4", "Colab L4 (sm_89)", l4-suite),
  ("a100", "Colab A100 Ampere (sm_80)", a100-suite),
  ("g4", "Colab G4 Blackwell (sm_120)", g4-suite),
  ("h100", "Colab H100 Hopper (sm_90)", h100-suite),
) {
  if has-full-suite(suite-rows) [
    == Full M0--M8b Visual Artifacts on #label
    #figure(
      kind: image,
      grid(
        columns: (1fr, 1fr),
        gutter: 6pt,
        image("results_gpu/" + slot + "/viz_demo/rz_phi0_heatmap.svg", width: 96%),
        image("results_gpu/" + slot + "/eigen_demo/hexz_midplane_phi0_g0.svg", width: 96%),
        image("results_gpu/" + slot + "/deplete_demo/burnup_keff.svg", width: 96%),
        image("results_gpu/" + slot + "/th_demo/rz_t_na_heatmap.svg", width: 96%),
      ),
      caption: [High-precision `M2`--`M5` visual verification artifacts generated during `make report-assets-gpu` on #label.],
    )
    #figure(
      kind: image,
      grid(
        columns: (1fr, 1fr),
        gutter: 6pt,
        image("results_gpu/" + slot + "/transient_demo/power_pcqm_vs_bdf2.svg", width: 96%),
        image("results_gpu/" + slot + "/m7a_scorecard/spx_startup/spx_assembly_power.svg", width: 96%),
        image("results_gpu/" + slot + "/m7b_bench/m7b_cmfd_speedup.svg", width: 96%),
        image("results_gpu/" + slot + "/m8a_bench/m8a_hot_sa_subchannels.svg", width: 96%),
      ),
      caption: [High-precision `M6`--`M8a` visual verification artifacts generated during `make report-assets-gpu` on #label.],
    )
  ]
}
