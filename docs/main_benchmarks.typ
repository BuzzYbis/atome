#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Cross-Hardware Benchmark & #linebreak() Performance Report],
  subtitle: [M2 CPU Baseline vs. Colab L4 (`sm_89`), A100 (`sm_80`), G4 Blackwell (`sm_120`) & H100 Hopper (`sm_90`)],
  doc-id: "ATOME-BENCH-01",
  short-title: "Cross-Hardware Benchmark Report",
  version: "v1.0",
  metadata-line: [ATOME-BENCH-01 (v1.0) · Multi-Architecture Performance, Oracle Parity & Scaling (`make docs-bench`)],
  authors: ("BuzzY_",),
  abstract: [
    This benchmark report compares hardware efficiency, memory throughput, CPU-oracle numerical parity, and multi-tier precision scaling across the Apple M2 CPU baseline and four Google Colab NVIDIA CUDA (`--features cuda`, `cudarc >= 0.19.10`) targets: *L4 Ada* (`sm_89`, `24 GB GDDR6`), *A100 Ampere* (`sm_80`, `40/80 GB HBM2e`, native 1:2 FP64), *G4 Blackwell* (`sm_120`, `96 GB GDDR7`, 1:64 throttled FP64 bypassed via narrowed `f32` preconditioning), and *H100 Hopper* (`sm_90`, `80 GB HBM3`, `3.35 TB/s`). Authoritative physics derivations and primary M0--M8b verification results are reported in `ATOME-REPORT-01` (`main_results.pdf`). Every GPU slot auto-populates from `docs/results_gpu/{l4,a100,g4,h100}/{m8b_summary,m8b_oracle_parity,precision_config,m0_m8_suite,run_meta}.csv` while unpopulated targets degrade cleanly to `_Pending_`.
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
      *Execution Hardware (`run_meta.csv`):* #raw(m.at(0)) — #m.at(1) · *Target GPU:* #m.at(5) (#m.at(9)) · *Status:* _Awaiting Colab execution (`./scripts/colab`)_
    ] else [
      *Execution Hardware (`run_meta.csv`):* #m.at(1) · *CPU:* #m.at(2) (#m.at(3) threads, #sci(m.at(4), sig: 3) GiB) · *GPU:* #m.at(5) · *Backend:* #m.at(6) (#m.at(7)) · *Solver Wall Time:* #sci(m.at(8), sig: 3) ms
      #if m.len() >= 18 and m.at(9) != "N/A" [
        #linebreak()
        *GPU Telemetry (`M8b`):* Arch #m.at(9) · Driver #m.at(10) / CUDA #m.at(11) · ECC #m.at(12) · Peak VRAM #if m.at(13) == "N/A" [N/A] else [#sci(m.at(13), sig: 3) MiB] · Memory BW #if m.at(14) == "N/A" [N/A] else [#sci(m.at(14), sig: 3) GB/s] · Energy #if m.at(15) == "N/A" [N/A] else [#sci(m.at(15), sig: 3) J] · Oracle $Delta k$ #if m.at(16) == "N/A" [N/A] else [#sci(m.at(16), sig: 3) pcm]
      ]
    ]
  ],
)

= Hardware Provenance & Architecture Matrix

Milestone `M8b` compiles identical self-contained CUDA C++17 NVRTC kernels (`sp3_bsr_kernels.cu`, `cram16_batched.cu`, `subchannel_th.cu`) dynamically to `compute_{major}{minor}` (`sm_89` on Colab L4 Ada, `sm_80` on Colab A100 Ampere, `sm_120` on Colab G4 Blackwell, `sm_90` on Colab H100 Hopper) behind `--no-default-features --features cuda`, ensuring strict feature isolation from the verified pure-Rust CPU baseline. Continuous observables are formatted in normalized scientific notation with coherent significant figures while discrete counts and pass/fail flags remain exact integers or text.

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
) <tab:bench-hw-provenance>

#v(4pt)
#hw-strip(l4-meta)
#v(4pt)
#hw-strip(a100-meta)
#v(4pt)
#hw-strip(g4-meta)
#v(4pt)
#hw-strip(h100-meta)

= 4-Suite CPU-Oracle Parity Matrix Across GPUs

Before any benchmark or `JEFF-3.3` claim is accepted on GPU, `make cuda-verify-oracle` and `make report-assets-gpu` verify all four mathematical parity suites against SHA-256-sealed FP64 CPU fixtures (`export/cpu_oracle/`): Suite 1 (`1G`/`33G` `Tri(1)` `2x2` BSR `SpMV` + narrowed `f32` diagonal preconditioner), Suite 2 (`919`-SA Superphénix `Conf1` forward #keff & discrete adjoint #keffAdj plus `117,493`-pin reconstruction), Suite 3 (`64`-zone `CRAM-16` `IPF` depletion), and Suite 4 (`M8a` `546`-subchannel / `271`-pin MOX bundle).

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
) <tab:bench-oracle-parity>

= M8b Multi-GPU Performance, Memory & Throughput Scorecard

#guide-box([Benchmark Scope & Precision-Tier Comparison], [
  Always compare timings alongside `Precision tier` and mesh size (@tab:bench-precision-config): `standard` runs `M8b` `Conf1` at `Hex1 × 18L` (`16,542` cells) and `2,048` CRAM zones; `ultra` runs `Tri(2) × 40L` (`882,240` cells) and `8,192` CRAM zones; and `extreme` runs `Tri(2) × 60L` (`1,323,360` cells, $80.0 times$ `standard`), `16,384` CRAM zones, and `60L` (`48+16` shells) Tier 2b TH. When `m8b-only` is re-run at a higher tier (for example `extreme` on `A100`), @tab:bench-m8b-compare reflects the latest `m8b_summary.csv` while @tab:bench-m0-m8-suite preserves the last full `M0--M8b` suite run until re-run at that tier. By contrast, the *Tier 2b `220,560 × 33G` (`14.56M` unknowns) `odCMFD` benchmark* keeps identical mesh size and tolerances across `standard`--`extreme`, directly measuring architectural and solver optimizations across GPUs (`2.5 GiB` device-resident BSR, zero-host-sync scatter, adaptive PCG batching, and session caching).
])

#figure(
  block[
    #set text(size: 7.3pt)
    #set table(inset: (x: 3.3pt, y: 3.3pt))
    #table(
      columns: (1.42fr, 0.78fr, 0.78fr, 0.78fr, 0.78fr),
      align: (left, right, right, right, right),
      table.header(
        [*Observable (`m8b_summary.csv`)*], [*L4 (`sm_89`)*], [*A100 (`sm_80`)*], [*G4 (`sm_120`)*], [*H100 (`sm_90`)*],
      ),
      ..{
        let lp = is-kv-pending(l4-kv)
        let ap = is-kv-pending(a100-kv)
        let gp = is-kv-pending(g4-kv)
        let hp = is-kv-pending(h100-kv)
        let split-cell(kv, pend) = {
          let c = kv.at("spx33g_cmfd_wall_s", default: "N/A")
          let f = kv.at("spx33g_fine_wall_s", default: "N/A")
          if pend or c == "N/A" or f == "N/A" { [_N/A_] } else { [#sci(c, sig: 3) / #sci(f, sig: 3)] }
        }
        (
          [Precision tier],
          num-or-pending(l4-kv.at("precision_tier", default: "N/A"), lp),
          num-or-pending(a100-kv.at("precision_tier", default: "N/A"), ap),
          num-or-pending(g4-kv.at("precision_tier", default: "N/A"), gp),
          num-or-pending(h100-kv.at("precision_tier", default: "N/A"), hp),
          [`Conf1` mesh / 3D cells],
          if lp { [_Pending_] } else { [#l4-kv.at("mesh_subdivision", default: "N/A")×#l4-kv.at("n_axial", default: "0") (#l4-kv.at("n_cells_3d"))] },
          if ap { [_Pending_] } else { [#a100-kv.at("mesh_subdivision", default: "N/A")×#a100-kv.at("n_axial", default: "0") (#a100-kv.at("n_cells_3d"))] },
          if gp { [_Pending_] } else { [#g4-kv.at("mesh_subdivision", default: "N/A")×#g4-kv.at("n_axial", default: "0") (#g4-kv.at("n_cells_3d"))] },
          if hp { [_Pending_] } else { [#h100-kv.at("mesh_subdivision", default: "N/A")×#h100-kv.at("n_axial", default: "0") (#h100-kv.at("n_cells_3d"))] },
          [Forward #keff / Adjoint #keffAdj mismatch (pcm)],
          if lp { [_Pending_] } else { [#sci(l4-kv.at("keff_fwd"), sig: 7) (#sci(l4-kv.at("adj_mismatch_pcm"), sig: 2))] },
          if ap { [_Pending_] } else { [#sci(a100-kv.at("keff_fwd"), sig: 7) (#sci(a100-kv.at("adj_mismatch_pcm"), sig: 2))] },
          if gp { [_Pending_] } else { [#sci(g4-kv.at("keff_fwd"), sig: 7) (#sci(g4-kv.at("adj_mismatch_pcm"), sig: 2))] },
          if hp { [_Pending_] } else { [#sci(h100-kv.at("keff_fwd"), sig: 7) (#sci(h100-kv.at("adj_mismatch_pcm"), sig: 2))] },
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
          [Tier 2b 33G coarse CMFD / GPU fine split (s)],
          split-cell(l4-kv, lp),
          split-cell(a100-kv, ap),
          split-cell(g4-kv, gp),
          split-cell(h100-kv, hp),
          [Batched `CRAM-16` zones / time (s)],
          if lp { [_Pending_] } else { [#l4-kv.at("cram_zones") (#sci(l4-kv.at("cram_wall_s"), sig: 3) s)] },
          if ap { [_Pending_] } else { [#a100-kv.at("cram_zones") (#sci(a100-kv.at("cram_wall_s"), sig: 3) s)] },
          if gp { [_Pending_] } else { [#g4-kv.at("cram_zones") (#sci(g4-kv.at("cram_wall_s"), sig: 3) s)] },
          if hp { [_Pending_] } else { [#h100-kv.at("cram_zones") (#sci(h100-kv.at("cram_wall_s"), sig: 3) s)] },
          [Tier 2b TH pins / subchannels solved],
          if lp { [_Pending_] } else { [#l4-kv.at("tier2b_th_pins") / #l4-kv.at("tier2b_th_subchannels")] },
          if ap { [_Pending_] } else { [#a100-kv.at("tier2b_th_pins") / #a100-kv.at("tier2b_th_subchannels")] },
          if gp { [_Pending_] } else { [#g4-kv.at("tier2b_th_pins") / #g4-kv.at("tier2b_th_subchannels")] },
          if hp { [_Pending_] } else { [#h100-kv.at("tier2b_th_pins") / #h100-kv.at("tier2b_th_subchannels")] },
          [`SP3` + pin-recon stage time (s)],
          sci-or-pending(l4-kv.at("sp3_wall_s", default: "N/A"), lp, sig: 3),
          sci-or-pending(a100-kv.at("sp3_wall_s", default: "N/A"), ap, sig: 3),
          sci-or-pending(g4-kv.at("sp3_wall_s", default: "N/A"), gp, sig: 3),
          sci-or-pending(h100-kv.at("sp3_wall_s", default: "N/A"), hp, sig: 3),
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
) <tab:bench-m8b-compare>

= Precision Scaling & Full M0--M8b Suite Wall Times

Executing `./scripts/colab <l4|a100|g4|h100|auto> --precision ultra` (or `make report-assets-gpu`) runs the full M0--M8b suite sequentially on a single CUDA context while recording exact precision presets (`precision_config.csv`) and stage timings (`m0_m8_suite.csv`).

#let cpu-prec = kv-map(csv("results/precision_config.csv"))
#let cpu-tier = cpu-prec.at("tier", default: "standard")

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
        [*Precision Parameter*], [*CPU (#raw(cpu-tier))*], [*L4 (`sm_89`)*], [*A100 (`sm_80`)*], [*G4 (`sm_120`)*], [*H100 (`sm_90`)*],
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
          prec-val(cpu-prec, key),
          prec-val(l4-prec, key),
          prec-val(a100-prec, key),
          prec-val(g4-prec, key),
          prec-val(h100-prec, key),
        )
      },
    )
  ],
  caption: [CPU (#raw(cpu-tier)) preset (`docs/results/precision_config.csv`) vs. GPU parameterized precision configurations read from `docs/results_gpu/{l4,a100,g4,h100}/precision_config.csv`.],
) <tab:bench-precision-config>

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
        [*Stage*], [*Mile.*], [*CPU (#raw(cpu-tier), s)*], [*L4 (`sm_89`) Wall & Scale*], [*A100 (`sm_80`)*], [*G4 (`sm_120`)*], [*H100 (`sm_90`)*],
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
  caption: [Full `M0`--`M8b` pipeline timing comparison between M2 CPU baselines (`docs/results/*/run_meta.csv` & `docs/results_gpu/m8a_bench/run_meta.csv`) and complete CUDA suite runs (`docs/results_gpu/{l4,a100,g4,h100}/m0_m8_suite.csv`).],
) <tab:bench-m0-m8-suite>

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
      caption: [Benchmark verification maps on #label (#raw("tier=" + kv.at("precision_tier", default: "standard"))): `546`-subchannel MOX outlet temperature (left) and hot MOX pin axial thermal profile from GPU `TDMA` (#kv.at("tier2b_th_pins") pins, right).],
    )
  ]
}
