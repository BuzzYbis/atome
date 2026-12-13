#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Cross-Hardware Benchmark & #linebreak() Performance Report],
  subtitle: [M2 CPU Baseline vs. Colab L4 (`sm_89`), A100 (`sm_80`), G4 Blackwell (`sm_120`) & H100 Hopper (`sm_90`)],
  doc-id: "ATOME-BENCH-01",
  short-title: "Cross-Hardware Benchmark Report",
  version: "v1.2",
  metadata-line: [ATOME-BENCH-01 (v1.2) · Multi-Architecture Performance, Oracle Parity & 5-Tier Precision Pareto (`make docs-bench`)],
  authors: ("BuzzY_",),
  abstract: [
    This benchmark report compares hardware efficiency, memory throughput, CPU-oracle numerical parity, and multi-tier precision-vs-speed scaling across the Apple M2 CPU baseline and four Google Colab NVIDIA CUDA (`--features cuda`, `cudarc >= 0.19.10`) targets: *L4 Ada* (`sm_89`, `24 GB GDDR6`), *A100 Ampere* (`sm_80`, `40/80 GB HBM2e`, native 1:2 FP64), *G4 Blackwell* (`sm_120`, `96 GB GDDR7`, 1:64 throttled FP64 bypassed via narrowed `f32` preconditioning), and *H100 Hopper* (`sm_90`, `80 GB HBM3`, `3.35 TB/s`). Cross-GPU tables auto-populate from `docs/results_gpu/{l4,a100,g4,h100}/`, while Section 5 presents the complete 5-tier Pareto analysis (`fast` $arrow.r$ `standard` $arrow.r$ `fine` $arrow.r$ `ultra` $arrow.r$ `extreme`) on G4 Blackwell across all `14` stages (`M0`--`M8c`) from `docs/results_gpu/g4_tiers/`, quantifying wall-clock speedups alongside discretization accuracy gains relative to `extreme`. Authoritative physics derivations and primary `M0`--`M8c` verification results live in `ATOME-REPORT-01` (`main_results.pdf`), and novice schematic walkthroughs live in `ATOME-GUIDE-01` (`main_guide.pdf`).
  ],
  nomenclature: none,
  compact-layout: true,
  list-of-figures: true,
)

#let m7a-spx-meta = csv("results/m7a_scorecard/spx_startup/run_meta.csv").at(1)
#let m7b-meta = csv("results/m7b_validation/run_meta.csv").at(1)
#let m8a-meta = csv("results_gpu/m8a_bench/run_meta.csv").at(1)
#let l4-meta-rows = csv("results_gpu/l4/run_meta.csv")
#let a100-meta-rows = csv("results_gpu/a100/run_meta.csv")
#let g4-meta-rows = csv("results_gpu/g4/run_meta.csv")
#let h100-meta-rows = csv("results_gpu/h100/run_meta.csv")
#let l4-meta = l4-meta-rows.at(1)
#let a100-meta = a100-meta-rows.at(1)
#let g4-meta = g4-meta-rows.at(1)
#let h100-meta = h100-meta-rows.at(1)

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

#let hw-strip(rows) = {
  let hdr = rows.at(0)
  let m = rows.at(1)
  let has-split = hdr.len() >= 15 and hdr.at(14) == "kernel_mem_bw_gbps"
  block(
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
          *GPU Telemetry (`M8b`):* Arch #m.at(9) · Driver #m.at(10) / CUDA #m.at(11) · ECC #m.at(12) · Peak VRAM #if m.at(13) == "N/A" [N/A] else [#sci(m.at(13), sig: 3) MiB] · #if has-split [Kernel BW #if m.at(14) == "N/A" [N/A] else [#sci(m.at(14), sig: 3) GB/s]#if m.len() >= 20 and m.at(19) != "N/A" [ · PCIe #sci(m.at(18), sig: 3) MiB (#sci(m.at(19), sig: 3) GB/s)]] else [PCIe BW #if m.at(14) == "N/A" [N/A] else [#sci(m.at(14), sig: 3) GB/s] (pre-split)] · Energy #if m.at(15) == "N/A" [N/A] else [#sci(m.at(15), sig: 3) J] · Oracle $Delta k$ #if m.at(16) == "N/A" [N/A] else [#sci(m.at(16), sig: 3) pcm]
        ]
      ]
    ],
  )
}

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
#hw-strip(l4-meta-rows)
#v(4pt)
#hw-strip(a100-meta-rows)
#v(4pt)
#hw-strip(g4-meta-rows)
#v(4pt)
#hw-strip(h100-meta-rows)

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

#guide-box([Benchmark Scope, Device-Resident `odCMFD` & Bandwidth Separation], [
  Always compare timings alongside `Precision tier` and mesh size (@tab:bench-precision-config): `standard` runs `M8b` `Conf1` at `Hex1 × 18L` (`16,542` cells) and `2,048` CRAM zones; `ultra` runs `Tri(2) × 40L` (`882,240` cells) and `8,192` CRAM zones; and `extreme` runs `Tri(2) × 60L` (`1,323,360` cells, $80.0 times$ `standard`), `16,384` CRAM zones, and `60L` (`48+16` shells) Tier 2b TH. On *G4 Blackwell (`sm_120`)*, keeping `1G-odCMFD` and the 33G outer loop resident on GPU slashes the fixed-grid *`220,560 × 33G` (`14.56M` DoF)* benchmark from `105.5 s` (`L4`) / `58.4 s` (`A100`) down to #sci(g4-kv.at("spx33g_wall_s"), sig: 3) s ($<= 1.00 thin "s"$ `M10` target; #sci(g4-kv.at("spx33g_kernel_bw_gbps"), sig: 4) GB/s 33G kernel BW, #sci(g4-kv.at("kernel_mem_bw_gbps"), sig: 4) GB/s overall M8b, and #sci(find-suite-row(g4-suite, "m8c_steady").at(7), sig: 4) GB/s on 59-core steady BEPU). Separating host--device PCIe traffic (`pcie_xfer_mib` / `pcie_bw_gbps`, #sci(g4-kv.at("pcie_bw_gbps"), sig: 2) GB/s on G4 once per-sweep `111 MiB` copies are eliminated) from on-device fine-sweep throughput (`kernel_mem_bw_gbps` / `spx33g_kernel_bw_gbps`) prevents host-sync metrics from masquerading as GDDR/HBM bandwidth. Use `./scripts/bench_multi_gpu <slot>` (`make bench-multi-gpu`) for apples-to-apples multi-GPU updates across the identical device-resident binary.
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
        let spx33g-bw-cell(kv, pend) = {
          let w = kv.at("spx33g_wall_s", default: "N/A")
          if pend or w == "N/A" {
            [_Pending_]
          } else {
            let kbw = kv.at("spx33g_kernel_bw_gbps", default: "N/A")
            let pbw = kv.at("spx33g_pcie_gbps", default: kv.at("spx33g_bw_gbps", default: "N/A"))
            if kbw != "N/A" {
              [#sci(w, sig: 3) / #sci(kbw, sig: 3)]
            } else if pbw != "N/A" {
              [#sci(w, sig: 3) / #sci(pbw, sig: 2) (PCIe)]
            } else {
              [#sci(w, sig: 3) / N/A]
            }
          }
        }
        let kernel-bw-cell(kv, pend) = {
          if pend {
            [_Pending_]
          } else {
            let kbw = kv.at("kernel_mem_bw_gbps", default: kv.at("spx33g_kernel_bw_gbps", default: "N/A"))
            if kbw == "N/A" { [_Re-run_] } else { [#sci(kbw, sig: 4)] }
          }
        }
        let pcie-cell(kv, pend) = {
          if pend {
            [_Pending_]
          } else {
            let pmib = kv.at("pcie_xfer_mib", default: "N/A")
            let pbw = kv.at("pcie_bw_gbps", default: kv.at("gddr_bw_gbps", default: "N/A"))
            if pmib != "N/A" and pbw != "N/A" {
              [#sci(pmib, sig: 3) / #sci(pbw, sig: 3)]
            } else if pbw != "N/A" {
              [#sci(pbw, sig: 3) GB/s]
            } else {
              [N/A]
            }
          }
        }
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
          [Tier 2b 33G `SP3` `CMFD` time / kern. BW (s / GB/s)],
          spx33g-bw-cell(l4-kv, lp),
          spx33g-bw-cell(a100-kv, ap),
          spx33g-bw-cell(g4-kv, gp),
          spx33g-bw-cell(h100-kv, hp),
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
          [On-device kernel throughput (GB/s)],
          kernel-bw-cell(l4-kv, lp),
          kernel-bw-cell(a100-kv, ap),
          kernel-bw-cell(g4-kv, gp),
          kernel-bw-cell(h100-kv, hp),
          [Host--device PCIe transfer (MiB / GB/s)],
          pcie-cell(l4-kv, lp),
          pcie-cell(a100-kv, ap),
          pcie-cell(g4-kv, gp),
          pcie-cell(h100-kv, hp),
        )
      },
    )
  ],
  caption: [Full-core `M8b` GPU benchmark comparison across Google Colab L4 (`sm_89`), A100 (`sm_80`), G4 Blackwell (`sm_120`), and H100 Hopper (`sm_90`) populated from `docs/results_gpu/{l4,a100,g4,h100}/m8b_summary.csv`.],
) <tab:bench-m8b-compare>

= Precision Scaling & Full M0--M8c Suite Wall Times

Executing `./scripts/colab <l4|a100|g4|h100|auto> --precision ultra` (or `make report-assets-gpu`) runs the full `M0`--`M8c` suite sequentially on a single CUDA context while recording exact precision presets (`precision_config.csv`) and stage timings (`m0_m8_suite.csv`).

#let cpu-prec = kv-map(csv("results/precision_config.csv"))
#let cpu-tier = cpu-prec.at("tier", default: "standard")

#let prec-val(pkv, key) = {
  let v = pkv.at(key, default: "PENDING")
  if v == "PENDING" or v == "N/A" {
    [_Pending_]
  } else if key == "k_tol" or key == "flux_tol" {
    sci(v, sig: 2)
  } else {
    text(
      font: "DejaVu Sans Mono",
      size: 5.5pt,
      v.replace("_", "_\u{200b}").replace("/", "/\u{200b}").replace(",", ",\u{200b}"),
    )
  }
}

#figure(
  block[
    #set text(size: 6.3pt)
    #set table(inset: (x: 2.5pt, y: 2.8pt))
    #table(
      columns: (0.82fr, 0.96fr, 0.90fr, 0.96fr, 0.96fr, 0.58fr),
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
      columns: (0.72fr, 0.42fr, 0.68fr, 0.98fr, 0.98fr, 0.98fr, 0.56fr),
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
        ("m8c_scurve", "M8c", [GPU Batched]),
        ("m8c_steady", "M8c", [GPU BEPU]),
        ("m8c_transient", "M8c", [GPU BEPU]),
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
  caption: [Full `M0`--`M8c` pipeline timing comparison between M2 CPU baselines (`docs/results/*/run_meta.csv` & `docs/results_gpu/m8a_bench/run_meta.csv`) and complete CUDA suite runs (`docs/results_gpu/{l4,a100,g4,h100}/m0_m8_suite.csv`).],
) <tab:bench-m0-m8-suite>

= Precision-Tier Pareto Study: Speed vs. Accuracy (`fast` $arrow.r$ `extreme` on G4 Blackwell)

To quantify what each precision tier buys in physical accuracy and what it costs in runtime and energy on the verified `Garcia et al. (2019)` Superphénix CMP layout, all five preset tiers (`fast`, `standard`, `fine`, `ultra`, `extreme`) were executed end-to-end across all `14` stages (`M0`--`M8c`: `11` deterministic `M0`--`M8b` stages plus `3` `M8c` warp-batched/BEPU stages) on the identical *NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `96 GB GDDR7`)* runtime (`docs/results_gpu/g4_tiers/`). Below we measure discretization convergence relative to the `extreme` reference across criticality, Doppler feedback, fuel/cladding peak temperatures, depletion, kinetics, transient time-integration error, and uncertainty-quantification envelopes.

#let g4t-list = (
  ("fast", "Fast"),
  ("standard", "Standard"),
  ("fine", "Fine"),
  ("ultra", "Ultra"),
  ("extreme", "Extreme"),
)

#let g4t-m8b = (:)
#let g4t-prec = (:)
#let g4t-suite = (:)
#let g4t-eig = (:)
#let g4t-dep-br = (:)
#let g4t-dep-ts = (:)
#let g4t-th = (:)
#let g4t-tr = (:)
#let g4t-spx = (:)
#let g4t-m8a = (:)

#for (t, _) in g4t-list {
  let p = "results_gpu/g4_tiers/" + t + "/"
  g4t-m8b.insert(t, kv-map(csv(p + "m8b_summary.csv")))
  g4t-prec.insert(t, kv-map(csv(p + "precision_config.csv")))
  g4t-suite.insert(t, csv(p + "m0_m8_suite.csv"))
  g4t-eig.insert(t, csv(p + "eigen_demo/kinetics.csv").at(1))
  g4t-dep-br.insert(t, csv(p + "deplete_demo/breeding.csv").at(1))
  g4t-dep-ts.insert(t, csv(p + "deplete_demo/timeseries.csv").at(1))
  g4t-th.insert(t, csv(p + "th_demo/th_summary.csv").at(1))
  g4t-tr.insert(t, csv(p + "transient_demo/transient_summary.csv").at(1))
  g4t-spx.insert(t, csv(p + "m7a_scorecard/spx_startup/spx_startup_summary.csv").at(1))
  g4t-m8a.insert(t, csv(p + "m8a_bench/m8a_summary.csv").at(1))
}

#let suite-m0-m8b-s(rows) = {
  let s = 0.0
  for i in range(1, rows.len()) {
    let r = rows.at(i)
    if r.at(2) == "OK" and r.at(1) != "M8c" { s += float(r.at(5)) }
  }
  s
}

#let suite-total-s(rows) = {
  let s = 0.0
  for i in range(1, rows.len()) {
    let r = rows.at(i)
    if r.at(2) == "OK" { s += float(r.at(5)) }
  }
  s
}

#let suite-total-j(rows) = {
  let s = 0.0
  for i in range(1, rows.len()) {
    let r = rows.at(i)
    if r.at(2) == "OK" { s += float(r.at(8)) }
  }
  s
}

#let drho-pcm(k-val, k-ref) = {
  (1.0 / float(k-ref) - 1.0 / float(k-val)) * 1.0e5
}

#let ref-kv = g4t-m8b.at("extreme")
#let ref-spx = g4t-spx.at("extreme")
#let ref-eig = g4t-eig.at("extreme")
#let ref-th = g4t-th.at("extreme")
#let ref-dep-k = g4t-dep-ts.at("extreme").at(1)
#let fast-m08b-s = suite-m0-m8b-s(g4t-suite.at("fast"))
#let ext-m08b-s = suite-m0-m8b-s(g4t-suite.at("extreme"))
#let fast-suite-s = suite-total-s(g4t-suite.at("fast"))
#let ext-suite-s = suite-total-s(g4t-suite.at("extreme"))

#figure(
  block[
    #set text(size: 7.0pt)
    #set table(inset: (x: 2.8pt, y: 3.1pt))
    #table(
      columns: (0.72fr, 0.64fr, 1.08fr, 0.78fr, 0.60fr, 1.18fr, 0.90fr, 0.68fr, 0.70fr),
      align: (left, right, left, left, right, left, right, right, right),
      table.header(
        [*Tier*], [*$k_"tol"$*], [*`Conf1` Mesh (Cells)*], [*TH (`nz` / Sh)*], [*`CRAM`*], [*`M8b` `SP3`/`33G`/`TH` (s)*], [*14-Stg Wall / vs Fast*], [*Energy (kJ)*], [*`M8b` VRAM*],
      ),
      ..for (t, label) in g4t-list {
        let kv = g4t-m8b.at(t)
        let pr = g4t-prec.at(t)
        let st = g4t-suite.at(t)
        let tot-s = suite-total-s(st)
        let tot-kj = suite-total-j(st) / 1000.0
        let mult = tot-s / fast-suite-s
        (
          [*#label*],
          sci(pr.at("k_tol"), sig: 1),
          [#kv.at("mesh_subdivision")×#kv.at("n_axial") (#kv.at("n_cells_3d"))],
          [#raw(kv.at("th_nz") + "L") / #raw(kv.at("th_pin_shells"))],
          [#kv.at("cram_zones")],
          [#sci(kv.at("sp3_wall_s"), sig: 3) / #sci(kv.at("spx33g_wall_s"), sig: 3) / #sci(kv.at("tier2b_th_wall_s"), sig: 3)],
          [#sci(tot-s, sig: 3) s (#sci(mult, sig: 3)×)],
          [#sci(tot-kj, sig: 3)],
          [#sci(kv.at("peak_vram_mib"), sig: 4)],
        )
      },
    )
  ],
  caption: [Five-tier `G4 Blackwell` (`sm_120`) mesh/tolerance scaling, `M8b` sub-stage breakdown (`SP3 Conf1+Adj+Pins` / `33G 1G-odCMFD` / `117,493`-pin Tier 2b TH; `fast` runs `33G` on `Hex1 × 8L` whereas `standard`--`extreme` all evaluate the fixed `Tri(1) × 40L` `220,560 × 33G` full core), full `14`-stage (`M0`--`M8c`) suite wall time, total GPU energy, and `M8b` peak VRAM in MiB (`docs/results_gpu/g4_tiers/`).],
) <tab:bench-pareto-scale>

#figure(
  block[
    #set text(size: 6.5pt)
    #set table(inset: (x: 2.3pt, y: 2.8pt))
    #table(
      columns: (0.64fr, 1.06fr, 0.88fr, 1.14fr, 0.88fr, 0.86fr, 0.78fr, 0.80fr, 0.74fr),
      align: (left, right, right, right, right, right, right, right, right),
      table.header(
        [*Tier*], [*`Conf1` #keff ($Delta rho$)*], [*`SPX` $K_D$ / `SCP` (pcm)*], [*Tier 2b $T_"f,max"$ ($Delta T$ K)*], [*Tier 2b $T_"ci"$ / $T_"Na"$ (K)*], [*`M3` #keff ($Delta rho$)*], [*`M4` $k_"BOC"$ / `BR0`*], [*`M5` `TH` #keff ($Delta rho$)*], [*`M6` PkErr / `M8a` $T_"f"$*],
      ),
      ..for (t, label) in g4t-list {
        let kv = g4t-m8b.at(t)
        let spx = g4t-spx.at(t)
        let eig = g4t-eig.at(t)
        let depk = g4t-dep-ts.at(t).at(1)
        let depbr = g4t-dep-br.at(t).at(4)
        let th = g4t-th.at(t)
        let tr = g4t-tr.at(t)
        let m8a = g4t-m8a.at(t)
        let dr-spx = drho-pcm(kv.at("keff_fwd"), ref-kv.at("keff_fwd"))
        let dt-tf = float(kv.at("tier2b_t_fuel_max_k")) - float(ref-kv.at("tier2b_t_fuel_max_k"))
        let dr-eig = drho-pcm(eig.at(0), ref-eig.at(0))
        let dr-th = drho-pcm(th.at(1), ref-th.at(1))
        (
          [*#label*],
          if t == "extreme" [#sci(kv.at("keff_fwd"), sig: 7) (ref)] else [#sci(kv.at("keff_fwd"), sig: 7) (#sci(dr-spx, sig: 3, plus: true))],
          [#sci(spx.at(10), sig: 4) / #sci(spx.at(13), sig: 4)],
          if t == "extreme" [#sci(kv.at("tier2b_t_fuel_max_k"), sig: 5) (ref)] else [#sci(kv.at("tier2b_t_fuel_max_k"), sig: 5) (#sci(dt-tf, sig: 3, plus: true))],
          [#sci(kv.at("tier2b_t_clad_in_max_k"), sig: 4) / #sci(kv.at("tier2b_t_na_out_max_k"), sig: 4)],
          if t == "extreme" [#sci(eig.at(0), sig: 6) (ref)] else [#sci(eig.at(0), sig: 6) (#sci(dr-eig, sig: 3, plus: true))],
          [#sci(depk, sig: 5) / #sci(depbr, sig: 5)],
          if t == "extreme" [#sci(th.at(1), sig: 6) (ref)] else [#sci(th.at(1), sig: 6) (#sci(dr-th, sig: 3, plus: true))],
          [#sci(tr.at(5), sig: 2)% / #sci(m8a.at(16), sig: 4) K],
        )
      },
    )
  ],
  caption: [Discretization convergence of key multiphysics observables across all five tiers on `G4 Blackwell` (`sm_120`), reporting signed reactivity shifts $Delta rho = (1\/k_"extreme" - 1\/k) times 10^5 thin "pcm"$ and temperature deltas $Delta T = T - T_"extreme" thin "K"$ against the archival `extreme` solution.],
) <tab:bench-pareto-accuracy>

#figure(
  block[
    #set text(size: 6.7pt)
    #set table(inset: (x: 2.7pt, y: 2.7pt))
    #table(
      columns: (0.86fr, 0.48fr, 0.72fr, 0.72fr, 0.72fr, 0.72fr, 0.72fr, 0.72fr, 0.78fr),
      align: (left, center, right, right, right, right, right, right, right),
      table.header(
        [*Stage*], [*Mile.*], [*`fast` (s)*], [*`standard` (s)*], [*`fine` (s)*], [*`ultra` (s)*], [*`extreme` (s)*], [*`ext/fast`*], [*`M2/G4 ext`*],
      ),
      ..for (stage, mile, cpu-s) in (
        ("m0_m1", "M0-M1", none),
        ("viz_demo", "M2", cpu-stage-s(cpu-viz-meta)),
        ("eigen_demo", "M3", cpu-stage-s(cpu-eig-meta)),
        ("deplete_demo", "M4", cpu-stage-s(cpu-dep-meta)),
        ("th_demo", "M5", cpu-stage-s(cpu-th-meta)),
        ("transient_demo", "M6", cpu-stage-s(cpu-tr-meta)),
        ("kgh_bench", "M6", cpu-stage-s(cpu-kgh-meta)),
        ("m7a_scorecard", "M7a", cpu-stage-s(cpu-m7a-meta)),
        ("m7b_bench", "M7b", cpu-stage-s(m7b-meta)),
        ("m8a_bench", "M8a", cpu-stage-s(m8a-meta)),
        ("m8b_bench", "M8b", none),
      ) {
        let tf = float(find-suite-row(g4t-suite.at("fast"), stage).at(5))
        let ts = float(find-suite-row(g4t-suite.at("standard"), stage).at(5))
        let ti = float(find-suite-row(g4t-suite.at("fine"), stage).at(5))
        let tu = float(find-suite-row(g4t-suite.at("ultra"), stage).at(5))
        let te = float(find-suite-row(g4t-suite.at("extreme"), stage).at(5))
        (
          [#raw(stage)],
          [#mile],
          sci(tf, sig: 3),
          sci(ts, sig: 3),
          sci(ti, sig: 3),
          sci(tu, sig: 3),
          sci(te, sig: 3),
          [#sci(te / tf, sig: 3)×],
          if cpu-s == none [---] else [#sci(float(cpu-s) / te, sig: 3)×],
        )
      },
      [*Subtotal `M0`--`M8b`*], [*11 stg*],
      [*#sci(suite-m0-m8b-s(g4t-suite.at("fast")), sig: 3) s*],
      [*#sci(suite-m0-m8b-s(g4t-suite.at("standard")), sig: 3) s*],
      [*#sci(suite-m0-m8b-s(g4t-suite.at("fine")), sig: 3) s*],
      [*#sci(suite-m0-m8b-s(g4t-suite.at("ultra")), sig: 3) s*],
      [*#sci(suite-m0-m8b-s(g4t-suite.at("extreme")), sig: 3) s*],
      [*#sci(ext-m08b-s / fast-m08b-s, sig: 3)×*],
      [*---*],
      ..for (stage, mile, cpu-s) in (
        ("m8c_scurve", "M8c", none),
        ("m8c_steady", "M8c", none),
        ("m8c_transient", "M8c", none),
      ) {
        let tf = float(find-suite-row(g4t-suite.at("fast"), stage).at(5))
        let ts = float(find-suite-row(g4t-suite.at("standard"), stage).at(5))
        let ti = float(find-suite-row(g4t-suite.at("fine"), stage).at(5))
        let tu = float(find-suite-row(g4t-suite.at("ultra"), stage).at(5))
        let te = float(find-suite-row(g4t-suite.at("extreme"), stage).at(5))
        (
          [#raw(stage)],
          [#mile],
          sci(tf, sig: 3),
          sci(ts, sig: 3),
          sci(ti, sig: 3),
          sci(tu, sig: 3),
          sci(te, sig: 3),
          [#sci(te / tf, sig: 3)×],
          if cpu-s == none [---] else [#sci(float(cpu-s) / te, sig: 3)×],
        )
      },
      [*Total Suite*], [*`M0`--`M8c`*],
      [*#sci(suite-total-s(g4t-suite.at("fast")), sig: 3) s*],
      [*#sci(suite-total-s(g4t-suite.at("standard")), sig: 3) s*],
      [*#sci(suite-total-s(g4t-suite.at("fine")), sig: 3) s*],
      [*#sci(suite-total-s(g4t-suite.at("ultra")), sig: 3) s*],
      [*#sci(suite-total-s(g4t-suite.at("extreme")), sig: 3) s*],
      [*#sci(ext-suite-s / fast-suite-s, sig: 3)×*],
      [*---*],
    )
  ],
  caption: [Full `14`-stage `M0`--`M8c` wall-clock scaling matrix (in seconds) across all five precision tiers on `G4 Blackwell`, including the `11`-stage deterministic subtotal (`M0`--`M8b`), `M8c` warp-batched/BEPU stages, `extreme / fast` growth ratios, and `M2 CPU (extreme) / G4 (extreme)` speedup factors on shared stages (`M2`--`M8a`).],
) <tab:bench-pareto-stages>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 8pt,
    box(width: 100%, height: 158pt, stroke: 0.6pt + luma(185), radius: 3pt, fill: rgb("#fcfcfd"))[
      #let px0 = 36pt
      #let px1 = 222pt
      #let py0 = 26pt
      #let py1 = 128pt
      #let xmin = -0.45
      #let xmax = 0.72
      #let ymin = -1.4
      #let ymax = 3.6
      #let mx(v) = px0 + (px1 - px0) * ((calc.log(v, base: 10) - xmin) / (xmax - xmin))
      #let my(v) = py1 - (py1 - py0) * ((calc.log(calc.max(calc.abs(v), 0.04), base: 10) - ymin) / (ymax - ymin))

      #place(top + left, dx: 8pt, dy: 6pt)[
        #text(size: 7.4pt, weight: "bold", fill: rgb("#0f172a"))[Pareto Frontier: Error vs. M8b Time]
      ]
      #for (yv, lbl) in ((-1.0, [10⁻¹]), (0.0, [1]), (1.0, [10]), (2.0, [10²]), (3.0, [10³])) {
        let yy = py1 - (py1 - py0) * ((yv - ymin) / (ymax - ymin))
        place(top + left, line(start: (px0, yy), end: (px1, yy), stroke: (paint: luma(230), thickness: 0.5pt)))
        place(top + left, dx: 6pt, dy: yy - 4pt)[#text(size: 6.2pt, fill: luma(95))[#lbl]]
      }
      #for (xv, lbl) in ((0.5, [0.5s]), (1.0, [1s]), (2.0, [2s]), (4.0, [4s])) {
        let xx = mx(xv)
        place(top + left, line(start: (xx, py0), end: (xx, py1), stroke: (paint: luma(232), thickness: 0.5pt)))
        place(top + left, dx: xx - 7pt, dy: py1 + 3pt)[#text(size: 6.2pt, fill: luma(95))[#lbl]]
      }
      #place(top + left, line(start: (px0, py0), end: (px0, py1), stroke: 0.8pt + luma(90)))
      #place(top + left, line(start: (px0, py1), end: (px1, py1), stroke: 0.8pt + luma(90)))
      #let ext-x = mx(float(ref-kv.at("solver_wall_s")))
      #place(top + left, line(start: (ext-x, py0), end: (ext-x, py1), stroke: (paint: rgb("#0f766e"), thickness: 0.8pt, dash: "dashed")))
      #place(top + left, dx: ext-x - 36pt, dy: py0 + 2pt)[#text(size: 5.8pt, fill: rgb("#0f766e"), weight: "bold")[extreme ref]]

      #let non-ext = ("fast", "standard", "fine", "ultra")
      #for i in range(0, non-ext.len()) {
        let t = non-ext.at(i)
        let kv = g4t-m8b.at(t)
        let xx = mx(float(kv.at("solver_wall_s")))
        let y-rho = my(drho-pcm(kv.at("keff_fwd"), ref-kv.at("keff_fwd")))
        let y-tf = my(float(kv.at("tier2b_t_fuel_max_k")) - float(ref-kv.at("tier2b_t_fuel_max_k")))
        if i + 1 < non-ext.len() {
          let tn = non-ext.at(i + 1)
          let kvn = g4t-m8b.at(tn)
          let xxn = mx(float(kvn.at("solver_wall_s")))
          let yn-rho = my(drho-pcm(kvn.at("keff_fwd"), ref-kv.at("keff_fwd")))
          let yn-tf = my(float(kvn.at("tier2b_t_fuel_max_k")) - float(ref-kv.at("tier2b_t_fuel_max_k")))
          place(top + left, line(start: (xx, y-rho), end: (xxn, yn-rho), stroke: 1.3pt + rgb("#2563eb")))
          place(top + left, line(start: (xx, y-tf), end: (xxn, yn-tf), stroke: 1.3pt + rgb("#dc2626")))
        }
        place(top + left, dx: xx - 2.3pt, dy: y-rho - 2.3pt)[#circle(radius: 2.3pt, fill: rgb("#2563eb"))]
        place(top + left, dx: xx - 2.3pt, dy: y-tf - 2.3pt)[#circle(radius: 2.3pt, fill: rgb("#dc2626"))]
        let lx = if t == "fine" { xx + 2pt } else { xx - 9pt }
        let ly = if t == "fine" { y-rho - 11pt } else { y-rho - 10pt }
        place(top + left, dx: lx, dy: ly)[#text(size: 5.8pt, fill: rgb("#1e3a8a"))[#t]]
      }
      #place(top + left, dx: 64pt, dy: 141pt)[#text(size: 6.3pt, fill: luma(70))[Pure M8b GPU Solver Time (s, log10)]]
      #place(top + left, dx: 42pt, dy: 112pt)[
        #text(size: 6.0pt, fill: rgb("#2563eb"))[● |$Delta rho$| (pcm)] #h(6pt)
        #text(size: 6.0pt, fill: rgb("#dc2626"))[● |$Delta T_"f,max"$| (K)]
      ]
    ],
    box(width: 100%, height: 158pt, stroke: 0.6pt + luma(185), radius: 3pt, fill: rgb("#fcfcfd"))[
      #place(top + left, dx: 8pt, dy: 6pt)[
        #text(size: 7.4pt, weight: "bold", fill: rgb("#0f172a"))[Full 14-Stage Wall Time Scaling (G4)]
      ]
      #let max-tot = suite-total-s(g4t-suite.at("extreme"))
      #let ycur = 25pt
      #for (t, label) in g4t-list {
        let tot = suite-total-s(g4t-suite.at(t))
        let w = 120pt * (tot / max-tot)
        let col = if t == "fast" { rgb("#64748b") } else if t == "standard" { rgb("#0284c7") } else if t == "fine" { rgb("#2563eb") } else if t == "ultra" { rgb("#7c3aed") } else { rgb("#0f766e") }
        place(top + left, dx: 8pt, dy: ycur + 2pt)[#text(size: 6.6pt, weight: "bold")[#label]]
        place(top + left, dx: 50pt, dy: ycur + 2pt)[#rect(width: calc.max(w, 2pt), height: 10pt, fill: col, radius: 1.5pt)]
        place(top + left, dx: 54pt + calc.max(w, 2pt), dy: ycur + 2pt)[#text(size: 6.3pt)[#sci(tot, sig: 3) s]]
        ycur += 16pt
      }
      #place(top + left, dx: 8pt, dy: 111pt)[
        #text(size: 6.6pt, weight: "bold", fill: rgb("#0f172a"))[33G 1G-odCMFD stays sub-second:]
        #linebreak()
        #text(size: 6.2pt, fill: luma(70))[
          `standard`: #sci(g4t-m8b.at("standard").at("spx33g_wall_s"), sig: 3) s · `fine`: #sci(g4t-m8b.at("fine").at("spx33g_wall_s"), sig: 3) s#linebreak()`ultra`: #sci(g4t-m8b.at("ultra").at("spx33g_wall_s"), sig: 3) s · `extreme`: #sci(g4t-m8b.at("extreme").at("spx33g_wall_s"), sig: 3) s ($< 1.00$ s M10 target).
        ]
      ]
    ],
  ),
  caption: [Five-tier Pareto frontier on `G4 Blackwell` (`sm_120`): discretization error vs. `M8b` pure GPU solver time (left) and total `14`-stage (`M0`--`M8c`) suite scaling vs. constant sub-second `220,560 × 33G` `1G-odCMFD` runtime (right).],
) <fig:bench-pareto-charts>

#let dr-fast = drho-pcm(g4t-m8b.at("fast").at("keff_fwd"), ref-kv.at("keff_fwd"))
#let dt-fast = float(g4t-m8b.at("fast").at("tier2b_t_fuel_max_k")) - float(ref-kv.at("tier2b_t_fuel_max_k"))
#let dr-std = drho-pcm(g4t-m8b.at("standard").at("keff_fwd"), ref-kv.at("keff_fwd"))
#let dt-std = float(g4t-m8b.at("standard").at("tier2b_t_fuel_max_k")) - float(ref-kv.at("tier2b_t_fuel_max_k"))
#let dr-fine = drho-pcm(g4t-m8b.at("fine").at("keff_fwd"), ref-kv.at("keff_fwd"))
#let dt-fine = float(g4t-m8b.at("fine").at("tier2b_t_fuel_max_k")) - float(ref-kv.at("tier2b_t_fuel_max_k"))
#let dt-m8b-std-fine = float(g4t-m8b.at("fine").at("solver_wall_s")) - float(g4t-m8b.at("standard").at("solver_wall_s"))
#let dr-ultra = drho-pcm(g4t-m8b.at("ultra").at("keff_fwd"), ref-kv.at("keff_fwd"))
#let dt-ultra-f = float(g4t-m8b.at("ultra").at("tier2b_t_fuel_max_k")) - float(ref-kv.at("tier2b_t_fuel_max_k"))
#let dt-ultra-ci = float(g4t-m8b.at("ultra").at("tier2b_t_clad_in_max_k")) - float(ref-kv.at("tier2b_t_clad_in_max_k"))
#let dt-ultra-na = float(g4t-m8b.at("ultra").at("tier2b_t_na_out_max_k")) - float(ref-kv.at("tier2b_t_na_out_max_k"))
#let max-cpu-g4-ratio = {
  let r = 0.0
  for (st, cs) in (
    ("viz_demo", cpu-stage-s(cpu-viz-meta)),
    ("eigen_demo", cpu-stage-s(cpu-eig-meta)),
    ("deplete_demo", cpu-stage-s(cpu-dep-meta)),
    ("th_demo", cpu-stage-s(cpu-th-meta)),
    ("transient_demo", cpu-stage-s(cpu-tr-meta)),
    ("kgh_bench", cpu-stage-s(cpu-kgh-meta)),
    ("m7a_scorecard", cpu-stage-s(cpu-m7a-meta)),
    ("m7b_bench", cpu-stage-s(m7b-meta)),
    ("m8a_bench", cpu-stage-s(m8a-meta)),
  ) {
    let g = float(find-suite-row(g4t-suite.at("extreme"), st).at(5))
    let q = float(cs) / g
    if q > r { r = q }
  }
  r
}

#guide-box([Tier-Selection Guidance From the G4 Pareto Curve], [
  - *`fast` (#sci(suite-total-s(g4t-suite.at("fast")), sig: 3) s 14-stage suite / #sci(g4t-m8b.at("fast").at("solver_wall_s"), sig: 3) s `M8b`):* Instant CI regression and wiring check (`Hex1 × 8L`, $#sci(dr-fast, sig: 4, plus: true) thin "pcm"$ / $#sci(dt-fast, sig: 3, plus: true) thin "K"$ coarse bias, `M8c` `S3` / `20 s` truncated BEPU).
  - *`standard` (#sci(suite-total-s(g4t-suite.at("standard")), sig: 3) s 14-stage suite / #sci(g4t-m8b.at("standard").at("solver_wall_s"), sig: 3) s `M8b`):* Quick baseline check (`Hex1 × 18L`, $#sci(dr-std, sig: 4, plus: true) thin "pcm"$ / $#sci(dt-std, sig: 3, plus: true) thin "K"$ bias, already runs the full `220,560 × 33G` core in #sci(g4t-m8b.at("standard").at("spx33g_wall_s"), sig: 3) s and full `100 s` `ULOF` `59/59` boiling BEPU).
  - *`fine` (#sci(suite-total-s(g4t-suite.at("fine")), sig: 3) s 14-stage suite / #sci(g4t-m8b.at("fine").at("solver_wall_s"), sig: 3) s `M8b`) --- Design-Sweep Knee:* Upgrading `Hex1 -> Tri(1)` and `18L` $arrow.r$ `40L` slashes `Conf1` error $#sci(calc.abs(dr-std / dr-fine), sig: 2) times$ ($#sci(dr-fine, sig: 4, plus: true) thin "pcm"$) and $T_"f,max"$ error $#sci(calc.abs(dt-std / dt-fine), sig: 2) times$ ($#sci(dt-fine, sig: 3, plus: true) thin "K"$) for only $#sci(dt-m8b-std-fine, sig: 2, plus: true) thin "s"$ in `M8b`, and locks onto the production `S21` (`Tri(1) × 40L`) `M8c` BEPU/S-curve operator.
  - *`ultra` (#sci(suite-total-s(g4t-suite.at("ultra")), sig: 3) s 14-stage suite / #sci(g4t-m8b.at("ultra").at("solver_wall_s"), sig: 3) s `M8b`) --- Production V&V Sweet Spot:* `Tri(2) × 40L` + `48+16` pin shells reaches $#sci(dr-ultra, sig: 3, plus: true) thin "pcm"$ on `Conf1`, $#sci(dt-ultra-f, sig: 2, plus: true) thin "K"$ on Tier 2b fuel peak ($#sci(dt-ultra-ci, sig: 2, plus: true) thin "K"$ on inner clad, $#sci(dt-ultra-na, sig: 2, plus: true) thin "K"$ on Na outlet), `<=` #sci(g4t-tr.at("ultra").at(5), sig: 1)% `PCQM` transient error, and exact `M4` breeding metrics at $#sci(ext-m08b-s / suite-m0-m8b-s(g4t-suite.at("ultra")), sig: 2) times$ lower deterministic `M0`--`M8b` wall time ($#sci(ext-suite-s / suite-total-s(g4t-suite.at("ultra")), sig: 2) times$ lower `14`-stage time) than `extreme`.
  - *`extreme` (#sci(suite-total-s(g4t-suite.at("extreme")), sig: 3) s 14-stage suite / #sci(g4t-m8b.at("extreme").at("solver_wall_s"), sig: 3) s `M8b`):* Authoritative archival baseline (`Tri(2) × 60L` `1,323,360` cells, `200 × 200 × 360` depletion, `4,800`-step BDF-2), still achieving up to $#sci(max-cpu-g4-ratio, sig: 3) times$ speedup over `M2 CPU (extreme)` across shared stages.
])

= Live Tier 2b GPU Benchmark Visualizations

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
