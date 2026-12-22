#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [High-Fidelity Multiphysics Simulation of #linebreak() Sodium-Cooled Fast Reactors],
  subtitle: [3D Transport & Nodal Acceleration, Full-Core Superphénix Neutronics, Fuel-Cycle Breeding, Multi-Scale Wire-Wrapped Thermal-Hydraulics & Coupled Transient Dynamics],
  doc-id: "ATOME-REPORT-01",
  short-title: "SFR Multiphysics Simulation Monograph",
  version: "v2.0",
  metadata-line: [ATOME-REPORT-01 (v2.0) · Multiphysics Simulation Results Monograph (`docs/results/` & `docs/results_gpu/`)],
  authors: ("Ugo Gosso",),
  abstract: [
    This monograph presents a unified, machine-verified multiphysics simulation study of large MOX-fueled Sodium-Cooled Fast Reactors (SFRs) typified by the $3.0 thin "GW"_"th"$ 919-assembly Superphénix core @ponomarev2022_p1 @garcia2019, executed on the pure-Rust and CUDA (`--features cuda`) *Atome* computational platform (`330` Creusot deductive proof files @denis2022 in `atome-kernel` and `39` Kani bounded model-checking harnesses @delmas2026 across the solver workspace). Organized along the physical modeling hierarchy rather than software development phases, Chapters 1--9 establish: (1) formal assurance and hardware provenance across `Extreme`-precision Apple M2 CPU and NVIDIA GPU runs; (2) fixed-source 3D Hex-Z (`Tri(14) × 200`, `1,646,400` cells) and `RZ` (`250 × 500`) #SP3 transport @gelbard1960 @brantley2000, exact discrete adjoint criticality ($k_"tol" = 1.0 times 10^(-14)$), Level 2 Trigonal-$Z$ Nodal #SP3 convergence @duerigen2012, and `1G`/`2G` `odCMFD` acceleration @zhu2016; (3) canonical 919-assembly Superphénix start-up neutronics (`Tri(2) × 60`, `1,323,360` cells), `117,493`-pin power reconstruction, 4-zone MOX / 3-zone radial blanket orificing, and continuous partial-rod cusping elimination; (4) `120-EFPD` MOX + blanket depletion and comparative `365-EFPD` OECD/NEA Oxide, Carbide, and Metallic fuel cycles @nea2016_sfr; (5) multi-scale liquid-sodium thermal-hydraulics spanning 48-ring radial `TDMA` equilibrium, Cheng--Todreas `546`-subchannel wire-wrap mixing @cheng1986, and whole-core GPU-accelerated `117,493`-pin / `237,318`-subchannel coupling; (6) stationary `KGH` reactivity balances @garcia_cervantes2019, $+1.15 thin #beff$ super-prompt-critical rod-ejection kinetics (`PCQM` @dulla2008 `Radau IIA` @hairer1996 vs. `4,800`-step `Direct BDF-2`), and multi-second Phénix above-core load-pad (`ACLP`) excursions @iaea2014_td1742; (7) warp-batched 33-group `SCP` S-curves, Wilks `95/95` coupled steady-state and `CRW`/`ULOF` transient Best-Estimate Plus Uncertainty (`BEPU`) safety envelopes @wilks1941 @glaeser2008, live 22-nuclide 33-group `JEFF-3.3` @plompen2020 (`v23 + PCHIP`, `NJOY2016.80` @macfarlane2017 `PURR` + `iwt = -4` + `ERRORR` + `OpenMC 0.15.3` @romano2015 pin recon & volume-weighted `SPH` @hebert1993) G4 `93`-replica simultaneous two-sided `95/95` Wilks i.i.d. SRS BEPU ($sigma(k) = 826 thin "pcm"$, $sigma(rho) = 787 thin "pcm"$ vs. `COMAC-V2` @archier2014 $plus.minus 756 thin "pcm"$), and high-capacity `22`-nuclide `JEFF-3.3` `93`-replica i.i.d. SRS BEPU across Tier 2b (`237,318`-subchannel / `117,493`-pin, `72.72 GiB` / `78.08 GB`, `320.0 s`) and `59`-lane concurrent execution (`61.37 GiB` / `65.90 GB`, `116.0 s`); (8) Tier 3 `Extreme` `33G` `JEFF-3.3` local explicit pin-mesh neutronics cutouts (`Tri(1) × 40L × 33G`: `300,520` and `292,120` 3D cells across `1,657`- and `1,471`-pin conformally tessellated 7-SA clusters around `SCP` and `DIMEP` heterogeneities coupled directly to subchannel TH); and (9) cross-architecture GPU vs. FP64 CPU-oracle equivalence plus the `M10` 919-assembly multi-preset (`C1D`, `CMP`, `Nominal`) continuous-energy `OpenMC 0.15.3` `C - E` benchmark on the branched 24-region `v23 + PCHIP` (`PURR` + `iwt = -4`, `current-s1`) library: raw $abs(Delta rho_"data") <= 32 thin "pcm"$ across all three unrodded Superphénix cores (`CMP +31.8`, `C1D +26.4`, `Nominal +28.5`), 3D `DGFEM-P1` $S_N$ $S_4 P_3$ total `CMP` error $+4.0 thin "pcm"$ (`+35.5 data - 31.5 solver`, $Delta k = +4.3 thin "pcm"$ vs. `1.03781 ± 8.2 pcm`), and all three `CMP` reactivity effects (`21-SCP` $-1.21\%$, Na void $+1.23\%$, Doppler $+1.32\%$) passing APOLLO3 @faure2019 gates (with the 9-state multi-seed VPS OpenMC CE pack running toward `2`--`4 pcm`). Quantitative results in Chapters 2--6 employ built-in 1-, 2-, and 33-group fast-reactor cross sections, while Chapters 7 and 8 feature our live `22`-nuclide Schema `2.0.0` `JEFF-3.3` + `OpenMC` pin-reconstruction & volume-weighted `SPH` equivalence GPU campaigns on `G4-CUDA`. Cross-hardware performance scaling and 5-tier GPU precision-Pareto studies appear in `ATOME-BENCH-01` (`main_benchmarks.pdf`), while pedagogical schematics appear in `ATOME-GUIDE-01` (`main_guide.pdf`).
  ],
  nomenclature: none,
  compact-layout: true,
  list-of-figures: true,
  chapter-pagebreaks: false,
  compact-frontmatter: true,
  chapter-banners: true,
)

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

#let cpu-prec = kv-map(csv("results/precision_config.csv"))
#let cpu-tier = cpu-prec.at("tier", default: "extreme")

#let gpu-hdr20 = (
  "sim_name", "platform", "cpu_model", "cpu_cores", "ram_gib",
  "gpu_model", "compute_backend", "build_profile", "wall_time_ms",
  "gpu_arch", "driver_version", "cuda_version", "ecc_enabled",
  "peak_vram_mib", "kernel_mem_bw_gbps", "energy_joules",
  "oracle_dk_eff_pcm", "oracle_pin_rel_err", "pcie_xfer_mib", "pcie_bw_gbps",
)

#let synth-gpu-meta(stage-name, suite-row, slot-meta) = {
  let row20 = (
    stage-name,
    slot-meta.at(1),
    slot-meta.at(2),
    slot-meta.at(3),
    slot-meta.at(4),
    slot-meta.at(5),
    suite-row.at(9),
    "release",
    str(float(suite-row.at(5)) * 1000.0),
    slot-meta.at(9),
    slot-meta.at(10),
    slot-meta.at(11),
    slot-meta.at(12),
    suite-row.at(6),
    suite-row.at(7),
    suite-row.at(8),
    "N/A",
    "N/A",
    "N/A",
    "N/A",
  )
  (gpu-hdr20, row20)
}

#let pick-fastest(stage-name, cpu-meta-rows, require-sub-csvs: false) = {
  let cpu-m = cpu-meta-rows.at(1)
  let best-ms = float(cpu-m.at(8))
  let best-slot = none
  let best-rows = cpu-meta-rows
  for s in ("h100", "g4", "a100", "l4") {
    let suite = csv("results_gpu/" + s + "/m0_m8_suite.csv")
    let prec = kv-map(csv("results_gpu/" + s + "/precision_config.csv"))
    let sub-ok = not require-sub-csvs or prec.at("preserved_sub_csvs", default: "false") == "true"
    // Restrict auto-selection to real-CMP runs (post-split schema) at >= matching precision tier.
    if suite.at(0).len() >= 8 and suite.at(0).at(7) == "kernel_mem_bw_gbps" and sub-ok and tier-rank(prec.at("tier", default: "standard")) >= tier-rank(cpu-tier) {
      let slot-meta = csv("results_gpu/" + s + "/run_meta.csv").at(1)
      for i in range(1, suite.len()) {
        let r = suite.at(i)
        if r.at(0) == stage-name and r.at(2) == "OK" {
          let gpu-ms = float(r.at(5)) * 1000.0
          if gpu-ms < best-ms and not slot-meta.at(0).starts-with("PENDING_") {
            best-ms = gpu-ms
            best-slot = s
            best-rows = synth-gpu-meta(stage-name, r, slot-meta)
          }
        }
      }
    }
  }
  (slot: best-slot, rows: best-rows)
}

#let gpu-stage-meta(slot, stage-name) = {
  let suite = csv("results_gpu/" + slot + "/m0_m8_suite.csv")
  let slot-meta = csv("results_gpu/" + slot + "/run_meta.csv").at(1)
  let picked = (gpu-hdr20, ("PENDING_" + slot, "N/A", "N/A", "0", "0", "N/A", "N/A", "release", "0", "N/A", "N/A", "N/A", "false", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"))
  for i in range(1, suite.len()) {
    let r = suite.at(i)
    if r.at(0) == stage-name and r.at(2) == "OK" {
      picked = synth-gpu-meta(stage-name, r, slot-meta)
    }
  }
  picked
}

#let viz-pick = pick-fastest("viz_demo", csv("results/viz_demo/run_meta.csv"))
#let eigen-pick = pick-fastest("eigen_demo", csv("results/eigen_demo/run_meta.csv"))
#let deplete-pick = pick-fastest("deplete_demo", csv("results/deplete_demo/run_meta.csv"))
// The TH section reads channels.csv, which only runs that keep their sub-CSVs provide.
#let th-pick = pick-fastest("th_demo", csv("results/th_demo/run_meta.csv"), require-sub-csvs: true)
#let trans-pick = pick-fastest("transient_demo", csv("results/transient_demo/run_meta.csv"))
#let kgh-pick = pick-fastest("kgh_bench", csv("results/kgh_bench/run_meta.csv"), require-sub-csvs: true)
#let spx-pick = pick-fastest("m7a_scorecard", csv("results/m7a_scorecard/spx_startup/run_meta.csv"), require-sub-csvs: true)
#let m7b-pick = pick-fastest("m7b_bench", csv("results/m7b_validation/run_meta.csv"), require-sub-csvs: true)
#let m8a-pick = pick-fastest("m8a_bench", csv("results_gpu/m8a_bench/run_meta.csv"), require-sub-csvs: true)

#let viz-meta-rows = viz-pick.rows
#let eigen-meta-rows = eigen-pick.rows
#let deplete-meta-rows = deplete-pick.rows
#let th-meta-rows = th-pick.rows
#let trans-meta-rows = trans-pick.rows
#let kgh-meta-rows = kgh-pick.rows
#let spx-meta-rows = spx-pick.rows
#let m7b-meta-rows = m7b-pick.rows
#let m8a-meta-rows = m8a-pick.rows
#let oecd-meta-rows = csv("results/m7a_scorecard/oecd_burnup/run_meta.csv")
#let phenix-meta-rows = csv("results/m7a_scorecard/phenix_crw/run_meta.csv")

#let eigen-dir = if eigen-pick.slot != none { "results_gpu/" + eigen-pick.slot + "/eigen_demo/" } else { "results/eigen_demo/" }
#let deplete-dir = if deplete-pick.slot != none { "results_gpu/" + deplete-pick.slot + "/deplete_demo/" } else { "results/deplete_demo/" }
#let th-dir = if th-pick.slot != none { "results_gpu/" + th-pick.slot + "/th_demo/" } else { "results/th_demo/" }
#let trans-dir = if trans-pick.slot != none { "results_gpu/" + trans-pick.slot + "/transient_demo/" } else { "results/transient_demo/" }
#let oecd-dir = "results/m7a_scorecard/"

#let kinetics-rows = csv(eigen-dir + "kinetics.csv")
#let breeding-rows = csv(deplete-dir + "breeding.csv")
#let ts-rows = csv(deplete-dir + "timeseries.csv")
#let th-summary = csv(th-dir + "th_summary.csv").at(1)
#let th-channels = csv("results/th_demo/channels.csv")
#let trans-summary = csv(trans-dir + "transient_summary.csv").at(1)
#let kgh-dir = if kgh-pick.slot != none { "results_gpu/" + kgh-pick.slot + "/kgh_bench/" } else { "results/kgh_bench/" }
#let kgh-summary = csv(kgh-dir + "kgh_summary.csv").at(1)
#let spx-dir = if spx-pick.slot != none { "results_gpu/" + spx-pick.slot + "/m7a_scorecard/" } else { "results/m7a_scorecard/" }
#let m7a-card = csv(spx-dir + "scorecard.csv").at(1)
#let m7a-cpu-card = csv(oecd-dir + "scorecard.csv").at(1)
#let spx-summary = csv(spx-dir + "spx_startup/spx_startup_summary.csv").at(1)
#let spx-pin-recon = csv(spx-dir + "spx_startup/spx_pin_recon_summary.csv")
#let oecd-cores = csv(oecd-dir + "oecd_burnup/oecd_cores_summary.csv")
#let phenix-summary = csv(oecd-dir + "phenix_crw/phenix_crw_summary.csv").at(1)

#let viz-meta = viz-meta-rows.at(1)
#let eigen-meta = eigen-meta-rows.at(1)
#let deplete-meta = deplete-meta-rows.at(1)
#let th-meta = th-meta-rows.at(1)
#let trans-meta = trans-meta-rows.at(1)
#let kgh-meta = kgh-meta-rows.at(1)
#let spx-meta = spx-meta-rows.at(1)
#let oecd-meta = oecd-meta-rows.at(1)
#let phenix-meta = phenix-meta-rows.at(1)
#let m7b-dir = if m7b-pick.slot != none { "results_gpu/" + m7b-pick.slot + "/m7b_bench/" } else { "results/m7b_validation/" }
#let m7b-conv-rows = csv(m7b-dir + "m7b_convergence.csv")
#let m7b-cmfd-rows = csv(m7b-dir + "m7b_cmfd_bench.csv")
#let m7b-summary = csv(m7b-dir + "m7b_summary.csv").at(1)
#let m7b-cusp-rows = csv(m7b-dir + "m7b_cusping_scurve.csv")
#let m7b-meta = m7b-meta-rows.at(1)
#let m7b-cusp-max-art = calc.max(..range(1, m7b-cusp-rows.len()).map(i => float(m7b-cusp-rows.at(i).at(5))))

#let m8a-dir = if m8a-pick.slot != none { "results_gpu/" + m8a-pick.slot + "/m8a_bench/" } else { "results_gpu/m8a_bench/" }
#let m8a-meta = m8a-meta-rows.at(1)
#let m8a-summary = csv(m8a-dir + "m8a_summary.csv").at(1)
#let m8a-zoom-rows = csv(m8a-dir + "m8a_zoom_assemblies.csv")
#let m8a-hot-row = m8a-zoom-rows.at(1)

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
#let m8b-meta-rows = csv("results_gpu/" + best-m8b-slot + "/run_meta.csv")
#let m8b-meta = m8b-meta-rows.at(1)
#let m8b-kv = kv-map(csv("results_gpu/" + best-m8b-slot + "/m8b_summary.csv"))
#let m8b-parity-rows = csv("results_gpu/" + best-m8b-slot + "/m8b_oracle_parity.csv")
#let m8b-pending = is-kv-pending(m8b-kv)

#let m8c-scurve-row = csv("results_gpu/" + best-m8b-slot + "/m8c_bench/scurve/scurve_summary.csv").at(1)
#let m8c-scurve-raw-energy = gpu-stage-meta(best-m8b-slot, "m8c_scurve").at(1).at(15)
#let m8c-scurve-energy-prorated = {
  let b-s = float(m8c-scurve-row.at(7))
  let i-s = float(m8c-scurve-row.at(6))
  m8c-scurve-raw-energy != "N/A" and (b-s + i-s) > 0.0 and b-s > 0.0 and (float(m8c-scurve-raw-energy) / b-s > 150.0)
}
#let m8c-scurve-meta-rows = {
  let raw-meta = gpu-stage-meta(best-m8b-slot, "m8c_scurve")
  let row = raw-meta.at(1)
  let b-s = float(m8c-scurve-row.at(7))
  let i-s = float(m8c-scurve-row.at(6))
  row.at(8) = str(b-s * 1000.0)
  // Older suites integrated NVML energy across both batched + independent parity passes.
  if row.at(15) != "N/A" and (b-s + i-s) > 0.0 and b-s > 0.0 {
    let e-tot = float(row.at(15))
    if e-tot / b-s > 150.0 {
      row.at(15) = str(e-tot * b-s / (b-s + i-s))
    }
  }
  (raw-meta.at(0), row)
}
#let m8c-steady-meta-rows = gpu-stage-meta(best-m8b-slot, "m8c_steady")
#let m8c-trans-meta-rows = gpu-stage-meta(best-m8b-slot, "m8c_transient")
#let m8c-scurve-meta = m8c-scurve-meta-rows.at(1)
#let m8c-steady-meta = m8c-steady-meta-rows.at(1)
#let m8c-trans-meta = m8c-trans-meta-rows.at(1)
#let m8c-steady-rows = csv("results_gpu/" + best-m8b-slot + "/m8c_bench/steady/summary.csv")
#let m8c-steady-nom = csv("results_gpu/" + best-m8b-slot + "/m8c_bench/steady/nominal.csv").at(1)
#let m8c-crw-rows = csv("results_gpu/" + best-m8b-slot + "/m8c_bench/transient_crw/summary.csv")
#let m8c-ulof-rows = csv("results_gpu/" + best-m8b-slot + "/m8c_bench/transient_ulof/summary.csv")
#let m9-dir = "results_gpu/g4/m9_bench/"
#let m9-raw-meta = csv(m9-dir + "run_meta.csv")
#let m9-meta-rows = {
  let row = m9-raw-meta.at(1)
  row.at(16) = "N/A"
  row.at(18) = "N/A"
  row.at(19) = "N/A"
  (m9-raw-meta.at(0), row)
}
#let m9-meta = m9-meta-rows.at(1)
#let m9-summary-rows = csv(m9-dir + "m9_summary.csv")
#let m9-a = m9-summary-rows.at(1)
#let m9-b = m9-summary-rows.at(2)
#let m9-sa-a-rows = csv(m9-dir + "m9_ring4_scp_7sa_sa_comparison.csv")
#let m9-sa-b-rows = csv(m9-dir + "m9_outer_scp_dimep_7sa_sa_comparison.csv")
#let jeff33-summary = csv("results_gpu/g4/m8c_jeff33/m8c_summary.csv").at(1)
#let jeff33-nom = csv("results_gpu/g4/m8c_jeff33/steady/nominal.csv").at(1)
#let jeff33-rows = csv("results_gpu/g4/m8c_jeff33/steady/summary.csv")
#let jeff33-manifest = json("results_gpu/g4/m8c_jeff33/manifest.json")
#let jeff33-k-nom = float(jeff33-nom.at(0))
#let jeff33-sigma-rho-pcm = float(jeff33-summary.at(5)) / (jeff33-k-nom * jeff33-k-nom)
#let g4-slot-meta = csv("results_gpu/g4/run_meta.csv").at(1)
#let jeff33-meta-rows = (
  gpu-hdr20,
  (
    "m8c_jeff33",
    g4-slot-meta.at(1),
    g4-slot-meta.at(2),
    g4-slot-meta.at(3),
    g4-slot-meta.at(4),
    g4-slot-meta.at(5),
    "CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition sm_120)",
    "release",
    str(float(jeff33-summary.at(3)) * 1000.0),
    g4-slot-meta.at(9),
    g4-slot-meta.at(10),
    g4-slot-meta.at(11),
    g4-slot-meta.at(12),
    "N/A",
    "N/A",
    "N/A",
    "N/A",
    "N/A",
    "N/A",
    "N/A",
  ),
)
#let hero-a-tel = csv("results_gpu/g4/g4_hero/regime_a/g4_hero_telemetry.csv").at(1)
#let hero-b-tel = csv("results_gpu/g4/g4_hero/regime_b/g4_hero_telemetry.csv").at(1)
#let hero-a-par = csv("results_gpu/g4/g4_hero/regime_a/parity_check.csv").at(1)
#let hero-b-par = csv("results_gpu/g4/g4_hero/regime_b/parity_check.csv").at(1)
#let hero-a-rows = csv("results_gpu/g4/g4_hero/regime_a/summary.csv")
#let hero-b-rows = csv("results_gpu/g4/g4_hero/regime_b/summary.csv")
#let hero-a-nom = csv("results_gpu/g4/g4_hero/regime_a/nominal.csv").at(1)
#let hero-b-nom = csv("results_gpu/g4/g4_hero/regime_b/nominal.csv").at(1)
#let hero-a-vram-mib = str(float(hero-a-tel.at(14)) * 1024.0)
#let hero-b-vram-mib = str(float(hero-b-tel.at(14)) * 1024.0)
#let synth-hero-meta(stage-name, tel, vram-mib) = (
  gpu-hdr20,
  (
    stage-name,
    g4-slot-meta.at(1),
    g4-slot-meta.at(2),
    g4-slot-meta.at(3),
    g4-slot-meta.at(4),
    g4-slot-meta.at(5),
    "CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition sm_120)",
    "release",
    str(float(tel.at(18)) * 1000.0),
    g4-slot-meta.at(9),
    g4-slot-meta.at(10),
    g4-slot-meta.at(11),
    g4-slot-meta.at(12),
    vram-mib,
    "N/A",
    "N/A",
    "N/A",
    "N/A",
    "N/A",
    "N/A",
  ),
)
#let hero-a-meta-rows = synth-hero-meta("m8c_g4_hero_regime_a", hero-a-tel, hero-a-vram-mib)
#let hero-b-meta-rows = synth-hero-meta("m8c_g4_hero_regime_b", hero-b-tel, hero-b-vram-mib)
#let m10-rows = csv("results_gpu/g4/m10_ce/spx_ce_summary.csv")
#let m10-cross = csv("results_gpu/g4/m10_ce/spx_ce_cross_presets.csv")
#let m10-meta-json = json("results_gpu/g4/m10_ce/deck_meta.json")
#let m10-wall-s = float(m10-rows.at(1).at(25)) + float(m10-rows.at(2).at(25)) + float(m10-rows.at(3).at(25))
#let m10-meta-rows = (
  gpu-hdr20,
  (
    "m10_spx_ce",
    g4-slot-meta.at(1),
    g4-slot-meta.at(2),
    g4-slot-meta.at(3),
    g4-slot-meta.at(4),
    g4-slot-meta.at(5),
    "CUDA (NVIDIA RTX PRO 6000 Blackwell Server Edition sm_120)",
    "release",
    str(m10-wall-s * 1000.0),
    g4-slot-meta.at(9),
    g4-slot-meta.at(10),
    g4-slot-meta.at(11),
    g4-slot-meta.at(12),
    "N/A",
    "N/A",
    "N/A",
    "N/A",
    "N/A",
    "N/A",
    "N/A",
  ),
)

#let has-output-row(rows, key) = {
  let found = false
  for i in range(1, rows.len()) {
    if rows.at(i).at(0) == key { found = true }
  }
  found
}

#let find-output-row(rows, key) = {
  let out = rows.at(1)
  for i in range(1, rows.len()) {
    if rows.at(i).at(0) == key { out = rows.at(i) }
  }
  out
}

#let hero-a-k-row = find-output-row(hero-a-rows, "k_hot")
#let hero-b-k-row = find-output-row(hero-b-rows, "k_hot")
#let hero-a-k-nom = float(hero-a-nom.at(0))
#let hero-b-k-nom = float(hero-b-nom.at(0))
#let hero-a-sigma-k-pcm = float(hero-a-k-row.at(4)) * 1.0e5
#let hero-b-sigma-k-pcm = float(hero-b-k-row.at(4)) * 1.0e5
#let hero-a-sigma-rho-pcm = hero-a-sigma-k-pcm / (hero-a-k-nom * hero-a-k-nom)
#let hero-b-sigma-rho-pcm = hero-b-sigma-k-pcm / (hero-b-k-nom * hero-b-k-nom)

#let spearman-of(rows, output-key, param-name) = {
  let hdr = rows.at(0)
  let row = find-output-row(rows, output-key)
  let col = "spearman_" + param-name
  let val = "0.0"
  for j in range(hdr.len()) {
    if hdr.at(j) == col { val = row.at(j) }
  }
  val
}

#let top-spearman(rows, row) = {
  let hdr = rows.at(0)
  let best-name = "none"
  let best-val = 0.0
  for j in range(hdr.len()) {
    let h = hdr.at(j)
    if h.starts-with("spearman_") {
      let v = float(row.at(j))
      if calc.abs(v) >= calc.abs(best-val) {
        best-val = v
        best-name = h.trim("spearman_", at: start)
      }
    }
  }
  [#raw(best-name) (#sci(str(best-val), sig: 3))]
}

#let sec-nz = int(int(m7b-summary.at(20)) / (int(m7b-summary.at(19)) * 24))
#let sec-hex1-cells = int(m7b-summary.at(19)) * sec-nz
#let sec-tri1-cells = int(m7b-summary.at(19)) * 6 * sec-nz
#let cont-nz = int(int(m7b-summary.at(63)) / (int(m7b-summary.at(19)) * 6))
#let cont-cells = int(m7b-summary.at(63))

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

#let sym-gpu = text(fill: rgb("#1d4ed8"), weight: "bold")[◆]
#let sym-cpu = text(fill: rgb("#d97706"), weight: "bold")[●]
#let gpu-profile-tag = upper(best-m8b-slot) + "-CUDA"

#let hw-strip(rows, tag: none) = {
  let hdr = rows.at(0)
  let m = rows.at(1)
  let has-split = hdr.len() >= 15 and hdr.at(14) == "kernel_mem_bw_gbps"
  let is-gpu = m.len() >= 18 and m.at(9) != "N/A"
  let gpu-tag = if tag != none { tag } else { gpu-profile-tag }
  let accent = if is-gpu { rgb("#1d4ed8") } else { rgb("#d97706") }
  block(
    width: 100%,
    inset: (x: 8pt, y: 4.5pt),
    above: 3.5pt,
    below: 5pt,
    radius: 3pt,
    fill: luma(248),
    stroke: (left: 2.5pt + accent, rest: 0.5pt + luma(210)),
    text(size: 7.9pt)[
      #if is-gpu [#sym-gpu *#gpu-tag*] else [#sym-cpu *M2-CPU*]
      · *Solver:* #sci(str(float(m.at(8)) / 1000.0), sig: 3) s
      #if is-gpu [
        #if m.at(13) != "N/A" [ · *VRAM:* #sci(m.at(13), sig: 3) MiB]
        #if m.at(14) != "N/A" [ · *#if has-split [Kernel BW] else [PCIe BW]:* #sci(m.at(14), sig: 3) GB/s]
        #if has-split and m.len() >= 20 and m.at(19) != "N/A" [ · *PCIe:* #sci(m.at(18), sig: 3) MiB (#sci(m.at(19), sig: 3) GB/s)]
        #if m.at(15) != "N/A" [ · *Energy:* #sci(m.at(15), sig: 3) J]
        #if m.at(16) != "N/A" [ · *Oracle* $Delta k$: #sci(m.at(16), sig: 3) pcm]
      ]
    ],
  )
}

#show figure.where(kind: image): set figure(placement: auto)
#show figure.caption: set block(breakable: false, sticky: true)
#set table.header(repeat: true)
#show figure: set block(above: 6.5pt, below: 6.5pt)
#set place(clearance: 8pt)
#set table(inset: (x: 4.5pt, y: 3.3pt))

= Computational Methodology, Formal Assurance & Provenance

Rigorous simulation of a $3.0 thin "GW"_"th"$-class Sodium-Cooled Fast Reactor requires coupling steep fast-spectrum leakage gradients, heterogeneous blanket plutonium breeding, wire-wrapped subassembly thermal-hydraulics, and nonlinear reactivity feedback over timescales spanning milliseconds to years. This monograph documents the physical behavior, numerical convergence, and conservation accuracy obtained by *Atome* (`service_b/`), automatically selecting the fastest verified real-CMP execution at matching precision tier (`Extreme`) per study across Apple M2 CPU (`docs/results/` and `docs/results_gpu/m8a_bench/`) and NVIDIA CUDA (`--features cuda`) runs (`docs/results_gpu/`, currently pairing #raw(best-m8b-slot) GPU where faster and Apple M2 CPU on host-bound studies).

Every core numerical kernel satisfies formal software assurance prior to physical validation: Creusot deductive verification @denis2022 passes across `Proved (330 files)` in `atome-kernel` (`C1`--`C47`, including `C19`/`C20` `LHS` @mckay1979 / Wilks @wilks1941 UQ, `C32` stall-aware stopping, `C33`--`C35` Tier 3 variable-partition CSR aggregation, pin-cutout geometry/3D indexing with area & nuclide conservation, conformal 1D flat-interface interval overlay, `C36` batched pointer extents, `C37` 4D Bondarenko PCHIP lookup, `C38` HDF5 FFI schema bounds, `C39` sparse CRAM-LU pivot/triangular CSR bounds, `C40` kinetics exponential-differencing partition of unity, `C41` `Sn`/`SPH` indexing & positivity, and `C42`--`C47` tensor/Ozaki/PAV/codec/screening/shared-base bounds), complemented by `39` Kani bounded model-checking harnesses @delmas2026 (`37` in `atome-kernel` and `2` in `atome-data`). Quantitative inputs span built-in 1-, 2-, and 33-group fast-reactor cross sections alongside live Schema `2.0.0` `JEFF-3.3` @plompen2020 (`22`-nuclide full inventory + `NJOY2016.80` @macfarlane2017 `GENDF`/`ERRORR` + `OpenMC 0.15.3` @romano2015 pin form factors & volume-weighted `SPH` @hebert1993) executions on `G4-CUDA` in both Chapter 7 (`93`-replica steady BEPU) and Chapter 8 (`Extreme` Tier 3 explicit pin cutouts). Continuous physical observables in tables use normalized scientific notation with coherent precision: `7` significant figures for multiplication factors #keff (resolving sub-pcm reactivity), `5` significant figures for breeding ratio #BR, heavy-metal mass, and reactivity defects, `4` significant figures for kinetics, fluxes, temperatures, pressures, strains, and feedback/transient observables, and `3` significant figures for wall-clock timings, memory capacity, and machine-precision residuals; discrete counts remain exact integers.

To regenerate all local baseline assets and compile the monograph suite from the repository root:

```zsh
make report-assets PRECISION=extreme
make m8a-bench PRECISION=extreme OUT_DIR=docs/results_gpu
make docs-bench
```

#definition([Multi-Scale Physical Modeling Hierarchy])[
  - *Spatial Transport & Nodal Methods (Chapter 2):* Fixed-source 3D Hex-Z (`Tri(14) × 200` = `1,646,400` cells) and isotropic `RZ` (`250 × 500` = `125,000` cells) #SP3 transport; 2-group 3D Hex-Z forward criticality (`Tri(14) × 200`, $k_"tol" = 1.0 times 10^(-14)$), transposed discrete adjoint (#keffAdj), and point-kinetics parameters (#beff, #LambdaGen); plus Level 2 Trigonal-$Z$ Nodal #SP3 convergence and `1G`/`2G` `odCMFD` acceleration across `2G` (`307`-SA) and `33G` `ECCO-33` (`91`-SA and `919`-SA) cores.
  - *Full-Core 3D Neutronics & Pin Reconstruction (Chapter 3):* Canonical `919`-assembly Superphénix start-up physics (`Tri(2) × 60` = `1,323,360` cells, `Conf1`/`Conf2`, exact $C_3$ sector symmetry, $K_D$, Na void), `117,493`-pin power reconstruction over `941` explicit 64-shell `TDMA` pins with 4-zone MOX / 3-zone blanket orificing, 21-point `21-SCP` bank S-curve, `Tri(2)` / `80L` `Tri(1)` fine-mesh nodal reconciliation, and 101-point bilinear rod-cusping elimination.
  - *Fuel-Cycle Depletion & Breeding (Chapter 4):* Coupled $200 times 200$ `RZ` 120-EFPD MOX core plus depleted-$attach("U", tl: 238)$ blanket cycle (`360` third-order `LE/QI` + `CRAM-16` `IPF` steps) and comparative 365-EFPD OECD/NEA Oxide, Carbide, and Metallic SFR fuel cycles on a commensurate `140 × 140 RZ` mesh (`180` steps).
  - *Multi-Scale Liquid-Sodium Thermal-Hydraulics (Chapter 5):* Core-wide $48 times 1000$ `RZ` common-plenum flow splitting with 200-shell radial `TDMA` pins ($1.0 thin "GW"_"th"$, Anderson vs. Picard); standalone `546`-subchannel Cheng--Todreas wire-wrap mixing and #m8a-summary.at(11)-assembly limiting zoom (#m8a-summary.at(13) subchannels, #m8a-summary.at(12) explicit pins); and whole-core GPU-accelerated `220,560 × 33G` `1G-odCMFD`, batched `CRAM-16`, and full `117,493`-pin / `237,318`-subchannel coupled thermal-hydraulics.
  - *Reactivity Feedbacks & Coupled Transients (Chapter 6):* Stationary 4-state `KGH` perturbation balance on the 48-ring `RZ` core (`w_pad = 0.0` for Superphénix); 100-step null transient plus calibrated $+1.15 thin #beff$ super-prompt-critical rod ejection (`16 × 40 RZ`, `80`-shell pins, `PCQM` `Radau IIA` + `23`-group `ANSI/ANS-5.1` decay heat vs. `4,800`-step `Direct BDF-2` with Schur-complement Robin TH); and multi-second Superphénix `-25 pcm` `NRI` macro-step relaxation plus Phénix EOL `CRW` transients comparing active vs. disabled `ACLP` flowering.
  - *Uncertainty Quantification & BEPU Safety Envelopes (Chapter 7):* Warp-batched 21-point `Tri(1) × 40L × 33G` `SCP` control-rod S-curve, 93-replica Wilks `95/95` i.i.d. SRS coupled steady-state BEPU across built-in and live 33-group `JEFF-3.3` (`NJOY2016.80` `MF=31/33/35` + `OpenMC 0.15.3`) uncertainties, and 93-replica `100 s` `CRW` / `ULOF` transient fan charts with Spearman rank-correlation drivers.
  - *Local Explicit Pin-Mesh Neutronics Cutout (Chapter 8):* `Extreme`-tier (`Tri(1) × 40L × 33G` `JEFF-3.3`) conformal Voronoi pin-cell and pin-matched hexcan-rim tessellation embedded inside `7`-assembly Superphénix CMP cutout clusters (`1,657` pins around Ring-4 `SCP` and `1,471` pins/rods around outer `SCP` + `85`-rod `DIMEP` heterogeneities), solved by GPU variable-partition `1G-odCMFD`, discrete adjoint #keffAdj, and direct pin-by-pin `SubchannelThModel` Picard coupling.
  - *Cross-Architecture Verification (Chapter 9):* 4-suite SHA-256 FP64 CPU-oracle equivalence (`SpMV`, `f32` preconditioning, 919-SA `Conf1` + `117,493`-pin reconstruction, batched `CRAM-16`, and whole-core subchannel TH) and quantitative monograph synthesis.
]

#let cpu-ref-meta = csv("results/th_demo/run_meta.csv").at(1)

#block(
  width: 100%,
  breakable: false,
  inset: (x: 8pt, y: 5pt),
  above: 4pt,
  below: 6pt,
  radius: 3pt,
  fill: luma(248),
  stroke: (left: 2.5pt + luma(90), rest: 0.5pt + luma(210)),
  text(size: 8.1pt)[
    *Execution Hardware Legend (Referenced Throughout Monograph):*
    - #sym-gpu *GPU* (#raw(gpu-profile-tag)): #m8b-meta.at(1) · #m8b-meta.at(2) (#m8b-meta.at(3) threads, #sci(m8b-meta.at(4), sig: 3) GiB RAM) · #m8b-meta.at(5) (Arch #m8b-meta.at(9), Driver #m8b-meta.at(10) / CUDA #m8b-meta.at(11), ECC #m8b-meta.at(12)) · CUDA (`release`).
    - #sym-cpu *CPU* (`M2-CPU`): #cpu-ref-meta.at(1) · #cpu-ref-meta.at(2) (#cpu-ref-meta.at(3) threads, #sci(cpu-ref-meta.at(4), sig: 3) GiB RAM) · #cpu-ref-meta.at(6) (`release`).
  ],
)

#let provenance-studies = (
  ([Fixed-Source Spatial #SP3], viz-pick.slot, viz-meta),
  ([3D Criticality & Discrete Adjoint], eigen-pick.slot, eigen-meta),
  ([120-EFPD MOX & Blanket Depletion], deplete-pick.slot, deplete-meta),
  ([Core-Wide Multi-Channel TH], th-pick.slot, th-meta),
  ([Prompt-Critical Rod Ejection], trans-pick.slot, trans-meta),
  ([Stationary KGH Feedbacks], kgh-pick.slot, kgh-meta),
  ([Superphénix 3D Start-Up Core], spx-pick.slot, spx-meta),
  ([OECD/NEA 3-Core Fuel Cycles], none, oecd-meta),
  ([Superphénix NRI & Phénix CRW], none, phenix-meta),
  ([Nodal #SP3 & odCMFD Study], m7b-pick.slot, m7b-meta),
  ([546-Subchannel Limiting Zoom], m8a-pick.slot, m8a-meta),
  ([Full-Core GPU 117k-Pin Suite], best-m8b-slot, m8b-meta),
  ([33G Warp-Batched SCP S-Curve], best-m8b-slot, m8c-scurve-meta),
  ([93-Replica Coupled Steady BEPU], best-m8b-slot, m8c-steady-meta),
  ([93-Replica JEFF-3.3 33G BEPU (G4)], "g4", jeff33-meta-rows.at(1)),
  ([G4 Hero Tier 2b 33G BEPU (32L × 3B)], "g4", hero-a-meta-rows.at(1)),
  ([G4 Hero 59-Lane 33G BEPU (59L × 2B)], "g4", hero-b-meta-rows.at(1)),
  ([93-Replica CRW & ULOF Transient BEPU], best-m8b-slot, m8c-trans-meta),
  ([Tier 3 JEFF-3.3 33G Pin Cutout (G4)], "g4", m9-meta),
  ([M10 919-SA Multi-Preset & OpenMC CE (G4)], "g4", m10-meta-rows.at(1)),
)

#[
  #show figure.where(kind: table): set block(breakable: true)
  #figure(
    kind: table,
    block[
      #set text(size: 8.0pt)
      #set table(inset: (x: 5pt, y: 2.7pt))
      #table(
        columns: (0.30fr, 1.95fr, 0.82fr, 0.88fr, 0.66fr),
        align: (center, left, right, right, right),
        table.header(
          [*HW*], [*Physics Study*], [*Peak VRAM (MiB)*], [*Kernel BW (GB/s)*], [*Solver (s)*],
        ),
        ..for item in provenance-studies {
          let label = item.at(0)
          let slot = item.at(1)
          let m = item.at(2)
          let pend = m.at(0).starts-with("PENDING_")
          let sym = if slot == none { sym-cpu } else { sym-gpu }
          (
            sym,
            label,
            if m.len() >= 14 and m.at(13) != "N/A" { [#sci(m.at(13), sig: 3)] } else { [—] },
            if m.len() >= 15 and m.at(14) != "N/A" { [#sci(m.at(14), sig: 3)] } else { [—] },
            if pend { [_Pending_] } else { [#sci(str(float(m.at(8)) / 1000.0), sig: 3)] },
          )
        },
      )
    ],
    caption: [Fastest verified real-CMP execution at matching `Extreme` precision per study (Chapters 2--8): #sym-gpu denotes #raw(gpu-profile-tag) (`docs/results_gpu/g4/`) and #sym-cpu denotes `M2-CPU` (`docs/results/`) as defined in the hardware legend above. A dash (`—`) denotes CPU execution, host-orchestrated / non-bandwidth-instrumented GPU stages, or standalone `m8c-bench-gpu` (`JEFF-3.3` BEPU) which omits NVML/CUPTI VRAM and bandwidth counters. Formal assurance gate: Creusot `Proved (330 files, C1--C47)`, `39` Kani harnesses (`37` `atome-kernel` + `2` `atome-data`), and `111/111` `CheckedLaunch` CUDA descriptors.],
  ) <tab:provenance>
]

= Multi-Group Neutron Transport, Discrete Adjoint & Nodal Acceleration

== Fixed-Source Multi-Dimensional #SP3 Spatial Transport

#hw-strip(viz-meta-rows)

Two heterogeneous fixed-source problems exercise the unified FVM-#SP3 discretization on both extruded 3D hexagonal wedges (`7` hex assemblies subdivided at `Tri(14)` $times 200$ axial layers $=$ `1,646,400` cells, $approx 0.43 thin "cm"$ centroid spacing, $Delta z = 0.50 thin "cm"$, `8,232` midplane triangles; central MOX driver ringed by outer blanket) and an ultra-fine $250 times 500$ cylindrical `RZ` mesh (`125,000` cells at isotropic $0.20 thin "cm" times 0.20 thin "cm"$ resolution; inner core cylinder surrounded by radial and axial reflectors). As expected physically, the scalar flux $phi_0$ peaks smoothly in the central fissile region (@fig:transport-hex left, @fig:transport-rz left, and @fig:transport-radial), whereas the second-order angular transport moment $phi_2$ localizes sharply along material discontinuities and external vacuum boundaries where $P_1$ diffusion breaks down (@fig:transport-hex right and @fig:transport-rz right).

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/viz_demo/hexz_midplane_phi0.svg", width: 100%),
    image("results/viz_demo/hexz_midplane_phi2.svg", width: 100%),
  ),
  caption: [3D Hex-Z midplane (`Tri(14)` sub-mesh, `8,232` triangles, isotropic 1:1 axes) scalar flux $phi_0$ (left) and anisotropic transport correction $phi_2$ (right, zero-centered `RdBu`). Heavy black lines mark assembly material zone boundaries.],
) <fig:transport-hex>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/viz_demo/rz_phi0_heatmap.svg", width: 100%),
    image("results/viz_demo/rz_phi2_heatmap.svg", width: 100%),
  ),
  caption: [2D cylindrical `RZ` longitudinal maps ($250 times 500$, exact $0.20 thin "cm" times 0.20 thin "cm"$ cells) of scalar flux $phi_0(r, z)$ (left) and boundary/interface-driven #SP3 second moment $phi_2(r, z)$ (right).],
) <fig:transport-rz>

#figure(
  image("results/viz_demo/radial_flux.svg", width: 54%),
  caption: [Midplane radial scalar flux profile $phi_0(r, z_"mid")$ (`250` radial points at $Delta r = 0.20 thin "cm"$) extracted from the $250 times 500$ `RZ` solve.],
) <fig:transport-radial>

== Three-Dimensional Criticality, Adjoint Importance & Kinetics Parameters

#hw-strip(eigen-meta-rows)

A 2-group `TransportSP3` forward and transposed discrete adjoint solve is executed in `Extreme` mode ($k_"tol" = 1.0 times 10^(-14)$) on a `7`-hex (`Tri(14)` $times 200$ axial layers $=$ `1,646,400` wedge cells, $approx 0.43 thin "cm"$ centroid spacing, $Delta z = 0.60 thin "cm"$, $120 thin "cm"$ active height, pitch $18 thin "cm"$) heterogeneous core normalized to $P_"th" = 3.0 thin "GW"_"th"$. Concentrating full $3.0 thin "GW"_"th"$ plant power into a single 7-assembly sub-core yields a central peak power density near $1.17 times 10^5 thin "W/cm"^3$ (compared against $100$--$500 thin "W/cm"^3$ across a full Superphénix core). Exact discrete transpose parity ($cal(M)^T, cal(F)^T$) yields machine-tight forward--adjoint eigenvalue agreement and adjoint-weighted point-kinetics parameters (@tab:kinetics, @fig:eigen-flux-adj, @fig:eigen-power-axial).

#let kr = kinetics-rows.at(1)
#figure(
  kind: table,
  block(breakable: false)[
    #table(
      columns: (1.6fr, 1.15fr, 1.25fr),
      align: (left, right, left),
      table.header([*Observable*], [*Value*], [*Notes / Gate*]),
      [Forward criticality #keff], [#sci(kr.at(0), sig: 7)], [2-group `HexZ` `TransportSP3`],
      [Discrete adjoint #keffAdj], [#sci(kr.at(1), sig: 7)], [Transposed $(cal(M)^T, cal(F)^T)$],
      [Adjoint mismatch $abs(#keffAdj - #keff)$ (pcm)], [#sci(kr.at(2), sig: 4)], [Verification gate $< 1.0 times 10^(-11)$ abs.],
      [Effective delayed fraction #beff (pcm)], [#sci(kr.at(3), sig: 4)], [Adjoint-weighted #beff],
      [Prompt generation time #LambdaGen (s)], [#sci(kr.at(4), sig: 4)], [Adjoint $1 \/ v_g$ weighting],
      [Normalized thermal power $P_"th"$ (W)], [#sci(kr.at(5), sig: 4)], [Superphénix thermal scale],
    )
  ],
  caption: [Forward criticality, discrete adjoint, and point-kinetics observables from #raw("docs/" + eigen-dir + "kinetics.csv").],
) <tab:kinetics>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/eigen_demo/hexz_midplane_phi0_g0.svg", width: 100%),
    image("results/eigen_demo/hexz_midplane_adj0_g0.svg", width: 100%),
  ),
  caption: [3D Hex-Z midplane fast-group ($g = 1$) forward scalar flux #phi0g(1) (left, `Viridis`) and discrete adjoint importance $phi_(0,1)^dagger$ (right, `Plasma`).],
) <fig:eigen-flux-adj>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    align: horizon,
    image("results/eigen_demo/hexz_midplane_power.svg", width: 100%),
    image("results/eigen_demo/axial_flux.svg", width: 100%),
  ),
  caption: [$3.0 thin "GW"_"th"$-normalized Hex-Z midplane fission power density (`Tri(14)`, `8,232` triangles, left, `Inferno`) and `200`-layer ($Delta z = 0.60 thin "cm"$) axial layer-averaged fast scalar flux profile $chevron.l phi_(0,1) chevron.r (z)$ (right).],
) <fig:eigen-power-axial>

== Trigonal-$Z$ Nodal #SP3 Convergence & Coarse-Mesh (`odCMFD`) Acceleration

#hw-strip(m7b-meta-rows)

Higher-order nodal transport and coarse-mesh acceleration address the computational cost of 3D multi-group fast-reactor cores without sacrificing conservation or adjoint fidelity. The solver combines: (1) a CMFD-accelerated Level 2 Trigonal-$Z$ Nodal Expansion Method (`TrigonalNemSolver` @duerigen2012, zero-alloc `BiCgStab`, `use_cmfd_accel: true`, and `NodalAxisMode::{Full3d, AxialOnly, RadialOnly}`) uniting analytical 1D #SP3 two-node hyperbolic plus quadratic polynomial solutions, Nonlinear Nodal-Equivalence Iteration (`NLI` via $hat(D)$), quadratic transverse leakage, and exact algebraic discrete transpose adjoints (`< 1.0e-6 pcm`); and (2) 1-group and 2-group Optimally Damped Coarse-Mesh Finite Difference (`odCMFD` @zhu2016) acceleration (`1G-CMFD` / `2G-CMFD`) atop multi-group #SP3/`P1` sweeps, verified against Creusot `C24`--`C28` invariants (`atome_kernel::{nodal, axial, slab, aggregate, damping}`). The `NLI` loop releases its $hat(D)$ under-relaxation ($omega = 0.5 arrow.r 1$) once the nodal current residual falls below $10^(-3)$, roughly halving nodal updates without altering the converged #keff fixed point. Meanwhile, `odCMFD` prolongation enforces the `C28` damping ladder ($omega in {1, 1\/2, 1\/4, 1\/8}$, halved after a fission-source spike and restored every second cycle, accepting convergence only on an $omega = 1$ step) with hexagon block aggregation (`C27`) and slab-parallel `ILU(0)` sweeps (`C26`).

On a `7`-hex `Tri(1)` heterogeneous 3D core (`MOX` driver, upper/lower blankets, and perimeter `B4C` absorber), sweeping active and blanket axial planes proportionally at $N_z^"act" \/ N_z^"blk" = 4$ (`(6,1)` upwards to `(30,7)`) against `180`-plane `(120, 30)` `Tri(1)` and fine radial `Tri(4)` (`120,960`-cell) `FVM-SP3` / `NEM` references confirms smooth, monotonic multi-fold axial and radial error reduction (@tab:nodal-conv, @fig:nodal-conv). On homogeneous 3D bare-core verification, `TrigonalNemSolver` attains Richardson convergence orders $p = 3.54$ (`SP3` DirichletZero), $p = 3.57$ (`P1` DirichletZero), and $p = 3.84$ (`P1` Albedo `0.0`), with `4.30x` axial error reduction at `8` planes under `SP3` Albedo `0.0` (`15.91` vs. `68.47 pcm` for `FVM`).

#figure(
  kind: table,
  block[
    #set text(size: 7.2pt)
    #set table(inset: (x: 2.2pt, y: 3.1pt))
    #table(
      columns: (0.56fr, 0.44fr, 1.24fr, 1.24fr, 0.90fr, 0.90fr, 0.84fr, 0.90fr, 0.90fr, 0.84fr),
      align: (right, right, right, right, right, right, right, right, right, right),
      table.header(
        [*$N_z^"act"\/"tot"$*], [*Cells*], [*`FVM` #keff*], [*`NEM` #keff*], [*`FVM` ax. (pcm)*], [*`NEM` ax. (pcm)*], [*Ax. Red. ($times$)*], [*`FVM` Ref (pcm)*], [*`NEM` Ref (pcm)*], [*Ref Red. ($times$)*],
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
  caption: [7-hex `Tri(1)` 3D #SP3 proportional blanket refinement sweep (`m7b_convergence.csv`) comparing Level 1 `FVM-SP3` and Level 2 `TrigonalNemSolver` against `180`-plane (`(120,30)`) `Tri(1)` axial and fine radial `Tri(4)` (`120,960`-cell `FVM` + `NEM`) reference eigenvalues. Reported pcm discrepancies here are eigenvalue shifts $abs(Delta k) times 10^5$ (unlike reactivity shifts $Delta rho = (1\/k_1 - 1\/k_2) times 10^5$ in @tab:spx-nodal, differing by $1\/k^2 approx 6 times$ at $k approx 0.41$). Plane and cell counts are exact discrete integers.],
) <tab:nodal-conv>

#figure(
  image("results/m7b_validation/m7b_nem_vs_fvm_convergence.svg", width: 54%),
  caption: [Proportional axial/blanket refinement convergence of Level 2 Trigonal-$Z$ `NEM` vs. Level 1 `FVM-SP3` against `180`-plane `Tri(1)` and `Tri(4)` references on the 7-hex `Tri(1)` core (`results/m7b_validation/m7b_nem_vs_fvm_convergence.svg`).],
) <fig:nodal-conv>

Pairing fine-group #SP3 transport sweeps with `1G-CMFD` or `2G-CMFD` (`fast_split = 11` on `ECCO-33` @rimpault2002) preserves exact fixed-point eigenvalues ($abs(Delta #keff) < 1.0 times 10^(-11)$ at tightened verification tolerances $k_"tol" = 1.0 times 10^(-10)$, $"fiss_tol" = 1.0 times 10^(-9)$) across `2G-HexZ` (`307`-hex $times 6$), `ECCO-33-HexZ` (`91`-hex $times 6$), and full 919-assembly `SPX-919-33G` (`16,542` cells $times$ `33` groups, $#keff = #sci(m7b-cmfd-rows.at(7).at(4), sig: 7)$) (@tab:cmfd, @fig:cmfd-speedup). On `SPX-919-33G`, `1G-CMFD` cuts fine sweeps by #sci(m7b-cmfd-rows.at(8).at(9), sig: 3)-fold (#m7b-cmfd-rows.at(7).at(8) $->$ #m7b-cmfd-rows.at(8).at(8)) and converges cleanly to $abs(Delta #keff) = #sci(m7b-cmfd-rows.at(8).at(5), sig: 3)$ ($L_2 = #sci(m7b-cmfd-rows.at(8).at(6), sig: 3)$) in $#sci(float(m7b-cmfd-rows.at(8).at(10)) / 1000, sig: 3) thin "s"$ (#sci(m7b-cmfd-rows.at(8).at(11), sig: 3)-fold wall speedup), while `2G-CMFD` (with symmetric backward-sweep `SBGS`, stabilized local `ILU(0)`, and adaptive coarse tolerance) cuts sweeps by #sci(m7b-cmfd-rows.at(9).at(9), sig: 3)-fold (#m7b-cmfd-rows.at(7).at(8) $->$ #m7b-cmfd-rows.at(9).at(8)) in $#sci(float(m7b-cmfd-rows.at(9).at(10)) / 1000, sig: 3) thin "s"$ ($abs(Delta #keff) = #sci(m7b-cmfd-rows.at(9).at(5), sig: 3)$).

#figure(
  kind: table,
  block[
    #set text(size: 7.2pt)
    #set table(inset: (x: 2.2pt, y: 3.1pt))
    #table(
      columns: (0.94fr, 0.30fr, 0.50fr, 0.76fr, 1.22fr, 0.96fr, 0.96fr, 0.54fr, 0.80fr, 0.84fr, 0.80fr),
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
  caption: [Baseline `Wielandt` vs. `1G-CMFD` and `2G-CMFD` #SP3 eigenvalue convergence, sweep reduction, and wall-clock speedup on `2G` (`307`-hex $times 6$), `33G` `ECCO-33` (`91`-hex $times 6$), and full `919`-SA `SPX-919-33G` (`16,542` cells $times$ `33` groups) 3D Hex-Z cores (#raw("docs/" + m7b-dir + "m7b_cmfd_bench.csv")).],
) <tab:cmfd>

#figure(
  image(m7b-dir + "m7b_cmfd_speedup.svg", width: 100%),
  caption: [Fine-group transport sweep reduction (left) and `log10`-scale pure-solver wall-clock speedup (right) of `1G-CMFD` and `2G-CMFD` relative to `Wielandt` baseline across `2G` (`307`-hex), `33G` `91-SA`, and full `33G` `919-SA` Superphénix cores (#raw("docs/" + m7b-dir + "m7b_cmfd_speedup.svg")).],
) <fig:cmfd-speedup>

= Full-Core 3D Superphénix Neutronics, Pin Reconstruction & Control-Rod Physics

== Canonical 919-Assembly Equilibrium, Sector Symmetry & Reactivity Coefficients

#hw-strip(spx-meta-rows)

Full-core Superphénix validation scales the neutronic and thermal-hydraulic formulation to the canonical 919-assembly `CMP` honeycomb (`data/core_maps/superphenix_919.json`, matching the commissioning loading plan @garcia2019 @ponomarev2022_p1: `190` `IC` MOX, `168` `OC` MOX, `225` `RB` $attach("U", tl: 238)$ blanket, `21` `SCP` main control rods in a `6`-rod Ring-`4` inner hexagon + `15`-rod `IC`/`OC` interface outer curtain, `3` `SAC` backup shutdown rods, `18` `DIMEP` diluents in `3` Ring-`2` central + `15` outer adjacent pairs, `3` protruding `NG` neutron guides, and `291` steel reflectors, with clean overlays for `nominal` and `C1D`) extruded across a $2.00 thin "m"$ 5-zone axial column (lower/upper plena, $0.30 thin "m"$ lower/upper axial blankets, and $1.00 thin "m"$ active MOX) resolved at `Extreme` `Tri(2) × 60`-layer resolution (`1,323,360` 3D wedge cells across `(6,9,30,9,6)` axial zones, $k_"tol" = 1.0 times 10^(-14)$). Coupled ARO Hot Full Power ($3.00 thin "GW"_"th"$, $16 thin 400 thin "kg/s"$) `TransportSP3` + Anderson-TH (`1.0e-3 K` convergence gate) drives `941` explicit 64-shell (`48 + 16`) radial `TDMA` pins (`358` average MOX + `358` paired peak MOX + `225` average `RB`), alongside `Conf1`/`Conf2` isothermal start-up physics, exact `Tri(2)` $C_3$ $120 degree$ sector (`307`-SA × `60L`) parity, $K_D = Delta rho \/ ln(T_2 \/ T_1)$, and Na-void diagnostics on the builtin `BUILTIN-SPX-V15-2G` synthetic 2-group bundle (@tab:spx-core, @fig:spx-core-power). Every forward eigensolve (`Conf1`/`Conf2`, Doppler, Na void, the `21` S-curve states, and each Anderson-TH iterate) runs under 1-group `odCMFD` on one node per hexagon and axial layer (`55,140` coarse nodes aggregated via Creusot `C27` and solved with slab-parallel `ILU(0)`, `C26`), while the `Conf2` discrete adjoint behind #beff and $Lambda$ uses the transposed `odCMFD` operator gated on $abs(#keffAdj - #keff) < 10^(-7)$.

#figure(
  table(
    columns: (1.62fr, 1.18fr, 1.20fr),
    align: (left, right, left),
    table.header([*Observable*], [*Value*], [*Model / Gate*]),
    [3D core geometry (SAs / 3D cells / axial)], [#spx-summary.at(0) / #spx-summary.at(1) / #spx-summary.at(2)], [Canonical 919-hex #raw(spx-summary.at(23)) `2.00 m` stack],
    [Reconstructed pins / Explicit `TDMA` pins], [#spx-summary.at(3) / #spx-summary.at(4)], [`C16`/`C17`-verified indexing],
    [Start-up #keff (`Conf1` ARO / `Conf2` 40% `SCP`)], [#sci(spx-summary.at(5), sig: 7) / #sci(spx-summary.at(6), sig: 7)], [Synthetic 2-group Schema `1.5.0`],
    [Adjoint mismatch $abs(#keffAdj - #keff)$ (pcm)], [#sci(spx-summary.at(7), sig: 4)], [Gate $< 1.0 times 10^(-4) thin "pcm"$],
    [1/3 sector (`307`-SA) vs. `919`-SA parity (pcm)], [#sci(spx-summary.at(22), sig: 3)], [Exact $C_3$ quotient $< 1.0 times 10^(-3) thin "pcm"$],
    [Kinetics (#beff `pcm` / #LambdaGen `s`)], [#sci(spx-summary.at(8), sig: 4) / #sci(spx-summary.at(9), sig: 4)], [Discrete adjoint bilinear weights],
    [Doppler constant $K_D$ (pcm)], [#sci(spx-summary.at(10), sig: 4)], [$Delta rho \/ ln(T_2\/T_1)$, fuel + $attach("Fe", tl: 56)$ (`2G` XS)],
    [Na void worth: whole core / `IC` (pcm)], [#sci(spx-summary.at(11), sig: 4, plus: true) / #sci(spx-summary.at(12), sig: 4, plus: true)], [Positive spectral hardening (`2G` XS)],
    [`21-SCP` full-insertion bank worth (pcm)], [#sci(spx-summary.at(13), sig: 4)], [21-point `S`-curve (`0%..100%`)],
    [Radial blanket coolant flow share (%)], [#sci(spx-summary.at(15), sig: 3)%], [4-zone MOX + 3-zone `RB` (`5--15%` gate)],
    [Peak fuel avg / hotspot pin temp. (K)], [#sci(spx-summary.at(16), sig: 4) / #sci(spx-summary.at(17), sig: 4)], [Margin below $3.023 times 10^3 thin "K"$ solidus],
    [Peak inner clad / max Na outlet temp. (K)], [#sci(spx-summary.at(18), sig: 4) / #sci(spx-summary.at(19), sig: 4)], [Well within 316Ti / Na limits],
    [TH energy balance / Pin-recon rel. err.], [#sci(spx-summary.at(14), sig: 3) / #sci(spx-summary.at(20), sig: 3)], [Both $< 1.0 times 10^(-12)$],
  ),
  caption: [Full-core 919-assembly Superphénix Start-Up Part I (#raw(spx-summary.at(23) + " × " + spx-summary.at(2) + "L") = #spx-summary.at(1) cells) and coupled 3D ARO Hot Full Power (`3.00 GWth`, 64-shell `TDMA` pins) observables from #raw("docs/" + spx-dir + "spx_startup/spx_startup_summary.csv"). Discrete assembly, cell, layer, and pin counts are exact integers.],
) <tab:spx-core>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7a_scorecard/spx_startup/spx_core_zones.svg", width: 100%),
    image("results/m7a_scorecard/spx_startup/spx_assembly_power.svg", width: 100%),
  ),
  caption: [Canonical 919-assembly Superphénix `CMP` core map with discrete 8-color categorical legend (left: `IC MOX` (`190`), `OC MOX` (`168`), `RB UO2` (`225`), `SCP` (`6` Ring-`4` + `15` interface), `SAC` (`3`), `DIMEP` (`3` Ring-`2` + `15` outer), `NG` (`3`), `Refl` (`291`)) and coupled 3D ARO Hot Full Power assembly power (right; assemblies without fission power in grey), showing flattened two-zone `IC`/`OC` MOX radial power matching #sci(spx-pin-recon.at(1).at(4), sig: 4) vs. #sci(spx-pin-recon.at(2).at(4), sig: 4) kW peak pins).],
) <fig:spx-core-power>

== Whole-Core `117,493`-Pin Power Reconstruction & Orificed Flow Distribution

Individual pin powers across all `117,493` fuel and blanket pins (`51,490` `IC MOX` + `45,528` `OC MOX` + `20,475` `RB UO2`) are reconstructed via Schema `1.5.0` `/pin_recon` form factors, conserving assembly-level energy to machine precision across all `583` fueled subassemblies (@tab:spx-pins). Paired with 4-zone graded fissile MOX (`ASS1`--`ASS4`, $K_"orif" = 10.0\/16.5\/13.5\/38.0$) and 3-zone graded radial blanket orificing ($K_"orif" = 280\/660\/3400$ matched to `superphenix_919.json`), plenum flow splitting directs #sci(spx-summary.at(15), sig: 3)% of primary sodium to the radial blanket while flattening MOX sodium outlet temperatures and matching peak pin linear power across the `IC`/`OC` enrichment zones (@fig:spx-pin-tna).

#figure(
  kind: table,
  block(breakable: false)[
    #table(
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
    )
  ],
  caption: [Schema `1.5.0` pin-power reconstruction inventory, intra-assembly peaking, zone power split, and per-assembly energy conservation across all `117,493` pins from #raw("docs/" + spx-dir + "spx_startup/spx_pin_recon_summary.csv"). Assembly and pin counts are exact discrete integers.],
) <tab:spx-pins>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7a_scorecard/spx_startup/spx_peak_pin_fq.svg", width: 100%),
    image("results/m7a_scorecard/spx_startup/spx_t_na_outlet.svg", width: 100%),
  ),
  caption: [Reconstructed intra-assembly hot-pin peaking factor $F_q$ across all `358` MOX and `225` radial blanket subassemblies (left) and subassembly liquid-sodium outlet temperatures $T_"Na,out"$ under 4-zone graded fissile MOX (`ASS1`--`ASS4`), 3-zone graded `RB` orificing, and 919-channel plenum flow splitting (right).],
) <fig:spx-pin-tna>

== Full-Core Nodal #SP3 Accuracy & Control-Rod Cusping Mitigation

Evaluating the 18-layer `919`-assembly Superphénix Start-Up model (`Conf1` ARO and `Conf2` 40% `SCP` insertion across #m7b-summary.at(2) axial layers, #m7b-summary.at(1) `Hex1` cells at tightened $k_"tol" = 1.0 times 10^(-10)$) compares `FVM-SP3` (#sci(m7b-summary.at(3), sig: 7) / #sci(m7b-summary.at(4), sig: 7)), `1G-CMFD`, and CMFD-accelerated Level 2 `NEM-SP3` ($#sci(float(m7b-summary.at(16)) / 1000, sig: 3) thin "s"$ for `Conf1` + `Conf2` + adjoint) directly against the high-resolution #raw(spx-summary.at(23) + " × " + spx-summary.at(2))-layer reference of @tab:spx-core (#sci(spx-summary.at(5), sig: 7) / #sci(spx-summary.at(6), sig: 7)) (@tab:spx-nodal). Coarse `18`-layer `Hex1 NEM` (#sci(m7b-summary.at(7), sig: 7) / #sci(m7b-summary.at(8), sig: 7)) aligns closely with the fine `Tri(2) × 60L` reference (#sci(spx-summary.at(5), sig: 7) / #sci(spx-summary.at(6), sig: 7)) by capturing steep radial/axial leakage that coarse `Hex1 FVM` misses, while maintaining exact algebraic discrete adjoint parity ($abs(#keffAdj - #keff) = #sci(m7b-summary.at(10), sig: 3) thin "pcm" < 1.0 times 10^(-6) thin "pcm"$), matching #beff within $#sci(calc.abs(float(m7b-summary.at(13)) - float(m7b-summary.at(12))), sig: 3) thin "pcm"$ ($#sci(m7b-summary.at(13), sig: 4)$ vs. $#sci(m7b-summary.at(12), sig: 4) thin "pcm"$), and resolving radial power redistribution across MOX/blanket interfaces (`RMS` $#sci(m7b-summary.at(18), sig: 3)%$, max $#sci(m7b-summary.at(17), sig: 3)%$, @fig:spx-nodal-cusp left).

Extending the `Conf1` oracle onto the full #m7b-summary.at(19)-SA #(sec-nz)-layer core against a fine #raw(str(sec-nz) + "L") `Tri(2)` `FVM` reference (#m7b-summary.at(20) full-core cells, $#keff = #sci(m7b-summary.at(21), sig: 7)$ in $#sci(float(m7b-summary.at(22)) / 1000, sig: 3) thin "s"$), CMFD-accelerated `Tri(1)` `Full3d` `NEM` (#sec-tri1-cells cells) solves in $#sci(float(m7b-summary.at(42)) / 1000, sig: 3) thin "s"$ and cuts fueled-assembly power discrepancy from `Hex1` `FVM`'s $#sci(m7b-summary.at(25), sig: 3)%$ max / $#sci(m7b-summary.at(26), sig: 3)%$ `RMS` down to $#sci(m7b-summary.at(40), sig: 3)%$ max / $#sci(m7b-summary.at(41), sig: 3)%$ `RMS`. Splitting `NEM` by `NodalAxisMode` alongside a full #m7b-summary.at(19)-SA #(cont-nz)-layer `Tri(1)` `FVM` axial continuum check (#cont-cells cells, $#keff = #sci(m7b-summary.at(64), sig: 7)$, $#sci(float(m7b-summary.at(68)) / 1000, sig: 3) thin "s"$) reconciles the $#sci(m7b-summary.at(39), sig: 4, plus: true) thin "pcm"$ offset against #raw(str(sec-nz) + "L") `Tri(2)` `FVM` and preserves strict axial monotonicity on the identical `919`-SA core (#raw(str(sec-nz) + "L") `Tri(1)` #sci(m7b-summary.at(33), sig: 7) $>$ #raw(str(cont-nz) + "L") `Tri(1)` #sci(m7b-summary.at(64), sig: 7)): #raw(str(sec-nz) + "L") `Tri(1)` `FVM` carries a $#sci(m7b-summary.at(69), sig: 4, plus: true) thin "pcm"$ coarse-axial over-reactivity bias relative to #raw(str(cont-nz) + "L") `Tri(1)`, which `AxialOnly` `NEM` ($#sci(float(m7b-summary.at(57)) / 1000, sig: 3) thin "s"$) lowers to $#sci(m7b-summary.at(70), sig: 4, plus: true) thin "pcm"$, while `RadialOnly` `NEM` ($#sci(float(m7b-summary.at(62)) / 1000, sig: 3) thin "s"$) improves radial agreement to $#sci(m7b-summary.at(59), sig: 4, plus: true) thin "pcm"$ and $#sci(m7b-summary.at(61), sig: 3)%$ `RMS` (`Full3d` lands within $#sci(m7b-summary.at(71), sig: 4, plus: true) thin "pcm"$ of #raw(str(cont-nz) + "L") `Tri(1)`).

Control-rod bank physics is characterized both across the full-core `21`-point `21-SCP` integral worth S-curve (@fig:spx-scurve, total bank worth #sci(spx-summary.at(13), sig: 4) `pcm`) and along a fine `101`-point (`1%` stroke increment) cusping test (@fig:spx-nodal-cusp right), where bilinear `AxialRodWeights` + `blend_partial_rod_macro_xs` eliminates stair-stepped nodal plateaus of up to $#sci(m7b-cusp-max-art, sig: 4) thin "pcm"$ while exactly reproducing every integer-layer endpoint (`0, 10, ..., 100%`).

#[
  #show figure.where(kind: table): set block(breakable: true)
  #figure(
    kind: table,
    block[
      #set text(size: 8.1pt)
      #set table(inset: (x: 4.0pt, y: 3.1pt))
      #table(
        columns: (1.60fr, 1.18fr, 1.22fr),
        align: (left, right, left),
        table.header([*Observable*], [*Value*], [*Solver / Gate*]),
        [Superphénix 3D mesh (SAs / cells / axial)], [#m7b-summary.at(0) / #m7b-summary.at(1) / #m7b-summary.at(2)], [Synced 18-layer `2.00 m` stack],
        [`Conf1` ARO #keff (`FVM` / `1G-CMFD` / `NEM`)], [#sci(m7b-summary.at(3), sig: 7) / #sci(m7b-summary.at(5), sig: 7) / #sci(m7b-summary.at(7), sig: 7)], [18L `Hex1`; `CMFD` $#sci(m7b-summary.at(11), sig: 3) thin "pcm"$],
        [`Conf2` 40% `SCP` #keff (`FVM` / `1G-CMFD` / `NEM`)], [#sci(m7b-summary.at(4), sig: 7) / #sci(m7b-summary.at(6), sig: 7) / #sci(m7b-summary.at(8), sig: 7)], [Consistent $#sci((1.0 / float(m7b-summary.at(3)) - 1.0 / float(m7b-summary.at(4))) * 1.0e5, sig: 4)$ to $#sci((1.0 / float(m7b-summary.at(7)) - 1.0 / float(m7b-summary.at(8))) * 1.0e5, sig: 4) thin "pcm"$ $Delta rho$],
        [Discrete adjoint mismatch (`FVM` / `NEM`, pcm)], [#sci(m7b-summary.at(9), sig: 3) / #sci(m7b-summary.at(10), sig: 3)], [Gate $< 1.0 times 10^(-6) thin "pcm"$],
        [Kinetics #beff (`FVM` / `NEM`, pcm)], [#sci(m7b-summary.at(12), sig: 4) / #sci(m7b-summary.at(13), sig: 4)], [Adjoint-weighted bilinear functional],
        [919-SA power diff `NEM` vs. `FVM` (max / `RMS`)], [#sci(m7b-summary.at(17), sig: 3)% / #sci(m7b-summary.at(18), sig: 3)%], [`583` fueled SAs (`Conf1` ARO)],
        [Full #raw(str(sec-nz) + "L") `Tri(2)` `FVM` ref. #keff (#m7b-summary.at(20) cells)], [#sci(m7b-summary.at(21), sig: 7)], [919-SA #(sec-nz)-layer `Conf1` (#sci(float(m7b-summary.at(22)) / 1000, sig: 3) s)],
        [Full `Hex1` `FVM` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(24), sig: 4, plus: true) pcm / #sci(m7b-summary.at(25), sig: 3)% / #sci(m7b-summary.at(26), sig: 3)%], [#sec-hex1-cells full-core cells (#sci(m7b-summary.at(27), sig: 3) ms)],
        [Full `Hex1` `NEM` `Full3d` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(29), sig: 4, plus: true) pcm / #sci(m7b-summary.at(30), sig: 3)% / #sci(m7b-summary.at(31), sig: 3)%], [#sec-hex1-cells full-core cells (#sci(float(m7b-summary.at(32)) / 1000, sig: 3) s)],
        [Full `Hex1` `NEM` `AxialOnly` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(44), sig: 4, plus: true) pcm / #sci(m7b-summary.at(45), sig: 3)% / #sci(m7b-summary.at(46), sig: 3)%], [#sec-hex1-cells full-core cells (#sci(float(m7b-summary.at(47)) / 1000, sig: 3) s)],
        [Full `Hex1` `NEM` `RadialOnly` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(49), sig: 4, plus: true) pcm / #sci(m7b-summary.at(50), sig: 3)% / #sci(m7b-summary.at(51), sig: 3)%], [#sec-hex1-cells full-core cells (#sci(float(m7b-summary.at(52)) / 1000, sig: 3) s)],
        [Full `Tri(1)` `FVM` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(34), sig: 4, plus: true) pcm / #sci(m7b-summary.at(35), sig: 3)% / #sci(m7b-summary.at(36), sig: 3)%], [#sec-tri1-cells full-core cells (#sci(float(m7b-summary.at(37)) / 1000, sig: 3) s)],
        [Full `Tri(1)` `NEM` `Full3d` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(39), sig: 4, plus: true) pcm / #sci(m7b-summary.at(40), sig: 3)% / #sci(m7b-summary.at(41), sig: 3)%], [#sec-tri1-cells full-core cells (#sci(float(m7b-summary.at(42)) / 1000, sig: 3) s)],
        [Full `Tri(1)` `NEM` `AxialOnly` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(54), sig: 4, plus: true) pcm / #sci(m7b-summary.at(55), sig: 3)% / #sci(m7b-summary.at(56), sig: 3)%], [#sec-tri1-cells full-core cells (#sci(float(m7b-summary.at(57)) / 1000, sig: 3) s)],
        [Full `Tri(1)` `NEM` `RadialOnly` vs. `Tri(2)` ($Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(59), sig: 4, plus: true) pcm / #sci(m7b-summary.at(60), sig: 3)% / #sci(m7b-summary.at(61), sig: 3)%], [#sec-tri1-cells full-core cells (#sci(float(m7b-summary.at(62)) / 1000, sig: 3) s)],
        [Full #raw(str(cont-nz) + "L") `Tri(1)` `FVM` vs. #raw(str(sec-nz) + "L") `Tri(2)` (#keff / $Delta rho$ / max / `RMS`)], [#sci(m7b-summary.at(64), sig: 7) (#sci(m7b-summary.at(65), sig: 4, plus: true) pcm / #sci(m7b-summary.at(66), sig: 3)% / #sci(m7b-summary.at(67), sig: 3)%)], [#cont-cells cells (#raw(str(cont-nz) + "L"), #sci(float(m7b-summary.at(68)) / 1000, sig: 3) s)],
        [#raw(str(cont-nz) + "L") `Tri(1)` axial check (#raw(str(sec-nz) + "L") `FVM` / `AxialOnly` / `Full3d`, pcm)], [#sci(m7b-summary.at(69), sig: 4, plus: true) / #sci(m7b-summary.at(70), sig: 4, plus: true) / #sci(m7b-summary.at(71), sig: 4, plus: true)], [Signed $Delta rho$ vs. #raw(str(cont-nz) + "L") `Tri(1)` `FVM`],
        [101-point `21-SCP` worth / max cusping artifact (pcm)], [#sci(m7b-cusp-rows.last().at(4), sig: 5) / #sci(m7b-cusp-max-art, sig: 4)], [`AxialRodWeights` (`1%` stroke steps)],
        [919-SA solve time (`FVM` / `1G-CMFD` / `NEM`, ms)], [#sci(m7b-summary.at(14), sig: 3) / #sci(m7b-summary.at(15), sig: 3) / #sci(m7b-summary.at(16), sig: 3)], [`Conf1` + `Conf2` + adjoint (`919` SAs)],
      )
    ],
    caption: [Full-core 18-layer 919-SA Superphénix Start-Up comparison (`FVM-SP3` vs. `1G-CMFD` vs. Level 2 `TrigonalNemSolver`), full `919`-SA oracle comparison against #raw(str(sec-nz) + "L") `Tri(2)` `FVM` (#m7b-summary.at(20) cells) and #raw(str(cont-nz) + "L") `Tri(1)` `FVM` (#cont-cells cells, signed reactivity $Delta rho = (1\/k_"ref" - 1\/k) times 10^5$ [pcm]) with `Full3d`/`AxialOnly`/`RadialOnly` nodal splits, and `101`-point (`1%` step) `21-SCP` rod-cusping summary from #raw("docs/" + m7b-dir + "m7b_summary.csv") and `m7b_cusping_scurve.csv`.],
  ) <tab:spx-nodal>
]

#figure(
  image(spx-dir + "spx_startup/spx_csd_scurve.svg", width: 54%),
  caption: [Warm-started `21`-point `21-SCP` main control-rod bank integral reactivity worth S-curve (`0%--100%` insertion) across the full `919`-assembly Superphénix core (#raw("docs/" + spx-dir + "spx_startup/spx_csd_scurve.svg")).],
) <fig:spx-scurve>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    align: horizon,
    image(m7b-dir + "m7b_spx_nem_power_diff.svg", width: 100%),
    image(m7b-dir + "m7b_cusping_scurve.svg", width: 100%),
  ),
  caption: [Relative assembly power difference $(P_"NEM" - P_"FVM") \/ P_"FVM" times 100$ (%) across all `919` Superphénix assemblies using diverging `RdBu` (left) and `101`-point (`1%` step) `21-SCP` rod-cusping comparison between stair-stepped snapping and bilinear `AxialRodWeights` blending (right).],
) <fig:spx-nodal-cusp>

= Fuel-Cycle Depletion, Transmutation & Plutonium Breeding

== Coupled `120-EFPD` MOX Core and Blanket Depletion

#hw-strip(deplete-meta-rows)

A $200 times 200$ axisymmetric `RZ` fast core (`40,000` cells at isotropic $0.50 thin "cm" times 0.50 thin "cm"$; $r in [0, 60] thin "cm", z in [12.5, 87.5] thin "cm"$ MOX driver surrounded by radial and axial depleted-$attach("U", tl: 238)$ blankets out to $r = 100 thin "cm", z in [0, 100] thin "cm"$) is depleted for $120 thin "EFPD"$ across #(deplete-n-states - 1) fine time steps ($Delta t = 1\/3 thin "EFPD"$, #deplete-n-states states) at $P_"th" = 1.0 thin "GW"_"th"$ using coupled `TransportSP3` (`Extreme` $k_"tol" = 1.0 times 10^(-14)$) + `BondarenkoXsProvider` @bondarenko1964 + substepped `CRAM-16` (`IPF` @pusa2011 @isotalo2016, third-order `LE/QI` predictor-corrector @isotalo2011). Negative core internal breeding gain ($#IBG < 0$) is more than offset by positive blanket plutonium breeding ($#EBG > 0$), maintaining net breeder performance $#BR = 1 + #IBG + #EBG > 1.0$ across the cycle (@tab:deplete-cycle, @fig:deplete-curves). Spatially, fissile $attach("Pu", tl: 239)$ accumulation in the radial and axial blankets shifts power outward from BOC to EOC while flattening central MOX power peaking (@fig:deplete-power-maps, @fig:deplete-delta-power).

#[
  #show figure.where(kind: table): set block(breakable: true)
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
    caption: [Burnup, reactivity, breeding decomposition ($BR = 1 + IBG + EBG$), and heavy-metal mass trajectory from #raw("docs/" + deplete-dir). #if deplete-stride > 1 [Showing #deplete-indices.len() evenly spaced checkpoint states sampled from #deplete-n-states fine depletion states (the curves below plot all #deplete-n-states states).] else [All #deplete-n-states depletion states shown.]],
  ) <tab:deplete-cycle>
]

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/deplete_demo/burnup_keff.svg", width: 100%),
    image("results/deplete_demo/burnup_breeding.svg", width: 100%),
  ),
  caption: [Cycle evolution of multiplication factor #keff (left) and breeding decomposition #BR, #EBG, #IBG (right) across all #deplete-n-states depletion states ($#(deplete-n-states - 1)$ steps over $120 thin "EFPD"$).],
) <fig:deplete-curves>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/deplete_demo/rz_boc_power_heatmap.svg", width: 100%),
    image("results/deplete_demo/rz_eoc_power_heatmap.svg", width: 100%),
  ),
  caption: [2D `RZ` ($200 times 200$, $0.50 thin "cm" times 0.50 thin "cm"$) volumetric fission power density ($"W/cm"^3$) at BOC ($0 thin "EFPD"$, left) and EOC ($120 thin "EFPD"$, right), showing fissile $attach("Pu", tl: 239)$ buildup elevating power output in the radial and axial blankets.],
) <fig:deplete-power-maps>

#figure(
  kind: image,
  image("results/deplete_demo/rz_delta_power_heatmap.svg", width: 54%),
  caption: [2D `RZ` volumetric fission power density shift $Delta P = P_"EOC" - P_"BOC"$ ($"W/cm"^3$, zero-centered `RdBu` palette), highlighting central MOX core power flattening (blue) and radial/axial blanket power gain from bred $attach("Pu", tl: 239)$ (red).],
) <fig:deplete-delta-power>

== Comparative `365-EFPD` Fast-Reactor Fuel Cycles (Oxide, Carbide & Metallic)

#hw-strip(oecd-meta-rows)

Beyond single-cycle MOX depletion, the `OECD/NEA` fast-reactor fuel-cycle comparison @nea2016_sfr evaluates Oxide, Carbide, and Metallic driver/blanket concepts over a `365-EFPD` irradiation (`180` coupled `LE/QI` + `CRAM-16` steps on a commensurate `140 × 140` `RZ` mesh in `Extreme` mode). Higher heavy-metal atom density and harder neutron spectra in Carbide and Metallic fuels substantially raise the initial and end-of-cycle breeding ratio #BR while reducing reactivity swing across the full annual cycle (@tab:oecd-burnup, @fig:oecd-keff).

#figure(
  kind: table,
  block(breakable: false)[
    #table(
      columns: (1.05fr, 0.90fr, 1.35fr, 1.00fr, 1.10fr),
      align: (left, left, right, right, right),
      table.header([*Fuel Concept*], [*Mesh / Cycle*], [*BOC / EOC #keff*], [*Swing $Delta rho$ (pcm)*], [*BOC / EOC #BR*]),
      ..for i in range(1, oecd-cores.len()) {
        let r = oecd-cores.at(i)
        (
          [#r.at(0)],
          [#r.at(1)],
          [#sci(r.at(3), sig: 6) / #sci(r.at(4), sig: 6)],
          [#sci(r.at(5), sig: 4)],
          [#sci(r.at(6), sig: 4) / #sci(r.at(7), sig: 4)],
        )
      },
      [`Oxide` Final Burnup], [`365 EFPD`, `180` steps], [#sci(m7a-cpu-card.at(13), sig: 4) GWd/tHM], [Core discharge burnup], [`LE/QI` + `CRAM-16`],
    )
  ],
  caption: [`OECD/NEA` 3-core SFR fuel-cycle comparison (`Oxide`, `Carbide`, `Metallic`, commensurate `140 × 140 RZ`, `180` `LE/QI` steps) from #raw("docs/" + oecd-dir + "oecd_burnup/oecd_cores_summary.csv") and `scorecard.csv`.],
) <tab:oecd-burnup>

#figure(
  image("results/m7a_scorecard/oecd_burnup/oecd_keff_burnup.svg", width: 54%),
  caption: [`OECD/NEA` `365-EFPD` cycle evolution of multiplication factor #keff across Oxide, Carbide, and Metallic SFR cores (`results/m7a_scorecard/oecd_burnup/oecd_keff_burnup.svg`).],
) <fig:oecd-keff>

= Multi-Scale Liquid-Sodium Thermal-Hydraulics

== Core-Wide Multi-Channel Equilibrium & Radial Pin Conduction

#hw-strip(th-meta-rows)

A $48 times 1000$ axisymmetric `RZ` Superphénix-scale fast core (`48,000` cells: `24` inner MOX rings, `12` outer MOX rings, `12` depleted-$attach("U", tl: 238)$ radial blanket rings, and `1,000` axial layers at exact $Delta z = 0.10 thin "cm"$; $P_"th" = 1.0 thin "GW"_"th"$, $T_"in" = 668.15 thin "K"$, $mdot_"core" = 5300 thin "kg/s"$, $P_"out" = 200 thin "kPa"$) couples `TransportSP3`, `BondarenkoXsProvider` (including resonant $attach("Fe", tl: 56)$ steel shielding), mass-conserving axial/radial mesh dilation (`apply_expansion`), common-plenum Cheng--Todreas flow splitting @cheng1986 (`SchadModified` @kazimi1976 on 271-pin MOX rings; gagged low-$PeNum$ conductive liquid-sodium limit `ConstantH(8.5e4)` $"W"/("m"^2 dot.op "K")$, $NuNum approx 5$, on 91-pin $p\/D = 1.0673$ radial blanket rings), conservative liquid-sodium FVM enthalpy transport @fink1995, and 200-shell (`160` MOX @carbajo2001 @lucuta1996 + `40` Type 316Ti cladding @kim1975) radial `TDMA` pins with Ross--Stoute gap conductance @ross1962 (@tab:th-summary, @tab:th-channels). Anderson acceleration @walker2011 ($m_"AA" = 4$) cuts outer fixed-point iterations roughly in half compared with Picard iteration (@fig:th-pin-conv right), while resolving the sharp temperature drop across the helium/fission-gas gap and the steep pellet thermal gradient (@fig:th-rz-maps, @fig:th-pin-conv left).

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
    [Mean / peak sodium outlet temp. (K)], [#sci(th-summary.at(8), sig: 4) / #sci(th-summary.at(9), sig: 4)], [Liquid-Na EOS @fink1995],
    [Radial blanket flow share (% of core)], [#sci(th-summary.at(16), sig: 3)%], [3-zone graded `RB UO2` ($K_"orif" = 280 \/ 475 \/ 2850$)],
    [Minimum boiling margin $Delta T_"sub"$ (K)], [#sci(th-summary.at(10), sig: 4)], [Local $Tsat (P_j) - Tcool > 1.0 times 10^1 thin "K"$],
    [Core pressure drop $Delta P_"core"$ (kPa)], [#sci(th-summary.at(11), sig: 4)], [Cheng--Todreas bundle loss],
    [Axial / radial thermal strain ($epsilon_z, epsilon_r$, %)], [#sci(th-summary.at(12), sig: 4) / #sci(th-summary.at(13), sig: 4)], [Mass-conserving mesh dilation],
    [Fuel-relative control rod shift $Delta z_"CR"$ (cm)], [#sci(th-summary.at(14), sig: 4, plus: true)], [Diagnostic driveline shift (rods out)],
  ),
  caption: [Coupled multiphysics steady-state equilibrium and individual single-perturbation reactivity observables from #raw("docs/" + th-dir + "th_summary.csv"). Outer iteration counts are exact discrete integers.],
) <tab:th-summary>

#[
  #show figure.where(kind: table): set block(breakable: true)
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
          ..for i in range(1, calc.min(th-channels.len(), 21)) {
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
    caption: [Per-ring common-plenum mass flow, thermal power, outlet sodium temperature, peak pellet/clad temperatures, and subcooling margin from `docs/results/th_demo/channels.csv`#if th-channels.len() > 21 [ (showing first 20 of #(th-channels.len() - 1) radial rings)]. Channel indices (`Ch`) are discrete radial ring identifiers.],
  ) <tab:th-channels>
]

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/th_demo/rz_t_fuel_heatmap.svg", width: 100%),
    image("results/th_demo/rz_t_na_heatmap.svg", width: 100%),
  ),
  caption: [2D `RZ` ($48 times 1000$, exact $Delta z = 0.10 thin "cm"$) converged effective Doppler fuel temperature $Teff(r, z)$ (left, `Inferno`) and liquid-sodium temperature $Tcool(r, z)$ (right, `Viridis`) at $1.0 thin "GW"_"th"$.],
) <fig:th-rz-maps>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/th_demo/pin_radial_temp.svg", width: 100%),
    image("results/th_demo/picard_convergence.svg", width: 100%),
  ),
  caption: [Peak-node 200-shell (`160` MOX + `40` clad) radial pin profile $T(r)$ across the central bore, annular MOX pellet, Ross--Stoute gas gap, and Type 316Ti cladding (left), and Anderson-accelerated ($m_"AA" = 4$) vs. plain Picard residual decay (right).],
) <fig:th-pin-conv>

== Wire-Wrapped `546`-Subchannel Mixing & Limiting-Assembly Zoom

#hw-strip(m8a-meta-rows)

Pin-resolved intra-assembly sodium temperature gradients require capturing inter-channel diversion and helical wire-wrap swirl inside hexagonal wrapper ducts. The flat-`SoA` + signed `i32` CSR subchannel solver (`atome-th::subchannel`) solves `546` coupled interior/edge/corner subchannels (`486` + `54` + `6`) per `271`-pin MOX bundle and `186` subchannels (`150` + `30` + `6`) per `91`-pin radial blanket bundle. Across the standalone `20%` tilted MOX verification bundle (`60` axial layers, `48+16` shells), Cheng--Todreas turbulent wire-wrap mixing @cheng1986 ($x_1, x_2, x_3$ flow split, $epsilon_1^*$, edge swirl $C_(1L)$, conduction shape factor $kappa_s$ @atz2021) reduces intra-bundle outlet $Delta T_"out"$ from #sci(m8a-summary.at(6), sig: 4) K (unmixed) down to #sci(m8a-summary.at(7), sig: 4) K (mix + conduction) and #sci(m8a-summary.at(8), sig: 4) K (full mix + conduction + edge swirl), while shifting peripheral outlet sodium by #sci(m8a-summary.at(9), sig: 4) K (@fig:subchannel-mixing). Coupling the top #m8a-summary.at(11) limiting MOX assemblies (#m8a-summary.at(13) subchannels, #m8a-summary.at(12) total explicit radial `TDMA` pins) atop the 919-SA full-core solution completes in #sci(m8a-summary.at(21), sig: 3) s on #if m8a-pick.slot != none [#m8a-meta.at(5) (#raw(m8a-pick.slot))] else [Apple M2] with maximum enthalpy balance error #sci(m8a-summary.at(14), sig: 3) ($< 1.0 times 10^(-12)$), elevating local hot-pin cladding and centerline estimates over single-channel homogenized assembly averages (@tab:subchannel-zoom).

#figure(
  kind: table,
  block[
    #set text(size: 8.1pt)
    #set table(inset: (x: 4.5pt, y: 3.2pt))
    #table(
      columns: (0.45fr, 0.72fr, 0.80fr, 0.90fr, 0.95fr, 0.95fr, 0.90fr, 0.90fr, 0.90fr),
      align: (right, left, right, right, right, right, right, right, right),
      table.header(
        [*Rank*], [*SA `(q,r)`*], [*Power (MW)*], [*Tier 1 $T_"f,max"$ (K)*], [*Tier 2a $T_"f,max"$ (K)*], [*Tier 1 $T_"ci,max"$ (K)*], [*Tier 2a $T_"ci,max"$ (K)*], [*Out Max $T_"Na"$ (K)*], [*$Delta T_"out"$ (K)*],
      ),
      ..for i in range(1, calc.min(m8a-zoom-rows.len(), 16)) {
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
  caption: [#if m8a-zoom-rows.len() > 16 [Top 15 of #(m8a-zoom-rows.len() - 1) limiting] else [Top #(m8a-zoom-rows.len() - 1) limiting] MOX (`IC_MOX` / `OC_MOX`) assemblies zoomed from core-wide assembly channels (Tier 1) to `546`-subchannel / `271`-pin Tier 2a resolution (#raw("docs/" + m8a-dir + "m8a_zoom_assemblies.csv")).],
) <tab:subchannel-zoom>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image(m8a-dir + "m8a_hot_sa_subchannels.svg", width: 100%),
    image(m8a-dir + "m8a_mixing_comparison.svg", width: 100%),
  ),
  caption: [Tier 2a thermal-limiting MOX assembly (`SA` `#`#m8a-hot-row.at(1), `(`#m8a-hot-row.at(2)`,`#m8a-hot-row.at(3)`)`) `546`-subchannel outlet sodium temperature map (left; the colour scale spans `p20`--`max`, so cold edge and corner wrapper subchannels at or below the 20th percentile share the lowest colour) and axial Cheng--Todreas wire-wrap attenuation of intra-bundle $Delta T_"out" (z)$ across mixing/swirl toggles (right).],
) <fig:subchannel-mixing>

== Whole-Core `117,493`-Pin / `237,318`-Subchannel GPU-Accelerated Coupling

#hw-strip(m8b-meta-rows)

GPU acceleration (`atome-cuda`, `cudarc >= 0.19.10`, `--features cuda`) eliminates the selective-zoom compromise by resolving all `117,493` explicit radial `TDMA` fuel/blanket pins and all `237,318` wire-wrapped liquid-sodium subchannels across the entire `919`-assembly Superphénix core simultaneously alongside device-resident `33`-group #SP3 transport and batched `CRAM-16` depletion. On the highest-tier completed GPU run (slot #raw(best-m8b-slot), precision tier #raw(m8b-kv.at("precision_tier", default: "standard")), #m8b-kv.at("gpu_name", default: "GPU") #raw(m8b-kv.at("gpu_arch", default: "N/A"))), the device-resident #m8b-kv.at("spx33g_cells", default: "0") $times$ #m8b-kv.at("spx33g_groups", default: "0")G (#m8b-kv.at("spx33g_unknowns", default: "0") DoF) `1G-odCMFD` neutronics solve finishes in #sci(m8b-kv.at("spx33g_wall_s", default: "0"), sig: 3) s within #sci(m8b-kv.at("peak_vram_mib", default: "0"), sig: 4) MiB ($< 6144 thin "MiB"$), batched `CRAM-16` integrates #m8b-kv.at("cram_zones", default: "0") burnup zones in #sci(m8b-kv.at("cram_wall_s", default: "0"), sig: 3) s, and whole-core Tier 2b TH resolves #m8b-kv.at("tier2b_th_pins", default: "0") pins and #m8b-kv.at("tier2b_th_subchannels", default: "0") subchannels (#raw(m8b-kv.at("th_nz", default: "0") + "L"), shells #raw(m8b-kv.at("th_pin_shells", default: "N/A"))) in #sci(m8b-kv.at("tier2b_th_wall_s", default: "0"), sig: 3) s with enthalpy balance error #sci(m8b-kv.at("tier2b_energy_bal_err", default: "0"), sig: 3) (@tab:gpu-fullcore, @fig:gpu-tier2b).

#figure(
  kind: table,
  block[
    #set text(size: 8.2pt)
    #set table(inset: (x: 5pt, y: 3.4pt))
    #table(
      columns: (1.55fr, 1.15fr, 1.30fr),
      align: (left, right, left),
      table.header(
        [*Observable (`m8b_summary.csv`)*], [*Value (#raw(best-m8b-slot))*], [*Notes / Scale*],
      ),
      [GPU target / precision tier], [#m8b-kv.at("gpu_name", default: "N/A") (#raw(m8b-kv.at("gpu_arch", default: "N/A")))], [Tier: #raw(m8b-kv.at("precision_tier", default: "standard"))],
      [Nuclear data library / `Conf1` mesh], [#m8b-kv.at("library_id", default: "N/A") (#(m8b-kv.at("n_groups", default: "0"))G)], [#raw(m8b-kv.at("mesh_subdivision", default: "N/A") + " × " + m8b-kv.at("n_axial", default: "0") + "L") (#m8b-kv.at("n_cells_3d", default: "0") cells)],
      [Forward #keff / Discrete adjoint #keffAdj], [#sci(m8b-kv.at("keff_fwd", default: "0"), sig: 7) / #sci(m8b-kv.at("keff_adj", default: "0"), sig: 7)], [Adjoint mismatch: #sci(m8b-kv.at("adj_mismatch_pcm", default: "0"), sig: 3) pcm],
      [Reconstructed core pins (`SP3`)], [#m8b-kv.at("reconstructed_pins", default: "0")], [Full `919`-SA MOX + RB fuel pins],
      [Tier 2b `33G` `SP3` scale & #keff], [#m8b-kv.at("spx33g_cells", default: "0") × #m8b-kv.at("spx33g_groups", default: "0")G (#sci(m8b-kv.at("spx33g_keff", default: "0"), sig: 7))], [#m8b-kv.at("spx33g_unknowns", default: "0") DoF (#m8b-kv.at("spx33g_cmfd_cycles", default: "0") CMFD / #m8b-kv.at("spx33g_fine_sweeps", default: "0") sweeps)],
      [Tier 2b `33G` solver time / kern. BW], [#sci(m8b-kv.at("spx33g_wall_s", default: "0"), sig: 3) s / #if m8b-kv.at("spx33g_kernel_bw_gbps", default: "N/A") != "N/A" [#sci(m8b-kv.at("spx33g_kernel_bw_gbps"), sig: 3) GB/s] else [#sci(m8b-kv.at("spx33g_bw_gbps", default: "0"), sig: 2) GB/s PCIe]], [#if m8b-kv.at("spx33g_cmfd_wall_s", default: "N/A") != "N/A" [CMFD #sci(m8b-kv.at("spx33g_cmfd_wall_s"), sig: 3) s / Fine #sci(m8b-kv.at( "spx33g_fine_wall_s" ), sig: 3) s] else [Total `1G-odCMFD` GPU stage]],
      [Batched `CRAM-16` zones / atom error], [#m8b-kv.at("cram_zones", default: "0") (#m8b-kv.at("cram_chunks", default: "0") #if m8b-kv.at("cram_chunks", default: "1") == "1" [chunk] else [chunks]) / #sci(m8b-kv.at("cram_atom_err", default: "0"), sig: 3)], [GPU IPF depletion (#sci(m8b-kv.at("cram_wall_s", default: "0"), sig: 3) s)],
      [Tier 2b TH pins / subchannels], [#m8b-kv.at("tier2b_th_pins", default: "0") / #m8b-kv.at("tier2b_th_subchannels", default: "0")], [#raw(m8b-kv.at("th_nz", default: "0") + "L"), shells #raw(m8b-kv.at("th_pin_shells", default: "N/A")) (#sci(m8b-kv.at("tier2b_th_wall_s", default: "0"), sig: 3) s)],
      [Tier 2b peak fuel / inner clad / Na (K)], [#sci(m8b-kv.at("tier2b_t_fuel_max_k", default: "0"), sig: 4) / #sci(m8b-kv.at("tier2b_t_clad_in_max_k", default: "0"), sig: 4) / #sci(m8b-kv.at("tier2b_t_na_out_max_k", default: "0"), sig: 4)], [Enthalpy balance err: #sci(m8b-kv.at("tier2b_energy_bal_err", default: "0"), sig: 3)],
      [Peak resident VRAM / pure solver wall], [#sci(m8b-kv.at("peak_vram_mib", default: "0"), sig: 4) MiB / #sci(m8b-kv.at("solver_wall_s", default: "0"), sig: 3) s], [Gate $< 6144$ MiB; kernel BW #if m8b-kv.at("kernel_mem_bw_gbps", default: "N/A") != "N/A" [#sci(m8b-kv.at("kernel_mem_bw_gbps"), sig: 3) GB/s] else [pending re-run] · PCIe #if m8b-kv.at("pcie_xfer_mib", default: "N/A") != "N/A" [#sci(m8b-kv.at("pcie_xfer_mib"), sig: 3) MiB (#sci(m8b-kv.at("pcie_bw_gbps", default: "0"), sig: 3) GB/s)] else [#sci(m8b-kv.at("gddr_bw_gbps", default: "0"), sig: 3) GB/s]],
    )
  ],
  caption: [Authoritative whole-core GPU neutronics, batched depletion, and `117,493`-pin / `237,318`-subchannel Tier 2b TH observables from active best slot #raw(best-m8b-slot) (#raw("docs/results_gpu/" + best-m8b-slot + "/m8b_summary.csv")).],
) <tab:gpu-fullcore>

#if not m8b-pending [
  #figure(
    kind: image,
    grid(
      columns: (1fr, 1fr),
      gutter: 6pt,
      align: horizon,
      image("results_gpu/" + best-m8b-slot + "/m8b_gpu_subchannel_outlet.svg", width: 100%),
      image("results_gpu/" + best-m8b-slot + "/m8b_gpu_hot_pin_axial.svg", width: 100%),
    ),
    caption: [Whole-core GPU Tier 2b results on #raw(best-m8b-slot) (#m8b-kv.at("gpu_name", default: "GPU")): clad-limiting MOX assembly `546`-subchannel outlet sodium temperature map (left, same `p20`--`max` colour scale with the cold perimeter clamped at the 20th percentile) and hot MOX pin axial thermal profile from GPU `TDMA` (`subchannel_pin_tdma_f64`) across #m8b-kv.at("tier2b_th_pins") explicit pins (right).],
  ) <fig:gpu-tier2b>
]

= Stationary Reactivity Feedbacks & Coupled Transient Dynamics

== Stationary `KGH` Reactivity Feedback Balance

#hw-strip(kgh-meta-rows)

Four coupled Anderson--Picard steady states on the $48 times 1000$ (`200`-shell pin) 48-ring Superphénix-scale `RZ` core (nominal $1.0 thin "GW"_"th"$, $+10 thin "K"$ inlet temperature $T_"in"$, $-10\%$ core mass flow changing core $Delta T_c$, and simultaneous $+5\%$ power $+$ $+5\%$ flow) quantify the stationary reactivity balance $Delta rho = k thin Delta T_"in" + g thin Delta(Delta T_c) + h thin Delta P$ with active diagrid, Superphénix structural preset ($w_"pad" = 0.0$, disabling cantilever above-core load-pad flowering @garcia_cervantes2019 while preserving configurable $w_"pad"$ for Phénix-class cores), and differential `CRDL` control-rod insertion (@tab:kgh). Because this 48-ring evaluation runs on the synthetic 2-group cross-section deck (`KGH-BENCH`) rather than full 33-group `JEFF-3.3` data, magnitude discrepancies vs. the Superphénix start-up plant measurements @garcia_cervantes2019 reflect the 2-group synthetic core enrichment and Doppler/rod weights, while confirming stabilizing negative reactivity coefficients across all three channels ($k < 0$, $g < 0$, $h < 0$).

#figure(
  kind: table,
  block(breakable: false)[
    #table(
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
    )
  ],
  caption: [Three-perturbation `KGH` stationary reactivity feedback coefficients and perturbation shifts from #raw("docs/" + kgh-dir + "kgh_summary.csv") compared with Superphénix start-up measurements @garcia_cervantes2019.],
) <tab:kgh>

== Super-Prompt-Critical Rod-Ejection Excursion (`+1.15 $` `PCQM` vs. `Direct BDF-2`)

#hw-strip(trans-meta-rows)

Coupled multiphysics time-domain dynamics are verified on two complementary transients: (i) a 100-step coupled null transient starting from $1\/k_0$-normalized critical equilibrium (`IrradiationHistory::Equilibrium`, 23-group `ANSI/ANS-5.1` decay heat @ans51_2014), and (ii) a calibrated $+1.15 thin #beff$ super-prompt-critical rod-ejection excursion ($1.0 thin "ms"$ linear central-bank withdrawal over $12.0 thin "ms"$, $P_"th" (0) = 4.00 times 10^7 thin "W"$) on a refined $16 times 40$ `RZ` mesh (`640` cells, `80`-shell `64 MOX + 16 clad` pins, `ThModelConfig::verification()`). Adaptive Predictor-Corrector Quasi-Static Method (`PCQM` @dulla2008, 3-stage 5th-order `Radau IIA` @hairer1996 PRK micro-stepping, Creusot `C14` macro-step controller, `eta_tol = 1e-4`) agrees with `4,800`-step ($Delta t = 2.5 thin mu"s"$) un-factored `Direct BDF-2` to sub-basis-point accuracy in both peak burst power and integrated energy, with exact radial-`TDMA` Schur-complement Robin linearization stabilizing implicit pin--sodium coupling across all time steps (@tab:transient, @fig:transient-power, @fig:transient-rho-temp).

#figure(
  table(
    columns: (1.62fr, 1.30fr, 1.08fr),
    align: (left, right, left),
    table.header([*Observable*], [*Value*], [*Model / Gate*]),
    [Null-transient max drift (`PCQM` / `BDF-2`)], [#sci(trans-summary.at(0), sig: 3) / #sci(trans-summary.at(1), sig: 3)], [Gate $< 1.0 times 10^(-10)$ over 100 steps],
    [Calibrated static rod worth (\$)], [#sci(trans-summary.at(2), sig: 4)], [Central $attach("B", tl: 10)$ curtain ($1.15 thin beta_"eff"$)],
    [Peak power (`PCQM` / Direct `BDF-2`, W)], [#sci(trans-summary.at(3), sig: 4) / #sci(trans-summary.at(4), sig: 4)], [Prompt excursion burst],
    [Peak power mismatch (`PCQM` vs. `BDF-2`, %)], [#sci(trans-summary.at(5), sig: 3)%], [Cross-check gate $< 5.0 times 10^(-1)%$],
    [Integrated energy (`PCQM` / Direct `BDF-2`, MJ)], [#sci(trans-summary.at(6), sig: 4) / #sci(trans-summary.at(7), sig: 4)], [Over $1.20 times 10^1 thin "ms"$ excursion],
    [Total energy mismatch (`PCQM` vs. `BDF-2`, %)], [#sci(trans-summary.at(8), sig: 3)%], [Cross-check gate $< 2.0 times 10^(-1)%$],
    [Macro-steps (`PCQM` (rej.) vs. `BDF-2`)], [#trans-summary.at(9) (#trans-summary.at(10)) vs. #trans-summary.at(11)], [Exact discrete step counts],
    [Peak fuel / outer clad / sodium temp. (K)], [#sci(trans-summary.at(12), sig: 4) / #sci(trans-summary.at(13), sig: 4) / #sci(trans-summary.at(14), sig: 4)], [Within solidus limits],
    [Minimum sodium boiling margin $Delta T_"sub"$ (K)], [#sci(trans-summary.at(15), sig: 4)], [Well above boiling alarm],
  ),
  caption: [Null-transient conservation and calibrated $+1.15 thin #beff$ rod-ejection cross-check observables from #raw("docs/" + trans-dir + "transient_summary.csv"). Step and rejection counts are exact discrete integers.],
) <tab:transient>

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
  caption: [Dynamic reactivity trajectory $rho(t)$ (`pcm`, left, crossing the dashed red $1.00 thin #beff = #sci(trans-summary.at(17), sig: 4) thin "pcm"$ prompt-critical line to peak near $#sci(trans-summary.at(18), sig: 4) thin "pcm"$ at $t approx 1.0 thin "ms"$ before Doppler quenching pulls $rho(t)$ back below $#beff$ to $#sci(trans-summary.at(19), sig: 4) thin "pcm"$ per Nordheim--Fuchs burst symmetry) and core-wide peak fuel, cladding, and sodium temperatures (right, with dashed blue $T_"Na,max"$ drawn over solid green $T_"clad,max"$ along the $approx 708 thin "K"$ baseline over the brief millisecond burst).],
) <fig:transient-rho-temp>

== Multi-Second Adaptive `PCQM` Relaxation & Above-Core Load-Pad Flowering

#hw-strip(phenix-meta-rows)

Longer plant transients test both macro-step adaptivity once prompt-jump dynamics decay and structural reactivity feedback mechanisms present in Phénix-class cores @iaea2014_td1742. Following a `-25 pcm` Superphénix negative reactivity insertion (`NRI` @ponomarev2022_p2), the Creusot `C14` `pcqm_ctrl` controller smoothly relaxes the spatial shape step $Delta t_"shape"$ up to #sci(m7a-cpu-card.at(16), sig: 4) ms (`500 ms` cap), enabling faster-than-real-time multi-second transients without loss of accuracy (@fig:nri-aclp left). On the Phénix End-of-Life `CRW` control-rod withdrawal benchmark @iaea2014_td1742 (`160 MW` scaled `16 × 36 RZ`, `80`-shell pins, `100 cm` bank), enabling above-core load-pad (`ACLP`) flowering ($w_"pad" = 0.5$) attenuates the asymptotic relative power rise and core $Delta T_"out"$ excursion relative to the unflowered case ($w_"pad" = 0.0$) (@tab:nri-aclp, @fig:nri-aclp right).

#figure(
  kind: table,
  block(breakable: false)[
    #table(
      columns: (1.50fr, 1.22fr, 1.28fr),
      align: (left, right, left),
      table.header([*Transient Observable*], [*Value*], [*Model / Gate*]),
      [Superphénix `-25 pcm` `NRI` max $Delta t_"shape"$ (ms)], [#sci(m7a-cpu-card.at(16), sig: 4)], [Gate $>= 5.00 times 10^1 thin "ms"$ (`pcqm_ctrl` C14)],
      [Phénix `CRW` ($w_"pad" = 0.5$ `ACLP` on)], [#sci(phenix-summary.at(2), sig: 5) $P\/P_0$], [$Delta T_"out" = #sci(phenix-summary.at(4), sig: 4) thin "K"$ · $T_"fuel" = #sci(phenix-summary.at(6), sig: 4) thin "K"$],
      [Phénix `CRW` ($w_"pad" = 0.0$ `ACLP` off)], [#sci(phenix-summary.at(3), sig: 5) $P\/P_0$], [$Delta T_"out" = #sci(phenix-summary.at(5), sig: 4) thin "K"$ (flowering off)],
    )
  ],
  caption: [Superphénix `-25 pcm` `NRI` macro-step relaxation and Phénix End-of-Life `CRW` (`160 MW` scaled `16 × 36 RZ` model, `100 cm` bank) observables comparing active vs. disabled `ACLP` flowering from #raw("docs/" + oecd-dir + "scorecard.csv") and `phenix_crw/phenix_crw_summary.csv`.],
) <tab:nri-aclp>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results/m7a_scorecard/phenix_crw/spx_nri_step_relaxation.svg", width: 100%),
    image("results/m7a_scorecard/phenix_crw/phenix_crw_power_temp.svg", width: 100%),
  ),
  caption: [Adaptive `PCQM` macro-step relaxation $Delta t_"shape"$ up to `500 ms` after a `-25 pcm` Superphénix negative reactivity insertion (left) and Phénix EOL control-rod withdrawal relative power with `ACLP` flowering ($w_"pad" = 0.5$, red) vs. disabled `ACLP` ($w_"pad" = 0.0$, dashed blue) (right).],
) <fig:nri-aclp>

= Uncertainty Quantification, Parametric Sweeps & BEPU Safety Envelopes

== Warp-Batched 33-Group Control-Rod Parametric Sweep

#hw-strip(m8c-scurve-meta-rows)

Evaluating a full #m8c-scurve-row.at(3)-point `21-SCP` control-rod worth S-curve directly on the full `919`-assembly `Tri(1) × 40L` (#m8c-scurve-row.at(1) cells, #m8c-scurve-row.at(2) energy groups) core exercises the warp-coalesced batched GPU engine across #m8c-scurve-row.at(4) simultaneous device replicas in #m8c-scurve-row.at(5) batches (#sci(m8c-scurve-row.at(12), sig: 4) GiB active lane memory; #sci(m8c-scurve-meta.at(14), sig: 4) GB/s on-device kernel throughput). Across all `21` insertion positions, batched execution recovers the independent single-core solve eigenvalues within `max` $|Delta k_"eff"| = #sci(m8c-scurve-row.at(9), sig: 3)$ (well inside the $1.0 times 10^(-10)$ parity gate) and `max` relative flux norm difference #sci(m8c-scurve-row.at(10), sig: 3), yielding a smooth total bank worth of #sci(m8c-scurve-row.at(11), sig: 5) pcm in #sci(m8c-scurve-row.at(7), sig: 3) s batched production runtime (#if m8c-scurve-energy-prorated [#sci(m8c-scurve-meta.at(15), sig: 3) J prorated energy vs. #sci(m8c-scurve-raw-energy, sig: 3) J integrated across both the batched pass and the #sci(m8c-scurve-row.at(6), sig: 3) s independent parity verification pass] else [#sci(m8c-scurve-meta.at(15), sig: 3) J metered over the batched pass, cross-checked against a #sci(m8c-scurve-row.at(6), sig: 3) s independent parity verification pass]). Because a single `220,560 × 33G` solve already saturates GPU memory bandwidth ($~1.07 thin "TB/s"$ on G4 Blackwell), replicating full BSR coefficients across #m8c-scurve-row.at(4) independent lanes limits multi-lane speedup to #sci(m8c-scurve-row.at(8), sig: 4)$times$ until CSR sparsity and unperturbed assembly blocks are shared across lanes (@tab:m8c-scurve, @fig:m8c-scurve).

#figure(
  kind: table,
  block(breakable: false)[
    #table(
      columns: (1.42fr, 1.05fr, 1.48fr),
      align: (left, right, left),
      table.header([*Parametric Sweep Observable*], [*Value*], [*Configuration / Gate*]),
      [Full-core mesh / energy groups], [#raw(m8c-scurve-row.at(0)) (#m8c-scurve-row.at(1) cells)], [#m8c-scurve-row.at(2) groups (`919` SAs)],
      [Sweep points / concurrent lanes / batches], [#m8c-scurve-row.at(3) / #m8c-scurve-row.at(4) / #m8c-scurve-row.at(5)], [Device lane footprint: #sci(m8c-scurve-row.at(12), sig: 4) GiB],
      [Batched vs. independent solve (s)], [#sci(m8c-scurve-row.at(7), sig: 4) / #sci(m8c-scurve-row.at(6), sig: 4)], [Speedup: #sci(m8c-scurve-row.at(8), sig: 4)$times$],
      [Eigenvalue / flux parity vs. independent], [#sci(m8c-scurve-row.at(9), sig: 3) / #sci(m8c-scurve-row.at(10), sig: 3)], [Gate $|Delta k| <= 1.0 times 10^(-10)$],
      [21-SCP total integral worth (pcm)], [#sci(m8c-scurve-row.at(11), sig: 5)], [Smooth 0%--100% insertion curve],
    )
  ],
  caption: [Full-core `Tri(1) × 40L × 33G` 21-point `21-SCP` warp-batched S-curve verification from `scurve_summary.csv` on GPU slot #raw(best-m8b-slot). Discrete mesh, group, point, lane, and batch counts are exact integers.],
) <tab:m8c-scurve>

#figure(
  kind: image,
  image("results_gpu/" + best-m8b-slot + "/m8c_bench/scurve/scurve.svg", width: 54%),
  caption: [Warp-batched `220,560 × 33G` 21-point `21-SCP` integral reactivity worth curve on #raw(best-m8b-slot) (`max` $|Delta k_"eff"| = #sci(m8c-scurve-row.at(9), sig: 3)$ against independent solves).],
) <fig:m8c-scurve>

== 93-Replica Wilks 95/95 Nonlinear Coupled Steady-State BEPU

#hw-strip(m8c-steady-meta-rows)

Applying i.i.d. Simple Random Sampling (`SRS`) across coupled nuclear-data (`238U`, `239-241Pu`, `23Na`, `56Fe`) and thermal-hydraulic closure uncertainties (`fuel_conductivity`, `gap_conductance`, `wall_heat_transfer`, `bundle_friction`) over `93` full-core `Tri(1) × 40L` coupled SP3 + multi-channel equilibrium replicas evaluates both second-order one-sided and exact simultaneous two-sided Wilks `95/95` tolerance limits @wilks1941 @glaeser2008 in a single pass (`0` failed replicas, #sci(m8c-steady-meta.at(14), sig: 4) GB/s on-device kernel throughput in #sci(m8c-steady-meta.at(13), sig: 3) MiB VRAM). Criticality uncertainty is dominated by `239Pu` fission ($r_s = #sci(spearman-of(m8c-steady-rows, "k_hot", "pu239_fission"), sig: 3, plus: true)$) and `238U` capture ($r_s = #sci(spearman-of(m8c-steady-rows, "k_hot", "u238_capture"), sig: 3, plus: true)$, $sigma(k) = #sci(m8c-steady-rows.at(1).at(4), sig: 4)$), whereas peak MOX fuel centerline temperature and solidus melt margin remain strictly bounded by pellet thermal conductivity and Ross--Stoute gap conductance (`95/95` upper peak fuel #sci(find-output-row(m8c-steady-rows, "t_fuel_peak_k").at(7), sig: 4) K, `95/95` lower melt margin #sci(find-output-row(m8c-steady-rows, "melt_margin_k").at(6), sig: 4) K). On thermal-hydraulic redistribution (@tab:m8c-steady, @fig:m8c-steady-cdfs), higher `bundle_friction` correlates #{ if float(spearman-of(m8c-steady-rows, "t_na_out_max_k", "bundle_friction")) < 0 [negatively with outer-core $T_"Na,out"$] else [positively with inner-core $T_"Na,out"$] } ($r_s = #sci(spearman-of(m8c-steady-rows, "t_na_out_max_k", "bundle_friction"), sig: 3, plus: true)$) and #{ if float(spearman-of(m8c-steady-rows, "min_boil_margin_k", "bundle_friction")) > 0 [positively] else [negatively] } with minimum sodium boiling margin $Delta T_"sub,min"$ ($r_s = #sci(spearman-of(m8c-steady-rows, "min_boil_margin_k", "bundle_friction"), sig: 3, plus: true)$): under fixed `16,400 kg/s` total core flow, elevating Cheng--Todreas bundle friction increases resistance proportionally more in lightly orificed `ASS1` ($K_"orif" = 10$) IC MOX channels than in orifice-dominated `ASS4` ($K_"orif" = 38$) OC MOX bundles, shifting coolant from IC to OC assemblies while higher core pressure drop $Delta P_"core"$ raises $Tsat (P)$.

#[
  #show figure.where(kind: table): set block(breakable: true)
  #figure(
    kind: table,
    block[
      #set text(size: 7.7pt)
      #set table(inset: (x: 3.4pt, y: 3.2pt))
      #table(
        columns: (1.18fr, 0.72fr, 0.96fr, 1.18fr, 1.06fr),
        align: (left, right, right, right, left),
        table.header(
          [*Steady BEPU Output*], [*Nominal*], [*Mean $plus.minus$ Std*], [*Wilks 95/95 Bounds*], [*Top Spearman Driver*],
        ),
        ..for (key, lbl, nom-idx, sig-n) in (
          ("k_hot", [Hot criticality #keff], 0, 5),
          ("t_fuel_peak_k", [Peak MOX fuel $T_"f,max"$ (K)], 1, 4),
          ("t_clad_inner_peak_k", [Inner clad $T_"ci,max"$ (K)], 2, 4),
          ("t_na_out_max_k", [Max Na outlet $T_"Na,out"$ (K)], 3, 4),
          ("min_boil_margin_k", [Min boiling margin (K)], 4, 4),
          ("peak_pin_w", [Peak pin power (W)], 5, 4),
          ("melt_margin_k", [Fuel solidus melt margin (K)], 6, 4),
        ) {
          let r = find-output-row(m8c-steady-rows, key)
          (
            lbl,
            [#sci(m8c-steady-nom.at(nom-idx), sig: sig-n)],
            [#sci(r.at(3), sig: 4) $plus.minus$ #sci(r.at(4), sig: 3)],
            [\[#sci(r.at(6), sig: 4), #sci(r.at(7), sig: 4)\]],
            top-spearman(m8c-steady-rows, r),
          )
        },
      )
    ],
    caption: [93-replica i.i.d. SRS coupled steady-state BEPU tolerance limits (second-order one-sided 95%/95% Wilks bounds) and top Spearman rank sensitivity drivers from `m8c_bench/steady/summary.csv` and `nominal.csv` (`Tri(1) × 40L` core on #raw(best-m8b-slot)).],
  ) <tab:m8c-steady>
]

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results_gpu/" + best-m8b-slot + "/m8c_bench/steady/cdf_k_hot.svg", width: 100%),
    image("results_gpu/" + best-m8b-slot + "/m8c_bench/steady/cdf_t_fuel_peak_k.svg", width: 100%),
  ),
  caption: [93-replica empirical CDFs for hot coupled multiplication factor #keff (left) and peak MOX fuel centerline temperature $T_"f,max"$ (right), drawn as staircases with the nominal value (dashed) and the one-sided Wilks 95/95 bounds (red).],
) <fig:m8c-steady-cdfs>

== Live 22-Nuclide `JEFF-3.3` 33-Group Steady-State BEPU (`NJOY2016` + `OpenMC SPH`)

#hw-strip(jeff33-meta-rows, tag: "G4-CUDA")

Substituting the live Schema #raw(jeff33-manifest.at("schema_version")) full-inventory nuclear-data library #raw(jeff33-manifest.at("library_id")) (#jeff33-manifest.at("num_groups") ECCO-33 groups @rimpault2002, #jeff33-manifest.at("nuclide_zais").len() nuclides spanning `8` actinides, $""^16"O"$, $""^23"Na"$, `9` 316Ti steel isotopes with elemental Mo conserved on $""^95"Mo"$, $""^10"B"$/$""^11"B"$, and $""^"nat""C"$ across #jeff33-manifest.at("temperature_grid_k").len() temperatures, #jeff33-manifest.at("sigma0_grid_b").len() dilutions, and #jeff33-manifest.at("region_ids").len() regions including `/region_nuclides/` state branches, `NJOY2016.80` @macfarlane2017 `PURR` + `iwt = -4` + `ERRORR` `MF=31/33/35` covariance tapes @plompen2020 across #jeff33-manifest.at("uq_covariance_zais").len() nuclides, `OpenMC 0.15.3` @romano2015 pin-reconstruction form factors, and `OpenMC` color-set volume-weighted `SPH` equivalence @hebert1993) into the #jeff33-summary.at(2)-replica i.i.d. SRS `Tri(1) × 40L × 33G` (`220,560`-cell) coupled steady-state BEPU solver completes all #jeff33-summary.at(2)/#jeff33-summary.at(2) replicas with `0` failures in #sci(jeff33-summary.at(3), sig: 4) s (`5.90 s/replica`, `95` uncertain inputs logged in `steady/inputs.csv`) on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (@tab:m8c-jeff33, @fig:m8c-jeff33-cdfs). Using `N = 93` i.i.d. SRS replicas yields both second-order one-sided `95/95` bounds and exact first-order *simultaneous two-sided `95/95`* Wilks intervals `[X_(1), X_(93)]`. Propagating live `JEFF-3.3` covariances across `/region_nuclides/` gives nominal $k_"hot" = #sci(jeff33-nom.at(0), sig: 5)$, ensemble mean $#sci(jeff33-rows.at(1).at(3), sig: 5)$, standard deviation $sigma(k_"hot") = #sci(jeff33-summary.at(5), sig: 4) thin "pcm"$, and reactivity uncertainty $sigma(rho_"hot") = sigma(k_"hot") \/ k_"hot"^2 = #sci(str(jeff33-sigma-rho-pcm), sig: 4) thin "pcm"$ (matching full-inventory CEA `COMAC-V2` @archier2014 $plus.minus 756 thin "pcm"$ within `4%`). Nominal peak MOX fuel reaches #sci(jeff33-nom.at(1), sig: 4) K with one-sided `95/95` upper bound #sci(find-output-row(jeff33-rows, "t_fuel_peak_k").at(7), sig: 4) K and simultaneous two-sided `95/95` interval \[#sci(find-output-row(jeff33-rows, "t_fuel_peak_k").at(9), sig: 4), #sci(find-output-row(jeff33-rows, "t_fuel_peak_k").at(10), sig: 4)\] K, yielding a mean melt margin of #sci(find-output-row(jeff33-rows, "melt_margin_k").at(3), sig: 4) K (one-sided lower +#sci(find-output-row(jeff33-rows, "melt_margin_k").at(6), sig: 3) K, two-sided lower #sci(find-output-row(jeff33-rows, "melt_margin_k").at(9), sig: 3) K, confirming fuel centerline margin as the limiting thermal design metric). Inner clad (two-sided upper #sci(find-output-row(jeff33-rows, "t_clad_inner_peak_k").at(10), sig: 4) K) and sodium outlet (two-sided upper #sci(find-output-row(jeff33-rows, "t_na_out_max_k").at(10), sig: 4) K, minimum boiling margin two-sided lower #sci(find-output-row(jeff33-rows, "min_boil_margin_k").at(9), sig: 4) K) remain well below boiling limits. Spearman rankings reproduce textbook SFR physics: $k_"hot"$ is governed by $""^238"U"(n,gamma)$ (`922380_mt102`, $r_s = #sci(spearman-of(jeff33-rows, "k_hot", "922380_mt102"), sig: 3)$), $""^239"Pu"$ $chi_p$ (`942390_mt1018`, $r_s = #sci(spearman-of(jeff33-rows, "k_hot", "942390_mt1018"), sig: 3)$), and $""^239"Pu"(n,f)$ (`942390_mt18`, $r_s = #sci(spearman-of(jeff33-rows, "k_hot", "942390_mt18"), sig: 3, plus: true)$); peak fuel by `fuel_conductivity` ($#sci(spearman-of(jeff33-rows, "t_fuel_peak_k", "fuel_conductivity"), sig: 3)$) and `gap_conductance` ($#sci(spearman-of(jeff33-rows, "t_fuel_peak_k", "gap_conductance"), sig: 3)$); and $T_"Na,out"$ by $""^238"U"(n,n')$ ($#sci(spearman-of(jeff33-rows, "t_na_out_max_k", "922380_mt4"), sig: 3, plus: true)$), $""^238"U"(n,n)$ ($#sci(spearman-of(jeff33-rows, "t_na_out_max_k", "922380_mt2"), sig: 3, plus: true)$), $""^16"O"(n,n)$ ($#sci(spearman-of(jeff33-rows, "t_na_out_max_k", "80160_mt2"), sig: 3, plus: true)$), and `bundle_friction` ($r_s = #sci(spearman-of(jeff33-rows, "min_boil_margin_k", "bundle_friction"), sig: 3, plus: true)$ on boiling margin).

#[
  #show figure.where(kind: table): set block(breakable: true)
  #figure(
    kind: table,
    block[
      #set text(size: 7.3pt)
      #set table(inset: (x: 2.9pt, y: 3.1pt))
      #table(
        columns: (1.12fr, 0.64fr, 0.90fr, 1.04fr, 1.04fr, 0.98fr),
        align: (left, right, right, right, right, left),
        table.header(
          [*JEFF-3.3 Steady Output*], [*Nominal*], [*Mean $plus.minus$ Std*], [*1-Sided 95/95 (m=2)*], [*2-Sided 95/95 (m=1)*], [*Top Spearman*],
        ),
        ..for (key, lbl, nom-idx, sig-n) in (
          ("k_hot", [Hot criticality #keff], 0, 5),
          ("t_fuel_peak_k", [Peak MOX fuel $T_"f,max"$ (K)], 1, 4),
          ("t_clad_inner_peak_k", [Inner clad $T_"ci,max"$ (K)], 2, 4),
          ("t_na_out_max_k", [Max Na outlet $T_"Na,out"$ (K)], 3, 4),
          ("min_boil_margin_k", [Min boiling margin (K)], 4, 4),
          ("peak_pin_w", [Peak pin power (W)], 5, 4),
          ("melt_margin_k", [Fuel solidus melt margin (K)], 6, 4),
        ) {
          let r = find-output-row(jeff33-rows, key)
          (
            lbl,
            [#sci(jeff33-nom.at(nom-idx), sig: sig-n)],
            [#sci(r.at(3), sig: 4) $plus.minus$ #sci(r.at(4), sig: 3)],
            [\[#sci(r.at(6), sig: 4), #sci(r.at(7), sig: 4)\]],
            [\[#sci(r.at(9), sig: 4), #sci(r.at(10), sig: 4)\]],
            top-spearman(jeff33-rows, r),
          )
        },
      )
    ],
    caption: [Live `93`-replica i.i.d. SRS `22`-nuclide `JEFF-3.3` Schema `2.0.0` (`v23 + PCHIP`, `NJOY2016.80` `PURR` + `iwt = -4` + `ERRORR` `MF=31/33/35` + `OpenMC 0.15.3` pin recon & volume-weighted `SPH`, `/region_nuclides/` propagated) steady-state BEPU bounds (`Tri(1) × 40L × 33G` core on `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `docs/results_gpu/g4/m8c_jeff33/`).],
  ) <tab:m8c-jeff33>
]

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results_gpu/g4/m8c_jeff33/steady/cdf_k_hot.svg", width: 100%),
    image("results_gpu/g4/m8c_jeff33/steady/cdf_t_fuel_peak_k.svg", width: 100%),
  ),
  caption: [Live `22`-nuclide `JEFF-3.3` Schema `2.0.0` (`v23 + PCHIP`) `93`-replica i.i.d. SRS empirical CDFs on `G4-CUDA` for hot coupled #keff (left, $sigma(k_"hot") = #sci(jeff33-summary.at(5), sig: 4) thin "pcm"$, $sigma(rho_"hot") = #sci(str(jeff33-sigma-rho-pcm), sig: 4) thin "pcm"$) and peak MOX fuel centerline temperature $T_"f,max"$ (right).],
) <fig:m8c-jeff33-cdfs>

== High-Capacity Whole-Core Tier 2b & 59-Lane Concurrent 33G BEPU

#hw-strip(hero-a-meta-rows, tag: "G4-CUDA")

Operating inside the `94.97 GiB` GDDR7 envelope of `NVIDIA RTX PRO 6000 Blackwell` (#sci(hero-a-tel.at(14), sig: 4) GiB / #sci(hero-a-tel.at(15), sig: 4) GB peak resident VRAM in Regime A, #sci(str(100.0 * float(hero-a-tel.at(14)) / float(hero-a-tel.at(10))), sig: 3)% utilization; #sci(hero-b-tel.at(14), sig: 4) GiB / #sci(hero-b-tel.at(15), sig: 4) GB in Regime B --- Wave 3--4 memory compaction and pipelining keep both regimes below `80 GB` and cut wall time nearly in half, fitting both Blackwell G4 and H100 `80 GB` without host swapping), `m8c-g4-hero` pushes the live `22`-nuclide `JEFF-3.3` + volume-weighted `SPH` `93`-replica simultaneous two-sided `95/95` Wilks i.i.d. SRS BEPU campaign across two distinct hardware regimes (@tab:m8c-g4-hero, @fig:m8c-g4-hero-cdfs):

- *Regime A (#hero-a-tel.at(6) concurrent lanes $times$ #hero-a-tel.at(7) batches, `Tri(1) × 40L × 33G`, `tier2b_gpu_scaled`):* Solves all #hero-a-tel.at(4)/#hero-a-tel.at(4) coupled 33-group replicas (`220,560` SP3 cells each) paired directly with explicit #hero-a-tel.at(16)-core/chunk GPU Tier 2b wire-wrapped subchannel thermal-hydraulics (`237,318` subchannels and `117,493` pins per replica) in #sci(hero-a-tel.at(18), sig: 4) s (#sci(str(float(hero-a-tel.at(18)) / float(hero-a-tel.at(4))), sig: 3) s/replica; #sci(hero-a-tel.at(19), sig: 4) s neutronics, #sci(hero-a-tel.at(20), sig: 4) s Tier 2b TH, #hero-a-tel.at(17) Picard iterations total, $|Delta k| = #sci(hero-a-par.at(4), sig: 3)$ vs. single-lane resident GPU). Crucially, while $k_"hot"$ (#sci(hero-a-nom.at(0), sig: 5) nominal, $sigma(k_"hot") = #sci(str(hero-a-sigma-k-pcm), sig: 4) thin "pcm"$, $sigma(rho_"hot") = #sci(str(hero-a-sigma-rho-pcm), sig: 4) thin "pcm"$, top Spearman driver $""^238"U"(n,gamma)$ (`922380_mt102`, $r_s = #sci(spearman-of(hero-a-rows, "k_hot", "922380_mt102"), sig: 3)$)) agrees tightly with Section 7.3's Tier 1 baseline, resolving intra-assembly subchannel mixing across all `93` replicas quantifies the true hot-spot penalty masked by assembly-homogenized TH: `+41.9 K` on $T_"Na,out,max"$ (#sci(find-output-row(hero-a-rows, "t_na_out_max_k").at(3), sig: 4) vs. #sci(find-output-row(jeff33-rows, "t_na_out_max_k").at(3), sig: 4) K), `+42.5 K` on $T_"clad,in,max"$ (#sci(find-output-row(hero-a-rows, "t_clad_inner_peak_k").at(3), sig: 4) vs. #sci(find-output-row(jeff33-rows, "t_clad_inner_peak_k").at(3), sig: 4) K; `+40.0 K` against Regime B's #sci(find-output-row(hero-b-rows, "t_clad_inner_peak_k").at(3), sig: 4) K), `+75.7 K` on mean peak fuel centerline temperature (#sci(find-output-row(hero-a-rows, "t_fuel_peak_k").at(3), sig: 4) vs. #sci(find-output-row(jeff33-rows, "t_fuel_peak_k").at(3), sig: 4) K), and `+70.7 K` on the one-sided `m = 2` (`+73.4 K` two-sided `m = 1`) `95/95` upper fuel centerline temperature (#sci(find-output-row(hero-a-rows, "t_fuel_peak_k").at(7), sig: 4) vs. #sci(find-output-row(jeff33-rows, "t_fuel_peak_k").at(7), sig: 4) K one-sided; #sci(find-output-row(hero-a-rows, "t_fuel_peak_k").at(10), sig: 4) vs. #sci(find-output-row(jeff33-rows, "t_fuel_peak_k").at(10), sig: 4) K two-sided, two-sided lower melt margin $#sci(find-output-row(hero-a-rows, "melt_margin_k").at(9), sig: 3) thin "K"$). On the identical `Tri(1) × 40L × 33G` mesh, Tier 2b also reports `+4.8%` higher mean peak pin power (#sci(find-output-row(hero-a-rows, "peak_pin_w").at(3), sig: 4) vs. #sci(find-output-row(jeff33-rows, "peak_pin_w").at(3), sig: 4) W) because `build_sa_pin_factors_from_bundle` modulates `OpenMC` pin form factors with the explicit 2D 6-neighbor assembly power gradient $(g_x, g_y)$ rather than Tier 1's stylized radial tilt ($<= 5\%$), resolving steeper corner-pin peaking bordering absorber and blanket interfaces that reinforces subchannel sodium heating inside the centerline penalty.
- *Regime B (#hero-b-tel.at(6) simultaneous lanes $times$ #hero-b-tel.at(7) batches, `Tri(1) × 20L × 33G`, `tier1_parallel`):* Packs `59` replicas simultaneously into the first GPU launch (`429.4M` live SP3 unknowns across `110,280 × 33G × 2` moments per replica) and finishes the remaining `34` replicas in batch 2 to reach $N =$ #hero-b-tel.at(4), completing all #hero-b-tel.at(4)/#hero-b-tel.at(4) replicas in #sci(hero-b-tel.at(18), sig: 4) s (#sci(str(float(hero-b-tel.at(18)) / float(hero-b-tel.at(4))), sig: 3) s/replica; #sci(hero-b-tel.at(19), sig: 4) s neutronics, #sci(hero-b-tel.at(20), sig: 3) s TH, #hero-b-tel.at(17) Picard iterations total, $|Delta k| = #sci(hero-b-par.at(4), sig: 3)$).

#[
  #show figure.where(kind: table): set block(breakable: true)
  #figure(
    kind: table,
    block[
      #set text(size: 7.4pt)
      #set table(inset: (x: 3.0pt, y: 3.0pt))
      #table(
        columns: (1.12fr, 0.96fr, 0.96fr, 0.96fr, 0.96fr),
        align: (left, right, right, right, right),
        table.header(
          [*G4 Hero Observable (`N = 93`)*], [*Regime A (`32L × 3B`, Tier 2b)*], [*Regime A 2-Sided `95/95`*], [*Regime B (`59L × 2B`, Tier 1)*], [*Regime B 2-Sided `95/95`*],
        ),
        [Mesh / TH coupling], [`Tri(1) × 40L × 33G`], [`237,318` sc / `117,493` pins], [`Tri(1) × 20L × 33G`], [`429.4M` SP3 DOFs (59L)],
        [Peak VRAM / Resident $|Delta k|$], [#sci(hero-a-tel.at(14), sig: 4) GiB (#sci(hero-a-tel.at(15), sig: 4) GB)], [#sci(hero-a-par.at(4), sig: 3) (#sci(hero-a-par.at(5), sig: 3) pcm)], [#sci(hero-b-tel.at(14), sig: 4) GiB (#sci(hero-b-tel.at(15), sig: 4) GB)], [#sci(hero-b-par.at(4), sig: 3) (#sci(hero-b-par.at(5), sig: 3) pcm)],
        [Wall time (Neut. + TH)], [#sci(hero-a-tel.at(18), sig: 4) s (#sci(hero-a-tel.at(19), sig: 4) + #sci(hero-a-tel.at(20), sig: 4))], [0/#hero-a-tel.at(4) failed (#sci(str(float(hero-a-tel.at(18)) / float(hero-a-tel.at(4))), sig: 3) s/rep)], [#sci(hero-b-tel.at(18), sig: 4) s (#sci(hero-b-tel.at(19), sig: 4) + #sci(hero-b-tel.at(20), sig: 3))], [0/#hero-b-tel.at(4) failed (#sci(str(float(hero-b-tel.at(18)) / float(hero-b-tel.at(4))), sig: 3) s/rep)],
        ..for (key, lbl, sig-n) in (
          ("k_hot", [Hot criticality #keff (mean $plus.minus$ std)], 5),
          ("t_fuel_peak_k", [Peak MOX fuel $T_"f,max"$ (K)], 4),
          ("t_clad_inner_peak_k", [Inner clad $T_"ci,max"$ (K)], 4),
          ("t_na_out_max_k", [Max Na outlet $T_"Na,out"$ (K)], 4),
          ("min_boil_margin_k", [Min boiling margin (K)], 4),
          ("peak_pin_w", [Peak pin power (W)], 4),
          ("melt_margin_k", [Fuel solidus melt margin (K)], 3),
        ) {
          let ra = find-output-row(hero-a-rows, key)
          let rb = find-output-row(hero-b-rows, key)
          (
            lbl,
            [#sci(ra.at(3), sig: sig-n) $plus.minus$ #sci(ra.at(4), sig: 3)],
            [\[#sci(ra.at(9), sig: 4), #sci(ra.at(10), sig: 4)\]],
            [#sci(rb.at(3), sig: sig-n) $plus.minus$ #sci(rb.at(4), sig: 3)],
            [\[#sci(rb.at(9), sig: 4), #sci(rb.at(10), sig: 4)\]],
          )
        },
      )
    ],
    caption: [High-capacity `22`-nuclide `JEFF-3.3` + volume-weighted `SPH` `93`-replica simultaneous two-sided `95/95` Wilks i.i.d. SRS BEPU comparison (`docs/results_gpu/g4/g4_hero/`): Regime A (`32` lanes $times$ `3` batches with #hero-a-tel.at(16)-core/chunk GPU Tier 2b `237,318`-subchannel / `117,493`-pin coupling; one-sided `m = 2` upper $T_"f,max" =$ #sci(find-output-row(hero-a-rows, "t_fuel_peak_k").at(7), sig: 4) K) vs. Regime B (`59` lanes $times$ `2` batches, `429.4M`-unknown peak launch, Tier 1 TH) on `NVIDIA RTX PRO 6000 Blackwell`.],
  ) <tab:m8c-g4-hero>
]

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results_gpu/g4/g4_hero/regime_a/cdf_k_hot.svg", width: 100%),
    image("results_gpu/g4/g4_hero/regime_a/cdf_t_fuel_peak_k.svg", width: 100%),
  ),
  caption: [G4-Hero Regime A (`Tri(1) × 40L × 33G` + explicit `237,318`-subchannel Tier 2b GPU TH, #sci(hero-a-tel.at(14), sig: 4) GiB VRAM) `93`-replica i.i.d. SRS empirical CDFs for #keff (left, $sigma(k_"hot") = #sci(str(hero-a-sigma-k-pcm), sig: 4) thin "pcm"$) and true pin-resolved peak MOX fuel centerline temperature $T_"f,max"$ (right, nominal #sci(hero-a-nom.at(1), sig: 4) K, mean #sci(find-output-row(hero-a-rows, "t_fuel_peak_k").at(3), sig: 4) K, one-sided `m = 2` upper #sci(find-output-row(hero-a-rows, "t_fuel_peak_k").at(7), sig: 4) K, two-sided `m = 1` upper #sci(find-output-row(hero-a-rows, "t_fuel_peak_k").at(10), sig: 4) K).],
) <fig:m8c-g4-hero-cdfs>

== Coupled Transient BEPU (`100 s` `CRW` & `ULOF`)

#hw-strip(m8c-trans-meta-rows)

#let n-crw = m8c-crw-rows.at(1).at(1)
#let n-ulof = m8c-ulof-rows.at(1).at(1)

Dynamic BEPU envelopes propagate #n-crw (`CRW`) and #n-ulof (`ULOF`) coupled parameter realizations through `100 s` transients on an `8 × 18` `RZ` Superphénix-scale core with exact Wilks 95/95 order-statistic fan bands (`0` failed replicas): under unprotected `100 s` Control-Rod Withdrawal (`CRW`), Doppler and gap/pellet thermal properties limit peak relative power to one-sided `95/95` upper #sci(find-output-row(m8c-crw-rows, "peak_power_rel").at(7), sig: 4) (two-sided \[#sci(find-output-row(m8c-crw-rows, "peak_power_rel").at(9), sig: 4), #sci(find-output-row(m8c-crw-rows, "peak_power_rel").at(10), sig: 4)\]) and peak fuel temperature to #sci(find-output-row(m8c-crw-rows, "peak_t_fuel_k").at(7), sig: 4) K with zero boiling replicas (0/#n-crw, minimum boiling margin one-sided `95/95` lower #sci(find-output-row(m8c-crw-rows, "min_boil_margin_k").at(6), sig: 4) K). Conversely, under Unprotected Loss of Flow (`ULOF`) with exponential primary-pump coastdown, all #n-ulof/#n-ulof replicas reach coolant boiling saturation starting at mean #sci(find-output-row(m8c-ulof-rows, "t_boil_s").at(3), sig: 4) s (`95/95` window #sci(find-output-row(m8c-ulof-rows, "t_boil_s").at(6), sig: 4)--#sci(find-output-row(m8c-ulof-rows, "t_boil_s").at(7), sig: 4) s), governed almost linearly by primary pump flow halving time ($r_s = #sci(spearman-of(m8c-ulof-rows, "t_boil_s", "flow_halving_time"), sig: 3, plus: true)$; @tab:m8c-transient, @fig:m8c-crw-fans, @fig:m8c-ulof-fans). Note that @fig:m8c-ulof-fans spans the common pre-boiling window ($0$--$16 thin "s"$) because single-phase liquid-sodium integration halts upon `BoilingAlarm` at the earliest boiling onset (#sci(find-output-row(m8c-ulof-rows, "t_boil_s").at(6), sig: 3) s), and `peak_t_na_out_k` in `transient_ulof/summary.csv` records the core-mixed sodium outlet temperature $T_"Na,mix"$ (diluted by cooler blanket channels, distinct from local hot-channel saturation near $1,235 thin "K"$).

#figure(
  kind: table,
  block(breakable: false)[
    #set text(size: 7.7pt)
    #set table(inset: (x: 3.4pt, y: 3.2pt))
    #table(
      columns: (0.72fr, 1.15fr, 0.96fr, 1.15fr, 1.06fr),
      align: (left, left, right, right, left),
      table.header(
        [*Scenario*], [*Transient Observable*], [*Mean $plus.minus$ Std*], [*Wilks 95/95 Bounds*], [*Top Spearman Driver*],
      ),
      ..for (scen, rows, key, lbl) in {
        let items = (
          ([`CRW` (100 s)], m8c-crw-rows, "peak_power_rel", [Peak power $P\/P_0$ (-)]),
          ([`CRW` (100 s)], m8c-crw-rows, "peak_t_fuel_k", [Peak fuel $T_"f,max"$ (K)]),
          ([`CRW` (100 s)], m8c-crw-rows, "peak_t_clad_inner_k", [Inner clad $T_"ci,max"$ (K)]),
          ([`CRW` (100 s)], m8c-crw-rows, "min_boil_margin_k", [Min boiling margin (K)]),
          ([`ULOF` (100 s)], m8c-ulof-rows, "peak_t_fuel_k", [Peak fuel $T_"f,max"$ (K)]),
          ([`ULOF` (100 s)], m8c-ulof-rows, "peak_t_clad_inner_k", [Inner clad $T_"ci,max"$ (K)]),
          ([`ULOF` (100 s)], m8c-ulof-rows, "peak_t_na_out_k", [Mixed Na outlet $T_"Na,mix"$ (K)]),
        )
        if has-output-row(m8c-ulof-rows, "peak_t_na_max_k") {
          items.push(([`ULOF` (100 s)], m8c-ulof-rows, "peak_t_na_max_k", [Peak hot-ch. Na $T_"Na,max"$ (K)]))
        }
        items.push(([`ULOF` (100 s)], m8c-ulof-rows, "t_boil_s", [Sodium boiling onset (s)]))
        items
      } {
        let r = find-output-row(rows, key)
        (
          scen,
          lbl,
          [#sci(r.at(3), sig: 4) $plus.minus$ #sci(r.at(4), sig: 3)],
          [\[#sci(r.at(6), sig: 4), #sci(r.at(7), sig: 4)\]],
          top-spearman(rows, r),
        )
      },
    )
  ],
  caption: [Transient BEPU one-sided 95/95 Wilks safety bounds and dominant Spearman rank sensitivity drivers across unprotected `100 s` `CRW` (#m8c-crw-rows.at(1).at(1) replicas, `0` boiling) and `ULOF` (#m8c-ulof-rows.at(1).at(1) replicas, all boiling) from `transient_crw/summary.csv` and `transient_ulof/summary.csv`.],
) <tab:m8c-transient>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results_gpu/" + best-m8b-slot + "/m8c_bench/transient_crw/fan_power_rel.svg", width: 100%),
    image("results_gpu/" + best-m8b-slot + "/m8c_bench/transient_crw/fan_t_fuel_max_k.svg", width: 100%),
  ),
  caption: [#m8c-crw-rows.at(1).at(1)-replica `100 s` `CRW` shaded Wilks 95/95 envelopes, with the ensemble mean, for relative power $P(t) \/ P_0$ (left) and peak MOX fuel centerline temperature $T_"f,max" (t)$ (right, `0/`#m8c-crw-rows.at(1).at(1) boiling).],
) <fig:m8c-crw-fans>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results_gpu/" + best-m8b-slot + "/m8c_bench/transient_ulof/fan_t_clad_inner_max_k.svg", width: 100%),
    image("results_gpu/" + best-m8b-slot + "/m8c_bench/transient_ulof/fan_min_boil_margin_k.svg", width: 100%),
  ),
  caption: [#m8c-ulof-rows.at(1).at(1)-replica `100 s` `ULOF` shaded Wilks 95/95 envelopes, with the ensemble mean, for peak inner-cladding temperature $T_"ci,max" (t)$ (left) and minimum sodium boiling margin $Delta T_"sub,min" (t)$ (right, all boiling between #sci(find-output-row(m8c-ulof-rows, "t_boil_s").at(6), sig: 3) s and #sci(find-output-row(m8c-ulof-rows, "t_boil_s").at(7), sig: 3) s; plotted across the common $0$--$16 thin "s"$ pre-boiling integration window before the first `BoilingAlarm`).],
) <fig:m8c-ulof-fans>

= Local Explicit Pin-Mesh Neutronics Cutout (Tier 3)

#hw-strip(m9-meta-rows, tag: "G4-CUDA")

== Embedded Conformal Pin-Cell Discretization & Variable-Partition `odCMFD`

While Tier 1 (`Tri(1)`/`Tri(2)`) reconstruction relies on single-assembly form factors multiplied by coarse triangle fluxes, steep flux depressions around partially inserted $"B"_4"C"$ control rods (`SCP`) and steel start-up diluents (`DIMEP`) introduce intra-assembly spectral and spatial gradients that homogenized assembly equivalence only approximates. To quantify these local heterogeneity effects directly without meshing all `919` assemblies at pin scale, *Atome* embeds an exact conformal 2D/3D hybrid pin-cell cutout (`PinCutoutHex2dMesh` extruded to `PinCutoutHexZMesh` across $n_z = #m9-a.at(5)$ axial planes) inside any target 7-assembly hexagonal cluster while preserving homogenized `Hex1` (`Fast`/`Standard`/`Fine`, `1` cell/SA) or `Tri(1)` (`Ultra`/`Extreme`, `6` cells/SA) background assemblies over the surrounding `912` core assemblies (`C35` `overlay_flat_intervals` stitches mismatched flat segments with zero hanging nodes). Inside each target cutout assembly---MOX (`271` Voronoi pin hexagons + `60` pin-matched hexcan/coolant/inter-wrapper rim polygons = `331` cells/plane), `SCP` (`31` $"B"_4"C"$ absorber pins + `24` guide-tube/wrapper rim polygons = `55` cells/plane), or `DIMEP` (`85` steel diluent rods + `36` wrapper/coolant rim polygons = `121` cells/plane)---cells couple through exact `C33` variable-partition CSR `1G-odCMFD` aggregation, `C34` 3D cutout indexing and area/nuclide conservation lemmas, `C35` flat-interface overlay, and atom-conserving pin-local Bondarenko self-shielding with Bell--Wigner--Dancoff escape cross sections @hebert2020 @bell1970 ($beta_"Bell" (1 - D) \/ overline(ell)$).

Both canonical Superphénix CMP cutout clusters (@tab:m9-summary) are evaluated on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`G4-CUDA`, `1,591.6 GB/s` sustained kernel BW, `13.96 GiB` peak VRAM) at `Extreme` precision (`Tri(1)` matching background across the `912` surrounding SAs = `5,472` triangles/plane, $n_z = #m9-a.at(5)$, $n_g = #m9-a.at(6)$) using the coupled 10-region `1968G -> 33G` `22`-nuclide Schema `2.0.0` `JEFF-3.3` + `OpenMC 0.15.3` library (`JEFF-3.3-ECCO33-SPX-V20-COV` with `/region_nuclides/`, current-weighted `f_p1`, and volume-weighted `SPH` factors) under half-inserted (`50 cm`) `SCP` control banks with coupled `SubchannelThModel` pin-by-pin feedback:
- *Cluster A (`ring4_scp_7sa`):* Central Ring-4 `SCP` absorber `(2, 2)` surrounded by six `IC_MOX` assemblies (`5,472 + 6 × 331 + 55 = 7,513` 2D cells, `300,520` 3D cells = `19.8M` #SP3 unknowns across `33` groups, `1,657` explicit pins: `31` $"B"_4"C"$ + `1,626` MOX).
- *Cluster B (`outer_scp_dimep_7sa`):* Interface outer-curtain `SCP` `(-9, 4)` paired face-to-face with steel `DIMEP` `(-8, 3)` and five adjacent `IC_MOX`/`OC_MOX` neighbors (`5,472 + 5 × 331 + 55 + 121 = 7,303` 2D cells, `292,120` 3D cells, `1,471` explicit pins/rods: `31` $"B"_4"C"$ + `85` steel `DIMEP` rods + `1,355` MOX).

#figure(
  kind: table,
  block[
    #set text(size: 7.7pt)
    #set table(inset: (x: 4pt, y: 2.9pt))
    #table(
      columns: (1.55fr, 0.90fr, 0.90fr),
      align: (left, right, right),
      table.header(
        [*Tier 3 Metric / Gate (`JEFF-3.3` `33G`)*], [*Cluster A (`ring4_scp_7sa`)*], [*Cluster B (`outer_scp_dimep_7sa`)*],
      ),
      [2D / 3D Hybrid Cells (`nz =` #m9-a.at(5), #raw(m9-a.at(6) + "G"))], [#raw(m9-a.at(2)) / #raw(m9-a.at(3))], [#raw(m9-b.at(2)) / #raw(m9-b.at(3))],
      [Explicit Pin / Rod Cells], [#raw(m9-a.at(4))], [#raw(m9-b.at(4))],
      [Isothermal Tier 1 Homogenized #keff], [#sci(m9-a.at(7), sig: 7)], [#sci(m9-b.at(7), sig: 7)],
      [Tier 3 Explicit Geometry Shift $Delta k_"spatial"$ (pcm)], [#sci(m9-a.at(9), sig: 4, plus: true)], [#sci(m9-b.at(9), sig: 4, plus: true)],
      [Tier 3 Pin-Local Escape XS Shift $Delta k_"het"$ (pcm)], [#sci(m9-a.at(11), sig: 4, plus: true)], [#sci(m9-b.at(11), sig: 4, plus: true)],
      [Coupled Hot Full-Power Tier 3 #keff (#raw(m9-a.at(14)) Picard)], [#sci(m9-a.at(12), sig: 7)], [#sci(m9-b.at(12), sig: 7)],
      [Discrete Forward--Adjoint Parity $|k^dagger - k|$ (pcm)], [#sci(m9-a.at(13), sig: 3)], [#sci(m9-b.at(13), sig: 3)],
      [Pin Power Difference vs. Tier 1 (`RMS` / Max)], [#sci(m9-a.at(15), sig: 4)% / #sci(m9-a.at(16), sig: 4)%], [#sci(m9-b.at(15), sig: 4)% / #sci(m9-b.at(16), sig: 4)%],
      [Peak Fuel Centerline $T_"f,max"$ (Tier 2a $arrow.r$ Tier 3)], [#sci(m9-a.at(17), sig: 5) $arrow.r$ #sci(m9-a.at(18), sig: 5) K], [#sci(m9-b.at(17), sig: 5) $arrow.r$ #sci(m9-b.at(18), sig: 5) K],
      [Peak Inner Cladding $T_"ci,max"$ (Tier 2a $arrow.r$ Tier 3)], [#sci(m9-a.at(19), sig: 4) $arrow.r$ #sci(m9-a.at(20), sig: 4) K], [#sci(m9-b.at(19), sig: 4) $arrow.r$ #sci(m9-b.at(20), sig: 4) K],
      [Peak Coolant Outlet $T_"Na,out"$ (Tier 2a $arrow.r$ Tier 3)], [#sci(m9-a.at(21), sig: 4) $arrow.r$ #sci(m9-a.at(22), sig: 4) K], [#sci(m9-b.at(21), sig: 4) $arrow.r$ #sci(m9-b.at(22), sig: 4) K],
      [Atom Cons. / Pin Power Parity / TH Energy Bal.], [#sci(m9-a.at(23), sig: 2) / #sci(m9-a.at(24), sig: 2) / #sci(m9-a.at(25), sig: 2)], [#sci(m9-b.at(23), sig: 2) / #sci(m9-b.at(24), sig: 2) / #sci(m9-b.at(25), sig: 2)],
      [Wall-Clock Time (s)], [#sci(m9-a.at(26), sig: 4)], [#sci(m9-b.at(26), sig: 4)],
    )
  ],
  caption: [Tier 3 local explicit pin-mesh cutout summary for Superphénix CMP Cluster A (`ring4_scp_7sa`) and Cluster B (`outer_scp_dimep_7sa`) at `Extreme` precision (`Tri(1)` background, `nz =` #m9-a.at(5), #m9-a.at(6) `JEFF-3.3` energy groups with `22`-nuclide + `SPH` library on `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `docs/results_gpu/g4/m9_bench/m9_summary.csv`).],
) <tab:m9-summary>

Because `Extreme` uses the exact same `Tri(1)` background over all `912` unrefined assemblies as the Tier 1 reference ($k_"Tier1,iso" = #sci(m9-a.at(7), sig: 7)$), $Delta k_"spatial"$ isolates the pure 7-SA explicit pin-geometry effect cleanly: #sci(m9-a.at(9), sig: 3, plus: true) pcm (Cluster A) and #sci(m9-b.at(9), sig: 3, plus: true) pcm (Cluster B). Enabling atom-conserving Bell--Wigner--Dancoff pin-local escape cross sections and separated pin/rim compositions contributes #sci(m9-a.at(11), sig: 3, plus: true) pcm and #sci(m9-b.at(11), sig: 3, plus: true) pcm (`C34` atom conservation error `<= 2.89e-16`), while exact transposed discrete adjoint parity across `300,520 × 33G` unknowns holds to #sci(m9-a.at(13), sig: 3) pcm and #sci(m9-b.at(13), sig: 3) pcm (@tab:m9-summary). Under `919`-SA `MultiChannelThModel` coupling on the commissioning-audited `1968G -> 33G` library @garcia2019, full `22`-nuclide $""^16"O"$ + stainless-steel moderation softens the fast spectrum into the $""^238"U"$ Doppler resonance band and yields $Delta k = -279.3 thin "pcm"$ ($Delta rho = -288.9 thin "pcm"$, `Cluster A`: $0.9846139 arrow.r 0.9818208$) and $Delta k = -279.5 thin "pcm"$ ($Delta rho = -289.1 thin "pcm"$, `Cluster B`: $0.9846407 arrow.r 0.9818455$) coupled HFP defects---`4.2x` stronger than the earlier `10`-nuclide $""^16"O"$-absent starter bundle (`-66 pcm`).

== Pin-Scale Flux Depressions, Form-Factor Bias & Direct TH Coupling

In contrast to Tier 1 pin-power reconstruction---which multiplies OpenMC single-assembly form factors onto coarse `Tri(1)` fluxes---explicit pin transport resolves steep intra-assembly spectral hardening and flux depressions bordering half-inserted $"B"_4"C"$ absorbers and steel diluents (@fig:m9-cluster-a and @fig:m9-cluster-b, where `Tier 3 Homog. XS` folds homogenized wrapper/coolant rim fission onto the `271` MOX pins so SA linear power is strictly conserved). On coupled `1968G -> 33G` `22`-nuclide `JEFF-3.3` + `SPH`, pin-by-pin linear power differs from OpenMC form-factor reconstruction by #sci(m9-a.at(15), sig: 3)% `RMS` (#sci(m9-a.at(16), sig: 3)% max corner shift) on Cluster A and #sci(m9-b.at(15), sig: 3)% `RMS` (#sci(m9-b.at(16), sig: 3)% max bordering the `SCP`/`DIMEP` interface) on Cluster B. Across `6` direct neutronics--`SubchannelThModel` Picard iterations (`<=` #sci(m9-a.at(25), sig: 3) enthalpy balance), Cluster A limiting assembly `SA #531 (2,3)` cools from #sci(m9-a.at(17), sig: 5) to #sci(m9-a.at(18), sig: 5) K while core-facing `SA #496 (1,2)` heats `+34.5 K` (#sci(m9-sa-a-rows.at(1).at(6), sig: 5) $arrow.r$ #sci(m9-sa-a-rows.at(1).at(7), sig: 5) K), and Cluster B (@tab:m9-sa-comp) shifts total MOX cluster power by `-2.57%` (`45.59 -> 44.42 MW`) under volume-weighted `SPH` while cooling limiting `OC_MOX (-9,3)` by `-115.9 K` (#sci(m9-sa-b-rows.at(3).at(6), sig: 5) $arrow.r$ #sci(m9-sa-b-rows.at(3).at(7), sig: 5) K), `277 K` below the `3,023 K` MOX solidus with zero melt alarms.

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results_gpu/g4/m9_bench/m9_ring4_scp_7sa_flux_map.svg", width: 100%),
    image("results_gpu/g4/m9_bench/m9_ring4_scp_7sa_pin_power_map.svg", width: 100%),
    image("results_gpu/g4/m9_bench/m9_ring4_scp_7sa_pin_residual_map.svg", width: 100%),
    image("results_gpu/g4/m9_bench/m9_ring4_scp_7sa_radial_transect.svg", width: 100%),
  ),
  caption: [Superphénix Cluster A (`ring4_scp_7sa`, `1,657` explicit pins, `Extreme` `33G` `22`-nuclide `JEFF-3.3` + `SPH` on `G4-CUDA`): midplane scalar flux (top-left), coupled MOX pin linear power $q'$ (`W/cm`, top-right), pin-by-pin Tier 3 minus Tier 1 power residual (bottom-left), and azimuthal-mean MOX pin linear power $q'$ (`W/cm`) vs. radial distance from the Ring-4 `SCP` `(2, 2)` axis comparing Tier 1 reconstructed, Tier 3 homogenized XS, and Tier 3 heterogeneous + direct TH (bottom-right).],
) <fig:m9-cluster-a>

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("results_gpu/g4/m9_bench/m9_outer_scp_dimep_7sa_flux_map.svg", width: 100%),
    image("results_gpu/g4/m9_bench/m9_outer_scp_dimep_7sa_pin_power_map.svg", width: 100%),
    image("results_gpu/g4/m9_bench/m9_outer_scp_dimep_7sa_pin_residual_map.svg", width: 100%),
    image("results_gpu/g4/m9_bench/m9_outer_scp_dimep_7sa_radial_transect.svg", width: 100%),
  ),
  caption: [Superphénix Cluster B (`outer_scp_dimep_7sa`, `1,471` explicit pins/rods, `Extreme` `33G` `22`-nuclide `JEFF-3.3` + `SPH` on `G4-CUDA`): midplane scalar flux (top-left), coupled MOX pin linear power $q'$ (`W/cm`, top-right), Tier 3 minus Tier 1 residual (bottom-left), and azimuthal-mean MOX pin linear power $q'$ (`W/cm`) vs. radial distance from the outer `SCP` `(-9, 4)` / `DIMEP` `(-8, 3)` interface comparing Tier 1 reconstructed, Tier 3 homogenized XS, and Tier 3 heterogeneous + direct TH (bottom-right).],
) <fig:m9-cluster-b>

#figure(
  kind: table,
  block[
    #set text(size: 7.7pt)
    #set table(inset: (x: 4pt, y: 2.8pt))
    #table(
      columns: (0.38fr, 0.48fr, 1.04fr, 0.60fr, 0.60fr, 1.05fr, 1.05fr, 0.60fr),
      align: (right, right, left, right, right, right, right, right),
      table.header(
        [*SA*], [*(q, r)*], [*Zone*], [*T1 (MW)*], [*T3 (MW)*], [*T2a $arrow.r$ T3 $T_"f,max"$ (K)*], [*T2a $arrow.r$ T3 $T_"ci,max"$ (K)*], [*TH Bal.*],
      ),
      ..for i in range(1, m9-sa-b-rows.len()) {
        let r = m9-sa-b-rows.at(i)
        let is-nonfuel = r.at(6) == "N/A"
        (
          [#r.at(0)],
          [#raw("(" + r.at(1) + "," + r.at(2) + ")")],
          [#raw(r.at(3))],
          [#sci(r.at(4), sig: 4)],
          [#sci(r.at(5), sig: 4)],
          if is-nonfuel { [—] } else { [#sci(r.at(6), sig: 5) $arrow.r$ #sci(r.at(7), sig: 5)] },
          if is-nonfuel { [—] } else { [#sci(r.at(8), sig: 4) $arrow.r$ #sci(r.at(9), sig: 4)] },
          [#sci(r.at(12), sig: 2)],
        )
      },
    )
  ],
  caption: [Assembly-by-assembly Tier 1/2a vs. coupled Tier 3 thermal-hydraulic response across Cluster B (`m9_outer_scp_dimep_7sa_sa_comparison.csv`).],
) <tab:m9-sa-comp>

= Cross-Architecture Numerical Verification & Synthesis

== GPU vs. FP64 CPU-Oracle Numerical Equivalence

Because hand-written deterministic two-pass GPU reductions (zero external `cuSPARSE` or `cuBLAS` calls) evaluate additions in a fixed block-tree order distinct from sequential host summation, CUDA correctness is enforced continuously through a four-suite SHA-256-locked FP64 CPU-oracle equivalence battery covering: (1) #SP3 sparse matrix-vector operator parity and narrowed `f32` preconditioning; (2) full `919`-assembly Superphénix `Conf1` forward criticality, discrete adjoint #keffAdj, and `117,493`-pin power reconstruction; (3) batched `CRAM-16` depletion matrix exponential conservation and nuclide parity; and (4) whole-core wire-wrapped `546`-/`186`-subchannel thermal-hydraulics (@tab:gpu-oracle). On the active GPU configuration (#raw(best-m8b-slot)), all ten equivalence gates clear cleanly, achieving `<= 1.0e-13` agreement on #keff (#sci(m8b-parity-rows.at(3).at(2), sig: 3)), `<= 1.0e-15` on `117,493`-pin power reconstruction (#sci(m8b-parity-rows.at(5).at(2), sig: 3)), `<= 1.0e-14` closed-chain atom conservation in `CRAM-16`, and `<= 5.0e-11 K` subchannel coolant/pin agreement against CPU fixtures.

#figure(
  kind: table,
  block[
    #set text(size: 8.1pt)
    #set table(inset: (x: 4.5pt, y: 3.3pt))
    #table(
      columns: (0.95fr, 1.35fr, 1.05fr, 0.90fr),
      align: (left, left, right, left),
      table.header(
        [*Suite*], [*Observable*], [*Measured Value*], [*Acceptance Gate*],
      ),
      ..for i in range(1, m8b-parity-rows.len()) {
        let r = m8b-parity-rows.at(i)
        let pend = r.at(4) == "PENDING" or r.at(2) == "N/A"
        (
          [#raw(r.at(0))],
          [#raw(r.at(1))],
          if pend { [_Pending_] } else { [#sci(r.at(2), sig: 3) (#r.at(4))] },
          [#raw(r.at(3))],
        )
      },
    )
  ],
  caption: [Four-suite CPU-oracle numerical equivalence gates on active GPU slot #raw(best-m8b-slot) (#raw("docs/results_gpu/" + best-m8b-slot + "/m8b_oracle_parity.csv")) verifying GPU `SpMV`, narrowed `f32` preconditioning, 919-SA `Conf1` & `117,493`-pin reconstruction, batched `CRAM-16`, and Tier 2b subchannel TH against SHA-256 CPU fixtures.],
) <tab:gpu-oracle>

== Multi-Preset Superphénix Commissioning & Continuous-Energy OpenMC `C - E` Benchmark

#hw-strip(m10-meta-rows, tag: "G4-CUDA")

Current production validation anchors the `919`-assembly Superphénix solver directly against continuous-energy (`CE`) `OpenMC 0.15.3` @romano2015 across three commissioning states (`C1D`, `CMP`, `Nominal`) and three `CMP` reactivity effects (`21-SCP` rod worth, fissile sodium void, and fuel Doppler $K_D$) using the branched 24-region `22`-nuclide `JEFF-3.3` `v23 + PCHIP` library (`PURR` + `iwt = -4` ECCO-1968 $arrow.r$ 33G, `current-s1`, default Fritsch--Carlson PCHIP in $ln sigZero$; @tab:m10-ce-summary). All three unrodded cores pass raw $abs(Delta rho_"data") <= 32 thin "pcm"$ without cancellation, all three `CMP` reactivity effects pass the APOLLO3 @faure2019 gates, and 3D `DGFEM-P1` $S_N$ $S_4 P_3$ (`Tri(1) × 40L`) closes total `CMP` reactivity error to $+4.0 thin "pcm"$ ($+35.5_"data" - 31.5_"solver"$, $Delta k = +4.3 thin "pcm"$ vs. the 600-batch `hom` reference $k_"CE" = 1.037808 plus.minus 8.2 thin "pcm"$). The portable 9-state (`7 hom` + `2 het`) multi-seed VPS `OpenMC CE` campaign (`scripts/vps_openmc_run.sh`) is running to tighten reference statistics to `2`--`4 pcm`.

#figure(
  kind: table,
  block[
    #set text(size: 7.7pt)
    #set table(inset: (x: 4.0pt, y: 3.3pt))
    #table(
      columns: (1.45fr, 1.35fr, 1.15fr, 0.95fr),
      align: (left, left, left, left),
      table.header(
        [*Case / Observable*], [*Solver / Value*], [*Error vs. OpenMC CE*], [*APOLLO3 Gate*],
      ),
      [`CMP` core (`Tri(2)` NEM, `nz = 18`)], [$Delta rho_"data" = +31.8 thin "pcm"$; $Delta rho_"total" = -28.3 thin "pcm"$], [$Delta k = -30.5 thin "pcm"$; C3 power $0.55 \/ 0.66 \/ 1.46 thin %$], [$abs(Delta rho) <= 32 thin "pcm"$; $0.6 \/ 1.0 \/ 2.1 thin %$ (PASS)],
      [`C1D` core (`Tri(2)` NEM, `nz = 18`)], [$Delta rho_"data" = +26.4 thin "pcm"$; $Delta rho_"total" = -25.8 thin "pcm"$], [$Delta k = -26.0 thin "pcm"$; C3 power $0.38 \/ 0.45 \/ 1.09 thin %$], [$abs(Delta rho) <= 32 thin "pcm"$; $0.6 \/ 1.0 \/ 2.1 thin %$ (PASS)],
      [`Nominal` core (`Tri(2)` NEM, `nz = 18`)], [$Delta rho_"data" = +28.5 thin "pcm"$; $Delta rho_"total" = -29.6 thin "pcm"$], [$Delta k = -33.1 thin "pcm"$ ($k^2 approx 1.12$); C3 power $0.29 \/ 0.34 \/ 0.81 thin %$], [$abs(Delta rho) <= 32 thin "pcm"$; $0.6 \/ 1.0 \/ 2.1 thin %$ (PASS)],
      [`CMP` `21-SCP` rod worth], [$-9213.9$ vs. $-9326.5 plus.minus 14.8 thin "pcm"$], [$+112.5 thin "pcm"$ ($-1.21 thin %$)], [$<= 1.8 thin %$ (PASS)],
      [`CMP` fissile Na void worth], [$+1825.9$ vs. $+1803.7 plus.minus 10.3 thin "pcm"$], [$+22.2 thin "pcm"$ ($+1.23 thin %$)], [$<= 47 thin "pcm"$ & $<= 2.6 thin %$ (PASS)],
      [`CMP` fuel Doppler $KD$], [$-1092.1$ vs. $-1077.9 plus.minus 5.5 thin "pcm"$], [$-14.2 thin "pcm"$ ($+1.32 thin %$)], [$<= 3 thin %$ (PASS)],
      [`CMP` 3D `DGFEM-P1` $S_N$ $S_4 P_3$ (`Tri(1) × 40L`)], [$k = 1.037851$ vs. $1.037808 plus.minus 8.2 thin "pcm"$ ($+35.5_"data" - 31.5_"solver"$)], [$Delta rho = +4.0$ ($Delta k = +4.3 thin "pcm"$); C3 power $0.87 \/ 0.99 \/ 2.04 thin %$], [$abs(Delta rho)$ PASS; `Tri(2)` GPU power target],
    )
  ],
  caption: [Headline 22-nuclide `JEFF-3.3` Superphénix validation (`v23 + PCHIP`, branched 24-region `1968G -> 33G`, `PURR` + `iwt = -4`, `current-s1`) against continuous-energy `OpenMC 0.15.3` (`hom` decks; C3-folded fissile power reported as mean / RMS / max). Matches `ATOME-SPEC-01` Table 6 and Paper 1 Table 7.],
) <tab:m10-ce-summary>

=== Historical Diagnostic Progression (Stylized MOX $arrow.r$ Plant Audit $arrow.r$ `v23 + PCHIP`)

For root-cause traceability, @tab:m10-ce-historical and @fig:m10-ce-power-diff preserve the earlier stylized homogeneous `G4-CUDA` baseline (`docs/results_gpu/g4/m10_ce/`, `100,000` particles $times$ `150` active batches after `50` inactive batches = `15M` active histories per core, `--hom-ce`), which isolated three distinct biases prior to the `v23 + PCHIP` solution above:

- *Differential Commissioning, Radial Power Parity & $C_3$ Source-Tilt Folding:* Replacement reactivity swings matched `OpenMC CE` tightly even before the MOX audit: `CMP -> Nominal` (`18` `DIMEP` dummies replaced by `IC_MOX`) yielded $+#sci(m10-cross.at(2).at(1), sig: 5) thin "pcm"$ vs. $+#sci(m10-cross.at(2).at(2), sig: 5) thin "pcm"$ ($C - E = #sci(m10-cross.at(2).at(3), sig: 3) thin "pcm"$, $0.58 sigma$), and `C1D -> CMP` (`33` dummies) yielded $+#sci(m10-cross.at(1).at(1), sig: 5) thin "pcm"$ vs. $+#sci(m10-cross.at(1).at(2), sig: 5) thin "pcm"$ ($C - E = #sci(m10-cross.at(1).at(3), sig: 3) thin "pcm"$, `3.2%` relative). Raw MOX power `RMS` (`2.52%`--`3.63%`) collapsed to `0.58%` (`C1D`), `2.15%` (`CMP`), and `2.27%` (`Nominal`) once `OpenMC`'s 50-inactive-batch 1st-harmonic dipole (`1.89%`--`2.88%` internal $C_3$ asymmetry vs. `0.0000%` for Atome) was $C_3$-folded.
- *Isolation of Escape-XS, `33G` Weighting Bias & Plant MOX Inventory:* Zeroing pin-scale escape cross sections ($Sigma_e = 1.40 arrow.r 0 thin "cm"^(-1)$) recovered `+1,662` to `+1,764 pcm` and flagged (1) the missing `1968G -> 33G` elastic flux dips (`-3,073` to `-3,166 pcm` uniform bias) and (2) the stylized MOX smear density sitting `~+10,000 pcm` above historical commissioning (`1.1584` vs. `1.0392` @garcia2019).

#[
  #show figure.where(kind: table): set block(breakable: true)
  #figure(
    kind: table,
    block[
      #set text(size: 7.3pt)
      #set table(inset: (x: 2.8pt, y: 3.1pt))
      #table(
        columns: (0.72fr, 0.72fr, 0.78fr, 0.74fr, 0.66fr, 1.05fr, 0.84fr, 0.84fr),
        align: (left, right, right, right, right, right, right, right),
        table.header(
          [*Preset*], [*MOX / DIMEP*], [*Atome $k_"ARO"$*], [*`21-SCP` (pcm)*], [*`SAC3` (pcm)*], [*OpenMC CE $k_"eff"$ ($plus.minus sigma$)*], [*`C - E` $Delta rho$ (pcm)*], [*MOX RMS (Max)*],
        ),
        ..for (idx, lbl) in ((2, "C1D"), (1, "CMP"), (3, "Nominal")) {
          let r = m10-rows.at(idx)
          (
            [*#lbl*],
            [#r.at(1) / #r.at(2)],
            [#sci(r.at(5), sig: 7)],
            [#sci(r.at(7), sig: 5)],
            [#sci(r.at(10), sig: 4)],
            [#sci(r.at(17), sig: 7) $plus.minus$ #sci(r.at(18), sig: 3)],
            [#sci(r.at(20), sig: 5)],
            [#sci(r.at(21), sig: 3)% (#sci(r.at(22), sig: 3)%)],
          )
        },
        [*`C1D -> CMP`*], [33 dummies], [—], [—], [—], [OpenMC: #sci(m10-cross.at(1).at(2), sig: 5, plus: true) pcm], [#sci(m10-cross.at(1).at(3), sig: 3) pcm], [Atome: #sci(m10-cross.at(1).at(1), sig: 5, plus: true) pcm],
        [*`CMP -> Nom.`*], [18 DIMEP], [—], [—], [—], [OpenMC: #sci(m10-cross.at(2).at(2), sig: 5, plus: true) pcm], [#sci(m10-cross.at(2).at(3), sig: 3) pcm], [Atome: #sci(m10-cross.at(2).at(1), sig: 5, plus: true) pcm],
      )
    ],
    caption: [Historical pre-audit stylized-MOX `M10` baseline (`docs/results_gpu/g4/m10_ce/`, superseded by @tab:m10-ce-summary after the plant MOX audit and coupled `1968G -> 33G` `v23 + PCHIP` rebuild).],
  ) <tab:m10-ce-historical>
]

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 5pt,
    image("results_gpu/g4/m10_ce/spx_ce_power_diff_c1d.svg", width: 100%),
    image("results_gpu/g4/m10_ce/spx_ce_power_diff_cmp.svg", width: 100%),
    image("results_gpu/g4/m10_ce/spx_ce_power_diff_nominal.svg", width: 100%),
  ),
  caption: [Historical stylized-MOX `919`-assembly MOX fission-power relative difference $(P_"Atome" - P_"OpenMC") \/ P_"OpenMC"$ (`%`) vs. continuous-energy `OpenMC 0.15.3` (`15M` active histories per core) across `C1D` (`325` MOX, `RMS = 2.52%` raw / `0.58%` $C_3$-folded, left), `CMP` (`358` MOX, `RMS = 3.63%` raw / `2.15%` $C_3$-folded, center), and `Nominal` (`376` MOX, `RMS = 2.99%` raw / `2.27%` $C_3$-folded, right); the visible azimuthal dipole across panels is `OpenMC`'s 50-inactive-batch source sloshing (`1.89%`--`2.88%` internal $C_3$ asymmetry vs. `0.0000%` for Atome).],
) <fig:m10-ce-power-diff>

*Intermediate 2026-12-17 Milestone (before `v23 + PCHIP`):* Reconciling the plant MOX smear density and Pu vector (@garcia2019 @garcia2019_flux) brought `OpenMC 0.15.3` (`350` batches / `150` inactive, `statepoint.350.h5`) onto $k_"eff" = 1.038172 plus.minus 16.0 thin "pcm"$ (later refined to $1.037808 plus.minus 8.2 thin "pcm"$ at `600` active batches, `statepoint.800.h5`), closed `ic_mox` 1-group macroscopic XS to `<= 0.05%` via coupled 10-region `1968G -> 33G` collapse + `MF=6/MT=18` `chi_matrix`, and brought 3D `DGFEM-P1` $S_N$ $P_3$ to `-149.8 pcm` (`+171.8 pcm` residual leakage from 0D `f_p1`), subsequently eliminated by `current-s1` + branched 24-region `v23 + PCHIP` in @tab:m10-ce-summary.

== Synthesis of Quantitative Findings & Companion Volumes

Across all eight physical modeling levels examined in Chapters 2--8, the formally verified pure-Rust and CUDA *Atome* solvers establish consistent multi-scale conservation, numerical convergence, and cross-architecture equivalence:

- *Transport, Adjoint & Acceleration (Chapter 2):* Forward--adjoint eigenvalue duality holds to #sci(kr.at(2), sig: 4) pcm on `1,646,400`-cell 3D Hex-Z `TransportSP3`, Level 2 Trigonal-$Z$ `NEM` reaches bare-core Richardson order $p = 3.54$--$3.84$ (`4.30x` axial error reduction at 8 planes), and `1G-CMFD` cuts `33G` `SPX-919-33G` transport sweeps by #sci(m7b-cmfd-rows.at(8).at(9), sig: 3)-fold to within $#sci(m7b-cmfd-rows.at(8).at(5), sig: 3)$ eigenvalue parity.
- *Full-Core 3D Superphénix Physics (Chapter 3):* At `1,323,360` cells (`Tri(2) × 60L`), exact $C_3$ $120 degree$ sector parity holds to #sci(spx-summary.at(22), sig: 3) pcm, two-zone MOX loading equalizes `IC`/`OC` peak pin powers (#sci(spx-pin-recon.at(1).at(4), sig: 4) vs. #sci(spx-pin-recon.at(2).at(4), sig: 4) kW) across `117,493` reconstructed pins (`< 1e-12` error), `101`-point `AxialRodWeights` removes up to $#sci(m7b-cusp-max-art, sig: 4) thin "pcm"$ of rod-cusping bias, and `Tri(1)` `Full3d` `NEM` reduces assembly power `RMS` error to $#sci(m7b-summary.at(41), sig: 3)%$.
- *Fuel-Cycle Depletion & Breeding (Chapter 4):* Over `120 EFPD` (`200 × 200 RZ`), blanket plutonium breeding maintains $#BR > 1.0$ despite negative internal gain, while `365-EFPD` OECD/NEA comparisons confirm progressively higher breeding gain and smaller reactivity swing from Oxide to Carbide and Metallic fast cores (@tab:oecd-burnup).
- *Multi-Scale Liquid-Sodium TH (Chapter 5):* Steady core energy conservation holds to #sci(th-summary.at(5), sig: 3) (`RZ` 48-ring `200`-shell `TDMA`), standalone Cheng--Todreas `546`-subchannel wire-wrap mixing reduces $20\%$-tilted outlet $Delta T_"out"$ from #sci(m8a-summary.at(6), sig: 4) K to #sci(m8a-summary.at(8), sig: 4) K, and GPU Tier 2b coupling solves all #m8b-kv.at("tier2b_th_pins", default: "0") pins and #m8b-kv.at("tier2b_th_subchannels", default: "0") subchannels in #sci(m8b-kv.at("tier2b_th_wall_s", default: "0"), sig: 3) s alongside `220,560 × 33G` `1G-odCMFD` (#sci(m8b-kv.at("spx33g_wall_s", default: "0"), sig: 3) s) inside #sci(m8b-kv.at("peak_vram_mib", default: "0"), sig: 4) MiB VRAM.
- *Feedbacks & Coupled Transients (Chapter 6):* Stationary `KGH` coefficients preserve stabilizing negative signs ($k, g, h < 0$); $+1.15 thin #beff$ `PCQM` (`Radau IIA`) reproduces `4,800`-step `Direct BDF-2` peak burst power within #sci(trans-summary.at(5), sig: 3)% and total energy within #sci(trans-summary.at(8), sig: 3)% across #trans-summary.at(10) rejected macro-steps; and `-25 pcm` `NRI` adapts cleanly to `500 ms` macro-steps while `ACLP` flowering ($w_"pad" = 0.5$) measurably damps the Phénix `CRW` excursion.
- *Uncertainty Quantification & BEPU Envelopes (Chapter 7):* On #raw(best-m8b-slot), warp-batched `220,560 × 33G` `SCP` sweeps maintain `max` $|Delta k| = #sci(m8c-scurve-row.at(9), sig: 3)$ across `21` points (#sci(m8c-scurve-row.at(11), sig: 4) pcm worth in #sci(m8c-scurve-row.at(7), sig: 3) s), `93`-replica synthetic steady BEPU hits #sci(m8c-steady-meta.at(14), sig: 4) GB/s kernel BW (`0/93` failures, positive melt margin), `100 s` transient BEPU resolves 0/#m8c-crw-rows.at(1).at(1) (`CRW`) vs. all #m8c-ulof-rows.at(1).at(1) (`ULOF`) boiling boundaries, live `22`-nuclide 33-group `JEFF-3.3` Schema `2.0.0` (`v23 + PCHIP`, `/region_nuclides/`) `93`-replica i.i.d. SRS BEPU clears all `93/93` replicas in #sci(jeff33-summary.at(3), sig: 4) s with $sigma(k_"hot") = #sci(jeff33-summary.at(5), sig: 4) thin "pcm"$ ($sigma(rho_"hot") = #sci(str(jeff33-sigma-rho-pcm), sig: 4) thin "pcm"$), and high-capacity `m8c-g4-hero` extends full `237,318`-subchannel / `117,493`-pin Tier 2b coupling across all #hero-a-tel.at(4) replicas (#sci(hero-a-tel.at(14), sig: 4) GiB / #sci(hero-a-tel.at(15), sig: 4) GB) in #sci(hero-a-tel.at(18), sig: 4) s alongside `59`-lane concurrent `33G` SP3 execution (#sci(hero-b-tel.at(14), sig: 4) GiB / #sci(hero-b-tel.at(15), sig: 4) GB) in #sci(hero-b-tel.at(18), sig: 4) s (`429.4M` peak-batch unknowns, $|Delta k| <= #sci(hero-a-par.at(4), sig: 3)$).
- *Tier 3 Local Pin-Mesh Cutout (Chapter 8):* `Extreme` coupled 10-region `1968G -> 33G` `22`-nuclide `JEFF-3.3` + `SPH` conformal Voronoi + rim discretization across `7`-assembly Superphénix CMP cutouts (`Tri(1) × 40L × 33G`: `300,520` cells / `1,657` pins in `ring4_scp_7sa` and `292,120` cells / `1,471` pins/rods in `outer_scp_dimep_7sa`, sustained `1,591.6 GB/s` kernel BW in `13.96 GiB` VRAM across `315.8 s` on `G4-CUDA`) resolves #sci(m9-a.at(9), sig: 3, plus: true) / #sci(m9-b.at(9), sig: 3, plus: true) pcm explicit geometry shifts, #sci(m9-a.at(11), sig: 3, plus: true) / #sci(m9-b.at(11), sig: 3, plus: true) pcm Bell--Wigner--Dancoff heterogeneous shifts, #sci(m9-a.at(13), sig: 3) / #sci(m9-b.at(13), sig: 3) pcm discrete adjoint parity, #sci(m9-a.at(15), sig: 3)% / #sci(m9-b.at(15), sig: 3)% `RMS` pin-power difference vs. OpenMC form-factor reconstruction, and `6` direct Picard iterations (`<= 5.90e-15` TH balance) cooling limiting Cluster B `OC_MOX (-9,3)` from `2,861.4` to `2,745.5 K` (`277 K` below solidus) while heating Cluster A `SA #496 (1,2)` from `2,374.1` to `2,408.6 K`.
- *Cross-Architecture Parity & Nuclear Data Readiness (Chapter 9):* Every GPU kernel matches SHA-256 FP64 CPU fixtures well inside tolerance (@tab:gpu-oracle). On `G4-CUDA`, full-inventory `22`-nuclide `JEFF-3.3` `M8c` BEPU (#sci(jeff33-summary.at(3), sig: 4) s, `93` i.i.d. SRS replicas with `/region_nuclides/` propagated, `0` failed), high-capacity `m8c-g4-hero` (@tab:m8c-g4-hero), `M9` Tier 3 on coupled 10-region `1968G -> 33G` (`315.8 s`, `1,591.6 GB/s`, zero melt alarms), and `M10` `919`-assembly multi-preset `spx-ce-bench` (`C1D`/`CMP`/`Nominal`) all pass cleanly; on CPU, the 2026-12-17 commissioning MOX audit @garcia2019 + branched 24-region `v23 + PCHIP` (`PURR` + `iwt = -4`, `current-s1`) `1968G -> 33G` library + 3D $S_N$ $S_4 P_3$ solver brought `OpenMC CE` `CMP` onto `1.03781 ± 8.2 pcm` (600-batch `hom` reference; `1.03817 ± 16 pcm` in the earlier 350-batch audit; plant `1.0392`), `ic_mox` reaction XS within `<= 0.05%`, raw condensation error $|Delta rho_"data"| <= 32 thin "pcm"$ across all three unrodded cores (`CMP +31.8`, `C1D +26.4`, `Nominal +28.5` pcm), and total `CMP` $S_N$ $S_4 P_3$ error to `+4.0 pcm` (`+35.5 data - 31.5 solver`), leaving only the multi-seed `2 pcm` Tier A / `4 pcm` Tier B `OpenMC CE` reference pack to close `v3.0` (Blackwell `ncu` hardware DRAM counters and the `f32`/`f64` block-Jacobi preconditioner ablation are now archived in `docs/results_gpu/g4/{ncu_spmv,precond_ablation}/`). Multi-hardware GPU comparisons and 5-tier precision-Pareto trade-offs appear in `ATOME-BENCH-01` (`main_benchmarks.pdf`), and physical methodology schematics appear in `ATOME-GUIDE-01` (`main_guide.pdf`).

#pagebreak(weak: true)
#heading(level: 1, numbering: none, outlined: true)[References]
#block[
  #set text(size: 9pt)
  #set par(justify: false)
  #bibliography("references.yml", title: none, style: "plos")
]
