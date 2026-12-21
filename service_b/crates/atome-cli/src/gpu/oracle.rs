// SPDX-License-Identifier: MIT

//! Deterministic CPU-oracle golden parity fixture exporter (`atome-cli dump-oracle <dir>`)
//! locking `M8b`/`M8c` Blackwell GPU parity tolerances against pure-Rust CPU solvers.
//!
//! Exports four SHA-256-sealed JSON suites: `spmv_1g_33g_tri1`, `spx_919_steady_pins`,
//! `cram16_batched_64zones`, and `m8a_subchannel_slot`.

use std::path::Path;
use std::process::ExitCode;

use atome_data::{CsrMatrixF64, MacroXsField};
use atome_depletion::{
    CramConfig, CramForm, CramOrder, check_closed_chain_column_balance, cram_expm_vec,
};
use atome_io::oracle::{
    CpuOracleArtifacts, Cram16OracleSuiteJson, CramZoneOracleJson, SpmvCaseJson,
    SpmvOracleSuiteJson, Spx919OracleSuiteJson, SubchannelOracleSuiteJson,
    sha256_hex_bytes, write_cpu_oracle_dir,
};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, hex_ring_coords,
};
use atome_neutronics::{
    Block2x2Precond, PrecondKind, assemble_within_group_sp3, sp3_matvec,
};
use atome_th::{
    Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
    SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
    solve_subchannel_assembly_steady,
};

use crate::benchmarks::nem_cmfd::build_ecco33_xs;
use crate::benchmarks::spx_core::solve_spx_oracle_snapshot;
use crate::detect_host_hardware;

// - functions section                                                                - //

/// Extracts group 0 from a 33-group `MacroXsField` to form a consistent 1-group oracle test field.
fn build_1g_from_33g(xs33: &MacroXsField) -> Result<MacroXsField, String> {
    let ns = xs33.n_states();
    let ng33 = xs33.n_groups;
    let mut sig_t = Vec::with_capacity(ns);
    let mut sig_tr = Vec::with_capacity(ns);
    let mut sig_t2 = Vec::with_capacity(ns);
    let mut d0 = Vec::with_capacity(ns);
    let mut d2 = Vec::with_capacity(ns);
    let mut sig_a = Vec::with_capacity(ns);
    let mut nu_sig_f = Vec::with_capacity(ns);
    let mut kappa_prompt_sig_f = Vec::with_capacity(ns);
    let mut kappa_decay_sig_f = Vec::with_capacity(ns);
    let mut inv_vel = Vec::with_capacity(ns);
    let mut sig_s0 = Vec::with_capacity(ns);
    for s in 0..ns {
        let base = s * ng33;
        sig_t.push(xs33.state_sig_t()[base]);
        sig_tr.push(xs33.state_sig_tr()[base]);
        sig_t2.push(xs33.state_sig_t2()[base]);
        d0.push(xs33.state_d0()[base]);
        d2.push(xs33.state_d2()[base]);
        sig_a.push(xs33.state_sig_a()[base]);
        nu_sig_f.push(xs33.state_nu_sig_f()[base]);
        kappa_prompt_sig_f.push(xs33.state_kappa_prompt_sig_f()[base]);
        kappa_decay_sig_f.push(xs33.state_kappa_decay_sig_f()[base]);
        inv_vel.push(xs33.state_inv_vel()[base]);
        let diag_s0 = xs33.state_sig_s0()[s].diag_entry(0);
        let has_diag = diag_s0 != 0.0;
        sig_s0.push(std::sync::Arc::new(CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, u32::from(has_diag)],
            indices: if has_diag { vec![0] } else { Vec::new() },
            values: if has_diag { vec![diag_s0] } else { Vec::new() },
        }));
    }
    MacroXsField::from_state_arrays(
        xs33.cell_to_state().to_vec(),
        1,
        1,
        atome_data::MacroXsArrays {
            sig_t,
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a,
            nu_sig_f,
            kappa_prompt_sig_f,
            kappa_decay_sig_f,
            chi: vec![1.0; ns],
            chi_p: vec![1.0; ns],
            chi_d: vec![1.0; ns],
            beta_i: vec![0.0035; ns],
            inv_vel,
            sig_s0,
        },
    )
    .map_err(|e| format!("oracle 1g xs: {e}"))
}

/// Inverts each 2x2 diagonal block of `bsr` in `f64` and narrows range-checked entries to `f32`.
/// Returned layout is `[cell * 4 + entry]` in row-major block order.
fn diag_inv_f32_from_bsr(bsr: &atome_data::Bsr2x2MatrixF64) -> Result<Vec<f32>, String> {
    let nc =
        usize::try_from(bsr.n_cells).map_err(|_| "n_cells conversion".to_string())?;
    let f32_lim = f64::from(f32::MAX);
    let mut out = Vec::with_capacity(nc * 4);
    for i in 0..nc {
        let b = bsr
            .diag_block(i)
            .ok_or_else(|| format!("missing diag block {i}"))?;
        let det = b[0] * b[3] - b[1] * b[2];
        if !det.is_finite() || det.abs() < 1.0e-30 {
            return Err(format!("singular diag block {i}"));
        }
        let inv = [b[3] / det, -b[1] / det, -b[2] / det, b[0] / det];
        for v in inv {
            if !v.is_finite() || v.abs() > f32_lim {
                return Err(format!("diag inverse overflow at cell {i}"));
            }
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "explicitly range-checked finite FP32 diagonal preconditioner entry"
            )]
            let narrow = v as f32;
            out.push(narrow);
        }
    }
    Ok(out)
}

/// Assembles a within-group `SP3` operator, deterministic test vector `x`, CPU `SpMV`, and
/// block-Jacobi preconditioner reference outputs for one oracle case.
fn pack_spmv_case(
    name: &str,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<SpmvCaseJson, String> {
    let (bsr, _) = assemble_within_group_sp3(mesh, xs, group)
        .map_err(|e| format!("oracle sp3 {name}: {e:?}"))?;
    let cu = bsr
        .to_cusparse_i32()
        .map_err(|e| format!("oracle cusparse {name}: {e:?}"))?;
    let diag_inv_f32 = diag_inv_f32_from_bsr(&bsr)?;
    let ndof = mesh.num_cells() * 2;
    let x: Vec<f64> = (0..ndof)
        .map(|k| 1.0 + 0.17 * (usize_to_f64(k) * 0.31).sin())
        .collect();
    let mut y_matvec_cpu = vec![0.0_f64; ndof];
    sp3_matvec(&bsr, &x, &mut y_matvec_cpu);
    let pre = Block2x2Precond::build(&bsr, PrecondKind::BlockJacobi)
        .map_err(|e| format!("oracle precond {name}: {e:?}"))?;
    let mut z_jacobi_precond_cpu = vec![0.0_f64; ndof];
    pre.apply(&x, &mut z_jacobi_precond_cpu);
    Ok(SpmvCaseJson {
        name: name.to_owned(),
        n_cells: cu.n_blocks,
        nnz_blocks: cu.nnz_blocks,
        row_ptr: cu.row_ptr,
        col_idx: cu.col_idx,
        values_f64: cu.values,
        diag_inv_f32,
        x,
        y_matvec_cpu,
        z_jacobi_precond_cpu,
        tol_rel_inf: 1.0e-13,
    })
}

/// Builds the 1-group and 33-group `ECCO-33` `Tri(1)` `HexZMesh` `SpMV` oracle suite.
fn build_spmv_suite(fast: bool) -> Result<SpmvOracleSuiteJson, String> {
    let coords = hex_ring_coords(1);
    let regs_2d: Vec<usize> = coords
        .iter()
        .map(|c| usize::from(c.q != 0 || c.r != 0))
        .collect();
    let base = Hex2dMesh::new(
        &coords,
        &regs_2d,
        17.9,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Vacuum,
    )
    .map_err(|e| format!("oracle hex2d: {e:?}"))?;
    let nz = if fast { 2 } else { 4 };
    let z_edges: Vec<f64> = (0..=nz).map(|iz| usize_to_f64(iz) * 25.0).collect();
    let mesh33 = HexZMesh::new(base, z_edges, None, BoundaryCond::Vacuum)
        .map_err(|e| format!("oracle hexz33: {e:?}"))?;
    let xs33 = build_ecco33_xs(mesh33.cell_regions())?;
    let xs1 = build_1g_from_33g(&xs33)?;

    let coords_1g = hex_ring_coords(1);
    let base_1g = Hex2dMesh::new(
        &coords_1g,
        &regs_2d,
        17.9,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Vacuum,
    )
    .map_err(|e| format!("oracle hex2d 1g: {e:?}"))?;
    let z_1g: Vec<f64> = (0..=nz).map(|iz| usize_to_f64(iz) * 25.0).collect();
    let mesh1 = HexZMesh::new(base_1g, z_1g, None, BoundaryCond::Vacuum)
        .map_err(|e| format!("oracle hexz1: {e:?}"))?;

    let c1 = pack_spmv_case("1g_tri1_hexz", &mesh1, &xs1, 0)?;
    let c33 = pack_spmv_case("33g_ecco33_tri1_hexz_g18", &mesh33, &xs33, 18)?;
    Ok(SpmvOracleSuiteJson {
        suite: "spmv_1g_33g_tri1".to_owned(),
        cases: vec![c1, c33],
    })
}

/// Runs the steady-state `SPX-919` reference snapshot and hashes its little-endian pin powers (`[W]`).
fn build_spx_suite(fast: bool) -> Result<Spx919OracleSuiteJson, String> {
    let snap = solve_spx_oracle_snapshot(fast)?;
    let mut pin_bytes = Vec::with_capacity(snap.pin_powers_w.len() * 8);
    for &p in &snap.pin_powers_w {
        pin_bytes.extend_from_slice(&p.to_le_bytes());
    }
    let pin_powers_sha256 = sha256_hex_bytes(&pin_bytes);
    Ok(Spx919OracleSuiteJson {
        suite: "spx_919_steady_pins".to_owned(),
        n_assemblies: snap.n_assemblies,
        n_pins: snap.n_pins,
        k_eff_conf1: snap.k_eff_conf1,
        k_adj_conf1: snap.k_adj_conf1,
        adjoint_mismatch_pcm: snap.adjoint_mismatch_pcm,
        beta_eff_pcm: snap.beta_eff_pcm,
        lambda_gen_s: snap.lambda_gen_s,
        sa_powers_w: snap.sa_powers_w,
        pin_powers_w: snap.pin_powers_w,
        pin_powers_sha256,
        pin_recon_cons_err: snap.pin_recon_cons_err,
        tol_dk_eff: 1.0e-10,
        tol_pin_rel: 1.0e-8,
        mesh_subdivision: snap.mesh_subdivision,
        cells_per_hex: snap.cells_per_hex,
        n_axial: snap.n_axial,
        n_cells: snap.n_cells,
        n_groups: snap.n_groups,
        library_id: snap.library_id,
        core_map_sha256: snap.core_map_sha256,
    })
}

/// Builds an atom-conserving cyclic `CSR` Bateman matrix for `n_nuc` nuclides perturbed by `zone_id`.
/// Each column sums to zero (`-rate` on diagonal, `0.72 * rate` to `(j+1)`, `0.28 * rate` to `(j+3)`).
pub(crate) fn closed_chain_csr(
    n_nuc: usize,
    zone_id: usize,
) -> Result<CsrMatrixF64, String> {
    let mut cols_in_row: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nuc];
    let zf = 1.0 + 0.03 * usize_to_f64(zone_id);
    for j in 0..n_nuc {
        let rate = 1.0e-6 * zf * 10.0_f64.powi(i32::try_from(j % 7).unwrap_or(0));
        cols_in_row[j].push((j, -rate));
        let dst1 = (j + 1) % n_nuc;
        let dst2 = (j + 3) % n_nuc;
        cols_in_row[dst1].push((j, 0.72 * rate));
        cols_in_row[dst2].push((j, 0.28 * rate));
    }
    let mut indptr = Vec::with_capacity(n_nuc + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for row_entries in &mut cols_in_row {
        row_entries.sort_by_key(|&(c, _)| c);
        for &(c, v) in row_entries.iter() {
            let cu = usize_to_u32(c).map_err(|e| format!("cram col: {e:?}"))?;
            indices.push(cu);
            values.push(v);
        }
        let ptr = usize_to_u32(indices.len()).map_err(|e| format!("cram ptr: {e:?}"))?;
        indptr.push(ptr);
    }
    let nu = usize_to_u32(n_nuc).map_err(|e| format!("cram n: {e:?}"))?;
    Ok(CsrMatrixF64 {
        n_rows: nu,
        n_cols: nu,
        indptr,
        indices,
        values,
    })
}

/// Builds the 64-zone, 16-nuclide `CRAM-16` `IPF` oracle suite with column-balance and atom-conservation gates.
fn build_cram16_suite() -> Result<Cram16OracleSuiteJson, String> {
    let (n_zones, n_nuc) = (64_usize, 16_usize);
    let dt_s = 30.0 * 86_400.0;
    let cfg = CramConfig {
        order: CramOrder::Cram16,
        form: CramForm::Ipf,
        m_sub: 1,
        clamp_negative: true,
    };
    let mut zones = Vec::with_capacity(n_zones);
    let mut max_err = 0.0_f64;
    for zone_id in 0..n_zones {
        let csr = closed_chain_csr(n_nuc, zone_id)?;
        let bal = check_closed_chain_column_balance(&csr);
        if bal > 1.0e-13 {
            return Err(format!("oracle cram zone {zone_id} unbalanced: {bal:.3e}"));
        }
        let n_init: Vec<f64> = (0..n_nuc)
            .map(|i| 1.0e-3 * (1.0 + 0.1 * usize_to_f64((i + zone_id) % 5)))
            .collect();
        let (n_final, _) = cram_expm_vec(&csr, dt_s, &n_init, cfg)
            .map_err(|e| format!("cram step: {e:?}"))?;
        let sum0: f64 = n_init.iter().sum();
        let sum1: f64 = n_final.iter().sum();
        let atom_err = (sum1 - sum0).abs() / sum0.max(1.0e-30);
        if atom_err > 1.0e-13 {
            return Err(format!(
                "oracle cram zone {zone_id} atom conservation failed: {atom_err:.3e}"
            ));
        }
        max_err = max_err.max(atom_err);
        let cu = csr
            .to_cusparse_i32()
            .map_err(|e| format!("cram cusparse: {e:?}"))?;
        zones.push(CramZoneOracleJson {
            zone_id,
            n_rows: cu.n_rows,
            nnz: cu.nnz,
            dt_s,
            row_ptr: cu.row_ptr,
            col_idx: cu.col_idx,
            values: cu.values,
            n_init,
            n_final_cpu: n_final,
            closed_chain_atom_err: atom_err,
        });
    }
    Ok(Cram16OracleSuiteJson {
        suite: "cram16_batched_64zones".to_owned(),
        order: 16,
        form: "IPF".to_owned(),
        n_zones,
        max_closed_chain_atom_err: max_err,
        tol_rel_diff: 1.0e-12,
        zones,
    })
}

/// Computes a SHA-256 hex digest over the subchannel adjacency and pin-to-subchannel `CSR` arrays (little-endian `u32`).
fn hash_subchannel_csr_sha256(g: &SubchannelGraph) -> String {
    let total = g.adj_row_ptr.len()
        + g.adj_col_idx.len()
        + g.pin_sub_row_ptr.len()
        + g.pin_sub_col_idx.len();
    let mut bytes = Vec::with_capacity(total * 4);
    for slice in [
        &g.adj_row_ptr,
        &g.adj_col_idx,
        &g.pin_sub_row_ptr,
        &g.pin_sub_col_idx,
    ] {
        for &v in slice {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    sha256_hex_bytes(&bytes)
}

/// Builds a radially tilted, axially sinusoidal pin power map (`[pin * nz + iz]`, `[W]`) summing to `total_power_w`.
fn build_tilted_mox_pin_power(
    g: &SubchannelGraph,
    nz: usize,
    total_power_w: f64,
    tilt_slope: f64,
) -> Vec<f64> {
    let mut power = vec![0.0_f64; g.n_pins * nz];
    let half_flat = 0.5 * g.bundle.d_flat_in_m;
    let mut sum_w = 0.0_f64;
    for p in 0..g.n_pins {
        let tilt = (1.0 + tilt_slope * (g.pin_x_m[p] / half_flat)).max(0.5);
        for iz in 0..nz {
            let zf = (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
            let w = tilt * (0.5 + (std::f64::consts::PI * zf).sin());
            power[p * nz + iz] = w;
            sum_w += w;
        }
    }
    for v in &mut power {
        *v *= total_power_w / sum_w;
    }
    power
}

/// Computes axial slice `iz` aggregates: `(t_fuel_avg, t_fuel_max, t_clad_in_max, t_clad_out_max, t_na_flow_mean)` in `[K]`.
fn layer_pin_aggregates(
    sol: &atome_th::SubchannelAssemblySolution,
    iz: usize,
) -> (f64, f64, f64, f64, f64) {
    let nz = sol.n_axial;
    let np = usize_to_f64(sol.n_pins);
    let mut t_favg = 0.0_f64;
    let mut t_fmax = f64::NEG_INFINITY;
    let mut t_ci = f64::NEG_INFINITY;
    let mut t_co = f64::NEG_INFINITY;
    for pin in 0..sol.n_pins {
        let idx = pin * nz + iz;
        t_favg += sol.t_fuel_avg_pin_k[idx];
        t_fmax = t_fmax.max(sol.t_fuel_max_pin_k[idx]);
        t_ci = t_ci.max(sol.t_clad_in_pin_k[idx]);
        t_co = t_co.max(sol.t_clad_out_pin_k[idx]);
    }
    let mut t_na_mean = 0.0_f64;
    for sc in 0..sol.n_sub {
        t_na_mean +=
            (sol.mdot_sub_kg_s[sc] / sol.mdot_sa_kg_s) * sol.t_na_sub_k[sc * nz + iz];
    }
    (t_favg / np, t_fmax, t_ci, t_co, t_na_mean)
}

/// Solves the 271-pin, 546-subchannel `SPX` assembly steady state and packs the `M8a` oracle suite.
fn build_subchannel_slot_suite() -> Result<SubchannelOracleSuiteJson, String> {
    let nz = 10_usize;
    let graph = SubchannelGraph::superphenix_mox_271()
        .map_err(|e| format!("oracle m8a graph: {e:?}"))?;
    let spec = SubchannelAssemblySpec {
        graph,
        dz_m: vec![0.10_f64; nz],
        k_orif_inlet: 16.5,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(20, 8))
            .map_err(|e| format!("oracle m8a pin mesh: {e:?}"))?,
        fuel: MoxFuelSpec::superphenix_ic(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::SchadModified,
    };
    let total_power_w = 8.5e6_f64;
    let pin_tilt_slope = 0.20_f64;
    let mdot_kg_s = 42.7_f64;
    let pin_power_w =
        build_tilted_mox_pin_power(&spec.graph, nz, total_power_w, pin_tilt_slope);
    let sol = solve_subchannel_assembly_steady(
        &spec,
        &pin_power_w,
        mdot_kg_s,
        668.15,
        2.0e5,
        &SubchannelConfig::default(),
    )
    .map_err(|e| format!("oracle m8a 546-subchannel solve: {e:?}"))?;
    if sol.energy_balance_rel_err >= 1.0e-12 {
        return Err(format!(
            "oracle m8a energy balance err {:.3e} >= 1e-12",
            sol.energy_balance_rel_err
        ));
    }

    let graph_csr_sha256 = hash_subchannel_csr_sha256(&spec.graph);
    let (
        mut t_fuel_avg_k,
        mut t_fuel_max_k,
        mut t_clad_in_k,
        mut t_clad_out_k,
        mut t_na_k,
    ) = (
        Vec::with_capacity(nz),
        Vec::with_capacity(nz),
        Vec::with_capacity(nz),
        Vec::with_capacity(nz),
        Vec::with_capacity(nz),
    );
    for iz in 0..nz {
        let (fa, fm, ci, co, na) = layer_pin_aggregates(&sol, iz);
        t_fuel_avg_k.push(fa);
        t_fuel_max_k.push(fm);
        t_clad_in_k.push(ci);
        t_clad_out_k.push(co);
        t_na_k.push(na);
    }
    let t_na_sub_out_k: Vec<f64> = (0..sol.n_sub)
        .map(|sc| sol.t_na_sub_k[sc * nz + (nz - 1)])
        .collect();
    let t_fuel_max_pin_k: Vec<f64> = (0..sol.n_pins)
        .map(|pin| {
            sol.t_fuel_max_pin_k[pin * nz..(pin + 1) * nz]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        })
        .collect();
    let t_clad_in_max_pin_k: Vec<f64> = (0..sol.n_pins)
        .map(|pin| {
            sol.t_clad_in_pin_k[pin * nz..(pin + 1) * nz]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        })
        .collect();

    Ok(SubchannelOracleSuiteJson {
        suite: "m8a_subchannel_slot".to_owned(),
        n_pins_bundle: sol.n_pins,
        n_subchannels: sol.n_sub,
        n_axial: nz,
        mdot_kg_s,
        total_power_w,
        pin_tilt_slope,
        graph_csr_sha256,
        delta_p_pa: sol.delta_p_pa,
        flow_split_x: sol.flow_split_x,
        eps_1_star: sol.eps_1_star,
        c_1l: sol.c_1l,
        kappa_s: sol.kappa_s,
        mdot_sub_kg_s: sol.mdot_sub_kg_s,
        t_na_sub_out_k,
        t_fuel_avg_k,
        t_fuel_max_k,
        t_clad_in_k,
        t_clad_out_k,
        t_na_k,
        t_fuel_max_pin_k,
        t_clad_in_max_pin_k,
        intra_bundle_dt_out_k: sol.intra_bundle_dt_out_k,
        energy_balance_rel_err: sol.energy_balance_rel_err,
        subchannel_546_status: "verified_m8a_546_subchannel".to_owned(),
        tol_temp_k: 1.0e-8,
    })
}

/// Generates deterministic CPU-oracle parity fixtures into `out_dir`, sealing all suites with SHA-256.
///
/// # Errors
/// Returns `Err(String)` if any reference solve, conservation gate, or JSON/SHA-256 export fails.
pub fn run_dump_oracle(out_dir: &Path, fast: bool) -> Result<(), String> {
    let hw = detect_host_hardware();
    let row = hw.to_metadata_row("dump_oracle", std::time::Duration::from_secs(0));
    let artifacts = CpuOracleArtifacts {
        manifest_generator: "atome-cli dump-oracle".to_owned(),
        host_hardware: format!(
            "{} ({}, {} cores)",
            row.platform, row.cpu_model, row.cpu_cores
        ),
        spmv: build_spmv_suite(fast)?,
        spx: build_spx_suite(fast)?,
        cram16: build_cram16_suite()?,
        subchannel_slot: build_subchannel_slot_suite()?,
    };
    write_cpu_oracle_dir(out_dir, &artifacts)
        .map(|_| ())
        .map_err(|e: atome_io::IoError| format!("dump-oracle write: {e:?}"))
}

/// CLI entrypoint for `atome-cli dump-oracle <out_dir> [--fast]`.
pub(crate) fn dispatch_dump_oracle(args: &[String]) -> ExitCode {
    let Some(dir) = args.get(2) else {
        eprintln!("usage: atome-cli dump-oracle <out_dir> [--fast]");
        return ExitCode::from(2);
    };
    let fast = args.iter().skip(3).any(|a| a == "--fast");
    match run_dump_oracle(Path::new(dir), fast) {
        Ok(()) => {
            println!("dump-oracle exported golden CPU parity fixtures to {dir}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("dump-oracle error: {e}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn dump_oracle_fast_exports_all_suites_and_verifies_gates() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atome_oracle_fast_{nanos}"));
        run_dump_oracle(&dir, true).expect("run_dump_oracle fast");

        let manifest =
            fs::read_to_string(dir.join("manifest.json")).expect("read manifest");
        for file in [
            "spmv_1g_33g_tri1.json",
            "spx_919_steady_pins.json",
            "cram16_batched_64zones.json",
            "m8a_subchannel_slot.json",
        ] {
            let bytes = fs::read(dir.join(file)).expect("read oracle suite");
            let sha = sha256_hex_bytes(&bytes);
            assert!(
                manifest.contains(&sha),
                "manifest.json missing sha256 {sha} for {file}"
            );
        }
        let spx = fs::read_to_string(dir.join("spx_919_steady_pins.json")).unwrap();
        assert!(spx.contains("\"n_assemblies\":919"));
        assert!(spx.contains("\"n_pins\":117493"));
        let cram = fs::read_to_string(dir.join("cram16_batched_64zones.json")).unwrap();
        assert!(cram.contains("\"n_zones\":64"));
        let m8a = fs::read_to_string(dir.join("m8a_subchannel_slot.json")).unwrap();
        assert!(m8a.contains("\"n_subchannels\":546"));
        assert!(m8a.contains("verified_m8a_546_subchannel"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
