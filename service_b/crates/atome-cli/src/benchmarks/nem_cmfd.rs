// SPDX-License-Identifier: MIT

//! Milestone 7b Level 2 Trigonal-Z Nodal SP3, 1G/2G odCMFD acceleration,
//! full 919-SA Superphénix re-validation, and bilinear rod-cusping S-curve
//! benchmark driver (`nem-cmfd-bench` / `docs/results/m7b_validation/`).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use atome_data::{
    AssemblyZone, CoreMap, CsrMatrixF64, EigenTol, FluxVec, Kelvin, MacroXsField,
    NuclearDataBundle, Pascal,
};
use atome_kernel::axial::axial_zone_layers;
use atome_kernel::cast::{u64_to_f64, usize_to_f64, usize_to_u32};
use atome_kernel::hexgeom::prism_cell_index;
use atome_kernel::perm::validate_index_map;
use atome_mesh::hex::build_core_rod_weights_3d;
use atome_mesh::{
    AxialCoord, AxialZoneKind, BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision,
    HexZMesh, SpxRegionIndices, build_core_regions_3d, hex_ring_coords,
    hex_sector120_coords,
};
use atome_neutronics::nem::NodalAxisMode;
use atome_neutronics::{
    BondarenkoXsProvider, CmfdConfig, CmfdGroupMode, EigenConfig, EigenSolverKind,
    FvmNeutronicsSolver, MultiGroupOperator, NeutronicsOperator, NodalOperator,
    PrecondKind, TransportMode, TransverseLeakageOrder, TrigonalNemConfig,
    TrigonalNemSolver, blend_partial_rod_macro_xs, compute_kinetics_params,
    compute_nodal_kinetics_params, normalize_power,
};
use atome_th::{CoolantEos, SodiumFinkLeibowitz};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{LineSeriesSpec, write_multi_line_chart_styled_svg};
use atome_viz::heatmap::{ColorMap, HeatmapSpec, write_polygon_heatmap_svg};

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::{build_builtin_spx_v15_bundle, build_spx_hex_z_mesh};
use crate::precision::{PrecisionTier, SimPrecision};

// - structures section                                                               - //

/// Summary metrics returned by [`run_nem_cmfd_bench`].
#[derive(Clone, Debug)]
pub struct NemCmfdSummary {
    /// Coarse-mesh (8 active planes) FVM vs fine-reference error `[pcm]`.
    pub conv_fvm_8_pcm: f64,
    /// Coarse-mesh (8 active planes) Trigonal-Z NEM vs fine-reference error `[pcm]`.
    pub conv_nem_8_pcm: f64,
    /// Minimum axial error reduction factor (`FVM / NEM`) across swept planes.
    pub min_axial_err_reduction_x: f64,
    /// 33G ECCO-33 `1G-CMFD` fine-sweep reduction factor vs Wielandt.
    pub ecco33_1g_sweep_red_x: f64,
    /// 33G ECCO-33 `1G-CMFD` wall-clock speedup vs Wielandt.
    pub ecco33_1g_speedup_x: f64,
    /// 33G ECCO-33 `2G-CMFD` fine-sweep reduction factor vs Wielandt.
    pub ecco33_2g_sweep_red_x: f64,
    /// 33G ECCO-33 `2G-CMFD` wall-clock speedup vs Wielandt.
    pub ecco33_2g_speedup_x: f64,
    /// Maximum `|Delta k_eff|` across all CMFD runs vs Wielandt.
    pub max_cmfd_dk_abs: f64,
    /// Full-core Superphénix `Conf1` `k_eff` (Level 1 FVM-SP3).
    pub spx_fvm_k_conf1: f64,
    /// Full-core Superphénix `Conf1` `k_eff` (Level 2 NEM-SP3).
    pub spx_nem_k_conf1: f64,
    /// Full-core Superphénix `Conf2` `k_eff` (Level 1 FVM-SP3).
    pub spx_fvm_k_conf2: f64,
    /// Full-core Superphénix `Conf2` `k_eff` (Level 2 NEM-SP3).
    pub spx_nem_k_conf2: f64,
    /// Level 2 NEM discrete adjoint mismatch `|k_adj - k_fwd|` `[pcm]`.
    pub spx_nem_adj_mismatch_pcm: f64,
    /// Level 1 `1G-CMFD` vs FVM Wielandt `|Delta k_eff|` on `Conf1` `[pcm]`.
    pub spx_cmfd_dk_pcm: f64,
    /// Max absolute assembly power difference `|P_NEM - P_FVM| / P_FVM * 100` `[%]`.
    pub spx_max_power_diff_pct: f64,
    /// RMS assembly power difference `[%]` over active fueled SAs.
    pub spx_rms_power_diff_pct: f64,
    /// Full `21-SCP` worth from bilinear cusping S-curve `[pcm]`.
    pub cusping_total_worth_pcm: f64,
    /// Maximum stair-stepped vs smooth cusping reactivity artifact `[pcm]`.
    pub cusping_max_artifact_pcm: f64,
    /// End-to-end wall-clock duration `[s]`.
    pub wall_time_s: f64,
}

/// Metrics for one solver/mesh against the `Tri(2)` FVM fine-mesh reference.
#[derive(Clone, Copy, Debug, Default)]
struct OracleMeshMetrics {
    k: f64,
    dk_pcm: f64,
    max_pct: f64,
    rms_pct: f64,
    ms: f64,
}

/// 120-degree sector (`307` SAs) `Conf1` fine-mesh oracle comparison against `Tri(2)` FVM
/// and `60`-layer `Tri(1)` axial continuum FVM.
#[derive(Clone, Copy, Debug, Default)]
struct SpxSectorOracleResult {
    n_sas: usize,
    tri2_cells: usize,
    tri2_k: f64,
    tri2_ms: f64,
    hex1_fvm: OracleMeshMetrics,
    hex1_nem: OracleMeshMetrics,
    hex1_nem_ax: OracleMeshMetrics,
    hex1_nem_rad: OracleMeshMetrics,
    tri1_fvm: OracleMeshMetrics,
    tri1_nem: OracleMeshMetrics,
    tri1_nem_ax: OracleMeshMetrics,
    tri1_nem_rad: OracleMeshMetrics,
    tri1_60l_cells: usize,
    tri1_60l: OracleMeshMetrics,
    tri1_fvm_dk_60l_pcm: f64,
    tri1_nem_ax_dk_60l_pcm: f64,
    tri1_nem_full_dk_60l_pcm: f64,
}

/// Two-group macroscopic cross-section material card (`[cm^-1]` / `[cm]`, `s0` stored row-major
/// `[dst * 2 + src]`).
#[derive(Clone)]
struct GroupMat2g {
    sig_t: [f64; 2],
    sig_t2: [f64; 2],
    d0: [f64; 2],
    d2: [f64; 2],
    nu_sig_f: [f64; 2],
    chi: [f64; 2],
    s0: [f64; 4],
}

// - functions section                                                                - //

/// Converts a dense row-major `ng × ng` matrix into a `CSR` matrix dropping exact zeros.
fn dense_to_csr(ng: usize, dense: &[f64]) -> Result<CsrMatrixF64, String> {
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for r in 0..ng {
        for c in 0..ng {
            let v = dense[r * ng + c];
            if v != 0.0 {
                let c_u32 = usize_to_u32(c).map_err(|e| format!("csr col: {e:?}"))?;
                indices.push(c_u32);
                values.push(v);
            }
        }
        let nnz = usize_to_u32(indices.len()).map_err(|e| format!("csr nnz: {e:?}"))?;
        indptr.push(nnz);
    }
    let ng_u32 = usize_to_u32(ng).map_err(|e| format!("csr ng: {e:?}"))?;
    Ok(CsrMatrixF64 {
        n_rows: ng_u32,
        n_cols: ng_u32,
        indptr,
        indices,
        values,
    })
}

/// Packs a 2-group [`MacroXsField`] from per-cell material IDs and [`GroupMat2g`] cards, deriving
/// `sig_a` by subtracting the column scattering sum from `sig_t`.
fn build_2g_macro_xs(
    cell_mats: &[usize],
    mats: &[GroupMat2g],
) -> Result<MacroXsField, String> {
    let nc = cell_mats.len();
    let ng = 2_usize;
    let idel = 2_usize;
    let mut sig_t = vec![0.0; nc * ng];
    let mut sig_tr = vec![0.0; nc * ng];
    let mut sig_t2 = vec![0.0; nc * ng];
    let mut d0 = vec![0.0; nc * ng];
    let mut d2 = vec![0.0; nc * ng];
    let mut sig_a = vec![0.0; nc * ng];
    let mut nu_sig_f = vec![0.0; nc * ng];
    let mut kappa_prompt_sig_f = vec![0.0; nc * ng];
    let kappa_decay_sig_f = vec![0.0; nc * ng];
    let mut chi = vec![0.0; nc * ng];
    let mut chi_p = vec![0.0; nc * ng];
    let mut chi_d = Vec::with_capacity(nc * idel * ng);
    let mut beta_i = Vec::with_capacity(nc * idel);
    let mut inv_vel = vec![0.0; nc * ng];
    let mut csrs = Vec::with_capacity(mats.len());
    for m in mats {
        csrs.push(dense_to_csr(ng, &m.s0)?);
    }
    let mut sig_s0_cells = Vec::with_capacity(nc);
    for (cell, &mat_id) in cell_mats.iter().enumerate() {
        let m = mats
            .get(mat_id)
            .ok_or_else(|| format!("invalid mat_id {mat_id}"))?;
        for g in 0..ng {
            let idx = cell * ng + g;
            let s_col_sum = m.s0[g] + m.s0[ng + g];
            sig_t[idx] = m.sig_t[g];
            sig_tr[idx] = m.sig_t[g];
            sig_t2[idx] = m.sig_t2[g];
            d0[idx] = m.d0[g];
            d2[idx] = m.d2[g];
            sig_a[idx] = (m.sig_t[g] - s_col_sum).max(0.0);
            nu_sig_f[idx] = m.nu_sig_f[g];
            kappa_prompt_sig_f[idx] = 2.0e-12 * m.nu_sig_f[g];
            chi[idx] = m.chi[g];
            chi_p[idx] = m.chi[g];
            inv_vel[idx] = if g == 0 { 5.0e-9 } else { 5.0e-8 };
        }
        beta_i.extend_from_slice(&[0.0012, 0.0024]);
        chi_d.extend_from_slice(&[0.7, 0.3, 0.85, 0.15]);
        sig_s0_cells.push(csrs[mat_id].clone());
    }
    Ok(MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: idel,
        sig_t,
        sig_tr,
        sig_t2,
        d0,
        d2,
        sig_a,
        nu_sig_f,
        kappa_prompt_sig_f,
        kappa_decay_sig_f,
        chi,
        chi_p,
        chi_d,
        beta_i,
        inv_vel,
        sig_s0_cells,
    })
}

/// Builds a 7-hex heterogeneous axial-blanket/active-core/absorber `HexZMesh` and 2-group `XS`.
fn build_7hex_heterogeneous_core(
    nz_active: usize,
    nz_blanket: usize,
    sub: HexSubdivision,
) -> Result<(HexZMesh, MacroXsField), String> {
    let coords = hex_ring_coords(1);
    let base = Hex2dMesh::new(
        &coords,
        &[0; 7],
        18.0,
        sub,
        None,
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .map_err(|e| format!("7hex base: {e:?}"))?;

    let mut z_edges = vec![0.0_f64];
    let mut is_active_layer = Vec::new();
    let dz_b = 30.0 / usize_to_f64(nz_blanket);
    let dz_a = 100.0 / usize_to_f64(nz_active);
    let mut cur_z = 0.0_f64;
    for _ in 0..nz_blanket {
        cur_z += dz_b;
        z_edges.push(cur_z);
        is_active_layer.push(false);
    }
    for _ in 0..nz_active {
        cur_z += dz_a;
        z_edges.push(cur_z);
        is_active_layer.push(true);
    }
    for _ in 0..nz_blanket {
        cur_z += dz_b;
        z_edges.push(cur_z);
        is_active_layer.push(false);
    }

    let n_hex = coords.len();
    let cph = base.num_cells() / n_hex;
    let mut regions_3d = Vec::with_capacity(is_active_layer.len() * n_hex * cph);
    for &active in &is_active_layer {
        for (h_idx, &c) in coords.iter().enumerate() {
            let mat = if !active {
                usize::from(h_idx != 6) + usize::from(h_idx == 6) * 2
            } else if c.q == 0 && c.r == 0 {
                0
            } else if h_idx == 6 {
                2
            } else {
                0
            };
            for _ in 0..cph {
                regions_3d.push(mat);
            }
        }
    }

    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(regions_3d.clone()),
        BoundaryCond::Albedo(vec![0.0, 0.0]),
    )
    .map_err(|e| format!("7hex HexZMesh: {e:?}"))?;

    let mats = [
        GroupMat2g {
            sig_t: [0.19, 0.34],
            sig_t2: [0.27, 0.44],
            d0: [1.85, 1.05],
            d2: [0.44, 0.25],
            nu_sig_f: [0.011, 0.019],
            chi: [0.94, 0.06],
            s0: [0.158, 0.0, 0.022, 0.305],
        },
        GroupMat2g {
            sig_t: [0.21, 0.38],
            sig_t2: [0.30, 0.50],
            d0: [1.55, 0.90],
            d2: [0.37, 0.21],
            nu_sig_f: [0.0020, 0.0035],
            chi: [0.95, 0.05],
            s0: [0.180, 0.0, 0.024, 0.352],
        },
        GroupMat2g {
            sig_t: [0.24, 0.48],
            sig_t2: [0.34, 0.62],
            d0: [1.35, 0.68],
            d2: [0.32, 0.16],
            nu_sig_f: [0.0, 0.0],
            chi: [0.95, 0.05],
            s0: [0.185, 0.0, 0.015, 0.360],
        },
    ];
    let xs = build_2g_macro_xs(&regions_3d, &mats)?;
    Ok((mesh, xs))
}

// - structures section                                                               - //

/// Single axial-refinement row comparing `FVM` vs Trigonal-Z `NEM` eigenvalues `[pcm]` and timing.
struct ConvRow {
    nz_active: usize,
    nz_total: usize,
    n_cells: usize,
    k_fvm: f64,
    k_nem: f64,
    err_fvm_ax_pcm: f64,
    err_nem_ax_pcm: f64,
    ax_red_x: f64,
    err_fvm_tri3_pcm: f64,
    err_nem_tri3_pcm: f64,
    tri3_red_x: f64,
    fvm_ms: f64,
    nem_ms: f64,
}

// - functions section                                                                - //

/// Solves one axial refinement level `(nz_act, nz_blk)` with both `FVM` and `NEM`, computing error
/// reductions `[×]` against the reference `k_refs`.
#[allow(
    clippy::too_many_arguments,
    reason = "solves one M7b FVM+NEM axial refinement point with backend routing"
)]
fn solve_conv_point(
    fvm: &FvmNeutronicsSolver,
    nem_cfg: TrigonalNemConfig,
    nz_act: usize,
    nz_blk: usize,
    tol_prod: &EigenTol,
    tol_nem: &EigenTol,
    k_refs: (f64, f64, f64),
    backend: &mut ComputeBackend,
) -> Result<ConvRow, String> {
    let (mesh, xs) =
        build_7hex_heterogeneous_core(nz_act, nz_blk, HexSubdivision::Tri(1))?;
    let precond =
        backend.precond_for_3d(mesh.num_cells().saturating_mul(xs.n_groups * 2));
    let fvm_local = FvmNeutronicsSolver::new(
        fvm.mode,
        EigenConfig {
            precond,
            ..fvm.config
        },
    );
    let t_f = Instant::now();
    let op = fvm_local
        .assemble_system(&mesh, &xs)
        .map_err(|e| format!("conv fvm asm {nz_act}: {e:?}"))?;
    let (k_fvm, _, _) = backend.solve_eigen_mesh_op(
        &mesh,
        &xs,
        &op,
        &fvm_local,
        tol_prod,
        None,
        mesh.base_2d().cells_per_hex(),
    )?;
    let fvm_ms = t_f.elapsed().as_secs_f64() * 1.0e3;

    let mut cfg = nem_cfg;
    if nz_blk == 1 {
        // Single 30 cm blanket node hits the NLI diagonal-dominance |d_hat|<=2*tau clamp at ~9e-4.
        cfg.d_hat_tol = 1.0e-3;
    }
    let nem = TrigonalNemSolver::new(cfg);
    let t_n = Instant::now();
    let k_nem = nem
        .solve_eigenvalue(&mesh, &xs, tol_nem)
        .map_err(|e| format!("conv nem {nz_act}: {e:?}"))?
        .keff;
    let nem_ms = t_n.elapsed().as_secs_f64() * 1.0e3;

    let (k_fvm_ax_ref, k_nem_ax_ref, k_tri3_ref) = k_refs;
    let err_fvm_ax_pcm = (k_fvm - k_fvm_ax_ref).abs() * 1.0e5;
    let err_nem_ax_pcm = (k_nem - k_nem_ax_ref).abs() * 1.0e5;
    let ax_red_x = err_fvm_ax_pcm / err_nem_ax_pcm.max(1.0e-6);
    let err_fvm_tri3_pcm = (k_fvm - k_tri3_ref).abs() * 1.0e5;
    let err_nem_tri3_pcm = (k_nem - k_tri3_ref).abs() * 1.0e5;
    let tri3_red_x = err_fvm_tri3_pcm / err_nem_tri3_pcm.max(1.0e-6);
    Ok(ConvRow {
        nz_active: nz_act,
        nz_total: nz_act + 2 * nz_blk,
        n_cells: mesh.num_cells(),
        k_fvm,
        k_nem,
        err_fvm_ax_pcm,
        err_nem_ax_pcm,
        ax_red_x,
        err_fvm_tri3_pcm,
        err_nem_tri3_pcm,
        tri3_red_x,
        fvm_ms,
        nem_ms,
    })
}

/// Generates `(nz_active, nz_blanket)` axial-refinement pairs up to `max_nz` (`fast` uses 2 points).
fn build_conv_sweep(fast: bool, max_nz: usize) -> Vec<(usize, usize)> {
    if fast {
        return vec![(6, 2), (12, 4)];
    }
    let max_act = max_nz.max(20);
    if max_act <= 20 {
        return vec![(4, 1), (8, 2), (12, 3), (16, 4), (20, 5)];
    }
    let step = (max_act / 5).max(4);
    (1..=5)
        .map(|k| {
            let act = if k == 5 { max_act } else { k * step };
            let blk = (act / 4).max(1);
            (act, blk)
        })
        .collect()
}

/// Runs the `M7b` axial convergence sweep comparing `FVM` vs Trigonal-Z `NEM` and writes convergence
/// artifacts to `out_dir`.
#[allow(
    clippy::too_many_lines,
    reason = "M7b convergence driver slightly exceeds 120 lines after 80-col wrapping"
)]
fn run_m7b_convergence(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(Vec<ConvRow>, f64, f64, f64), String> {
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let tol_fvm = prec.eigen_tol;
    let tol_nem = EigenTol {
        k_tol: prec.eigen_tol.k_tol.min(1.0e-11),
        flux_tol: prec.eigen_tol.flux_tol.min(1.0e-10),
        fiss_tol: prec.eigen_tol.fiss_tol.min(1.0e-10),
        inner_floor: prec.eigen_tol.inner_floor.min(1.0e-12),
    };
    let fvm = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_kind(),
            ..Default::default()
        },
    );
    let nem_cfg = TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        precond: PrecondKind::Ic0,
        d_hat_tol: if fast { 1.0e-8 } else { 1.0e-10 },
        max_nodal_iters: 120,
        max_outer: 260,
        ..Default::default()
    };
    let nem = TrigonalNemSolver::new(nem_cfg);

    let ref_act = prec.m7b_conv_ref_nz.max(12);
    let ref_blk = (ref_act / 4).max(4);
    let has_tri3 = !fast && prec.m7b_conv_ref_tri >= 2;
    let (mesh_ax_ref, xs_ax_ref) =
        build_7hex_heterogeneous_core(ref_act, ref_blk, HexSubdivision::Tri(1))?;
    let fvm_ax_ref = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_for_3d(
                mesh_ax_ref
                    .num_cells()
                    .saturating_mul(xs_ax_ref.n_groups * 2),
            ),
            ..Default::default()
        },
    );
    let op_ax_ref = fvm_ax_ref
        .assemble_system(&mesh_ax_ref, &xs_ax_ref)
        .map_err(|e| format!("conv ax ref asm: {e:?}"))?;
    let (k_fvm_ax_ref, _, _) = backend.solve_eigen_mesh_op(
        &mesh_ax_ref,
        &xs_ax_ref,
        &op_ax_ref,
        &fvm_ax_ref,
        &tol_fvm,
        None,
        mesh_ax_ref.base_2d().cells_per_hex(),
    )?;
    let k_nem_ax_ref = nem
        .solve_eigenvalue(&mesh_ax_ref, &xs_ax_ref, &tol_nem)
        .map_err(|e| format!("conv ax ref nem: {e:?}"))?
        .keff;

    let k_tri3_ref = if has_tri3 {
        let (mesh_tri3, xs_tri3) = build_7hex_heterogeneous_core(
            ref_act,
            ref_blk,
            HexSubdivision::Tri(prec.m7b_conv_ref_tri),
        )?;
        let fvm_tri3 = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                precond: backend.precond_for_3d(
                    mesh_tri3.num_cells().saturating_mul(xs_tri3.n_groups * 2),
                ),
                ..Default::default()
            },
        );
        let op_tri3 = fvm_tri3
            .assemble_system(&mesh_tri3, &xs_tri3)
            .map_err(|e| format!("conv tri3 asm: {e:?}"))?;
        backend
            .solve_eigen_mesh_op(
                &mesh_tri3,
                &xs_tri3,
                &op_tri3,
                &fvm_tri3,
                &tol_fvm,
                None,
                mesh_tri3.base_2d().cells_per_hex(),
            )?
            .0
    } else {
        k_fvm_ax_ref
    };

    let sweep = build_conv_sweep(fast, prec.m7b_conv_max_nz);
    let mut rows = Vec::with_capacity(sweep.len());
    for &(nz_act, nz_blk) in &sweep {
        rows.push(solve_conv_point(
            &fvm,
            nem_cfg,
            nz_act,
            nz_blk,
            &tol_fvm,
            &tol_nem,
            (k_fvm_ax_ref, k_nem_ax_ref, k_tri3_ref),
            backend,
        )?);
    }

    let ref_total = ref_act + 2 * ref_blk;
    write_convergence_artifacts(out_dir, &rows, ref_total, prec.m7b_conv_ref_tri)?;
    let (err_fvm_8, err_nem_8) = {
        let row8 = rows.iter().find(|r| r.nz_active == 8).unwrap_or(&rows[0]);
        (row8.err_fvm_ax_pcm, row8.err_nem_ax_pcm)
    };
    let min_ax_red = rows
        .iter()
        .map(|r| r.ax_red_x)
        .fold(f64::INFINITY, f64::min);
    Ok((rows, err_fvm_8, err_nem_8, min_ax_red))
}

/// Writes `m7b_convergence.csv` and the axial convergence SVG plot into `out_dir`.
fn write_convergence_artifacts(
    out_dir: &Path,
    rows: &[ConvRow],
    ref_total: usize,
    ref_tri: usize,
) -> Result<(), String> {
    let mut f = fs::File::create(out_dir.join("m7b_convergence.csv"))
        .map_err(|e| format!("conv csv: {e}"))?;
    writeln!(
        f,
        "nz_active,nz_total,n_cells,k_fvm,k_nem,err_fvm_ax_pcm,err_nem_ax_pcm,ax_reduction_x,err_fvm_vs_tri3_pcm,err_nem_vs_tri3_pcm,tri3_reduction_x,fvm_ms,nem_ms"
    )
    .map_err(|e| format!("conv hdr: {e}"))?;
    let mut fvm_ax_pts = Vec::with_capacity(rows.len());
    let mut nem_ax_pts = Vec::with_capacity(rows.len());
    let mut fvm_t3_pts = Vec::with_capacity(rows.len());
    let mut nem_t3_pts = Vec::with_capacity(rows.len());
    for r in rows {
        writeln!(
            f,
            "{},{},{},{:.8},{:.8},{:.4},{:.4},{:.2},{:.4},{:.4},{:.2},{:.3},{:.3}",
            r.nz_active,
            r.nz_total,
            r.n_cells,
            r.k_fvm,
            r.k_nem,
            r.err_fvm_ax_pcm,
            r.err_nem_ax_pcm,
            r.ax_red_x,
            r.err_fvm_tri3_pcm,
            r.err_nem_tri3_pcm,
            r.tri3_red_x,
            r.fvm_ms,
            r.nem_ms
        )
        .map_err(|e| format!("conv row: {e}"))?;
        let x = usize_to_f64(r.nz_active);
        fvm_ax_pts.push((x, r.err_fvm_ax_pcm.max(1.0e-3).log10()));
        nem_ax_pts.push((x, r.err_nem_ax_pcm.max(1.0e-3).log10()));
        fvm_t3_pts.push((x, r.err_fvm_tri3_pcm.max(1.0e-3).log10()));
        nem_t3_pts.push((x, r.err_nem_tri3_pcm.max(1.0e-3).log10()));
    }
    let lbl_fvm_ax = format!("FVM SP_{{3}} (axial vs {ref_total}p Tri(1))");
    let lbl_nem_ax = format!("Trigonal-Z NEM SP_{{3}} (axial vs {ref_total}p Tri(1))");
    let lbl_fvm_t3 = format!("FVM SP_{{3}} (total vs {ref_total}p Tri({ref_tri}))");
    let lbl_nem_t3 =
        format!("Trigonal-Z NEM SP_{{3}} (total vs {ref_total}p Tri({ref_tri}))");
    write_multi_line_chart_styled_svg(
        &out_dir.join("m7b_nem_vs_fvm_convergence.svg"),
        "7-Hex Tri(1) SP_{3}: Trigonal-Z NEM vs FVM Proportional Refinement",
        "Active Axial Planes [-]",
        "log_{10}(|Δk| [pcm])",
        &[
            LineSeriesSpec {
                label: &lbl_fvm_ax,
                color: SERIES_COLORS[1],
                points: &fvm_ax_pts,
            },
            LineSeriesSpec {
                label: &lbl_nem_ax,
                color: SERIES_COLORS[0],
                points: &nem_ax_pts,
            },
            LineSeriesSpec {
                label: &lbl_fvm_t3,
                color: SERIES_COLORS[4],
                points: &fvm_t3_pts,
            },
            LineSeriesSpec {
                label: &lbl_nem_t3,
                color: SERIES_COLORS[2],
                points: &nem_t3_pts,
            },
        ],
        &[true, false, true, false],
    )
    .map_err(|e| format!("conv svg: {e}"))
}

/// Assigns 3-zone region IDs (`0`: core, `1`: blanket, `2`: reflector) over `coords × n_z` prisms.
pub(crate) fn build_hexz_core_regions(
    coords: &[AxialCoord],
    n_z: usize,
    core_ring_max: u32,
    blanket_ring_max: u32,
) -> Vec<usize> {
    let n2d = coords.len();
    let mut reg3d = Vec::with_capacity(n_z * n2d);
    for iz in 0..n_z {
        let is_axial_blanket = n_z >= 4 && (iz == 0 || iz + 1 == n_z);
        for c in coords {
            let ring = c.q.abs().max(c.r.abs()).max((c.q + c.r).abs());
            let r_u32 = u32::try_from(ring).unwrap_or(0);
            let reg = if r_u32 <= core_ring_max {
                usize::from(is_axial_blanket)
            } else if r_u32 <= blanket_ring_max {
                1
            } else {
                2
            };
            reg3d.push(reg);
        }
    }
    reg3d
}

/// Builds a 3-region synthetic 2-group [`MacroXsField`] for the `1G`/`2G-odCMFD` benchmark.
fn build_2g_cmfd_xs(regions: &[usize]) -> Result<MacroXsField, String> {
    let mats = [
        GroupMat2g {
            sig_t: [0.185, 0.315],
            sig_t2: [0.185, 0.315],
            d0: [1.0 / (3.0 * 0.185), 1.0 / (3.0 * 0.315)],
            d2: [9.0 / (35.0 * 0.185), 9.0 / (35.0 * 0.315)],
            nu_sig_f: [0.014, 0.029],
            chi: [0.92, 0.08],
            s0: [0.155, 0.0, 0.022, 0.285],
        },
        GroupMat2g {
            sig_t: [0.205, 0.365],
            sig_t2: [0.205, 0.365],
            d0: [1.0 / (3.0 * 0.205), 1.0 / (3.0 * 0.365)],
            d2: [9.0 / (35.0 * 0.205), 9.0 / (35.0 * 0.365)],
            nu_sig_f: [0.0025, 0.0040],
            chi: [0.92, 0.08],
            s0: [0.175, 0.0, 0.024, 0.330],
        },
        GroupMat2g {
            sig_t: [0.188, 0.324],
            sig_t2: [0.188, 0.324],
            d0: [1.0 / (3.0 * 0.188), 1.0 / (3.0 * 0.324)],
            d2: [9.0 / (35.0 * 0.188), 9.0 / (35.0 * 0.324)],
            nu_sig_f: [0.0, 0.0],
            chi: [0.0, 0.0],
            s0: [0.170, 0.0, 0.015, 0.320],
        },
    ];
    build_2g_macro_xs(regions, &mats)
}

// - types section                                                                    - //

/// Synthetic 33-group region cross-section tuple: `(sig_t, sig_a, nu_sig_f, chi, s0_csr)`.
pub(crate) type Ecco33RegionData = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, CsrMatrixF64);

// - functions section                                                                - //

/// Synthesizes one 33-group `ECCO-33` generic region (`0`: core, `1`: blanket, `_`: reflector)
/// with scattering stored as `[dst * 33 + src]`.
pub(crate) fn build_ecco33_region_data(reg: usize) -> Result<Ecco33RegionData, String> {
    let ng = 33_usize;
    let mut sig_t = vec![0.0_f64; ng];
    let mut sig_a = vec![0.0_f64; ng];
    let mut nu_sig_f = vec![0.0_f64; ng];
    let mut chi = vec![0.0_f64; ng];
    let mut s0_dense = vec![0.0_f64; ng * ng];

    for g in 0..ng {
        let gf = usize_to_f64(g) / 32.0;
        let (st, sa, nsf) = match reg {
            0 => {
                let st = 0.14 + 0.24 * gf + 0.06 * (gf * 6.0).sin().abs();
                let sa = 0.0055 + 0.016 * gf * gf;
                let fast_fiss = if g < 5 { 0.0045 } else { 0.0 };
                let fiss = 0.0085 + 0.014 * (1.0 - 0.35 * gf) + fast_fiss;
                (st, sa, fiss)
            }
            1 => {
                let st = 0.16 + 0.26 * gf;
                let sa = 0.0035 + 0.020 * gf;
                let fiss = if g < 4 { 0.0022 } else { 0.0008 * gf };
                (st, sa, fiss)
            }
            _ => (0.17 + 0.28 * gf, 0.0008 + 0.0035 * gf, 0.0),
        };
        sig_t[g] = st;
        sig_a[g] = sa;
        nu_sig_f[g] = nsf;
        let x = usize_to_f64(g);
        chi[g] = if reg == 2 {
            0.0
        } else {
            (-0.42 * x).exp() * (1.0 + 0.4 * x)
        };
    }

    if reg != 2 {
        let chi_sum: f64 = chi.iter().sum();
        for c in &mut chi {
            *c /= chi_sum;
        }
    }

    for src in 0..ng {
        let sig_s_out = sig_t[src] - sig_a[src];
        if src + 1 == ng {
            s0_dense[src * ng + src] = sig_s_out;
            continue;
        }
        let max_dst = (src + 11).min(ng);
        let mut weights = vec![0.0_f64; max_dst - src];
        weights[0] = 3.5;
        for (offset, w) in weights.iter_mut().enumerate().skip(1) {
            let decay = (-0.55 * usize_to_f64(offset)).exp();
            let inel_boost = if src < 11 { 1.4 } else { 0.75 };
            *w = inel_boost * decay;
        }
        let w_sum: f64 = weights.iter().sum();
        for (offset, &w) in weights.iter().enumerate() {
            s0_dense[(src + offset) * ng + src] = sig_s_out * (w / w_sum);
        }
    }

    let csr = dense_to_csr(ng, &s0_dense)?;
    Ok((sig_t, sig_a, nu_sig_f, chi, csr))
}

/// Expands per-region 33-group tables into a cell-indexed [`MacroXsField`], falling back to
/// `table[default_idx]` for out-of-range region IDs.
pub(crate) fn pack_ecco33_from_table(
    regions: &[usize],
    table: &[Ecco33RegionData],
    default_idx: usize,
) -> MacroXsField {
    let nc = regions.len();
    let ng = 33_usize;
    let idel = 1_usize;

    let mut sig_t = Vec::with_capacity(nc * ng);
    let mut sig_tr = Vec::with_capacity(nc * ng);
    let mut sig_t2 = Vec::with_capacity(nc * ng);
    let mut d0 = Vec::with_capacity(nc * ng);
    let mut d2 = Vec::with_capacity(nc * ng);
    let mut sig_a = Vec::with_capacity(nc * ng);
    let mut nu_sig_f = Vec::with_capacity(nc * ng);
    let mut kappa_prompt_sig_f = Vec::with_capacity(nc * ng);
    let mut kappa_decay_sig_f = Vec::with_capacity(nc * ng);
    let mut chi = Vec::with_capacity(nc * ng);
    let mut chi_p = Vec::with_capacity(nc * ng);
    let mut chi_d = Vec::with_capacity(nc * ng);
    let mut beta_i = Vec::with_capacity(nc);
    let mut inv_vel = Vec::with_capacity(nc * ng);
    let mut sig_s0_cells = Vec::with_capacity(nc);

    for &reg in regions {
        let (st, sa, nsf, ch, csr) = table.get(reg).unwrap_or(&table[default_idx]);
        sig_t.extend_from_slice(st);
        sig_tr.extend_from_slice(st);
        sig_t2.extend_from_slice(st);
        for g in 0..ng {
            d0.push(1.0 / (3.0 * st[g]));
            d2.push(9.0 / (35.0 * st[g]));
            kappa_prompt_sig_f.push(3.2e-11 * nsf[g]);
            kappa_decay_sig_f.push(2.0e-12 * nsf[g]);
            inv_vel.push(1.0e-9 * (1.0 + 0.5 * usize_to_f64(g)));
        }
        sig_a.extend_from_slice(sa);
        nu_sig_f.extend_from_slice(nsf);
        chi.extend_from_slice(ch);
        chi_p.extend_from_slice(ch);
        chi_d.extend_from_slice(ch);
        beta_i.push(0.0037);
        sig_s0_cells.push(csr.clone());
    }

    MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: idel,
        sig_t,
        sig_tr,
        sig_t2,
        d0,
        d2,
        sig_a,
        nu_sig_f,
        kappa_prompt_sig_f,
        kappa_decay_sig_f,
        chi,
        chi_p,
        chi_d,
        beta_i,
        inv_vel,
        sig_s0_cells,
    }
}

/// Builds the 33-group downscatter `P0` `CSR` matrix (`[dst * ng + src]`, banded up to 10 groups)
/// conserving `sig_s_out = sig_t - sig_a` per source group.
fn build_ecco33_scattering_csr(
    sig_t: &[f64],
    sig_a: &[f64],
) -> Result<CsrMatrixF64, String> {
    let ng = sig_t.len();
    let mut s0_dense = vec![0.0_f64; ng * ng];
    for src in 0..ng {
        let sig_s_out = sig_t[src] - sig_a[src];
        if src + 1 == ng {
            s0_dense[src * ng + src] = sig_s_out;
            continue;
        }
        let max_dst = (src + 11).min(ng);
        let mut weights = vec![0.0_f64; max_dst - src];
        weights[0] = 3.5;
        for (offset, w) in weights.iter_mut().enumerate().skip(1) {
            let decay = (-0.55 * usize_to_f64(offset)).exp();
            let inel_boost = if src < 11 { 1.4 } else { 0.75 };
            *w = inel_boost * decay;
        }
        let w_sum: f64 = weights.iter().sum();
        for (offset, &w) in weights.iter().enumerate() {
            s0_dense[(src + offset) * ng + src] = sig_s_out * (w / w_sum);
        }
    }
    dense_to_csr(ng, &s0_dense)
}

/// Synthesizes 33-group `ECCO-33` cross sections for one Superphénix region index using `lut`.
pub(crate) fn build_spx_ecco33_region_data(
    reg: usize,
    lut: SpxRegionIndices,
) -> Result<Ecco33RegionData, String> {
    let ng = 33_usize;
    let mut sig_t = vec![0.0_f64; ng];
    let mut sig_a = vec![0.0_f64; ng];
    let mut nu_sig_f = vec![0.0_f64; ng];
    let mut chi = vec![0.0_f64; ng];
    let is_fissile = reg == lut.ic_mox
        || reg == lut.oc_mox
        || reg == lut.rad_blanket
        || reg == lut.ax_blanket;

    for g in 0..ng {
        let gf = usize_to_f64(g) / 32.0;
        let (st, sa, nsf) = if reg == lut.ic_mox {
            let st = 0.145 + 0.24 * gf + 0.04 * (gf * 6.0).sin().abs();
            let sa = 0.0048 + 0.015 * gf * gf;
            let fiss = 0.773
                * (0.0056
                    + 0.0072 * (1.0 - 0.30 * gf)
                    + if g < 5 { 0.0032 } else { 0.0 });
            (st, sa, fiss)
        } else if reg == lut.oc_mox {
            let st = 0.148 + 0.24 * gf + 0.04 * (gf * 6.0).sin().abs();
            let sa = 0.0050 + 0.0155 * gf * gf;
            let fiss = 0.773
                * (0.0068
                    + 0.0086 * (1.0 - 0.30 * gf)
                    + if g < 5 { 0.0032 } else { 0.0 });
            (st, sa, fiss)
        } else if reg == lut.rad_blanket || reg == lut.ax_blanket {
            let st = 0.165 + 0.26 * gf;
            let sa = 0.0035 + 0.016 * gf;
            let fiss = 0.773 * if g < 4 { 0.0020 } else { 0.0005 * gf };
            (st, sa, fiss)
        } else if reg == lut.scp_abs || reg == lut.sac_abs {
            (0.21 + 0.34 * gf, 0.025 + 0.085 * gf, 0.0)
        } else if reg == lut.dimep_dil || reg == lut.steel_refl {
            (0.16 + 0.25 * gf, 0.0012 + 0.0045 * gf, 0.0)
        } else {
            (0.09 + 0.15 * gf, 0.0004 + 0.0015 * gf, 0.0)
        };
        sig_t[g] = st;
        sig_a[g] = sa;
        nu_sig_f[g] = nsf;
        let x = usize_to_f64(g);
        chi[g] = if is_fissile {
            (-0.42 * x).exp() * (1.0 + 0.4 * x)
        } else {
            0.0
        };
    }

    if is_fissile {
        let chi_sum: f64 = chi.iter().sum();
        for c in &mut chi {
            *c /= chi_sum;
        }
    }
    let csr = build_ecco33_scattering_csr(&sig_t, &sig_a)?;
    Ok((sig_t, sig_a, nu_sig_f, chi, csr))
}

/// Builds the 10-region Superphénix 33-group `ECCO-33` [`MacroXsField`] mapped over `regions`.
pub(crate) fn build_spx_ecco33_xs(
    regions: &[usize],
    lut: SpxRegionIndices,
) -> Result<MacroXsField, String> {
    let mut table = Vec::with_capacity(10);
    for r in 0..10 {
        table.push(build_spx_ecco33_region_data(r, lut)?);
    }
    Ok(pack_ecco33_from_table(regions, &table, 8))
}

/// Builds the 3-region generic 33-group `ECCO-33` [`MacroXsField`] mapped over `regions`.
pub(crate) fn build_ecco33_xs(regions: &[usize]) -> Result<MacroXsField, String> {
    let table = vec![
        build_ecco33_region_data(0)?,
        build_ecco33_region_data(1)?,
        build_ecco33_region_data(2)?,
    ];
    Ok(pack_ecco33_from_table(regions, &table, 2))
}

/// Computes the scale-invariant relative `L2` scalar-flux difference between `ref_vec` and
/// `test_vec` after optimal least-squares scaling.
fn scalar_flux_l2_rel_diff(
    op: &MultiGroupOperator,
    ref_vec: &[f64],
    test_vec: &[f64],
) -> f64 {
    let mut s_ref = vec![0.0; op.n_groups * op.n_cells];
    let mut s_tst = vec![0.0; op.n_groups * op.n_cells];
    let mut n_r = 0.0_f64;
    let mut n_t = 0.0_f64;
    let mut dot = 0.0_f64;
    for g in 0..op.n_groups {
        for c in 0..op.n_cells {
            let vr = op.scalar_flux_at(ref_vec, g, c);
            let vt = op.scalar_flux_at(test_vec, g, c);
            let idx = g * op.n_cells + c;
            s_ref[idx] = vr;
            s_tst[idx] = vt;
            n_r += vr * vr;
            n_t += vt * vt;
            dot += vr * vt;
        }
    }
    let sign = if dot < 0.0 { -1.0 } else { 1.0 };
    let scale = if n_t > 0.0 {
        sign * (n_r / n_t).sqrt()
    } else {
        1.0
    };
    let diff_sq: f64 = s_ref
        .iter()
        .zip(&s_tst)
        .map(|(&a, &b)| (a - scale * b).powi(2))
        .sum();
    if n_r > 0.0 {
        (diff_sq / n_r).sqrt()
    } else {
        diff_sq.sqrt()
    }
}

// - structures section                                                               - //

/// Single solver comparison row recorded in `m7b_cmfd_bench.csv`.
#[derive(Clone)]
struct CmfdBenchRow {
    case_label: &'static str,
    n_groups: usize,
    n_cells: usize,
    solver_label: &'static str,
    keff: f64,
    dk_abs: f64,
    flux_l2: f64,
    outer_or_cycles: usize,
    fine_sweeps: usize,
    sweep_red_x: f64,
    wall_ms: f64,
    speedup_x: f64,
}

// - functions section                                                                - //

/// Benchmarks `Wielandt`, `1G-CMFD`, and `2G-CMFD` on one `(mesh, xs)` case and enforces the
/// `|Delta k_eff|` parity gate against `Wielandt`.
fn eval_cmfd_case(
    case_label: &'static str,
    mesh: &HexZMesh,
    xs: &MacroXsField,
    fast_split: usize,
    tol: &EigenTol,
    backend: &mut ComputeBackend,
) -> Result<Vec<CmfdBenchRow>, String> {
    let eigen_cfg = EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..Default::default()
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let op = fvm
        .assemble_system(mesh, xs)
        .map_err(|e| format!("cmfd {case_label} asm: {e:?}"))?;

    // The Wielandt reference runs on the same backend as the CMFD rows (device on CUDA for the
    // full-core case), so the speedup column compares algorithms on one machine.
    let t_w = Instant::now();
    let (w_sol, w_group_sweeps) = backend
        .solve_wielandt_profiled(&op, &fvm, tol)
        .map_err(|e| format!("cmfd {case_label} wielandt: {e}"))?;
    let w_ms = t_w.elapsed().as_secs_f64() * 1.0e3;
    let w_sweeps = usize::try_from(w_group_sweeps).unwrap_or(usize::MAX);

    let mut out = vec![CmfdBenchRow {
        case_label,
        n_groups: xs.n_groups,
        n_cells: mesh.num_cells(),
        solver_label: "Wielandt",
        keff: w_sol.keff,
        dk_abs: 0.0,
        flux_l2: 0.0,
        outer_or_cycles: w_sol.outer_iters,
        fine_sweeps: w_sweeps,
        sweep_red_x: 1.0,
        wall_ms: w_ms,
        speedup_x: 1.0,
    }];

    for (solver_label, gmode) in [
        ("1G-CMFD", CmfdGroupMode::OneGroup),
        ("2G-CMFD", CmfdGroupMode::TwoGroup { fast_split }),
    ] {
        let cmfd_cfg = CmfdConfig {
            group_mode: gmode,
            ..Default::default()
        };
        let t_c = Instant::now();
        let c_sol =
            backend.solve_eigen_cmfd(mesh, xs, &op, &eigen_cfg, &cmfd_cfg, tol, None)?;
        let c_ms = t_c.elapsed().as_secs_f64() * 1.0e3;
        let dk_abs = (c_sol.solution.keff - w_sol.keff).abs();
        let dk_gate = (10.0 * tol.k_tol).max(1.0e-8);
        if dk_abs >= dk_gate {
            return Err(format!(
                "{case_label} {solver_label} |Delta k_eff| = {dk_abs:.3e} >= {dk_gate:.1e}"
            ));
        }
        let flux_l2 = scalar_flux_l2_rel_diff(&op, &w_sol.flux.0, &c_sol.solution.flux.0);
        out.push(CmfdBenchRow {
            case_label,
            n_groups: xs.n_groups,
            n_cells: mesh.num_cells(),
            solver_label,
            keff: c_sol.solution.keff,
            dk_abs,
            flux_l2,
            outer_or_cycles: c_sol.cmfd_cycles,
            fine_sweeps: c_sol.fine_sweeps,
            sweep_red_x: usize_to_f64(w_sweeps) / usize_to_f64(c_sol.fine_sweeps.max(1)),
            wall_ms: c_ms,
            speedup_x: w_ms / c_ms.max(1.0e-3),
        });
    }
    Ok(out)
}

/// The canonical core map, resolved like the M7a benches (`ATOME_CORE_MAP`, then the committed
/// JSON from the working directory or an ancestor, then the builtin map).
fn load_canonical_spx_map() -> Result<CoreMap, String> {
    crate::benchmarks::spx_core::load_spx_core_map().map(|src| src.map)
}

/// Benchmarks `Wielandt` vs `1G`/`2G-CMFD` on the full 919-SA 33-group Superphénix core.
fn eval_spx_919_33g_cmfd_case(
    tol: &EigenTol,
    backend: &mut ComputeBackend,
) -> Result<Vec<CmfdBenchRow>, String> {
    let map = load_canonical_spx_map()?;
    let lut = SpxRegionIndices {
        ic_mox: 0,
        oc_mox: 1,
        rad_blanket: 2,
        ax_blanket: 3,
        scp_abs: 4,
        scp_foll: 5,
        sac_abs: 6,
        dimep_dil: 7,
        neutron_guide: 7,
        steel_refl: 8,
        na_plenum: 9,
    };
    let (mesh, _, regs) = build_spx_hex_z_mesh(
        &map,
        HexSubdivision::Hex1,
        (2, 2, 10, 2, 2),
        33,
        lut,
        (0.0, 0.0, 0.0),
    )?;
    let xs = build_spx_ecco33_xs(&regs, lut)?;
    eval_cmfd_case("SPX-919-33G", &mesh, &xs, 11, tol, backend)
}

/// Runs the `M7b` `CMFD` acceleration suite (`2G-HexZ`, `ECCO-33-HexZ`, and full 919-SA `33G`
/// outside `fast`) and writes CSV and speedup SVG outputs.
fn run_m7b_cmfd_bench(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<Vec<CmfdBenchRow>, String> {
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let tol = if fast {
        EigenTol {
            k_tol: prec.eigen_tol.k_tol.max(1.0e-9),
            flux_tol: prec.eigen_tol.flux_tol.max(5.0e-8),
            fiss_tol: prec.eigen_tol.fiss_tol.max(5.0e-8),
            inner_floor: prec.eigen_tol.inner_floor.max(1.0e-10),
        }
    } else if backend.is_cuda() {
        prec.eigen_tol
    } else {
        EigenTol {
            k_tol: prec.eigen_tol.k_tol.max(1.0e-10),
            flux_tol: prec.eigen_tol.flux_tol.max(1.0e-9),
            fiss_tol: prec.eigen_tol.fiss_tol.max(1.0e-9),
            inner_floor: prec.eigen_tol.inner_floor.max(1.0e-11),
        }
    };

    // Case 1: 2-group 3D Hex-Z
    let (coords_2g, is_sector, nz_2g, c_ring, b_ring) = if fast {
        (hex_ring_coords(2), false, 4_usize, 1_u32, 1_u32)
    } else {
        (hex_sector120_coords(17), true, 6_usize, 10_u32, 14_u32)
    };
    let reg_2g = build_hexz_core_regions(&coords_2g, nz_2g, c_ring, b_ring);
    let mut base_2g = Hex2dMesh::new(
        &coords_2g,
        &reg_2g[..coords_2g.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .map_err(|e| format!("2g base: {e:?}"))?;
    if is_sector {
        base_2g
            .apply_sector120_symmetry_bcs(17, 2)
            .map_err(|e| format!("2g sector bcs: {e:?}"))?;
    }
    let z_2g: Vec<f64> = (0..=nz_2g)
        .map(|i| 170.0 * usize_to_f64(i) / usize_to_f64(nz_2g))
        .collect();
    let mesh_2g = HexZMesh::new(
        base_2g,
        z_2g,
        Some(reg_2g.clone()),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .map_err(|e| format!("2g hexz: {e:?}"))?;
    let xs_2g = build_2g_cmfd_xs(&reg_2g)?;

    // Case 2: 33-group ECCO-33 3D Hex-Z
    let (coords_33, nz_33, c_33, b_33) = if fast {
        (hex_ring_coords(2), 4_usize, 1_u32, 1_u32)
    } else {
        (hex_ring_coords(5), 6_usize, 3_u32, 4_u32)
    };
    let reg_33 = build_hexz_core_regions(&coords_33, nz_33, c_33, b_33);
    let base_33 = Hex2dMesh::new(
        &coords_33,
        &reg_33[..coords_33.len()],
        21.0,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .map_err(|e| format!("33g base: {e:?}"))?;
    let z_33: Vec<f64> = (0..=nz_33)
        .map(|i| 160.0 * usize_to_f64(i) / usize_to_f64(nz_33))
        .collect();
    let mesh_33 = HexZMesh::new(
        base_33,
        z_33,
        Some(reg_33.clone()),
        BoundaryCond::Albedo(vec![0.0; 33]),
    )
    .map_err(|e| format!("33g hexz: {e:?}"))?;
    let xs_33 = build_ecco33_xs(&reg_33)?;

    let mut rows = eval_cmfd_case("2G-HexZ", &mesh_2g, &xs_2g, 1, &tol, backend)?;
    rows.extend(eval_cmfd_case(
        "ECCO-33-HexZ",
        &mesh_33,
        &xs_33,
        11,
        &tol,
        backend,
    )?);
    if !fast {
        rows.extend(eval_spx_919_33g_cmfd_case(&tol, backend)?);
    }

    write_cmfd_bench_artifacts(out_dir, &rows)?;
    Ok(rows)
}

/// Writes `m7b_cmfd_bench.csv` and `m7b_cmfd_speedup.svg` into `out_dir`.
fn write_cmfd_bench_artifacts(
    out_dir: &Path,
    rows: &[CmfdBenchRow],
) -> Result<(), String> {
    let mut f = fs::File::create(out_dir.join("m7b_cmfd_bench.csv"))
        .map_err(|e| format!("cmfd csv: {e}"))?;
    writeln!(
        f,
        "case,n_groups,n_cells,solver,keff,delta_keff_abs,flux_l2_rel_diff,outer_or_cycles,fine_sweeps,sweep_reduction_x,wall_ms,speedup_x"
    )
    .map_err(|e| format!("cmfd hdr: {e}"))?;
    for r in rows {
        writeln!(
            f,
            "{},{},{},{},{:.10},{:.3e},{:.3e},{},{},{:.2},{:.3},{:.2}",
            r.case_label,
            r.n_groups,
            r.n_cells,
            r.solver_label,
            r.keff,
            r.dk_abs,
            r.flux_l2,
            r.outer_or_cycles,
            r.fine_sweeps,
            r.sweep_red_x,
            r.wall_ms,
            r.speedup_x
        )
        .map_err(|e| format!("cmfd row: {e}"))?;
    }
    write_cmfd_speedup_svg(&out_dir.join("m7b_cmfd_speedup.svg"), rows)
}

// - types section                                                                    - //

/// `(hex_color, bar_height, raw_value)` descriptor for one bar in a grouped bar panel.
type BarSpec<'a> = (&'a str, f64, f64);
/// `(group_label, [baseline, 1G_cmfd, 2G_cmfd])` group descriptor for [`draw_grouped_bar_panel`].
type BarGroup<'a> = (&'a str, [BarSpec<'a>; 3]);

// - functions section                                                                - //

/// Formats a millisecond wall time as `<N>ms` below 1 s or `<X.XX>s` at/above 1 s.
fn format_wall_label(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.2}s", ms * 1.0e-3)
    } else {
        format!("{ms:.0}ms")
    }
}

/// Appends an inline SVG grouped bar-chart panel (linear or base-10 log ticks) to `svg`.
fn draw_grouped_bar_panel(
    svg: &mut String,
    panel: (f64, f64, f64, f64),
    title: &str,
    y_label: &str,
    groups: &[BarGroup<'_>],
    y_max: f64,
    log_ticks: Option<usize>,
) {
    let (px, py, pw, ph) = panel;
    let y_bot = py + ph;
    let cx = px + 0.5 * pw;
    let is_log_time = log_ticks.is_some();
    let n_ticks = log_ticks.unwrap_or(4).max(1);
    let _ = writeln!(
        svg,
        r##"    <text x="{cx:.1}" y="{:.1}" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">{title}</text>"##,
        py - 14.0
    );
    for step in 0..=n_ticks {
        let tick_val = usize_to_f64(step);
        let frac = if is_log_time {
            tick_val / y_max
        } else {
            tick_val / usize_to_f64(n_ticks)
        };
        let yv = y_max * frac;
        let sy = py + ph * (1.0 - frac);
        let tick_txt = if is_log_time {
            match step {
                0 => "1ms".to_string(),
                1 => "10ms".to_string(),
                2 => "100ms".to_string(),
                3 => "1s".to_string(),
                4 => "10s".to_string(),
                5 => "100s".to_string(),
                _ => format!("10^{step}"),
            }
        } else {
            format!("{yv:.0}")
        };
        let _ = writeln!(
            svg,
            r##"    <line x1="{px:.1}" y1="{sy:.1}" x2="{:.1}" y2="{sy:.1}" stroke="#e2e8f0" stroke-width="1"/>
    <text x="{:.1}" y="{sy:.1}" dy="0.35em" text-anchor="end" font-size="15" fill="#334155">{tick_txt}</text>"##,
            px + pw,
            px - 7.0
        );
    }
    let y_mid = py + 0.5 * ph;
    let yl_x = px - 56.0;
    let _ = writeln!(
        svg,
        r##"    <text x="{yl_x:.1}" y="{y_mid:.1}" text-anchor="middle" font-size="16" font-weight="600" fill="#0f172a" transform="rotate(-90 {yl_x:.1} {y_mid:.1})">{y_label}</text>"##
    );

    let n_grp = usize_to_f64(groups.len().max(1));
    let slot_w = pw / n_grp;
    let bar_w = (slot_w * 0.72) / 3.0;
    let gap = 5.0_f64;
    for (gi, (g_lbl, bars)) in groups.iter().enumerate() {
        let g_cx = px + (usize_to_f64(gi) + 0.5) * slot_w;
        let total_w = 3.0 * bar_w + 2.0 * gap;
        let x0 = g_cx - 0.5 * total_w;
        for (bi, &(col, plot_val, raw_val)) in bars.iter().enumerate() {
            let bx = x0 + usize_to_f64(bi) * (bar_w + gap);
            let h = ((plot_val / y_max) * ph).clamp(2.0, ph);
            let by = y_bot - h;
            let _ = writeln!(
                svg,
                r#"    <rect x="{bx:.1}" y="{by:.1}" width="{bar_w:.1}" height="{h:.1}" rx="2" fill="{col}"/>"#
            );
            let tx = bx + 0.5 * bar_w;
            let top_lbl = if is_log_time {
                format_wall_label(raw_val)
            } else {
                format!("{raw_val:.0}")
            };
            if bi > 0 {
                let mult = bars[0].2.max(1.0e-6) / raw_val.max(1.0e-3);
                let ty1 = (by - 22.0).max(py + 15.0);
                let ty2 = (by - 6.0).max(py + 31.0);
                let _ = writeln!(
                    svg,
                    r##"    <text x="{tx:.1}" y="{ty1:.1}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">{top_lbl}</text>
    <text x="{tx:.1}" y="{ty2:.1}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">({mult:.1}×)</text>"##
                );
            } else {
                let ty = (by - 6.0).max(py + 15.0);
                let _ = writeln!(
                    svg,
                    r##"    <text x="{tx:.1}" y="{ty:.1}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">{top_lbl}</text>"##
                );
            }
        }
        let _ = writeln!(
            svg,
            r##"    <text x="{g_cx:.1}" y="{:.1}" text-anchor="middle" font-size="15.5" font-weight="600" fill="#0f172a">{g_lbl}</text>"##,
            y_bot + 25.0
        );
    }
    let _ = writeln!(
        svg,
        r##"    <rect x="{px:.1}" y="{py:.1}" width="{pw:.1}" height="{ph:.1}" fill="none" stroke="#0f172a" stroke-width="1.3"/>"##
    );
}

/// Writes the dual-panel `m7b_cmfd_speedup.svg` chart comparing sweeps and log10 wall times.
fn write_cmfd_speedup_svg(path: &Path, rows: &[CmfdBenchRow]) -> Result<(), String> {
    let find_val = |case: &str, solver: &str, sweeps: bool| -> f64 {
        rows.iter()
            .find(|r| r.case_label == case && r.solver_label == solver)
            .map_or(0.0, |r| {
                if sweeps {
                    usize_to_f64(r.fine_sweeps)
                } else {
                    r.wall_ms
                }
            })
    };
    let cases = [
        ("2G-HexZ", "2G Hex-Z"),
        ("ECCO-33-HexZ", "33G 91-SA"),
        ("SPX-919-33G", "33G 919-SA"),
    ];
    let mut sweep_groups = Vec::new();
    let mut time_groups = Vec::new();
    for (case_key, disp) in cases {
        if !rows.iter().any(|r| r.case_label == case_key) {
            continue;
        }
        let sw = find_val(case_key, "Wielandt", true);
        let s1 = find_val(case_key, "1G-CMFD", true);
        let s2 = find_val(case_key, "2G-CMFD", true);
        sweep_groups.push((
            disp,
            [
                ("#64748b", sw, sw),
                ("#1d4ed8", s1, s1),
                ("#059669", s2, s2),
            ],
        ));
        let tw = find_val(case_key, "Wielandt", false);
        let t1 = find_val(case_key, "1G-CMFD", false);
        let t2 = find_val(case_key, "2G-CMFD", false);
        time_groups.push((
            disp,
            [
                ("#64748b", tw.max(1.0).log10(), tw),
                ("#1d4ed8", t1.max(1.0).log10(), t1),
                ("#059669", t2.max(1.0).log10(), t2),
            ],
        ));
    }
    let max_sw = sweep_groups
        .iter()
        .flat_map(|g| g.1.iter().map(|b| b.1))
        .fold(10.0_f64, f64::max)
        * 1.28;
    let max_log_raw = time_groups
        .iter()
        .flat_map(|g| g.1.iter().map(|b| b.1))
        .fold(2.0_f64, f64::max);
    let log_top_step = [3_usize, 4, 5, 6]
        .into_iter()
        .find(|&p| usize_to_f64(p) >= max_log_raw)
        .unwrap_or(6);
    let max_log_ms = usize_to_f64(log_top_step) + 0.55;

    let mut svg = String::with_capacity(6144);
    let _ = writeln!(
        svg,
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 468" width="940" height="468">
  <rect x="0" y="0" width="940" height="468" fill="#ffffff"/>
  <g font-family="Atkinson Hyperlegible Next, Helvetica Neue, Arial, sans-serif" fill="#0f172a">
    <text x="470" y="30" text-anchor="middle" font-size="20.5" font-weight="700">1G &amp; 2G odCMFD Acceleration on 2G, 33G 91-SA &amp; 33G 919-SA Superphénix Cores</text>"##
    );
    draw_grouped_bar_panel(
        &mut svg,
        (84.0, 82.0, 368.0, 272.0),
        "Fine-Group Transport Sweeps",
        "Group Sweeps [-]",
        &sweep_groups,
        max_sw,
        None,
    );
    draw_grouped_bar_panel(
        &mut svg,
        (554.0, 82.0, 368.0, 272.0),
        "Pure-Solver Wall Time (log10)",
        "Wall Time (log10 scale)",
        &time_groups,
        max_log_ms,
        Some(log_top_step),
    );
    let _ = writeln!(
        svg,
        r##"    <rect x="210" y="406" width="520" height="38" rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
    <rect x="230" y="419" width="16" height="12" rx="2" fill="#64748b"/>
    <text x="252" y="430" font-size="15.5" font-weight="600">Wielandt Baseline</text>
    <rect x="422" y="419" width="16" height="12" rx="2" fill="#1d4ed8"/>
    <text x="444" y="430" font-size="15.5" font-weight="600">1G-CMFD</text>
    <rect x="562" y="419" width="16" height="12" rx="2" fill="#059669"/>
    <text x="584" y="430" font-size="15.5" font-weight="600">2G-CMFD</text>
  </g>
</svg>"##
    );
    fs::write(path, svg).map_err(|e| format!("cmfd svg: {e}"))
}

/// Packs isothermal (`t_eff`, `t_na`, `rho_na`) Superphénix Bondarenko XS by deduplicating unique
/// region IDs across `cell_regions` and evaluating them in parallel.
fn pack_iso_spx_xs(
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    mesh: &HexZMesh,
    cell_regions: &[usize],
    t_eff: f64,
    t_na: f64,
    rho_na: f64,
) -> Result<MacroXsField, String> {
    let provider = BondarenkoXsProvider::new(bundle);
    let m = bundle.manifest();
    let (ng, idel) = (m.num_groups, m.delayed_group_count);
    let zais = &m.nuclide_zais;
    let n_na = SodiumFinkLeibowitz::atom_density_b_cm(rho_na)
        .map_err(|e| format!("na: {e:?}"))?;

    let mut reg_map: HashMap<usize, usize> = HashMap::new();
    let mut unique_regs = Vec::new();
    let mut cell_slot = Vec::with_capacity(cell_regions.len());
    for &r in cell_regions {
        let next = unique_regs.len();
        let slot = *reg_map.entry(r).or_insert_with(|| {
            unique_regs.push(r);
            next
        });
        cell_slot.push(slot);
    }
    if !validate_index_map(&cell_slot, cell_regions.len(), unique_regs.len()) {
        return Err("C15 cell-to-region index map invalid".to_string());
    }

    let mut temps = Vec::with_capacity(zais.len());
    for &z in zais {
        temps.push(match z {
            922_350 | 922_380 | 942_380 | 942_390 | 942_400 | 942_410 | 942_420
            | 952_410 => t_eff,
            _ => t_na,
        });
    }
    let reg_xs_res: Vec<Result<MacroXsField, String>> = unique_regs
        .par_iter()
        .map(|&reg| {
            let dens: Vec<f64> = zais
                .iter()
                .map(|&z| {
                    crate::benchmarks::spx_core::density_for_spx_region_in_bundle(
                        reg, lut, z, zais, n_na, 1.0,
                    )
                })
                .collect();
            provider
                .evaluate_cell_macro_xs(reg, zais, &dens, &temps, None)
                .map_err(|e| format!("eval macro xs: {e:?}"))
        })
        .collect();
    let mut reg_xs = Vec::with_capacity(unique_regs.len());
    for r in reg_xs_res {
        reg_xs.push(r?);
    }

    let nc = mesh.num_cells();
    let mut out = MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: idel,
        sig_t: Vec::with_capacity(nc * ng),
        sig_tr: Vec::with_capacity(nc * ng),
        sig_t2: Vec::with_capacity(nc * ng),
        d0: Vec::with_capacity(nc * ng),
        d2: Vec::with_capacity(nc * ng),
        sig_a: Vec::with_capacity(nc * ng),
        nu_sig_f: Vec::with_capacity(nc * ng),
        kappa_prompt_sig_f: Vec::with_capacity(nc * ng),
        kappa_decay_sig_f: Vec::with_capacity(nc * ng),
        chi: Vec::with_capacity(nc * ng),
        chi_p: Vec::with_capacity(nc * ng),
        chi_d: Vec::with_capacity(nc * idel * ng),
        beta_i: Vec::with_capacity(nc * idel),
        inv_vel: Vec::with_capacity(nc * ng),
        sig_s0_cells: Vec::with_capacity(nc),
    };
    for &slot in &cell_slot {
        let src = &reg_xs[slot];
        out.sig_t.extend_from_slice(&src.sig_t[..ng]);
        out.sig_tr.extend_from_slice(&src.sig_tr[..ng]);
        out.sig_t2.extend_from_slice(&src.sig_t2[..ng]);
        out.d0.extend_from_slice(&src.d0[..ng]);
        out.d2.extend_from_slice(&src.d2[..ng]);
        out.sig_a.extend_from_slice(&src.sig_a[..ng]);
        out.nu_sig_f.extend_from_slice(&src.nu_sig_f[..ng]);
        out.kappa_prompt_sig_f
            .extend_from_slice(&src.kappa_prompt_sig_f[..ng]);
        out.kappa_decay_sig_f
            .extend_from_slice(&src.kappa_decay_sig_f[..ng]);
        out.chi.extend_from_slice(&src.chi[..ng]);
        out.chi_p.extend_from_slice(&src.chi_p[..ng]);
        out.chi_d.extend_from_slice(&src.chi_d[..idel * ng]);
        out.beta_i.extend_from_slice(&src.beta_i[..idel]);
        out.inv_vel.extend_from_slice(&src.inv_vel[..ng]);
        out.sig_s0_cells.push(src.sig_s0_cells[0].clone());
    }
    Ok(out)
}

/// Integrates `FVM` prompt + decay fission power `[W]` per hexagonal assembly normalized to `p_th_w`.
fn assembly_powers_fvm(
    op: &MultiGroupOperator,
    phi: &FluxVec,
    mesh: &HexZMesh,
    n_hex: usize,
    p_th_w: f64,
) -> Result<Vec<f64>, String> {
    let phi_n =
        normalize_power(op, phi, p_th_w).map_err(|e| format!("fvm norm: {e:?}"))?;
    let (qp, qd) = op
        .cell_prompt_and_decay_power(&phi_n.0)
        .map_err(|e| format!("fvm power: {e:?}"))?;
    let cph = mesh.base_2d().cells_per_hex();
    let nz = mesh.nz();
    let vols = mesh.cell_volumes();
    let mut sa_w = vec![0.0_f64; n_hex];
    for iz in 0..nz {
        for (sa, sa_pow) in sa_w.iter_mut().enumerate() {
            for sub in 0..cph {
                let cell = prism_cell_index(iz, sa, sub, n_hex, cph)
                    .ok_or_else(|| "prism cell overflow".to_string())?;
                *sa_pow += (qp[cell] + qd[cell]) * vols[cell];
            }
        }
    }
    Ok(sa_w)
}

/// Integrates Trigonal-Z `NEM` prompt + decay fission power `[W]` per hexagonal assembly
/// normalized to `p_th_w`.
fn assembly_powers_nem(
    op: &NodalOperator,
    phi: &FluxVec,
    mesh: &HexZMesh,
    n_hex: usize,
    p_th_w: f64,
) -> Result<Vec<f64>, String> {
    let cph = mesh.base_2d().cells_per_hex();
    let nz = mesh.nz();
    let vols = mesh.cell_volumes();
    let ng = op.n_groups;
    let mut raw_sa = vec![0.0_f64; n_hex];
    let mut total_raw = 0.0_f64;
    for iz in 0..nz {
        for (sa, sa_pow) in raw_sa.iter_mut().enumerate() {
            for sub in 0..cph {
                let cell = prism_cell_index(iz, sa, sub, n_hex, cph)
                    .ok_or_else(|| "prism cell overflow".to_string())?;
                let mut q_cell = 0.0_f64;
                for g in 0..ng {
                    let idx = cell * ng + g;
                    let kf = op.kappa_prompt_sig_f[idx] + op.kappa_decay_sig_f[idx];
                    q_cell += kf * op.scalar_flux_at(&phi.0, g, cell);
                }
                let p_c = q_cell * vols[cell];
                *sa_pow += p_c;
                total_raw += p_c;
            }
        }
    }
    if total_raw <= 0.0 || !total_raw.is_finite() {
        return Err("invalid nodal fission power normalization".to_string());
    }
    let scale = p_th_w / total_raw;
    for v in &mut raw_sa {
        *v *= scale;
    }
    Ok(raw_sa)
}

// - structures section                                                               - //

/// Aggregate eigenvalues, adjoint/CMFD mismatches `[pcm]`, timing, power diffs `[%]`, and sector
/// oracle results from the `M7b` Superphénix re-validation.
struct SpxM7bResult {
    n_sas: usize,
    n_cells: usize,
    nz: usize,
    k_fvm_conf1: f64,
    k_fvm_conf2: f64,
    k_cmfd_conf1: f64,
    k_cmfd_conf2: f64,
    k_nem_conf1: f64,
    k_nem_conf2: f64,
    fvm_adj_pcm: f64,
    nem_adj_pcm: f64,
    cmfd_dk_pcm: f64,
    beta_eff_fvm_pcm: f64,
    beta_eff_nem_pcm: f64,
    fvm_ms: f64,
    cmfd_ms: f64,
    nem_ms: f64,
    max_power_diff_pct: f64,
    rms_power_diff_pct: f64,
    oracle: SpxSectorOracleResult,
}

// - types section                                                                    - //

/// Tuple returned by [`prepare_spx_core`]: `(bundle, map, lut, mesh, ax_kinds, regs_conf1, rho_na)`.
type SpxCoreContext = (
    NuclearDataBundle,
    CoreMap,
    SpxRegionIndices,
    HexZMesh,
    Vec<AxialZoneKind>,
    Vec<usize>,
    f64,
);

// - functions section                                                                - //

/// Builds the builtin Superphénix `v1.5` bundle, `Hex1` mesh (120° sector in `fast`), and baseline
/// Conf-1 region array at `720 K` sodium density `[kg/m^3]`.
fn prepare_spx_core(fast: bool) -> Result<SpxCoreContext, String> {
    let bundle = build_builtin_spx_v15_bundle()?;
    let mut map = load_canonical_spx_map()?;
    if fast {
        map = map
            .to_sector_120()
            .map_err(|e| format!("sector120 map: {e:?}"))?;
    }
    let lut = crate::benchmarks::spx_core::resolve_spx_region_indices(&bundle)?;
    let ng = bundle.manifest().num_groups;
    let nz_segs = if fast {
        (1, 1, 2, 1, 1)
    } else {
        (2, 2, 10, 2, 2)
    };
    let (mesh, ax_kinds, regs_conf1) = build_spx_hex_z_mesh(
        &map,
        HexSubdivision::Hex1,
        nz_segs,
        ng,
        lut,
        (0.0, 0.0, 0.0),
    )?;
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("na rho: {e:?}"))?;
    Ok((bundle, map, lut, mesh, ax_kinds, regs_conf1, rho_na))
}

// - structures section                                                               - //

/// Conf-1/Conf-2 `FVM` and `CMFD` eigenvalues, adjoint mismatch, `beta_eff`, and timings.
struct SpxFvmCmfdOut {
    op_c1: MultiGroupOperator,
    phi_fvm_c1: FluxVec,
    k_fvm_c1: f64,
    k_fvm_c2: f64,
    k_cmfd_c1: f64,
    k_cmfd_c2: f64,
    fvm_adj_pcm: f64,
    cmfd_dk_pcm: f64,
    beta_eff_fvm_pcm: f64,
    fvm_ms: f64,
    cmfd_ms: f64,
}

// - functions section                                                                - //

/// Solves Superphénix Conf-1/Conf-2 with `FVM`, adjoint `FVM` (`beta_eff`), and `1G-CMFD`.
fn solve_spx_fvm_and_cmfd(
    mesh: &HexZMesh,
    xs_conf1: &MacroXsField,
    xs_conf2: &MacroXsField,
    tol: &EigenTol,
    backend: &mut ComputeBackend,
) -> Result<SpxFvmCmfdOut, String> {
    let eigen_cfg = EigenConfig {
        precond: backend
            .precond_for_3d(mesh.num_cells().saturating_mul(xs_conf1.n_groups * 2)),
        ..EigenConfig::default()
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let t_fvm = Instant::now();
    let op_c1 = fvm
        .assemble_system(mesh, xs_conf1)
        .map_err(|e| format!("spx fvm asm1: {e:?}"))?;
    let (k_fvm_c1, phi_fvm_c1, _) =
        backend.solve_eigen_mesh_op(mesh, xs_conf1, &op_c1, &fvm, tol, None, 1)?;
    let op_c2 = fvm
        .assemble_system(mesh, xs_conf2)
        .map_err(|e| format!("spx fvm asm2: {e:?}"))?;
    let (k_fvm_c2, phi_fvm_c2, _) = backend.solve_eigen_mesh_op(
        mesh,
        xs_conf2,
        &op_c2,
        &fvm,
        tol,
        Some((&phi_fvm_c1, k_fvm_c1)),
        1,
    )?;
    let (adj_fvm_k, adj_fvm_flux, _) = backend.solve_adjoint_mesh_op(
        mesh,
        xs_conf2,
        &op_c2,
        &fvm,
        Some(k_fvm_c2),
        tol,
        1,
    )?;
    let fvm_ms = t_fvm.elapsed().as_secs_f64() * 1.0e3;
    let fvm_adj_pcm = (adj_fvm_k - k_fvm_c2).abs() * 1.0e5;
    let kin_fvm = compute_kinetics_params(&op_c2, &phi_fvm_c2, &adj_fvm_flux)
        .map_err(|e| format!("spx fvm kin: {e:?}"))?;

    let cmfd_cfg = CmfdConfig {
        group_mode: CmfdGroupMode::OneGroup,
        ..Default::default()
    };
    let t_cmfd = Instant::now();
    let sol_cmfd_c1 = backend
        .solve_eigen_cmfd(mesh, xs_conf1, &op_c1, &eigen_cfg, &cmfd_cfg, tol, None)?;
    let sol_cmfd_c2 = backend.solve_eigen_cmfd(
        mesh,
        xs_conf2,
        &op_c2,
        &eigen_cfg,
        &cmfd_cfg,
        tol,
        Some((&sol_cmfd_c1.solution.flux, sol_cmfd_c1.solution.keff)),
    )?;
    let cmfd_ms = t_cmfd.elapsed().as_secs_f64() * 1.0e3;
    let cmfd_dk_pcm = (sol_cmfd_c1.solution.keff - k_fvm_c1).abs() * 1.0e5;

    Ok(SpxFvmCmfdOut {
        op_c1,
        phi_fvm_c1,
        k_fvm_c1,
        k_fvm_c2,
        k_cmfd_c1: sol_cmfd_c1.solution.keff,
        k_cmfd_c2: sol_cmfd_c2.solution.keff,
        fvm_adj_pcm,
        cmfd_dk_pcm,
        beta_eff_fvm_pcm: kin_fvm.beta_eff * 1.0e5,
        fvm_ms,
        cmfd_ms,
    })
}

/// Normalizes fueled (`IC`/`OC` `MOX` and radial blanket) assembly powers by axial-plane hex area
/// so comparisons are invariant to `sector_120` power scaling.
fn normalized_fueled_sa_density(
    map: &CoreMap,
    mesh: &HexZMesh,
    sa_w: &[f64],
) -> Result<Vec<f64>, String> {
    let n_hex = map.assemblies.len();
    let cph = mesh.base_2d().cells_per_hex();
    let vols = mesh.cell_volumes();
    let mut dens = vec![0.0_f64; n_hex];
    let mut total_fueled = 0.0_f64;
    for (sa, sa_entry) in map.assemblies.iter().enumerate() {
        let mut area_vol = 0.0_f64;
        for sub in 0..cph {
            let cell = prism_cell_index(0, sa, sub, n_hex, cph)
                .ok_or_else(|| "prism cell overflow".to_string())?;
            area_vol += vols[cell];
        }
        let is_fueled = matches!(
            sa_entry.zone,
            AssemblyZone::InnerCoreMox
                | AssemblyZone::OuterCoreMox
                | AssemblyZone::RadialBlanket
        );
        if is_fueled && area_vol > 0.0 {
            let pd = sa_w[sa] / area_vol;
            dens[sa] = pd;
            total_fueled += pd;
        }
    }
    if total_fueled > 0.0 {
        for v in &mut dens {
            *v /= total_fueled;
        }
    }
    Ok(dens)
}

/// Computes `(max_abs_pct, rms_pct)` relative power differences `[%]` across fueled assemblies.
fn sector_power_diff_metrics(map: &CoreMap, p_ref: &[f64], p_test: &[f64]) -> (f64, f64) {
    let mut max_abs = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut cnt = 0_usize;
    for (i, sa) in map.assemblies.iter().enumerate() {
        let is_fueled = matches!(
            sa.zone,
            AssemblyZone::InnerCoreMox
                | AssemblyZone::OuterCoreMox
                | AssemblyZone::RadialBlanket
        );
        if is_fueled && p_ref[i] > 1.0e-12 {
            let pct = ((p_test[i] - p_ref[i]) / p_ref[i]) * 100.0;
            max_abs = max_abs.max(pct.abs());
            sq_sum += pct * pct;
            cnt += 1;
        }
    }
    let rms = if cnt > 0 {
        (sq_sum / usize_to_f64(cnt)).sqrt()
    } else {
        0.0
    };
    (max_abs, rms)
}

// - structures section                                                               - //

/// Shared bundle, sector core map, region LUT, sodium density, and tolerances for the `120°`
/// sector oracle sweep.
struct SectorOracleCtx<'a> {
    sec_map: &'a CoreMap,
    nz_segs: (usize, usize, usize, usize, usize),
    bundle: &'a NuclearDataBundle,
    lut: SpxRegionIndices,
    rho_na: f64,
    tol: &'a EigenTol,
    fast: bool,
}

// - functions section                                                                - //

/// Solves the Conf-1 `120°` sector oracle with `FVM` + `1G-odCMFD`, returning
/// `(n_cells, keff, norm_power_density, wall_ms)`.
fn solve_sector_conf1_fvm(
    ctx: &SectorOracleCtx<'_>,
    sub: HexSubdivision,
    nz_segs: (usize, usize, usize, usize, usize),
    backend: &mut ComputeBackend,
) -> Result<(usize, f64, Vec<f64>, f64), String> {
    let ng = ctx.bundle.manifest().num_groups;
    let (mesh, _, regs) =
        build_spx_hex_z_mesh(ctx.sec_map, sub, nz_segs, ng, ctx.lut, (0.0, 0.0, 0.0))?;
    let xs =
        pack_iso_spx_xs(ctx.bundle, ctx.lut, &mesh, &regs, 900.0, 720.0, ctx.rho_na)?;
    let fvm = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend
                .precond_for_3d(mesh.num_cells().saturating_mul(xs.n_groups * 2)),
            ..EigenConfig::default()
        },
    );
    let t0 = Instant::now();
    let op = fvm
        .assemble_system(&mesh, &xs)
        .map_err(|e| format!("sector fvm asm {sub:?}: {e:?}"))?;
    // The fine-mesh FVM oracles converge the same SP3 eigenpair with 1G odCMFD on one coarse node
    // per hexagon and axial layer (`C27` block aggregation; `Hex1` keeps one node per cell).
    let cmfd_cfg = CmfdConfig {
        spatial_block: mesh.base_2d().cells_per_hex(),
        ..CmfdConfig::default()
    };
    let sol = backend
        .solve_eigen_cmfd(&mesh, &xs, &op, &fvm.config, &cmfd_cfg, ctx.tol, None)?
        .solution;
    let ms = t0.elapsed().as_secs_f64() * 1.0e3;
    let p_th_w = if ctx.sec_map.sector_120 { 1.0e9 } else { 3.0e9 };
    let sa_w =
        assembly_powers_fvm(&op, &sol.flux, &mesh, ctx.sec_map.assemblies.len(), p_th_w)?;
    let pd = normalized_fueled_sa_density(ctx.sec_map, &mesh, &sa_w)?;
    Ok((mesh.num_cells(), sol.keff, pd, ms))
}

/// Solves one `NodalAxisMode` configuration of Trigonal-Z `NEM` on the sector oracle mesh,
/// returning `(keff, norm_power_density, wall_ms)`.
fn solve_sector_conf1_nem_mode(
    ctx: &SectorOracleCtx<'_>,
    mesh: &HexZMesh,
    xs: &MacroXsField,
    (sub, axis_mode): (HexSubdivision, NodalAxisMode),
    backend: &mut ComputeBackend,
) -> Result<(f64, Vec<f64>, f64), String> {
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        axis_mode,
        precond: PrecondKind::Ic0,
        d_hat_tol: if ctx.fast { 1.0e-7 } else { 1.0e-9 },
        ..Default::default()
    });
    let t0 = Instant::now();
    let sol = backend
        .solve_nem_eigen(&nem, mesh, xs, ctx.tol, None)
        .map_err(|e| format!("sector nem {sub:?} {axis_mode:?}: {e}"))?;
    let ms = t0.elapsed().as_secs_f64() * 1.0e3;
    let p_th_w = if ctx.sec_map.sector_120 { 1.0e9 } else { 3.0e9 };
    let sa_w = assembly_powers_nem(
        &sol.nem_operator,
        &sol.flux,
        mesh,
        ctx.sec_map.assemblies.len(),
        p_th_w,
    )?;
    let pd = normalized_fueled_sa_density(ctx.sec_map, mesh, &sa_w)?;
    Ok((sol.keff, pd, ms))
}

/// Runs `[Full3d, AxialOnly, RadialOnly]` Trigonal-Z `NEM` solves on one radial subdivision.
fn solve_sector_conf1_nem_modes(
    ctx: &SectorOracleCtx<'_>,
    sub: HexSubdivision,
    backend: &mut ComputeBackend,
) -> Result<[(f64, Vec<f64>, f64); 3], String> {
    let ng = ctx.bundle.manifest().num_groups;
    let (mesh, _, regs) = build_spx_hex_z_mesh(
        ctx.sec_map,
        sub,
        ctx.nz_segs,
        ng,
        ctx.lut,
        (0.0, 0.0, 0.0),
    )?;
    let xs =
        pack_iso_spx_xs(ctx.bundle, ctx.lut, &mesh, &regs, 900.0, 720.0, ctx.rho_na)?;
    let full = solve_sector_conf1_nem_mode(
        ctx,
        &mesh,
        &xs,
        (sub, NodalAxisMode::Full3d),
        backend,
    )?;
    let axial = solve_sector_conf1_nem_mode(
        ctx,
        &mesh,
        &xs,
        (sub, NodalAxisMode::AxialOnly),
        backend,
    )?;
    let radial = solve_sector_conf1_nem_mode(
        ctx,
        &mesh,
        &xs,
        (sub, NodalAxisMode::RadialOnly),
        backend,
    )?;
    Ok([full, axial, radial])
}

/// Evaluates reactivity offset `[pcm]` (`1/k_ref - 1/k`) and fueled-SA power diffs vs reference.
fn oracle_metrics_vs_ref(
    sec_map: &CoreMap,
    k_ref: f64,
    pd_ref: &[f64],
    (k, pd, ms): (f64, Vec<f64>, f64),
) -> OracleMeshMetrics {
    let (max_pct, rms_pct) = sector_power_diff_metrics(sec_map, pd_ref, &pd);
    OracleMeshMetrics {
        k,
        dk_pcm: (1.0 / k_ref - 1.0 / k) * 1.0e5,
        max_pct,
        rms_pct,
        ms,
    }
}

/// Runs the full `120°` sector oracle comparing `Hex1`/`Tri(1)` `FVM` and `NEM` modes against
/// `Tri(2)` (and `Tri(1) × 60L`) reference solves.
#[allow(
    clippy::too_many_lines,
    reason = "SPX 120-deg sector oracle driver slightly exceeds 120 lines after 80-col wrapping"
)]
fn run_spx_sector_oracle(
    bundle: &NuclearDataBundle,
    map: &CoreMap,
    lut: SpxRegionIndices,
    rho_na: f64,
    tol: &EigenTol,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<SpxSectorOracleResult, String> {
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let sec_map = if fast && !map.sector_120 {
        map.to_sector_120()
            .map_err(|e| format!("oracle sector120: {e:?}"))?
    } else {
        map.clone()
    };
    let nz_segs = if prec.m7b_sector_nz == 6 {
        (1, 1, 2, 1, 1)
    } else {
        axial_zone_layers(prec.m7b_sector_nz.max(5)).unwrap_or((2, 2, 10, 2, 2))
    };
    let ctx = SectorOracleCtx {
        sec_map: &sec_map,
        nz_segs,
        bundle,
        lut,
        rho_na,
        tol,
        fast,
    };
    let (_, k_h1_fvm, pd_h1_fvm, ms_h1_fvm) =
        solve_sector_conf1_fvm(&ctx, HexSubdivision::Hex1, ctx.nz_segs, backend)?;

    if fast {
        let ng = bundle.manifest().num_groups;
        let (mesh_h1, _, regs_h1) = build_spx_hex_z_mesh(
            &sec_map,
            HexSubdivision::Hex1,
            nz_segs,
            ng,
            lut,
            (0.0, 0.0, 0.0),
        )?;
        let xs_h1 =
            pack_iso_spx_xs(bundle, lut, &mesh_h1, &regs_h1, 900.0, 720.0, rho_na)?;
        let nem_h1 = solve_sector_conf1_nem_mode(
            &ctx,
            &mesh_h1,
            &xs_h1,
            (HexSubdivision::Hex1, NodalAxisMode::Full3d),
            backend,
        )?;
        return Ok(SpxSectorOracleResult {
            n_sas: sec_map.assemblies.len(),
            tri2_cells: 0,
            tri2_k: k_h1_fvm,
            tri2_ms: ms_h1_fvm,
            hex1_fvm: OracleMeshMetrics {
                k: k_h1_fvm,
                ms: ms_h1_fvm,
                ..Default::default()
            },
            hex1_nem: oracle_metrics_vs_ref(&sec_map, k_h1_fvm, &pd_h1_fvm, nem_h1),
            ..Default::default()
        });
    }

    let [nem_h1_full, nem_h1_ax, nem_h1_rad] =
        solve_sector_conf1_nem_modes(&ctx, HexSubdivision::Hex1, backend)?;
    let (_, k_t1_fvm, pd_t1_fvm, ms_t1_fvm) =
        solve_sector_conf1_fvm(&ctx, HexSubdivision::Tri(1), ctx.nz_segs, backend)?;
    let [nem_t1_full, nem_t1_ax, nem_t1_rad] =
        solve_sector_conf1_nem_modes(&ctx, HexSubdivision::Tri(1), backend)?;
    let (tri2_cells, k_tri2, pd_tri2, ms_tri2) =
        solve_sector_conf1_fvm(&ctx, HexSubdivision::Tri(2), ctx.nz_segs, backend)?;
    let nz_ref = axial_zone_layers(prec.m7b_sector_ref_nz.clamp(20, 120))
        .unwrap_or((6, 9, 30, 9, 6));
    let (tri1_60l_cells, k_t1_60l, pd_t1_60l, ms_t1_60l) =
        solve_sector_conf1_fvm(&ctx, HexSubdivision::Tri(1), nz_ref, backend)?;

    let k_t1_ax = nem_t1_ax.0;
    let k_t1_full = nem_t1_full.0;
    Ok(SpxSectorOracleResult {
        n_sas: sec_map.assemblies.len(),
        tri2_cells,
        tri2_k: k_tri2,
        tri2_ms: ms_tri2,
        hex1_fvm: oracle_metrics_vs_ref(
            &sec_map,
            k_tri2,
            &pd_tri2,
            (k_h1_fvm, pd_h1_fvm, ms_h1_fvm),
        ),
        hex1_nem: oracle_metrics_vs_ref(&sec_map, k_tri2, &pd_tri2, nem_h1_full),
        hex1_nem_ax: oracle_metrics_vs_ref(&sec_map, k_tri2, &pd_tri2, nem_h1_ax),
        hex1_nem_rad: oracle_metrics_vs_ref(&sec_map, k_tri2, &pd_tri2, nem_h1_rad),
        tri1_fvm: oracle_metrics_vs_ref(
            &sec_map,
            k_tri2,
            &pd_tri2,
            (k_t1_fvm, pd_t1_fvm, ms_t1_fvm),
        ),
        tri1_nem: oracle_metrics_vs_ref(&sec_map, k_tri2, &pd_tri2, nem_t1_full),
        tri1_nem_ax: oracle_metrics_vs_ref(&sec_map, k_tri2, &pd_tri2, nem_t1_ax),
        tri1_nem_rad: oracle_metrics_vs_ref(&sec_map, k_tri2, &pd_tri2, nem_t1_rad),
        tri1_60l_cells,
        tri1_60l: oracle_metrics_vs_ref(
            &sec_map,
            k_tri2,
            &pd_tri2,
            (k_t1_60l, pd_t1_60l, ms_t1_60l),
        ),
        tri1_fvm_dk_60l_pcm: (1.0 / k_t1_60l - 1.0 / k_t1_fvm) * 1.0e5,
        tri1_nem_ax_dk_60l_pcm: (1.0 / k_t1_60l - 1.0 / k_t1_ax) * 1.0e5,
        tri1_nem_full_dk_60l_pcm: (1.0 / k_t1_60l - 1.0 / k_t1_full) * 1.0e5,
    })
}

/// Writes the `RdBu` hex heatmap SVG (`m7b_spx_nem_power_diff.svg`) of `NEM` vs `FVM` power diffs.
fn write_spx_power_diff_svg(
    out_dir: &Path,
    map: &CoreMap,
    mesh: &HexZMesh,
    diff_pct: &[f64],
    zone_ids: &[usize],
) -> Result<(), String> {
    let b2 = mesh.base_2d();
    let show_edges = !map.sector_120 && b2.cells_per_hex() == 1;
    write_polygon_heatmap_svg(
        &out_dir.join("m7b_spx_nem_power_diff.svg"),
        b2.points_2d(),
        b2.verts_per_cell(),
        b2.cell_vertices(),
        diff_pct,
        Some(zone_ids),
        &HeatmapSpec {
            title: "Superphénix Conf1: Level 2 NEM vs Level 1 FVM Power Diff",
            subtitle: "(P_{NEM} - P_{FVM}) / P_{FVM} × 100 [%] across 919 SAs",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "ΔP / P [%]",
            colormap: ColorMap::RdBu,
            show_cell_edges: show_edges,
        },
    )
    .map_err(|e| format!("spx power diff svg: {e}"))
}

/// Re-validates Superphénix Conf-1/Conf-2 with `FVM`, `1G-CMFD`, and Trigonal-Z `NEM`, runs the
/// `120°` sector oracle, and writes `m7b_spx_nem_power_diff.svg` and `m7b_summary.csv`.
#[allow(
    clippy::too_many_lines,
    reason = "M7b SPX revalidation driver slightly exceeds 120 lines after 80-col wrapping"
)]
fn run_m7b_spx_revalidation(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<SpxM7bResult, String> {
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let (bundle, map, lut, mesh, ax_kinds, regs_conf1, rho_na) = prepare_spx_core(fast)?;
    let cph = mesh.base_2d().cells_per_hex();
    let regs_conf2 = build_core_regions_3d(&map, &ax_kinds, cph, 0.40, 0.40, 0.0, lut)
        .map_err(|e| format!("spx conf2 regs: {e:?}"))?;
    let xs_conf1 =
        pack_iso_spx_xs(&bundle, lut, &mesh, &regs_conf1, 900.0, 720.0, rho_na)?;
    let xs_conf2 =
        pack_iso_spx_xs(&bundle, lut, &mesh, &regs_conf2, 900.0, 720.0, rho_na)?;

    let tol = EigenTol {
        k_tol: prec.eigen_tol.k_tol.min(1.0e-9),
        flux_tol: prec.eigen_tol.flux_tol.min(1.0e-7),
        fiss_tol: prec.eigen_tol.fiss_tol.min(1.0e-9),
        inner_floor: prec.eigen_tol.inner_floor.min(1.0e-10),
    };
    let fc = solve_spx_fvm_and_cmfd(&mesh, &xs_conf1, &xs_conf2, &tol, backend)?;

    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        precond: PrecondKind::Ic0,
        d_hat_tol: if fast { 1.0e-7 } else { 1.0e-9 },
        ..Default::default()
    });
    let t_nem = Instant::now();
    let sol_nem_c1 = backend
        .solve_nem_eigen(&nem, &mesh, &xs_conf1, &tol, None)
        .map_err(|e| format!("spx nem c1: {e}"))?;
    let sol_nem_c2 = backend
        .solve_nem_eigen(
            &nem,
            &mesh,
            &xs_conf2,
            &tol,
            Some((&sol_nem_c1.flux, sol_nem_c1.keff)),
        )
        .map_err(|e| format!("spx nem c2: {e}"))?;
    let adj_nem_c2 = nem
        .solve_adjoint(&sol_nem_c2.nem_operator, Some(sol_nem_c2.keff), &tol)
        .map_err(|e| format!("spx nem adj: {e:?}"))?;
    // The NLI forward k stops at `tol.k_tol`; the adjoint is converged to 1e-12 on the frozen
    // operator. Compare the adjoint with the forward eigenvalue of that same frozen operator at
    // the same tolerance (the discrete-adjoint identity), and check the NLI k against it at the
    // forward solve's own tolerance.
    let fwd_nem_c2 = nem
        .solve_frozen_forward(
            &sol_nem_c2.nem_operator,
            Some((&sol_nem_c2.flux, sol_nem_c2.keff)),
            &tol,
        )
        .map_err(|e| format!("spx nem frozen fwd: {e:?}"))?;
    let k_gate_fwd = (tol.k_tol * 10.0).min(1.0e-7);
    if (fwd_nem_c2.keff - sol_nem_c2.keff).abs() >= k_gate_fwd {
        return Err(format!(
            "SPX NEM forward k {:.12} differs from its frozen-operator eigenvalue {:.12} by >= {k_gate_fwd:e}",
            sol_nem_c2.keff, fwd_nem_c2.keff
        ));
    }
    let nem_ms = t_nem.elapsed().as_secs_f64() * 1.0e3;
    let nem_adj_pcm = (adj_nem_c2.keff - fwd_nem_c2.keff).abs() * 1.0e5;
    if nem_adj_pcm >= 1.0e-6 {
        return Err(format!(
            "SPX NEM discrete adjoint mismatch {nem_adj_pcm:.3e} >= 1e-6 pcm"
        ));
    }
    let kin_nem = compute_nodal_kinetics_params(
        &sol_nem_c2.nem_operator,
        &sol_nem_c2.flux,
        &adj_nem_c2.flux,
    )
    .map_err(|e| format!("spx nem kin: {e:?}"))?;

    let n_hex = map.assemblies.len();
    let p_th_w = if map.sector_120 { 1.0e9 } else { 3.0e9 };
    let p_fvm = assembly_powers_fvm(&fc.op_c1, &fc.phi_fvm_c1, &mesh, n_hex, p_th_w)?;
    let p_nem = assembly_powers_nem(
        &sol_nem_c1.nem_operator,
        &sol_nem_c1.flux,
        &mesh,
        n_hex,
        p_th_w,
    )?;

    let (diff_pct, zone_ids, max_abs, rms) = compute_power_diff_map(&map, &p_fvm, &p_nem);
    write_spx_power_diff_svg(out_dir, &map, &mesh, &diff_pct, &zone_ids)?;
    let oracle = run_spx_sector_oracle(&bundle, &map, lut, rho_na, &tol, prec, backend)?;

    let res = SpxM7bResult {
        n_sas: n_hex,
        n_cells: mesh.num_cells(),
        nz: mesh.nz(),
        k_fvm_conf1: fc.k_fvm_c1,
        k_fvm_conf2: fc.k_fvm_c2,
        k_cmfd_conf1: fc.k_cmfd_c1,
        k_cmfd_conf2: fc.k_cmfd_c2,
        k_nem_conf1: sol_nem_c1.keff,
        k_nem_conf2: sol_nem_c2.keff,
        fvm_adj_pcm: fc.fvm_adj_pcm,
        nem_adj_pcm,
        cmfd_dk_pcm: fc.cmfd_dk_pcm,
        beta_eff_fvm_pcm: fc.beta_eff_fvm_pcm,
        beta_eff_nem_pcm: kin_nem.beta_eff * 1.0e5,
        fvm_ms: fc.fvm_ms,
        cmfd_ms: fc.cmfd_ms,
        nem_ms,
        max_power_diff_pct: max_abs,
        rms_power_diff_pct: rms,
        oracle,
    };
    write_m7b_summary_csv(out_dir, &res)?;
    Ok(res)
}

/// Computes `(diff_pct, zone_ids, max_abs_pct, rms_pct)` of `p_nem` relative to `p_fvm` over
/// fueled assemblies.
fn compute_power_diff_map(
    map: &CoreMap,
    p_fvm: &[f64],
    p_nem: &[f64],
) -> (Vec<f64>, Vec<usize>, f64, f64) {
    let mut diff_pct = Vec::with_capacity(map.assemblies.len());
    let mut zone_ids = Vec::with_capacity(map.assemblies.len());
    let mut max_abs = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut active_cnt = 0_usize;
    for (i, sa) in map.assemblies.iter().enumerate() {
        zone_ids.push(sa.zone.category_id());
        let is_fueled = matches!(
            sa.zone,
            AssemblyZone::InnerCoreMox
                | AssemblyZone::OuterCoreMox
                | AssemblyZone::RadialBlanket
        );
        if is_fueled && p_fvm[i] > 1.0 {
            let pct = ((p_nem[i] - p_fvm[i]) / p_fvm[i]) * 100.0;
            diff_pct.push(pct);
            max_abs = max_abs.max(pct.abs());
            sq_sum += pct * pct;
            active_cnt += 1;
        } else {
            diff_pct.push(0.0);
        }
    }
    let rms = if active_cnt > 0 {
        (sq_sum / usize_to_f64(active_cnt)).sqrt()
    } else {
        0.0
    };
    (diff_pct, zone_ids, max_abs, rms)
}

/// Writes the wide `m7b_summary.csv` table covering full-core `FVM`/`CMFD`/`NEM` and sector oracles.
fn write_m7b_summary_csv(out_dir: &Path, r: &SpxM7bResult) -> Result<(), String> {
    let mut f = fs::File::create(out_dir.join("m7b_summary.csv"))
        .map_err(|e| format!("m7b summary csv: {e}"))?;
    let o = &r.oracle;
    writeln!(
        f,
        "n_sas,n_cells,nz,k_fvm_conf1,k_fvm_conf2,k_cmfd_conf1,k_cmfd_conf2,k_nem_conf1,k_nem_conf2,fvm_adj_pcm,nem_adj_pcm,cmfd_dk_pcm,beta_eff_fvm_pcm,beta_eff_nem_pcm,fvm_ms,cmfd_ms,nem_ms,max_power_diff_pct,rms_power_diff_pct,sec_n_sas,sec_tri2_cells,sec_tri2_k,sec_tri2_ms,sec_hex1_fvm_k,sec_hex1_fvm_dk_pcm,sec_hex1_fvm_max_pct,sec_hex1_fvm_rms_pct,sec_hex1_fvm_ms,sec_hex1_nem_k,sec_hex1_nem_dk_pcm,sec_hex1_nem_max_pct,sec_hex1_nem_rms_pct,sec_hex1_nem_ms,sec_tri1_fvm_k,sec_tri1_fvm_dk_pcm,sec_tri1_fvm_max_pct,sec_tri1_fvm_rms_pct,sec_tri1_fvm_ms,sec_tri1_nem_k,sec_tri1_nem_dk_pcm,sec_tri1_nem_max_pct,sec_tri1_nem_rms_pct,sec_tri1_nem_ms,sec_hex1_nem_ax_k,sec_hex1_nem_ax_dk_pcm,sec_hex1_nem_ax_max_pct,sec_hex1_nem_ax_rms_pct,sec_hex1_nem_ax_ms,sec_hex1_nem_rad_k,sec_hex1_nem_rad_dk_pcm,sec_hex1_nem_rad_max_pct,sec_hex1_nem_rad_rms_pct,sec_hex1_nem_rad_ms,sec_tri1_nem_ax_k,sec_tri1_nem_ax_dk_pcm,sec_tri1_nem_ax_max_pct,sec_tri1_nem_ax_rms_pct,sec_tri1_nem_ax_ms,sec_tri1_nem_rad_k,sec_tri1_nem_rad_dk_pcm,sec_tri1_nem_rad_max_pct,sec_tri1_nem_rad_rms_pct,sec_tri1_nem_rad_ms,sec_tri1_60l_cells,sec_tri1_60l_k,sec_tri1_60l_dk_vs_tri2_pcm,sec_tri1_60l_max_pct,sec_tri1_60l_rms_pct,sec_tri1_60l_ms,sec_tri1_fvm_dk_60l_pcm,sec_tri1_nem_ax_dk_60l_pcm,sec_tri1_nem_full_dk_60l_pcm"
    )
    .map_err(|e| format!("m7b summary hdr: {e}"))?;
    write!(
        f,
        "{},{},{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.3e},{:.3e},{:.3e},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{},{},{:.8},{:.3},{:.8},{:.3},{:.4},{:.4},{:.3},{:.8},{:.3},{:.4},{:.4},{:.3},{:.8},{:.3},{:.4},{:.4},{:.3},{:.8},{:.3},{:.4},{:.4},{:.3}",
        r.n_sas,
        r.n_cells,
        r.nz,
        r.k_fvm_conf1,
        r.k_fvm_conf2,
        r.k_cmfd_conf1,
        r.k_cmfd_conf2,
        r.k_nem_conf1,
        r.k_nem_conf2,
        r.fvm_adj_pcm,
        r.nem_adj_pcm,
        r.cmfd_dk_pcm,
        r.beta_eff_fvm_pcm,
        r.beta_eff_nem_pcm,
        r.fvm_ms,
        r.cmfd_ms,
        r.nem_ms,
        r.max_power_diff_pct,
        r.rms_power_diff_pct,
        o.n_sas,
        o.tri2_cells,
        o.tri2_k,
        o.tri2_ms,
        o.hex1_fvm.k,
        o.hex1_fvm.dk_pcm,
        o.hex1_fvm.max_pct,
        o.hex1_fvm.rms_pct,
        o.hex1_fvm.ms,
        o.hex1_nem.k,
        o.hex1_nem.dk_pcm,
        o.hex1_nem.max_pct,
        o.hex1_nem.rms_pct,
        o.hex1_nem.ms,
        o.tri1_fvm.k,
        o.tri1_fvm.dk_pcm,
        o.tri1_fvm.max_pct,
        o.tri1_fvm.rms_pct,
        o.tri1_fvm.ms,
        o.tri1_nem.k,
        o.tri1_nem.dk_pcm,
        o.tri1_nem.max_pct,
        o.tri1_nem.rms_pct,
        o.tri1_nem.ms,
    )
    .map_err(|e| format!("m7b summary row1: {e}"))?;
    writeln!(
        f,
        ",{:.8},{:.3},{:.4},{:.4},{:.3},{:.8},{:.3},{:.4},{:.4},{:.3},{:.8},{:.3},{:.4},{:.4},{:.3},{:.8},{:.3},{:.4},{:.4},{:.3},{},{:.8},{:.3},{:.4},{:.4},{:.3},{:.3},{:.3},{:.3}",
        o.hex1_nem_ax.k,
        o.hex1_nem_ax.dk_pcm,
        o.hex1_nem_ax.max_pct,
        o.hex1_nem_ax.rms_pct,
        o.hex1_nem_ax.ms,
        o.hex1_nem_rad.k,
        o.hex1_nem_rad.dk_pcm,
        o.hex1_nem_rad.max_pct,
        o.hex1_nem_rad.rms_pct,
        o.hex1_nem_rad.ms,
        o.tri1_nem_ax.k,
        o.tri1_nem_ax.dk_pcm,
        o.tri1_nem_ax.max_pct,
        o.tri1_nem_ax.rms_pct,
        o.tri1_nem_ax.ms,
        o.tri1_nem_rad.k,
        o.tri1_nem_rad.dk_pcm,
        o.tri1_nem_rad.max_pct,
        o.tri1_nem_rad.rms_pct,
        o.tri1_nem_rad.ms,
        o.tri1_60l_cells,
        o.tri1_60l.k,
        o.tri1_60l.dk_pcm,
        o.tri1_60l.max_pct,
        o.tri1_60l.rms_pct,
        o.tri1_60l.ms,
        o.tri1_fvm_dk_60l_pcm,
        o.tri1_nem_ax_dk_60l_pcm,
        o.tri1_nem_full_dk_60l_pcm,
    )
    .map_err(|e| format!("m7b summary row2: {e}"))
}

// - structures section                                                               - //

/// Shared unrodded/rodded cross sections, forward/adjoint reference fluxes, and solver context for
/// the bilinear rod-cusping sweep.
struct CuspingStepCtx<'a> {
    bundle: &'a NuclearDataBundle,
    map: &'a CoreMap,
    ax_kinds: &'a [AxialZoneKind],
    lut: SpxRegionIndices,
    mesh: &'a HexZMesh,
    xs_unrod: &'a MacroXsField,
    xs_rodded: &'a MacroXsField,
    ref_fwd: &'a FluxVec,
    ref_adj: &'a FluxVec,
    k_ref: f64,
    rho_na: f64,
    fvm: &'a FvmNeutronicsSolver,
    tol: &'a EigenTol,
}

// - types section                                                                    - //

/// `(insertion_pct, k_stair, rho_stair_pcm, k_smooth, rho_smooth_pcm, diff_abs_pcm)` row.
type CuspingCsvRow = (usize, f64, f64, f64, f64, f64);

// - functions section                                                                - //

/// Evaluates staircase (snapped) vs flux/adjoint-weighted bilinear rod blending at `pct`% insertion,
/// updating warm-start guesses for both branches.
fn eval_cusping_step(
    ctx: &CuspingStepCtx<'_>,
    pct: usize,
    prev_stair: &mut (FluxVec, f64),
    prev_smooth: &mut (FluxVec, f64),
    backend: &mut ComputeBackend,
) -> Result<CuspingCsvRow, String> {
    let cph = ctx.mesh.base_2d().cells_per_hex();
    let ins = usize_to_f64(pct) / 100.0;
    let regs_snap =
        build_core_regions_3d(ctx.map, ctx.ax_kinds, cph, ins, ins, 0.0, ctx.lut)
            .map_err(|e| format!("cusp snap regs: {e:?}"))?;
    let xs_snap = pack_iso_spx_xs(
        ctx.bundle, ctx.lut, ctx.mesh, &regs_snap, 900.0, 720.0, ctx.rho_na,
    )?;
    let op_snap = ctx
        .fvm
        .assemble_system(ctx.mesh, &xs_snap)
        .map_err(|e| format!("cusp snap asm {pct}%: {e:?}"))?;
    let (k_snap, flux_snap, _) = backend.solve_eigen_mesh_op(
        ctx.mesh,
        &xs_snap,
        &op_snap,
        ctx.fvm,
        ctx.tol,
        Some((&prev_stair.0, prev_stair.1)),
        1,
    )?;
    let rho_stair = ((k_snap - ctx.k_ref) / (k_snap * ctx.k_ref)) * 1.0e5;
    *prev_stair = (flux_snap, k_snap);

    let weights = build_core_rod_weights_3d(ctx.map, ctx.ax_kinds, cph, ins, ins, 0.0)
        .map_err(|e| format!("cusp rod weights {pct}%: {e:?}"))?;
    let xs_smooth = blend_partial_rod_macro_xs(
        ctx.xs_unrod,
        ctx.xs_rodded,
        &weights.cell_rodded_frac,
        Some((ctx.ref_fwd, ctx.ref_adj)),
        Some(ctx.mesh),
    )
    .map_err(|e| format!("cusp blend {pct}%: {e:?}"))?;
    let op_smooth = ctx
        .fvm
        .assemble_system(ctx.mesh, &xs_smooth)
        .map_err(|e| format!("cusp smooth asm {pct}%: {e:?}"))?;
    let (k_smooth, flux_smooth, _) = backend.solve_eigen_mesh_op(
        ctx.mesh,
        &xs_smooth,
        &op_smooth,
        ctx.fvm,
        ctx.tol,
        Some((&prev_smooth.0, prev_smooth.1)),
        1,
    )?;
    let rho_smooth = ((k_smooth - ctx.k_ref) / (k_smooth * ctx.k_ref)) * 1.0e5;
    *prev_smooth = (flux_smooth, k_smooth);

    Ok((
        pct,
        k_snap,
        rho_stair,
        k_smooth,
        rho_smooth,
        (rho_stair - rho_smooth).abs(),
    ))
}

/// Runs the 0–100 % `SCP` bank rod-cusping S-curve on the `120°` symmetry sector, returning
/// `(total_smooth_worth_pcm, max_cusping_artifact_pcm)`.
fn run_m7b_cusping_scurve(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(f64, f64), String> {
    let fast = matches!(prec.tier, PrecisionTier::Fast);
    let bundle = build_builtin_spx_v15_bundle()?;
    let full_map = load_canonical_spx_map()?;
    // Exact 120° rotational symmetry sector (307 SAs, <1e-5 pcm parity with 919 SAs) keeps the
    // 21-point fine insertion sweep fast while exercising the full 21-SCP bank geometry.
    let map = full_map
        .to_sector_120()
        .map_err(|e| format!("cusping sector120: {e:?}"))?;
    let lut = crate::benchmarks::spx_core::resolve_spx_region_indices(&bundle)?;
    let ng = bundle.manifest().num_groups;
    let nz_segs = if fast {
        (1, 1, 4, 1, 1)
    } else {
        (1, 1, 10, 1, 1)
    };
    let (mesh, ax_kinds, regs_unrod) = build_spx_hex_z_mesh(
        &map,
        HexSubdivision::Hex1,
        nz_segs,
        ng,
        lut,
        (0.0, 0.0, 0.0),
    )?;
    let cph = mesh.base_2d().cells_per_hex();
    let regs_rodded = build_core_regions_3d(&map, &ax_kinds, cph, 1.0, 1.0, 0.0, lut)
        .map_err(|e| format!("cusping rodded regs: {e:?}"))?;
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("na rho: {e:?}"))?;
    let xs_unrod =
        pack_iso_spx_xs(&bundle, lut, &mesh, &regs_unrod, 900.0, 720.0, rho_na)?;
    let xs_rodded =
        pack_iso_spx_xs(&bundle, lut, &mesh, &regs_rodded, 900.0, 720.0, rho_na)?;

    let tol = prec.eigen_tol;
    let fvm = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend
                .precond_for_3d(mesh.num_cells().saturating_mul(xs_unrod.n_groups * 2)),
            ..Default::default()
        },
    );
    let op_unrod = fvm
        .assemble_system(&mesh, &xs_unrod)
        .map_err(|e| format!("cusping asm unrod: {e:?}"))?;
    let (k_ref, flux_ref, _) =
        backend.solve_eigen_mesh_op(&mesh, &xs_unrod, &op_unrod, &fvm, &tol, None, 1)?;
    let (_, adj_flux, _) = backend.solve_adjoint_mesh_op(
        &mesh,
        &xs_unrod,
        &op_unrod,
        &fvm,
        Some(k_ref),
        &tol,
        1,
    )?;

    let step = prec.m7b_cusp_step_pct.clamp(1, 50);
    let mut steps_pct: Vec<usize> = (0..=100).step_by(step).collect();
    if steps_pct.last().copied() != Some(100) {
        steps_pct.push(100);
    }

    let ctx = CuspingStepCtx {
        bundle: &bundle,
        map: &map,
        ax_kinds: &ax_kinds,
        lut,
        mesh: &mesh,
        xs_unrod: &xs_unrod,
        xs_rodded: &xs_rodded,
        ref_fwd: &flux_ref,
        ref_adj: &adj_flux,
        k_ref,
        rho_na,
        fvm: &fvm,
        tol: &tol,
    };
    let mut stair_pts = Vec::with_capacity(steps_pct.len());
    let mut smooth_pts = Vec::with_capacity(steps_pct.len());
    let mut csv_rows = Vec::with_capacity(steps_pct.len());
    let mut prev_stair = (flux_ref.clone(), k_ref);
    let mut prev_smooth = (flux_ref.clone(), k_ref);
    for &pct in &steps_pct {
        let row =
            eval_cusping_step(&ctx, pct, &mut prev_stair, &mut prev_smooth, backend)?;
        let x = usize_to_f64(pct);
        stair_pts.push((x, row.2));
        smooth_pts.push((x, row.4));
        csv_rows.push(row);
    }

    write_cusping_artifacts(out_dir, &csv_rows, &stair_pts, &smooth_pts)?;
    let total_worth = smooth_pts.last().map_or(0.0, |p| p.1);
    let max_artifact = csv_rows.iter().map(|r| r.5).fold(0.0_f64, f64::max);
    Ok((total_worth, max_artifact))
}

/// Writes `m7b_cusping_scurve.csv` and `m7b_cusping_scurve.svg` into `out_dir`.
fn write_cusping_artifacts(
    out_dir: &Path,
    rows: &[(usize, f64, f64, f64, f64, f64)],
    stair_pts: &[(f64, f64)],
    smooth_pts: &[(f64, f64)],
) -> Result<(), String> {
    let mut f = fs::File::create(out_dir.join("m7b_cusping_scurve.csv"))
        .map_err(|e| format!("cusp csv: {e}"))?;
    writeln!(
        f,
        "insertion_pct,k_stair,rho_stair_pcm,k_smooth,rho_smooth_pcm,cusping_diff_abs_pcm"
    )
    .map_err(|e| format!("cusp hdr: {e}"))?;
    for &(pct, ks, rs, km, rm, diff) in rows {
        writeln!(f, "{pct},{ks:.8},{rs:.3},{km:.8},{rm:.3},{diff:.3}")
            .map_err(|e| format!("cusp row: {e}"))?;
    }
    write_multi_line_chart_styled_svg(
        &out_dir.join("m7b_cusping_scurve.svg"),
        "21-SCP Rod-Cusping Mitigation: Bilinear AxialRodWeights vs Stair-Stepped",
        "21-SCP Bank Insertion [%]",
        "Δρ [pcm]",
        &[
            LineSeriesSpec {
                label: "Stair-Stepped Layer Snapping",
                color: SERIES_COLORS[1],
                points: stair_pts,
            },
            LineSeriesSpec {
                label: "Bilinear Flux-Weighted (AxialRodWeights)",
                color: SERIES_COLORS[0],
                points: smooth_pts,
            },
        ],
        &[true, false],
    )
    .map_err(|e| format!("cusp svg: {e}"))
}

/// Runs the complete Milestone 7b validation & benchmark suite with explicit [`SimPrecision`]
/// and [`ComputeBackend`].
///
/// # Errors
/// Returns `Err(String)` if any solver, convergence/parity gate, or artifact export fails.
pub(crate) fn run_nem_cmfd_bench_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<NemCmfdSummary, String> {
    let t_start = Instant::now();
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir m7b out: {e}"))?;

    let (_, conv_fvm_8_pcm, conv_nem_8_pcm, min_axial_err_reduction_x) =
        run_m7b_convergence(out_dir, prec, backend)?;
    println!(
        "[m7b_bench] (1/4) convergence OK red={min_axial_err_reduction_x:.2}x elapsed={:.1}s",
        t_start.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();
    let cmfd_rows = run_m7b_cmfd_bench(out_dir, prec, backend)?;
    println!(
        "[m7b_bench] (2/4) CMFD matrix OK elapsed={:.1}s",
        t_start.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();
    let spx = run_m7b_spx_revalidation(out_dir, prec, backend)?;
    println!(
        "[m7b_bench] (3/4) SPX NEM revalidation OK k1={:.6} elapsed={:.1}s",
        spx.k_nem_conf1,
        t_start.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();
    let (cusping_total_worth_pcm, cusping_max_artifact_pcm) =
        run_m7b_cusping_scurve(out_dir, prec, backend)?;
    println!(
        "[m7b_bench] (4/4) cusping S-curve OK worth={cusping_total_worth_pcm:.1}pcm elapsed={:.1}s",
        t_start.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let find_cmfd = |solver: &str| -> (f64, f64) {
        cmfd_rows
            .iter()
            .find(|r| r.case_label == "ECCO-33-HexZ" && r.solver_label == solver)
            .map_or((0.0, 0.0), |r| (r.sweep_red_x, r.speedup_x))
    };
    let (ecco33_1g_sweep_red_x, ecco33_1g_speedup_x) = find_cmfd("1G-CMFD");
    let (ecco33_2g_sweep_red_x, ecco33_2g_speedup_x) = find_cmfd("2G-CMFD");
    let max_cmfd_dk_abs = cmfd_rows.iter().map(|r| r.dk_abs).fold(0.0_f64, f64::max);

    let wall_dur = t_start.elapsed();
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "m7b_bench",
        wall_dur,
        None,
        None,
    )?;

    let _ = u64_to_f64(0);
    Ok(NemCmfdSummary {
        conv_fvm_8_pcm,
        conv_nem_8_pcm,
        min_axial_err_reduction_x,
        ecco33_1g_sweep_red_x,
        ecco33_1g_speedup_x,
        ecco33_2g_sweep_red_x,
        ecco33_2g_speedup_x,
        max_cmfd_dk_abs,
        spx_fvm_k_conf1: spx.k_fvm_conf1,
        spx_nem_k_conf1: spx.k_nem_conf1,
        spx_fvm_k_conf2: spx.k_fvm_conf2,
        spx_nem_k_conf2: spx.k_nem_conf2,
        spx_nem_adj_mismatch_pcm: spx.nem_adj_pcm,
        spx_cmfd_dk_pcm: spx.cmfd_dk_pcm,
        spx_max_power_diff_pct: spx.max_power_diff_pct,
        spx_rms_power_diff_pct: spx.rms_power_diff_pct,
        cusping_total_worth_pcm,
        cusping_max_artifact_pcm,
        wall_time_s: wall_dur.as_secs_f64(),
    })
}

/// Runs the complete Milestone 7b validation & benchmark suite into `out_dir`.
///
/// # Errors
/// Returns `Err(String)` if any solver, convergence/parity gate, or artifact export fails.
pub fn run_nem_cmfd_bench(out_dir: &Path, fast: bool) -> Result<NemCmfdSummary, String> {
    let prec = if fast {
        SimPrecision::fast()
    } else {
        SimPrecision::standard()
    };
    run_nem_cmfd_bench_with_config(out_dir, &prec, &mut ComputeBackend::Cpu)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::print_stderr,
    reason = "smoke test and ignored benchmark unwrap validated paths and print diagnostics"
)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    /// The standard-tier `Tri(1)` sector-oracle NEM (99,252 cells) with its NLI cycles' 1G CMFD
    /// eigensolves offloaded to the coarse algorithm on its host mirror (bit for bit what the GPU
    /// runs): every offloaded solve converges within its `BiCGSTAB` caps (no silent CPU fallback)
    /// and the nodal eigenpair matches the CPU one. Run with `--ignored` (about a minute).
    #[test]
    #[ignore = "standard-tier 99,252-cell NEM solved twice; run explicitly with --ignored"]
    fn spx_tri1_nem_coarse_offload_converges_at_scale() {
        use atome_neutronics::HostCoarseEigen;
        let (bundle, map, lut, _, _, _, rho_na) = prepare_spx_core(false).unwrap();
        let ng = bundle.manifest().num_groups;
        let (mesh, _, regs) = build_spx_hex_z_mesh(
            &map,
            HexSubdivision::Tri(1),
            (2, 2, 10, 2, 2),
            ng,
            lut,
            (0.0, 0.0, 0.0),
        )
        .unwrap();
        let xs =
            pack_iso_spx_xs(&bundle, lut, &mesh, &regs, 900.0, 720.0, rho_na).unwrap();
        let tol = SimPrecision::from_tier(PrecisionTier::Standard).eigen_tol;
        let tol = EigenTol {
            k_tol: tol.k_tol.min(1.0e-9),
            flux_tol: tol.flux_tol.min(1.0e-7),
            fiss_tol: tol.fiss_tol.min(1.0e-9),
            inner_floor: tol.inner_floor.min(1.0e-10),
        };
        let nem = TrigonalNemSolver::new(TrigonalNemConfig {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Quadratic,
            precond: PrecondKind::Ic0,
            d_hat_tol: 1.0e-9,
            ..Default::default()
        });
        let t_cpu = Instant::now();
        let cpu = nem.solve_eigenvalue(&mesh, &xs, &tol).unwrap();
        let cpu_s = t_cpu.elapsed().as_secs_f64();
        let mut host = HostCoarseEigen::default();
        let t_off = Instant::now();
        let off = nem
            .solve_eigenvalue_offload(&mesh, &xs, &tol, None, Some(&mut host))
            .unwrap();
        let off_s = t_off.elapsed().as_secs_f64();
        let dk = (off.keff - cpu.keff).abs();
        println!(
            "[nem offload SPX Tri(1) {} cells] k {:.10} vs {:.10} |dk| {dk:.2e} outers {} vs {} | coarse solves {} solved {} failed {} outers {} bicgstab {} ({:.1}/solve) | {cpu_s:.1}s cpu vs {off_s:.1}s host mirror",
            mesh.num_cells(),
            off.keff,
            cpu.keff,
            off.outer_iters,
            cpu.outer_iters,
            host.solves,
            host.solved,
            host.failed,
            host.outers,
            host.inner_iters,
            usize_to_f64(host.inner_iters) / usize_to_f64(host.solved.max(1)),
        );
        assert_eq!(host.failed, 0, "offloaded coarse solves broke down");
        assert!(host.solved > 0);
        assert!(dk <= 1.0e-8, "|dk| {dk:e}");
    }

    /// The full-core `919`-SA Superphénix core, `Tri(1)` cells, `nz` planes, 33-group ECCO-33
    /// cross sections (the `profile-gpu` `spx33g` problem at `nz = 40`).
    fn spx_ecco33_tri1(nz: usize) -> (HexZMesh, MacroXsField) {
        let map = load_canonical_spx_map().unwrap();
        let lut = SpxRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 7,
            steel_refl: 8,
            na_plenum: 9,
        };
        let (mesh, _, regs) = build_spx_hex_z_mesh(
            &map,
            HexSubdivision::Tri(1),
            axial_zone_layers(nz).unwrap(),
            33,
            lut,
            (0.0, 0.0, 0.0),
        )
        .unwrap();
        let xs = build_spx_ecco33_xs(&regs, lut).unwrap();
        (mesh, xs)
    }

    /// M10 reference timings on this machine's CPU: the `profile-gpu` `spx33g` problem
    /// (`220,560 x 33G` FVM-`SP3`, `1G-odCMFD` on hexagon nodes, its tolerances) with the CPU
    /// preconditioner. Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "M10 CPU reference timing (220,560 x 33G); run explicitly with --ignored"]
    fn m10_cpu_reference_spx33g_fvm_cmfd() {
        let (mesh, xs) = spx_ecco33_tri1(40);
        let t_asm = Instant::now();
        let eigen_cfg = EigenConfig {
            precond: PrecondKind::Ic0,
            ..EigenConfig::default()
        };
        let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
        let op = fvm.assemble_system(&mesh, &xs).unwrap();
        let asm_s = t_asm.elapsed().as_secs_f64();
        let cmfd_cfg = CmfdConfig {
            spatial_block: mesh.base_2d().cells_per_hex(),
            ..CmfdConfig::default()
        };
        let tol = EigenTol {
            k_tol: 1.0e-10,
            flux_tol: 1.0e-9,
            fiss_tol: 1.0e-9,
            inner_floor: 1.0e-11,
        };
        let t = Instant::now();
        let sol = atome_neutronics::solve_eigenvalue_cmfd(
            &mesh, &xs, &op, &eigen_cfg, &cmfd_cfg, &tol, None,
        )
        .unwrap();
        println!(
            "[m10 cpu] spx33g {} cells x 33G FVM-SP3 1G-odCMFD: assembly {asm_s:.2}s solve {:.2}s k={:.9} cycles {} sweeps {}",
            mesh.num_cells(),
            t.elapsed().as_secs_f64(),
            sol.solution.keff,
            sol.cmfd_cycles,
            sol.fine_sweeps
        );
    }

    /// Host setup of one resident CMFD solve at flagship size (`spx33g`, `220,560 x 33G`): the
    /// tables every GPU solve builds on the host before its first kernel (CMFD mesh cache,
    /// aggregation, resident tables), and with `--features cuda` the scatter dedup it uploads.
    /// Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "host setup profile (220,560 x 33G); run explicitly with --ignored"]
    fn host_setup_profile_spx33g() {
        let (mesh, xs) = spx_ecco33_tri1(40);
        let pattern = atome_neutronics::MeshSparsityPattern::build(&mesh).unwrap();
        let t_asm = Instant::now();
        let op = MultiGroupOperator::assemble_with_pattern(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::BlockJacobi,
            &pattern,
        )
        .unwrap();
        let asm_s = t_asm.elapsed().as_secs_f64();
        let eigen_cfg = EigenConfig {
            precond: PrecondKind::BlockJacobi,
            ..EigenConfig::default()
        };
        let cmfd_cfg = CmfdConfig {
            spatial_block: mesh.base_2d().cells_per_hex(),
            ..CmfdConfig::default()
        };
        let tol = EigenTol {
            k_tol: 1.0e-10,
            flux_tol: 1.0e-9,
            fiss_tol: 1.0e-9,
            inner_floor: 1.0e-11,
        };
        let mut setup = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let mut setup_s = 0.0;
            let stop = atome_neutronics::solve_eigenvalue_cmfd_resident(
                &mesh,
                &xs,
                &op,
                &eigen_cfg,
                &cmfd_cfg,
                &tol,
                None,
                |_| -> Result<
                    atome_neutronics::HostResidentBackend<'_>,
                    atome_neutronics::NeutronicsError,
                > {
                    setup_s = t0.elapsed().as_secs_f64();
                    Err(atome_neutronics::NeutronicsError::InvalidInput(
                        "profile stop".to_string(),
                    ))
                },
            );
            assert!(stop.is_err());
            setup.push(setup_s);
        }
        setup.sort_by(f64::total_cmp);
        println!(
            "[host setup spx33g] {} cells x 33G: assembly {asm_s:.3}s | resident tables before the backend: min {:.4}s median {:.4}s",
            mesh.num_cells(),
            setup[0],
            setup[setup.len() / 2]
        );
        #[cfg(feature = "cuda")]
        {
            let view = op.flat_scatter_parts(false).unwrap();
            let mut dedup = Vec::new();
            for _ in 0..3 {
                let t = Instant::now();
                let table = atome_cuda::deduplicate_flat_scatter(
                    op.n_cells,
                    op.n_groups,
                    view.indptr,
                    view.other,
                    view.values,
                    usize::MAX,
                )
                .unwrap();
                dedup.push(t.elapsed().as_secs_f64());
                assert!(table.is_some());
            }
            dedup.sort_by(f64::total_cmp);
            println!("[host setup spx33g] scatter dedup: min {:.4}s", dedup[0]);
        }
    }

    /// Convergence tier of [`nem33g_report`].
    #[derive(Clone, Copy)]
    enum NemTolTier {
        /// An M10 Feat 2 tier ([`crate::benchmarks::cpu_drivers::SolverTolTier`]: `precision` or `basic`).
        M10(crate::benchmarks::cpu_drivers::SolverTolTier),
        /// `EigenTol::production()` with `D_hat` `1e-9`.
        Production,
        /// The standard precision tier with `D_hat` `1e-9`.
        Standard,
    }

    /// One 33-group NEM solve on `mesh`, printed whether it converges or not, at `tier`
    /// (`ATOME_M10_NEM_TOL=precision|basic|production|standard` overrides).
    fn nem33g_report(
        label: &str,
        mesh: &HexZMesh,
        xs: &MacroXsField,
        tier: NemTolTier,
    ) -> bool {
        use crate::benchmarks::cpu_drivers::SolverTolTier;
        let tier = match std::env::var("ATOME_M10_NEM_TOL").as_deref().map(str::trim) {
            Ok("precision") => NemTolTier::M10(SolverTolTier::Precision),
            Ok("basic") => NemTolTier::M10(SolverTolTier::Basic),
            Ok("production") => NemTolTier::Production,
            Ok("standard") => NemTolTier::Standard,
            _ => tier,
        };
        let (tol, d_hat_tol, tier_name) = match tier {
            NemTolTier::M10(t) => (t.eigen_tol(), t.d_hat_tol(), t.as_str()),
            NemTolTier::Production => (EigenTol::production(), 1.0e-9, "production"),
            NemTolTier::Standard => (
                SimPrecision::from_tier(PrecisionTier::Standard).eigen_tol,
                1.0e-9,
                "standard",
            ),
        };
        let label = format!("{label} [{tier_name}]");
        let tl_order = match std::env::var("ATOME_NEM_TL").as_deref() {
            Ok("flat") => TransverseLeakageOrder::Flat,
            _ => TransverseLeakageOrder::Quadratic,
        };
        let nem = TrigonalNemSolver::new(TrigonalNemConfig {
            mode: TransportMode::TransportSp3,
            tl_order,
            precond: PrecondKind::Ic0,
            d_hat_tol,
            ..Default::default()
        });
        let t = Instant::now();
        let res = nem.solve_eigenvalue(mesh, xs, &tol);
        let secs = t.elapsed().as_secs_f64();
        match res {
            Ok(sol) => {
                println!(
                    "[m10 cpu] NEM {label} {} cells x 33G (d_hat_tol {d_hat_tol:e}): converged in {secs:.2}s k={:.9} outers {} nodal updates {}",
                    mesh.num_cells(),
                    sol.keff,
                    sol.outer_iters,
                    sol.nodal_updates
                );
                true
            }
            Err(e) => {
                println!(
                    "[m10 cpu] NEM {label} {} cells x 33G (d_hat_tol {d_hat_tol:e}): NOT converged after {secs:.2}s: {e:?}",
                    mesh.num_cells()
                );
                false
            }
        }
    }

    /// M10 Feat 2 proxy on this machine's CPU: the full-core 33-group Trigonal-Z NEM at 18
    /// planes (synthetic ECCO-33 data, the M10 Feat 2 `precision` tier;
    /// `ATOME_M10_NEM_TOL=basic|production|standard` for the others), `Hex1` and with
    /// `ATOME_M10_NEM_TRI1=1` `Tri(1)`, plus the small 33-group ECCO-33 core of the CMFD
    /// matrix. Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "M10 CPU reference timing (33-group full-core NEM); run explicitly with --ignored"]
    fn m10_cpu_reference_nem33g_tri1() {
        let coords = hex_ring_coords(5);
        let reg = build_hexz_core_regions(&coords, 6, 3, 4);
        let base = Hex2dMesh::new(
            &coords,
            &reg[..coords.len()],
            21.0,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::Albedo(vec![0.0; 33]),
        )
        .unwrap();
        let z: Vec<f64> = (0..=6).map(|i| 160.0 * usize_to_f64(i) / 6.0).collect();
        let small = HexZMesh::new(
            base,
            z,
            Some(reg.clone()),
            BoundaryCond::Albedo(vec![0.0; 33]),
        )
        .unwrap();
        let xs_small = build_ecco33_xs(&reg).unwrap();
        nem33g_report(
            "ECCO-33-HexZ (61 hex x 6L)",
            &small,
            &xs_small,
            NemTolTier::M10(crate::benchmarks::cpu_drivers::SolverTolTier::Precision),
        );
        let map = load_canonical_spx_map().unwrap();
        let lut = SpxRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 7,
            steel_refl: 8,
            na_plenum: 9,
        };
        let (mesh_hex, _, regs_hex) = build_spx_hex_z_mesh(
            &map,
            HexSubdivision::Hex1,
            (2, 2, 10, 2, 2),
            33,
            lut,
            (0.0, 0.0, 0.0),
        )
        .unwrap();
        let xs_hex = build_spx_ecco33_xs(&regs_hex, lut).unwrap();
        nem33g_report(
            "SPX Hex1 18L",
            &mesh_hex,
            &xs_hex,
            NemTolTier::M10(crate::benchmarks::cpu_drivers::SolverTolTier::Precision),
        );
        // The full-core `Tri(1)` case (99,252 cells) last ran 2026-12-12 on the M2: no convergence
        // after 200 outers / 80 nodal updates (~590 s; `d_hat` residual 1.7e-3, k 0.97890837).
        // Set `ATOME_M10_NEM_TRI1=1` to rerun it.
        if std::env::var("ATOME_M10_NEM_TRI1").is_ok_and(|v| v.trim() == "1") {
            let (mesh_tri, xs_tri) = spx_ecco33_tri1(18);
            nem33g_report(
                "SPX Tri(1) 18L",
                &mesh_tri,
                &xs_tri,
                NemTolTier::M10(crate::benchmarks::cpu_drivers::SolverTolTier::Precision),
            );
        }
    }

    /// 33-group NEM convergence reproducer (`docs/REVIEW.md` §19.3): the SPX core on
    /// `ATOME_NEM_DIAG=<hex1|tri1|tri2>:<nz>[:sector]` (default `hex1:6`) at the M10 Feat 2 `precision`
    /// tier (`ATOME_M10_NEM_TOL=basic|production|standard` for the others), `ATOME_NEM_TL=flat` for
    /// flat transverse leakage, `ATOME_NEM_FACE=<i>` to print a face's cells and regions. `hex1:6` stalls after 200
    /// outers in 19 s on the M2 (`D_hat` residual 1.8e-2, set by the near-void plenum faces); the
    /// sector variant's vacuum sector cuts add stalls of their own.
    #[test]
    #[ignore = "diagnostic; run explicitly with --ignored"]
    fn m10_nem33g_diag() {
        let spec =
            std::env::var("ATOME_NEM_DIAG").unwrap_or_else(|_| "hex1:6".to_owned());
        let parts: Vec<&str> = spec.split(':').collect();
        let sub = match parts[0] {
            "tri1" => HexSubdivision::Tri(1),
            "tri2" => HexSubdivision::Tri(2),
            _ => HexSubdivision::Hex1,
        };
        let nz: usize = parts.get(1).map_or(6, |v| v.parse().unwrap());
        let sector = parts.get(2).is_some_and(|v| *v == "sector");
        let mut map = load_canonical_spx_map().unwrap();
        if sector {
            map = map.to_sector_120().unwrap();
        }
        let lut = SpxRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 7,
            steel_refl: 8,
            na_plenum: 9,
        };
        let (mesh, _, regs) = build_spx_hex_z_mesh(
            &map,
            sub,
            axial_zone_layers(nz).unwrap(),
            33,
            lut,
            (0.0, 0.0, 0.0),
        )
        .unwrap();
        let xs = build_spx_ecco33_xs(&regs, lut).unwrap();
        if let Ok(fs) = std::env::var("ATOME_NEM_FACE") {
            let f_idx: usize = fs.parse().unwrap();
            let f = &mesh.faces()[f_idx];
            let nb = match f.kind {
                atome_mesh::FaceKind::Interior { neighbor, .. } => neighbor,
                atome_mesh::FaceKind::Boundary { .. } => usize::MAX,
            };
            println!("[diag] face {f_idx} kind {:?}", f.kind);
            println!(
                "[diag] face {f_idx}: owner {} region {} | neighbor {} region {} | area {:.3} cm2 | center {:?}",
                f.owner,
                regs[f.owner],
                nb,
                regs.get(nb).copied().unwrap_or(usize::MAX),
                f.area_cm2,
                f.center_cm
            );
        }
        nem33g_report(
            &spec,
            &mesh,
            &xs,
            NemTolTier::M10(crate::benchmarks::cpu_drivers::SolverTolTier::Precision),
        );
    }

    #[test]
    fn m7b_bench_fast_smoke_passes_gates() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atome_m7b_smoke_{nanos}"));
        let summary = run_nem_cmfd_bench(&dir, true).unwrap();
        assert!(summary.min_axial_err_reduction_x > 2.0);
        assert!(summary.max_cmfd_dk_abs < 1.0e-8);
        assert!(summary.ecco33_1g_sweep_red_x >= 2.0);
        assert!(summary.spx_nem_adj_mismatch_pcm < 1.0e-6);
        assert!(summary.cusping_total_worth_pcm < -500.0);
        assert!(dir.join("m7b_convergence.csv").exists());
        assert!(dir.join("m7b_nem_vs_fvm_convergence.svg").exists());
        assert!(dir.join("m7b_cmfd_bench.csv").exists());
        assert!(dir.join("m7b_cmfd_speedup.svg").exists());
        assert!(dir.join("m7b_summary.csv").exists());
        assert!(dir.join("m7b_spx_nem_power_diff.svg").exists());
        assert!(dir.join("m7b_cusping_scurve.csv").exists());
        assert!(dir.join("m7b_cusping_scurve.svg").exists());
        assert!(dir.join("run_meta.csv").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "SPX-919-33G verification-tolerance CMFD diagnostic; run explicitly with --ignored"]
    fn spx_919_33g_cmfd_verif_tol_benchmark() {
        let tol = EigenTol {
            k_tol: 1.0e-10,
            flux_tol: 1.0e-9,
            fiss_tol: 1.0e-9,
            inner_floor: 1.0e-11,
        };
        let rows = eval_spx_919_33g_cmfd_case(&tol, &mut ComputeBackend::Cpu).unwrap();
        for r in &rows {
            eprintln!(
                "[SPX-919-33G] {} keff={:.10} dk={:.3e} l2={:.3e} cyc={} sweeps={} red={:.2}x wall={:.1}ms spd={:.2}x",
                r.solver_label,
                r.keff,
                r.dk_abs,
                r.flux_l2,
                r.outer_or_cycles,
                r.fine_sweeps,
                r.sweep_red_x,
                r.wall_ms,
                r.speedup_x
            );
        }
    }
}
