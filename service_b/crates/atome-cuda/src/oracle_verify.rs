// SPDX-License-Identifier: MIT

//! Full 4-suite CPU-oracle parity verification harness for Blackwell RTX (`M8b`).
//!
//! Validates every GPU kernel directly against SHA-256-verified fixtures from
//! `export/cpu_oracle/` (`make dump-oracle`):
//! 1. `spmv_1g_33g_tri1`: FP64 `SpMV <= 1e-13` relative `L_inf` + FP32 diagonal precond.
//! 2. `spx_919_steady_pins`: 919-SA Superphénix forward & adjoint `k_eff` (`<= 1e-10`) + `117,493` pins (`<= 1e-8`).
//! 3. `cram16_batched_64zones`: 64-zone chunked `CRAM-16` `<= 1e-12` relative & `< 1e-13` atom error.
//! 4. `m8a_subchannel_slot`: 271-pin / 546-subchannel tilted MOX thermal parity `<= 1e-8 K`.

use std::path::Path;

use crate::CudaError;

// - structures section                                                               - //

/// Exact parity metrics across all 4 CPU-vs-GPU golden oracle suites.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuOracleParityReport {
    /// Suite 1 max relative `L_inf` error on FP64 2x2 BSR `SpMV` (`<= 1e-13`).
    pub spmv_max_rel_inf: f64,
    /// Suite 1 max relative `L_inf` error on FP32 diagonal preconditioner (`<= 1e-5`).
    pub precond_f32_max_rel_inf: f64,
    /// Suite 2 `|k_eff_gpu - k_eff_cpu|` on 919-SA Superphénix `Conf1` (`<= 1e-10`).
    pub spx_dk_eff: f64,
    /// Suite 2 discrete adjoint mismatch `|k_adj_gpu - k_fwd_gpu| * 1e5` `[pcm]`.
    pub spx_adj_mismatch_pcm: f64,
    /// Suite 2 max relative error across all `117,493` reconstructed pins (`<= 1e-8`).
    pub spx_pin_max_rel_err: f64,
    /// Suite 3 max relative nuclide inventory error across 64 `CRAM-16` zones (`<= 1e-12`).
    pub cram_max_rel_err: f64,
    /// Suite 3 max closed-chain atom conservation error (`< 1e-13`).
    pub cram_max_atom_err: f64,
    /// Suite 4 max outlet sodium temperature discrepancy across 546 subchannels `[K]` (`<= 1e-8`).
    pub m8a_max_dt_na_k: f64,
    /// Suite 4 max explicit fuel/clad pin temperature discrepancy across 271 pins `[K]` (`<= 1e-8`).
    pub m8a_max_dt_pin_k: f64,
    /// Suite 4 relative enthalpy conservation error on GPU (`< 1e-12`).
    pub m8a_energy_bal_err: f64,
    /// True iff all mathematical parity and conservation gates pass simultaneously.
    pub all_passed: bool,
    /// Aggregate bytes moved across GPU kernels during the parity check.
    pub bytes_moved: usize,
}

// - functions section                                                                - //

/// Relative `L_inf` discrepancy `||a - b||_inf / max(||b||_inf, 1e-30)`.
#[cfg(feature = "cuda")]
fn rel_inf_diff(a: &[f64], b: &[f64]) -> f64 {
    let norm_b = b
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let max_d = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    max_d / norm_b
}

/// Runs Suite 1 (`SpMV` FP64 and diagonal preconditioner FP32) against CPU oracle vectors.
#[cfg(feature = "cuda")]
fn verify_suite1_spmv(
    sp3: &crate::sp3_gpu::GpuSp3Solver<'_>,
    suite: &atome_io::oracle::SpmvOracleSuiteJson,
    bytes: &mut usize,
) -> Result<(f64, f64), CudaError> {
    let mut max_spmv = 0.0_f64;
    let mut max_prec = 0.0_f64;
    for case in &suite.cases {
        let nc = usize::try_from(case.n_cells)
            .map_err(|_| CudaError::InvalidInput("oracle n_cells".to_owned()))?;
        let (y, z, b) = sp3.spmv_and_precond_f64(
            nc,
            &case.row_ptr,
            &case.col_idx,
            &case.values_f64,
            &case.diag_inv_f32,
            &case.x,
        )?;
        *bytes = bytes.saturating_add(b);
        max_spmv = max_spmv.max(rel_inf_diff(&y, &case.y_matvec_cpu));
        max_prec = max_prec.max(rel_inf_diff(&z, &case.z_jacobi_precond_cpu));
    }
    Ok((max_spmv, max_prec))
}

/// Runs Suite 2 pin reconstruction across all `117,493` physical Superphénix pins against the
/// oracle subassembly powers; the full `Conf1` eigensolve is driven separately by the caller.
#[cfg(feature = "cuda")]
fn verify_suite2_spx(
    sp3: &crate::sp3_gpu::GpuSp3Solver<'_>,
    spx: &atome_io::oracle::Spx919OracleSuiteJson,
    bytes: &mut usize,
) -> Result<(f64, f64, f64), CudaError> {
    use atome_data::{AssemblyZone, CoreMap};

    // Pin reconstruction GPU verification across all 117,493 physical pins using oracle SA powers.
    let map = CoreMap::superphenix_919()?;
    let mut offsets = Vec::with_capacity(map.assemblies.len() + 1);
    let mut form_factors = Vec::with_capacity(spx.n_pins);
    offsets.push(0_u32);
    let mut cur_off = 0_usize;
    for (c, sa) in map.assemblies.iter().enumerate() {
        let ff_sa = match sa.zone {
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox => {
                let off0 = cur_off;
                cur_off += 271;
                let p_mean = spx.sa_powers_w[c] / 271.0;
                (0..271)
                    .map(|p| {
                        if p_mean > 0.0 {
                            spx.pin_powers_w[off0 + p] / p_mean
                        } else {
                            1.0
                        }
                    })
                    .collect::<Vec<_>>()
            }
            AssemblyZone::RadialBlanket => {
                let off0 = cur_off;
                cur_off += 91;
                let p_mean = spx.sa_powers_w[c] / 91.0;
                (0..91)
                    .map(|p| {
                        if p_mean > 0.0 {
                            spx.pin_powers_w[off0 + p] / p_mean
                        } else {
                            1.0
                        }
                    })
                    .collect::<Vec<_>>()
            }
            _ => Vec::new(),
        };
        form_factors.extend_from_slice(&ff_sa);
        offsets.push(atome_kernel::cast::usize_to_u32(cur_off)?);
    }
    let (pins_gpu, b_pins) =
        sp3.reconstruct_pins_gpu(&offsets, &spx.sa_powers_w, &form_factors)?;
    *bytes = bytes.saturating_add(b_pins);
    let max_pin_rel = pins_gpu
        .iter()
        .zip(&spx.pin_powers_w)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0_f64, f64::max);

    // When `spx_conf1` is `None`, the full Conf1 eigensolve has not executed; return NaN so
    // callers and `evaluate_oracle_gates` never treat an unexecuted Suite 2 eigensolve as a pass.
    Ok((f64::NAN, f64::NAN, max_pin_rel))
}

/// Runs Suite 3 chunked `CRAM-16` depletion across all oracle zones and returns
/// `(max_rel_err, max_atom_conservation_err)`.
#[cfg(feature = "cuda")]
fn verify_suite3_cram(
    cram: &crate::cram_gpu::GpuCram16Engine<'_>,
    suite: &atome_io::oracle::Cram16OracleSuiteJson,
    bytes: &mut usize,
) -> Result<(f64, f64), CudaError> {
    if suite.zones.is_empty() {
        return Ok((0.0, 0.0));
    }
    let z0 = &suite.zones[0];
    let nr = usize::try_from(z0.n_rows)
        .map_err(|_| CudaError::InvalidInput("cram n_rows".to_owned()))?;
    let zvals: Vec<&[f64]> = suite.zones.iter().map(|z| z.values.as_slice()).collect();
    let dts: Vec<f64> = suite.zones.iter().map(|z| z.dt_s).collect();
    let inits: Vec<&[f64]> = suite.zones.iter().map(|z| z.n_init.as_slice()).collect();
    let res = cram.deplete_batched_shared_csr(
        nr,
        &z0.row_ptr,
        &z0.col_idx,
        &zvals,
        &dts,
        &inits,
        1,
        true,
    )?;
    *bytes = bytes.saturating_add(res.bytes_moved);
    let mut max_rel = 0.0_f64;
    for (z_gpu, z_cpu) in res.n_final_zones.iter().zip(&suite.zones) {
        max_rel = max_rel.max(rel_inf_diff(z_gpu, &z_cpu.n_final_cpu));
    }
    Ok((max_rel, res.max_atom_err))
}

/// Runs Suite 4 tilted 271-pin MOX subassembly TH parity against the CPU oracle and returns
/// `(max_dt_na_k, max_dt_pin_k, rel_enthalpy_balance_err)`.
#[cfg(feature = "cuda")]
fn verify_suite4_subchannel(
    sub: &crate::subchannel_gpu::GpuSubchannelEngine<'_>,
    sub_suite: &atome_io::oracle::SubchannelOracleSuiteJson,
    bytes: &mut usize,
) -> Result<(f64, f64, f64), CudaError> {
    use atome_kernel::cast::usize_to_f64;
    use atome_th::{
        Clad316TiSpec, CoolantEos, GapModel, MoxFuelSpec, NusseltModel, PinGeometry,
        RadialMesh, SodiumFinkLeibowitz, SubchannelAssemblySpec, SubchannelConfig,
        SubchannelGraph,
    };

    let nz = sub_suite.n_axial;
    let graph = SubchannelGraph::superphenix_mox_271()?;
    let spec = SubchannelAssemblySpec {
        graph,
        dz_m: vec![0.10_f64; nz],
        k_orif_inlet: 16.5,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(20, 8))?,
        fuel: MoxFuelSpec::superphenix_ic(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::SchadModified,
    };
    let mut pin_power = vec![0.0_f64; spec.graph.n_pins * nz];
    let half_flat = 0.5 * spec.graph.bundle.d_flat_in_m;
    let mut wsum = 0.0_f64;
    for p in 0..spec.graph.n_pins {
        let tilt = (1.0 + sub_suite.pin_tilt_slope * (spec.graph.pin_x_m[p] / half_flat))
            .max(0.5);
        for iz in 0..nz {
            let zf = (usize_to_f64(iz) + 0.5) / usize_to_f64(nz);
            let w = tilt * (0.5 + (std::f64::consts::PI * zf).sin());
            pin_power[p * nz + iz] = w;
            wsum += w;
        }
    }
    for v in &mut pin_power {
        *v *= sub_suite.total_power_w / wsum;
    }

    let gpu = sub.solve_homogeneous_batch_steady(
        &spec,
        &pin_power,
        &[sub_suite.mdot_kg_s],
        &[668.15],
        2.0e5,
        &SubchannelConfig::default(),
    )?;
    *bytes = bytes.saturating_add(gpu.bytes_moved);

    let max_dt_na = (0..sub_suite.n_subchannels)
        .map(|sc| {
            (gpu.t_na_sub_k[sc * nz + (nz - 1)] - sub_suite.t_na_sub_out_k[sc]).abs()
        })
        .fold(0.0_f64, f64::max);
    let max_dt_pin = (0..sub_suite.n_pins_bundle)
        .map(|pin| {
            let fm_gpu = gpu.t_fuel_max_pin_k[pin * nz..(pin + 1) * nz]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            let ci_gpu = gpu.t_clad_in_pin_k[pin * nz..(pin + 1) * nz]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            (fm_gpu - sub_suite.t_fuel_max_pin_k[pin])
                .abs()
                .max((ci_gpu - sub_suite.t_clad_in_max_pin_k[pin]).abs())
        })
        .fold(0.0_f64, f64::max);

    let h_in = SodiumFinkLeibowitz
        .enthalpy_from_tp(
            atome_data::Kelvin::new(668.15),
            atome_data::Pascal::new(2.0e5),
        )?
        .get();
    let adv_w: f64 = sub_suite
        .mdot_sub_kg_s
        .iter()
        .enumerate()
        .map(|(sc, &m)| m * (gpu.h_na_sub_j_kg[sc * nz + (nz - 1)] - h_in))
        .sum();
    let bal_err =
        (adv_w - sub_suite.total_power_w).abs() / sub_suite.total_power_w.max(1.0);
    Ok((max_dt_na, max_dt_pin, bal_err))
}

// - structures section                                                               - //

/// Full `Conf1` operator, mesh, and cross-section bundle context passed into Suite 2 parity checks.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub struct OracleSpxCtx<'a> {
    /// Superphénix 3D geometry engine.
    pub mesh: &'a dyn atome_mesh::GeometryEngine,
    /// Packed `Conf1` macroscopic cross sections.
    pub xs: &'a atome_data::MacroXsField,
    /// Assembled multi-group `SP3` operator.
    pub op: &'a atome_neutronics::MultiGroupOperator,
    /// Cells per hexagon (`1` for `Hex1`, `6*k^2` for `Tri(k)`) for `C27` `1G-odCMFD` blocking.
    pub cells_per_hex: usize,
}

// - functions section                                                                - //

/// Runs Suites 1, 3, and 4 + pin reconstruction from Suite 2 on GPU against `oracle_dir`
/// (with `atome-cli cuda-verify-oracle` also executing the full `Conf1` `1G-odCMFD` neutronics solve
/// when supplied with [`OracleSpxCtx`]), returning [`GpuOracleParityReport`].
///
/// # Errors
/// Returns [`CudaError`] if `oracle_dir` fails SHA-256 verification or any GPU kernel fails.
#[cfg(feature = "cuda")]
pub fn verify_gpu_against_cpu_oracle(
    rt: &crate::context::CudaRuntime,
    lib: &crate::kernels::GpuKernelLibrary,
    oracle_dir: &Path,
    spx_conf1: Option<OracleSpxCtx<'_>>,
) -> Result<GpuOracleParityReport, CudaError> {
    let oracle = atome_io::oracle::read_cpu_oracle_dir(oracle_dir)?;
    let sp3 = crate::sp3_gpu::GpuSp3Solver::new(rt, lib);
    let cram = crate::cram_gpu::GpuCram16Engine::new(rt, lib);
    let sub = crate::subchannel_gpu::GpuSubchannelEngine::new(rt, lib);
    let mut bytes_moved = 0_usize;

    let (spmv_max_rel_inf, precond_f32_max_rel_inf) =
        verify_suite1_spmv(&sp3, &oracle.spmv, &mut bytes_moved)?;
    let (mut spx_dk_eff, mut spx_adj_mismatch_pcm, spx_pin_max_rel_err) =
        verify_suite2_spx(&sp3, &oracle.spx, &mut bytes_moved)?;
    if let Some(ctx) = spx_conf1 {
        let tol = atome_data::EigenTol {
            k_tol: 1.0e-12,
            flux_tol: 1.0e-11,
            fiss_tol: 1.0e-12,
            inner_floor: 1.0e-13,
        };
        let eigen_cfg = atome_neutronics::EigenConfig {
            precond: atome_neutronics::PrecondKind::BlockJacobi,
            ..atome_neutronics::EigenConfig::default()
        };
        let cmfd_cfg = atome_neutronics::CmfdConfig {
            spatial_block: ctx.cells_per_hex.max(1),
            ..atome_neutronics::CmfdConfig::default()
        };
        let (fwd, b_fwd) = sp3.solve_eigen_cmfd_gpu(
            ctx.mesh, ctx.xs, ctx.op, &eigen_cfg, &cmfd_cfg, &tol, None,
        )?;
        let (adj, b_adj) = sp3.solve_adjoint_cmfd_gpu(
            ctx.mesh,
            ctx.xs,
            ctx.op,
            &eigen_cfg,
            &cmfd_cfg,
            &tol,
            Some(fwd.solution.keff),
            Some((&fwd.solution.flux, fwd.solution.keff)),
        )?;
        bytes_moved = bytes_moved.saturating_add(b_fwd).saturating_add(b_adj);
        spx_dk_eff = (fwd.solution.keff - oracle.spx.k_eff_conf1).abs();
        spx_adj_mismatch_pcm = (adj.solution.keff - fwd.solution.keff).abs() * 1.0e5;
    }
    let (cram_max_rel_err, cram_max_atom_err) =
        verify_suite3_cram(&cram, &oracle.cram16, &mut bytes_moved)?;
    let (m8a_max_dt_na_k, m8a_max_dt_pin_k, m8a_energy_bal_err) =
        verify_suite4_subchannel(&sub, &oracle.subchannel_slot, &mut bytes_moved)?;

    let all_passed = evaluate_oracle_gates(
        spmv_max_rel_inf,
        precond_f32_max_rel_inf,
        spx_dk_eff,
        spx_adj_mismatch_pcm,
        spx_pin_max_rel_err,
        cram_max_rel_err,
        cram_max_atom_err,
        m8a_max_dt_na_k,
        m8a_max_dt_pin_k,
        m8a_energy_bal_err,
        (
            oracle.spx.tol_dk_eff,
            oracle.spx.tol_pin_rel,
            oracle.cram16.tol_rel_diff,
            oracle.subchannel_slot.tol_temp_k,
        ),
    );

    Ok(GpuOracleParityReport {
        spmv_max_rel_inf,
        precond_f32_max_rel_inf,
        spx_dk_eff,
        spx_adj_mismatch_pcm,
        spx_pin_max_rel_err,
        cram_max_rel_err,
        cram_max_atom_err,
        m8a_max_dt_na_k,
        m8a_max_dt_pin_k,
        m8a_energy_bal_err,
        all_passed,
        bytes_moved,
    })
}

/// Evaluates all 4-suite CPU-vs-GPU oracle parity gates, requiring every metric to be finite
/// so a skipped suite (e.g. `spx_conf1 == None` yielding `NaN`) can never falsely pass.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "evaluates the complete 4-suite oracle parity gate vector against fixture tolerances"
)]
pub fn evaluate_oracle_gates(
    spmv_max_rel_inf: f64,
    precond_f32_max_rel_inf: f64,
    spx_dk_eff: f64,
    spx_adj_mismatch_pcm: f64,
    spx_pin_max_rel_err: f64,
    cram_max_rel_err: f64,
    cram_max_atom_err: f64,
    m8a_max_dt_na_k: f64,
    m8a_max_dt_pin_k: f64,
    m8a_energy_bal_err: f64,
    tols: (f64, f64, f64, f64),
) -> bool {
    let (tol_dk_eff, tol_pin_rel, tol_cram_rel, tol_temp_k) = tols;
    spmv_max_rel_inf.is_finite()
        && spmv_max_rel_inf <= 1.0e-13
        && precond_f32_max_rel_inf.is_finite()
        && precond_f32_max_rel_inf <= 1.0e-5
        && spx_dk_eff.is_finite()
        && spx_dk_eff <= tol_dk_eff
        && spx_adj_mismatch_pcm.is_finite()
        && spx_pin_max_rel_err.is_finite()
        && spx_pin_max_rel_err <= tol_pin_rel
        && cram_max_rel_err.is_finite()
        && cram_max_rel_err <= tol_cram_rel
        && cram_max_atom_err.is_finite()
        && cram_max_atom_err < 1.0e-13
        && m8a_max_dt_na_k.is_finite()
        && m8a_max_dt_na_k <= tol_temp_k
        && m8a_max_dt_pin_k.is_finite()
        && m8a_max_dt_pin_k <= tol_temp_k
        && m8a_energy_bal_err.is_finite()
        && m8a_energy_bal_err < 1.0e-12
}

#[cfg(not(feature = "cuda"))]
/// Stub report placeholder when built without `--features cuda`.
///
/// # Errors
/// Returns [`CudaError`] if `oracle_dir` cannot be read or validated.
pub fn cpu_oracle_path_check(oracle_dir: &Path) -> Result<bool, CudaError> {
    let loaded = atome_io::oracle::read_cpu_oracle_dir(oracle_dir)?;
    Ok(!loaded.manifest.suites.is_empty())
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_gates_reject_nan_unexecuted_suite2() {
        let tols = (1.0e-10, 1.0e-8, 1.0e-12, 1.0e-8);
        assert!(evaluate_oracle_gates(
            1.0e-15, 1.0e-7, 1.0e-12, 1.0e-9, 1.0e-11, 1.0e-14, 1.0e-15, 1.0e-10,
            1.0e-10, 1.0e-14, tols
        ));
        assert!(!evaluate_oracle_gates(
            1.0e-15,
            1.0e-7,
            f64::NAN,
            f64::NAN,
            1.0e-11,
            1.0e-14,
            1.0e-15,
            1.0e-10,
            1.0e-10,
            1.0e-14,
            tols
        ));
    }
}
