// SPDX-License-Identifier: MIT

//! GPU Tier 2b full-core wire-wrapped subchannel enthalpy + explicit radial pin `TDMA` driver
//! (`1` CUDA thread-block per subassembly over shared memory; `1` thread per fuel/blanket pin).

use crate::CudaError;
use atome_kernel::subchannel::{
    pin_shell_soa_len, subchannel_soa_len, validate_pin_subchannel_map_i32,
    validate_subchannel_csr_symmetric_i32,
};
use atome_th::{ClosureScales, SubchannelAssemblySpec, SubchannelConfig};
#[cfg(feature = "cuda")]
use atome_th::{NusseltModel, SubchannelAssemblySolution};

// - types section                                                                    - //

/// Device fluid-march output buffers `(h_sub, t_sub, h_conv)`.
#[cfg(feature = "cuda")]
type FluidBatchSlices = (
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
);

/// Device pin-`TDMA` output buffers `(t_fuel_avg, t_fuel_max, t_clad_in, t_clad_out)`.
#[cfg(feature = "cuda")]
type PinTdmaSlices = (
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
);

// - functions section                                                                - //

/// Encodes [`NusseltModel`] into the kernel's `(mode_tag, constant_h)` pair (`[W/(m^2 K)]`).
#[cfg(feature = "cuda")]
fn gpu_nusselt_mode(nusselt: NusseltModel) -> Result<(i32, f64), CudaError> {
    match nusselt {
        NusseltModel::SchadModified => Ok((0_i32, 0.0_f64)),
        NusseltModel::ConstantH(h) => Ok((1_i32, h)),
        other => Err(CudaError::InvalidInput(format!(
            "GPU Tier 2b subchannel kernel supports SchadModified or ConstantH, got {other:?}"
        ))),
    }
}

/// Uploads `host` to a new device buffer, wrapping CUDA errors with `tag`.
#[cfg(feature = "cuda")]
fn htod_slice<T: cudarc::driver::DeviceRepr>(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    host: &[T],
    tag: &str,
) -> Result<cudarc::driver::CudaSlice<T>, CudaError> {
    stream
        .clone_htod(host)
        .map_err(|e| CudaError::Device(format!("sub htod {tag}: {e:?}")))
}

/// Transposes host `[sa][item][iz]` layout into coalesced device `[sa][iz][item]` layout.
#[must_use]
pub fn transpose_sa_item_axial_to_device(
    n_sa: usize,
    n_items: usize,
    n_axial: usize,
    src: &[f64],
) -> Vec<f64> {
    let mut dst = vec![0.0_f64; src.len()];
    let stride = n_items * n_axial;
    let transpose_chunk = |sa_start: usize, dst_chunk: &mut [f64]| {
        let count = dst_chunk.len() / stride.max(1);
        for loc in 0..count {
            let base = (sa_start + loc) * stride;
            let dst_base = loc * stride;
            for item in 0..n_items {
                let src_row = base + item * n_axial;
                for iz in 0..n_axial {
                    dst_chunk[dst_base + iz * n_items + item] = src[src_row + iz];
                }
            }
        }
    };
    let threads =
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    if n_sa >= 16 && threads >= 2 && stride > 0 {
        let chunk_sa = n_sa.div_ceil(threads);
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in dst.chunks_mut(chunk_sa * stride).enumerate() {
                let sa_start = ci * chunk_sa;
                scope.spawn(move || transpose_chunk(sa_start, dst_chunk));
            }
        });
    } else {
        transpose_chunk(0, &mut dst);
    }
    dst
}

/// Transposes coalesced device `[sa][iz][item]` layout back into host `[sa][item][iz]` layout.
#[must_use]
pub fn transpose_sa_device_to_item_axial(
    n_sa: usize,
    n_items: usize,
    n_axial: usize,
    src: &[f64],
) -> Vec<f64> {
    let mut dst = vec![0.0_f64; src.len()];
    let stride = n_items * n_axial;
    let transpose_chunk = |sa_start: usize, dst_chunk: &mut [f64]| {
        let count = dst_chunk.len() / stride.max(1);
        for loc in 0..count {
            let base = (sa_start + loc) * stride;
            let dst_base = loc * stride;
            for iz in 0..n_axial {
                let src_row = base + iz * n_items;
                for item in 0..n_items {
                    dst_chunk[dst_base + item * n_axial + iz] = src[src_row + item];
                }
            }
        }
    };
    let threads =
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    if n_sa >= 16 && threads >= 2 && stride > 0 {
        let chunk_sa = n_sa.div_ceil(threads);
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in dst.chunks_mut(chunk_sa * stride).enumerate() {
                let sa_start = ci * chunk_sa;
                scope.spawn(move || transpose_chunk(sa_start, dst_chunk));
            }
        });
    } else {
        transpose_chunk(0, &mut dst);
    }
    dst
}

/// Dynamic shared-memory byte budget required by `subchannel_axial_march*_block_f64` for `n_sub`
/// subchannels (`6` `f64` arrays staged in dynamic shared memory).
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if `n_sub` exceeds [`MAX_SHMEM_SUBCHANNELS`] or overflows `u32`.
pub fn subchannel_dynamic_shmem_bytes(n_sub: usize) -> Result<u32, CudaError> {
    if n_sub == 0 || n_sub > MAX_SHMEM_SUBCHANNELS {
        return Err(CudaError::InvalidInput(format!(
            "subchannel dynamic shmem requires 1..={MAX_SHMEM_SUBCHANNELS} subchannels, got {n_sub}"
        )));
    }
    let bytes = n_sub
        .checked_mul(6 * std::mem::size_of::<f64>())
        .ok_or_else(|| {
            CudaError::InvalidInput("subchannel dynamic shmem overflow".to_owned())
        })?;
    u32::try_from(bytes).map_err(|_| {
        CudaError::InvalidInput("subchannel dynamic shmem exceeds u32".to_owned())
    })
}

/// Estimates full-core Tier 2b GPU subchannel + pin shell `SoA` VRAM footprint `[bytes]` using
/// Creusot-proved (`C29`) overflow-free index bounds.
///
/// Accounts for `n_mox_sa * (546 subchannels, 271 pins)` + `n_rb_sa * (186 subchannels, 91 pins)`
/// across `n_axial` planes and `n_radial` radial shells (subchannel fields `h, T` + pin summary
/// `T_favg, T_fmax, T_ci, T_co, q_pin`).
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if any array product overflows `usize`.
pub fn estimate_tier2b_th_vram_bytes(
    n_mox_sa: usize,
    n_rb_sa: usize,
    n_axial: usize,
    n_radial: usize,
) -> Result<usize, CudaError> {
    let mox_sub = subchannel_soa_len(n_mox_sa.max(1), 546, n_axial)
        .map(|v| if n_mox_sa == 0 { 0 } else { v })
        .ok_or_else(|| {
            CudaError::InvalidInput("MOX subchannel SoA overflow".to_owned())
        })?;
    let rb_sub = subchannel_soa_len(n_rb_sa.max(1), 186, n_axial)
        .map(|v| if n_rb_sa == 0 { 0 } else { v })
        .ok_or_else(|| {
            CudaError::InvalidInput("RB subchannel SoA overflow".to_owned())
        })?;
    let mox_pins = pin_shell_soa_len(n_mox_sa.max(1), 271, n_axial, 1)
        .map(|v| if n_mox_sa == 0 { 0 } else { v })
        .ok_or_else(|| CudaError::InvalidInput("MOX pin SoA overflow".to_owned()))?;
    let rb_pins = pin_shell_soa_len(n_rb_sa.max(1), 91, n_axial, 1)
        .map(|v| if n_rb_sa == 0 { 0 } else { v })
        .ok_or_else(|| CudaError::InvalidInput("RB pin SoA overflow".to_owned()))?;
    if n_radial == 0 || n_radial > 64 {
        return Err(CudaError::InvalidInput(format!(
            "Tier 2b n_radial={n_radial} must be in 1..=64"
        )));
    }
    let total_sub_nodes = mox_sub.saturating_add(rb_sub);
    let total_pin_nodes = mox_pins.saturating_add(rb_pins);
    // Fluid holds h, T, plus tiny per-SA mdot_sub; pin solver stores q, T_favg, T_fmax, T_ci, T_co
    // plus thread-local TDMA scratch (3 arrays of 32 f64 for nr <= 32, or 64 f64 for nr <= 64,
    // bounded by active concurrent GPU threads across SMs, conservatively 32,768 threads).
    let fluid_bytes = total_sub_nodes.saturating_mul(2 * 8);
    let pin_bytes = total_pin_nodes.saturating_mul(5 * 8);
    let local_slots = if n_radial <= 32 { 32_usize } else { 64_usize };
    let tdma_local_bytes = 32_768_usize.saturating_mul(3 * local_slots * 8);
    Ok(fluid_bytes
        .saturating_add(pin_bytes)
        .saturating_add(tdma_local_bytes))
}

// - constants section                                                                - //

/// Subchannels per assembly the axial-march kernel stages in shared memory
/// (`ATOME_MAX_SUB_SHMEM` in `subchannel_th.cu`).
pub const MAX_SHMEM_SUBCHANNELS: usize = 600;
/// Maximum radial pin shells supported by `subchannel_th.cu` (`ATOME_MAX_NR`).
pub const MAX_RADIAL_SHELLS: usize = 64;

// - functions section                                                                - //

/// Validates subchannel CSR topology (`C29`) and radial pin shell bounds (`2 <= nr <= 64`,
/// `1 <= nf < nr`) on the host before any GPU subchannel or pin `TDMA` launch.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if any `C29` CSR check fails, edge/weight arrays differ
/// in length, `n_sub > MAX_SHMEM_SUBCHANNELS`, or pin radial shell bounds exceed `subchannel_th.cu`.
pub fn validate_subchannel_gpu_spec(
    spec: &SubchannelAssemblySpec,
    cfg: &SubchannelConfig,
) -> Result<(), CudaError> {
    let g = &spec.graph;
    if g.n_sub == 0 || g.n_sub > MAX_SHMEM_SUBCHANNELS {
        return Err(CudaError::InvalidInput(format!(
            "subchannel GPU kernels support 1..={MAX_SHMEM_SUBCHANNELS} subchannels per assembly, got {}",
            g.n_sub
        )));
    }
    if g.n_pins == 0 || spec.dz_m.is_empty() || g.d_h_m.is_empty() {
        return Err(CudaError::InvalidInput(
            "subchannel GPU spec requires non-empty pins, axial mesh, and hydraulic diameters"
                .to_owned(),
        ));
    }
    if i32::try_from(g.n_pins).is_err() || i32::try_from(g.n_sub).is_err() {
        return Err(CudaError::InvalidInput(
            "subchannel GPU spec n_sub or n_pins exceeds i32::MAX".to_owned(),
        ));
    }
    if !validate_subchannel_csr_symmetric_i32(g.n_sub, &g.adj_row_ptr, &g.adj_col_idx) {
        return Err(CudaError::InvalidInput(
            "subchannel GPU adjacency CSR failed C29 symmetric validation".to_owned(),
        ));
    }
    let n_adj = g.adj_col_idx.len();
    if g.adj_gap_width_m.len() != n_adj
        || g.adj_centroid_dist_m.len() != n_adj
        || g.adj_swirl_dir.len() != n_adj
    {
        return Err(CudaError::InvalidInput(
            "subchannel GPU adjacency attribute length mismatch".to_owned(),
        ));
    }
    if !validate_pin_subchannel_map_i32(
        g.n_sub,
        g.n_pins,
        &g.sub_pin_row_ptr,
        &g.sub_pin_col_idx,
    ) || g.sub_pin_weight.len() != g.sub_pin_col_idx.len()
    {
        return Err(CudaError::InvalidInput(
            "subchannel GPU sub_pin CSR map failed C29 validation".to_owned(),
        ));
    }
    if !validate_pin_subchannel_map_i32(
        g.n_pins,
        g.n_sub,
        &g.pin_sub_row_ptr,
        &g.pin_sub_col_idx,
    ) || g.pin_sub_weight.len() != g.pin_sub_col_idx.len()
    {
        return Err(CudaError::InvalidInput(
            "subchannel GPU pin_sub CSR map failed C29 validation".to_owned(),
        ));
    }
    if cfg.solve_all_pins {
        let nr = spec.pin_mesh.geom.n_radial();
        let nf = spec.pin_mesh.geom.n_fuel;
        if nr <= 1 || nr > MAX_RADIAL_SHELLS || nf == 0 || nf >= nr {
            return Err(CudaError::InvalidInput(format!(
                "subchannel GPU pin TDMA requires 1 < nr <= {MAX_RADIAL_SHELLS} and 1 <= nf < nr, got nr={nr}, nf={nf}"
            )));
        }
        if spec.pin_mesh.area.len() != nr
            || spec.pin_mesh.dr.len() != nr
            || spec.pin_mesh.r_hi.len() != nr
        {
            return Err(CudaError::InvalidInput(format!(
                "subchannel GPU pin_mesh radial arrays must have length {nr}"
            )));
        }
    }
    Ok(())
}

/// `n_sub` as the kernels' `int`, refused above [`MAX_SHMEM_SUBCHANNELS`]: the axial-march kernel
/// returns without writing anything for larger assemblies, which would leave stale outputs.
#[cfg(feature = "cuda")]
fn shmem_subchannels(n_sub: usize) -> Result<i32, CudaError> {
    if n_sub == 0 || n_sub > MAX_SHMEM_SUBCHANNELS {
        return Err(CudaError::InvalidInput(format!(
            "subchannel GPU kernels support 1..={MAX_SHMEM_SUBCHANNELS} subchannels per assembly, got {n_sub}"
        )));
    }
    atome_kernel::launch::i32_count(n_sub)
        .ok_or_else(|| CudaError::InvalidInput("n_sub exceeds a kernel int".to_owned()))
}

// - structures section                                                               - //

/// Device-reduced per-`(sa, iz)` summary output for M8c Regime A coupled Tier 2b TH feedback.
/// Eliminates GB-scale `PCIe` downloads and sequential CPU subchannel/pin reduction loops.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSubchannelBatchSummaryOut {
    /// Assembly count solved in this batch.
    pub n_sa: usize,
    /// Axial layer count per assembly.
    pub n_axial: usize,
    /// Area-weighted sodium mean temperature `[K]` in `[sa * n_axial + iz]`.
    pub t_na_avg_k: Vec<f64>,
    /// Peak subchannel sodium temperature `[K]` in `[sa * n_axial + iz]`.
    pub t_na_max_k: Vec<f64>,
    /// Pin-averaged mean fuel temperature `[K]` in `[sa * n_axial + iz]`.
    pub t_fuel_avg_k: Vec<f64>,
    /// Peak pin centerline fuel temperature `[K]` in `[sa * n_axial + iz]`.
    pub t_fuel_max_k: Vec<f64>,
    /// Peak pin inner cladding temperature `[K]` in `[sa * n_axial + iz]`.
    pub t_clad_in_max_k: Vec<f64>,
    /// Bytes moved on GPU during the batch solve + device reduction.
    pub bytes_moved: usize,
}

/// Batched homogeneous-bundle GPU solve output for M8a parity & M8b full-core Tier 2b TH.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSubchannelBatchOut {
    /// Assembly count solved in this batch.
    pub n_sa: usize,
    /// Sodium enthalpy `[J/kg]` in `[sa * n_sub * n_axial + sc * n_axial + iz]`.
    pub h_na_sub_j_kg: Vec<f64>,
    /// Sodium temperature `[K]` in `[sa * n_sub * n_axial + sc * n_axial + iz]`.
    pub t_na_sub_k: Vec<f64>,
    /// Volume-averaged pin fuel temperature `[K]` in `[sa * n_pins * n_axial + pin * n_axial + iz]`.
    pub t_fuel_avg_pin_k: Vec<f64>,
    /// Centerline peak pin fuel temperature `[K]`.
    pub t_fuel_max_pin_k: Vec<f64>,
    /// Pin inner cladding temperature `[K]`.
    pub t_clad_in_pin_k: Vec<f64>,
    /// Pin outer cladding temperature `[K]`.
    pub t_clad_out_pin_k: Vec<f64>,
    /// Bytes moved on GPU during the batch solve.
    pub bytes_moved: usize,
}

/// Live `cudarc` Tier 2b subchannel + pin `TDMA` engine (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuSubchannelEngine<'a> {
    rt: &'a crate::context::CudaRuntime,
    lib: &'a crate::kernels::GpuKernelLibrary,
}

/// Precomputed per-batch host inputs shared by the fluid march and pin `TDMA` kernels.
#[cfg(feature = "cuda")]
struct BatchHostInputs {
    /// Gap-width-to-centroid-distance ratios `[dimensionless]` per adjacency edge.
    adj_gap_over_dist: Vec<f64>,
    /// Per-subchannel mass flow rates `[kg/s]` flattened as `[sa * n_sub + sc]`.
    mdot_sub_flat: Vec<f64>,
    /// Five Cheng-Todreas mixing/swirl scalars per assembly `[sa * 5 + k]`.
    mix_params_flat: Vec<f64>,
    /// Assembly inlet sodium temperatures `[K]`.
    t_in_vec: Vec<f64>,
    /// Nominal fuel-clad radial gap thickness `[m]` from the `RossStoute` model.
    delta_gap_m: f64,
}

// - functions section                                                                - //

/// Evaluates inlet sodium properties, subchannel flow split, and Cheng-Todreas wire-wrap mixing
/// parameters on the host for each assembly in the homogeneous batch.
#[cfg(feature = "cuda")]
fn prepare_subchannel_batch_inputs(
    spec: &SubchannelAssemblySpec,
    mdot_sa: &[f64],
    t_in_sa_k: &[f64],
    p_out_pa: f64,
) -> Result<BatchHostInputs, CudaError> {
    use atome_data::{Kelvin, Pascal};
    use atome_kernel::subchannel::ct_wire_mixing_f64;
    use atome_th::{CoolantEos, SodiumFinkLeibowitz, compute_subchannel_flow_split};

    let n_sa = mdot_sa.len();
    let g = &spec.graph;
    let adj_gap_over_dist: Vec<f64> = g
        .adj_gap_width_m
        .iter()
        .zip(&g.adj_centroid_dist_m)
        .map(|(&gw, &d)| gw / d)
        .collect();
    let eos = SodiumFinkLeibowitz;
    let mut mdot_sub_flat = vec![0.0_f64; n_sa * g.n_sub];
    let mut mix_params_flat = vec![0.0_f64; n_sa * 5];
    let p_ref = Pascal::new(p_out_pa);

    let fill_chunk = |sa_start: usize,
                      mdot_chunk: &mut [f64],
                      mix_chunk: &mut [f64]|
     -> Result<(), CudaError> {
        let count = mix_chunk.len() / 5;
        let mut last_inlet: Option<(u64, f64, f64)> = None;
        for loc in 0..count {
            let sa = sa_start + loc;
            let m_sa = mdot_sa[sa];
            let t_bits = t_in_sa_k[sa].to_bits();
            let (rho_in, mu_in) = match last_inlet {
                Some((prev_bits, r, m)) if prev_bits == t_bits => (r, m),
                _ => {
                    let tk = Kelvin::new(t_in_sa_k[sa]);
                    let r = eos.density(tk, p_ref)?;
                    let m = eos.viscosity(tk, p_ref)?;
                    last_inlet = Some((t_bits, r, m));
                    (r, m)
                }
            };
            let (x_split, m_sub) = compute_subchannel_flow_split(g, m_sa, rho_in, mu_in)?;
            let u_b = m_sa / (rho_in * g.bundle.a_flow_m2);
            let re_b = rho_in * u_b * g.bundle.d_h_m / mu_in;
            let (eps1, c1l, kap) = ct_wire_mixing_f64(
                re_b,
                g.bundle.p_over_d,
                g.bundle.hw_over_d,
                g.bundle.d_wire_m / g.bundle.d_pin_m,
                g.pin_wall_dist_m / g.bundle.d_pin_m,
            )?;
            let mo = loc * g.n_sub;
            mdot_chunk[mo..mo + g.n_sub].copy_from_slice(&m_sub);
            let xo = loc * 5;
            mix_chunk[xo..xo + 5].copy_from_slice(&[
                eps1,
                c1l,
                kap,
                u_b * x_split[0],
                u_b * x_split[1],
            ]);
        }
        Ok(())
    };
    let threads =
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    if n_sa >= 64 && threads >= 2 {
        let chunk_sa = n_sa.div_ceil(threads);
        let results: Vec<Result<(), CudaError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = mdot_sub_flat
                .chunks_mut(chunk_sa * g.n_sub)
                .zip(mix_params_flat.chunks_mut(chunk_sa * 5))
                .enumerate()
                .map(|(ci, (mc, xc))| {
                    let sa_start = ci * chunk_sa;
                    scope.spawn(move || fill_chunk(sa_start, mc, xc))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(CudaError::Device(
                            "subchannel prep thread panicked".to_owned(),
                        ))
                    })
                })
                .collect()
        });
        results.into_iter().collect::<Result<(), CudaError>>()?;
    } else {
        fill_chunk(0, &mut mdot_sub_flat, &mut mix_params_flat)?;
    }

    let delta_gap_m = match spec.gap {
        atome_th::GapModel::RossStoute(rp) => rp.delta_gap_m,
        atome_th::GapModel::Constant(_) => {
            return Err(CudaError::InvalidInput(
                "GPU Tier 2b pin TDMA expects RossStoute gap model".to_owned(),
            ));
        }
    };

    Ok(BatchHostInputs {
        adj_gap_over_dist,
        mdot_sub_flat,
        mix_params_flat,
        t_in_vec: t_in_sa_k.to_vec(),
        delta_gap_m,
    })
}

/// Borrowed batch inputs for [`GpuSubchannelEngine::solve_homogeneous_batch_impl`].
#[cfg(feature = "cuda")]
struct SubchannelBatchRequest<'a> {
    spec: &'a SubchannelAssemblySpec,
    pin_power_flat_w: &'a [f64],
    mdot_sa: &'a [f64],
    t_in_sa_k: &'a [f64],
    p_out_pa: f64,
    cfg: &'a SubchannelConfig,
    scaled: Option<(&'a [ClosureScales], bool)>,
}

#[cfg(feature = "cuda")]
impl<'a> GpuSubchannelEngine<'a> {
    // constructors
    /// Creates a GPU wire-wrapped subchannel & explicit pin `TDMA` engine.
    #[must_use]
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
    ) -> Self {
        Self { rt, lib }
    }

    // functions
    /// Executes 1 block/SA wire-wrapped subchannel enthalpy + mixing + swirl and 1 thread/pin
    /// radial `TDMA` across `n_sa` same-bundle assemblies on GPU.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on geometry mismatch or CUDA launch errors.
    pub fn solve_homogeneous_batch_steady(
        &self,
        spec: &SubchannelAssemblySpec,
        pin_power_flat_w: &[f64],
        mdot_sa: &[f64],
        t_in_sa_k: &[f64],
        p_out_pa: f64,
        cfg: &SubchannelConfig,
    ) -> Result<GpuSubchannelBatchOut, CudaError> {
        self.solve_homogeneous_batch_impl(&SubchannelBatchRequest {
            spec,
            pin_power_flat_w,
            mdot_sa,
            t_in_sa_k,
            p_out_pa,
            cfg,
            scaled: None,
        })
    }

    /// Executes scaled wire-wrapped subchannel enthalpy + pin `TDMA` with per-SA UQ closure
    /// multipliers (`h_conv`, `k_fuel`, `h_gap`) and optional frozen `k_fuel` above `3100 K`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length/scale validation failure or CUDA launch error.
    #[allow(
        clippy::too_many_arguments,
        reason = "public batched GPU subchannel UQ API launches fluid march and pin TDMA kernels"
    )]
    pub fn solve_homogeneous_batch_steady_scaled(
        &self,
        spec: &SubchannelAssemblySpec,
        pin_power_flat_w: &[f64],
        mdot_sa: &[f64],
        t_in_sa_k: &[f64],
        p_out_pa: f64,
        cfg: &SubchannelConfig,
        closures_sa: &[ClosureScales],
        hold_above_3100: bool,
    ) -> Result<GpuSubchannelBatchOut, CudaError> {
        self.solve_homogeneous_batch_impl(&SubchannelBatchRequest {
            spec,
            pin_power_flat_w,
            mdot_sa,
            t_in_sa_k,
            p_out_pa,
            cfg,
            scaled: Some((closures_sa, hold_above_3100)),
        })
    }

    /// Executes scaled wire-wrapped subchannel enthalpy + pin `TDMA` and reduces per-`(sa, iz)`
    /// feedback summaries directly on GPU (`subchannel_reduce_sa_feedback_f64`), avoiding GB-scale
    /// subchannel/pin `DtoH` transfers during Regime A Picard coupling.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on validation failure or CUDA launch error.
    #[allow(
        clippy::too_many_arguments,
        reason = "batched GPU subchannel solver launches fluid march, pin TDMA, and device feedback reduction"
    )]
    pub fn solve_homogeneous_batch_steady_scaled_summary(
        &self,
        spec: &SubchannelAssemblySpec,
        pin_power_flat_w: &[f64],
        mdot_sa: &[f64],
        t_in_sa_k: &[f64],
        p_out_pa: f64,
        cfg: &SubchannelConfig,
        closures_sa: &[ClosureScales],
        hold_above_3100: bool,
    ) -> Result<GpuSubchannelBatchSummaryOut, CudaError> {
        let n_sa = mdot_sa.len();
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        if n_sa == 0
            || t_in_sa_k.len() != n_sa
            || pin_power_flat_w.len() != n_sa * g.n_pins * nz
        {
            return Err(CudaError::InvalidInput(
                "GpuSubchannelEngine batch slice lengths mismatch".to_owned(),
            ));
        }
        let pwr_dev =
            transpose_sa_item_axial_to_device(n_sa, g.n_pins, nz, pin_power_flat_w);
        self.solve_homogeneous_batch_steady_scaled_summary_dev_layout(
            spec,
            &pwr_dev,
            mdot_sa,
            t_in_sa_k,
            p_out_pa,
            cfg,
            closures_sa,
            hold_above_3100,
        )
    }

    /// Executes scaled wire-wrapped subchannel enthalpy + pin `TDMA` and device feedback
    /// reduction with `pin_power_dev_w` already in coalesced `[sa][iz][pin]` device layout,
    /// avoiding a host transpose copy.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on validation failure or CUDA launch error.
    #[allow(
        clippy::too_many_arguments,
        reason = "batched GPU subchannel solver launches fluid march, pin TDMA, and device feedback reduction"
    )]
    pub fn solve_homogeneous_batch_steady_scaled_summary_dev_layout(
        &self,
        spec: &SubchannelAssemblySpec,
        pin_power_dev_w: &[f64],
        mdot_sa: &[f64],
        t_in_sa_k: &[f64],
        p_out_pa: f64,
        cfg: &SubchannelConfig,
        closures_sa: &[ClosureScales],
        hold_above_3100: bool,
    ) -> Result<GpuSubchannelBatchSummaryOut, CudaError> {
        let n_sa = mdot_sa.len();
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        if n_sa == 0
            || t_in_sa_k.len() != n_sa
            || pin_power_dev_w.len() != n_sa * g.n_pins * nz
        {
            return Err(CudaError::InvalidInput(
                "GpuSubchannelEngine batch slice lengths mismatch".to_owned(),
            ));
        }
        validate_subchannel_gpu_spec(spec, cfg)?;
        validate_sa_closures(closures_sa, n_sa)?;
        let hc: Vec<f64> = closures_sa.iter().map(|c| c.h_conv).collect();
        let kf: Vec<f64> = closures_sa.iter().map(|c| c.k_fuel).collect();
        let hg: Vec<f64> = closures_sa.iter().map(|c| c.h_gap).collect();
        let prep = prepare_subchannel_batch_inputs(spec, mdot_sa, t_in_sa_k, p_out_pa)?;
        let stream = self.rt.context().default_stream();
        let d_dz = htod_slice(&stream, &spec.dz_m, "dz")?;
        let d_pwr = htod_slice(&stream, pin_power_dev_w, "pwr")?;
        let (d_h_sub, d_t_sub, d_hconv) = self.launch_fluid_batch(
            &stream,
            (spec, cfg),
            &prep,
            (&d_dz, &d_pwr),
            Some(hc.as_slice()),
        )?;
        drop(d_h_sub);
        let (d_favg, d_fmax, d_ci, d_co) = self.launch_pin_tdma_batch(
            &stream,
            (spec, cfg),
            (n_sa, prep.delta_gap_m),
            (&d_dz, &d_pwr, &d_t_sub, &d_hconv),
            Some((kf.as_slice(), hg.as_slice(), hold_above_3100)),
        )?;
        drop((d_co, d_pwr, d_hconv));
        let d_sub_area = htod_slice(&stream, &g.area_m2, "sub_area")?;
        let sa_nz = atome_kernel::launch::checked_extent2(n_sa, nz)
            .ok_or_else(|| CudaError::InvalidInput("sa_nz overflow".to_owned()))?;
        let mut d_tna_avg = stream
            .alloc_zeros::<f64>(sa_nz)
            .map_err(|e| CudaError::Device(format!("sub alloc tna_avg: {e:?}")))?;
        let mut d_tna_max = stream
            .alloc_zeros::<f64>(sa_nz)
            .map_err(|e| CudaError::Device(format!("sub alloc tna_max: {e:?}")))?;
        let mut d_tf_avg = stream
            .alloc_zeros::<f64>(sa_nz)
            .map_err(|e| CudaError::Device(format!("sub alloc tf_avg: {e:?}")))?;
        let mut d_tf_max = stream
            .alloc_zeros::<f64>(sa_nz)
            .map_err(|e| CudaError::Device(format!("sub alloc tf_max: {e:?}")))?;
        let mut d_tci_max = stream
            .alloc_zeros::<f64>(sa_nz)
            .map_err(|e| CudaError::Device(format!("sub alloc tci_max: {e:?}")))?;
        let area_tot: f64 = g.area_m2.iter().sum();
        let inv_area_tot = 1.0_f64 / area_tot;
        let inv_n_pins = 1.0_f64 / atome_kernel::cast::usize_to_f64(g.n_pins);
        let (n_sa_i, n_sub_i, n_pins_i, nz_i) = (
            i32::try_from(n_sa)
                .map_err(|_| CudaError::InvalidInput("n_sa".to_owned()))?,
            shmem_subchannels(g.n_sub)?,
            i32::try_from(g.n_pins)
                .map_err(|_| CudaError::InvalidInput("n_pins".to_owned()))?,
            i32::try_from(nz).map_err(|_| CudaError::InvalidInput("nz".to_owned()))?,
        );
        let grid = crate::kernels::checked_grid_1d(sa_nz, 256)?;
        let sub_nodes = subchannel_soa_len(n_sa, g.n_sub, nz)
            .ok_or_else(|| CudaError::InvalidInput("sub_nodes overflow".to_owned()))?;
        let pin_nodes = pin_shell_soa_len(n_sa, g.n_pins, nz, 1)
            .ok_or_else(|| CudaError::InvalidInput("pin_nodes overflow".to_owned()))?;
        crate::launch::CheckedLaunch::new(
            &stream,
            &self.lib.subchannel_reduce_sa_feedback_f64,
            "subchannel_reduce_sa_feedback_f64",
        )?
        .int(&n_sa_i)
        .int(&n_sub_i)
        .int(&n_pins_i)
        .int(&nz_i)
        .real(&inv_area_tot)
        .real(&inv_n_pins)
        .src_f64(&d_sub_area, g.n_sub)
        .src_f64(&d_t_sub, sub_nodes)
        .src_f64(&d_favg, pin_nodes)
        .src_f64(&d_fmax, pin_nodes)
        .src_f64(&d_ci, pin_nodes)
        .dst_f64(&mut d_tna_avg, sa_nz)
        .dst_f64(&mut d_tna_max, sa_nz)
        .dst_f64(&mut d_tf_avg, sa_nz)
        .dst_f64(&mut d_tf_max, sa_nz)
        .dst_f64(&mut d_tci_max, sa_nz)
        .launch(grid, 256)?;
        Ok(GpuSubchannelBatchSummaryOut {
            n_sa,
            n_axial: nz,
            t_na_avg_k: stream
                .clone_dtoh(&d_tna_avg)
                .map_err(|e| CudaError::Device(format!("sub dtoh tna_avg: {e:?}")))?,
            t_na_max_k: stream
                .clone_dtoh(&d_tna_max)
                .map_err(|e| CudaError::Device(format!("sub dtoh tna_max: {e:?}")))?,
            t_fuel_avg_k: stream
                .clone_dtoh(&d_tf_avg)
                .map_err(|e| CudaError::Device(format!("sub dtoh tf_avg: {e:?}")))?,
            t_fuel_max_k: stream
                .clone_dtoh(&d_tf_max)
                .map_err(|e| CudaError::Device(format!("sub dtoh tf_max: {e:?}")))?,
            t_clad_in_max_k: stream
                .clone_dtoh(&d_tci_max)
                .map_err(|e| CudaError::Device(format!("sub dtoh tci_max: {e:?}")))?,
            bytes_moved: (sub_nodes * 3 + pin_nodes * 8 + sa_nz * 5) * 8,
        })
    }

    /// Shared host-upload, fluid-march, pin-`TDMA`, and full-field `DtoH` driver for nominal
    /// and per-SA UQ-scaled steady subchannel batches.
    fn solve_homogeneous_batch_impl(
        &self,
        req: &SubchannelBatchRequest<'_>,
    ) -> Result<GpuSubchannelBatchOut, CudaError> {
        let SubchannelBatchRequest {
            spec,
            pin_power_flat_w,
            mdot_sa,
            t_in_sa_k,
            p_out_pa,
            cfg,
            scaled,
        } = *req;
        let n_sa = mdot_sa.len();
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        if n_sa == 0
            || t_in_sa_k.len() != n_sa
            || pin_power_flat_w.len() != n_sa * g.n_pins * nz
        {
            return Err(CudaError::InvalidInput(
                "GpuSubchannelEngine batch slice lengths mismatch".to_owned(),
            ));
        }
        validate_subchannel_gpu_spec(spec, cfg)?;
        let scale_vecs = if let Some((closures_sa, hold)) = scaled {
            validate_sa_closures(closures_sa, n_sa)?;
            let hc: Vec<f64> = closures_sa.iter().map(|c| c.h_conv).collect();
            let kf: Vec<f64> = closures_sa.iter().map(|c| c.k_fuel).collect();
            let hg: Vec<f64> = closures_sa.iter().map(|c| c.h_gap).collect();
            Some((hc, kf, hg, hold))
        } else {
            None
        };
        let prep = prepare_subchannel_batch_inputs(spec, mdot_sa, t_in_sa_k, p_out_pa)?;
        let stream = self.rt.context().default_stream();
        let d_dz = htod_slice(&stream, &spec.dz_m, "dz")?;
        let pwr_dev =
            transpose_sa_item_axial_to_device(n_sa, g.n_pins, nz, pin_power_flat_w);
        let d_pwr = htod_slice(&stream, &pwr_dev, "pwr")?;
        let hc_ref = scale_vecs.as_ref().map(|v| v.0.as_slice());
        let (d_h_sub, d_t_sub, d_hconv) = self.launch_fluid_batch(
            &stream,
            (spec, cfg),
            &prep,
            (&d_dz, &d_pwr),
            hc_ref,
        )?;
        let pin_ref = scale_vecs
            .as_ref()
            .map(|v| (v.1.as_slice(), v.2.as_slice(), v.3));
        let (d_favg, d_fmax, d_ci, d_co) = self.launch_pin_tdma_batch(
            &stream,
            (spec, cfg),
            (n_sa, prep.delta_gap_m),
            (&d_dz, &d_pwr, &d_t_sub, &d_hconv),
            pin_ref,
        )?;
        drop((d_pwr, d_hconv));
        let sub_nodes = subchannel_soa_len(n_sa, g.n_sub, nz)
            .ok_or_else(|| CudaError::InvalidInput("sub_nodes overflow".to_owned()))?;
        let pin_nodes = pin_shell_soa_len(n_sa, g.n_pins, nz, 1)
            .ok_or_else(|| CudaError::InvalidInput("pin_nodes overflow".to_owned()))?;
        let h_dev = stream
            .clone_dtoh(&d_h_sub)
            .map_err(|e| CudaError::Device(format!("sub dtoh h: {e:?}")))?;
        let t_dev = stream
            .clone_dtoh(&d_t_sub)
            .map_err(|e| CudaError::Device(format!("sub dtoh t: {e:?}")))?;
        let favg_dev = stream
            .clone_dtoh(&d_favg)
            .map_err(|e| CudaError::Device(format!("sub dtoh favg: {e:?}")))?;
        let fmax_dev = stream
            .clone_dtoh(&d_fmax)
            .map_err(|e| CudaError::Device(format!("sub dtoh fmax: {e:?}")))?;
        let ci_dev = stream
            .clone_dtoh(&d_ci)
            .map_err(|e| CudaError::Device(format!("sub dtoh ci: {e:?}")))?;
        let co_dev = stream
            .clone_dtoh(&d_co)
            .map_err(|e| CudaError::Device(format!("sub dtoh co: {e:?}")))?;
        Ok(GpuSubchannelBatchOut {
            n_sa,
            h_na_sub_j_kg: transpose_sa_device_to_item_axial(n_sa, g.n_sub, nz, &h_dev),
            t_na_sub_k: transpose_sa_device_to_item_axial(n_sa, g.n_sub, nz, &t_dev),
            t_fuel_avg_pin_k: transpose_sa_device_to_item_axial(
                n_sa, g.n_pins, nz, &favg_dev,
            ),
            t_fuel_max_pin_k: transpose_sa_device_to_item_axial(
                n_sa, g.n_pins, nz, &fmax_dev,
            ),
            t_clad_in_pin_k: transpose_sa_device_to_item_axial(
                n_sa, g.n_pins, nz, &ci_dev,
            ),
            t_clad_out_pin_k: transpose_sa_device_to_item_axial(
                n_sa, g.n_pins, nz, &co_dev,
            ),
            bytes_moved: (sub_nodes * 2 + pin_nodes * 5) * 8,
        })
    }

    /// Uploads adjacency/pin CSR topology and launches the nominal or UQ-scaled wire-wrapped
    /// axial fluid march kernel (`1` block per assembly, `256` threads per block).
    fn launch_fluid_batch(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        (spec, cfg): (&SubchannelAssemblySpec, &SubchannelConfig),
        prep: &BatchHostInputs,
        (d_dz, d_pwr): (
            &cudarc::driver::CudaSlice<f64>,
            &cudarc::driver::CudaSlice<f64>,
        ),
        h_conv_scale_sa: Option<&[f64]>,
    ) -> Result<FluidBatchSlices, CudaError> {
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        let n_sa = prep.t_in_vec.len();
        let (nusselt_mode, const_h) = gpu_nusselt_mode(spec.nusselt)?;
        let d_adj_rp = htod_slice(stream, &g.adj_row_ptr, "adj_rp")?;
        let d_adj_ci = htod_slice(stream, &g.adj_col_idx, "adj_ci")?;
        let d_gap_d = htod_slice(stream, &prep.adj_gap_over_dist, "gap_d")?;
        let d_gw = htod_slice(stream, &g.adj_gap_width_m, "gw")?;
        let d_sw = htod_slice(stream, &g.adj_swirl_dir, "sw")?;
        let d_sp_rp = htod_slice(stream, &g.sub_pin_row_ptr, "sp_rp")?;
        let d_sp_ci = htod_slice(stream, &g.sub_pin_col_idx, "sp_ci")?;
        let d_sp_w = htod_slice(stream, &g.sub_pin_weight, "sp_w")?;
        let d_msub = htod_slice(stream, &prep.mdot_sub_flat, "msub")?;
        let d_mix = htod_slice(stream, &prep.mix_params_flat, "mix")?;
        let d_tin = htod_slice(stream, &prep.t_in_vec, "tin")?;
        let d_hc_scale = h_conv_scale_sa
            .map(|s| htod_slice(stream, s, "hc_scale"))
            .transpose()?;

        let sub_nodes = subchannel_soa_len(n_sa, g.n_sub, nz)
            .ok_or_else(|| CudaError::InvalidInput("sub_nodes overflow".to_owned()))?;
        let mut d_h_sub = stream
            .alloc_zeros::<f64>(sub_nodes)
            .map_err(|e| CudaError::Device(format!("sub alloc h: {e:?}")))?;
        let mut d_t_sub = stream
            .alloc_zeros::<f64>(sub_nodes)
            .map_err(|e| CudaError::Device(format!("sub alloc t: {e:?}")))?;
        let mut d_hconv = stream
            .alloc_zeros::<f64>(n_sa * nz)
            .map_err(|e| CudaError::Device(format!("sub alloc hconv: {e:?}")))?;

        let (n_sa_i, n_sub_i, nz_i, n_pins_i) = (
            i32::try_from(n_sa)
                .map_err(|_| CudaError::InvalidInput("n_sa".to_owned()))?,
            shmem_subchannels(g.n_sub)?,
            i32::try_from(nz).map_err(|_| CudaError::InvalidInput("nz".to_owned()))?,
            i32::try_from(g.n_pins)
                .map_err(|_| CudaError::InvalidInput("n_pins".to_owned()))?,
        );
        let (en_mix, en_sw, en_cond) = (
            i32::from(cfg.enable_wire_mixing),
            i32::from(cfg.enable_edge_swirl),
            i32::from(cfg.enable_conduction),
        );
        let grid_sa = u32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("grid n_sa".to_owned()))?;
        let (name, func) = if d_hc_scale.is_some() {
            (
                "subchannel_axial_march_scaled_block_f64",
                &self.lib.subchannel_axial_march_scaled_block_f64,
            )
        } else {
            (
                "subchannel_axial_march_block_f64",
                &self.lib.subchannel_axial_march_block_f64,
            )
        };
        let shmem_bytes = subchannel_dynamic_shmem_bytes(g.n_sub)?;
        let n_adj = g.adj_col_idx.len();
        let n_sp = g.sub_pin_col_idx.len();
        let mut launch = crate::launch::CheckedLaunch::new(stream, func, name)?
            .shared_mem(shmem_bytes)
            .int(&n_sa_i)
            .int(&n_sub_i)
            .int(&nz_i)
            .real(&g.d_h_m[0])
            .real(&g.bundle.a_flow_m2)
            .real(&g.bundle.d_h_m)
            .real(&g.bundle.p_over_d)
            .int(&nusselt_mode)
            .real(&const_h)
            .src_i32(&d_adj_rp, g.n_sub + 1)
            .src_i32(&d_adj_ci, n_adj)
            .src_f64(&d_gap_d, n_adj)
            .src_f64(&d_gw, n_adj)
            .src_i8(&d_sw, n_adj)
            .src_i32(&d_sp_rp, g.n_sub + 1)
            .src_i32(&d_sp_ci, n_sp)
            .src_f64(&d_sp_w, n_sp)
            .int(&n_pins_i)
            .src_f64(d_dz, nz)
            .src_f64(d_pwr, n_sa * g.n_pins * nz)
            .src_f64(&d_msub, n_sa * g.n_sub)
            .src_f64(&d_mix, n_sa * 5)
            .src_f64(&d_tin, n_sa)
            .int(&en_mix)
            .int(&en_sw)
            .int(&en_cond)
            .real(&cfg.layer_tol_rel)
            .dst_f64(&mut d_h_sub, sub_nodes)
            .dst_f64(&mut d_t_sub, sub_nodes)
            .dst_f64(&mut d_hconv, n_sa * nz);
        if let Some(ref d_hc) = d_hc_scale {
            launch = launch.src_f64(d_hc, n_sa);
        }
        launch.launch(grid_sa, 256)?;
        Ok((d_h_sub, d_t_sub, d_hconv))
    }

    /// Uploads pin-to-subchannel map and radial mesh geometry, then launches the nominal or
    /// UQ-scaled explicit radial pin `TDMA` kernel (`1` thread per physical pin).
    #[allow(
        clippy::too_many_lines,
        reason = "batched pin TDMA launcher uploads CSR topology and dispatches nominal or scaled kernel"
    )]
    fn launch_pin_tdma_batch(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        (spec, cfg): (&SubchannelAssemblySpec, &SubchannelConfig),
        (n_sa, delta_gap_m): (usize, f64),
        dev_in: (
            &cudarc::driver::CudaSlice<f64>,
            &cudarc::driver::CudaSlice<f64>,
            &cudarc::driver::CudaSlice<f64>,
            &cudarc::driver::CudaSlice<f64>,
        ),
        pin_scales: Option<(&[f64], &[f64], bool)>,
    ) -> Result<PinTdmaSlices, CudaError> {
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        let nr = spec.pin_mesh.geom.n_radial();
        let nf = spec.pin_mesh.geom.n_fuel;
        let (d_dz, d_pwr, d_t_sub, d_hconv) = dev_in;
        let pin_nodes = pin_shell_soa_len(n_sa, g.n_pins, nz, 1)
            .ok_or_else(|| CudaError::InvalidInput("pin_nodes overflow".to_owned()))?;
        let mut d_favg = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| CudaError::Device(format!("sub alloc favg: {e:?}")))?;
        let mut d_fmax = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| CudaError::Device(format!("sub alloc fmax: {e:?}")))?;
        let mut d_ci = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| CudaError::Device(format!("sub alloc ci: {e:?}")))?;
        let mut d_co = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| CudaError::Device(format!("sub alloc co: {e:?}")))?;

        if !cfg.solve_all_pins {
            return Ok((d_favg, d_fmax, d_ci, d_co));
        }
        let d_ps_rp = htod_slice(stream, &g.pin_sub_row_ptr, "ps_rp")?;
        let d_ps_ci = htod_slice(stream, &g.pin_sub_col_idx, "ps_ci")?;
        let d_ps_w = htod_slice(stream, &g.pin_sub_weight, "ps_w")?;
        let d_s_area = htod_slice(stream, &spec.pin_mesh.area, "s_area")?;
        let d_s_dr = htod_slice(stream, &spec.pin_mesh.dr, "s_dr")?;
        let d_f_r = htod_slice(stream, &spec.pin_mesh.r_hi, "f_r")?;
        let d_pin_scales = if let Some((kf, hg, hold)) = pin_scales {
            Some((
                htod_slice(stream, kf, "kf_scale")?,
                htod_slice(stream, hg, "hg_scale")?,
                i32::from(hold),
            ))
        } else {
            None
        };

        let (n_sa_i, n_sub_i, nz_i, n_pins_i) = (
            i32::try_from(n_sa)
                .map_err(|_| CudaError::InvalidInput("n_sa".to_owned()))?,
            shmem_subchannels(g.n_sub)?,
            i32::try_from(nz).map_err(|_| CudaError::InvalidInput("nz".to_owned()))?,
            i32::try_from(g.n_pins)
                .map_err(|_| CudaError::InvalidInput("n_pins".to_owned()))?,
        );
        let (nr_i, nf_i, max_pic_i) = (
            i32::try_from(nr).map_err(|_| CudaError::InvalidInput("nr".to_owned()))?,
            i32::try_from(nf).map_err(|_| CudaError::InvalidInput("nf".to_owned()))?,
            i32::try_from(cfg.pin_cfg.max_picard_iters)
                .map_err(|_| CudaError::InvalidInput("max_picard".to_owned()))?,
        );
        let x_stoich = 2.0 - spec.fuel.om_ratio;
        let pin_grid = crate::kernels::checked_grid_1d(n_sa * g.n_pins, 128)?;
        let (name, func) = if d_pin_scales.is_some() {
            (
                "subchannel_pin_tdma_scaled_f64",
                &self.lib.subchannel_pin_tdma_scaled_f64,
            )
        } else {
            ("subchannel_pin_tdma_f64", &self.lib.subchannel_pin_tdma_f64)
        };
        let n_ps = g.pin_sub_col_idx.len();
        let sub_nodes = n_sa * g.n_sub * nz;
        let mut launch = crate::launch::CheckedLaunch::new(stream, func, name)?
            .int(&n_sa_i)
            .int(&n_pins_i)
            .int(&n_sub_i)
            .int(&nz_i)
            .int(&nr_i)
            .int(&nf_i)
            .real(&spec.pin_mesh.geom.r_fo_m)
            .real(&spec.pin_mesh.geom.r_ci_m)
            .real(&spec.pin_mesh.geom.r_co_m)
            .real(&spec.pin_mesh.area_fuel)
            .real(&delta_gap_m)
            .real(&x_stoich)
            .real(&spec.fuel.porosity)
            .real(&spec.fuel.burnup_gwd_thm)
            .real(&cfg.pin_cfg.picard_tol_k)
            .int(&max_pic_i)
            .src_i32(&d_ps_rp, g.n_pins + 1)
            .src_i32(&d_ps_ci, n_ps)
            .src_f64(&d_ps_w, n_ps)
            .src_f64(&d_s_area, nr)
            .src_f64(&d_s_dr, nr)
            .src_f64(&d_f_r, nr)
            .src_f64(d_dz, nz)
            .src_f64(d_pwr, pin_nodes)
            .src_f64(d_t_sub, sub_nodes)
            .src_f64(d_hconv, n_sa * nz)
            .dst_f64(&mut d_favg, pin_nodes)
            .dst_f64(&mut d_fmax, pin_nodes)
            .dst_f64(&mut d_ci, pin_nodes)
            .dst_f64(&mut d_co, pin_nodes);
        if let Some((ref d_kf, ref d_hg, ref hold_i)) = d_pin_scales {
            launch = launch.src_f64(d_kf, n_sa).src_f64(d_hg, n_sa).int(hold_i);
        }
        launch.launch(pin_grid, 128)?;
        Ok((d_favg, d_fmax, d_ci, d_co))
    }

    /// Benchmarks subchannel fluid march (`subchannel_axial_march_block_f64`) and radial pin
    /// `TDMA` (`subchannel_pin_tdma_f64`) separately using `CU_EVENT_DEFAULT` timing events.
    /// Returns `(fluid_samples_ms, tdma_samples_ms, fluid_bytes, tdma_bytes)`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatches or CUDA timing errors.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "times isolated subchannel fluid and pin TDMA GPU kernels separately over preallocated device buffers"
    )]
    pub fn bench_homogeneous_batch_split(
        &self,
        spec: &SubchannelAssemblySpec,
        pin_power_flat_w: &[f64],
        mdot_sa: &[f64],
        t_in_sa_k: &[f64],
        p_out_pa: f64,
        cfg: &SubchannelConfig,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, usize, usize), CudaError> {
        let n_sa = mdot_sa.len();
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        if n_sa == 0
            || t_in_sa_k.len() != n_sa
            || pin_power_flat_w.len() != n_sa * g.n_pins * nz
        {
            return Err(CudaError::InvalidInput(
                "bench_homogeneous_batch_split slice mismatch".to_owned(),
            ));
        }
        validate_subchannel_gpu_spec(spec, cfg)?;
        let prep = prepare_subchannel_batch_inputs(spec, mdot_sa, t_in_sa_k, p_out_pa)?;
        let stream = self.rt.context().default_stream();
        let d_dz = htod_slice(&stream, &spec.dz_m, "dz")?;
        let pwr_dev =
            transpose_sa_item_axial_to_device(n_sa, g.n_pins, nz, pin_power_flat_w);
        let d_pwr = htod_slice(&stream, &pwr_dev, "pwr")?;
        let (nusselt_mode, const_h) = gpu_nusselt_mode(spec.nusselt)?;
        let d_adj_rp = htod_slice(&stream, &g.adj_row_ptr, "adj_rp")?;
        let d_adj_ci = htod_slice(&stream, &g.adj_col_idx, "adj_ci")?;
        let d_gap_d = htod_slice(&stream, &prep.adj_gap_over_dist, "gap_d")?;
        let d_gw = htod_slice(&stream, &g.adj_gap_width_m, "gw")?;
        let d_sw = htod_slice(&stream, &g.adj_swirl_dir, "sw")?;
        let d_sp_rp = htod_slice(&stream, &g.sub_pin_row_ptr, "sp_rp")?;
        let d_sp_ci = htod_slice(&stream, &g.sub_pin_col_idx, "sp_ci")?;
        let d_sp_w = htod_slice(&stream, &g.sub_pin_weight, "sp_w")?;
        let d_msub = htod_slice(&stream, &prep.mdot_sub_flat, "msub")?;
        let d_mix = htod_slice(&stream, &prep.mix_params_flat, "mix")?;
        let d_tin = htod_slice(&stream, &prep.t_in_vec, "tin")?;
        let sub_nodes = n_sa * g.n_sub * nz;
        let pin_nodes = n_sa * g.n_pins * nz;
        let mut d_h_sub = stream
            .alloc_zeros::<f64>(sub_nodes)
            .map_err(|e| CudaError::InvalidInput(format!("bench sub h: {e:?}")))?;
        let mut d_t_sub = stream
            .alloc_zeros::<f64>(sub_nodes)
            .map_err(|e| CudaError::InvalidInput(format!("bench sub t: {e:?}")))?;
        let mut d_hconv = stream
            .alloc_zeros::<f64>(n_sa * nz)
            .map_err(|e| CudaError::InvalidInput(format!("bench sub hconv: {e:?}")))?;

        let (n_sa_i, n_sub_i, nz_i, n_pins_i) = (
            i32::try_from(n_sa)
                .map_err(|_| CudaError::InvalidInput("n_sa".to_owned()))?,
            shmem_subchannels(g.n_sub)?,
            i32::try_from(nz).map_err(|_| CudaError::InvalidInput("nz".to_owned()))?,
            i32::try_from(g.n_pins)
                .map_err(|_| CudaError::InvalidInput("n_pins".to_owned()))?,
        );
        let (en_mix, en_sw, en_cond) = (
            i32::from(cfg.enable_wire_mixing),
            i32::from(cfg.enable_edge_swirl),
            i32::from(cfg.enable_conduction),
        );
        let grid_sa = u32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("grid n_sa".to_owned()))?;
        let shmem_bytes = subchannel_dynamic_shmem_bytes(g.n_sub)?;
        let n_adj = g.adj_col_idx.len();
        let n_sp = g.sub_pin_col_idx.len();
        let fluid_ms =
            crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
                crate::launch::CheckedLaunch::new(
                    &stream,
                    &self.lib.subchannel_axial_march_block_f64,
                    "subchannel_axial_march_block_f64",
                )?
                .shared_mem(shmem_bytes)
                .int(&n_sa_i)
                .int(&n_sub_i)
                .int(&nz_i)
                .real(&g.d_h_m[0])
                .real(&g.bundle.a_flow_m2)
                .real(&g.bundle.d_h_m)
                .real(&g.bundle.p_over_d)
                .int(&nusselt_mode)
                .real(&const_h)
                .src_i32(&d_adj_rp, g.n_sub + 1)
                .src_i32(&d_adj_ci, n_adj)
                .src_f64(&d_gap_d, n_adj)
                .src_f64(&d_gw, n_adj)
                .src_i8(&d_sw, n_adj)
                .src_i32(&d_sp_rp, g.n_sub + 1)
                .src_i32(&d_sp_ci, n_sp)
                .src_f64(&d_sp_w, n_sp)
                .int(&n_pins_i)
                .src_f64(&d_dz, nz)
                .src_f64(&d_pwr, pin_nodes)
                .src_f64(&d_msub, n_sa * g.n_sub)
                .src_f64(&d_mix, n_sa * 5)
                .src_f64(&d_tin, n_sa)
                .int(&en_mix)
                .int(&en_sw)
                .int(&en_cond)
                .real(&cfg.layer_tol_rel)
                .dst_f64(&mut d_h_sub, sub_nodes)
                .dst_f64(&mut d_t_sub, sub_nodes)
                .dst_f64(&mut d_hconv, n_sa * nz)
                .launch(grid_sa, 256)
            })?;

        let nr = spec.pin_mesh.geom.n_radial();
        let nf = spec.pin_mesh.geom.n_fuel;
        let (nr_i, nf_i, max_pic_i) = (
            i32::try_from(nr).map_err(|_| CudaError::InvalidInput("nr".to_owned()))?,
            i32::try_from(nf).map_err(|_| CudaError::InvalidInput("nf".to_owned()))?,
            i32::try_from(cfg.pin_cfg.max_picard_iters)
                .map_err(|_| CudaError::InvalidInput("max_picard".to_owned()))?,
        );
        let d_ps_rp = htod_slice(&stream, &g.pin_sub_row_ptr, "ps_rp")?;
        let d_ps_ci = htod_slice(&stream, &g.pin_sub_col_idx, "ps_ci")?;
        let d_ps_w = htod_slice(&stream, &g.pin_sub_weight, "ps_w")?;
        let d_s_area = htod_slice(&stream, &spec.pin_mesh.area, "s_area")?;
        let d_s_dr = htod_slice(&stream, &spec.pin_mesh.dr, "s_dr")?;
        let d_f_r = htod_slice(&stream, &spec.pin_mesh.r_hi, "f_r")?;
        let mut d_favg = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| CudaError::InvalidInput(format!("bench pin favg: {e:?}")))?;
        let mut d_fmax = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| CudaError::InvalidInput(format!("bench pin fmax: {e:?}")))?;
        let mut d_ci = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| CudaError::InvalidInput(format!("bench pin ci: {e:?}")))?;
        let mut d_co = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| CudaError::InvalidInput(format!("bench pin co: {e:?}")))?;
        let x_stoich = 2.0 - spec.fuel.om_ratio;
        let pin_grid = crate::kernels::checked_grid_1d(n_sa * g.n_pins, 128)?;
        let n_ps = g.pin_sub_col_idx.len();
        let tdma_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            crate::launch::CheckedLaunch::new(
                &stream,
                &self.lib.subchannel_pin_tdma_f64,
                "subchannel_pin_tdma_f64",
            )?
            .int(&n_sa_i)
            .int(&n_pins_i)
            .int(&n_sub_i)
            .int(&nz_i)
            .int(&nr_i)
            .int(&nf_i)
            .real(&spec.pin_mesh.geom.r_fo_m)
            .real(&spec.pin_mesh.geom.r_ci_m)
            .real(&spec.pin_mesh.geom.r_co_m)
            .real(&spec.pin_mesh.area_fuel)
            .real(&prep.delta_gap_m)
            .real(&x_stoich)
            .real(&spec.fuel.porosity)
            .real(&spec.fuel.burnup_gwd_thm)
            .real(&cfg.pin_cfg.picard_tol_k)
            .int(&max_pic_i)
            .src_i32(&d_ps_rp, g.n_pins + 1)
            .src_i32(&d_ps_ci, n_ps)
            .src_f64(&d_ps_w, n_ps)
            .src_f64(&d_s_area, nr)
            .src_f64(&d_s_dr, nr)
            .src_f64(&d_f_r, nr)
            .src_f64(&d_dz, nz)
            .src_f64(&d_pwr, pin_nodes)
            .src_f64(&d_t_sub, sub_nodes)
            .src_f64(&d_hconv, n_sa * nz)
            .dst_f64(&mut d_favg, pin_nodes)
            .dst_f64(&mut d_fmax, pin_nodes)
            .dst_f64(&mut d_ci, pin_nodes)
            .dst_f64(&mut d_co, pin_nodes)
            .launch(pin_grid, 128)
        })?;
        let fluid_bytes = (sub_nodes * 2 + pin_nodes + n_sa * nz) * 8;
        let tdma_bytes = (pin_nodes * 5 + sub_nodes + n_sa * nz) * 8;
        Ok((fluid_ms, tdma_ms, fluid_bytes, tdma_bytes))
    }

    /// Compares GPU subchannel fluid and explicit pin solutions against a CPU
    /// [`SubchannelAssemblySolution`] (`max |dT_na|`, `max |dT_pin|`).
    #[must_use]
    pub fn max_temp_deltas_vs_cpu(
        gpu: &GpuSubchannelBatchOut,
        cpu: &SubchannelAssemblySolution,
    ) -> (f64, f64) {
        let dt_na = gpu
            .t_na_sub_k
            .iter()
            .zip(&cpu.t_na_sub_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let dt_fuel = gpu
            .t_fuel_max_pin_k
            .iter()
            .zip(&cpu.t_fuel_max_pin_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let dt_ci = gpu
            .t_clad_in_pin_k
            .iter()
            .zip(&cpu.t_clad_in_pin_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let dt_co = gpu
            .t_clad_out_pin_k
            .iter()
            .zip(&cpu.t_clad_out_pin_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        (dt_na, dt_fuel.max(dt_ci).max(dt_co))
    }
}

// - functions section                                                                - //

/// Validates per-SA UQ closure multiplier vectors for scaled Tier 2b GPU TH launches.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on length mismatch or non-finite / non-positive scale.
pub fn validate_sa_closures(
    closures_sa: &[ClosureScales],
    n_sa: usize,
) -> Result<(), CudaError> {
    if n_sa == 0 || closures_sa.len() != n_sa {
        return Err(CudaError::InvalidInput(format!(
            "closures_sa length {} != n_sa {n_sa}",
            closures_sa.len()
        )));
    }
    for (sa, c) in closures_sa.iter().enumerate() {
        for (name, val) in [
            ("k_fuel", c.k_fuel),
            ("h_gap", c.h_gap),
            ("h_conv", c.h_conv),
            ("friction", c.friction),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(CudaError::InvalidInput(format!(
                    "SA {sa} non-positive/non-finite {name} scale {val}"
                )));
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "unit tests assert VRAM bounds, layout transposes, and C29 validators"
)]
mod tests {
    use super::*;

    #[test]
    fn transpose_roundtrips_sa_item_axial_layout() {
        let src: Vec<f64> = (0..24).map(f64::from).collect();
        let dev = transpose_sa_item_axial_to_device(2, 3, 4, &src);
        let back = transpose_sa_device_to_item_axial(2, 3, 4, &dev);
        assert_eq!(back, src);
        assert_eq!(subchannel_dynamic_shmem_bytes(546).unwrap(), 546 * 6 * 8);
        assert!(subchannel_dynamic_shmem_bytes(0).is_err());
        assert!(subchannel_dynamic_shmem_bytes(MAX_SHMEM_SUBCHANNELS + 1).is_err());
    }

    #[test]
    fn validate_sa_closures_checks_length_and_positivity() {
        let ok = vec![ClosureScales::default(); 3];
        assert!(validate_sa_closures(&ok, 3).is_ok());
        assert!(validate_sa_closures(&ok, 2).is_err());

        let mut bad = ok.clone();
        bad[1].h_conv = 0.0;
        assert!(validate_sa_closures(&bad, 3).is_err());

        bad[1].h_conv = 1.0;
        bad[2].k_fuel = f64::NAN;
        assert!(validate_sa_closures(&bad, 3).is_err());
    }

    #[test]
    fn estimate_tier2b_th_vram_fits_superphenix_core() {
        let bytes = estimate_tier2b_th_vram_bytes(358, 227, 40, 12).unwrap();
        let gib = atome_kernel::cast::usize_to_f64(bytes) / (1024.0 * 1024.0 * 1024.0);
        assert!(
            gib > 0.1 && gib < 2.0,
            "unexpected Tier 2b SoA size: {gib:.3} GiB"
        );
    }

    #[test]
    fn validate_subchannel_gpu_spec_enforces_c29_and_nr_bound() {
        use atome_th::{
            Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
            SubchannelGraph,
        };
        let make_spec = |nf: usize, nc: usize| SubchannelAssemblySpec {
            graph: SubchannelGraph::superphenix_mox_271().expect("mox graph"),
            dz_m: vec![0.10_f64; 4],
            k_orif_inlet: 1.0,
            boiling_margin_k: 10.0,
            pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(nf, nc))
                .expect("mesh"),
            fuel: MoxFuelSpec::superphenix_ic(),
            clad: Clad316TiSpec::default(),
            gap: GapModel::default(),
            nusselt: NusseltModel::SchadModified,
        };
        let cfg = SubchannelConfig::default();
        assert!(validate_subchannel_gpu_spec(&make_spec(12, 4), &cfg).is_ok());
        // nr = 65 > ATOME_MAX_NR (64) must fail instead of returning silent 0 K from CUDA.
        assert!(validate_subchannel_gpu_spec(&make_spec(55, 10), &cfg).is_err());
        // Corrupt adjacency CSR with a self-loop on subchannel 0: C29 must reject.
        let mut bad_csr = make_spec(12, 4);
        bad_csr.graph.adj_col_idx[0] = 0;
        assert!(validate_subchannel_gpu_spec(&bad_csr, &cfg).is_err());
    }
}
