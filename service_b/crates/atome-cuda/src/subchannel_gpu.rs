//! GPU Tier 2b full-core wire-wrapped subchannel enthalpy + explicit radial pin `TDMA` driver
//! (`1` CUDA thread-block per subassembly over shared memory; `1` thread per fuel/blanket pin).

use atome_data::SolverErr;
use atome_kernel::subchannel::{pin_shell_soa_len, subchannel_soa_len};
use atome_th::ClosureScales;
#[cfg(feature = "cuda")]
use atome_th::{
    NusseltModel, SubchannelAssemblySolution, SubchannelAssemblySpec, SubchannelConfig,
};
#[cfg(feature = "cuda")]
use cudarc::driver::PushKernelArg as _;

#[cfg(feature = "cuda")]
type FluidBatchSlices = (
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
);

#[cfg(feature = "cuda")]
type PinTdmaSlices = (
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
    cudarc::driver::CudaSlice<f64>,
);

#[cfg(feature = "cuda")]
fn gpu_nusselt_mode(nusselt: NusseltModel) -> Result<(i32, f64), SolverErr> {
    match nusselt {
        NusseltModel::SchadModified => Ok((0_i32, 0.0_f64)),
        NusseltModel::ConstantH(h) => Ok((1_i32, h)),
        other => Err(SolverErr::InvalidInput(format!(
            "GPU Tier 2b subchannel kernel supports SchadModified or ConstantH, got {other:?}"
        ))),
    }
}

#[cfg(feature = "cuda")]
fn htod_slice<T: cudarc::driver::DeviceRepr>(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    host: &[T],
    tag: &str,
) -> Result<cudarc::driver::CudaSlice<T>, SolverErr> {
    stream
        .clone_htod(host)
        .map_err(|e| SolverErr::InvalidInput(format!("sub htod {tag}: {e:?}")))
}

/// Estimates full-core Tier 2b GPU subchannel + pin shell `SoA` VRAM footprint `[bytes]` using
/// Creusot-proved (`C29`) overflow-free index bounds.
///
/// Accounts for `n_mox_sa * (546 subchannels, 271 pins)` + `n_rb_sa * (186 subchannels, 91 pins)`
/// across `n_axial` planes and `n_radial` radial shells (subchannel fields `h, T` + pin summary
/// `T_favg, T_fmax, T_ci, T_co, q_pin`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if any array product overflows `usize`.
pub fn estimate_tier2b_th_vram_bytes(
    n_mox_sa: usize,
    n_rb_sa: usize,
    n_axial: usize,
    n_radial: usize,
) -> Result<usize, SolverErr> {
    let mox_sub = subchannel_soa_len(n_mox_sa.max(1), 546, n_axial)
        .map(|v| if n_mox_sa == 0 { 0 } else { v })
        .ok_or_else(|| SolverErr::InvalidInput("MOX subchannel SoA overflow".to_owned()))?;
    let rb_sub = subchannel_soa_len(n_rb_sa.max(1), 186, n_axial)
        .map(|v| if n_rb_sa == 0 { 0 } else { v })
        .ok_or_else(|| SolverErr::InvalidInput("RB subchannel SoA overflow".to_owned()))?;
    let mox_pins = pin_shell_soa_len(n_mox_sa.max(1), 271, n_axial, 1)
        .map(|v| if n_mox_sa == 0 { 0 } else { v })
        .ok_or_else(|| SolverErr::InvalidInput("MOX pin SoA overflow".to_owned()))?;
    let rb_pins = pin_shell_soa_len(n_rb_sa.max(1), 91, n_axial, 1)
        .map(|v| if n_rb_sa == 0 { 0 } else { v })
        .ok_or_else(|| SolverErr::InvalidInput("RB pin SoA overflow".to_owned()))?;
    if n_radial == 0 || n_radial > 64 {
        return Err(SolverErr::InvalidInput(format!(
            "Tier 2b n_radial={n_radial} must be in 1..=64"
        )));
    }
    let total_sub_nodes = mox_sub.saturating_add(rb_sub);
    let total_pin_nodes = mox_pins.saturating_add(rb_pins);
    // Fluid holds h, T, plus tiny per-SA mdot_sub; pin solver stores q, T_favg, T_fmax, T_ci, T_co (TDMA shells sit in per-thread registers).
    let fluid_bytes = total_sub_nodes.saturating_mul(2 * 8);
    let pin_bytes = total_pin_nodes.saturating_mul(5 * 8);
    Ok(fluid_bytes.saturating_add(pin_bytes))
}

/// Subchannels per assembly the axial-march kernel stages in shared memory
/// (`ATOME_MAX_SUB_SHMEM` in `subchannel_th.cu`).
pub const MAX_SHMEM_SUBCHANNELS: usize = 600;

/// `n_sub` as the kernels' `int`, refused above [`MAX_SHMEM_SUBCHANNELS`]: the axial-march kernel
/// returns without writing anything for larger assemblies, which would leave stale outputs.
#[cfg(feature = "cuda")]
fn shmem_subchannels(n_sub: usize) -> Result<i32, SolverErr> {
    if n_sub == 0 || n_sub > MAX_SHMEM_SUBCHANNELS {
        return Err(SolverErr::InvalidInput(format!(
            "subchannel GPU kernels support 1..={MAX_SHMEM_SUBCHANNELS} subchannels per assembly, got {n_sub}"
        )));
    }
    atome_kernel::launch::i32_count(n_sub)
        .ok_or_else(|| SolverErr::InvalidInput("n_sub exceeds a kernel int".to_owned()))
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

#[cfg(feature = "cuda")]
struct BatchHostInputs {
    adj_gap_over_dist: Vec<f64>,
    mdot_sub_flat: Vec<f64>,
    mix_params_flat: Vec<f64>,
    t_in_vec: Vec<f64>,
    delta_gap_m: f64,
}

#[cfg(feature = "cuda")]
fn prepare_subchannel_batch_inputs(
    spec: &SubchannelAssemblySpec,
    mdot_sa: &[f64],
    t_in_sa_k: &[f64],
    p_out_pa: f64,
) -> Result<BatchHostInputs, SolverErr> {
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
    let mut mdot_sub_flat = Vec::with_capacity(n_sa * g.n_sub);
    let mut mix_params_flat = Vec::with_capacity(n_sa * 5);
    let p_ref = Pascal::new(p_out_pa);

    for (sa, &m_sa) in mdot_sa.iter().enumerate() {
        let tk = Kelvin::new(t_in_sa_k[sa]);
        let rho_in = eos.density(tk, p_ref)?;
        let mu_in = eos.viscosity(tk, p_ref)?;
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
        mdot_sub_flat.extend_from_slice(&m_sub);
        mix_params_flat.extend_from_slice(&[eps1, c1l, kap, u_b * x_split[0], u_b * x_split[1]]);
    }

    let delta_gap_m = match spec.gap {
        atome_th::GapModel::RossStoute(rp) => rp.delta_gap_m,
        atome_th::GapModel::Constant(_) => {
            return Err(SolverErr::InvalidInput(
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

#[cfg(feature = "cuda")]
impl<'a> GpuSubchannelEngine<'a> {
    /// Creates a GPU wire-wrapped subchannel & explicit pin `TDMA` engine.
    #[must_use]
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
    ) -> Self {
        Self { rt, lib }
    }

    /// Executes 1 block/SA wire-wrapped subchannel enthalpy + mixing + swirl and 1 thread/pin
    /// radial `TDMA` across `n_sa` same-bundle assemblies on GPU.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] on geometry mismatch or CUDA launch errors.
    #[allow(
        clippy::too_many_arguments,
        reason = "batched GPU subchannel solver launches both axial fluid march and pin TDMA kernels"
    )]
    pub fn solve_homogeneous_batch_steady(
        &self,
        spec: &SubchannelAssemblySpec,
        pin_power_flat_w: &[f64],
        mdot_sa: &[f64],
        t_in_sa_k: &[f64],
        p_out_pa: f64,
        cfg: &SubchannelConfig,
    ) -> Result<GpuSubchannelBatchOut, SolverErr> {
        self.solve_homogeneous_batch_impl(
            spec,
            pin_power_flat_w,
            mdot_sa,
            t_in_sa_k,
            p_out_pa,
            cfg,
            None,
        )
    }

    /// Executes scaled wire-wrapped subchannel enthalpy + pin `TDMA` with per-SA UQ closure
    /// multipliers (`h_conv`, `k_fuel`, `h_gap`) and optional frozen `k_fuel` above `3100 K`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] on length/scale validation failure or CUDA launch error.
    #[allow(
        clippy::too_many_arguments,
        reason = "batched GPU subchannel solver launches both axial fluid march and pin TDMA kernels"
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
    ) -> Result<GpuSubchannelBatchOut, SolverErr> {
        self.solve_homogeneous_batch_impl(
            spec,
            pin_power_flat_w,
            mdot_sa,
            t_in_sa_k,
            p_out_pa,
            cfg,
            Some((closures_sa, hold_above_3100)),
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared implementation for nominal and scaled Tier 2b GPU subchannel solves"
    )]
    fn solve_homogeneous_batch_impl(
        &self,
        spec: &SubchannelAssemblySpec,
        pin_power_flat_w: &[f64],
        mdot_sa: &[f64],
        t_in_sa_k: &[f64],
        p_out_pa: f64,
        cfg: &SubchannelConfig,
        scaled: Option<(&[ClosureScales], bool)>,
    ) -> Result<GpuSubchannelBatchOut, SolverErr> {
        let n_sa = mdot_sa.len();
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        if n_sa == 0 || t_in_sa_k.len() != n_sa || pin_power_flat_w.len() != n_sa * g.n_pins * nz {
            return Err(SolverErr::InvalidInput(
                "GpuSubchannelEngine batch slice lengths mismatch".to_owned(),
            ));
        }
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
        let d_pwr = htod_slice(&stream, pin_power_flat_w, "pwr")?;
        let hc_ref = scale_vecs.as_ref().map(|v| v.0.as_slice());
        let (d_h_sub, d_t_sub, d_hconv) =
            self.launch_fluid_batch(&stream, spec, &prep, &d_dz, &d_pwr, cfg, hc_ref)?;
        let pin_ref = scale_vecs
            .as_ref()
            .map(|v| (v.1.as_slice(), v.2.as_slice(), v.3));
        let (d_favg, d_fmax, d_ci, d_co) = self.launch_pin_tdma_batch(
            &stream,
            spec,
            n_sa,
            prep.delta_gap_m,
            (&d_dz, &d_pwr, &d_t_sub, &d_hconv),
            cfg,
            pin_ref,
        )?;
        let sub_nodes = n_sa * g.n_sub * nz;
        let pin_nodes = n_sa * g.n_pins * nz;
        Ok(GpuSubchannelBatchOut {
            n_sa,
            h_na_sub_j_kg: stream
                .clone_dtoh(&d_h_sub)
                .map_err(|e| SolverErr::InvalidInput(format!("sub dtoh h: {e:?}")))?,
            t_na_sub_k: stream
                .clone_dtoh(&d_t_sub)
                .map_err(|e| SolverErr::InvalidInput(format!("sub dtoh t: {e:?}")))?,
            t_fuel_avg_pin_k: stream
                .clone_dtoh(&d_favg)
                .map_err(|e| SolverErr::InvalidInput(format!("sub dtoh favg: {e:?}")))?,
            t_fuel_max_pin_k: stream
                .clone_dtoh(&d_fmax)
                .map_err(|e| SolverErr::InvalidInput(format!("sub dtoh fmax: {e:?}")))?,
            t_clad_in_pin_k: stream
                .clone_dtoh(&d_ci)
                .map_err(|e| SolverErr::InvalidInput(format!("sub dtoh ci: {e:?}")))?,
            t_clad_out_pin_k: stream
                .clone_dtoh(&d_co)
                .map_err(|e| SolverErr::InvalidInput(format!("sub dtoh co: {e:?}")))?,
            bytes_moved: (sub_nodes * 2 + pin_nodes * 5) * 8,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "batched fluid kernel launcher takes specification, host inputs, device slices, and optional scales"
    )]
    fn launch_fluid_batch(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        spec: &SubchannelAssemblySpec,
        prep: &BatchHostInputs,
        d_dz: &cudarc::driver::CudaSlice<f64>,
        d_pwr: &cudarc::driver::CudaSlice<f64>,
        cfg: &SubchannelConfig,
        h_conv_scale_sa: Option<&[f64]>,
    ) -> Result<FluidBatchSlices, SolverErr> {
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

        let sub_nodes = n_sa * g.n_sub * nz;
        let mut d_h_sub = stream
            .alloc_zeros::<f64>(sub_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("sub alloc h: {e:?}")))?;
        let mut d_t_sub = stream
            .alloc_zeros::<f64>(sub_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("sub alloc t: {e:?}")))?;
        let mut d_hconv = stream
            .alloc_zeros::<f64>(n_sa * nz)
            .map_err(|e| SolverErr::InvalidInput(format!("sub alloc hconv: {e:?}")))?;

        let (n_sa_i, n_sub_i, nz_i, n_pins_i) = (
            i32::try_from(n_sa).map_err(|_| SolverErr::InvalidInput("n_sa".to_owned()))?,
            shmem_subchannels(g.n_sub)?,
            i32::try_from(nz).map_err(|_| SolverErr::InvalidInput("nz".to_owned()))?,
            i32::try_from(g.n_pins).map_err(|_| SolverErr::InvalidInput("n_pins".to_owned()))?,
        );
        let (en_mix, en_sw, en_cond) = (
            i32::from(cfg.enable_wire_mixing),
            i32::from(cfg.enable_edge_swirl),
            i32::from(cfg.enable_conduction),
        );
        let fluid_cfg = cudarc::driver::LaunchConfig {
            grid_dim: (
                u32::try_from(n_sa).map_err(|_| SolverErr::InvalidInput("grid n_sa".to_owned()))?,
                1,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = if d_hc_scale.is_some() {
            &self.lib.subchannel_axial_march_scaled_block_f64
        } else {
            &self.lib.subchannel_axial_march_block_f64
        };
        #[allow(
            unsafe_code,
            reason = "1 block per SA over bounded shared memory and disjoint SoA fluid output slices"
        )]
        unsafe {
            let mut builder = stream.launch_builder(func);
            builder
                .arg(&n_sa_i)
                .arg(&n_sub_i)
                .arg(&nz_i)
                .arg(&g.d_h_m[0])
                .arg(&g.bundle.a_flow_m2)
                .arg(&g.bundle.d_h_m)
                .arg(&g.bundle.p_over_d)
                .arg(&nusselt_mode)
                .arg(&const_h)
                .arg(&d_adj_rp)
                .arg(&d_adj_ci)
                .arg(&d_gap_d)
                .arg(&d_gw)
                .arg(&d_sw)
                .arg(&d_sp_rp)
                .arg(&d_sp_ci)
                .arg(&d_sp_w)
                .arg(&n_pins_i)
                .arg(d_dz)
                .arg(d_pwr)
                .arg(&d_msub)
                .arg(&d_mix)
                .arg(&d_tin)
                .arg(&en_mix)
                .arg(&en_sw)
                .arg(&en_cond)
                .arg(&cfg.layer_tol_rel);
            builder.arg(&mut d_h_sub);
            builder.arg(&mut d_t_sub);
            builder.arg(&mut d_hconv);
            if let Some(ref d_hc) = d_hc_scale {
                builder.arg(d_hc);
            }
            builder
                .launch(fluid_cfg)
                .map_err(|e| SolverErr::InvalidInput(format!("sub fluid launch: {e:?}")))?;
        }
        Ok((d_h_sub, d_t_sub, d_hconv))
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "batched pin TDMA launcher uploads CSR topology and dispatches nominal or scaled kernel"
    )]
    fn launch_pin_tdma_batch(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        spec: &SubchannelAssemblySpec,
        n_sa: usize,
        delta_gap_m: f64,
        dev_in: (
            &cudarc::driver::CudaSlice<f64>,
            &cudarc::driver::CudaSlice<f64>,
            &cudarc::driver::CudaSlice<f64>,
            &cudarc::driver::CudaSlice<f64>,
        ),
        cfg: &SubchannelConfig,
        pin_scales: Option<(&[f64], &[f64], bool)>,
    ) -> Result<PinTdmaSlices, SolverErr> {
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        let nr = spec.pin_mesh.geom.n_radial();
        let nf = spec.pin_mesh.geom.n_fuel;
        let (d_dz, d_pwr, d_t_sub, d_hconv) = dev_in;
        let pin_nodes = n_sa * g.n_pins * nz;
        let mut d_favg = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("sub alloc favg: {e:?}")))?;
        let mut d_fmax = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("sub alloc fmax: {e:?}")))?;
        let mut d_ci = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("sub alloc ci: {e:?}")))?;
        let mut d_co = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("sub alloc co: {e:?}")))?;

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
            i32::try_from(n_sa).map_err(|_| SolverErr::InvalidInput("n_sa".to_owned()))?,
            shmem_subchannels(g.n_sub)?,
            i32::try_from(nz).map_err(|_| SolverErr::InvalidInput("nz".to_owned()))?,
            i32::try_from(g.n_pins).map_err(|_| SolverErr::InvalidInput("n_pins".to_owned()))?,
        );
        let (nr_i, nf_i, max_pic_i) = (
            i32::try_from(nr).map_err(|_| SolverErr::InvalidInput("nr".to_owned()))?,
            i32::try_from(nf).map_err(|_| SolverErr::InvalidInput("nf".to_owned()))?,
            i32::try_from(cfg.pin_cfg.max_picard_iters)
                .map_err(|_| SolverErr::InvalidInput("max_picard".to_owned()))?,
        );
        let x_stoich = 2.0 - spec.fuel.om_ratio;
        let pin_grid = crate::kernels::checked_grid_1d(n_sa * g.n_pins, 128)?;
        let pin_cfg = cudarc::driver::LaunchConfig {
            grid_dim: (pin_grid, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = if d_pin_scales.is_some() {
            &self.lib.subchannel_pin_tdma_scaled_f64
        } else {
            &self.lib.subchannel_pin_tdma_f64
        };
        #[allow(
            unsafe_code,
            reason = "1 thread per (sa, pin) across C29-checked grid and disjoint pin output slices"
        )]
        unsafe {
            let mut builder = stream.launch_builder(func);
            builder
                .arg(&n_sa_i)
                .arg(&n_pins_i)
                .arg(&n_sub_i)
                .arg(&nz_i)
                .arg(&nr_i)
                .arg(&nf_i)
                .arg(&spec.pin_mesh.geom.r_fo_m)
                .arg(&spec.pin_mesh.geom.r_ci_m)
                .arg(&spec.pin_mesh.geom.r_co_m)
                .arg(&spec.pin_mesh.area_fuel)
                .arg(&delta_gap_m)
                .arg(&x_stoich)
                .arg(&spec.fuel.porosity)
                .arg(&spec.fuel.burnup_gwd_thm)
                .arg(&cfg.pin_cfg.picard_tol_k)
                .arg(&max_pic_i)
                .arg(&d_ps_rp)
                .arg(&d_ps_ci)
                .arg(&d_ps_w)
                .arg(&d_s_area)
                .arg(&d_s_dr)
                .arg(&d_f_r)
                .arg(d_dz)
                .arg(d_pwr)
                .arg(d_t_sub)
                .arg(d_hconv);
            builder.arg(&mut d_favg);
            builder.arg(&mut d_fmax);
            builder.arg(&mut d_ci);
            builder.arg(&mut d_co);
            if let Some((ref d_kf, ref d_hg, ref hold_i)) = d_pin_scales {
                builder.arg(d_kf);
                builder.arg(d_hg);
                builder.arg(hold_i);
            }
            builder
                .launch(pin_cfg)
                .map_err(|e| SolverErr::InvalidInput(format!("sub pin launch: {e:?}")))?;
        }
        Ok((d_favg, d_fmax, d_ci, d_co))
    }

    /// Benchmarks subchannel fluid march (`subchannel_axial_march_block_f64`) and radial pin
    /// `TDMA` (`subchannel_pin_tdma_f64`) separately using `CU_EVENT_DEFAULT` timing events.
    /// Returns `(fluid_samples_ms, tdma_samples_ms, fluid_bytes, tdma_bytes)`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] on length mismatches or CUDA timing errors.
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
    ) -> Result<(Vec<f64>, Vec<f64>, usize, usize), SolverErr> {
        let n_sa = mdot_sa.len();
        let g = &spec.graph;
        let nz = spec.dz_m.len();
        if n_sa == 0 || t_in_sa_k.len() != n_sa || pin_power_flat_w.len() != n_sa * g.n_pins * nz {
            return Err(SolverErr::InvalidInput(
                "bench_homogeneous_batch_split slice mismatch".to_owned(),
            ));
        }
        let prep = prepare_subchannel_batch_inputs(spec, mdot_sa, t_in_sa_k, p_out_pa)?;
        let stream = self.rt.context().default_stream();
        let d_dz = htod_slice(&stream, &spec.dz_m, "dz")?;
        let d_pwr = htod_slice(&stream, pin_power_flat_w, "pwr")?;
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
            .map_err(|e| SolverErr::InvalidInput(format!("bench sub h: {e:?}")))?;
        let mut d_t_sub = stream
            .alloc_zeros::<f64>(sub_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("bench sub t: {e:?}")))?;
        let mut d_hconv = stream
            .alloc_zeros::<f64>(n_sa * nz)
            .map_err(|e| SolverErr::InvalidInput(format!("bench sub hconv: {e:?}")))?;

        let (n_sa_i, n_sub_i, nz_i, n_pins_i) = (
            i32::try_from(n_sa).map_err(|_| SolverErr::InvalidInput("n_sa".to_owned()))?,
            shmem_subchannels(g.n_sub)?,
            i32::try_from(nz).map_err(|_| SolverErr::InvalidInput("nz".to_owned()))?,
            i32::try_from(g.n_pins).map_err(|_| SolverErr::InvalidInput("n_pins".to_owned()))?,
        );
        let (en_mix, en_sw, en_cond) = (
            i32::from(cfg.enable_wire_mixing),
            i32::from(cfg.enable_edge_swirl),
            i32::from(cfg.enable_conduction),
        );
        let fluid_cfg = cudarc::driver::LaunchConfig {
            grid_dim: (
                u32::try_from(n_sa).map_err(|_| SolverErr::InvalidInput("grid n_sa".to_owned()))?,
                1,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let fluid_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            #[allow(
                unsafe_code,
                reason = "benchmarking isolated subchannel fluid march kernel over preallocated buffers"
            )]
            unsafe {
                cudarc::driver::PushKernelArg::arg(
                    cudarc::driver::PushKernelArg::arg(
                        cudarc::driver::PushKernelArg::arg(
                            stream
                                .launch_builder(&self.lib.subchannel_axial_march_block_f64)
                                .arg(&n_sa_i)
                                .arg(&n_sub_i)
                                .arg(&nz_i)
                                .arg(&g.d_h_m[0])
                                .arg(&g.bundle.a_flow_m2)
                                .arg(&g.bundle.d_h_m)
                                .arg(&g.bundle.p_over_d)
                                .arg(&nusselt_mode)
                                .arg(&const_h)
                                .arg(&d_adj_rp)
                                .arg(&d_adj_ci)
                                .arg(&d_gap_d)
                                .arg(&d_gw)
                                .arg(&d_sw)
                                .arg(&d_sp_rp)
                                .arg(&d_sp_ci)
                                .arg(&d_sp_w)
                                .arg(&n_pins_i)
                                .arg(&d_dz)
                                .arg(&d_pwr)
                                .arg(&d_msub)
                                .arg(&d_mix)
                                .arg(&d_tin)
                                .arg(&en_mix)
                                .arg(&en_sw)
                                .arg(&en_cond)
                                .arg(&cfg.layer_tol_rel),
                            &mut d_h_sub,
                        ),
                        &mut d_t_sub,
                    ),
                    &mut d_hconv,
                )
                .launch(fluid_cfg)
                .map_err(|e| SolverErr::InvalidInput(format!("bench fluid launch: {e:?}")))?;
            }
            Ok(())
        })?;

        let nr = spec.pin_mesh.geom.n_radial();
        let nf = spec.pin_mesh.geom.n_fuel;
        let (nr_i, nf_i, max_pic_i) = (
            i32::try_from(nr).map_err(|_| SolverErr::InvalidInput("nr".to_owned()))?,
            i32::try_from(nf).map_err(|_| SolverErr::InvalidInput("nf".to_owned()))?,
            i32::try_from(cfg.pin_cfg.max_picard_iters)
                .map_err(|_| SolverErr::InvalidInput("max_picard".to_owned()))?,
        );
        let d_ps_rp = htod_slice(&stream, &g.pin_sub_row_ptr, "ps_rp")?;
        let d_ps_ci = htod_slice(&stream, &g.pin_sub_col_idx, "ps_ci")?;
        let d_ps_w = htod_slice(&stream, &g.pin_sub_weight, "ps_w")?;
        let d_s_area = htod_slice(&stream, &spec.pin_mesh.area, "s_area")?;
        let d_s_dr = htod_slice(&stream, &spec.pin_mesh.dr, "s_dr")?;
        let d_f_r = htod_slice(&stream, &spec.pin_mesh.r_hi, "f_r")?;
        let mut d_favg = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("bench pin favg: {e:?}")))?;
        let mut d_fmax = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("bench pin fmax: {e:?}")))?;
        let mut d_ci = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("bench pin ci: {e:?}")))?;
        let mut d_co = stream
            .alloc_zeros::<f64>(pin_nodes)
            .map_err(|e| SolverErr::InvalidInput(format!("bench pin co: {e:?}")))?;
        let x_stoich = 2.0 - spec.fuel.om_ratio;
        let pin_cfg = cudarc::driver::LaunchConfig {
            grid_dim: (crate::kernels::checked_grid_1d(n_sa * g.n_pins, 128)?, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let tdma_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            #[allow(
                unsafe_code,
                reason = "benchmarking isolated pin TDMA kernel over preallocated buffers"
            )]
            unsafe {
                cudarc::driver::PushKernelArg::arg(
                    cudarc::driver::PushKernelArg::arg(
                        cudarc::driver::PushKernelArg::arg(
                            cudarc::driver::PushKernelArg::arg(
                                stream
                                    .launch_builder(&self.lib.subchannel_pin_tdma_f64)
                                    .arg(&n_sa_i)
                                    .arg(&n_pins_i)
                                    .arg(&n_sub_i)
                                    .arg(&nz_i)
                                    .arg(&nr_i)
                                    .arg(&nf_i)
                                    .arg(&spec.pin_mesh.geom.r_fo_m)
                                    .arg(&spec.pin_mesh.geom.r_ci_m)
                                    .arg(&spec.pin_mesh.geom.r_co_m)
                                    .arg(&spec.pin_mesh.area_fuel)
                                    .arg(&prep.delta_gap_m)
                                    .arg(&x_stoich)
                                    .arg(&spec.fuel.porosity)
                                    .arg(&spec.fuel.burnup_gwd_thm)
                                    .arg(&cfg.pin_cfg.picard_tol_k)
                                    .arg(&max_pic_i)
                                    .arg(&d_ps_rp)
                                    .arg(&d_ps_ci)
                                    .arg(&d_ps_w)
                                    .arg(&d_s_area)
                                    .arg(&d_s_dr)
                                    .arg(&d_f_r)
                                    .arg(&d_dz)
                                    .arg(&d_pwr)
                                    .arg(&d_t_sub)
                                    .arg(&d_hconv),
                                &mut d_favg,
                            ),
                            &mut d_fmax,
                        ),
                        &mut d_ci,
                    ),
                    &mut d_co,
                )
                .launch(pin_cfg)
                .map_err(|e| SolverErr::InvalidInput(format!("bench pin launch: {e:?}")))?;
            }
            Ok(())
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

/// Validates per-SA UQ closure multiplier vectors for scaled Tier 2b GPU TH launches.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on length mismatch or non-finite / non-positive scale.
pub fn validate_sa_closures(closures_sa: &[ClosureScales], n_sa: usize) -> Result<(), SolverErr> {
    if n_sa == 0 || closures_sa.len() != n_sa {
        return Err(SolverErr::InvalidInput(format!(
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
                return Err(SolverErr::InvalidInput(format!(
                    "SA {sa} non-positive/non-finite {name} scale {val}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let gib = f64::from(u32::try_from(bytes).unwrap()) / (1024.0 * 1024.0 * 1024.0);
        assert!(
            gib > 0.1 && gib < 2.0,
            "unexpected Tier 2b SoA size: {gib:.3} GiB"
        );
    }
}
