// SPDX-License-Identifier: MIT

//! Device primitives of the coarse node eigensolver ([`CoarseLinAlg`], `cmfd_resident.cu`).
//!
//! One kernel per primitive, launched through [`CheckedLaunch`]; the module is compiled without
//! FMA contraction, so every primitive equals [`atome_neutronics::HostCoarseLinAlg`] bit for bit
//! and a whole device coarse solve equals its host mirror (checked by the GPU tests).

use std::sync::Arc;

use crate::CudaError;
use atome_kernel::launch::{i32_count, i64_count, reduce_launch_grid};
use atome_neutronics::{
    COARSE_REDUCE_MAX_BLOCKS, CoarseLinAlg, CoarseSlot, CoarseSystem,
    validate_coarse_system,
};
use cudarc::driver::{CudaSlice, CudaStream};

use crate::kernels::{GpuKernelLibrary, checked_grid_1d};
use crate::launch::CheckedLaunch;

// - constants section                                                                - //

/// Threads per block for multi-block coarse kernel launches.
const BLOCK: u32 = 256;

/// Upper node count for the single-block persistent coarse `BiCGSTAB` kernel (`launch(1, 256)`).
///
/// Above this threshold, a single CUDA block starves all remaining SMs (e.g. 1/108 of an A100 on
/// 36,760-node full-core `spx33g` coarse systems, causing a 7.3x slowdown: 1.853 s vs 0.255 s);
/// larger coarse systems dispatch the fused multi-block device-scalar `BiCGSTAB` kernels.
const PERSISTENT_1BLOCK_MAX_NODES: usize = 4_096;
/// Initial iterations launched per host status read in multi-block coarse `BiCGSTAB`.
const MULTIBLOCK_BICG_INIT_BATCH: usize = 2;
/// Upper cap on the doubling batch size in multi-block coarse `BiCGSTAB`.
const MULTIBLOCK_BICG_MAX_BATCH: usize = 16;

/// Whether the fused multi-block device-scalar coarse `BiCGSTAB` path is enabled
/// (`ATOME_GPU_COARSE_MULTIBLOCK=0` falls back to host-driven `CoarseLinAlg`).
fn multiblock_coarse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATOME_GPU_COARSE_MULTIBLOCK").map_or(true, |v| v.trim() != "0")
    })
}

// - enumerations section                                                             - //

/// Selection policy for the single-CTA persistent `BiCGSTAB` kernel (`ATOME_GPU_COARSE_PERSISTENT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PersistentCoarseMode {
    Disabled,
    Auto,
    Forced,
}

impl PersistentCoarseMode {
    // constructors
    /// Parses `ATOME_GPU_COARSE_PERSISTENT` (`0`/`false`/`off`/`no`, `force`/`always`, or auto).
    fn from_env_str(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some("0" | "false" | "off" | "no") => Self::Disabled,
            Some("force" | "always") => Self::Forced,
            _ => Self::Auto,
        }
    }

    /// Returns whether the single-CTA kernel should handle a coarse system with `n_nodes` nodes.
    #[must_use]
    const fn allows(self, n_nodes: usize) -> bool {
        match self {
            Self::Disabled => false,
            Self::Auto => n_nodes <= PERSISTENT_1BLOCK_MAX_NODES,
            Self::Forced => true,
        }
    }
}

// - functions section                                                                - //

/// Formats a CUDA driver or launch failure as [`CudaError::Device`].
fn dev_err(what: &str, e: impl std::fmt::Debug) -> CudaError {
    CudaError::Device(format!("device coarse solver {what}: {e:?}"))
}

/// Converts CSR index slices from `u32` to the CUDA kernels' signed `int` representation.
fn to_i32(src: &[u32], what: &str) -> Result<Vec<i32>, CudaError> {
    src.iter()
        .map(|&v| {
            i32::try_from(v).map_err(|_| {
                CudaError::InvalidInput(format!(
                    "device coarse {what} index {v} exceeds int"
                ))
            })
        })
        .collect()
}

// - structures section                                                               - //

/// Device buffers of the coarse solver for `n` nodes and `nnz` operator entries.
pub(crate) struct DeviceCoarseBuffers {
    n: usize,
    nnz: usize,
    n_i: i32,
    n_l: i64,
    host_indptr: Vec<u32>,
    host_indices: Vec<u32>,
    indptr: CudaSlice<i32>,
    indices: CudaSlice<i32>,
    values: CudaSlice<f64>,
    diag: CudaSlice<f64>,
    diag_f: CudaSlice<f64>,
    slots: Vec<CudaSlice<f64>>,
    part: CudaSlice<f64>,
    host_part: Vec<f64>,
    status: CudaSlice<i32>,
    /// Device scalars `[rho, alpha, omega, abs_tol, breakdown, state, iters, b_norm, early_s, beta]`.
    scalars: CudaSlice<f64>,
    /// Single arrival ticket for multi-block `coarse_dot3_last_block`.
    ticket: CudaSlice<i32>,
}

impl DeviceCoarseBuffers {
    // constructors
    /// Allocates the buffers (the CSR pattern is uploaded by the first load).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if a count does not fit a kernel `int` or an allocation
    /// fails.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        n: usize,
        nnz: usize,
    ) -> Result<Self, CudaError> {
        let n_i = i32_count(n).ok_or_else(|| {
            CudaError::InvalidInput("coarse node count exceeds int".into())
        })?;
        let _ = i32_count(nnz)
            .ok_or_else(|| CudaError::InvalidInput("coarse nnz exceeds int".into()))?;
        let n_l = i64_count(n).ok_or_else(|| {
            CudaError::InvalidInput("coarse node count exceeds long".into())
        })?;
        let f = |len: usize, what: &str| {
            stream
                .alloc_zeros::<f64>(len.max(1))
                .map_err(|e| dev_err(what, e))
        };
        let i = |len: usize, what: &str| {
            stream
                .alloc_zeros::<i32>(len.max(1))
                .map_err(|e| dev_err(what, e))
        };
        let mut slots = Vec::with_capacity(CoarseSlot::COUNT);
        for _ in 0..CoarseSlot::COUNT {
            slots.push(f(n, "slot")?);
        }
        Ok(Self {
            n,
            nnz,
            n_i,
            n_l,
            host_indptr: Vec::new(),
            host_indices: Vec::new(),
            indptr: i(n + 1, "indptr")?,
            indices: i(nnz, "indices")?,
            values: f(nnz, "values")?,
            diag: f(n, "diag")?,
            diag_f: f(n, "diag_f")?,
            slots,
            part: f(3 * COARSE_REDUCE_MAX_BLOCKS, "partials")?,
            host_part: vec![0.0_f64; 3 * COARSE_REDUCE_MAX_BLOCKS],
            status: i(2, "bicgstab status")?,
            scalars: f(10, "bicgstab scalars")?,
            ticket: i(1, "bicgstab ticket")?,
        })
    }

    /// Whether the buffers hold a problem of this size.
    pub(crate) fn fits(&self, n: usize, nnz: usize) -> bool {
        self.n == n && self.nnz == nnz
    }
}

/// [`CoarseLinAlg`] on the device for the duration of one coarse solve.
pub(crate) struct DeviceCoarseLinAlg<'a> {
    pub(crate) lib: &'a GpuKernelLibrary,
    pub(crate) stream: &'a Arc<CudaStream>,
    pub(crate) b: &'a mut DeviceCoarseBuffers,
    /// Host-device bytes moved (statistics).
    pub(crate) bytes: &'a mut usize,
}

impl DeviceCoarseLinAlg<'_> {
    // functions
    /// Returns the 1D launch grid covering `self.b.n` nodes with [`BLOCK`] threads.
    fn grid(&self) -> Result<u32, CudaError> {
        checked_grid_1d(self.b.n, BLOCK)
    }

    /// Formats a disjoint-borrow failure when two coarse slots refer to the same buffer.
    fn alias(e: impl std::fmt::Debug) -> CudaError {
        CudaError::InvalidInput(format!("device coarse slots aliased: {e:?}"))
    }

    /// Fused multi-block device-scalar right-preconditioned Jacobi `BiCGSTAB` (Track G2):
    /// `5` launches/iter, `0` syncs/iter, `1` tiny status read per doubling batch (`2 -> 16`),
    /// bit-exact with `HostCoarseLinAlg` under `--fmad=false`.
    #[allow(
        clippy::too_many_lines,
        reason = "5-launch multi-block BiCGSTAB loop keeps disjoint slot borrows explicit without extra allocations"
    )]
    fn bicgstab_multiblock(
        &mut self,
        inv_ks: f64,
        b_slot: CoarseSlot,
        x0_slot: CoarseSlot,
        tol: f64,
        max_iter: usize,
    ) -> Result<(bool, usize), atome_neutronics::NeutronicsError> {
        use CoarseSlot::{P, PhiT, R, R0, S, T, V, Y, Z};
        let cap = u32::try_from(COARSE_REDUCE_MAX_BLOCKS).map_err(|_| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "reduction cap exceeds u32".into(),
            )
        })?;
        let grid_red = reduce_launch_grid(self.b.n, cap).ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput("empty reduction cap".into())
        })?;
        // Setup: `phi_t = x0`, `v = A phi_t`, then `r = b - v`, `r0 = p = r`, scalars.
        self.scale_copy(1.0, x0_slot, PhiT)?;
        self.spmv(inv_ks, PhiT, V)?;
        let b = &mut *self.b;
        let (n, nnz) = (b.n, b.nnz);
        {
            let [bs, vs, phit, rs, r0s, ps] = b
                .slots
                .get_disjoint_mut([
                    b_slot.index(),
                    V.index(),
                    PhiT.index(),
                    R.index(),
                    R0.index(),
                    P.index(),
                ])
                .map_err(Self::alias)?;
            CheckedLaunch::new(
                self.stream,
                &self.lib.coarse_bicg_init_r_f64,
                "coarse_bicg_init_r_f64",
            )?
            .int(&b.n_i)
            .real(&tol)
            .src_f64(bs, n)
            .src_f64(vs, n)
            .dst_f64(phit, n)
            .dst_f64(rs, n)
            .dst_f64(r0s, n)
            .dst_f64(ps, n)
            .dst_f64(&mut b.scalars, 10)
            .dst_f64(&mut b.part, 3 * usize::try_from(grid_red).unwrap_or(0))
            .dst_i32(&mut b.ticket, 1)
            .launch(grid_red, BLOCK)?;
        }
        let part_len = 3 * usize::try_from(grid_red).unwrap_or(0);
        let mut h_scalars = [0.0_f64; 10];
        let mut done = 0_usize;
        let mut step_len = MULTIBLOCK_BICG_INIT_BATCH;
        let res = (|| -> Result<(bool, usize), CudaError> {
            while done < max_iter {
                let batch = (max_iter - done).min(step_len);
                for _ in 0..batch {
                    let [rs, vs, ps, ys] = b
                        .slots
                        .get_disjoint_mut([R.index(), V.index(), P.index(), Y.index()])
                        .map_err(Self::alias)?;
                    CheckedLaunch::new(
                        self.stream,
                        &self.lib.coarse_bicg_p_y_f64,
                        "coarse_bicg_p_y_f64",
                    )?
                    .int(&b.n_i)
                    .real(&inv_ks)
                    .src_f64(&b.diag, n)
                    .src_f64(&b.diag_f, n)
                    .src_f64(rs, n)
                    .src_f64(vs, n)
                    .src_f64(&b.scalars, 10)
                    .dst_f64(ps, n)
                    .dst_f64(ys, n)
                    .launch(grid_red, BLOCK)?;

                    let [ys, r0s, vs] = b
                        .slots
                        .get_disjoint_mut([Y.index(), R0.index(), V.index()])
                        .map_err(Self::alias)?;
                    CheckedLaunch::new(
                        self.stream,
                        &self.lib.coarse_bicg_spmv_rv_f64,
                        "coarse_bicg_spmv_rv_f64",
                    )?
                    .int(&b.n_i)
                    .real(&inv_ks)
                    .src_i32(&b.indptr, n + 1)
                    .src_i32(&b.indices, nnz)
                    .src_f64(&b.values, nnz)
                    .src_f64(&b.diag_f, n)
                    .src_f64(ys, n)
                    .src_f64(r0s, n)
                    .dst_f64(vs, n)
                    .dst_f64(&mut b.scalars, 10)
                    .dst_f64(&mut b.part, part_len)
                    .dst_i32(&mut b.ticket, 1)
                    .launch(grid_red, BLOCK)?;

                    let [rs, vs, ss, zs] = b
                        .slots
                        .get_disjoint_mut([R.index(), V.index(), S.index(), Z.index()])
                        .map_err(Self::alias)?;
                    CheckedLaunch::new(
                        self.stream,
                        &self.lib.coarse_bicg_s_z_f64,
                        "coarse_bicg_s_z_f64",
                    )?
                    .int(&b.n_i)
                    .real(&inv_ks)
                    .src_f64(&b.diag, n)
                    .src_f64(&b.diag_f, n)
                    .src_f64(rs, n)
                    .src_f64(vs, n)
                    .src_f64(&b.scalars, 10)
                    .dst_f64(ss, n)
                    .dst_f64(zs, n)
                    .launch(grid_red, BLOCK)?;

                    let [zs, ss, ts] = b
                        .slots
                        .get_disjoint_mut([Z.index(), S.index(), T.index()])
                        .map_err(Self::alias)?;
                    CheckedLaunch::new(
                        self.stream,
                        &self.lib.coarse_bicg_spmv_ts_f64,
                        "coarse_bicg_spmv_ts_f64",
                    )?
                    .int(&b.n_i)
                    .real(&inv_ks)
                    .src_i32(&b.indptr, n + 1)
                    .src_i32(&b.indices, nnz)
                    .src_f64(&b.values, nnz)
                    .src_f64(&b.diag_f, n)
                    .src_f64(zs, n)
                    .src_f64(ss, n)
                    .dst_f64(ts, n)
                    .dst_f64(&mut b.scalars, 10)
                    .dst_f64(&mut b.part, part_len)
                    .dst_i32(&mut b.ticket, 1)
                    .launch(grid_red, BLOCK)?;

                    let [ys, zs, ss, ts, r0s, phit, rs] = b
                        .slots
                        .get_disjoint_mut([
                            Y.index(),
                            Z.index(),
                            S.index(),
                            T.index(),
                            R0.index(),
                            PhiT.index(),
                            R.index(),
                        ])
                        .map_err(Self::alias)?;
                    CheckedLaunch::new(
                        self.stream,
                        &self.lib.coarse_bicg_xr_rho_f64,
                        "coarse_bicg_xr_rho_f64",
                    )?
                    .int(&b.n_i)
                    .src_f64(ys, n)
                    .src_f64(zs, n)
                    .src_f64(ss, n)
                    .src_f64(ts, n)
                    .src_f64(r0s, n)
                    .dst_f64(phit, n)
                    .dst_f64(rs, n)
                    .dst_f64(&mut b.scalars, 10)
                    .dst_f64(&mut b.part, part_len)
                    .dst_i32(&mut b.ticket, 1)
                    .launch(grid_red, BLOCK)?;
                }
                self.stream
                    .memcpy_dtoh(&b.scalars, &mut h_scalars)
                    .map_err(|e| dev_err("bicgstab scalars download", e))?;
                *self.bytes = self.bytes.saturating_add(h_scalars.len() * 8);
                if h_scalars[5] != 0.0 {
                    let max_it_f = atome_kernel::cast::usize_to_f64(max_iter);
                    #[allow(
                        clippy::as_conversions,
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "device iteration counter explicitly clamped into 0..=max_iter"
                    )]
                    let iters = h_scalars[6].clamp(0.0, max_it_f).round() as usize;
                    return Ok(((h_scalars[5] - 1.0).abs() == 0.0, iters));
                }
                done += batch;
                step_len = (step_len * 2).min(MULTIBLOCK_BICG_MAX_BATCH);
            }
            if max_iter == 0 {
                self.stream
                    .memcpy_dtoh(&b.scalars, &mut h_scalars)
                    .map_err(|e| dev_err("bicgstab scalars download", e))?;
                *self.bytes = self.bytes.saturating_add(h_scalars.len() * 8);
                return Ok(((h_scalars[5] - 1.0).abs() == 0.0, 0));
            }
            Ok((false, max_iter))
        })();
        if res.is_err() {
            let _ = self.stream.memset_zeros(&mut b.ticket);
        }
        Ok(res?)
    }
}

impl CoarseLinAlg for DeviceCoarseLinAlg<'_> {
    // required functions
    fn load(
        &mut self,
        sys: &CoarseSystem<'_>,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        validate_coarse_system(sys)?;
        if !self.b.fits(sys.n, sys.indices.len()) {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "device coarse buffers do not match the system size".into(),
            ));
        }
        let b = &mut *self.b;
        if b.host_indptr != sys.indptr || b.host_indices != sys.indices {
            self.stream
                .memcpy_htod(&to_i32(sys.indptr, "indptr")?, &mut b.indptr)
                .map_err(|e| dev_err("indptr upload", e))?;
            self.stream
                .memcpy_htod(&to_i32(sys.indices, "indices")?, &mut b.indices)
                .map_err(|e| dev_err("indices upload", e))?;
            b.host_indptr = sys.indptr.to_vec();
            b.host_indices = sys.indices.to_vec();
            *self.bytes = self
                .bytes
                .saturating_add(4 * (sys.indptr.len() + sys.indices.len()));
        }
        for (src, dst, what) in [
            (sys.values, &mut b.values, "values upload"),
            (sys.diag, &mut b.diag, "diag upload"),
            (sys.diag_f, &mut b.diag_f, "diag_f upload"),
        ] {
            self.stream
                .memcpy_htod(src, dst)
                .map_err(|e| dev_err(what, e))?;
        }
        self.stream
            .memcpy_htod(sys.phi_init, &mut b.slots[CoarseSlot::Phi.index()])
            .map_err(|e| dev_err("phi upload", e))?;
        *self.bytes = self
            .bytes
            .saturating_add(8 * (sys.values.len() + 3 * sys.n));
        Ok(())
    }

    fn spmv(
        &mut self,
        inv_ks: f64,
        x: CoarseSlot,
        y: CoarseSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let grid = self.grid()?;
        let b = &mut *self.b;
        let (n, nnz) = (b.n, b.nnz);
        let [xs, ys] = b
            .slots
            .get_disjoint_mut([x.index(), y.index()])
            .map_err(Self::alias)?;
        CheckedLaunch::new(self.stream, &self.lib.coarse_spmv_f64, "coarse_spmv_f64")?
            .int(&b.n_i)
            .src_i32(&b.indptr, n + 1)
            .src_i32(&b.indices, nnz)
            .src_f64(&b.values, nnz)
            .src_f64(&b.diag_f, n)
            .real(&inv_ks)
            .src_f64(xs, n)
            .dst_f64(ys, n)
            .launch(grid, BLOCK)
            .map_err(Into::into)
    }

    fn jacobi(
        &mut self,
        inv_ks: f64,
        r: CoarseSlot,
        z: CoarseSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let grid = self.grid()?;
        let b = &mut *self.b;
        let n = b.n;
        let [rs, zs] = b
            .slots
            .get_disjoint_mut([r.index(), z.index()])
            .map_err(Self::alias)?;
        CheckedLaunch::new(
            self.stream,
            &self.lib.coarse_jacobi_f64,
            "coarse_jacobi_f64",
        )?
        .int(&b.n_i)
        .src_f64(&b.diag, n)
        .src_f64(&b.diag_f, n)
        .real(&inv_ks)
        .src_f64(rs, n)
        .dst_f64(zs, n)
        .launch(grid, BLOCK)
        .map_err(Into::into)
    }

    fn apply_f(
        &mut self,
        x: CoarseSlot,
        y: CoarseSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let grid = self.grid()?;
        let b = &mut *self.b;
        let n = b.n;
        let [xs, ys] = b
            .slots
            .get_disjoint_mut([x.index(), y.index()])
            .map_err(Self::alias)?;
        CheckedLaunch::new(
            self.stream,
            &self.lib.coarse_diag_mul_f64,
            "coarse_diag_mul_f64",
        )?
        .int(&b.n_i)
        .src_f64(&b.diag_f, n)
        .src_f64(xs, n)
        .dst_f64(ys, n)
        .launch(grid, BLOCK)
        .map_err(Into::into)
    }

    fn axpby(
        &mut self,
        a: f64,
        x: CoarseSlot,
        bcoef: f64,
        y: CoarseSlot,
        out: CoarseSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let grid = self.grid()?;
        let b = &mut *self.b;
        let n = b.n;
        if x == out || y == out {
            return Err(Self::alias("axpby output aliases an input").into());
        }
        let launch = CheckedLaunch::new(
            self.stream,
            &self.lib.coarse_axpby_f64,
            "coarse_axpby_f64",
        )?;
        if x == y {
            let [xs, os] = b
                .slots
                .get_disjoint_mut([x.index(), out.index()])
                .map_err(Self::alias)?;
            let xs: &CudaSlice<f64> = xs;
            launch
                .int(&b.n_i)
                .real(&a)
                .src_f64(xs, n)
                .real(&bcoef)
                .src_f64(xs, n)
                .dst_f64(os, n)
                .launch(grid, BLOCK)
                .map_err(Into::into)
        } else {
            let [xs, ys, os] = b
                .slots
                .get_disjoint_mut([x.index(), y.index(), out.index()])
                .map_err(Self::alias)?;
            launch
                .int(&b.n_i)
                .real(&a)
                .src_f64(xs, n)
                .real(&bcoef)
                .src_f64(ys, n)
                .dst_f64(os, n)
                .launch(grid, BLOCK)
                .map_err(Into::into)
        }
    }

    fn axpy(
        &mut self,
        a: f64,
        y: CoarseSlot,
        x: CoarseSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let grid = self.grid()?;
        let b = &mut *self.b;
        let n = b.n;
        let [ys, xs] = b
            .slots
            .get_disjoint_mut([y.index(), x.index()])
            .map_err(Self::alias)?;
        CheckedLaunch::new(self.stream, &self.lib.coarse_axpy_f64, "coarse_axpy_f64")?
            .int(&b.n_i)
            .real(&a)
            .src_f64(ys, n)
            .dst_f64(xs, n)
            .launch(grid, BLOCK)
            .map_err(Into::into)
    }

    fn bicg_xr(
        &mut self,
        alpha: f64,
        omega: f64,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        use CoarseSlot::{PhiT, R, S, T, Y, Z};
        let grid = self.grid()?;
        let b = &mut *self.b;
        let n = b.n;
        let [ys, zs, ss, ts, xs, rs] = b
            .slots
            .get_disjoint_mut([
                Y.index(),
                Z.index(),
                S.index(),
                T.index(),
                PhiT.index(),
                R.index(),
            ])
            .map_err(Self::alias)?;
        CheckedLaunch::new(
            self.stream,
            &self.lib.coarse_bicg_xr_f64,
            "coarse_bicg_xr_f64",
        )?
        .int(&b.n_i)
        .real(&alpha)
        .real(&omega)
        .src_f64(ys, n)
        .src_f64(zs, n)
        .src_f64(ss, n)
        .src_f64(ts, n)
        .dst_f64(xs, n)
        .dst_f64(rs, n)
        .launch(grid, BLOCK)
        .map_err(Into::into)
    }

    fn bicg_p(
        &mut self,
        beta: f64,
        omega: f64,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        use CoarseSlot::{P, R, V};
        let grid = self.grid()?;
        let b = &mut *self.b;
        let n = b.n;
        let [rs, vs, ps] = b
            .slots
            .get_disjoint_mut([R.index(), V.index(), P.index()])
            .map_err(Self::alias)?;
        CheckedLaunch::new(
            self.stream,
            &self.lib.coarse_bicg_p_f64,
            "coarse_bicg_p_f64",
        )?
        .int(&b.n_i)
        .real(&beta)
        .real(&omega)
        .src_f64(rs, n)
        .src_f64(vs, n)
        .dst_f64(ps, n)
        .launch(grid, BLOCK)
        .map_err(Into::into)
    }

    fn dot3(
        &mut self,
        a: CoarseSlot,
        bslot: CoarseSlot,
    ) -> Result<[f64; 3], atome_neutronics::NeutronicsError> {
        let b = &mut *self.b;
        let n = b.n;
        let cap = u32::try_from(COARSE_REDUCE_MAX_BLOCKS).map_err(|_| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "reduction cap exceeds u32".into(),
            )
        })?;
        let grid = reduce_launch_grid(n, cap).ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput("empty reduction cap".into())
        })?;
        let g = usize::try_from(grid).map_err(|_| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "reduction grid exceeds usize".into(),
            )
        })?;
        CheckedLaunch::new(
            self.stream,
            &self.lib.cmfd_dot3_partials_f64,
            "cmfd_dot3_partials_f64",
        )?
        .long(&b.n_l)
        .src_f64(&b.slots[a.index()], n)
        .src_f64(&b.slots[bslot.index()], n)
        .dst_f64(&mut b.part, 3 * g)
        .launch(grid, BLOCK)?;
        self.stream
            .memcpy_dtoh(&b.part.slice(..3 * g), &mut b.host_part[..3 * g])
            .map_err(|e| dev_err("partials download", e))?;
        *self.bytes = self.bytes.saturating_add(24 * g);
        // `cmfd_dot3_partials_f64` packs `[a.a, a.b, b.b]` per block; sum in block order to match
        // `HostCoarseLinAlg` bit for bit.
        let mut s = [0.0_f64; 3];
        for blk in b.host_part[..3 * g].as_chunks::<3>().0 {
            s[0] += blk[0];
            s[1] += blk[1];
            s[2] += blk[2];
        }
        Ok(s)
    }

    fn scale_copy(
        &mut self,
        alpha: f64,
        src: CoarseSlot,
        dst: CoarseSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let grid = self.grid()?;
        let b = &mut *self.b;
        let n = b.n;
        let [ss, ds] = b
            .slots
            .get_disjoint_mut([src.index(), dst.index()])
            .map_err(Self::alias)?;
        CheckedLaunch::new(
            self.stream,
            &self.lib.cmfd_scale_copy_f64,
            "cmfd_scale_copy_f64",
        )?
        .long(&b.n_l)
        .real(&alpha)
        .src_f64(ss, n)
        .dst_f64(ds, n)
        .launch(grid, BLOCK)
        .map_err(Into::into)
    }

    fn scale(
        &mut self,
        alpha: f64,
        x: CoarseSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let grid = self.grid()?;
        let b = &mut *self.b;
        let n = b.n;
        CheckedLaunch::new(self.stream, &self.lib.cmfd_scale_f64, "cmfd_scale_f64")?
            .long(&b.n_l)
            .real(&alpha)
            .dst_f64(&mut b.slots[x.index()], n)
            .launch(grid, BLOCK)
            .map_err(Into::into)
    }

    fn read(
        &mut self,
        slot: CoarseSlot,
        out: &mut [f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        if out.len() != self.b.n {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(
                "device coarse read length mismatch".into(),
            ));
        }
        self.stream
            .memcpy_dtoh(&self.b.slots[slot.index()], out)
            .map_err(|e| dev_err("slot download", e))?;
        *self.bytes = self.bytes.saturating_add(8 * out.len());
        Ok(())
    }

    fn bicgstab_fused(
        &mut self,
        inv_ks: f64,
        b_slot: CoarseSlot,
        x0_slot: CoarseSlot,
        tol: f64,
        max_iter: usize,
    ) -> Result<Option<(bool, usize)>, atome_neutronics::NeutronicsError> {
        use CoarseSlot::{P, PhiT, R, R0, S, T, V, Y, Z};
        static PERSISTENT_MODE: std::sync::OnceLock<PersistentCoarseMode> =
            std::sync::OnceLock::new();
        let mode = *PERSISTENT_MODE.get_or_init(|| {
            let env = std::env::var("ATOME_GPU_COARSE_PERSISTENT").ok();
            PersistentCoarseMode::from_env_str(env.as_deref())
        });
        let n = self.b.n;
        if !mode.allows(n) {
            if multiblock_coarse_enabled() {
                return Ok(Some(
                    self.bicgstab_multiblock(inv_ks, b_slot, x0_slot, tol, max_iter)?,
                ));
            }
            return Ok(None);
        }
        let b = &mut *self.b;
        let nnz = b.nnz;
        let cap = u32::try_from(COARSE_REDUCE_MAX_BLOCKS).map_err(|_| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "reduction cap exceeds u32".into(),
            )
        })?;
        let vblocks_u = reduce_launch_grid(n, cap).ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput("empty reduction cap".into())
        })?;
        let n_vblocks = i32::try_from(vblocks_u).map_err(|_| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "n_vblocks exceeds i32".into(),
            )
        })?;
        let max_iter_i = i32_count(max_iter).ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput("max_iter exceeds i32".into())
        })?;
        // Read-only inputs `b_slot` and `x0_slot` may alias each other; both must stay disjoint
        // from the 9 mutable scratch/output slots.
        let launch = CheckedLaunch::new(
            self.stream,
            &self.lib.coarse_bicgstab_1block_f64,
            "coarse_bicgstab_1block_f64",
        )?
        .int(&b.n_i)
        .int(&n_vblocks)
        .real(&inv_ks)
        .real(&tol)
        .int(&max_iter_i)
        .src_i32(&b.indptr, n + 1)
        .src_i32(&b.indices, nnz)
        .src_f64(&b.values, nnz)
        .src_f64(&b.diag, n)
        .src_f64(&b.diag_f, n);
        if b_slot == x0_slot {
            let [bx, phit, rs, r0s, ps, ys, vs, ss, zs, ts] = b
                .slots
                .get_disjoint_mut([
                    b_slot.index(),
                    PhiT.index(),
                    R.index(),
                    R0.index(),
                    P.index(),
                    Y.index(),
                    V.index(),
                    S.index(),
                    Z.index(),
                    T.index(),
                ])
                .map_err(Self::alias)?;
            let bx: &CudaSlice<f64> = bx;
            launch
                .src_f64(bx, n)
                .src_f64(bx, n)
                .dst_f64(phit, n)
                .dst_f64(rs, n)
                .dst_f64(r0s, n)
                .dst_f64(ps, n)
                .dst_f64(ys, n)
                .dst_f64(vs, n)
                .dst_f64(ss, n)
                .dst_f64(zs, n)
                .dst_f64(ts, n)
                .dst_i32(&mut b.status, 2)
                .launch(1, BLOCK)?;
        } else {
            let [bs, x0s, phit, rs, r0s, ps, ys, vs, ss, zs, ts] = b
                .slots
                .get_disjoint_mut([
                    b_slot.index(),
                    x0_slot.index(),
                    PhiT.index(),
                    R.index(),
                    R0.index(),
                    P.index(),
                    Y.index(),
                    V.index(),
                    S.index(),
                    Z.index(),
                    T.index(),
                ])
                .map_err(Self::alias)?;
            launch
                .src_f64(bs, n)
                .src_f64(x0s, n)
                .dst_f64(phit, n)
                .dst_f64(rs, n)
                .dst_f64(r0s, n)
                .dst_f64(ps, n)
                .dst_f64(ys, n)
                .dst_f64(vs, n)
                .dst_f64(ss, n)
                .dst_f64(zs, n)
                .dst_f64(ts, n)
                .dst_i32(&mut b.status, 2)
                .launch(1, BLOCK)?;
        }
        // Kernel writes `[converged_flag, iter_count]` into `b.status`.
        let mut h_status = [0_i32; 2];
        self.stream
            .memcpy_dtoh(&b.status, &mut h_status)
            .map_err(|e| dev_err("bicgstab status download", e))?;
        *self.bytes = self.bytes.saturating_add(8);
        let converged = h_status[0] != 0;
        let iters = usize::try_from(h_status[1].max(0)).unwrap_or(max_iter);
        Ok(Some((converged, iters)))
    }
}

/// Counters of a [`GpuCoarseEigen`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuCoarseEigenStats {
    /// Solves requested.
    pub solves: usize,
    /// Solves that converged or stopped at their outer cap.
    pub solved: usize,
    /// Solves that broke down.
    pub failed: usize,
    /// Outer iterations of the solved problems.
    pub outers: usize,
    /// `BiCGSTAB` iterations of the solved problems.
    pub inner_iters: usize,
    /// Time in the device solves `[ns]`.
    pub solve_ns: u64,
    /// Host-device bytes moved.
    pub bytes_moved: usize,
}

/// Device [`CoarseEigenSolver`] for the CPU drivers (the NEM accelerator's cell-level 1G
/// eigensolves): [`atome_neutronics::coarse_eigen_iterate`] on the device primitives, bit for bit
/// what the host mirror `HostCoarseEigen` computes, with buffers (and the uploaded CSR pattern)
/// kept across solves of equal size.
pub struct GpuCoarseEigen<'a> {
    lib: &'a GpuKernelLibrary,
    stream: Arc<CudaStream>,
    buffers: Option<DeviceCoarseBuffers>,
    /// Counters of the solves so far.
    pub stats: GpuCoarseEigenStats,
}

impl<'a> GpuCoarseEigen<'a> {
    // constructors
    /// Device coarse eigensolver on the default stream of `rt`.
    #[must_use]
    pub fn new(rt: &'a crate::context::CudaRuntime, lib: &'a GpuKernelLibrary) -> Self {
        Self {
            lib,
            stream: rt.context().default_stream(),
            buffers: None,
            stats: GpuCoarseEigenStats::default(),
        }
    }
}

impl atome_neutronics::CoarseEigenSolver for GpuCoarseEigen<'_> {
    // required functions
    fn coarse_eigen(
        &mut self,
        sys: &CoarseSystem<'_>,
        req: &atome_neutronics::CoarseRequest,
        phi_out: &mut [f64],
    ) -> Result<atome_neutronics::CoarseOutcome, atome_neutronics::NeutronicsError> {
        let t0 = std::time::Instant::now();
        self.stats.solves += 1;
        let nnz = sys.indices.len();
        if !self.buffers.as_ref().is_some_and(|b| b.fits(sys.n, nnz)) {
            self.buffers = None;
            self.buffers = Some(DeviceCoarseBuffers::new(&self.stream, sys.n, nnz)?);
        }
        let b = self.buffers.as_mut().ok_or_else(|| {
            atome_neutronics::NeutronicsError::InvalidInput(
                "device coarse buffers".to_owned(),
            )
        })?;
        let mut bytes = 0_usize;
        let mut la = DeviceCoarseLinAlg {
            lib: self.lib,
            stream: &self.stream,
            b,
            bytes: &mut bytes,
        };
        let out = atome_neutronics::coarse_eigen_iterate(&mut la, sys, req, phi_out)?;
        self.stats.bytes_moved = self.stats.bytes_moved.saturating_add(bytes);
        self.stats.solve_ns = self
            .stats
            .solve_ns
            .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
        match out {
            atome_neutronics::CoarseOutcome::Solved {
                outers,
                inner_iters,
                ..
            } => {
                self.stats.solved += 1;
                self.stats.outers += outers;
                self.stats.inner_iters += inner_iters;
            }
            atome_neutronics::CoarseOutcome::Failed => self.stats.failed += 1,
            atome_neutronics::CoarseOutcome::NotOffered => {}
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::{PERSISTENT_1BLOCK_MAX_NODES, PersistentCoarseMode};

    #[test]
    fn persistent_1block_gate_avoids_sm_starvation_on_full_core_grids() {
        let auto = PersistentCoarseMode::from_env_str(None);
        assert_eq!(auto, PersistentCoarseMode::Auto);
        assert!(auto.allows(919));
        assert!(auto.allows(PERSISTENT_1BLOCK_MAX_NODES));
        assert!(!auto.allows(PERSISTENT_1BLOCK_MAX_NODES + 1));
        assert!(!auto.allows(36_760));

        assert!(!PersistentCoarseMode::from_env_str(Some("0")).allows(128));
        assert!(PersistentCoarseMode::from_env_str(Some("force")).allows(55_140));
    }
}
