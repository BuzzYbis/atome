// SPDX-License-Identifier: MIT

//! Device-shaped coarse node eigensolver of the resident `1G-odCMFD` cycle.
//!
//! The CPU coarse solve (`solve_coarse_eigenvalue_ws`) runs a warm-up inverse iteration followed by
//! shifted Wielandt steps whose inner solves use `ILU(0)`-preconditioned `BiCGSTAB` with a `GMRES`
//! fallback. `ILU(0)` triangular solves are sequential, so the device runs the same outer iteration
//! with a Jacobi-preconditioned (right-preconditioned) `BiCGSTAB` that needs three reductions per
//! iteration ([`coarse_eigen_iterate`]). The algorithm is written once, generic over the vector
//! primitives of [`CoarseLinAlg`]:
//!
//! - the device implements them as CUDA kernels (`atome-cuda`, compiled without FMA contraction);
//! - [`HostCoarseLinAlg`] implements them on the host in the kernels' exact arithmetic, including
//!   the block order of the device reductions ([`blocked_dot3`]), so the host run is the bit-exact
//!   reference of the device run and the CPU tests exercise the very algorithm the GPU executes.
//!
//! The coarse problem is `M phi = (1 / k) F phi` on `n` nodes with `F = diag(diag_f)` (`1G`).

use crate::NeutronicsError;
use atome_kernel::wielandt::{wielandt_shift_f64, wielandt_shift_raise_f64};

use crate::krylov::eisenstat_walker_tol;

// - constants section                                                                - //

/// Threads per block of the device reductions.
pub const COARSE_REDUCE_BLOCK: usize = 256;
/// Maximum reduction blocks (fixed, so the reduction order is the same on every device).
pub const COARSE_REDUCE_MAX_BLOCKS: usize = 512;

// - enumerations section                                                             - //

/// Work vectors of the coarse solver (each of length `n`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoarseSlot {
    /// Current node flux.
    Phi,
    /// Current fission source `F phi`.
    Q,
    /// Trial node flux.
    PhiT,
    /// Trial fission source.
    QT,
    /// Shifted right-hand side.
    Rhs,
    /// `BiCGSTAB` residual.
    R,
    /// `BiCGSTAB` shadow residual.
    R0,
    /// `BiCGSTAB` search direction.
    P,
    /// `A y`.
    V,
    /// Intermediate residual.
    S,
    /// `A z`.
    T,
    /// Preconditioned search direction.
    Y,
    /// Preconditioned intermediate residual.
    Z,
}

impl CoarseSlot {
    // constants
    /// Number of slots.
    pub const COUNT: usize = 13;

    /// Dense index of the slot.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Phi => 0,
            Self::Q => 1,
            Self::PhiT => 2,
            Self::QT => 3,
            Self::Rhs => 4,
            Self::R => 5,
            Self::R0 => 6,
            Self::P => 7,
            Self::V => 8,
            Self::S => 9,
            Self::T => 10,
            Self::Y => 11,
            Self::Z => 12,
        }
    }
}

// - structures section                                                               - //

/// Assembled coarse operator of one cycle (host data; borrowed from the node state).
#[derive(Clone, Copy, Debug)]
pub struct CoarseSystem<'a> {
    /// Nodes.
    pub n: usize,
    /// CSR row pointer of `M` (`n + 1`).
    pub indptr: &'a [u32],
    /// CSR column indices of `M`.
    pub indices: &'a [u32],
    /// CSR values of `M`.
    pub values: &'a [f64],
    /// Diagonal of `M`.
    pub diag: &'a [f64],
    /// Diagonal fission operator `F = diag(diag_f)`.
    pub diag_f: &'a [f64],
    /// Initial node flux (the restricted fine flux).
    pub phi_init: &'a [f64],
}

/// Controls of one coarse eigensolve (the CPU coarse solve's schedule).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoarseRequest {
    /// Eigenvalue estimate of the cycle.
    pub k_init: f64,
    /// Outer tolerance on `|dk| / k` and `||dq||`.
    pub tol: f64,
    /// Outer iteration cap.
    pub max_outer: usize,
    /// `BiCGSTAB` cap of the unshifted solves.
    pub max_inner: usize,
    /// `BiCGSTAB` cap of the shifted solves above `1e-9` inner tolerance.
    pub shifted_cap: usize,
    /// `BiCGSTAB` cap of the shifted solves at or below `1e-9` inner tolerance.
    pub shifted_cap_tight: usize,
}

impl CoarseRequest {
    // constructors
    /// Request with the default device caps.
    #[must_use]
    pub fn new(k_init: f64, tol: f64, max_outer: usize, max_inner: usize) -> Self {
        Self {
            k_init,
            tol,
            max_outer,
            max_inner,
            shifted_cap: max_inner.min(250),
            shifted_cap_tight: max_inner.min(400),
        }
    }
}

// - enumerations section                                                             - //

/// Result of a coarse eigensolve offered by a backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoarseOutcome {
    /// The backend does not solve coarse problems (the driver uses the CPU coarse solve).
    NotOffered,
    /// The eigensolve broke down; the cycle skips its prolongation (as a failed CPU solve).
    Failed,
    /// Converged, or stopped at the outer cap as the CPU solve does inside CMFD.
    Solved {
        /// Coarse eigenvalue.
        k: f64,
        /// Outer iterations.
        outers: usize,
        /// `BiCGSTAB` iterations over all inner solves.
        inner_iters: usize,
    },
}

// - traits section                                                                   - //

/// Vector primitives of the coarse solver (one device kernel each; see the module docs).
///
/// Every method that writes a slot requires it to differ from the slots it reads, except where
/// documented (`axpy` and the in-place `BiCGSTAB` updates).
pub trait CoarseLinAlg {
    // required functions
    /// Loads the operator and `phi_init` into [`CoarseSlot::Phi`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a length mismatch or transfer failure.
    fn load(&mut self, sys: &CoarseSystem<'_>) -> Result<(), NeutronicsError>;
    /// `y = (M - inv_ks F) x`, row sums in CSR order.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn spmv(
        &mut self,
        inv_ks: f64,
        x: CoarseSlot,
        y: CoarseSlot,
    ) -> Result<(), NeutronicsError>;
    /// `z = r / (diag - inv_ks diag_f)` (`z = r` where that divisor is zero or not finite).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn jacobi(
        &mut self,
        inv_ks: f64,
        r: CoarseSlot,
        z: CoarseSlot,
    ) -> Result<(), NeutronicsError>;
    /// `y = diag_f x`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn apply_f(&mut self, x: CoarseSlot, y: CoarseSlot) -> Result<(), NeutronicsError>;
    /// `out = a x + b y`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn axpby(
        &mut self,
        a: f64,
        x: CoarseSlot,
        b: f64,
        y: CoarseSlot,
        out: CoarseSlot,
    ) -> Result<(), NeutronicsError>;
    /// `x = x + a y` (in place on `x`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn axpy(
        &mut self,
        a: f64,
        y: CoarseSlot,
        x: CoarseSlot,
    ) -> Result<(), NeutronicsError>;
    /// `x = (x + alpha y) + omega z` and `r = s - omega t` (in place on `x` and `r`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn bicg_xr(&mut self, alpha: f64, omega: f64) -> Result<(), NeutronicsError>;
    /// `p = r + beta (p - omega v)` (in place on `p`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn bicg_p(&mut self, beta: f64, omega: f64) -> Result<(), NeutronicsError>;
    /// `(a.a, a.b, b.b)` summed in the device block order ([`blocked_dot3`]).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel or transfer failure.
    fn dot3(&mut self, a: CoarseSlot, b: CoarseSlot)
    -> Result<[f64; 3], NeutronicsError>;
    /// `dst = alpha src`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn scale_copy(
        &mut self,
        alpha: f64,
        src: CoarseSlot,
        dst: CoarseSlot,
    ) -> Result<(), NeutronicsError>;
    /// `x = x * alpha` (in place).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel failure.
    fn scale(&mut self, alpha: f64, x: CoarseSlot) -> Result<(), NeutronicsError>;
    /// Copies a slot to the host.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a length mismatch or transfer failure.
    fn read(&mut self, slot: CoarseSlot, out: &mut [f64]) -> Result<(), NeutronicsError>;

    // functions
    /// Optional fused right-preconditioned Jacobi `BiCGSTAB` for `(M - inv_ks F) x = b` into
    /// [`CoarseSlot::PhiT`], warm-started from `x0`. Returning `Ok(None)` runs the primitive
    /// step-by-step loop.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the fused kernel launch or status transfer fails.
    fn bicgstab_fused(
        &mut self,
        _inv_ks: f64,
        _b: CoarseSlot,
        _x0: CoarseSlot,
        _tol: f64,
        _max_iter: usize,
    ) -> Result<Option<(bool, usize)>, NeutronicsError> {
        Ok(None)
    }
}

// - functions section                                                                - //

/// Grid of the device reductions over `n` elements (`1..=512` blocks of 256 threads).
#[must_use]
pub fn coarse_reduce_grid(n: usize) -> usize {
    n.div_ceil(COARSE_REDUCE_BLOCK)
        .clamp(1, COARSE_REDUCE_MAX_BLOCKS)
}

/// `(a.a, a.b, b.b)` in the exact order of the device reduction kernels: each of the
/// `256 * grid` threads accumulates a grid-stride partial, each block reduces its 256 partials by
/// halving trees from slot 128, and the host adds the block results in block order.
///
/// # Panics
/// Panics if `b` is shorter than `a`.
#[must_use]
pub fn blocked_dot3(a: &[f64], b: &[f64]) -> [f64; 3] {
    let n = a.len();
    let grid = coarse_reduce_grid(n);
    let stride = grid * COARSE_REDUCE_BLOCK;
    let mut total = [0.0_f64; 3];
    let mut sh = [[0.0_f64; 3]; COARSE_REDUCE_BLOCK];
    for blk in 0..grid {
        for (tid, slot) in sh.iter_mut().enumerate() {
            let mut acc = [0.0_f64; 3];
            let mut i = blk * COARSE_REDUCE_BLOCK + tid;
            while i < n {
                let (ai, bi) = (a[i], b[i]);
                acc[0] += ai * ai;
                acc[1] += ai * bi;
                acc[2] += bi * bi;
                i += stride;
            }
            *slot = acc;
        }
        let mut s = COARSE_REDUCE_BLOCK / 2;
        while s > 0 {
            for tid in 0..s {
                let hi = sh[tid + s];
                let lo = &mut sh[tid];
                lo[0] += hi[0];
                lo[1] += hi[1];
                lo[2] += hi[2];
            }
            s /= 2;
        }
        total[0] += sh[0][0];
        total[1] += sh[0][1];
        total[2] += sh[0][2];
    }
    total
}

// - structures section                                                               - //

/// Host implementation of [`CoarseLinAlg`] in the device kernels' arithmetic (bit-exact reference).
#[derive(Clone, Debug, Default)]
pub struct HostCoarseLinAlg {
    n: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
    diag: Vec<f64>,
    diag_f: Vec<f64>,
    slots: Vec<Vec<f64>>,
}

impl HostCoarseLinAlg {
    // constructors
    /// Empty solver (sized by the first [`CoarseLinAlg::load`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // functions
    fn take(&mut self, s: CoarseSlot) -> Vec<f64> {
        std::mem::take(&mut self.slots[s.index()])
    }

    fn put(&mut self, s: CoarseSlot, v: Vec<f64>) {
        self.slots[s.index()] = v;
    }

    fn slot(&self, s: CoarseSlot) -> &[f64] {
        &self.slots[s.index()]
    }
}

// - functions section                                                                - //

/// Checks that all provided [`CoarseSlot`] handles are pairwise distinct (no aliasing).
fn distinct(slots: &[CoarseSlot]) -> Result<(), NeutronicsError> {
    for (k, a) in slots.iter().enumerate() {
        if slots[k + 1..].contains(a) {
            return Err(NeutronicsError::InvalidInput(format!(
                "coarse solver slot {a:?} aliased"
            )));
        }
    }
    Ok(())
}

// - traits section                                                                   - //

/// A solver of coarse eigenproblems offered to the CPU drivers (a device backend): the same
/// contract as [`coarse_eigen_iterate`] on its own vector primitives.
pub trait CoarseEigenSolver {
    // required functions
    /// Solves `sys` per `req` into `phi_out` (`NotOffered` declines, `Failed` broke down).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid input or a backend failure.
    fn coarse_eigen(
        &mut self,
        sys: &CoarseSystem<'_>,
        req: &CoarseRequest,
        phi_out: &mut [f64],
    ) -> Result<CoarseOutcome, NeutronicsError>;
}

// - structures section                                                               - //

/// [`CoarseEigenSolver`] running [`coarse_eigen_iterate`] on the host mirror [`HostCoarseLinAlg`]
/// (bit for bit what the device solver computes), with counters.
#[derive(Debug, Default)]
pub struct HostCoarseEigen {
    la: HostCoarseLinAlg,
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
}

impl CoarseEigenSolver for HostCoarseEigen {
    // required functions
    fn coarse_eigen(
        &mut self,
        sys: &CoarseSystem<'_>,
        req: &CoarseRequest,
        phi_out: &mut [f64],
    ) -> Result<CoarseOutcome, NeutronicsError> {
        self.solves += 1;
        let out = coarse_eigen_iterate(&mut self.la, sys, req, phi_out)?;
        match out {
            CoarseOutcome::Solved {
                outers,
                inner_iters,
                ..
            } => {
                self.solved += 1;
                self.outers += outers;
                self.inner_iters += inner_iters;
            }
            CoarseOutcome::Failed => self.failed += 1,
            CoarseOutcome::NotOffered => {}
        }
        Ok(out)
    }
}

// - functions section                                                                - //

/// Validates the shape of a coarse system (CSR monotone and in range, lengths consistent).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on any inconsistency.
pub fn validate_coarse_system(sys: &CoarseSystem<'_>) -> Result<(), NeutronicsError> {
    let n = sys.n;
    let bad = |m: &str| Err(NeutronicsError::InvalidInput(format!("coarse system: {m}")));
    if n == 0 {
        return bad("empty");
    }
    if sys.indptr.len() != n + 1
        || sys.diag.len() != n
        || sys.diag_f.len() != n
        || sys.phi_init.len() != n
    {
        return bad("length mismatch");
    }
    let nnz = sys.indices.len();
    if sys.values.len() != nnz || sys.indptr[0] != 0 {
        return bad("CSR value/pointer mismatch");
    }
    let mut prev = 0_u32;
    for &p in &sys.indptr[1..] {
        if p < prev {
            return bad("row pointer not monotone");
        }
        prev = p;
    }
    if usize::try_from(prev).ok() != Some(nnz) {
        return bad("row pointer end differs from nnz");
    }
    if sys
        .indices
        .iter()
        .any(|&c| usize::try_from(c).map_or(true, |c| c >= n))
    {
        return bad("column index out of range");
    }
    Ok(())
}

impl CoarseLinAlg for HostCoarseLinAlg {
    // required functions
    fn load(&mut self, sys: &CoarseSystem<'_>) -> Result<(), NeutronicsError> {
        validate_coarse_system(sys)?;
        let to_usize = |v: u32| {
            usize::try_from(v)
                .map_err(|_| NeutronicsError::InvalidInput("index exceeds usize".into()))
        };
        self.n = sys.n;
        self.indptr = sys
            .indptr
            .iter()
            .map(|&v| to_usize(v))
            .collect::<Result<_, _>>()?;
        self.indices = sys
            .indices
            .iter()
            .map(|&v| to_usize(v))
            .collect::<Result<_, _>>()?;
        self.values = sys.values.to_vec();
        self.diag = sys.diag.to_vec();
        self.diag_f = sys.diag_f.to_vec();
        self.slots = vec![vec![0.0_f64; sys.n]; CoarseSlot::COUNT];
        self.slots[CoarseSlot::Phi.index()].copy_from_slice(sys.phi_init);
        Ok(())
    }

    fn spmv(
        &mut self,
        inv_ks: f64,
        x: CoarseSlot,
        y: CoarseSlot,
    ) -> Result<(), NeutronicsError> {
        distinct(&[x, y])?;
        let mut out = self.take(y);
        let xv = self.slot(x);
        for (i, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for p in self.indptr[i]..self.indptr[i + 1] {
                acc += self.values[p] * xv[self.indices[p]];
            }
            *o = acc - inv_ks * self.diag_f[i] * xv[i];
        }
        self.put(y, out);
        Ok(())
    }

    fn jacobi(
        &mut self,
        inv_ks: f64,
        r: CoarseSlot,
        z: CoarseSlot,
    ) -> Result<(), NeutronicsError> {
        distinct(&[r, z])?;
        let mut out = self.take(z);
        let rv = self.slot(r);
        for (i, o) in out.iter_mut().enumerate() {
            let dd = self.diag[i] - inv_ks * self.diag_f[i];
            *o = if dd != 0.0 && dd.is_finite() {
                rv[i] / dd
            } else {
                rv[i]
            };
        }
        self.put(z, out);
        Ok(())
    }

    fn apply_f(&mut self, x: CoarseSlot, y: CoarseSlot) -> Result<(), NeutronicsError> {
        distinct(&[x, y])?;
        let mut out = self.take(y);
        let xv = self.slot(x);
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.diag_f[i] * xv[i];
        }
        self.put(y, out);
        Ok(())
    }

    fn axpby(
        &mut self,
        a: f64,
        x: CoarseSlot,
        b: f64,
        y: CoarseSlot,
        out: CoarseSlot,
    ) -> Result<(), NeutronicsError> {
        distinct(&[x, out])?;
        distinct(&[y, out])?;
        let mut o = self.take(out);
        let (xv, yv) = (self.slot(x), self.slot(y));
        for (i, v) in o.iter_mut().enumerate() {
            *v = a * xv[i] + b * yv[i];
        }
        self.put(out, o);
        Ok(())
    }

    fn axpy(
        &mut self,
        a: f64,
        y: CoarseSlot,
        x: CoarseSlot,
    ) -> Result<(), NeutronicsError> {
        distinct(&[y, x])?;
        let mut xv = self.take(x);
        let yv = self.slot(y);
        for (i, v) in xv.iter_mut().enumerate() {
            *v += a * yv[i];
        }
        self.put(x, xv);
        Ok(())
    }

    fn bicg_xr(&mut self, alpha: f64, omega: f64) -> Result<(), NeutronicsError> {
        let mut x = self.take(CoarseSlot::PhiT);
        let mut r = self.take(CoarseSlot::R);
        let (y, z) = (self.slot(CoarseSlot::Y), self.slot(CoarseSlot::Z));
        let (s, t) = (self.slot(CoarseSlot::S), self.slot(CoarseSlot::T));
        for i in 0..x.len() {
            x[i] = (x[i] + alpha * y[i]) + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        self.put(CoarseSlot::PhiT, x);
        self.put(CoarseSlot::R, r);
        Ok(())
    }

    fn bicg_p(&mut self, beta: f64, omega: f64) -> Result<(), NeutronicsError> {
        let mut p = self.take(CoarseSlot::P);
        let (r, v) = (self.slot(CoarseSlot::R), self.slot(CoarseSlot::V));
        for i in 0..p.len() {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        self.put(CoarseSlot::P, p);
        Ok(())
    }

    fn dot3(
        &mut self,
        a: CoarseSlot,
        b: CoarseSlot,
    ) -> Result<[f64; 3], NeutronicsError> {
        Ok(blocked_dot3(self.slot(a), self.slot(b)))
    }

    fn scale_copy(
        &mut self,
        alpha: f64,
        src: CoarseSlot,
        dst: CoarseSlot,
    ) -> Result<(), NeutronicsError> {
        distinct(&[src, dst])?;
        let mut d = self.take(dst);
        let s = self.slot(src);
        for (o, &v) in d.iter_mut().zip(s) {
            *o = alpha * v;
        }
        self.put(dst, d);
        Ok(())
    }

    fn scale(&mut self, alpha: f64, x: CoarseSlot) -> Result<(), NeutronicsError> {
        for v in &mut self.slots[x.index()] {
            *v *= alpha;
        }
        Ok(())
    }

    fn read(&mut self, slot: CoarseSlot, out: &mut [f64]) -> Result<(), NeutronicsError> {
        if out.len() != self.n {
            return Err(NeutronicsError::InvalidInput(
                "coarse read length mismatch".into(),
            ));
        }
        out.copy_from_slice(self.slot(slot));
        Ok(())
    }
}

// - structures section                                                               - //

/// Result of one inner `BiCGSTAB` solve.
struct InnerSolve {
    converged: bool,
    iters: usize,
}

// - functions section                                                                - //

/// Right-preconditioned Jacobi `BiCGSTAB` for `(M - inv_ks F) x = b` into [`CoarseSlot::PhiT`],
/// warm-started from `x0` (three reductions per iteration).
fn bicgstab<L: CoarseLinAlg>(
    la: &mut L,
    inv_ks: f64,
    b: CoarseSlot,
    x0: CoarseSlot,
    tol: f64,
    max_iter: usize,
) -> Result<InnerSolve, NeutronicsError> {
    use CoarseSlot::{P, PhiT, R, R0, S, T, V, Y, Z};
    if let Some((converged, iters)) = la.bicgstab_fused(inv_ks, b, x0, tol, max_iter)? {
        return Ok(InnerSolve { converged, iters });
    }
    let fail = |iters| {
        Ok(InnerSolve {
            converged: false,
            iters,
        })
    };
    let [bb, _, _] = la.dot3(b, b)?;
    let b_norm = bb.sqrt();
    if !b_norm.is_finite() {
        return fail(0);
    }
    if b_norm == 0.0 {
        la.scale_copy(0.0, b, PhiT)?;
        return Ok(InnerSolve {
            converged: true,
            iters: 0,
        });
    }
    let abs_tol = tol * b_norm;
    let breakdown = 1.0e-30 * (b_norm * b_norm).max(1.0e-300);
    la.scale_copy(1.0, x0, PhiT)?;
    la.spmv(inv_ks, PhiT, V)?;
    la.axpby(1.0, b, -1.0, V, R)?;
    let [rr, _, _] = la.dot3(R, R)?;
    if rr.sqrt() <= abs_tol {
        return Ok(InnerSolve {
            converged: true,
            iters: 0,
        });
    }
    la.scale_copy(1.0, R, R0)?;
    la.scale_copy(1.0, R, P)?;
    let mut rho = rr;
    for iter in 0..max_iter {
        if rho.abs() <= breakdown || !rho.is_finite() {
            return fail(iter);
        }
        la.jacobi(inv_ks, P, Y)?;
        la.spmv(inv_ks, Y, V)?;
        let [_, rv, _] = la.dot3(V, R0)?;
        if rv.abs() <= breakdown || !rv.is_finite() {
            return fail(iter);
        }
        let alpha = rho / rv;
        la.axpby(1.0, R, -alpha, V, S)?;
        la.jacobi(inv_ks, S, Z)?;
        la.spmv(inv_ks, Z, T)?;
        let [tt, ts, ss] = la.dot3(T, S)?;
        if ss.sqrt() <= abs_tol {
            la.axpy(alpha, Y, PhiT)?;
            return Ok(InnerSolve {
                converged: true,
                iters: iter + 1,
            });
        }
        if tt <= breakdown || !tt.is_finite() {
            return fail(iter + 1);
        }
        let omega = ts / tt;
        la.bicg_xr(alpha, omega)?;
        let [rr_new, rho_new, _] = la.dot3(R, R0)?;
        let r_norm = rr_new.sqrt();
        if !r_norm.is_finite() {
            return fail(iter + 1);
        }
        if r_norm <= abs_tol {
            return Ok(InnerSolve {
                converged: true,
                iters: iter + 1,
            });
        }
        if omega.abs() <= 1.0e-30 {
            return fail(iter + 1);
        }
        let beta = (rho_new / rho) * (alpha / omega);
        la.bicg_p(beta, omega)?;
        rho = rho_new;
    }
    fail(max_iter)
}

/// `(q.q, q.q_t)` after `q_t = F phi_t`.
fn rayleigh_parts<L: CoarseLinAlg>(la: &mut L) -> Result<(f64, f64), NeutronicsError> {
    la.apply_f(CoarseSlot::PhiT, CoarseSlot::QT)?;
    let [qq, qq_t, _] = la.dot3(CoarseSlot::Q, CoarseSlot::QT)?;
    Ok((qq, qq_t))
}

/// Shifted Wielandt step of the CPU coarse solve with device inner solves; `None` on breakdown.
fn shifted_step<L: CoarseLinAlg>(
    la: &mut L,
    (k, k_prev): (f64, f64),
    delta_min: &mut f64,
    inner_tol: f64,
    req: &CoarseRequest,
    inner_iters: &mut usize,
) -> Result<Option<f64>, NeutronicsError> {
    let mut k_s = wielandt_shift_f64(k, k_prev, *delta_min, 5.0)?;
    let cap = if inner_tol < 1.0e-9 {
        req.shifted_cap_tight
    } else {
        req.shifted_cap
    };
    for _attempt in 0..3 {
        let inv_k = 1.0 / k;
        let inv_ks = 1.0 / k_s;
        la.scale_copy(inv_k - inv_ks, CoarseSlot::Q, CoarseSlot::Rhs)?;
        let solve =
            bicgstab(la, inv_ks, CoarseSlot::Rhs, CoarseSlot::Phi, inner_tol, cap)?;
        *inner_iters += solve.iters;
        if solve.converged {
            let (qq, qq_t) = rayleigh_parts(la)?;
            if qq_t > 0.0 && qq_t.is_finite() {
                let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                if inv_k_new > 0.0 && inv_k_new.is_finite() {
                    return Ok(Some(1.0 / inv_k_new));
                }
            }
        }
        k_s = wielandt_shift_raise_f64(k_s, k, *delta_min)?;
    }
    *delta_min = (*delta_min * 2.0).min(k.max(1.0));
    let solve = bicgstab(
        la,
        0.0,
        CoarseSlot::Q,
        CoarseSlot::Phi,
        inner_tol,
        req.max_inner,
    )?;
    *inner_iters += solve.iters;
    if !solve.converged {
        return Ok(None);
    }
    let (qq, qq_t) = rayleigh_parts(la)?;
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Ok(None);
    }
    Ok(Some(qq_t / qq))
}

/// Coarse eigensolve of `sys` (outer iteration of the CPU coarse solve inside CMFD; device inner
/// solves). The final node flux is written to `phi_out`.
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid requests or a primitive (kernel / transfer) failure; numerical
/// breakdowns return [`CoarseOutcome::Failed`].
pub fn coarse_eigen_iterate<L: CoarseLinAlg>(
    la: &mut L,
    sys: &CoarseSystem<'_>,
    req: &CoarseRequest,
    phi_out: &mut [f64],
) -> Result<CoarseOutcome, NeutronicsError> {
    use CoarseSlot::{Phi, PhiT, Q, QT, R, V};
    if !req.k_init.is_finite()
        || req.k_init <= 0.0
        || !req.tol.is_finite()
        || req.tol <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid coarse request".into(),
        ));
    }
    if req.max_outer == 0 || phi_out.len() != sys.n {
        return Err(NeutronicsError::InvalidInput(
            "invalid coarse request size".into(),
        ));
    }
    la.load(sys)?;
    la.apply_f(Phi, Q)?;
    let [qq0, _, _] = la.dot3(Q, Q)?;
    let q0 = qq0.sqrt();
    if q0 <= 1.0e-30 || !q0.is_finite() {
        return Ok(CoarseOutcome::Failed);
    }
    la.scale(1.0 / q0, Phi)?;
    la.scale(1.0 / q0, Q)?;
    la.spmv(0.0, Phi, V)?;
    la.axpby(1.0, V, -1.0 / req.k_init, Q, R)?;
    let [rr0, _, _] = la.dot3(R, R)?;
    let res0 = rr0.sqrt();
    let tol = req.tol;
    if res0 <= (tol * 0.1).min(1.0e-11) {
        la.read(Phi, phi_out)?;
        return Ok(CoarseOutcome::Solved {
            k: req.k_init,
            outers: 0,
            inner_iters: 0,
        });
    }
    let mut k = req.k_init;
    let mut k_prev = req.k_init;
    let mut outer_rel = res0.clamp(tol.min(1.0e-6), 1.0);
    let warm_limit = usize::from(res0 >= 0.05);
    let inner_floor = (tol * 0.01).clamp(1.0e-13, 1.0e-4);
    let mut delta_min = 0.08_f64;
    let mut inner_iters = 0_usize;
    for iter in 0..req.max_outer {
        let inner_tol = eisenstat_walker_tol(outer_rel, inner_floor);
        let k_next = if iter < warm_limit {
            let solve = bicgstab(la, 0.0, Q, Phi, inner_tol, req.max_inner)?;
            inner_iters += solve.iters;
            if !solve.converged {
                return Ok(CoarseOutcome::Failed);
            }
            let (qq, qq_t) = rayleigh_parts(la)?;
            if qq_t <= 0.0 || !qq_t.is_finite() {
                return Ok(CoarseOutcome::Failed);
            }
            qq_t / qq
        } else {
            match shifted_step(
                la,
                (k, k_prev),
                &mut delta_min,
                inner_tol,
                req,
                &mut inner_iters,
            )? {
                Some(kn) => kn,
                None => return Ok(CoarseOutcome::Failed),
            }
        };
        let [qtqt, _, _] = la.dot3(QT, QT)?;
        let qt_norm = qtqt.sqrt();
        if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
            return Ok(CoarseOutcome::Failed);
        }
        la.scale(1.0 / qt_norm, PhiT)?;
        la.scale(1.0 / qt_norm, QT)?;
        let dk = (k_next - k).abs();
        la.axpby(1.0, QT, -1.0, Q, R)?;
        let [dqdq, _, _] = la.dot3(R, R)?;
        let dq = dqdq.sqrt();
        outer_rel = dq.max(dk / k_next.max(1.0e-30));
        k_prev = k;
        k = k_next;
        la.scale_copy(1.0, PhiT, Phi)?;
        la.scale_copy(1.0, QT, Q)?;
        if dk <= tol * k.max(1.0) && dq <= tol {
            la.read(Phi, phi_out)?;
            return Ok(CoarseOutcome::Solved {
                k,
                outers: iter + 1,
                inner_iters,
            });
        }
    }
    la.read(Phi, phi_out)?;
    Ok(CoarseOutcome::Solved {
        k,
        outers: req.max_outer,
        inner_iters,
    })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_kernel::cast::{u32_to_usize, usize_to_f64};

    /// `(indptr, indices, values, diag, diag_f)` of a test system.
    type TestSystem = (Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>, Vec<f64>);

    /// 1D diffusion-like M-matrix with removal on `n` nodes and a uniform fission diagonal.
    fn chain(n: usize) -> TestSystem {
        let (mut ptr, mut idx, mut val, mut diag) = (vec![0_u32], vec![], vec![], vec![]);
        for i in 0..n {
            let mut d = 0.3;
            if i > 0 {
                idx.push(u32::try_from(i - 1).unwrap());
                val.push(-1.0);
                d += 1.0;
            }
            let ds = val.len();
            idx.push(u32::try_from(i).unwrap());
            val.push(0.0);
            if i + 1 < n {
                idx.push(u32::try_from(i + 1).unwrap());
                val.push(-1.0);
                d += 1.0;
            }
            val[ds] = d;
            diag.push(d);
            ptr.push(u32::try_from(val.len()).unwrap());
        }
        let df = vec![0.4_f64; n];
        (ptr, idx, val, diag, df)
    }

    #[test]
    fn blocked_dot3_matches_naive_sums() {
        for n in [1_usize, 7, 255, 256, 257, 513, 70_000, 140_000] {
            let a: Vec<f64> = (0..n)
                .map(|i| (usize_to_f64(i * 37 % 101) - 50.0) * 0.01)
                .collect();
            let b: Vec<f64> = (0..n)
                .map(|i| (usize_to_f64(i * 53 % 97) + 1.0) * 0.02)
                .collect();
            let got = blocked_dot3(&a, &b);
            let want = [
                a.iter().map(|v| v * v).sum::<f64>(),
                a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>(),
                b.iter().map(|v| v * v).sum::<f64>(),
            ];
            for k in 0..3 {
                assert!(
                    (got[k] - want[k]).abs() <= 1.0e-12 * want[k].abs().max(1.0),
                    "n={n} k={k}: {} vs {}",
                    got[k],
                    want[k]
                );
            }
            assert_eq!(coarse_reduce_grid(n), n.div_ceil(256).clamp(1, 512));
        }
    }

    #[test]
    fn chain_eigenproblem_converges_to_the_dominant_mode() {
        for n in [1_usize, 2, 9, 300, 2_000] {
            let (ptr, idx, val, diag, df) = chain(n);
            let phi0: Vec<f64> =
                (0..n).map(|i| 1.0 + 0.1 * usize_to_f64(i % 7)).collect();
            let sys = CoarseSystem {
                n,
                indptr: &ptr,
                indices: &idx,
                values: &val,
                diag: &diag,
                diag_f: &df,
                phi_init: &phi0,
            };
            let req = CoarseRequest::new(1.0, 1.0e-10, 200, 2_000);
            let mut la = HostCoarseLinAlg::new();
            let mut phi = vec![0.0; n];
            let out = coarse_eigen_iterate(&mut la, &sys, &req, &mut phi).unwrap();
            let CoarseOutcome::Solved { k, .. } = out else {
                panic!("n={n}: {out:?}");
            };
            // Every row of the chain sums to the removal 0.3, so the dominant mode is the constant
            // vector with k = 0.4 / 0.3 exactly; long chains have a dominance ratio near 1, so
            // the eigenvector residual is only bounded loosely.
            assert!((k - 0.4 / 0.3).abs() <= 1.0e-9, "n={n}: k={k}");
            let mut r = 0.0_f64;
            let mut s = 0.0_f64;
            for i in 0..n {
                let mut mv = 0.0;
                for p in u32_to_usize(ptr[i])..u32_to_usize(ptr[i + 1]) {
                    mv += val[p] * phi[u32_to_usize(idx[p])];
                }
                let res = mv - df[i] * phi[i] / k;
                r += res * res;
                s += (df[i] * phi[i]).powi(2);
            }
            assert!(
                r.sqrt() <= 1.0e-6 * s.sqrt(),
                "n={n}: residual {} k={k}",
                r.sqrt()
            );
            assert!(
                phi.iter().all(|&v| v > 0.0),
                "n={n}: dominant mode must be positive"
            );
        }
    }

    #[test]
    fn validation_rejects_malformed_systems() {
        let (ptr, idx, val, diag, df) = chain(4);
        let phi0 = vec![1.0; 4];
        let good = CoarseSystem {
            n: 4,
            indptr: &ptr,
            indices: &idx,
            values: &val,
            diag: &diag,
            diag_f: &df,
            phi_init: &phi0,
        };
        assert!(validate_coarse_system(&good).is_ok());
        let bad_idx: Vec<u32> = idx.iter().map(|&c| if c == 3 { 4 } else { c }).collect();
        assert!(
            validate_coarse_system(&CoarseSystem {
                indices: &bad_idx,
                ..good
            })
            .is_err()
        );
        let short = &phi0[..3];
        assert!(
            validate_coarse_system(&CoarseSystem {
                phi_init: short,
                ..good
            })
            .is_err()
        );
        let mut bad_ptr = ptr.clone();
        bad_ptr.swap(1, 2);
        assert!(
            validate_coarse_system(&CoarseSystem {
                indptr: &bad_ptr,
                ..good
            })
            .is_err()
        );
        let mut la = HostCoarseLinAlg::new();
        la.load(&good).unwrap();
        assert!(
            la.axpby(1.0, CoarseSlot::R, 1.0, CoarseSlot::V, CoarseSlot::R)
                .is_err()
        );
        assert!(la.spmv(0.0, CoarseSlot::P, CoarseSlot::P).is_err());
    }
}
