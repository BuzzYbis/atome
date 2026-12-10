//! 1-Group and 2-Group Optimally Damped Coarse-Mesh Finite Difference (`odCMFD`) acceleration
//! for multi-group `SP3` and `P1` FVM (and external nodal current) eigenvalue solves.

use std::cmp::Ordering;
use std::time::Instant;

use atome_data::{CsrMatrixF64, EigenTol, FluxVec, MacroXsField, SolverErr};
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::marshak::{marshak_p1_robin_f64, marshak_surface_matrix_f64};
use atome_kernel::nodal::validate_coarse_group_map;
use atome_kernel::wielandt::{wielandt_shift_f64, wielandt_shift_raise_f64};
use atome_mesh::{BoundaryCond, FaceKind, GeometryEngine};

use crate::eigen::{EigenConfig, EigenSolution, FvmNeutronicsSolver, MultiGroupOperator};
use crate::krylov::{
    bicgstab_matrix_free, dot, eisenstat_walker_tol, elapsed_ns, gmres_matrix_free, p1_matvec,
};
use crate::sp3::{MeshSparsityPattern, TransportMode};

/// Coarse-group energy condensation partitioning mode for CMFD acceleration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmfdGroupMode {
    /// Collapse all fine energy groups into a single coarse group (`G_c = 1`).
    OneGroup,
    /// Collapse fine energy groups into two coarse groups (`G_c = 2`):
    /// fast `[0..fast_split)` and epithermal/thermal `[fast_split..n_groups)`.
    TwoGroup {
        /// Number of fine groups assigned to the fast coarse group (`1 <= fast_split < n_groups`).
        fast_split: usize,
    },
}

/// Runtime configuration for 1-group / 2-group `odCMFD` eigenvalue acceleration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmfdConfig {
    /// Coarse-group partitioning (`OneGroup` or `TwoGroup { fast_split }`).
    pub group_mode: CmfdGroupMode,
    /// Optimal diffusive damping parameter `theta >= 0` (`D_od = D_C + theta * h / 4`).
    pub od_damping: f64,
    /// Number of fine-group Gauss-Seidel transport sweeps per CMFD cycle (`>= 1`).
    pub fine_sweeps_per_cycle: usize,
    /// Maximum number of outer CMFD cycles.
    pub max_cycles: usize,
    /// Maximum outer Wielandt iterations for each coarse CMFD eigensolve.
    pub coarse_max_outer: usize,
    /// Maximum inner Krylov iterations per coarse within-group solve.
    pub coarse_max_inner: usize,
    /// GMRES restart subspace dimension for shifted coarse Wielandt steps.
    pub coarse_gmres_restart: usize,
    /// Strict positivity floor guard for coarse scalar flux denominators.
    pub flux_floor: f64,
    /// Minimum multiplicative prolongation factor clamp (`> 0`).
    pub min_prolong_ratio: f64,
    /// Maximum multiplicative prolongation factor clamp (`> min_prolong_ratio`).
    pub max_prolong_ratio: f64,
    /// Whether to fall back to unaccelerated Wielandt if CMFD stalls or diverges.
    pub allow_wielandt_fallback: bool,
}

impl Default for CmfdConfig {
    fn default() -> Self {
        Self {
            group_mode: CmfdGroupMode::OneGroup,
            od_damping: 0.05,
            fine_sweeps_per_cycle: 1,
            max_cycles: 150,
            coarse_max_outer: 100,
            coarse_max_inner: 500,
            coarse_gmres_restart: 20,
            flux_floor: 1.0e-30,
            min_prolong_ratio: 0.1,
            max_prolong_ratio: 10.0,
            allow_wielandt_fallback: true,
        }
    }
}

/// Output of a CMFD-accelerated multi-group eigenvalue solve.
#[derive(Clone, Debug, PartialEq)]
pub struct CmfdEigenSolution {
    /// Converged eigenvalue, fine-group flux vector, cycle/iteration count, and final residual.
    pub solution: EigenSolution,
    /// Number of CMFD coarse acceleration cycles executed.
    pub cmfd_cycles: usize,
    /// Total number of fine-group multi-group Gauss-Seidel sweeps executed.
    pub fine_sweeps: usize,
    /// Cumulative wall-clock nanoseconds spent in coarse CMFD condensation, assembly, and solve.
    pub cmfd_wall_ns: u64,
    /// Cumulative wall-clock nanoseconds spent in fine-group sweeps and residual/fission work.
    pub fine_wall_ns: u64,
}

/// Contiguous monotonic fine-to-coarse group mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoarseGroupMap {
    /// Number of fine energy groups.
    pub n_fine: usize,
    /// Number of coarse energy groups (`1` or `2`).
    pub n_coarse: usize,
    /// Monotonic coarse group index `fine_to_coarse[g] < n_coarse` for each fine group `g`.
    pub fine_to_coarse: Vec<usize>,
    /// Inclusive-start / exclusive-end `(g_start, g_end)` bounds for each coarse group.
    pub coarse_bounds: Vec<(usize, usize)>,
}

impl CoarseGroupMap {
    /// Constructs a contiguous monotonic mapping from `n_groups` fine groups according to `mode`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `n_groups == 0` or `fast_split` is out of `1..n_groups`.
    pub fn build(n_groups: usize, mode: CmfdGroupMode) -> Result<Self, SolverErr> {
        if n_groups == 0 {
            return Err(SolverErr::InvalidInput(
                "CoarseGroupMap requires n_groups >= 1".to_string(),
            ));
        }
        let (n_coarse, fine_to_coarse, coarse_bounds) = match mode {
            CmfdGroupMode::OneGroup => (1_usize, vec![0_usize; n_groups], vec![(0, n_groups)]),
            CmfdGroupMode::TwoGroup { fast_split } => {
                if n_groups < 2 || fast_split == 0 || fast_split >= n_groups {
                    return Err(SolverErr::InvalidInput(format!(
                        "TwoGroup fast_split={fast_split} must satisfy 1 <= fast_split < n_groups ({n_groups})"
                    )));
                }
                let mut map = Vec::with_capacity(n_groups);
                for g in 0..n_groups {
                    map.push(usize::from(g >= fast_split));
                }
                (2_usize, map, vec![(0, fast_split), (fast_split, n_groups)])
            }
        };
        if !validate_coarse_group_map(&fine_to_coarse, n_coarse) {
            return Err(SolverErr::InvalidInput(
                "C24 validate_coarse_group_map rejected group collapse".to_string(),
            ));
        }
        Ok(Self {
            n_fine: n_groups,
            n_coarse,
            fine_to_coarse,
            coarse_bounds,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum CoarseFaceSlot {
    ZeroArea,
    Interior {
        owner: usize,
        neighbor: usize,
        k_ii: usize,
        k_jj: usize,
        k_ij: usize,
        k_ji: usize,
        area: f64,
        d_own: f64,
        d_nei: f64,
    },
    Boundary {
        owner: usize,
        k_ii: usize,
        area: f64,
        bnd_idx: usize,
    },
}

/// Precomputed mesh sparsity slots and fine-group face transmissibilities / Marshak boundary tables.
#[derive(Clone, Debug)]
struct CmfdMeshCache {
    n_cells: usize,
    n_faces: usize,
    n_groups: usize,
    mode: TransportMode,
    cell_volumes: Vec<f64>,
    bz2: f64,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    diag_slots: Vec<usize>,
    faces: Vec<CoarseFaceSlot>,
    /// Group-major `[g * n_faces + f_idx]` interior harmonic transmissibilities.
    fine_tau0: Vec<f64>,
    /// Group-major `[g * n_bnd + bnd_idx]` boundary Marshak `[h00, h02]` entries.
    fine_bnd_h: Vec<[f64; 2]>,
    /// Pre-collapsed per-cell scattering column sums `[(i * gc + c_dst) * ng + g_src]`.
    scat_col: Vec<f64>,
    /// Unweighted scattering block sums `[i * gc * gc + c_dst * gc + c_src]`.
    sum_s_unw: Vec<f64>,
}

fn find_csr_slot(
    indptr: &[u32],
    indices: &[u32],
    row: usize,
    col: usize,
) -> Result<usize, SolverErr> {
    let col_u32 = usize_to_u32(col)?;
    atome_kernel::bsr::find_bsr_entry(indptr, indices, row, col_u32).ok_or_else(|| {
        SolverErr::InvalidInput(format!("missing CSR sparsity entry ({row}, {col})"))
    })
}

fn validate_xs_dims(mesh: &dyn GeometryEngine, xs: &MacroXsField) -> Result<(), SolverErr> {
    let nc = mesh.num_cells();
    let ng = xs.n_groups;
    if nc == 0 || ng == 0 || xs.n_cells != nc {
        return Err(SolverErr::InvalidInput(
            "CMFD requires non-empty mesh matching MacroXsField n_cells and n_groups > 0"
                .to_string(),
        ));
    }
    if xs.sig_t.len() != nc * ng
        || xs.d0.len() != nc * ng
        || xs.d2.len() != nc * ng
        || xs.nu_sig_f.len() != nc * ng
        || xs.chi.len() != nc * ng
        || xs.sig_s0_cells.len() != nc
    {
        return Err(SolverErr::InvalidInput(
            "MacroXsField slice lengths do not match n_cells * n_groups".to_string(),
        ));
    }
    Ok(())
}

fn precompute_scatter_columns(
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
) -> (Vec<f64>, Vec<f64>) {
    let nc = xs.n_cells;
    let ng = xs.n_groups;
    let gc = group_map.n_coarse;
    let mut scat_col = vec![0.0_f64; nc * gc * ng];
    let mut sum_s_unw = vec![0.0_f64; nc * gc * gc];

    for (i, s0_i) in xs.sig_s0_cells.iter().enumerate() {
        let cell_off = i * gc * ng;
        let unw_off = i * gc * gc;
        for (c_dst, &(gs_d, ge_d)) in group_map.coarse_bounds.iter().enumerate() {
            let dst_off = cell_off + c_dst * ng;
            for g_dst in gs_d..ge_d {
                let (rs, re) = csr_row_range(&s0_i.indptr, g_dst);
                for (&col_u32, &s_val) in s0_i.indices[rs..re].iter().zip(&s0_i.values[rs..re]) {
                    let g_src = u32_to_usize(col_u32);
                    let c_src = group_map.fine_to_coarse[g_src];
                    scat_col[dst_off + g_src] += s_val;
                    sum_s_unw[unw_off + c_dst * gc + c_src] += s_val;
                }
            }
        }
    }
    (scat_col, sum_s_unw)
}

impl CmfdMeshCache {
    fn build(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        mode: TransportMode,
        group_map: &CoarseGroupMap,
    ) -> Result<Self, SolverErr> {
        validate_xs_dims(mesh, xs)?;
        let pattern = MeshSparsityPattern::build(mesh)?;
        let nc = pattern.n_cells();
        let ng = xs.n_groups;
        let faces_desc = mesh.faces();
        let n_faces = faces_desc.len();
        let indptr = pattern.indptr().to_vec();
        let indices = pattern.indices().to_vec();
        let mut diag_slots = Vec::with_capacity(nc);
        for i in 0..nc {
            diag_slots.push(find_csr_slot(&indptr, &indices, i, i)?);
        }

        let mut faces = Vec::with_capacity(n_faces);
        let mut fine_tau0 = vec![0.0_f64; ng * n_faces];
        let mut bnd_entries: Vec<(usize, f64, &BoundaryCond)> = Vec::new();

        for (f_idx, f) in faces_desc.iter().enumerate() {
            if f.area_cm2 <= 0.0 {
                faces.push(CoarseFaceSlot::ZeroArea);
                continue;
            }
            match &f.kind {
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } => {
                    let i = f.owner;
                    let j = *neighbor;
                    let d_nei = *d_neighbor_cm;
                    if d_nei <= 0.0 || !d_nei.is_finite() {
                        return Err(SolverErr::InvalidInput(
                            "invalid interior face neighbor distance".to_string(),
                        ));
                    }
                    let k_ii = diag_slots[i];
                    let k_jj = diag_slots[j];
                    let k_ij = find_csr_slot(&indptr, &indices, i, j)?;
                    let k_ji = find_csr_slot(&indptr, &indices, j, i)?;
                    for g in 0..ng {
                        let d0_i = xs.d0[i * ng + g];
                        let d0_j = xs.d0[j * ng + g];
                        if d0_i <= 0.0 || d0_j <= 0.0 {
                            return Err(SolverErr::InvalidInput(
                                "non-positive diffusion coefficient d0".to_string(),
                            ));
                        }
                        fine_tau0[g * n_faces + f_idx] =
                            f.area_cm2 / (f.d_owner_cm / d0_i + d_nei / d0_j);
                    }
                    faces.push(CoarseFaceSlot::Interior {
                        owner: i,
                        neighbor: j,
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                        area: f.area_cm2,
                        d_own: f.d_owner_cm,
                        d_nei,
                    });
                }
                FaceKind::Boundary(bc) => {
                    let i = f.owner;
                    let bnd_idx = bnd_entries.len();
                    bnd_entries.push((i, f.d_owner_cm, bc));
                    faces.push(CoarseFaceSlot::Boundary {
                        owner: i,
                        k_ii: diag_slots[i],
                        area: f.area_cm2,
                        bnd_idx,
                    });
                }
            }
        }

        let fine_bnd_h = Self::build_boundary_table(&bnd_entries, mode, xs)?;
        let (scat_col, sum_s_unw) = precompute_scatter_columns(xs, group_map);

        Ok(Self {
            n_cells: nc,
            n_faces,
            n_groups: ng,
            mode,
            cell_volumes: mesh.cell_volumes().to_vec(),
            bz2: mesh.axial_buckling_sq().unwrap_or(0.0),
            indptr,
            indices,
            diag_slots,
            faces,
            fine_tau0,
            fine_bnd_h,
            scat_col,
            sum_s_unw,
        })
    }

    fn build_boundary_table(
        bnd_entries: &[(usize, f64, &BoundaryCond)],
        mode: TransportMode,
        xs: &MacroXsField,
    ) -> Result<Vec<[f64; 2]>, SolverErr> {
        let ng = xs.n_groups;
        let n_bnd = bnd_entries.len();
        let mut out = vec![[0.0_f64; 2]; ng * n_bnd];
        for g in 0..ng {
            let g_off = g * n_bnd;
            for (bnd_idx, &(i, d_own, bc)) in bnd_entries.iter().enumerate() {
                let idx = i * ng + g;
                let d0 = xs.d0[idx];
                let d2 = xs.d2[idx];
                let h = match (mode, bc) {
                    (_, BoundaryCond::MmsFlux(_)) => {
                        return Err(SolverErr::InvalidInput(
                            "CMFD does not accept BoundaryCond::MmsFlux faces".to_string(),
                        ));
                    }
                    (_, BoundaryCond::DirichletZero) => [d0 / d_own, 0.0],
                    (TransportMode::DiffusionP1, BoundaryCond::Albedo(alphas)) => {
                        let alpha = *alphas.get(g).ok_or_else(|| {
                            SolverErr::InvalidInput("Albedo vec shorter than n_groups".to_string())
                        })?;
                        [marshak_p1_robin_f64(alpha, d0, d_own)?, 0.0]
                    }
                    (TransportMode::TransportSp3, BoundaryCond::Albedo(alphas)) => {
                        let alpha = *alphas.get(g).ok_or_else(|| {
                            SolverErr::InvalidInput("Albedo vec shorter than n_groups".to_string())
                        })?;
                        let m = marshak_surface_matrix_f64(alpha, d0, d2, d_own)?;
                        [m[0][0], m[0][1]]
                    }
                };
                out[g_off + bnd_idx] = h;
            }
        }
        Ok(out)
    }
}

/// Collapses fine-group flux `phi` (`TransportSp3` or `DiffusionP1`) into coarse scalar flux
/// `Phi_C[c * n_cells + i] = sum_{g in C} phi0[g, i]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `phi` length mismatches `(mode, n_cells, group_map.n_fine)`.
pub fn condense_coarse_flux(
    mode: TransportMode,
    n_cells: usize,
    group_map: &CoarseGroupMap,
    phi: &[f64],
) -> Result<Vec<f64>, SolverErr> {
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * n_cells,
        TransportMode::DiffusionP1 => n_cells,
    };
    if phi.len() != group_map.n_fine * dof_g {
        return Err(SolverErr::InvalidInput(
            "condense_coarse_flux vector length mismatch".to_string(),
        ));
    }
    let mut phi_c = vec![0.0_f64; group_map.n_coarse * n_cells];
    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        let c_off = c * n_cells;
        for g in gs..ge {
            let g_off = g * dof_g;
            match mode {
                TransportMode::TransportSp3 => {
                    for i in 0..n_cells {
                        phi_c[c_off + i] += phi[g_off + 2 * i] - 2.0 * phi[g_off + 2 * i + 1];
                    }
                }
                TransportMode::DiffusionP1 => {
                    for i in 0..n_cells {
                        phi_c[c_off + i] += phi[g_off + i];
                    }
                }
            }
        }
    }
    Ok(phi_c)
}

/// Non-symmetric `ILU(0)` (with diagonal-damped / Jacobi fallback) preconditioner for coarse CSR systems.
#[derive(Clone, Debug)]
enum CoarseCsrPrecond {
    Ilu0 {
        n: usize,
        indptr: Vec<u32>,
        indices: Vec<u32>,
        diag_slots: Vec<usize>,
        lu: Vec<f64>,
        inv_diag: Vec<f64>,
    },
    Jacobi {
        inv_diag: Vec<f64>,
    },
}

impl CoarseCsrPrecond {
    fn try_factor_ilu0(
        mat: &CsrMatrixF64,
        diag_slots: &[usize],
        diag_shift: f64,
        pivot_floor: f64,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = u32_to_usize(mat.n_rows);
        let mut lu = mat.values.clone();
        if diag_shift > 0.0 {
            for &ds in diag_slots {
                lu[ds] += diag_shift;
            }
        }
        let mut inv_diag = vec![0.0_f64; n];

        for i in 0..n {
            let rs = u32_to_usize(mat.indptr[i]);
            let ds = diag_slots[i];
            let re = u32_to_usize(mat.indptr[i + 1]);
            for k in rs..ds {
                let j = u32_to_usize(mat.indices[k]);
                let l_ik = lu[k] * inv_diag[j];
                if !l_ik.is_finite() {
                    return None;
                }
                lu[k] = l_ik;
                let j_ds = diag_slots[j];
                let j_re = u32_to_usize(mat.indptr[j + 1]);
                let mut pi = k + 1;
                let mut pj = j_ds + 1;
                while pi < re && pj < j_re {
                    let ci = mat.indices[pi];
                    let cj = mat.indices[pj];
                    match ci.cmp(&cj) {
                        Ordering::Equal => {
                            lu[pi] -= l_ik * lu[pj];
                            pi += 1;
                            pj += 1;
                        }
                        Ordering::Less => pi += 1,
                        Ordering::Greater => pj += 1,
                    }
                }
            }
            let d = lu[ds];
            if !d.is_finite() || d <= pivot_floor {
                return None;
            }
            inv_diag[i] = 1.0 / d;
        }
        Some((lu, inv_diag))
    }

    fn build(mat: &CsrMatrixF64, diag_slots: &[usize]) -> Result<Self, SolverErr> {
        let n = u32_to_usize(mat.n_rows);
        if diag_slots.len() != n {
            return Err(SolverErr::InvalidInput(
                "CoarseCsrPrecond diag_slots length mismatch".to_string(),
            ));
        }
        let mut sum_diag = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        for &ds in diag_slots {
            let d = mat.values[ds];
            sum_diag += d.abs();
            if d < min_diag {
                min_diag = d;
            }
        }
        let mean_diag = (sum_diag / usize_to_f64(n.max(1))).max(1.0e-30);
        let pivot_floor = 1.0e-12 * mean_diag;

        if let Some((lu, inv_diag)) = Self::try_factor_ilu0(mat, diag_slots, 0.0, pivot_floor) {
            return Ok(Self::Ilu0 {
                n,
                indptr: mat.indptr.clone(),
                indices: mat.indices.clone(),
                diag_slots: diag_slots.to_vec(),
                lu,
                inv_diag,
            });
        }

        let base_shift = if min_diag <= 0.0 {
            (-min_diag) + 0.1 * mean_diag
        } else {
            0.1 * mean_diag
        };
        for mult in [1.0, 4.0, 16.0] {
            if let Some((lu, inv_diag)) =
                Self::try_factor_ilu0(mat, diag_slots, base_shift * mult, pivot_floor)
            {
                return Ok(Self::Ilu0 {
                    n,
                    indptr: mat.indptr.clone(),
                    indices: mat.indices.clone(),
                    diag_slots: diag_slots.to_vec(),
                    lu,
                    inv_diag,
                });
            }
        }

        let mut inv_diag = Vec::with_capacity(n);
        for &ds in diag_slots {
            let d = mat.values[ds];
            let safe_d = if d.abs() >= pivot_floor {
                d
            } else if d < 0.0 {
                -pivot_floor
            } else {
                pivot_floor
            };
            inv_diag.push(1.0 / safe_d);
        }
        Ok(Self::Jacobi { inv_diag })
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Ilu0 {
                n,
                indptr,
                indices,
                diag_slots,
                lu,
                inv_diag,
            } => {
                for i in 0..*n {
                    let rs = u32_to_usize(indptr[i]);
                    let ds = diag_slots[i];
                    let mut sum = r[i];
                    for idx in rs..ds {
                        sum -= lu[idx] * z[u32_to_usize(indices[idx])];
                    }
                    z[i] = sum;
                }
                for i in (0..*n).rev() {
                    let ds = diag_slots[i];
                    let re = u32_to_usize(indptr[i + 1]);
                    let mut sum = z[i];
                    for idx in (ds + 1)..re {
                        sum -= lu[idx] * z[u32_to_usize(indices[idx])];
                    }
                    z[i] = sum * inv_diag[i];
                }
            }
            Self::Jacobi { inv_diag } => {
                for ((zi, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                    *zi = ri * di;
                }
            }
        }
    }
}

/// Condensed `1`-group or `2`-group non-symmetric CMFD operator preserving exact fine-group
/// reaction rates, net face currents, and boundary currents.
#[derive(Clone, Debug)]
pub struct CoarseCmfdOperator {
    /// Number of spatial mesh cells.
    pub n_cells: usize,
    /// Number of coarse energy groups (`1` or `2`).
    pub n_coarse: usize,
    /// Cell volumes `[cm^3]`.
    pub cell_volumes: Vec<f64>,
    /// Non-symmetric within-coarse-group CSR operators `[n_coarse]`.
    pub within_group: Vec<CsrMatrixF64>,
    /// Diagonal entry index per cell inside each `within_group[c]`.
    pub diag_slots: Vec<usize>,
    /// Flux-weighted coarse removal cross-section `[i * n_coarse + c]`.
    pub sig_r_coarse: Vec<f64>,
    /// Flux-weighted coarse diffusion coefficient `[i * n_coarse + c]`.
    pub d_coarse: Vec<f64>,
    /// Inter-coarse-group scattering `[i * n_coarse * n_coarse + c_dst * n_coarse + c_src]`.
    pub sig_s_offdiag: Vec<f64>,
    /// Whether any cell exhibits coarse upscatter (`c_src > c_dst`).
    pub has_upscatter: bool,
    /// Flux-weighted coarse fission neutron production `[i * n_coarse + c]`.
    pub nu_sig_f: Vec<f64>,
    /// Summed coarse fission spectrum `[i * n_coarse + c]`.
    pub chi: Vec<f64>,
    /// Coarse harmonic face transmissibility `tau_{C,f}` (`[c * n_faces + f]`, `0` on boundary).
    pub tau_faces: Vec<f64>,
    /// Coarse face coupling correction `d_hat_{C,f}` (`[c * n_faces + f]`, `0` on boundary).
    pub d_hat_faces: Vec<f64>,
    /// Coarse boundary equivalence coefficient `H_{C,b}` (`[c * n_faces + f]`, `0` on interior).
    pub h_bnd_faces: Vec<f64>,
}

impl CoarseCmfdOperator {
    /// Total coarse degrees of freedom (`n_coarse * n_cells`).
    #[must_use]
    pub fn total_dof(&self) -> usize {
        self.n_coarse * self.n_cells
    }

    /// Evaluates `y = M_cmfd * x` (within-group loss/leakage minus inter-coarse-group scatter).
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `x.len() != self.total_dof()`.
    pub fn apply_m(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        if x.len() != gc * nc {
            return Err(SolverErr::InvalidInput(
                "CoarseCmfdOperator::apply_m length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; gc * nc];
        for c in 0..gc {
            let s = c * nc;
            p1_matvec(&self.within_group[c], &x[s..s + nc], &mut y[s..s + nc]);
        }
        if gc > 1 {
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let base = i * gc * gc;
                for c_dst in 0..gc {
                    let mut scat = 0.0_f64;
                    for c_src in 0..gc {
                        if c_src != c_dst {
                            scat +=
                                self.sig_s_offdiag[base + c_dst * gc + c_src] * x[c_src * nc + i];
                        }
                    }
                    if scat != 0.0 {
                        y[c_dst * nc + i] -= vol * scat;
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = F_cmfd * x` (coarse fission source).
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `x.len() != self.total_dof()`.
    pub fn apply_f(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        if x.len() != gc * nc {
            return Err(SolverErr::InvalidInput(
                "CoarseCmfdOperator::apply_f length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; gc * nc];
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * gc;
            let mut fiss = 0.0_f64;
            for c_src in 0..gc {
                fiss += self.nu_sig_f[base + c_src] * x[c_src * nc + i];
            }
            let src = vol * fiss;
            if src != 0.0 {
                for c_dst in 0..gc {
                    let c_val = self.chi[base + c_dst];
                    if c_val != 0.0 {
                        y[c_dst * nc + i] += c_val * src;
                    }
                }
            }
        }
        Ok(y)
    }

    fn build_preconds(&self) -> Result<Vec<CoarseCsrPrecond>, SolverErr> {
        self.within_group
            .iter()
            .map(|mat| CoarseCsrPrecond::build(mat, &self.diag_slots))
            .collect()
    }

    fn solve_within_group(
        mat: &CsrMatrixF64,
        precond: &CoarseCsrPrecond,
        rhs: &[f64],
        x0: Option<&[f64]>,
        tol: f64,
        max_iter: usize,
        gmres_restart: usize,
    ) -> Result<Vec<f64>, SolverErr> {
        let n = rhs.len();
        let mut scratch = vec![0.0_f64; n];
        let apply_a = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
            let mut out = vec![0.0_f64; n];
            p1_matvec(mat, v, &mut out);
            Ok(out)
        };
        let mut apply_prec = |r: &[f64]| -> Result<Vec<f64>, SolverErr> {
            precond.apply(r, &mut scratch);
            Ok(scratch.clone())
        };
        match bicgstab_matrix_free(n, apply_a, &mut apply_prec, rhs, x0, tol, max_iter) {
            Ok((sol, _)) => Ok(sol),
            Err(SolverErr::NonConverged(_)) => {
                let mut scratch_g = vec![0.0_f64; n];
                let apply_a_g = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
                    let mut out = vec![0.0_f64; n];
                    p1_matvec(mat, v, &mut out);
                    Ok(out)
                };
                let apply_prec_g = |r: &[f64]| -> Result<Vec<f64>, SolverErr> {
                    precond.apply(r, &mut scratch_g);
                    Ok(scratch_g.clone())
                };
                let (sol, _) = gmres_matrix_free(
                    n,
                    apply_a_g,
                    apply_prec_g,
                    rhs,
                    x0,
                    gmres_restart.max(5),
                    tol,
                    8,
                )?;
                Ok(sol)
            }
            Err(e) => Err(e),
        }
    }

    fn solve_m_inv(
        &self,
        preconds: &[CoarseCsrPrecond],
        rhs: &[f64],
        x_init: Option<&[f64]>,
        tol: f64,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<Vec<f64>, SolverErr> {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        let total = gc * nc;
        let b_norm = dot(rhs, rhs).sqrt();
        if b_norm == 0.0 {
            return Ok(vec![0.0_f64; total]);
        }
        let mut x = match x_init {
            Some(init) if init.len() == total => init.to_vec(),
            _ => vec![0.0_f64; total],
        };
        let mut group_rhs = vec![0.0_f64; nc];
        let upscat = self.has_upscatter && gc > 1;
        let max_sweeps = if upscat { 80 } else { 1 };
        let within_tol = if upscat {
            (tol * 0.25).max(1.0e-12)
        } else {
            tol
        };

        for sweep in 0..max_sweeps {
            let mut max_delta = 0.0_f64;
            let mut max_norm = 0.0_f64;
            for (c, precond_c) in preconds.iter().enumerate().take(gc) {
                let off = c * nc;
                group_rhs.copy_from_slice(&rhs[off..off + nc]);
                if gc > 1 {
                    for (i, &vol) in self.cell_volumes.iter().enumerate() {
                        let base = i * gc * gc + c * gc;
                        let mut scat = 0.0_f64;
                        for c_src in 0..gc {
                            if c_src != c {
                                scat += self.sig_s_offdiag[base + c_src] * x[c_src * nc + i];
                            }
                        }
                        group_rhs[i] += vol * scat;
                    }
                }
                let g_x0 = if x_init.is_some() || sweep > 0 {
                    Some(&x[off..off + nc])
                } else {
                    None
                };
                let sol = Self::solve_within_group(
                    &self.within_group[c],
                    precond_c,
                    &group_rhs,
                    g_x0,
                    within_tol,
                    max_inner,
                    gmres_restart,
                )?;
                if upscat {
                    for (&sk, &xk) in sol.iter().zip(&x[off..off + nc]) {
                        max_delta = max_delta.max((sk - xk).abs());
                        max_norm = max_norm.max(sk.abs());
                    }
                }
                x[off..off + nc].copy_from_slice(&sol);
            }
            if !upscat || max_delta <= tol * max_norm.max(1.0) {
                return Ok(x);
            }
        }
        Err(SolverErr::NonConverged(
            "coarse upscatter Gauss-Seidel sweep did not converge".to_string(),
        ))
    }

    fn apply_precond_gs(&self, preconds: &[CoarseCsrPrecond], r: &[f64]) -> Vec<f64> {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        let mut z = vec![0.0_f64; gc * nc];
        if gc == 1 {
            preconds[0].apply(r, &mut z);
            return z;
        }
        let mut rhs_c = vec![0.0_f64; nc];
        for (c, precond_c) in preconds.iter().enumerate().take(gc) {
            let off = c * nc;
            rhs_c.copy_from_slice(&r[off..off + nc]);
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let base = i * gc * gc + c * gc;
                let mut scat = 0.0_f64;
                for c_src in 0..c {
                    scat += self.sig_s_offdiag[base + c_src] * z[c_src * nc + i];
                }
                rhs_c[i] += vol * scat;
            }
            precond_c.apply(&rhs_c, &mut z[off..off + nc]);
        }
        z
    }

    fn shifted_wielandt_step(
        &self,
        preconds: &[CoarseCsrPrecond],
        k_cfg: (f64, f64, f64, usize, usize),
        phi: &[f64],
        q: &[f64],
    ) -> Result<(f64, Vec<f64>, Vec<f64>), SolverErr> {
        let (k, k_prev, inner_tol, max_inner, gmres_restart) = k_cfg;
        let total = self.total_dof();
        let mut k_s = wielandt_shift_f64(k, k_prev, 0.05, 5.0)?;

        for attempt in 0..6 {
            let inv_k = 1.0 / k;
            let inv_ks = 1.0 / k_s;
            let rhs: Vec<f64> = q.iter().map(|&qi| (inv_k - inv_ks) * qi).collect();
            let inner_p = (inner_tol * 0.1).clamp(1.0e-12, 1.0e-5);
            let apply_shifted = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
                let mut mv = self.apply_m(v)?;
                let fv = self.apply_f(v)?;
                for (o, &f) in mv.iter_mut().zip(&fv) {
                    *o -= inv_ks * f;
                }
                Ok(mv)
            };
            let apply_prec = |r: &[f64]| -> Result<Vec<f64>, SolverErr> {
                if attempt == 0 {
                    Ok(self.apply_precond_gs(preconds, r))
                } else {
                    self.solve_m_inv(preconds, r, None, inner_p, max_inner, gmres_restart)
                }
            };
            let lin_res = if attempt == 0 {
                match bicgstab_matrix_free(
                    total,
                    apply_shifted,
                    apply_prec,
                    &rhs,
                    Some(phi),
                    inner_tol,
                    max_inner.min(80),
                ) {
                    Ok(ok) => Ok(ok),
                    Err(SolverErr::NonConverged(_)) => gmres_matrix_free(
                        total,
                        apply_shifted,
                        apply_prec,
                        &rhs,
                        Some(phi),
                        gmres_restart.max(20),
                        inner_tol,
                        6,
                    ),
                    Err(e) => Err(e),
                }
            } else {
                gmres_matrix_free(
                    total,
                    apply_shifted,
                    apply_prec,
                    &rhs,
                    Some(phi),
                    gmres_restart.max(20),
                    inner_tol,
                    6,
                )
            };
            if let Ok((phi_t, _)) = lin_res {
                let q_t = self.apply_f(&phi_t)?;
                let qq = dot(q, q);
                let qq_t = dot(q, &q_t);
                if qq_t > 0.0 && qq_t.is_finite() {
                    let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                    if inv_k_new > 0.0 && inv_k_new.is_finite() {
                        return Ok((1.0 / inv_k_new, phi_t, q_t));
                    }
                }
            }
            k_s = wielandt_shift_raise_f64(k_s, k, 0.05)?;
        }

        let phi_t =
            self.solve_m_inv(preconds, q, Some(phi), inner_tol, max_inner, gmres_restart)?;
        let q_t = self.apply_f(&phi_t)?;
        let qq = dot(q, q);
        let qq_t = dot(q, &q_t);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(SolverErr::NonConverged(
                "coarse CMFD eigensolve failed to keep positive Rayleigh quotient".to_string(),
            ));
        }
        Ok((qq_t / qq, phi_t, q_t))
    }

    /// Solves the non-symmetric coarse CMFD generalized eigenvalue problem
    /// `M_cmfd Phi = (1 / k_cmfd) F_cmfd Phi` via Wielandt-shifted GMRES/BiCGSTAB with ILU(0).
    ///
    /// # Errors
    /// Returns [`SolverErr`] if initial guess is non-fissile, preconditioning fails, or iterations do not converge.
    pub fn solve_eigenvalue(
        &self,
        k_init: f64,
        phi_init: &[f64],
        tol: f64,
        max_outer: usize,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<(f64, Vec<f64>, usize), SolverErr> {
        let total = self.total_dof();
        if phi_init.len() != total
            || !k_init.is_finite()
            || k_init <= 0.0
            || !tol.is_finite()
            || tol <= 0.0
        {
            return Err(SolverErr::InvalidInput(
                "invalid CoarseCmfdOperator::solve_eigenvalue inputs".to_string(),
            ));
        }
        let preconds = self.build_preconds()?;
        let mut phi = phi_init.to_vec();
        let mut q = self.apply_f(&phi)?;
        let q0_norm = dot(&q, &q).sqrt();
        if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
            return Err(SolverErr::InvalidInput(
                "coarse fission source vanished".to_string(),
            ));
        }
        for v in &mut phi {
            *v /= q0_norm;
        }
        for v in &mut q {
            *v /= q0_norm;
        }

        let m_phi0 = self.apply_m(&phi)?;
        let inv_k0 = 1.0 / k_init;
        let res0 = m_phi0
            .iter()
            .zip(&q)
            .map(|(&m, &qi)| (m - inv_k0 * qi).powi(2))
            .sum::<f64>()
            .sqrt();
        if res0 <= tol {
            return Ok((k_init, phi, 0));
        }

        let mut k = k_init;
        let mut k_prev = k_init;
        let mut outer_rel = res0.clamp(1.0e-6, 1.0);
        let warm_limit = usize::from(res0 >= 0.05);

        for iter in 0..max_outer {
            let inner_tol = eisenstat_walker_tol(outer_rel, (tol * 0.01).min(1.0e-12));
            let (k_next, phi_t, q_t) = if iter < warm_limit {
                let pt = self.solve_m_inv(
                    &preconds,
                    &q,
                    Some(&phi),
                    inner_tol,
                    max_inner,
                    gmres_restart,
                )?;
                let qt = self.apply_f(&pt)?;
                let qq = dot(&q, &q);
                let qq_t = dot(&q, &qt);
                if qq_t <= 0.0 || !qq_t.is_finite() {
                    return Err(SolverErr::NonConverged(
                        "non-positive coarse warmup Rayleigh quotient".to_string(),
                    ));
                }
                (qq_t / qq, pt, qt)
            } else {
                self.shifted_wielandt_step(
                    &preconds,
                    (k, k_prev, inner_tol, max_inner, gmres_restart),
                    &phi,
                    &q,
                )?
            };

            let qt_norm = dot(&q_t, &q_t).sqrt();
            if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
                return Err(SolverErr::NonConverged(
                    "coarse fission norm collapsed".to_string(),
                ));
            }
            let phi_next: Vec<f64> = phi_t.iter().map(|&v| v / qt_norm).collect();
            let q_next: Vec<f64> = q_t.iter().map(|&v| v / qt_norm).collect();
            let dk = (k_next - k).abs();
            let dq = q_next
                .iter()
                .zip(&q)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            outer_rel = dq.max(dk / k_next.max(1.0e-30));
            k_prev = k;
            k = k_next;
            phi = phi_next;
            q = q_next;

            if dk <= tol * k.max(1.0) && dq <= tol {
                return Ok((k, phi, iter + 1));
            }
        }
        Err(SolverErr::NonConverged(format!(
            "coarse CMFD eigensolve did not converge in {max_outer} iterations"
        )))
    }
}

struct CellCollapseOut {
    phi_c_pos: Vec<f64>,
    sig_r_coarse: Vec<f64>,
    sig_bz_coarse: Vec<f64>,
    d_coarse: Vec<f64>,
    sig_s_offdiag: Vec<f64>,
    has_upscatter: bool,
    nu_sig_f: Vec<f64>,
    chi: Vec<f64>,
}

fn transpose_flux_by_cell(
    mode: TransportMode,
    nc: usize,
    ng: usize,
    bz2: f64,
    phi: &[f64],
) -> (Vec<f64>, Option<Vec<f64>>) {
    let mut p0_cell = vec![0.0_f64; nc * ng];
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    for g in 0..ng {
        let xg = &phi[g * dof_g..(g + 1) * dof_g];
        match mode {
            TransportMode::TransportSp3 => {
                for (i, pair) in xg.as_chunks::<2>().0.iter().enumerate() {
                    p0_cell[i * ng + g] = pair[0] - 2.0 * pair[1];
                }
            }
            TransportMode::DiffusionP1 => {
                for (i, &val) in xg.iter().enumerate() {
                    p0_cell[i * ng + g] = val;
                }
            }
        }
    }
    let p0h_cell = if bz2 != 0.0 && mode == TransportMode::TransportSp3 {
        let mut buf = vec![0.0_f64; nc * ng];
        for g in 0..ng {
            let xg = &phi[g * dof_g..(g + 1) * dof_g];
            for (i, pair) in xg.as_chunks::<2>().0.iter().enumerate() {
                buf[i * ng + g] = pair[0];
            }
        }
        Some(buf)
    } else {
        None
    };
    (p0_cell, p0h_cell)
}

fn collapse_cell_xs(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    flux_floor: f64,
) -> CellCollapseOut {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let gc = group_map.n_coarse;
    let mut phi_c_raw = vec![0.0_f64; gc * nc];
    let mut phi_c_pos = vec![flux_floor; gc * nc];
    let mut sig_r_coarse = vec![0.0_f64; nc * gc];
    let mut sig_bz_coarse = vec![0.0_f64; nc * gc];
    let mut d_coarse = vec![0.0_f64; nc * gc];
    let mut nu_sig_f = vec![0.0_f64; nc * gc];
    let mut chi = vec![0.0_f64; nc * gc];
    let mut sig_s_offdiag = vec![0.0_f64; nc * gc * gc];
    let mut has_upscatter = false;

    let (p0_cell, p0h_cell) = transpose_flux_by_cell(cache.mode, nc, ng, cache.bz2, phi);
    let mut scat_rates = vec![0.0_f64; gc * gc];

    for i in 0..nc {
        let xs_base = i * ng;
        let p0_i = &p0_cell[xs_base..xs_base + ng];
        let p0h_i = p0h_cell
            .as_deref()
            .map_or(p0_i, |b| &b[xs_base..xs_base + ng]);
        let scat_cell = &cache.scat_col[i * gc * ng..(i + 1) * gc * ng];
        let unw_cell = &cache.sum_s_unw[i * gc * gc..(i + 1) * gc * gc];
        scat_rates.fill(0.0);

        for c_dst in 0..gc {
            let col_dst = &scat_cell[c_dst * ng..(c_dst + 1) * ng];
            for (c_src, &(gs_s, ge_s)) in group_map.coarse_bounds.iter().enumerate() {
                let mut acc = 0.0_f64;
                for g_src in gs_s..ge_s {
                    acc += col_dst[g_src] * p0_i[g_src];
                }
                scat_rates[c_dst * gc + c_src] = acc;
            }
        }

        for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
            let (mut sum_p0, mut sum_st, mut sum_d0, mut sum_d0h, mut sum_nsf, mut sum_chi) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut uw_st, mut uw_d0, mut uw_nsf) = (0.0_f64, 0.0_f64, 0.0_f64);
            let count_f = usize_to_f64(ge - gs);
            for g in gs..ge {
                let idx = xs_base + g;
                let p0 = p0_i[g];
                sum_p0 += p0;
                sum_st += xs.sig_t[idx] * p0;
                sum_d0 += xs.d0[idx] * p0;
                sum_d0h += xs.d0[idx] * p0h_i[g];
                sum_nsf += xs.nu_sig_f[idx] * p0;
                sum_chi += xs.chi[idx];
                uw_st += xs.sig_t[idx];
                uw_d0 += xs.d0[idx];
                uw_nsf += xs.nu_sig_f[idx];
            }

            phi_c_raw[c * nc + i] = sum_p0;
            let out_idx = i * gc + c;
            chi[out_idx] = sum_chi;
            if sum_p0 > flux_floor {
                phi_c_pos[c * nc + i] = sum_p0;
                sig_r_coarse[out_idx] = (sum_st - scat_rates[c * gc + c]) / sum_p0;
                let d_val = sum_d0 / sum_p0;
                d_coarse[out_idx] = if d_val > 0.0 && d_val.is_finite() {
                    d_val
                } else {
                    uw_d0 / count_f
                };
                sig_bz_coarse[out_idx] = cache.bz2 * sum_d0h / sum_p0;
                nu_sig_f[out_idx] = sum_nsf / sum_p0;
            } else {
                phi_c_pos[c * nc + i] = flux_floor;
                sig_r_coarse[out_idx] = (uw_st - unw_cell[c * gc + c]) / count_f;
                d_coarse[out_idx] = uw_d0 / count_f;
                sig_bz_coarse[out_idx] = cache.bz2 * d_coarse[out_idx];
                nu_sig_f[out_idx] = uw_nsf / count_f;
            }
        }

        if gc > 1 {
            let s_base = i * gc * gc;
            for c_dst in 0..gc {
                for c_src in 0..gc {
                    if c_src == c_dst {
                        continue;
                    }
                    let (gs_s, ge_s) = group_map.coarse_bounds[c_src];
                    let val = if phi_c_raw[c_src * nc + i] > flux_floor {
                        scat_rates[c_dst * gc + c_src] / phi_c_raw[c_src * nc + i]
                    } else {
                        unw_cell[c_dst * gc + c_src] / usize_to_f64(ge_s - gs_s)
                    };
                    sig_s_offdiag[s_base + c_dst * gc + c_src] = val;
                    has_upscatter |= c_src > c_dst && val != 0.0;
                }
            }
        }
    }

    CellCollapseOut {
        phi_c_pos,
        sig_r_coarse,
        sig_bz_coarse,
        d_coarse,
        sig_s_offdiag,
        has_upscatter,
        nu_sig_f,
        chi,
    }
}

fn accumulate_coarse_face_currents(
    cache: &CmfdMeshCache,
    phi: &[f64],
    gs: usize,
    ge: usize,
    face_j0: Option<&[f64]>,
) -> Vec<f64> {
    let nc = cache.n_cells;
    let nf = cache.n_faces;
    let mut aj_faces = vec![0.0_f64; nf];
    if let Some(j0) = face_j0 {
        for g in gs..ge {
            let j_g = &j0[g * nf..(g + 1) * nf];
            for (f_idx, &slot) in cache.faces.iter().enumerate() {
                match slot {
                    CoarseFaceSlot::ZeroArea => {}
                    CoarseFaceSlot::Interior { area, .. }
                    | CoarseFaceSlot::Boundary { area, .. } => {
                        aj_faces[f_idx] += area * j_g[f_idx];
                    }
                }
            }
        }
        return aj_faces;
    }

    let n_bnd = cache.fine_bnd_h.len() / cache.n_groups.max(1);
    let dof_g = match cache.mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    for g in gs..ge {
        let tau_g = &cache.fine_tau0[g * nf..(g + 1) * nf];
        let bnd_g = &cache.fine_bnd_h[g * n_bnd..(g + 1) * n_bnd];
        let phi_g = &phi[g * dof_g..(g + 1) * dof_g];
        for (f_idx, &slot) in cache.faces.iter().enumerate() {
            match slot {
                CoarseFaceSlot::ZeroArea => {}
                CoarseFaceSlot::Interior {
                    owner, neighbor, ..
                } => {
                    let (p0h_i, p0h_j) = match cache.mode {
                        TransportMode::TransportSp3 => (phi_g[2 * owner], phi_g[2 * neighbor]),
                        TransportMode::DiffusionP1 => (phi_g[owner], phi_g[neighbor]),
                    };
                    aj_faces[f_idx] += tau_g[f_idx] * (p0h_i - p0h_j);
                }
                CoarseFaceSlot::Boundary {
                    owner,
                    area,
                    bnd_idx,
                    ..
                } => {
                    let h = bnd_g[bnd_idx];
                    let (p0h_i, p2_i) = match cache.mode {
                        TransportMode::TransportSp3 => (phi_g[2 * owner], phi_g[2 * owner + 1]),
                        TransportMode::DiffusionP1 => (phi_g[owner], 0.0),
                    };
                    aj_faces[f_idx] += area * (h[0] * p0h_i + h[1] * p2_i);
                }
            }
        }
    }
    aj_faces
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal per-coarse-group CSR matrix and face-coupling assembly helper"
)]
fn assemble_coarse_group_within(
    cache: &CmfdMeshCache,
    cell_out: &CellCollapseOut,
    phi: &[f64],
    c: usize,
    gs_ge: (usize, usize),
    gc: usize,
    od_damping: f64,
    face_j0: Option<&[f64]>,
    tau_faces: &mut [f64],
    d_hat_faces: &mut [f64],
    h_bnd_faces: &mut [f64],
) -> Result<CsrMatrixF64, SolverErr> {
    let nc = cache.n_cells;
    let nf = cache.n_faces;
    let (gs, ge) = gs_ge;
    let nc_u32 = usize_to_u32(nc)?;
    let mut values = vec![0.0_f64; cache.indices.len()];
    let c_cell_off = c * nc;
    let c_face_off = c * nf;

    for (i, (&vol, &ds)) in cache.cell_volumes.iter().zip(&cache.diag_slots).enumerate() {
        let idx = i * gc + c;
        values[ds] += vol * (cell_out.sig_r_coarse[idx] + cell_out.sig_bz_coarse[idx]);
    }

    let aj_faces = accumulate_coarse_face_currents(cache, phi, gs, ge, face_j0);
    for (f_idx, &slot) in cache.faces.iter().enumerate() {
        match slot {
            CoarseFaceSlot::ZeroArea => {}
            CoarseFaceSlot::Interior {
                owner,
                neighbor,
                k_ii,
                k_jj,
                k_ij,
                k_ji,
                area,
                d_own,
                d_nei,
            } => {
                let phi_i = cell_out.phi_c_pos[c_cell_off + owner];
                let phi_j = cell_out.phi_c_pos[c_cell_off + neighbor];
                let d_i = cell_out.d_coarse[owner * gc + c];
                let d_j = cell_out.d_coarse[neighbor * gc + c];
                let h_f = d_own + d_nei;
                let d_od_i = if od_damping > 0.0 {
                    d_i + 0.25 * od_damping * h_f
                } else {
                    d_i
                };
                let d_od_j = if od_damping > 0.0 {
                    d_j + 0.25 * od_damping * h_f
                } else {
                    d_j
                };
                let tau_c = area / (d_own / d_od_i + d_nei / d_od_j);
                let d_hat = (tau_c * (phi_i - phi_j) - aj_faces[f_idx]) / (phi_i + phi_j);

                tau_faces[c_face_off + f_idx] = tau_c;
                d_hat_faces[c_face_off + f_idx] = d_hat;
                values[k_ii] += tau_c - d_hat;
                values[k_jj] += tau_c + d_hat;
                values[k_ij] -= tau_c + d_hat;
                values[k_ji] -= tau_c - d_hat;
            }
            CoarseFaceSlot::Boundary {
                owner, k_ii, area, ..
            } => {
                let phi_i = cell_out.phi_c_pos[c_cell_off + owner];
                let ah_b = aj_faces[f_idx] / phi_i;
                h_bnd_faces[c_face_off + f_idx] = ah_b / area;
                values[k_ii] += ah_b;
            }
        }
    }

    Ok(CsrMatrixF64 {
        n_rows: nc_u32,
        n_cols: nc_u32,
        indptr: cache.indptr.clone(),
        indices: cache.indices.clone(),
        values,
    })
}

fn condense_with_cache(
    cache: &CmfdMeshCache,
    phi: &[f64],
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    od_damping: f64,
    flux_floor: f64,
    face_j0: Option<&[f64]>,
) -> Result<CoarseCmfdOperator, SolverErr> {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let nf = cache.n_faces;
    let gc = group_map.n_coarse;
    let dof_g = match cache.mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    if phi.len() != ng * dof_g {
        return Err(SolverErr::InvalidInput(
            "condense_cmfd_operator flux vector length mismatch".to_string(),
        ));
    }
    if !od_damping.is_finite() || od_damping < 0.0 || !flux_floor.is_finite() || flux_floor <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "invalid od_damping or flux_floor in CMFD condensation".to_string(),
        ));
    }
    if let Some(j0) = face_j0
        && j0.len() != ng * nf
    {
        return Err(SolverErr::InvalidInput(format!(
            "face_j0 length ({}) != n_groups * n_faces ({})",
            j0.len(),
            ng * nf
        )));
    }

    let cell_out = collapse_cell_xs(cache, xs, phi, group_map, flux_floor);
    let mut within_group = Vec::with_capacity(gc);
    let mut tau_faces = vec![0.0_f64; gc * nf];
    let mut d_hat_faces = vec![0.0_f64; gc * nf];
    let mut h_bnd_faces = vec![0.0_f64; gc * nf];

    for (c, &gs_ge) in group_map.coarse_bounds.iter().enumerate() {
        let mat = assemble_coarse_group_within(
            cache,
            &cell_out,
            phi,
            c,
            gs_ge,
            gc,
            od_damping,
            face_j0,
            &mut tau_faces,
            &mut d_hat_faces,
            &mut h_bnd_faces,
        )?;
        within_group.push(mat);
    }

    Ok(CoarseCmfdOperator {
        n_cells: nc,
        n_coarse: gc,
        cell_volumes: cache.cell_volumes.clone(),
        within_group,
        diag_slots: cache.diag_slots.clone(),
        sig_r_coarse: cell_out.sig_r_coarse,
        d_coarse: cell_out.d_coarse,
        sig_s_offdiag: cell_out.sig_s_offdiag,
        has_upscatter: cell_out.has_upscatter,
        nu_sig_f: cell_out.nu_sig_f,
        chi: cell_out.chi,
        tau_faces,
        d_hat_faces,
        h_bnd_faces,
    })
}

/// Condenses `mesh`, `xs`, and fine-group flux `phi` into a [`CoarseCmfdOperator`] for explicit
/// [`TransportMode`] (`TransportSp3` or `DiffusionP1`) with optional external face currents
/// `face_j0` (`len == n_groups * mesh.faces().len()`, indexed `g * n_faces + face_idx`).
///
/// # Errors
/// Returns [`SolverErr`] if mesh/XS/flux/current dimensions or parameters fail validation.
#[allow(
    clippy::too_many_arguments,
    reason = "standalone CMFD condensation accepts optional external face currents for NEM coupling"
)]
pub fn condense_cmfd_operator_with_mode(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    mode: TransportMode,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    od_damping: f64,
    flux_floor: f64,
    face_j0: Option<&[f64]>,
) -> Result<CoarseCmfdOperator, SolverErr> {
    if group_map.n_fine != xs.n_groups {
        return Err(SolverErr::InvalidInput(format!(
            "CoarseGroupMap n_fine ({}) != xs.n_groups ({})",
            group_map.n_fine, xs.n_groups
        )));
    }
    let cache = CmfdMeshCache::build(mesh, xs, mode, group_map)?;
    condense_with_cache(&cache, phi, xs, group_map, od_damping, flux_floor, face_j0)
}

/// Condenses `mesh`, `xs`, `op`, and fine-group flux `phi` into a [`CoarseCmfdOperator`]
/// (matching `sp3.rs` transmissibilities/Marshak matrices or accepting external `face_j0`).
///
/// # Errors
/// Returns [`SolverErr`] if mesh, `xs`, `op`, `phi`, or `face_j0` fail validation.
pub fn condense_cmfd_operator(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    cfg: &CmfdConfig,
    face_j0: Option<&[f64]>,
) -> Result<CoarseCmfdOperator, SolverErr> {
    if op.n_cells != xs.n_cells || op.n_groups != xs.n_groups {
        return Err(SolverErr::InvalidInput(
            "MultiGroupOperator dimensions do not match MacroXsField".to_string(),
        ));
    }
    condense_cmfd_operator_with_mode(
        mesh,
        xs,
        op.mode,
        phi,
        group_map,
        cfg.od_damping,
        cfg.flux_floor,
        face_j0,
    )
}

fn validate_eigen_tol(tol: &EigenTol) -> Result<(), SolverErr> {
    if !tol.k_tol.is_finite()
        || tol.k_tol <= 0.0
        || !tol.flux_tol.is_finite()
        || tol.flux_tol <= 0.0
        || !tol.fiss_tol.is_finite()
        || tol.fiss_tol <= 0.0
        || !tol.inner_floor.is_finite()
        || tol.inner_floor <= 0.0
    {
        return Err(SolverErr::InvalidInput(format!(
            "invalid EigenTol (all tolerances must be finite and > 0.0): {tol:?}"
        )));
    }
    Ok(())
}

fn fine_eigen_residual(
    op: &MultiGroupOperator,
    keff: f64,
    phi: &[f64],
    q: &[f64],
) -> Result<f64, SolverErr> {
    let m_phi = op.apply_m(phi)?;
    let f_norm = dot(q, q).sqrt();
    if f_norm <= 1.0e-30 || !f_norm.is_finite() {
        return Err(SolverErr::NonConverged(
            "fission source F * Phi vanished".to_string(),
        ));
    }
    let inv_k = 1.0 / keff;
    let res_sq: f64 = m_phi
        .iter()
        .zip(q)
        .map(|(&mi, &qi)| (mi - inv_k * qi).powi(2))
        .sum();
    Ok(res_sq.sqrt() / f_norm)
}

fn canonicalize_sign(op: &MultiGroupOperator, phi: &mut [f64]) {
    let mut best_abs = 0.0_f64;
    let mut best_val = 1.0_f64;
    for g in 0..op.n_groups {
        for i in 0..op.n_cells {
            let s = op.scalar_flux_at(phi, g, i);
            if s.abs() > best_abs {
                best_abs = s.abs();
                best_val = s;
            }
        }
    }
    if best_val < 0.0 {
        for v in phi.iter_mut() {
            *v = -*v;
        }
    }
}

fn prolong_multiplicative(
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    phi_c_old: &[f64],
    phi_c_new: &[f64],
    cfg: &CmfdConfig,
    omega: f64,
    phi: &mut [f64],
) -> bool {
    let nc = op.n_cells;
    let gc = group_map.n_coarse;
    let dof_g = op.dof_per_group();

    // Canonicalize coarse sign by largest volume-weighted sum.
    let mut vol_sum_new = 0.0_f64;
    let mut vol_sum_old = 0.0_f64;
    for c in 0..gc {
        let off = c * nc;
        for (i, &vol) in op.cell_volumes.iter().enumerate() {
            vol_sum_new += vol * phi_c_new[off + i];
            vol_sum_old += vol * phi_c_old[off + i];
        }
    }
    if !vol_sum_new.is_finite() || vol_sum_new.abs() <= 1.0e-30 {
        return false;
    }
    let sign = if vol_sum_new * vol_sum_old < 0.0 {
        -1.0
    } else {
        1.0
    };
    let scale = sign * (vol_sum_old.abs() / vol_sum_new.abs());
    if !scale.is_finite() || scale <= 0.0 {
        return false;
    }

    let mut nonpos_count = 0_usize;
    for val in phi_c_new {
        if !(val * sign).is_finite() || (val * sign) <= 0.0 {
            nonpos_count += 1;
        }
    }
    if nonpos_count * 4 > gc * nc {
        return false;
    }

    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        let off = c * nc;
        for i in 0..nc {
            let old_v = phi_c_old[off + i];
            let new_v = phi_c_new[off + i] * scale;
            let raw_ratio = if old_v > cfg.flux_floor && new_v > 0.0 && new_v.is_finite() {
                (new_v / old_v).clamp(cfg.min_prolong_ratio, cfg.max_prolong_ratio)
            } else {
                1.0
            };
            let ratio = 1.0 + omega * (raw_ratio - 1.0);
            for g in gs..ge {
                let g_off = g * dof_g;
                match op.mode {
                    TransportMode::TransportSp3 => {
                        phi[g_off + 2 * i] *= ratio;
                        phi[g_off + 2 * i + 1] *= ratio;
                    }
                    TransportMode::DiffusionP1 => {
                        phi[g_off + i] *= ratio;
                    }
                }
            }
        }
    }
    true
}

fn initialize_cmfd_state(
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    fine_sweeps: &mut usize,
    fine_wall_ns: &mut u64,
) -> Result<(Vec<f64>, Vec<f64>, f64), SolverErr> {
    let n = op.total_dof();
    let t0 = Instant::now();
    if let Some((phi0, k0)) = guess
        && phi0.0.len() == n
        && phi0.0.iter().all(|v| v.is_finite())
        && k0.is_finite()
        && k0 > 0.0
    {
        let mut phi = phi0.0.clone();
        let mut q = op.apply_f(&phi)?;
        let q_norm = dot(&q, &q).sqrt();
        if q_norm > 1.0e-30 && q_norm.is_finite() {
            for v in &mut phi {
                *v /= q_norm;
            }
            for v in &mut q {
                *v /= q_norm;
            }
            *fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t0));
            return Ok((phi, q, k0));
        }
    }

    let mut phi = vec![0.0_f64; n];
    let dof_g = op.dof_per_group();
    for g in 0..op.n_groups {
        let g_off = g * dof_g;
        for i in 0..op.n_cells {
            match op.mode {
                TransportMode::TransportSp3 => phi[g_off + 2 * i] = 1.0,
                TransportMode::DiffusionP1 => phi[g_off + i] = 1.0,
            }
        }
    }
    let mut q = op.apply_f(&phi)?;
    let q0_norm = dot(&q, &q).sqrt();
    if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
        return Err(SolverErr::InvalidInput(
            "initial fission source is zero (non-fissile core)".to_string(),
        ));
    }
    for v in &mut phi {
        *v /= q0_norm;
    }
    for v in &mut q {
        *v /= q0_norm;
    }

    // One initial fine sweep establishes physical face currents before the first CMFD solve.
    let init_tol = eisenstat_walker_tol(1.0, tol.inner_floor);
    let mut phi_init = op.solve_m_inv(
        &q,
        init_tol,
        eigen_cfg.allow_upscatter,
        eigen_cfg.max_inner,
        Some(&phi),
    )?;
    *fine_sweeps += 1;
    let mut q_init = op.apply_f(&phi_init)?;
    let qq_t = dot(&q, &q_init);
    let qq = dot(&q, &q);
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(SolverErr::NonConverged(
            "initial fine sweep produced non-positive Rayleigh quotient".to_string(),
        ));
    }
    let k0 = qq_t / qq;
    let q1_norm = dot(&q_init, &q_init).sqrt();
    for v in &mut phi_init {
        *v /= q1_norm;
    }
    for v in &mut q_init {
        *v /= q1_norm;
    }
    *fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t0));
    Ok((phi_init, q_init, k0))
}

fn run_fine_sweeps(
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    n_sweeps: usize,
    inner_tol: f64,
    phi: &mut Vec<f64>,
    q: &mut Vec<f64>,
    k_est: &mut f64,
) -> Result<(), SolverErr> {
    for _ in 0..n_sweeps.max(1) {
        let inv_k = 1.0 / *k_est;
        let rhs: Vec<f64> = q.iter().map(|&qi| inv_k * qi).collect();
        let mut phi_new = op.solve_m_inv(
            &rhs,
            inner_tol,
            eigen_cfg.allow_upscatter,
            eigen_cfg.max_inner,
            Some(phi),
        )?;
        let mut q_new = op.apply_f(&phi_new)?;
        let qq = dot(q, q);
        let qq_t = dot(q, &q_new);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(SolverErr::NonConverged(
                "fine-group sweep produced non-positive Rayleigh quotient".to_string(),
            ));
        }
        *k_est *= qq_t / qq;
        let qn = dot(&q_new, &q_new).sqrt();
        if qn <= 1.0e-30 || !qn.is_finite() {
            return Err(SolverErr::NonConverged(
                "fission source norm collapsed during CMFD fine sweep".to_string(),
            ));
        }
        for v in &mut phi_new {
            *v /= qn;
        }
        for v in &mut q_new {
            *v /= qn;
        }
        *phi = phi_new;
        *q = q_new;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal coarse CMFD step and multiplicative prolongation helper"
)]
fn apply_cmfd_coarse_step(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
    coarse_tol: f64,
    omega: f64,
    k: f64,
    phi: &[f64],
    q: &[f64],
) -> Result<(f64, Vec<f64>, Vec<f64>), SolverErr> {
    let coarse_op = condense_with_cache(
        cache,
        phi,
        xs,
        group_map,
        cmfd_cfg.od_damping,
        cmfd_cfg.flux_floor,
        None,
    )?;
    let phi_c_old = condense_coarse_flux(op.mode, op.n_cells, group_map, phi)?;
    let mut phi_work = phi.to_vec();
    if let Ok((k_c, phi_c_new, _)) = coarse_op.solve_eigenvalue(
        k,
        &phi_c_old,
        coarse_tol,
        cmfd_cfg.coarse_max_outer,
        cmfd_cfg.coarse_max_inner,
        cmfd_cfg.coarse_gmres_restart,
    ) && prolong_multiplicative(
        op,
        group_map,
        &phi_c_old,
        &phi_c_new,
        cmfd_cfg,
        omega,
        &mut phi_work,
    ) {
        let mut q_work = op.apply_f(&phi_work)?;
        let qn = dot(&q_work, &q_work).sqrt();
        if qn > 1.0e-30 && qn.is_finite() {
            for v in &mut phi_work {
                *v /= qn;
            }
            for v in &mut q_work {
                *v /= qn;
            }
            return Ok((k_c, phi_work, q_work));
        }
    }
    Ok((k, phi.to_vec(), q.to_vec()))
}

fn wielandt_fallback_solution(
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    tol: &EigenTol,
    best_phi: Vec<f64>,
    best_k: f64,
    counts: (usize, usize, u64, u64),
) -> Result<CmfdEigenSolution, SolverErr> {
    let (cmfd_cycles, fine_sweeps, cmfd_wall_ns, mut fine_wall_ns) = counts;
    let t_fb = Instant::now();
    let fb_solver = FvmNeutronicsSolver::new(op.mode, *eigen_cfg);
    let sol = fb_solver.solve_eigenvalue_with_guess(op, tol, Some((&FluxVec(best_phi), best_k)))?;
    fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t_fb));
    Ok(CmfdEigenSolution {
        solution: sol,
        cmfd_cycles,
        fine_sweeps,
        cmfd_wall_ns,
        fine_wall_ns,
    })
}

fn step_deltas(phi_new: &[f64], phi_old: &[f64], q_new: &[f64], q_old: &[f64]) -> (f64, f64) {
    let phi_max = phi_new
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let dphi = phi_new
        .iter()
        .zip(phi_old)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
        / phi_max;
    let dq = q_new
        .iter()
        .zip(q_old)
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    (dphi, dq)
}

fn validate_cmfd_inputs(
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<(), SolverErr> {
    validate_eigen_tol(tol)?;
    if op.n_cells != xs.n_cells || op.n_groups != xs.n_groups {
        return Err(SolverErr::InvalidInput(
            "MultiGroupOperator dimensions do not match MacroXsField".to_string(),
        ));
    }
    if op.has_upscatter && !eigen_cfg.allow_upscatter {
        return Err(SolverErr::InvalidInput(
            "nonzero thermal upscatter present while allow_upscatter=false".to_string(),
        ));
    }
    if cmfd_cfg.fine_sweeps_per_cycle == 0 || cmfd_cfg.max_cycles == 0 {
        return Err(SolverErr::InvalidInput(
            "CmfdConfig requires fine_sweeps_per_cycle >= 1 and max_cycles >= 1".to_string(),
        ));
    }
    Ok(())
}

struct CmfdCycleState {
    phi: Vec<f64>,
    q: Vec<f64>,
    k: f64,
    outer_rel: f64,
    omega: f64,
    prev_dq: f64,
    stall_count: usize,
    best_k: f64,
    best_phi: Vec<f64>,
    best_dq: f64,
    cmfd_cycles: usize,
    fine_sweeps: usize,
    cmfd_wall_ns: u64,
    fine_wall_ns: u64,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal single CMFD cycle execution helper"
)]
fn run_one_cmfd_cycle(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    cycle: usize,
    st: &mut CmfdCycleState,
) -> Result<Option<CmfdEigenSolution>, SolverErr> {
    let t_cmfd = Instant::now();
    let coarse_tol = (st.outer_rel * 0.05).clamp(tol.inner_floor.min(1.0e-11), 1.0e-4);
    let (mut k_est, mut phi_work, mut q_work) = apply_cmfd_coarse_step(
        cache, xs, op, group_map, cmfd_cfg, coarse_tol, st.omega, st.k, &st.phi, &st.q,
    )?;
    st.cmfd_wall_ns = st.cmfd_wall_ns.saturating_add(elapsed_ns(t_cmfd));
    st.cmfd_cycles += 1;

    let t_fine = Instant::now();
    let inner_tol = (0.02 * st.outer_rel).clamp(tol.inner_floor, 1.0e-3);
    run_fine_sweeps(
        op,
        eigen_cfg,
        cmfd_cfg.fine_sweeps_per_cycle,
        inner_tol,
        &mut phi_work,
        &mut q_work,
        &mut k_est,
    )?;
    st.fine_sweeps += cmfd_cfg.fine_sweeps_per_cycle;

    let dk = (k_est - st.k).abs();
    let (dphi, dq) = step_deltas(&phi_work, &st.phi, &q_work, &st.q);

    st.k = k_est;
    st.phi = phi_work;
    st.q = q_work;
    st.outer_rel = dq.max(dphi);

    if dq < st.best_dq {
        st.best_dq = dq;
        st.best_k = st.k;
        st.best_phi.clone_from(&st.phi);
    }

    if dk < tol.k_tol && dphi < tol.flux_tol && dq < tol.fiss_tol {
        let res = fine_eigen_residual(op, st.k, &st.phi, &st.q)?;
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t_fine));
        if res < tol.fiss_tol {
            canonicalize_sign(op, &mut st.phi);
            return Ok(Some(CmfdEigenSolution {
                solution: EigenSolution {
                    keff: st.k,
                    flux: FluxVec(std::mem::take(&mut st.phi)),
                    outer_iters: st.cmfd_cycles,
                    residual: res,
                },
                cmfd_cycles: st.cmfd_cycles,
                fine_sweeps: st.fine_sweeps,
                cmfd_wall_ns: st.cmfd_wall_ns,
                fine_wall_ns: st.fine_wall_ns,
            }));
        }
        st.outer_rel = res.min(st.outer_rel);
    } else {
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t_fine));
    }

    if cycle >= 1 && dq > 2.5 * st.prev_dq {
        st.stall_count += 1;
        st.omega = (st.omega * 0.5).max(0.125);
    } else {
        st.stall_count = 0;
    }
    st.prev_dq = dq;
    Ok(None)
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem using 1-group or 2-group `odCMFD`
/// acceleration alternating with `1..2` fine-group Gauss-Seidel transport sweeps.
///
/// Guarantees exact fixed-point preservation (`||M Phi - (1/k) F Phi||_2 / ||F Phi||_2 < tol.fiss_tol`
/// and `|Delta k| < tol.k_tol`), with under-relaxation and Wielandt fallback if CMFD stalls.
///
/// # Errors
/// Returns [`SolverErr`] if inputs fail validation, core is non-fissile, or convergence is not achieved.
pub fn solve_eigenvalue_cmfd(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
) -> Result<CmfdEigenSolution, SolverErr> {
    validate_cmfd_inputs(xs, op, eigen_cfg, cmfd_cfg, tol)?;
    let group_map = CoarseGroupMap::build(op.n_groups, cmfd_cfg.group_mode)?;
    let cache = CmfdMeshCache::build(mesh, xs, op.mode, &group_map)?;

    let mut fine_sweeps = 0_usize;
    let mut fine_wall_ns = 0_u64;
    let (phi, q, k) = initialize_cmfd_state(
        op,
        eigen_cfg,
        tol,
        guess,
        &mut fine_sweeps,
        &mut fine_wall_ns,
    )?;

    let mut st = CmfdCycleState {
        best_k: k,
        best_phi: phi.clone(),
        phi,
        q,
        k,
        outer_rel: 1.0,
        omega: 1.0,
        prev_dq: f64::INFINITY,
        stall_count: 0,
        best_dq: f64::INFINITY,
        cmfd_cycles: 0,
        fine_sweeps,
        cmfd_wall_ns: 0,
        fine_wall_ns,
    };

    for cycle in 0..cmfd_cfg.max_cycles {
        if let Some(sol) = run_one_cmfd_cycle(
            &cache, xs, op, &group_map, eigen_cfg, cmfd_cfg, tol, cycle, &mut st,
        )? {
            return Ok(sol);
        }
        if cmfd_cfg.allow_wielandt_fallback && st.stall_count >= 3 {
            return wielandt_fallback_solution(
                op,
                eigen_cfg,
                tol,
                st.best_phi,
                st.best_k,
                (
                    st.cmfd_cycles,
                    st.fine_sweeps,
                    st.cmfd_wall_ns,
                    st.fine_wall_ns,
                ),
            );
        }
    }

    if cmfd_cfg.allow_wielandt_fallback {
        return wielandt_fallback_solution(
            op,
            eigen_cfg,
            tol,
            st.best_phi,
            st.best_k,
            (
                st.cmfd_cycles,
                st.fine_sweeps,
                st.cmfd_wall_ns,
                st.fine_wall_ns,
            ),
        );
    }

    Err(SolverErr::NonConverged(format!(
        "CMFD eigensolver did not converge in {} cycles (last k={})",
        cmfd_cfg.max_cycles, st.k
    )))
}
