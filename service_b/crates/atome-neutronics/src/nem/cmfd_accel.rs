// SPDX-License-Identifier: MIT

//! 1-Group coarse-mesh acceleration (`Nem1gCmfdAccel`) and nodal operator builder for NLI.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::OnceLock;

use atome_data::MacroXsField;
use atome_kernel::aggregate::{block_aggregate_count, block_aggregate_of};
use atome_kernel::cast::{u32_to_usize, usize_to_f64};
use atome_kernel::coupling::consistent_face_coupling_f64;
use atome_kernel::csr::csr_row_range;
use atome_kernel::wielandt::{wielandt_shift_f64, wielandt_shift_raise_f64};
use atome_mesh::{FaceDescriptor, FaceKind, GeometryEngine};
use rayon::prelude::*;

use super::TrigonalNemConfig;
use super::operator::{
    CompactNemBsr, FlatScatter, NemKrylovScratch, NemPrecond, NodalOperator,
    bicgstab_nem_inplace,
};
use super::topo::{NemFaceSlots, NemSparsitySlots};
use crate::NeutronicsError;
use crate::cmfd::coarse_iter::{
    CoarseEigenSolver, CoarseOutcome, CoarseRequest, CoarseSystem,
};
use crate::coarse_krylov::{BicgParams, CsrPattern, GmresParams, gmres_inplace};
use crate::krylov::{dot, eisenstat_walker_tol};
use crate::sp3::{MeshSparsityPattern, TransportMode, WithinGroupOperator};

// - structures section                                                               - //

/// Interior coarse-graph face entry aggregated across `fine_start..fine_end` fine mesh faces.
pub(super) struct CoarseIntFace {
    pub(super) na: usize,
    pub(super) nb: usize,
    pub(super) area: f64,
    pub(super) d_a: f64,
    pub(super) d_b: f64,
    pub(super) k_aa: usize,
    pub(super) k_bb: usize,
    pub(super) k_ab: usize,
    pub(super) k_ba: usize,
    /// Range in `coarse_fine_refs`: `(fine_face_idx, sign_f64)`.
    pub(super) fine_start: usize,
    pub(super) fine_end: usize,
}

/// Boundary coarse-graph face entry aggregated across `fine_start..fine_end` fine mesh faces.
pub(super) struct CoarseBndFace {
    pub(super) node: usize,
    pub(super) area: f64,
    pub(super) k_aa: usize,
    pub(super) fine_start: usize,
    pub(super) fine_end: usize,
}

/// Zero-allocation 1-group `CMFD` accelerator collapsing the fine multi-group `NLI` state onto
/// unaggregated cells or `C27` spatial blocks, solving the coarse eigenproblem with `ILU(0)` (or
/// optional offload), and prolonging the flux ratio back onto all groups.
pub(super) struct Nem1gCmfdAccel {
    pub(super) n_cells: usize,
    pub(super) n_nodes: usize,
    pub(super) spatial_block: usize,
    pub(super) n_groups: usize,
    pub(super) indptr: Vec<u32>,
    pub(super) indices: Vec<u32>,
    pub(super) diag_slots: Vec<usize>,
    pub(super) cell_volumes: Vec<f64>,
    pub(super) node_volumes: Vec<f64>,
    pub(super) bz2: f64,
    pub(super) scat_col: Vec<f64>,
    pub(super) sum_s_unw: Vec<f64>,
    pub(super) chi_1g: Vec<f64>,
    pub(super) coarse_int: Vec<CoarseIntFace>,
    pub(super) coarse_bnd: Vec<CoarseBndFace>,
    pub(super) coarse_fine_refs: Vec<(usize, f64)>,
    pub(super) values: Vec<f64>,
    pub(super) lu: Vec<f64>,
    pub(super) inv_diag: Vec<f64>,
    pub(super) is_ilu: bool,
    pub(super) shifted_lu: Vec<f64>,
    pub(super) shifted_inv_diag: Vec<f64>,
    pub(super) shifted_is_ilu: bool,
    pub(super) phi_raw: Vec<f64>,
    pub(super) phi_pos: Vec<f64>,
    pub(super) sig_r: Vec<f64>,
    pub(super) sig_bz: Vec<f64>,
    pub(super) d_1g: Vec<f64>,
    pub(super) diag_f: Vec<f64>,
    pub(super) c_phi: Vec<f64>,
    pub(super) c_q: Vec<f64>,
    pub(super) c_phi_t: Vec<f64>,
    pub(super) c_q_t: Vec<f64>,
    pub(super) c_rhs: Vec<f64>,
    pub(super) c_mv: Vec<f64>,
    pub(super) c_diag: Vec<f64>,
    pub(super) krylov: NemKrylovScratch,
}

// - constants section                                                                - //

/// `BiCGSTAB` cap of an offloaded 1G eigensolve (the CMFD default `coarse_max_inner`: Jacobi
/// preconditioning needs more iterations than the CPU path's `ILU(0)`).
pub(super) const NEM_OFFLOAD_MAX_INNER: usize = 500;

// - functions section                                                                - //

pub(super) fn csr_1g_matvec(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    values: &[f64],
    diag_f_shift: Option<(&[usize], &[f64], f64)>,
    x: &[f64],
    y: &mut [f64],
) {
    for i in 0..n {
        let rs = u32_to_usize(indptr[i]);
        let re = u32_to_usize(indptr[i + 1]);
        let mut sum = 0.0_f64;
        for (&col, &val) in indices[rs..re].iter().zip(&values[rs..re]) {
            sum += val * x[u32_to_usize(col)];
        }
        y[i] = sum;
    }
    if let Some((diag_slots, diag_f, inv_ks)) = diag_f_shift {
        let _ = diag_slots;
        for (yi, (&df, &xi)) in y[..n].iter_mut().zip(diag_f[..n].iter().zip(&x[..n])) {
            *yi -= inv_ks * df * xi;
        }
    }
}

/// Attempts in-place 1G `ILU(0)` factorization of CSR matrix `values` with optional Wielandt shift
/// `-inv_ks * diag_f` and diagonal regularization `diag_shift`, returning `false` on pivot collapse.
pub(super) fn try_ilu0_1g(
    pat: CsrPattern<'_>,
    values: &[f64],
    diag_f_shift: Option<(&[f64], f64)>,
    (diag_shift, pivot_floor): (f64, f64),
    lu: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    let n = pat.diag_slots.len();
    let (indptr, indices, diag_slots) = (pat.indptr, pat.indices, pat.diag_slots);
    lu.copy_from_slice(values);
    if let Some((diag_f, inv_ks)) = diag_f_shift {
        for (i, &ds) in diag_slots.iter().enumerate() {
            lu[ds] -= inv_ks * diag_f[i];
        }
    }
    if diag_shift > 0.0 {
        for &ds in diag_slots {
            lu[ds] += diag_shift;
        }
    }
    for i in 0..n {
        let rs = u32_to_usize(indptr[i]);
        let ds = diag_slots[i];
        let re = u32_to_usize(indptr[i + 1]);
        for k in rs..ds {
            let j = u32_to_usize(indices[k]);
            let l_ik = lu[k] * inv_diag[j];
            if !l_ik.is_finite() {
                return false;
            }
            lu[k] = l_ik;
            let j_ds = diag_slots[j];
            let j_re = u32_to_usize(indptr[j + 1]);
            let mut pi = k + 1;
            let mut pj = j_ds + 1;
            while pi < re && pj < j_re {
                match indices[pi].cmp(&indices[pj]) {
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
            return false;
        }
        inv_diag[i] = 1.0 / d;
    }
    true
}

/// Factors 1G CSR matrix via [`try_ilu0_1g`] with escalating diagonal shifts (`1x, 4x, 16x`),
/// falling back to clamped Jacobi (`false`) if every shift fails.
pub(super) fn factor_ilu0_1g(
    pat: CsrPattern<'_>,
    values: &[f64],
    diag_f_shift: Option<(&[f64], f64)>,
    lu: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    let diag_slots = pat.diag_slots;
    let n = diag_slots.len();
    let mut sum_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for (i, &ds) in diag_slots.iter().enumerate() {
        let base_d = values[ds];
        sum_diag += base_d.abs();
        let d = match diag_f_shift {
            Some((diag_f, inv_ks)) => base_d - inv_ks * diag_f[i],
            None => base_d,
        };
        min_diag = min_diag.min(d);
    }
    let mean_diag = (sum_diag / usize_to_f64(n.max(1))).max(1.0e-30);
    let pivot_floor = 1.0e-12 * mean_diag;
    if try_ilu0_1g(pat, values, diag_f_shift, (0.0, pivot_floor), lu, inv_diag) {
        return true;
    }
    let base_shift = if min_diag <= 0.0 {
        (-min_diag) + 0.1 * mean_diag
    } else {
        0.1 * mean_diag
    };
    for mult in [1.0, 4.0, 16.0] {
        if try_ilu0_1g(
            pat,
            values,
            diag_f_shift,
            (base_shift * mult, pivot_floor),
            lu,
            inv_diag,
        ) {
            return true;
        }
    }
    for (i, &ds) in diag_slots.iter().enumerate() {
        let d = match diag_f_shift {
            Some((diag_f, inv_ks)) => values[ds] - inv_ks * diag_f[i],
            None => values[ds],
        };
        let safe_d = if d.abs() >= pivot_floor {
            d
        } else if d < 0.0 {
            -pivot_floor
        } else {
            pivot_floor
        };
        inv_diag[i] = 1.0 / safe_d;
    }
    false
}

/// Applies the factored 1G `ILU(0)` forward/back substitution (or diagonal Jacobi when
/// `is_ilu = false`) to solve `P z = r`.
pub(super) fn apply_ilu0_1g(
    pat: CsrPattern<'_>,
    lu: &[f64],
    inv_diag: &[f64],
    is_ilu: bool,
    r: &[f64],
    z: &mut [f64],
) {
    let (indptr, indices, diag_slots) = (pat.indptr, pat.indices, pat.diag_slots);
    let n = diag_slots.len();
    if !is_ilu {
        for ((zi, &ri), &di) in z[..n].iter_mut().zip(&r[..n]).zip(&inv_diag[..n]) {
            *zi = ri * di;
        }
        return;
    }
    for i in 0..n {
        let rs = u32_to_usize(indptr[i]);
        let ds = diag_slots[i];
        let mut sum = r[i];
        for idx in rs..ds {
            sum -= lu[idx] * z[u32_to_usize(indices[idx])];
        }
        z[i] = sum;
    }
    for i in (0..n).rev() {
        let ds = diag_slots[i];
        let re = u32_to_usize(indptr[i + 1]);
        let mut sum = z[i];
        for idx in (ds + 1)..re {
            sum -= lu[idx] * z[u32_to_usize(indices[idx])];
        }
        z[i] = sum * inv_diag[i];
    }
}

// - types section                                                                    - //

/// Tuple returned by coarse-graph builders:
/// `(indptr, indices, diag_slots, coarse_int, coarse_bnd, coarse_fine_refs)`.
pub(super) type CoarseGraphParts = (
    Vec<u32>,
    Vec<u32>,
    Vec<usize>,
    Vec<CoarseIntFace>,
    Vec<CoarseBndFace>,
    Vec<(usize, f64)>,
);

// - structures section                                                               - //

/// Temporary descriptor of one fine interior face mapped onto an ordered coarse node pair `(na < nb)`.
pub(super) struct FineIntEntry {
    pub(super) f_idx: usize,
    pub(super) sgn: f64,
    pub(super) area: f64,
    pub(super) da: f64,
    pub(super) db: f64,
}

// - functions section                                                                - //

/// Builds a 1:1 unaggregated coarse `CMFD` graph reusing the fine mesh CSR sparsity and slots.
pub(super) fn build_coarse_graph_unaggregated(
    faces: &[FaceDescriptor],
    pattern: &MeshSparsityPattern,
    slots: &NemSparsitySlots,
) -> CoarseGraphParts {
    let mut coarse_fine_refs = Vec::new();
    let mut c_int = Vec::new();
    let mut c_bnd = Vec::new();
    for (f_idx, (f, slot)) in faces.iter().zip(&slots.face_slots).enumerate() {
        if f.area_cm2 <= 0.0 {
            continue;
        }
        match (&f.kind, slot) {
            (
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                },
                NemFaceSlots::Interior {
                    k_ii,
                    k_jj,
                    k_ij,
                    k_ji,
                },
            ) => {
                let fs = coarse_fine_refs.len();
                coarse_fine_refs.push((f_idx, 1.0));
                c_int.push(CoarseIntFace {
                    na: f.owner,
                    nb: *neighbor,
                    area: f.area_cm2,
                    d_a: f.d_owner_cm,
                    d_b: *d_neighbor_cm,
                    k_aa: *k_ii,
                    k_bb: *k_jj,
                    k_ab: *k_ij,
                    k_ba: *k_ji,
                    fine_start: fs,
                    fine_end: fs + 1,
                });
            }
            (FaceKind::Boundary(_), NemFaceSlots::Boundary { k_ii }) => {
                let fs = coarse_fine_refs.len();
                coarse_fine_refs.push((f_idx, 1.0));
                c_bnd.push(CoarseBndFace {
                    node: f.owner,
                    area: f.area_cm2,
                    k_aa: *k_ii,
                    fine_start: fs,
                    fine_end: fs + 1,
                });
            }
            _ => {}
        }
    }
    (
        pattern.indptr().to_vec(),
        pattern.indices().to_vec(),
        slots.diag_slots.clone(),
        c_int,
        c_bnd,
        coarse_fine_refs,
    )
}

/// Builds a block-aggregated (`C27`) coarse `CMFD` CSR graph with volume-weighted node centroids
/// and signed area-weighted fine-to-coarse face current references.
#[allow(
    clippy::too_many_lines,
    reason = "builds aggregated C27 coarse CMFD CSR graph, face references, and volume-weighted hex centroids"
)]
pub(super) fn build_coarse_graph_aggregated(
    faces: &[FaceDescriptor],
    cell_vols: &[f64],
    cell_centroids: &[[f64; 3]],
    spatial_block: usize,
    n_nodes: usize,
) -> CoarseGraphParts {
    let mut node_centroids = vec![[0.0_f64; 3]; n_nodes];
    for (a, nc_out) in node_centroids.iter_mut().enumerate() {
        let mut v_sum = 0.0_f64;
        let mut c_sum = [0.0_f64; 3];
        let base = a * spatial_block;
        for k in 0..spatial_block {
            let v = cell_vols[base + k];
            let cc = cell_centroids[base + k];
            v_sum += v;
            c_sum[0] += v * cc[0];
            c_sum[1] += v * cc[1];
            c_sum[2] += v * cc[2];
        }
        if v_sum > 0.0 {
            let inv = 1.0 / v_sum;
            *nc_out = [c_sum[0] * inv, c_sum[1] * inv, c_sum[2] * inv];
        }
    }
    let mut int_map: HashMap<(usize, usize), Vec<FineIntEntry>> = HashMap::new();
    let mut bnd_map: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    let mut adj: Vec<Vec<usize>> = (0..n_nodes).map(|a| vec![a]).collect();
    for (f_idx, f) in faces.iter().enumerate() {
        if f.area_cm2 <= 0.0 {
            continue;
        }
        let na = block_aggregate_of(f.owner, spatial_block, n_nodes).unwrap_or(0);
        match f.kind {
            FaceKind::Interior {
                neighbor,
                d_neighbor_cm,
            } => {
                let nb =
                    block_aggregate_of(neighbor, spatial_block, n_nodes).unwrap_or(0);
                if na == nb {
                    continue;
                }
                if na < nb {
                    int_map.entry((na, nb)).or_default().push(FineIntEntry {
                        f_idx,
                        sgn: 1.0,
                        area: f.area_cm2,
                        da: f.d_owner_cm,
                        db: d_neighbor_cm,
                    });
                } else {
                    int_map.entry((nb, na)).or_default().push(FineIntEntry {
                        f_idx,
                        sgn: -1.0,
                        area: f.area_cm2,
                        da: d_neighbor_cm,
                        db: f.d_owner_cm,
                    });
                }
                adj[na].push(nb);
                adj[nb].push(na);
            }
            FaceKind::Boundary(_) => {
                bnd_map.entry(na).or_default().push((f_idx, f.area_cm2));
            }
        }
    }
    let mut indptr = Vec::with_capacity(n_nodes + 1);
    let mut indices = Vec::new();
    let mut diag_slots = vec![0_usize; n_nodes];
    indptr.push(0_u32);
    for (a, nbrs) in adj.iter_mut().enumerate() {
        nbrs.sort_unstable();
        nbrs.dedup();
        for &b in nbrs.iter() {
            if b == a {
                diag_slots[a] = indices.len();
            }
            indices.push(u32::try_from(b).unwrap_or(u32::MAX));
        }
        indptr.push(u32::try_from(indices.len()).unwrap_or(u32::MAX));
    }
    let find_slot = |row: usize, col: usize| -> usize {
        let (rs, re) = csr_row_range(&indptr, row);
        let target = u32::try_from(col).unwrap_or(u32::MAX);
        indices[rs..re]
            .binary_search(&target)
            .map_or(diag_slots[row], |pos| rs + pos)
    };
    let mut coarse_fine_refs = Vec::new();
    let mut int_keys: Vec<(usize, usize)> = int_map.keys().copied().collect();
    int_keys.sort_unstable();
    let mut c_int = Vec::with_capacity(int_keys.len());
    for (na, nb) in int_keys {
        let list = &int_map[&(na, nb)];
        let fs = coarse_fine_refs.len();
        let mut area_sum = 0.0_f64;
        let mut da_sum = 0.0_f64;
        let mut db_sum = 0.0_f64;
        for e in list {
            coarse_fine_refs.push((e.f_idx, e.sgn * e.area));
            area_sum += e.area;
            da_sum += e.area * e.da;
            db_sum += e.area * e.db;
        }
        let ca = node_centroids[na];
        let cb = node_centroids[nb];
        let dx = cb[0] - ca[0];
        let dy = cb[1] - ca[1];
        let dz = cb[2] - ca[2];
        let half_dist = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
        let (d_a, d_b) = if half_dist > 1.0e-6 {
            (half_dist, half_dist)
        } else {
            (
                (da_sum / area_sum).max(1.0e-6),
                (db_sum / area_sum).max(1.0e-6),
            )
        };
        c_int.push(CoarseIntFace {
            na,
            nb,
            area: area_sum,
            d_a,
            d_b,
            k_aa: diag_slots[na],
            k_bb: diag_slots[nb],
            k_ab: find_slot(na, nb),
            k_ba: find_slot(nb, na),
            fine_start: fs,
            fine_end: coarse_fine_refs.len(),
        });
    }
    let mut bnd_keys: Vec<usize> = bnd_map.keys().copied().collect();
    bnd_keys.sort_unstable();
    let mut c_bnd = Vec::with_capacity(bnd_keys.len());
    for node in bnd_keys {
        let list = &bnd_map[&node];
        let fs = coarse_fine_refs.len();
        let mut area_sum = 0.0_f64;
        for &(f_idx, area) in list {
            coarse_fine_refs.push((f_idx, area));
            area_sum += area;
        }
        c_bnd.push(CoarseBndFace {
            node,
            area: area_sum,
            k_aa: diag_slots[node],
            fine_start: fs,
            fine_end: coarse_fine_refs.len(),
        });
    }
    (indptr, indices, diag_slots, c_int, c_bnd, coarse_fine_refs)
}

impl Nem1gCmfdAccel {
    // constructors
    /// Constructs `Nem1gCmfdAccel` with either 1:1 or `C27` block-aggregated coarse topology
    /// and precomputed cell-to-cell scattering column sums.
    pub(super) fn new(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        pattern: &MeshSparsityPattern,
        slots: &NemSparsitySlots,
        scat_flat: &FlatScatter,
        sig_r: &[f64],
    ) -> Self {
        let nc = mesh.num_cells();
        let ng = xs.n_groups;
        let vols = mesh.cell_volumes();
        let n_mats = scat_flat.n_mats.max(1);
        let mut mat_off_col = vec![0.0_f64; n_mats * ng];
        let mut mat_off_sum = vec![0.0_f64; n_mats];
        for (m, sum_out) in mat_off_sum.iter_mut().enumerate().take(n_mats) {
            let m_off = m * ng;
            let mut sum_off = 0.0_f64;
            for g in 0..ng {
                let (rs, re) = csr_row_range(&scat_flat.indptr, m_off + g);
                for (&col, &val) in scat_flat.other[rs..re]
                    .iter()
                    .zip(&scat_flat.values[rs..re])
                {
                    mat_off_col[m_off + u32_to_usize(col)] += val;
                    sum_off += val;
                }
            }
            *sum_out = sum_off;
        }
        let mut scat_col = vec![0.0_f64; nc * ng];
        let mut sum_s_unw = vec![0.0_f64; nc];
        let mut chi_1g = vec![0.0_f64; nc];
        let cell_mats = &scat_flat.cell_mat;
        scat_col
            .par_chunks_mut(ng)
            .zip(sum_s_unw.par_iter_mut())
            .zip(chi_1g.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((sc_row, su), chi_out))| {
                let m = u32_to_usize(cell_mats[i]);
                let m_off = m * ng;
                let off = i * ng;
                let st_i = xs.cell_sig_t(i);
                let mut sum_diag = 0.0_f64;
                for g in 0..ng {
                    let diag_g = st_i[g] - sig_r[off + g];
                    sc_row[g] = diag_g + mat_off_col[m_off + g];
                    sum_diag += diag_g;
                }
                *su = sum_diag + mat_off_sum[m];
                *chi_out = xs.cell_chi(i).iter().sum();
            });

        // C27 contiguous hexagon-layer aggregation on large subdivided cores (e.g. SPX Tri(1) 18L:
        // 99,252 cells -> 16,542 hex-layer nodes, cutting 1G CMFD time 16x); keep unaggregated 1:1
        // nodes on small cores (<16,384 cells) where direct ILU(0) is sub-millisecond.
        let raw_blk = mesh.cmfd_spatial_block();
        let (spatial_block, n_nodes) = if raw_blk > 1 && nc >= 16_384 {
            match block_aggregate_count(nc, raw_blk) {
                Some(n_agg) => (raw_blk, n_agg),
                None => (1, nc),
            }
        } else {
            (1, nc)
        };

        let mut node_volumes = vec![0.0_f64; n_nodes];
        for (a, nv) in node_volumes.iter_mut().enumerate() {
            let mut v = 0.0_f64;
            for k in 0..spatial_block {
                v += vols[a * spatial_block + k];
            }
            *nv = v;
        }

        let faces = mesh.faces();
        let centroids = mesh.cell_centroids();
        let (indptr, indices, diag_slots, coarse_int, coarse_bnd, coarse_fine_refs) =
            if spatial_block == 1 {
                build_coarse_graph_unaggregated(faces, pattern, slots)
            } else {
                build_coarse_graph_aggregated(
                    faces,
                    vols,
                    centroids,
                    spatial_block,
                    n_nodes,
                )
            };

        let nnz = indices.len();
        Self {
            n_cells: nc,
            n_nodes,
            spatial_block,
            n_groups: ng,
            indptr,
            indices,
            diag_slots,
            cell_volumes: vols.to_vec(),
            node_volumes,
            bz2: mesh.axial_buckling_sq().unwrap_or(0.0),
            scat_col,
            sum_s_unw,
            chi_1g,
            coarse_int,
            coarse_bnd,
            coarse_fine_refs,
            values: vec![0.0_f64; nnz],
            lu: vec![0.0_f64; nnz],
            inv_diag: vec![0.0_f64; n_nodes],
            is_ilu: false,
            shifted_lu: vec![0.0_f64; nnz],
            shifted_inv_diag: vec![0.0_f64; n_nodes],
            shifted_is_ilu: false,
            phi_raw: vec![0.0_f64; n_nodes],
            phi_pos: vec![0.0_f64; n_nodes],
            sig_r: vec![0.0_f64; n_nodes],
            sig_bz: vec![0.0_f64; n_nodes],
            d_1g: vec![0.0_f64; n_nodes],
            diag_f: vec![0.0_f64; n_nodes],
            c_phi: vec![0.0_f64; n_nodes],
            c_q: vec![0.0_f64; n_nodes],
            c_phi_t: vec![0.0_f64; n_nodes],
            c_q_t: vec![0.0_f64; n_nodes],
            c_rhs: vec![0.0_f64; n_nodes],
            c_mv: vec![0.0_f64; n_nodes],
            c_diag: vec![0.0_f64; n_nodes],
            krylov: NemKrylovScratch::new(n_nodes),
        }
    }

    // functions
    /// Flux-weights multi-group cross sections (`sig_r`, `sig_bz`, `d_1g`, `diag_f`) onto each
    /// coarse node using the latest fine scalar flux `phi`.
    #[allow(
        clippy::too_many_lines,
        reason = "1G CMFD cell-level cross-section collapse slightly exceeds 120 lines after 80-col wrapping"
    )]
    pub(super) fn collapse_cells(
        &mut self,
        xs: &MacroXsField,
        mode: TransportMode,
        phi: &[f64],
        flux_floor: f64,
    ) {
        let nc = self.n_cells;
        let ng = self.n_groups;
        let blk = self.spatial_block;
        let bz2 = self.bz2;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        let count_f = usize_to_f64(ng);
        let cell_vols = &self.cell_volumes;
        let node_vols = &self.node_volumes;
        let scat_col = &self.scat_col;
        let sum_s_unw = &self.sum_s_unw;
        let chi_1g = &self.chi_1g;

        self.phi_raw
            .par_iter_mut()
            .zip(self.phi_pos.par_iter_mut())
            .zip(self.sig_r.par_iter_mut())
            .zip(self.d_1g.par_iter_mut())
            .zip(self.sig_bz.par_iter_mut())
            .zip(self.diag_f.par_iter_mut())
            .enumerate()
            .for_each(
                |(node, (((((p_raw, p_pos), sr_out), d_out), sbz_out), df_out))| {
                    let nv = node_vols[node];
                    let i_start = node * blk;
                    let i_end = i_start + blk;
                    let (
                        mut vp0,
                        mut vst,
                        mut vscat,
                        mut vd0,
                        mut vd0h,
                        mut vnsf,
                        mut vchi_nsf,
                    ) = (
                        0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64,
                    );
                    for i in i_start..i_end {
                        let vol = cell_vols[i];
                        let cell_base = i * ng;
                        let st_i = xs.cell_sig_t(i);
                        let d0_i = xs.cell_d0(i);
                        let nsf_i = xs.cell_nu_sig_f(i);
                        let (mut sp0, mut sst, mut sscat, mut sd0, mut sd0h, mut snsf) =
                            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                        for g in 0..ng {
                            let g_off = g * dof_g;
                            let (p0, p0h) = match mode {
                                TransportMode::TransportSp3 => {
                                    let h = phi[g_off + 2 * i];
                                    (h - 2.0 * phi[g_off + 2 * i + 1], h)
                                }
                                TransportMode::DiffusionP1 => {
                                    (phi[g_off + i], phi[g_off + i])
                                }
                            };
                            sp0 += p0;
                            sst += st_i[g] * p0;
                            sscat += scat_col[cell_base + g] * p0;
                            sd0 += d0_i[g] * p0;
                            if bz2 != 0.0 {
                                sd0h += d0_i[g] * p0h;
                            }
                            snsf += nsf_i[g] * p0;
                        }
                        vp0 += vol * sp0;
                        vst += vol * sst;
                        vscat += vol * sscat;
                        vd0 += vol * sd0;
                        vd0h += vol * sd0h;
                        vnsf += vol * snsf;
                        vchi_nsf += vol * snsf * chi_1g[i];
                    }
                    let avg_p0 = vp0 / nv;
                    *p_raw = avg_p0;
                    if avg_p0 > flux_floor {
                        let d_val = vd0 / vp0;
                        let d_safe = if d_val > 0.0 && d_val.is_finite() {
                            d_val
                        } else {
                            xs.cell_d0(i_start).iter().sum::<f64>() / count_f
                        };
                        let sbz_v = if bz2 == 0.0 { 0.0 } else { bz2 * vd0h / vp0 };
                        *p_pos = avg_p0;
                        *sr_out = (vst - vscat) / vp0;
                        *d_out = d_safe;
                        *sbz_out = sbz_v;
                        *df_out = nv * (vchi_nsf / vp0);
                    } else {
                        let i = i_start;
                        let uw_st: f64 = xs.cell_sig_t(i).iter().sum();
                        let uw_d0: f64 = xs.cell_d0(i).iter().sum::<f64>() / count_f;
                        let uw_nsf: f64 = xs.cell_nu_sig_f(i).iter().sum();
                        let _ = vnsf;
                        *p_pos = flux_floor;
                        *sr_out = (uw_st - sum_s_unw[i]) / count_f;
                        *d_out = uw_d0;
                        *sbz_out = bz2 * uw_d0;
                        *df_out = nv * (uw_nsf / count_f) * chi_1g[i];
                    }
                },
            );
    }

    /// Assembles the M-matrix-safe 1G `CMFD` CSR matrix from collapsed cross sections and
    /// `face_j0_1g` using `C31` current-consistent face coupling and non-reentrant boundary clamps.
    pub(super) fn assemble_matrix(&mut self, face_j0_1g: &[f64], od_damping: f64) {
        self.values.fill(0.0);
        for (a, (&vol, &ds)) in self.node_volumes.iter().zip(&self.diag_slots).enumerate()
        {
            // Preserve exact 1G balance (including negative sig_r from (n,2n) multiplication);
            // only guard against non-positive collapsed removal on unphysical non-positive iterates.
            let removal = self.sig_r[a] + self.sig_bz[a];
            let safe_removal = if self.phi_raw[a] <= 0.0 && removal < 0.0 {
                0.0
            } else {
                removal
            };
            self.values[ds] += vol * safe_removal;
        }
        let phi_max = self.phi_pos.iter().copied().fold(0.0_f64, f64::max);
        let safe_floor = (1.0e-10 * phi_max).max(1.0e-30);
        let blk1 = self.spatial_block == 1;

        for cf in &self.coarse_int {
            let mut aj = 0.0_f64;
            for &(f_idx, weight) in &self.coarse_fine_refs[cf.fine_start..cf.fine_end] {
                let j0_sum = face_j0_1g[f_idx];
                aj += if blk1 {
                    cf.area * j0_sum
                } else {
                    weight * j0_sum
                };
            }
            let phi_i = self.phi_pos[cf.na];
            let phi_j = self.phi_pos[cf.nb];
            let h_f = cf.d_a + cf.d_b;
            let d_i = self.d_1g[cf.na] + 0.25 * od_damping * h_f;
            let d_j = self.d_1g[cf.nb] + 0.25 * od_damping * h_f;
            let tau_raw = cf.area / (cf.d_a / d_i + cf.d_b / d_j);
            let raw_dh = (tau_raw * (phi_i - phi_j) - aj) / (phi_i + phi_j);
            // C31 M-matrix-safe current-consistent face coupling: guarantees tau_c ± dh >= 0.
            let (tau_c, dh) = if phi_i < safe_floor || phi_j < safe_floor {
                (
                    tau_raw,
                    atome_kernel::nodal::nodal_d_hat_clamp_f64(raw_dh, tau_raw, 0.95)
                        .unwrap_or_else(|_| {
                            raw_dh.clamp(-0.95 * tau_raw, 0.95 * tau_raw)
                        }),
                )
            } else {
                consistent_face_coupling_f64(tau_raw, raw_dh, aj, phi_i, phi_j)
            };
            self.values[cf.k_aa] += tau_c - dh;
            self.values[cf.k_bb] += tau_c + dh;
            self.values[cf.k_ab] -= tau_c + dh;
            self.values[cf.k_ba] -= tau_c - dh;
        }
        for bf in &self.coarse_bnd {
            let mut aj = 0.0_f64;
            for &(f_idx, weight) in &self.coarse_fine_refs[bf.fine_start..bf.fine_end] {
                let j0_sum = face_j0_1g[f_idx];
                aj += if blk1 {
                    bf.area * j0_sum
                } else {
                    weight * j0_sum
                };
            }
            let phi_i = self.phi_pos[bf.node];
            let ah_b = if phi_i < safe_floor {
                let h_diff = bf.area
                    * (self.d_1g[bf.node] / self.node_volumes[bf.node].cbrt().max(1.0));
                (aj / safe_floor).clamp(0.0, 100.0 * h_diff.max(1.0))
            } else {
                aj / phi_i
            };
            // C31: an inward net boundary current on early iterates would make the coarse diagonal
            // negative and break M-matrix ILU(0); clamp to 0 (inactive at convergence).
            let ah_b = if ah_b < 0.0 { 0.0 } else { ah_b };
            self.values[bf.k_aa] += ah_b;
        }
    }

    /// Solves the 1G linear system `(A - inv_ks * F) z = c_rhs` using `ILU(0)`/`BiCGSTAB`
    /// (with `GMRES(m)` fallback on breakdown).
    pub(super) fn solve_linear_1g(
        &mut self,
        inv_ks: Option<f64>,
        tol: f64,
        max_inner: usize,
        gmres_restart: usize,
        use_x0: bool,
    ) -> Result<(), NeutronicsError> {
        let nn = self.n_nodes;
        let pat = CsrPattern {
            indptr: &self.indptr,
            indices: &self.indices,
            diag_slots: &self.diag_slots,
        };
        if !self.is_ilu && self.inv_diag.iter().all(|&v| v == 0.0) {
            self.is_ilu =
                factor_ilu0_1g(pat, &self.values, None, &mut self.lu, &mut self.inv_diag);
        }
        let shift = inv_ks.map(|iks| (&self.diag_slots[..], &self.diag_f[..], iks));
        // Reuse the unshifted ILU(0) factor first to avoid refactoring on every Wielandt step;
        // refactor the shifted operator only if the unshifted preconditioner fails to converge.
        {
            let indptr = &self.indptr;
            let indices = &self.indices;
            let pat = CsrPattern {
                indptr,
                indices,
                diag_slots: &self.diag_slots,
            };
            let values = &self.values;
            let lu = &self.lu[..];
            let inv_d = &self.inv_diag[..];
            let is_ilu = self.is_ilu;
            let mut apply_a = |v: &[f64], out: &mut [f64]| {
                csr_1g_matvec(nn, indptr, indices, values, shift, v, out);
            };
            let mut apply_p = |r: &[f64], z: &mut [f64]| {
                apply_ilu0_1g(pat, lu, inv_d, is_ilu, r, z);
            };
            let x0 = if use_x0 { Some(&self.c_phi[..]) } else { None };
            if bicgstab_nem_inplace(
                nn,
                &mut apply_a,
                &mut apply_p,
                &self.c_rhs,
                x0,
                BicgParams {
                    tol,
                    max_iter: max_inner.min(20),
                },
                &mut self.krylov.bicg,
            )
            .is_ok()
            {
                self.c_phi_t.copy_from_slice(&self.krylov.bicg.x);
                return Ok(());
            }
        }
        let (lu, inv_d, is_ilu) = if let Some(iks) = inv_ks {
            let pat = CsrPattern {
                indptr: &self.indptr,
                indices: &self.indices,
                diag_slots: &self.diag_slots,
            };
            self.shifted_is_ilu = factor_ilu0_1g(
                pat,
                &self.values,
                Some((&self.diag_f, iks)),
                &mut self.shifted_lu,
                &mut self.shifted_inv_diag,
            );
            (
                &self.shifted_lu[..],
                &self.shifted_inv_diag[..],
                self.shifted_is_ilu,
            )
        } else {
            (&self.lu[..], &self.inv_diag[..], self.is_ilu)
        };
        let indptr = &self.indptr;
        let indices = &self.indices;
        let pat = CsrPattern {
            indptr,
            indices,
            diag_slots: &self.diag_slots,
        };
        let values = &self.values;
        let mut apply_a = |v: &[f64], out: &mut [f64]| {
            csr_1g_matvec(nn, indptr, indices, values, shift, v, out);
        };
        let mut apply_p = |r: &[f64], z: &mut [f64]| {
            apply_ilu0_1g(pat, lu, inv_d, is_ilu, r, z);
        };
        let x0 = if use_x0 { Some(&self.c_phi[..]) } else { None };
        let res = bicgstab_nem_inplace(
            nn,
            &mut apply_a,
            &mut apply_p,
            &self.c_rhs,
            x0,
            BicgParams {
                tol,
                max_iter: max_inner.min(80),
            },
            &mut self.krylov.bicg,
        );
        match res {
            Ok(_) => {
                self.c_phi_t.copy_from_slice(&self.krylov.bicg.x);
                Ok(())
            }
            Err(NeutronicsError::NonConverged(_)) => {
                let restart = gmres_restart.clamp(10, 20);
                let gm = self.krylov.ensure_gmres(nn, restart);
                gmres_inplace(
                    nn,
                    &mut apply_a,
                    &mut apply_p,
                    &self.c_rhs,
                    x0,
                    GmresParams::with_roundoff_stagnation(restart, tol, 4),
                    gm,
                )?;
                self.c_phi_t.copy_from_slice(&gm.x);
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// Solves the 1G coarse eigenvalue problem via power/Wielandt iteration starting from `k_cur`,
    /// returning the updated `(k_coarse, converged)`.
    pub(super) fn solve_eigen_1g(
        &mut self,
        k_init: f64,
        tol: f64,
        max_outer: usize,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<f64, NeutronicsError> {
        let nn = self.n_nodes;
        let pat = CsrPattern {
            indptr: &self.indptr,
            indices: &self.indices,
            diag_slots: &self.diag_slots,
        };
        self.is_ilu =
            factor_ilu0_1g(pat, &self.values, None, &mut self.lu, &mut self.inv_diag);
        self.c_phi.copy_from_slice(&self.phi_pos);
        for (dst, (&df, &p)) in
            self.c_q.iter_mut().zip(self.diag_f.iter().zip(&self.c_phi))
        {
            *dst = df * p;
        }
        let q0_norm = dot(&self.c_q, &self.c_q).sqrt();
        if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "1G coarse fission vanished".to_string(),
            ));
        }
        for v in &mut self.c_phi {
            *v /= q0_norm;
        }
        for v in &mut self.c_q {
            *v /= q0_norm;
        }
        csr_1g_matvec(
            nn,
            &self.indptr,
            &self.indices,
            &self.values,
            None,
            &self.c_phi,
            &mut self.c_mv,
        );
        let inv_k0 = 1.0 / k_init;
        let res0 = self
            .c_mv
            .iter()
            .zip(&self.c_q)
            .map(|(&m, &qi)| (m - inv_k0 * qi).powi(2))
            .sum::<f64>()
            .sqrt();
        if res0 <= 1.0e-12 {
            return Ok(k_init);
        }

        let eff_tol = tol.min(res0 * 0.01).max(1.0e-12);
        let mut k = k_init;
        let mut k_prev = k_init;
        let inner_floor = (eff_tol * 0.01).clamp(1.0e-13, 1.0e-4);
        let mut outer_rel = res0.clamp(inner_floor, 1.0);
        let warm_limit = usize::from(res0 >= 0.05);

        for iter in 0..max_outer {
            let inner_tol = eisenstat_walker_tol(outer_rel, inner_floor);
            let k_next = if iter < warm_limit {
                self.c_rhs.copy_from_slice(&self.c_q);
                self.solve_linear_1g(None, inner_tol, max_inner, gmres_restart, true)?;
                for (dst, (&df, &p)) in self
                    .c_q_t
                    .iter_mut()
                    .zip(self.diag_f.iter().zip(&self.c_phi_t))
                {
                    *dst = df * p;
                }
                let qq = dot(&self.c_q, &self.c_q);
                let qq_t = dot(&self.c_q, &self.c_q_t);
                if qq_t <= 0.0 || !qq_t.is_finite() {
                    return Err(NeutronicsError::NonConverged(
                        "1G coarse warmup non-positive".to_string(),
                    ));
                }
                qq_t / qq
            } else {
                self.wielandt_step_1g(k, k_prev, inner_tol, max_inner, gmres_restart)?
            };
            let qt_norm = dot(&self.c_q_t, &self.c_q_t).sqrt();
            if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
                return Err(NeutronicsError::NonConverged(
                    "1G coarse fission collapsed".to_string(),
                ));
            }
            for i in 0..nn {
                self.c_phi_t[i] /= qt_norm;
                self.c_q_t[i] /= qt_norm;
            }
            let dk = (k_next - k).abs();
            let dq = self
                .c_q_t
                .iter()
                .zip(&self.c_q)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            outer_rel = dq.max(dk / k_next.max(1.0e-30));
            k_prev = k;
            k = k_next;
            self.c_phi.copy_from_slice(&self.c_phi_t);
            self.c_q.copy_from_slice(&self.c_q_t);
            if dk <= eff_tol * k.max(1.0) && dq <= eff_tol {
                return Ok(k);
            }
        }
        Ok(k)
    }

    /// Executes one Wielandt-shifted coarse 1G power step reusing the cached shifted `ILU(0)` factor.
    pub(super) fn wielandt_step_1g(
        &mut self,
        k: f64,
        k_prev: f64,
        inner_tol: f64,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<f64, NeutronicsError> {
        let delta_min = 0.08_f64;
        let mut k_s = wielandt_shift_f64(k, k_prev, delta_min, 5.0)?;
        for _attempt in 0..3 {
            let inv_k = 1.0 / k;
            let inv_ks = 1.0 / k_s;
            for (dst, &qi) in self.c_rhs.iter_mut().zip(&self.c_q) {
                *dst = (inv_k - inv_ks) * qi;
            }
            if self
                .solve_linear_1g(Some(inv_ks), inner_tol, max_inner, gmres_restart, true)
                .is_ok()
            {
                for (dst, (&df, &p)) in self
                    .c_q_t
                    .iter_mut()
                    .zip(self.diag_f.iter().zip(&self.c_phi_t))
                {
                    *dst = df * p;
                }
                let qq = dot(&self.c_q, &self.c_q);
                let qq_t = dot(&self.c_q, &self.c_q_t);
                if qq_t > 0.0 && qq_t.is_finite() {
                    let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                    if inv_k_new > 0.0 && inv_k_new.is_finite() {
                        return Ok(1.0 / inv_k_new);
                    }
                }
            }
            k_s = wielandt_shift_raise_f64(k_s, k, delta_min)?;
        }
        self.c_rhs.copy_from_slice(&self.c_q);
        self.solve_linear_1g(None, inner_tol, max_inner, gmres_restart, true)?;
        for (dst, (&df, &p)) in self
            .c_q_t
            .iter_mut()
            .zip(self.diag_f.iter().zip(&self.c_phi_t))
        {
            *dst = df * p;
        }
        let qq = dot(&self.c_q, &self.c_q);
        let qq_t = dot(&self.c_q, &self.c_q_t);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "1G coarse fallback non-positive".to_string(),
            ));
        }
        Ok(qq_t / qq)
    }

    /// Multiplies each fine cell's group fluxes by the damped coarse ratio `c_phi / phi_pos`
    /// (skipping prolongation if any ratio is non-finite or non-positive).
    pub(super) fn prolong_into(
        &self,
        mode: TransportMode,
        omega: f64,
        phi: &mut [f64],
    ) -> bool {
        let nc = self.n_cells;
        let nn = self.n_nodes;
        let blk = self.spatial_block;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        let mut vol_sum_new = 0.0_f64;
        let mut vol_sum_old = 0.0_f64;
        for (a, &vol) in self.node_volumes.iter().enumerate() {
            vol_sum_new += vol * self.c_phi[a];
            vol_sum_old += vol * self.phi_pos[a];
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
        let nonpos = self
            .c_phi
            .iter()
            .filter(|&&v| !(v * sign).is_finite() || (v * sign) <= 0.0)
            .count();
        if nonpos * 4 > nn {
            return false;
        }
        let ratios: Vec<f64> = (0..nn)
            .map(|a| {
                let old_v = self.phi_pos[a];
                let new_v = self.c_phi[a] * scale;
                if old_v > 1.0e-30 && new_v > 0.0 && new_v.is_finite() {
                    atome_kernel::nodal::cmfd_prolong_damped_f64(
                        new_v / old_v,
                        omega,
                        0.1,
                        10.0,
                    )
                    .unwrap_or(1.0)
                } else {
                    1.0
                }
            })
            .collect();
        phi.par_chunks_mut(dof_g).for_each(|phi_g| match mode {
            TransportMode::TransportSp3 => {
                for (a, &ratio) in ratios.iter().enumerate() {
                    let i0 = a * blk;
                    for i in i0..i0 + blk {
                        phi_g[2 * i] *= ratio;
                        phi_g[2 * i + 1] *= ratio;
                    }
                }
            }
            TransportMode::DiffusionP1 => {
                for (a, &ratio) in ratios.iter().enumerate() {
                    let i0 = a * blk;
                    for v in &mut phi_g[i0..i0 + blk] {
                        *v *= ratio;
                    }
                }
            }
        });
        true
    }

    /// Runs one full 1G-`CMFD` cycle: collapse XS, assemble matrix, solve (offloaded or CPU
    /// `ILU(0)`), and prolong onto fine flux `phi`, returning `(k_next, prolonged)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "executes one zero-alloc 1G-CMFD condensation, eigensolve, and prolongation step"
    )]
    pub(super) fn step(
        &mut self,
        xs: &MacroXsField,
        mode: TransportMode,
        phi: &mut [f64],
        k_cur: f64,
        face_j0: &[f64],
        coarse_tol: f64,
        max_outer: usize,
        omega: f64,
        od_damping: f64,
        max_inner: usize,
        gmres_restart: usize,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> (f64, bool) {
        self.collapse_cells(xs, mode, phi, 1.0e-30);
        self.assemble_matrix(face_j0, od_damping);
        let offloaded =
            offload.and_then(|o| self.offload_eigen_1g(o, k_cur, coarse_tol, max_outer));
        let solved = match offloaded {
            Some(k_cmfd) => Ok(k_cmfd),
            None => self.solve_eigen_1g(
                k_cur,
                coarse_tol,
                max_outer,
                max_inner,
                gmres_restart,
            ),
        };
        match solved {
            Ok(k_cmfd) => {
                let prolonged = self.prolong_into(mode, omega, phi);
                (if prolonged { k_cmfd } else { k_cur }, prolonged)
            }
            Err(_) => (k_cur, false),
        }
    }

    /// The 1G eigensolve of [`Self::solve_eigen_1g`] offered to `offload` (the coarse algorithm
    /// with Jacobi `BiCGSTAB`, e.g. on the device): the eigenvalue with `c_phi` set, or `None`
    /// (declined, broke down or failed: the CPU `ILU(0)` solve runs instead).
    pub(super) fn offload_eigen_1g(
        &mut self,
        offload: &mut (dyn CoarseEigenSolver + '_),
        k_cur: f64,
        tol: f64,
        max_outer: usize,
    ) -> Option<f64> {
        for (d, &slot) in self.c_diag.iter_mut().zip(&self.diag_slots) {
            *d = self.values[slot];
        }
        let sys = CoarseSystem {
            n: self.n_nodes,
            indptr: &self.indptr,
            indices: &self.indices,
            values: &self.values,
            diag: &self.c_diag,
            diag_f: &self.diag_f,
            phi_init: &self.phi_pos,
        };
        let req = CoarseRequest::new(k_cur, tol, max_outer, NEM_OFFLOAD_MAX_INNER);
        match offload.coarse_eigen(&sys, &req, &mut self.c_phi) {
            Ok(CoarseOutcome::Solved { k, .. }) if k.is_finite() && k > 0.0 => Some(k),
            _ => None,
        }
    }
}

/// Adaptive coarse `CMFD` `(tol, max_outer)` schedule tightened as the fine outer residual drops.
pub(super) fn cmfd_adaptive_schedule(
    outer_rel: f64,
    k_tol: f64,
    fiss_tol: f64,
) -> (f64, usize) {
    let min_tol = (fiss_tol * 0.02).min(k_tol * 0.05).min(1.0e-3);
    if outer_rel > 1.0e-3 {
        let ct = (outer_rel * 0.1).clamp(min_tol, 1.0e-3);
        let cap = if outer_rel > 1.0e-1 {
            8_usize
        } else if outer_rel > 1.0e-2 {
            10_usize
        } else {
            12_usize
        };
        (ct, cap)
    } else {
        let ct = (outer_rel * 0.05).clamp(min_tol, 1.0e-4);
        (ct, 20)
    }
}

/// Packages assembled within-group operators, preconditioners, compact `SP3` mirrors, and
/// kinetics cross sections into a [`NodalOperator`].
#[allow(
    clippy::too_many_arguments,
    reason = "constructs NodalOperator from assembled within-group operators and MacroXsField"
)]
pub(super) fn build_nodal_operator(
    config: TrigonalNemConfig,
    n_cells: usize,
    n_groups: usize,
    cell_volumes: Vec<f64>,
    within_group: Vec<WithinGroupOperator>,
    preconds: Vec<NemPrecond>,
    scat_flat: FlatScatter,
    has_upscatter: bool,
    first_upscatter_group: usize,
    xs: &MacroXsField,
) -> NodalOperator {
    let compact_within: Vec<Option<CompactNemBsr>> = within_group
        .par_iter()
        .map(|wg| match wg {
            WithinGroupOperator::Sp3(m) if n_cells >= 2_048 => {
                CompactNemBsr::try_from_bsr(m)
            }
            _ => None,
        })
        .collect();
    NodalOperator {
        mode: config.mode,
        n_cells,
        n_groups,
        delayed_groups: xs.delayed_groups,
        cell_volumes,
        within_group,
        compact_within,
        preconds,
        adjoint: OnceLock::new(),
        scat_flat,
        has_upscatter,
        first_upscatter_group,
        nu_sig_f: xs.expand_state_array(xs.state_nu_sig_f(), xs.n_groups),
        chi: xs.expand_state_array(xs.state_chi(), xs.n_groups),
        chi_p: xs.expand_state_array(xs.state_chi_p(), xs.n_groups),
        chi_d: xs.expand_state_array(xs.state_chi_d(), xs.delayed_groups * xs.n_groups),
        beta_i: xs.expand_state_array(xs.state_beta_i(), xs.delayed_groups),
        inv_vel: xs.expand_state_array(xs.state_inv_vel(), xs.n_groups),
        kappa_prompt_sig_f: xs
            .expand_state_array(xs.state_kappa_prompt_sig_f(), xs.n_groups),
        kappa_decay_sig_f: xs
            .expand_state_array(xs.state_kappa_decay_sig_f(), xs.n_groups),
        krylov_solver: config.krylov_solver,
        allow_upscatter: config.allow_upscatter,
        max_inner: config.max_inner,
        gmres_restart: config.gmres_restart,
    }
}
