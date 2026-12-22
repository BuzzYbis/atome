// SPDX-License-Identifier: MIT

//! Material-deduplicated off-diagonal inter-group scattering tables for zero-host-sync GPU
//! multi-group `SP3` sweeps.

use std::collections::HashMap;

use crate::CudaError;
#[cfg(feature = "cuda")]
use atome_neutronics::MultiGroupOperator;

// - constants section                                                                - //

/// Maximum GPU buffer budget (`512 MiB`) for material-deduplicated inter-group scatter tables
/// (sufficient for per-assembly coupled 33-group Bondarenko states without host-coarse fallback).
pub const MAX_DEDUP_SCATTER_BYTES: usize = 512 * 1024 * 1024;

// - structures section                                                               - //

/// Material-deduplicated off-diagonal scattering table for zero-host-sync GPU group sweeps.
#[derive(Clone, Debug, PartialEq)]
pub struct DedupScatterTable {
    /// Unique material slot index `0..n_mats` per cell (`len == n_cells`).
    pub cell_mat_id: Vec<i32>,
    /// Compressed row pointers (`len == n_mats * n_groups + 1`).
    pub mat_indptr: Vec<i32>,
    /// Source/destination group indices (`len == nnz_unique`).
    pub mat_other: Vec<i32>,
    /// Scattering cross-section values `[1/cm]` (`len == nnz_unique`).
    pub mat_vals: Vec<f64>,
}

/// Device copy of a material-deduplicated off-diagonal scattering table and cell volumes.
#[cfg(feature = "cuda")]
pub(super) struct GpuDedupScatter {
    pub(super) n_mats: usize,
    pub(super) d_cell_volumes: cudarc::driver::CudaSlice<f64>,
    pub(super) d_cell_mat_id: cudarc::driver::CudaSlice<i32>,
    pub(super) d_mat_indptr: cudarc::driver::CudaSlice<i32>,
    pub(super) d_mat_other: cudarc::driver::CudaSlice<i32>,
    pub(super) d_mat_vals: cudarc::driver::CudaSlice<f64>,
    pub(super) upload_bytes: usize,
}

#[cfg(feature = "cuda")]
impl GpuDedupScatter {
    // constructors
    /// Validates and uploads an already-deduplicated scatter table.
    fn from_table(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        cell_volumes: &[f64],
        n_groups: usize,
        table: &DedupScatterTable,
    ) -> Result<Self, CudaError> {
        let n_mats = table.mat_indptr.len().saturating_sub(1) / n_groups.max(1);
        let expected_rows = atome_kernel::launch::checked_extent2(n_mats, n_groups)
            .ok_or_else(|| {
                CudaError::InvalidInput("dedup scatter row count overflow".to_owned())
            })?;
        if table.mat_indptr.len() != expected_rows + 1 {
            return Err(CudaError::InvalidInput(
                "dedup scatter mat_indptr length inconsistent with n_mats * n_groups + 1"
                    .to_owned(),
            ));
        }
        let n_mats_i = atome_kernel::launch::i32_count(n_mats).ok_or_else(|| {
            CudaError::InvalidInput("dedup scatter n_mats exceeds i32".to_owned())
        })?;
        if table.cell_mat_id.iter().any(|&m| m < 0 || m >= n_mats_i) {
            return Err(CudaError::InvalidInput(
                "dedup scatter cell_mat_id out of bounds".to_owned(),
            ));
        }
        if !atome_kernel::subchannel::validate_pin_subchannel_map_i32(
            expected_rows,
            n_groups,
            &table.mat_indptr,
            &table.mat_other,
        ) {
            return Err(CudaError::InvalidInput(
                "dedup scatter CSR failed C29 validation".to_owned(),
            ));
        }
        let d_cell_volumes = stream
            .clone_htod(cell_volumes)
            .map_err(|e| CudaError::Device(format!("dedup htod vol: {e:?}")))?;
        let d_cell_mat_id = stream
            .clone_htod(&table.cell_mat_id)
            .map_err(|e| CudaError::Device(format!("dedup htod mat_id: {e:?}")))?;
        let d_mat_indptr = stream
            .clone_htod(&table.mat_indptr)
            .map_err(|e| CudaError::Device(format!("dedup htod indptr: {e:?}")))?;
        let other_host: &[i32] = if table.mat_other.is_empty() {
            &[0_i32]
        } else {
            &table.mat_other
        };
        let vals_host: &[f64] = if table.mat_vals.is_empty() {
            &[0.0_f64]
        } else {
            &table.mat_vals
        };
        let d_mat_other = stream
            .clone_htod(other_host)
            .map_err(|e| CudaError::Device(format!("dedup htod other: {e:?}")))?;
        let d_mat_vals = stream
            .clone_htod(vals_host)
            .map_err(|e| CudaError::Device(format!("dedup htod vals: {e:?}")))?;
        let upload_bytes = cell_volumes.len() * 8
            + (table.cell_mat_id.len() + table.mat_indptr.len() + other_host.len()) * 4
            + vals_host.len() * 8;
        Ok(Self {
            n_mats,
            d_cell_volumes,
            d_cell_mat_id,
            d_mat_indptr,
            d_mat_other,
            d_mat_vals,
            upload_bytes,
        })
    }

    /// Deduplicates `op`'s off-diagonal scatter table (transposed if `adjoint`) and uploads it if
    /// it fits within [`MAX_DEDUP_SCATTER_BYTES`].
    pub(super) fn from_op(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<Option<Self>, CudaError> {
        let view = op.state_scatter_parts(adjoint)?;
        let Some(table) = deduplicate_state_scatter(
            op.n_cells,
            op.n_groups,
            view.cell_to_state,
            view.state_indptr,
            view.state_other,
            view.state_values,
            MAX_DEDUP_SCATTER_BYTES,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(Self::from_table(
            stream,
            op.cell_volumes(),
            op.n_groups,
            &table,
        )?))
    }

    /// Deduplicates and uploads a forward scatter table directly from `xs` without assembling a
    /// full [`MultiGroupOperator`].
    pub(super) fn from_xs(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        xs: &atome_data::MacroXsField,
        cell_volumes: &[f64],
    ) -> Result<Option<Self>, CudaError> {
        let scatter = atome_neutronics::StateScatter::build(xs)?;
        let view = scatter.view();
        let Some(table) = deduplicate_state_scatter(
            xs.n_cells,
            xs.n_groups,
            view.cell_to_state,
            view.state_indptr,
            view.state_other,
            view.state_values,
            MAX_DEDUP_SCATTER_BYTES,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(Self::from_table(
            stream,
            cell_volumes,
            xs.n_groups,
            &table,
        )?))
    }
}

// - functions section                                                                - //

/// Exact bit-level equality check of two cells' off-diagonal scattering rows across all groups.
fn cell_scatter_eq(
    indptr: &[u32],
    other: &[u32],
    values: &[f64],
    ng: usize,
    cell_a: usize,
    cell_b: usize,
) -> bool {
    let base_a = cell_a * ng;
    let base_b = cell_b * ng;
    for g in 0..ng {
        let ra = atome_kernel::cast::u32_to_usize(indptr[base_a + g])
            ..atome_kernel::cast::u32_to_usize(indptr[base_a + g + 1]);
        let rb = atome_kernel::cast::u32_to_usize(indptr[base_b + g])
            ..atome_kernel::cast::u32_to_usize(indptr[base_b + g + 1]);
        if other[ra.clone()] != other[rb.clone()] {
            return false;
        }
        let va = &values[ra];
        let vb = &values[rb];
        if va.len() != vb.len()
            || va.iter().zip(vb).any(|(x, y)| x.to_bits() != y.to_bits())
        {
            return false;
        }
    }
    true
}

/// Hash of one cell's scatter rows: four independent multiply-xor lanes (`FxHash` mixing) over the
/// row lengths, source groups and value bits. It only proposes materials: every grouping is checked
/// with [`cell_scatter_eq`] and a collision sends [`deduplicate_flat_scatter`] to the serial
/// algorithm, so the hash decides the speed, never the table.
fn hash_cell_scatter(
    indptr: &[u32],
    other: &[u32],
    values: &[f64],
    ng: usize,
    cell: usize,
) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mix = |h: u64, w: u64| (h.rotate_left(5) ^ w).wrapping_mul(K);
    let mut lanes = [0_u64, 1, 2, 3];
    let base = cell * ng;
    for g in 0..ng {
        let rs = atome_kernel::cast::u32_to_usize(indptr[base + g]);
        let re = atome_kernel::cast::u32_to_usize(indptr[base + g + 1]);
        lanes[0] = mix(
            lanes[0],
            u64::from(indptr[base + g + 1].wrapping_sub(indptr[base + g])),
        );
        let (o2, o_tail) = other[rs..re].as_chunks::<2>();
        let (v2, v_tail) = values[rs..re].as_chunks::<2>();
        for (op, vp) in o2.iter().zip(v2) {
            lanes[1] = mix(lanes[1], u64::from(op[0]) | (u64::from(op[1]) << 32));
            lanes[2] = mix(lanes[2], vp[0].to_bits());
            lanes[3] = mix(lanes[3], vp[1].to_bits());
        }
        for (&oi, &vi) in o_tail.iter().zip(v_tail) {
            lanes[1] = mix(lanes[1], u64::from(oi));
            lanes[2] = mix(lanes[2], vi.to_bits());
        }
    }
    lanes.iter().fold(0_u64, |h, &l| mix(h, l ^ (l >> 29)))
}

/// Applies `f` to every cell index in parallel chunks (scoped threads; serial below 8,192 cells)
/// and collects the results in cell order.
fn par_cells<T: Send, F: Fn(usize) -> T + Sync>(n_cells: usize, f: F) -> Vec<T> {
    let threads =
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    if n_cells < 8_192 || threads < 2 {
        return (0..n_cells).map(f).collect();
    }
    let chunk = n_cells.div_ceil(threads);
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n_cells)
            .step_by(chunk)
            .map(|start| {
                let end = (start + chunk).min(n_cells);
                scope.spawn(move || (start..end).map(f).collect::<Vec<T>>())
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    })
}

/// Appends one representative cell's `n_groups` off-diagonal scatter rows to `(mat_indptr, mat_other, mat_vals)`.
fn append_material_scatter_rows(
    cell: usize,
    n_groups: usize,
    (indptr, other, values): (&[u32], &[u32], &[f64]),
    (mat_indptr, mat_other, mat_vals): (&mut Vec<i32>, &mut Vec<i32>, &mut Vec<f64>),
) -> Result<(), CudaError> {
    let base = cell * n_groups;
    for g in 0..n_groups {
        let rs = atome_kernel::cast::u32_to_usize(indptr[base + g]);
        let re = atome_kernel::cast::u32_to_usize(indptr[base + g + 1]);
        for &o in &other[rs..re] {
            let o_i = i32::try_from(o).map_err(|_| {
                CudaError::InvalidInput("scatter group index exceeds i32::MAX".to_owned())
            })?;
            mat_other.push(o_i);
        }
        mat_vals.extend_from_slice(&values[rs..re]);
        let ptr_i = i32::try_from(mat_other.len()).map_err(|_| {
            CudaError::InvalidInput("dedup scatter nnz exceeds i32::MAX".to_owned())
        })?;
        mat_indptr.push(ptr_i);
    }
    Ok(())
}

/// Deduplicates per-cell off-diagonal inter-group scattering tables by unique material composition.
/// Returns `Ok(None)` cleanly if the compressed table exceeds `max_bytes`.
///
/// The cell hashes and the equality checks run in parallel: every cell is assigned to the first
/// cell with its hash and verified equal to it; on a hash collision (a cell differing from that
/// representative) the serial algorithm runs instead. Either way the table is the one of the
/// serial algorithm (materials numbered by first occurrence, unit-tested).
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on length mismatch or `i32` overflow.
pub fn deduplicate_flat_scatter(
    n_cells: usize,
    n_groups: usize,
    indptr: &[u32],
    other: &[u32],
    values: &[f64],
    max_bytes: usize,
) -> Result<Option<DedupScatterTable>, CudaError> {
    if indptr.len() != n_cells.saturating_mul(n_groups) + 1 || other.len() != values.len()
    {
        return Err(CudaError::InvalidInput(
            "deduplicate_flat_scatter input dimension mismatch".to_owned(),
        ));
    }
    let hashes = par_cells(n_cells, |i| {
        hash_cell_scatter(indptr, other, values, n_groups, i)
    });
    let mut first_of: HashMap<u64, usize> = HashMap::new();
    let mut rep_cells: Vec<usize> = Vec::new();
    let mut provisional = Vec::with_capacity(n_cells);
    for (i, &h) in hashes.iter().enumerate() {
        let m = *first_of.entry(h).or_insert_with(|| {
            rep_cells.push(i);
            rep_cells.len() - 1
        });
        provisional.push(m);
    }
    let consistent = par_cells(n_cells, |i| {
        cell_scatter_eq(
            indptr,
            other,
            values,
            n_groups,
            rep_cells[provisional[i]],
            i,
        )
    })
    .into_iter()
    .all(|ok| ok);
    if !consistent {
        return deduplicate_flat_scatter_serial(
            n_cells, n_groups, indptr, other, values, max_bytes,
        );
    }
    let mut mat_indptr = vec![0_i32];
    let mut mat_other = Vec::new();
    let mut mat_vals = Vec::new();
    for &i in &rep_cells {
        append_material_scatter_rows(
            i,
            n_groups,
            (indptr, other, values),
            (&mut mat_indptr, &mut mat_other, &mut mat_vals),
        )?;
        // The serial algorithm checks the size after every new material; sizes only grow, so a
        // check after each material refuses exactly the same inputs.
        let bytes =
            n_cells * 4 + mat_indptr.len() * 4 + mat_other.len() * 4 + mat_vals.len() * 8;
        if bytes > max_bytes {
            return Ok(None);
        }
    }
    let cell_mat_id = provisional
        .into_iter()
        .map(|m| {
            i32::try_from(m).map_err(|_| {
                CudaError::InvalidInput(
                    "dedup scatter material id exceeds i32::MAX".to_owned(),
                )
            })
        })
        .collect::<Result<Vec<i32>, CudaError>>()?;
    Ok(Some(DedupScatterTable {
        cell_mat_id,
        mat_indptr,
        mat_other,
        mat_vals,
    }))
}

/// Deduplicates state-indexed off-diagonal inter-group scattering tables in `O(n_states)` hash
/// work while scanning `cell in 0..n_cells` in ascending order so material numbering matches
/// [`deduplicate_flat_scatter_serial`] exactly.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on dimension mismatch, out-of-bounds state index, or
/// `i32` overflow.
pub fn deduplicate_state_scatter(
    n_cells: usize,
    n_groups: usize,
    cell_to_state: &[u32],
    state_indptr: &[u32],
    state_other: &[u32],
    state_values: &[f64],
    max_bytes: usize,
) -> Result<Option<DedupScatterTable>, CudaError> {
    let n_rows = state_indptr.len().saturating_sub(1);
    if cell_to_state.len() != n_cells
        || state_other.len() != state_values.len()
        || n_groups == 0
        || state_indptr.is_empty()
        || !n_rows.is_multiple_of(n_groups)
    {
        return Err(CudaError::InvalidInput(
            "deduplicate_state_scatter input dimension mismatch".to_owned(),
        ));
    }
    let n_states = n_rows / n_groups;
    let hashes: Vec<u64> = if n_states >= 1_024 {
        par_cells(n_states, |s| {
            hash_cell_scatter(state_indptr, state_other, state_values, n_groups, s)
        })
    } else {
        (0..n_states)
            .map(|s| {
                hash_cell_scatter(state_indptr, state_other, state_values, n_groups, s)
            })
            .collect()
    };
    let mut state_to_mat = vec![-1_i32; n_states];
    let mut buckets: HashMap<u64, Vec<(usize, i32)>> = HashMap::new();
    let mut rep_states = Vec::new();
    let mut cell_mat_id = Vec::with_capacity(n_cells);
    let mut mat_indptr = vec![0_i32];
    let mut mat_other = Vec::new();
    let mut mat_vals = Vec::new();

    for &s_u32 in cell_to_state {
        let s = atome_kernel::cast::u32_to_usize(s_u32);
        let mapped = *state_to_mat.get(s).ok_or_else(|| {
            CudaError::InvalidInput(format!(
                "deduplicate_state_scatter state index {s} >= n_states {n_states}"
            ))
        })?;
        if mapped >= 0 {
            cell_mat_id.push(mapped);
            continue;
        }
        let h = hashes[s];
        let existing = buckets.get(&h).and_then(|cands| {
            cands.iter().find_map(|&(rep_s, mat_id)| {
                cell_scatter_eq(
                    state_indptr,
                    state_other,
                    state_values,
                    n_groups,
                    rep_s,
                    s,
                )
                .then_some(mat_id)
            })
        });
        let mat_id = if let Some(m) = existing {
            m
        } else {
            let m = i32::try_from(rep_states.len()).map_err(|_| {
                CudaError::InvalidInput(
                    "dedup scatter material id exceeds i32::MAX".to_owned(),
                )
            })?;
            rep_states.push(s);
            append_material_scatter_rows(
                s,
                n_groups,
                (state_indptr, state_other, state_values),
                (&mut mat_indptr, &mut mat_other, &mut mat_vals),
            )?;
            let bytes = n_cells * 4
                + mat_indptr.len() * 4
                + mat_other.len() * 4
                + mat_vals.len() * 8;
            if bytes > max_bytes {
                return Ok(None);
            }
            buckets.entry(h).or_default().push((s, m));
            m
        };
        state_to_mat[s] = mat_id;
        cell_mat_id.push(mat_id);
    }

    Ok(Some(DedupScatterTable {
        cell_mat_id,
        mat_indptr,
        mat_other,
        mat_vals,
    }))
}

/// Serial reference of [`deduplicate_flat_scatter`] (hash-collision fallback and test oracle).
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on length mismatch or `i32` overflow.
pub fn deduplicate_flat_scatter_serial(
    n_cells: usize,
    n_groups: usize,
    indptr: &[u32],
    other: &[u32],
    values: &[f64],
    max_bytes: usize,
) -> Result<Option<DedupScatterTable>, CudaError> {
    if indptr.len() != n_cells.saturating_mul(n_groups) + 1 || other.len() != values.len()
    {
        return Err(CudaError::InvalidInput(
            "deduplicate_flat_scatter input dimension mismatch".to_owned(),
        ));
    }
    let mut cell_mat_id = Vec::with_capacity(n_cells);
    let mut mat_indptr = vec![0_i32];
    let mut mat_other = Vec::new();
    let mut mat_vals = Vec::new();
    let mut rep_cells = Vec::new();
    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();

    for i in 0..n_cells {
        let h = hash_cell_scatter(indptr, other, values, n_groups, i);
        let existing = buckets.get(&h).and_then(|cands| {
            cands.iter().copied().find(|&m| {
                cell_scatter_eq(indptr, other, values, n_groups, rep_cells[m], i)
            })
        });
        let mat_id = if let Some(m) = existing {
            m
        } else {
            let m = rep_cells.len();
            rep_cells.push(i);
            append_material_scatter_rows(
                i,
                n_groups,
                (indptr, other, values),
                (&mut mat_indptr, &mut mat_other, &mut mat_vals),
            )?;
            let bytes = n_cells * 4
                + mat_indptr.len() * 4
                + mat_other.len() * 4
                + mat_vals.len() * 8;
            if bytes > max_bytes {
                return Ok(None);
            }
            buckets.entry(h).or_default().push(m);
            m
        };
        let m_i = i32::try_from(mat_id).map_err(|_| {
            CudaError::InvalidInput(
                "dedup scatter material id exceeds i32::MAX".to_owned(),
            )
        })?;
        cell_mat_id.push(m_i);
    }

    Ok(Some(DedupScatterTable {
        cell_mat_id,
        mat_indptr,
        mat_other,
        mat_vals,
    }))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::{CsrMatrixF64, MacroXsField};
    use atome_mesh::{BoundaryCond, RzMesh};
    use atome_neutronics::{MultiGroupOperator, PrecondKind, TransportMode};

    #[test]
    fn deduplicate_flat_scatter_parallel_matches_serial() -> Result<(), CudaError> {
        let synth = |n_cells: usize, ng: usize, n_mats: usize| {
            let (mut indptr, mut other, mut values) =
                (vec![0_u32], Vec::new(), Vec::new());
            for i in 0..n_cells {
                let mat = (i * 7_919) % n_mats;
                for g in 0..ng {
                    for src in 0..ng {
                        if !(src + mat + g).is_multiple_of(3) {
                            other.push(u32::try_from(src).unwrap_or(0));
                            values.push(
                                0.01 * atome_kernel::cast::usize_to_f64(1 + mat)
                                    + 0.001 * atome_kernel::cast::usize_to_f64(src)
                                    + 0.0001 * atome_kernel::cast::usize_to_f64(g),
                            );
                        }
                    }
                    indptr.push(u32::try_from(other.len()).unwrap_or(0));
                }
            }
            (indptr, other, values)
        };
        for &(n_cells, n_mats) in &[
            (10_usize, 3_usize),
            (9_000, 1),
            (20_000, 7),
            (12_000, 12_000),
        ] {
            let ng = 5_usize;
            let (indptr, other, values) = synth(n_cells, ng, n_mats);
            for max_bytes in [usize::MAX, 200_000] {
                let par = deduplicate_flat_scatter(
                    n_cells, ng, &indptr, &other, &values, max_bytes,
                )?;
                let ser = deduplicate_flat_scatter_serial(
                    n_cells, ng, &indptr, &other, &values, max_bytes,
                )?;
                assert_eq!(
                    par, ser,
                    "n_cells={n_cells} n_mats={n_mats} max_bytes={max_bytes}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn deduplicate_state_scatter_matches_serial_flat_exactly() -> Result<(), CudaError> {
        let expand = |ng: usize,
                      c2s: &[u32],
                      s_ip: &[u32],
                      s_ot: &[u32],
                      s_vl: &[f64]|
         -> (Vec<u32>, Vec<u32>, Vec<f64>) {
            let (mut ip, mut ot, mut vl) = (vec![0_u32], Vec::new(), Vec::new());
            for &s_u in c2s {
                let s = atome_kernel::cast::u32_to_usize(s_u);
                for g in 0..ng {
                    let rs = atome_kernel::cast::u32_to_usize(s_ip[s * ng + g]);
                    let re = atome_kernel::cast::u32_to_usize(s_ip[s * ng + g + 1]);
                    ot.extend_from_slice(&s_ot[rs..re]);
                    vl.extend_from_slice(&s_vl[rs..re]);
                    ip.push(u32::try_from(ot.len()).unwrap_or(0));
                }
            }
            (ip, ot, vl)
        };
        // (a) Out-of-order states, (b) states 0 and 2 have identical scattering rows.
        let ng = 3_usize;
        let s_ip = vec![0_u32, 1, 2, 3, 4, 6, 6, 7, 8, 9];
        let s_ot = vec![1, 2, 0, 0, 1, 2, 1, 2, 0];
        let s_vl = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.2, 0.3];
        let c2s = vec![1_u32, 2, 1, 0, 2, 0];
        let (f_ip, f_ot, f_vl) = expand(ng, &c2s, &s_ip, &s_ot, &s_vl);
        for max_bytes in [usize::MAX, 40_usize] {
            let got = deduplicate_state_scatter(
                c2s.len(),
                ng,
                &c2s,
                &s_ip,
                &s_ot,
                &s_vl,
                max_bytes,
            )?;
            let want = deduplicate_flat_scatter_serial(
                c2s.len(),
                ng,
                &f_ip,
                &f_ot,
                &f_vl,
                max_bytes,
            )?;
            assert_eq!(got, want, "max_bytes={max_bytes}");
        }
        // (c) Empty scattering rows.
        let empty_ip = vec![0_u32; 2 * ng + 1];
        let empty_c2s = vec![1_u32, 0, 1];
        let (ef_ip, ef_ot, ef_vl) = expand(ng, &empty_c2s, &empty_ip, &[], &[]);
        let got_empty = deduplicate_state_scatter(
            empty_c2s.len(),
            ng,
            &empty_c2s,
            &empty_ip,
            &[],
            &[],
            usize::MAX,
        )?;
        let want_empty = deduplicate_flat_scatter_serial(
            empty_c2s.len(),
            ng,
            &ef_ip,
            &ef_ot,
            &ef_vl,
            usize::MAX,
        )?;
        assert_eq!(got_empty, want_empty);
        Ok(())
    }

    #[test]
    fn deduplicate_flat_scatter_matches_direct_scatter() -> Result<(), CudaError> {
        let mesh = RzMesh::new(
            vec![0.0, 2.0, 4.0, 6.0, 8.0],
            vec![0.0, 5.0],
            vec![0, 1, 0, 1],
            BoundaryCond::Vacuum,
        )?;
        let ng = 3_usize;
        let nc = 4_usize;
        let mat_a = CsrMatrixF64 {
            n_rows: 3_u32,
            n_cols: 3_u32,
            indptr: vec![0, 1, 3, 5],
            indices: vec![0, 0, 1, 1, 2],
            values: vec![0.20, 0.04, 0.25, 0.06, 0.30],
        };
        let mat_b = CsrMatrixF64 {
            n_rows: 3_u32,
            n_cols: 3_u32,
            indptr: vec![0, 1, 3, 6],
            indices: vec![0, 0, 1, 0, 1, 2],
            values: vec![0.18, 0.05, 0.22, 0.01, 0.07, 0.28],
        };
        let xs = MacroXsField::from_cell_arrays(
            nc,
            ng,
            1,
            atome_data::MacroXsArrays {
                sig_t: vec![0.35; nc * ng],
                sig_tr: vec![0.30; nc * ng],
                sig_t2: vec![0.45; nc * ng],
                d0: vec![1.1; nc * ng],
                d2: vec![0.5; nc * ng],
                sig_a: vec![0.05; nc * ng],
                nu_sig_f: vec![0.08; nc * ng],
                kappa_prompt_sig_f: vec![1.2e-12; nc * ng],
                kappa_decay_sig_f: vec![0.5e-13; nc * ng],
                chi: vec![0.7, 0.2, 0.1, 0.6, 0.3, 0.1, 0.7, 0.2, 0.1, 0.6, 0.3, 0.1],
                chi_p: vec![0.7, 0.2, 0.1, 0.6, 0.3, 0.1, 0.7, 0.2, 0.1, 0.6, 0.3, 0.1],
                chi_d: vec![0.7, 0.2, 0.1, 0.6, 0.3, 0.1, 0.7, 0.2, 0.1, 0.6, 0.3, 0.1],
                beta_i: vec![0.0035; nc],
                inv_vel: vec![1.0e-7; nc * ng],
                sig_s0: {
                    let mat_a = std::sync::Arc::new(mat_a);
                    let mat_b = std::sync::Arc::new(mat_b);
                    vec![mat_a.clone(), mat_b.clone(), mat_a, mat_b]
                },
            },
        )
        .map_err(|e| CudaError::InvalidInput(e.to_string()))?;
        let op = MultiGroupOperator::assemble(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::Ic0,
        )?;
        let phi = (0..op.total_dof())
            .map(|k| 1.0 + 0.07 * atome_kernel::cast::usize_to_f64(k))
            .collect::<Vec<_>>();
        let mut phi0_cell = vec![0.0_f64; nc * ng];
        op.init_phi0_cell_cache(&phi, &mut phi0_cell)?;

        for adjoint in [false, true] {
            let view = op.flat_scatter_parts(adjoint)?;
            let table = deduplicate_flat_scatter(
                nc,
                ng,
                view.indptr,
                view.other,
                view.values,
                MAX_DEDUP_SCATTER_BYTES,
            )?
            .ok_or_else(|| CudaError::InvalidInput("expected dedup table".to_owned()))?;
            assert_eq!(table.cell_mat_id, vec![0, 1, 0, 1]);
            assert_eq!(table.mat_indptr.len(), 2 * ng + 1);

            for g in 0..ng {
                let mut ref_rhs = vec![0.0_f64; nc * 2];
                op.accumulate_offdiag_scatter_cached(
                    adjoint,
                    g,
                    &phi0_cell,
                    &mut ref_rhs,
                )?;
                for i in 0..nc {
                    let m = usize::try_from(table.cell_mat_id[i])
                        .map_err(|_| CudaError::InvalidInput("neg mat id".to_owned()))?;
                    let row = m * ng + g;
                    let rs = usize::try_from(table.mat_indptr[row])
                        .map_err(|_| CudaError::InvalidInput("neg rs".to_owned()))?;
                    let re = usize::try_from(table.mat_indptr[row + 1])
                        .map_err(|_| CudaError::InvalidInput("neg re".to_owned()))?;
                    let mut scat = 0.0_f64;
                    for k in rs..re {
                        let og = usize::try_from(table.mat_other[k])
                            .map_err(|_| CudaError::InvalidInput("neg og".to_owned()))?;
                        scat += table.mat_vals[k] * phi0_cell[i * ng + og];
                    }
                    let q = op.cell_volumes()[i] * scat;
                    assert!((q - ref_rhs[2 * i]).abs() <= 1.0e-14);
                    assert!((-2.0 * q - ref_rhs[2 * i + 1]).abs() <= 1.0e-14);
                }
            }
        }
        Ok(())
    }
}
