// SPDX-License-Identifier: MIT

//! Host-side low-perturbation `CompactSp3` shared-base overlay map and extraction helpers.
//!
//! For S-curve sweeps and localized control-rod perturbations, >95% of cells share identical
//! diagonal and off-diagonal `CompactSp3` coefficients across all lanes. This module builds a
//! compact sparse overlay describing only the cells whose coefficients differ from lane `0` in
//! any group, enabling the `K=4` register-tiled shared-base CUDA kernels to load unperturbed
//! matrices once per tile while preserving bit-exact results with independent lanes.

use atome_neutronics::MultiGroupOperator;

use crate::CudaError;

// - structures section                                                               - //

/// Sparse cell-to-overlay index map shared across all lanes and groups of a batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedBasePertMap {
    /// Per-cell overlay slot (`-1` if unperturbed across all groups and lanes, else `0..n_pert`).
    pub pert_slot: Vec<i32>,
    /// Cell indices belonging to each overlay slot (`len == n_pert`).
    pub pert_cells: Vec<usize>,
    /// Exclusive-prefix offset into each lane's `pert_off` buffer (`len == n_pert + 1`).
    pub pert_off_ptr: Vec<i32>,
    /// Total off-diagonal coupling entries across all perturbed cells.
    pub total_pert_off: usize,
}

impl SharedBasePertMap {
    // functions
    /// Number of perturbed cells stored in the overlay.
    #[must_use]
    pub fn n_pert(&self) -> usize {
        self.pert_cells.len()
    }
}

/// Extracted per-group, per-lane compact overlay values for one batch.
#[derive(Clone, Debug)]
pub struct SharedBaseOverlay {
    /// `[g][l][4 * n_pert]` perturbed `2x2` diagonal blocks.
    pub pert_diag: Vec<Vec<Vec<f64>>>,
    /// `[g][l][2 * total_pert_off]` perturbed diagonal-off-diagonal couplings.
    pub pert_off: Vec<Vec<Vec<f64>>>,
    /// `[g][l][4 * n_pert]` narrowed `f32` `2x2` diagonal-block inverses.
    pub pert_inv_f32: Vec<Vec<Vec<f32>>>,
}

// - functions section                                                                - //

/// Computes the exact `f32`-narrowed inverse of one `2x2` diagonal block `[b0, b1, b2, b3]`,
/// matching `build_diag_inv_f32` and `sp3_compact_extract_diag_inv_f32` bit-for-bit.
fn invert_diag_2x2_f32(b: [f64; 4], cell: usize) -> Result<[f32; 4], CudaError> {
    let det = b[0] * b[3] - b[1] * b[2];
    if !det.is_finite() || det.abs() < 1.0e-30 {
        return Err(CudaError::InvalidInput(format!(
            "shared-base singular diag block at cell {cell}"
        )));
    }
    let inv_det = 1.0 / det;
    let f32_lim = f64::from(f32::MAX);
    let mut out = [0.0_f32; 4];
    for (dst, v) in out.iter_mut().zip([
        b[3] * inv_det,
        -b[1] * inv_det,
        -b[2] * inv_det,
        b[0] * inv_det,
    ]) {
        if !v.is_finite() || v.abs() > f32_lim {
            return Err(CudaError::InvalidInput(format!(
                "shared-base FP32 diag inverse overflow at cell {cell}"
            )));
        }
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "explicitly finite and range-checked FP32 preconditioner entry"
        )]
        let narrow = v as f32;
        *dst = narrow;
    }
    Ok(out)
}

/// Checks whether two `2x2` or `2`-element slices are bitwise identical.
#[inline]
fn f64_bits_eq<const N: usize>(a: [f64; N], b: [f64; N]) -> bool {
    let mut k = 0_usize;
    while k < N {
        if a[k].to_bits() != b[k].to_bits() {
            return false;
        }
        k += 1;
    }
    true
}

/// Builds a [`SharedBasePertMap`] over `ops` when:
/// - `ops.len() >= 2`,
/// - `!adjoint` (forward steady `CompactSp3` views),
/// - every operator carries `CompactSp3` views across all groups with identical pattern, and
/// - strictly fewer than or equal to 25% of cells differ from lane `0` (`n_pert * 4 <= n_cells`).
///
/// Returns `None` whenever standard per-lane matrices should be used instead.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "validates CompactSp3 patterns, scans cells in parallel, and verifies C47 map"
)]
pub fn build_shared_base_pert_map(
    ops: &[&MultiGroupOperator],
    adjoint: bool,
) -> Option<SharedBasePertMap> {
    if adjoint || ops.len() < 2 {
        return None;
    }
    let op0 = ops[0];
    let (nc, ng) = (op0.n_cells, op0.n_groups);
    if nc == 0 || ng == 0 {
        return None;
    }
    // Validate identical CompactSp3 patterns across all groups and lanes.
    let v00 = op0.within_group_sp3_compact(0)?;
    let (off_ptr, lower_end, off_cols) = (v00.off_ptr, v00.lower_end, v00.off_cols);
    let n_off = off_cols.len();
    for op in ops {
        if op.n_cells != nc || op.n_groups != ng {
            return None;
        }
        for g in 0..ng {
            let v = op.within_group_sp3_compact(g)?;
            if v.diag.len() != nc
                || v.off_vals.len() != n_off
                || v.off_ptr != off_ptr
                || v.lower_end != lower_end
                || v.off_cols != off_cols
            {
                return None;
            }
        }
    }
    // Scan cells in parallel to find any cell perturbed in any (group, lane >= 1).
    let views: Vec<Vec<_>> = ops
        .iter()
        .map(|op| {
            (0..ng)
                .filter_map(|g| op.within_group_sp3_compact(g))
                .collect()
        })
        .collect();
    let is_pert: Vec<bool> = if nc >= 4_096 {
        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(8);
        let chunk_sz = nc.div_ceil(n_threads);
        let mut flags = vec![false; nc];
        let v0 = &views[0];
        let vrest = &views[1..];
        std::thread::scope(|scope| {
            for (ti, dst) in flags.chunks_mut(chunk_sz).enumerate() {
                let c_start = ti * chunk_sz;
                scope.spawn(move || {
                    for (local, out) in dst.iter_mut().enumerate() {
                        let c = c_start + local;
                        let s = usize::try_from(off_ptr[c]).unwrap_or(0);
                        let e = usize::try_from(off_ptr[c + 1]).unwrap_or(0);
                        let mut hit = false;
                        'lanes: for lane_views in vrest {
                            for (g, v_l) in lane_views.iter().enumerate() {
                                if !f64_bits_eq(v_l.diag[c], v0[g].diag[c]) {
                                    hit = true;
                                    break 'lanes;
                                }
                                for k in s..e {
                                    if !f64_bits_eq(v_l.off_vals[k], v0[g].off_vals[k]) {
                                        hit = true;
                                        break 'lanes;
                                    }
                                }
                            }
                        }
                        *out = hit;
                    }
                });
            }
        });
        flags
    } else {
        (0..nc)
            .map(|c| {
                let s = usize::try_from(off_ptr[c]).unwrap_or(0);
                let e = usize::try_from(off_ptr[c + 1]).unwrap_or(0);
                for lane_views in &views[1..] {
                    for (g, v_l) in lane_views.iter().enumerate() {
                        let v_0 = &views[0][g];
                        if !f64_bits_eq(v_l.diag[c], v_0.diag[c]) {
                            return true;
                        }
                        for k in s..e {
                            if !f64_bits_eq(v_l.off_vals[k], v_0.off_vals[k]) {
                                return true;
                            }
                        }
                    }
                }
                false
            })
            .collect()
    };

    let mut pert_slot = vec![-1_i32; nc];
    let mut pert_cells = Vec::new();
    let mut pert_off_ptr = vec![0_i32];
    let mut total_pert_off = 0_usize;
    for (c, &p) in is_pert.iter().enumerate() {
        if !p {
            continue;
        }
        let slot_i32 = i32::try_from(pert_cells.len()).ok()?;
        pert_slot[c] = slot_i32;
        pert_cells.push(c);
        let s = usize::try_from(off_ptr[c]).ok()?;
        let e = usize::try_from(off_ptr[c + 1]).ok()?;
        total_pert_off = total_pert_off.checked_add(e.checked_sub(s)?)?;
        pert_off_ptr.push(i32::try_from(total_pert_off).ok()?);
    }
    let off_ptr_i32: Vec<i32> = off_ptr
        .iter()
        .map(|&v| i32::try_from(v).ok())
        .collect::<Option<Vec<i32>>>()?;
    if !atome_kernel::batch_layout::validate_shared_base_pert_map(
        nc,
        &off_ptr_i32,
        &pert_slot,
        &pert_off_ptr,
        pert_cells.len(),
    ) {
        return None;
    }
    Some(SharedBasePertMap {
        pert_slot,
        pert_cells,
        pert_off_ptr,
        total_pert_off,
    })
}

/// Extracts per-(group, lane) compact overlay buffers (`pert_diag`, `pert_off`, `pert_inv_f32`)
/// matching `map`.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if any lane is missing `CompactSp3` views or has a
/// singular / overflowing `2x2` diagonal block.
pub fn extract_shared_base_overlay(
    ops: &[&MultiGroupOperator],
    map: &SharedBasePertMap,
) -> Result<SharedBaseOverlay, CudaError> {
    let ng = ops[0].n_groups;
    let n_lanes = ops.len();
    let n_pert = map.n_pert();
    let tot_off = map.total_pert_off;
    let mut pert_diag = Vec::with_capacity(ng);
    let mut pert_off = Vec::with_capacity(ng);
    let mut pert_inv_f32 = Vec::with_capacity(ng);
    for g in 0..ng {
        let mut gd = Vec::with_capacity(n_lanes);
        let mut go = Vec::with_capacity(n_lanes);
        let mut gi = Vec::with_capacity(n_lanes);
        for op in ops {
            let v = op.within_group_sp3_compact(g).ok_or_else(|| {
                CudaError::InvalidInput(format!("group {g} missing CompactSp3 view"))
            })?;
            let mut diag = Vec::with_capacity(4 * n_pert);
            let mut off = Vec::with_capacity(2 * tot_off);
            let mut inv = Vec::with_capacity(4 * n_pert);
            for &c in &map.pert_cells {
                let d = v.diag[c];
                diag.extend_from_slice(&d);
                inv.extend_from_slice(&invert_diag_2x2_f32(d, c)?);
                let s = usize::try_from(v.off_ptr[c]).unwrap_or(0);
                let e = usize::try_from(v.off_ptr[c + 1]).unwrap_or(0);
                for k in s..e {
                    off.extend_from_slice(&v.off_vals[k]);
                }
            }
            gd.push(diag);
            go.push(off);
            gi.push(inv);
        }
        pert_diag.push(gd);
        pert_off.push(go);
        pert_inv_f32.push(gi);
    }
    Ok(SharedBaseOverlay {
        pert_diag,
        pert_off,
        pert_inv_f32,
    })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::{CsrMatrixF64, MacroXsArrays, MacroXsField};
    use atome_mesh::{
        BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh,
        hex_ring_coords,
    };
    use atome_neutronics::PrecondKind;

    fn make_mini_hex_mesh() -> HexZMesh {
        let coords = hex_ring_coords(2);
        let reg_2d = vec![0_usize; coords.len()];
        let reg_3d = vec![0_usize; coords.len() * 2];
        let base = Hex2dMesh::new(
            &coords,
            &reg_2d,
            17.90,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::Vacuum,
        )
        .expect("mini hex 2d mesh");
        HexZMesh::new(
            base,
            vec![0.0, 20.0, 40.0],
            Some(reg_3d),
            BoundaryCond::Vacuum,
        )
        .expect("mini hex 3d mesh")
    }

    fn make_mini_hex_op(perturb_cell: Option<usize>, scale: f64) -> MultiGroupOperator {
        let mesh = make_mini_hex_mesh();
        let nc = mesh.num_cells();
        let ng = 2_usize;
        let mut cell_to_state = vec![0_u32; nc];
        if let Some(c) = perturb_cell {
            cell_to_state[c] = 1;
        }
        let mut a = MacroXsArrays::with_capacity(2, ng, 1);
        for st in 0..2_usize {
            let mult = if st == 1 { scale } else { 1.0 };
            a.sig_t.extend_from_slice(&[0.25 * mult, 0.40 * mult]);
            a.sig_tr.extend_from_slice(&[0.25 * mult, 0.40 * mult]);
            a.sig_t2.extend_from_slice(&[0.25 * mult, 0.40 * mult]);
            a.d0.extend_from_slice(&[1.0 / (0.75 * mult), 1.0 / (1.20 * mult)]);
            a.d2.extend_from_slice(&[9.0 / (8.75 * mult), 9.0 / (14.0 * mult)]);
            a.sig_a.extend_from_slice(&[0.05 * mult, 0.08 * mult]);
            a.nu_sig_f.extend_from_slice(&[0.06, 0.09]);
            a.chi.extend_from_slice(&[1.0, 0.0]);
            a.chi_p.extend_from_slice(&[1.0, 0.0]);
            a.chi_d.extend_from_slice(&[1.0, 0.0]);
            a.kappa_prompt_sig_f.extend_from_slice(&[1.0, 1.0]);
            a.kappa_decay_sig_f.extend_from_slice(&[0.0, 0.0]);
            a.inv_vel.extend_from_slice(&[1.0e-8, 2.0e-8]);
            a.beta_i.push(0.0035);
            let s0 = CsrMatrixF64 {
                n_rows: 2,
                n_cols: 2,
                indptr: vec![0, 1, 2],
                indices: vec![0, 0],
                values: vec![0.10, 0.10],
            };
            a.sig_s0.push(std::sync::Arc::new(s0));
        }
        let xs = MacroXsField::from_state_arrays(cell_to_state, ng, 1, a).unwrap();
        let pattern = atome_neutronics::MeshSparsityPattern::build(&mesh).unwrap();
        MultiGroupOperator::assemble_steady_compact_with_pattern(
            &mesh,
            &xs,
            PrecondKind::BlockJacobi,
            &pattern,
        )
        .unwrap()
    }

    #[test]
    fn shared_base_pert_map_reconstructs_all_lanes_bit_exact() {
        let op0 = make_mini_hex_op(None, 1.0);
        let op1 = make_mini_hex_op(Some(3), 1.35);
        let op2 = make_mini_hex_op(Some(3), 1.75);
        let ops = [&op0, &op1, &op2];

        let map = build_shared_base_pert_map(&ops, false).expect("pert map");
        assert!(map.n_pert() >= 1 && map.n_pert() * 4 <= op0.n_cells);
        assert!(map.pert_slot[3] >= 0, "perturbed cell 3 must be in overlay");
        assert!(
            map.pert_slot.iter().any(|&s| s < 0),
            "unperturbed cells must share base matrix"
        );

        let ov = extract_shared_base_overlay(&ops, &map).expect("overlay");
        for g in 0..op0.n_groups {
            let v0 = op0.within_group_sp3_compact(g).unwrap();
            for (l, op) in ops.iter().enumerate() {
                let vl = op.within_group_sp3_compact(g).unwrap();
                for c in 0..op0.n_cells {
                    let s = usize::try_from(v0.off_ptr[c]).unwrap();
                    let e = usize::try_from(v0.off_ptr[c + 1]).unwrap();
                    if map.pert_slot[c] < 0 {
                        assert!(f64_bits_eq(vl.diag[c], v0.diag[c]));
                        for k in s..e {
                            assert!(f64_bits_eq(vl.off_vals[k], v0.off_vals[k]));
                        }
                    } else {
                        let ps = usize::try_from(map.pert_slot[c]).unwrap();
                        assert_eq!(
                            &ov.pert_diag[g][l][4 * ps..4 * ps + 4],
                            vl.diag[c].as_slice()
                        );
                        let po0 = usize::try_from(map.pert_off_ptr[ps]).unwrap();
                        for j in 0..(e - s) {
                            assert_eq!(
                                &ov.pert_off[g][l][2 * (po0 + j)..2 * (po0 + j) + 2],
                                vl.off_vals[s + j].as_slice()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn shared_base_returns_none_when_too_many_cells_perturbed() {
        let op0 = make_mini_hex_op(None, 1.0);
        let mesh = make_mini_hex_mesh();
        let nc = mesh.num_cells();
        let ng = 2_usize;
        let mut a = MacroXsArrays::with_capacity(1, ng, 1);
        a.sig_t.extend_from_slice(&[0.5, 0.8]);
        a.sig_tr.extend_from_slice(&[0.5, 0.8]);
        a.sig_t2.extend_from_slice(&[0.5, 0.8]);
        a.d0.extend_from_slice(&[1.0 / 1.5, 1.0 / 2.4]);
        a.d2.extend_from_slice(&[9.0 / 17.5, 9.0 / 28.0]);
        a.sig_a.extend_from_slice(&[0.1, 0.16]);
        a.nu_sig_f.extend_from_slice(&[0.06, 0.09]);
        a.chi.extend_from_slice(&[1.0, 0.0]);
        a.chi_p.extend_from_slice(&[1.0, 0.0]);
        a.chi_d.extend_from_slice(&[1.0, 0.0]);
        a.kappa_prompt_sig_f.extend_from_slice(&[1.0, 1.0]);
        a.kappa_decay_sig_f.extend_from_slice(&[0.0, 0.0]);
        a.inv_vel.extend_from_slice(&[1.0e-8, 2.0e-8]);
        a.beta_i.push(0.0035);
        a.sig_s0.push(std::sync::Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 2],
            indices: vec![0, 0],
            values: vec![0.1, 0.1],
        }));
        let xs_all = MacroXsField::from_state_arrays(vec![0; nc], ng, 1, a).unwrap();
        let pattern = atome_neutronics::MeshSparsityPattern::build(&mesh).unwrap();
        let op_all = MultiGroupOperator::assemble_steady_compact_with_pattern(
            &mesh,
            &xs_all,
            PrecondKind::BlockJacobi,
            &pattern,
        )
        .unwrap();
        assert!(build_shared_base_pert_map(&[&op0, &op_all], false).is_none());
    }
}
