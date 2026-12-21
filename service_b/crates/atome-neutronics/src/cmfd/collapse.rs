// SPDX-License-Identifier: MIT

//! Fine-to-coarse CMFD cross-section/current condensation, residual evaluation, and prolongation.

use atome_data::{CsrMatrixF64, EigenTol, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_kernel::coupling::consistent_face_coupling_f64;
use atome_mesh::GeometryEngine;
use rayon::prelude::*;

use super::coarse_op::CoarseCmfdOperator;
use super::mesh_cache::CmfdMeshCache;
use super::{BoundaryFaceSlot, CmfdConfig, CoarseGroupMap, Direction, InteriorFaceSlot};
use crate::NeutronicsError;
use crate::eigen::MultiGroupOperator;
use crate::krylov::dot;
use crate::sp3::TransportMode;

// - structures section                                                               - //

/// Reusable cell-major flux-transposition and collapsed coarse cross-section buffers.
pub(super) struct CellCollapseBuffers {
    pub(super) p0_cell: Vec<f64>,
    pub(super) p0h_cell: Vec<f64>,
    pub(super) phi_c_raw: Vec<f64>,
    pub(super) phi_c_pos: Vec<f64>,
    pub(super) sig_r_coarse: Vec<f64>,
    pub(super) sig_bz_coarse: Vec<f64>,
    pub(super) d_coarse: Vec<f64>,
    pub(super) sig_s_offdiag: Vec<f64>,
    pub(super) has_upscatter: bool,
    pub(super) nu_sig_f: Vec<f64>,
    pub(super) chi: Vec<f64>,
    pub(super) scat_rates: Vec<f64>,
}

impl CellCollapseBuffers {
    // constructors
    pub(super) fn new(nc: usize, ng: usize, gc: usize, mode: TransportMode) -> Self {
        let is_sp3 = mode == TransportMode::TransportSp3;
        Self {
            p0_cell: vec![0.0_f64; nc * ng],
            p0h_cell: if is_sp3 {
                vec![0.0_f64; nc * ng]
            } else {
                Vec::new()
            },
            phi_c_raw: vec![0.0_f64; gc * nc],
            phi_c_pos: vec![0.0_f64; gc * nc],
            sig_r_coarse: vec![0.0_f64; nc * gc],
            sig_bz_coarse: vec![0.0_f64; nc * gc],
            d_coarse: vec![0.0_f64; nc * gc],
            sig_s_offdiag: vec![0.0_f64; nc * gc * gc],
            has_upscatter: false,
            nu_sig_f: vec![0.0_f64; nc * gc],
            chi: vec![0.0_f64; nc * gc],
            scat_rates: vec![0.0_f64; gc * gc],
        }
    }
}

// - functions section                                                                - //

/// Transposes group-major flux slice `[g * dof_g + ...]` into cell-major `p0_cell`/`p0h_cell`
/// (`[loc_i * ng + g]`) for a contiguous cell chunk.
fn transpose_flux_chunk(
    mode: TransportMode,
    nc: usize,
    ng: usize,
    phi: &[f64],
    i_start: usize,
    p0_chunk: &mut [f64],
    p0h_chunk: &mut [f64],
) {
    let chunk_cells = p0_chunk.len() / ng;
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    for g in 0..ng {
        match mode {
            TransportMode::TransportSp3 => {
                let xg = &phi
                    [g * dof_g + 2 * i_start..g * dof_g + 2 * (i_start + chunk_cells)];
                for (loc_i, pair) in xg.as_chunks::<2>().0.iter().enumerate() {
                    let cell_g = loc_i * ng + g;
                    p0_chunk[cell_g] = pair[0] - 2.0 * pair[1];
                    p0h_chunk[cell_g] = pair[0];
                }
            }
            TransportMode::DiffusionP1 => {
                let xg = &phi[g * dof_g + i_start..g * dof_g + i_start + chunk_cells];
                for (loc_i, &val) in xg.iter().enumerate() {
                    p0_chunk[loc_i * ng + g] = val;
                }
            }
        }
    }
}

/// Parallel/serial transpose of group-major fine flux into cell-major scalar and `phi0_hat` caches.
pub(super) fn transpose_flux_by_cell_into(
    mode: TransportMode,
    nc: usize,
    ng: usize,
    phi: &[f64],
    p0_cell: &mut [f64],
    p0h_cell: &mut [f64],
) {
    if nc * ng < 131_072 {
        transpose_flux_chunk(mode, nc, ng, phi, 0, p0_cell, p0h_cell);
        return;
    }
    let slabs = rayon::current_num_threads().clamp(2, 8);
    let chunk_cells = nc.div_ceil(slabs).max(64);
    let elem_chunk = chunk_cells * ng;
    if mode == TransportMode::TransportSp3 {
        p0_cell
            .par_chunks_mut(elem_chunk)
            .zip(p0h_cell.par_chunks_mut(elem_chunk))
            .enumerate()
            .for_each(|(blk, (p0_c, p0h_c))| {
                transpose_flux_chunk(mode, nc, ng, phi, blk * chunk_cells, p0_c, p0h_c);
            });
    } else {
        p0_cell
            .par_chunks_mut(elem_chunk)
            .enumerate()
            .for_each(|(blk, p0_c)| {
                transpose_flux_chunk(mode, nc, ng, phi, blk * chunk_cells, p0_c, &mut []);
            });
    }
}

/// Collapses one fine cell's cross sections into 1 energy group using flux weighting (or unweighted
/// fallback when total flux is below `flux_floor`).
#[allow(
    clippy::too_many_arguments,
    reason = "internal per-cell 1G XS collapse kernel"
)]
fn collapse_cell_1g_item(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    flux_floor: f64,
    i: usize,
    p0_i: &[f64],
    p0h_i: &[f64],
    raw_i: &mut f64,
    pos_i: &mut f64,
    sig_r_i: &mut f64,
    sig_bz_i: &mut f64,
    d_i: &mut f64,
    nsf_i: &mut f64,
) {
    let ng = cache.n_groups;
    let cell_base = i * ng;
    let xs_base = xs.state_of_cell(i) * ng;
    let st_arr = xs.state_sig_t();
    let d0_arr = xs.state_d0();
    let prod = cache.production(xs);
    let scat_cell = &cache.scat_col[cell_base..cell_base + ng];
    let (mut sum_p0, mut sum_st, mut sum_scat, mut sum_d0, mut sum_d0h, mut sum_nsf) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for g in 0..ng {
        let idx = xs_base + g;
        let p0 = p0_i[g];
        sum_p0 += p0;
        sum_st += st_arr[idx] * p0;
        sum_scat += scat_cell[g] * p0;
        sum_d0 += d0_arr[idx] * p0;
        if cache.bz2 != 0.0 {
            sum_d0h += d0_arr[idx] * p0h_i[g];
        }
        sum_nsf += prod[idx] * p0;
    }
    *raw_i = sum_p0;
    if sum_p0 > flux_floor {
        *pos_i = sum_p0;
        *sig_r_i = (sum_st - sum_scat) / sum_p0;
        let d_val = sum_d0 / sum_p0;
        *d_i = if d_val > 0.0 && d_val.is_finite() {
            d_val
        } else {
            d0_arr[xs_base..xs_base + ng].iter().sum::<f64>() / usize_to_f64(ng)
        };
        *sig_bz_i = if cache.bz2 == 0.0 {
            0.0
        } else {
            cache.bz2 * sum_d0h / sum_p0
        };
        *nsf_i = sum_nsf / sum_p0;
    } else {
        let count_f = usize_to_f64(ng);
        let uw_st: f64 = st_arr[xs_base..xs_base + ng].iter().sum();
        let uw_d0: f64 = d0_arr[xs_base..xs_base + ng].iter().sum();
        let uw_nsf: f64 = prod[xs_base..xs_base + ng].iter().sum();
        *pos_i = flux_floor;
        *sig_r_i = (uw_st - cache.sum_s_unw[i]) / count_f;
        *d_i = uw_d0 / count_f;
        *sig_bz_i = cache.bz2 * *d_i;
        *nsf_i = uw_nsf / count_f;
    }
}

// - types section                                                                    - //

type Collapse2gFluxOut<'a> = (&'a mut f64, &'a mut f64, &'a mut f64, &'a mut f64);
type Collapse2gXsOut<'a> = (
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
);

// - functions section                                                                - //

pub(super) fn collapse_cell_1g_into(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    flux_floor: f64,
    bufs: &mut CellCollapseBuffers,
) {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    if nc * ng < 131_072 {
        for i in 0..nc {
            let xs_base = i * ng;
            let p0_i = &bufs.p0_cell[xs_base..xs_base + ng];
            let p0h_i = if bufs.p0h_cell.is_empty() {
                p0_i
            } else {
                &bufs.p0h_cell[xs_base..xs_base + ng]
            };
            collapse_cell_1g_item(
                cache,
                xs,
                flux_floor,
                i,
                p0_i,
                p0h_i,
                &mut bufs.phi_c_raw[i],
                &mut bufs.phi_c_pos[i],
                &mut bufs.sig_r_coarse[i],
                &mut bufs.sig_bz_coarse[i],
                &mut bufs.d_coarse[i],
                &mut bufs.nu_sig_f[i],
            );
        }
    } else {
        let slabs = rayon::current_num_threads().clamp(2, 8);
        let chunk = nc.div_ceil(slabs).max(64);
        let p0_all = &bufs.p0_cell;
        let p0h_all = &bufs.p0h_cell;
        (
            bufs.phi_c_raw.par_chunks_mut(chunk),
            bufs.phi_c_pos.par_chunks_mut(chunk),
            bufs.sig_r_coarse.par_chunks_mut(chunk),
            bufs.sig_bz_coarse.par_chunks_mut(chunk),
            bufs.d_coarse.par_chunks_mut(chunk),
            bufs.nu_sig_f.par_chunks_mut(chunk),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(blk, (raw_c, pos_c, sr_c, sbz_c, d_c, nsf_c))| {
                let i_start = blk * chunk;
                for loc in 0..raw_c.len() {
                    let i = i_start + loc;
                    let xs_base = i * ng;
                    let p0_i = &p0_all[xs_base..xs_base + ng];
                    let p0h_i = if p0h_all.is_empty() {
                        p0_i
                    } else {
                        &p0h_all[xs_base..xs_base + ng]
                    };
                    collapse_cell_1g_item(
                        cache,
                        xs,
                        flux_floor,
                        i,
                        p0_i,
                        p0h_i,
                        &mut raw_c[loc],
                        &mut pos_c[loc],
                        &mut sr_c[loc],
                        &mut sbz_c[loc],
                        &mut d_c[loc],
                        &mut nsf_c[loc],
                    );
                }
            });
    }
}

pub(super) fn collapse_cell_2g_parallel(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    flux_floor: f64,
    bufs: &mut CellCollapseBuffers,
) {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let (gs0, ge0) = group_map.coarse_bounds[0];
    let (gs1, ge1) = group_map.coarse_bounds[1];
    let slabs = rayon::current_num_threads().clamp(2, 8);
    let chunk = nc.div_ceil(slabs).max(64);
    let p0_all = &bufs.p0_cell;
    let p0h_all = &bufs.p0h_cell;
    let (raw0, raw1) = bufs.phi_c_raw.split_at_mut(nc);
    let (pos0, pos1) = bufs.phi_c_pos.split_at_mut(nc);
    let any_upscat: bool = (
        raw0.par_chunks_mut(chunk),
        raw1.par_chunks_mut(chunk),
        pos0.par_chunks_mut(chunk),
        pos1.par_chunks_mut(chunk),
        bufs.sig_r_coarse.par_chunks_mut(2 * chunk),
        bufs.sig_bz_coarse.par_chunks_mut(2 * chunk),
        bufs.d_coarse.par_chunks_mut(2 * chunk),
        bufs.nu_sig_f.par_chunks_mut(2 * chunk),
        bufs.sig_s_offdiag.par_chunks_mut(4 * chunk),
    )
        .into_par_iter()
        .enumerate()
        .map(|(blk, (r0, r1, p0, p1, sr, sbz, d, nsf, ss))| {
            let i_start = blk * chunk;
            let mut upscat = false;
            for loc in 0..r0.len() {
                let i = i_start + loc;
                let xs_base = i * ng;
                let p0_i = &p0_all[xs_base..xs_base + ng];
                let p0h_i = if p0h_all.is_empty() {
                    p0_i
                } else {
                    &p0h_all[xs_base..xs_base + ng]
                };
                let u = collapse_cell_2g_item(
                    cache,
                    xs,
                    ((gs0, ge0), (gs1, ge1)),
                    flux_floor,
                    i,
                    p0_i,
                    p0h_i,
                    (&mut r0[loc], &mut r1[loc], &mut p0[loc], &mut p1[loc]),
                    (
                        &mut sr[2 * loc..2 * loc + 2],
                        &mut sbz[2 * loc..2 * loc + 2],
                        &mut d[2 * loc..2 * loc + 2],
                        &mut nsf[2 * loc..2 * loc + 2],
                        &mut ss[4 * loc..4 * loc + 4],
                    ),
                );
                upscat |= u;
            }
            upscat
        })
        .reduce(|| false, |a, b| a || b);
    bufs.has_upscatter = any_upscat;
}

/// Dispatches flux transposition and `1G`/`2G`/multi-group cell cross-section condensation.
pub(super) fn collapse_cell_xs_into(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    flux_floor: f64,
    bufs: &mut CellCollapseBuffers,
) {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let gc = group_map.n_coarse;
    bufs.has_upscatter = false;
    bufs.chi.copy_from_slice(&cache.chi_coarse);

    transpose_flux_by_cell_into(
        cache.mode,
        nc,
        ng,
        phi,
        &mut bufs.p0_cell,
        &mut bufs.p0h_cell,
    );

    if gc == 1 {
        collapse_cell_1g_into(cache, xs, flux_floor, bufs);
    } else if gc == 2 && nc * ng >= 131_072 {
        collapse_cell_2g_parallel(cache, xs, group_map, flux_floor, bufs);
    } else {
        for i in 0..nc {
            collapse_cell_mg_item(cache, xs, group_map, flux_floor, i, bufs);
        }
    }
}

/// Collapses one fine cell into 2 coarse groups, returning `true` if nonzero upscatter exists.
#[allow(
    clippy::too_many_arguments,
    reason = "internal per-cell 2G XS collapse kernel for parallel chunks"
)]
fn collapse_cell_2g_item(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    bounds: ((usize, usize), (usize, usize)),
    flux_floor: f64,
    i: usize,
    p0_i: &[f64],
    p0h_i: &[f64],
    flux_out: Collapse2gFluxOut<'_>,
    xs_out: Collapse2gXsOut<'_>,
) -> bool {
    let ng = cache.n_groups;
    let xs_base = xs.state_of_cell(i) * ng;
    let st_arr = xs.state_sig_t();
    let d0_arr = xs.state_d0();
    let prod = cache.production(xs);
    let scat_cell = &cache.scat_col[i * 2 * ng..(i + 1) * 2 * ng];
    let unw_cell = &cache.sum_s_unw[i * 4..(i + 1) * 4];
    let ((gs0, ge0), (gs1, ge1)) = bounds;
    let [c0, c1] = [&scat_cell[..ng], &scat_cell[ng..2 * ng]];
    let (mut s00, mut s01, mut s10, mut s11) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for g in gs0..ge0 {
        let p = p0_i[g];
        s00 += c0[g] * p;
        s10 += c1[g] * p;
    }
    for g in gs1..ge1 {
        let p = p0_i[g];
        s01 += c0[g] * p;
        s11 += c1[g] * p;
    }
    let (raw0, raw1, pos0, pos1) = flux_out;
    let (sr, sbz, d, nsf, ss) = xs_out;
    let mut raws = [0.0_f64; 2];
    for (c, (gs, ge)) in [(gs0, ge0), (gs1, ge1)].into_iter().enumerate() {
        let (mut sp0, mut sst, mut sd0, mut sd0h, mut snsf) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for g in gs..ge {
            let idx = xs_base + g;
            let p0 = p0_i[g];
            sp0 += p0;
            sst += st_arr[idx] * p0;
            sd0 += d0_arr[idx] * p0;
            if cache.bz2 != 0.0 {
                sd0h += d0_arr[idx] * p0h_i[g];
            }
            snsf += prod[idx] * p0;
        }
        raws[c] = sp0;
        let s_self = if c == 0 { s00 } else { s11 };
        if sp0 > flux_floor {
            sr[c] = (sst - s_self) / sp0;
            let dv = sd0 / sp0;
            d[c] = if dv > 0.0 && dv.is_finite() {
                dv
            } else {
                d0_arr[xs_base + gs..xs_base + ge].iter().sum::<f64>()
                    / usize_to_f64(ge - gs)
            };
            sbz[c] = if cache.bz2 == 0.0 {
                0.0
            } else {
                cache.bz2 * sd0h / sp0
            };
            nsf[c] = snsf / sp0;
        } else {
            let cf = usize_to_f64(ge - gs);
            let uw_st: f64 = st_arr[xs_base + gs..xs_base + ge].iter().sum();
            let uw_d0: f64 = d0_arr[xs_base + gs..xs_base + ge].iter().sum();
            let uw_nsf: f64 = prod[xs_base + gs..xs_base + ge].iter().sum();
            sr[c] = (uw_st - unw_cell[c * 2 + c]) / cf;
            d[c] = uw_d0 / cf;
            sbz[c] = cache.bz2 * d[c];
            nsf[c] = uw_nsf / cf;
        }
    }
    *raw0 = raws[0];
    *raw1 = raws[1];
    *pos0 = if raws[0] > flux_floor {
        raws[0]
    } else {
        flux_floor
    };
    *pos1 = if raws[1] > flux_floor {
        raws[1]
    } else {
        flux_floor
    };
    let v01 = if raws[1] > flux_floor {
        s01 / raws[1]
    } else {
        unw_cell[1] / usize_to_f64(ge1 - gs1)
    };
    let v10 = if raws[0] > flux_floor {
        s10 / raws[0]
    } else {
        unw_cell[2] / usize_to_f64(ge0 - gs0)
    };
    ss[1] = v01;
    ss[2] = v10;
    v01 != 0.0
}

/// Generic `G_c`-group flux-weighted cell cross-section collapse (with `flux_floor` guard).
fn collapse_cell_mg_item(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    flux_floor: f64,
    i: usize,
    bufs: &mut CellCollapseBuffers,
) {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let gc = group_map.n_coarse;
    let cell_base = i * ng;
    let xs_base = xs.state_of_cell(i) * ng;
    let st_arr = xs.state_sig_t();
    let d0_arr = xs.state_d0();
    let prod = cache.production(xs);
    let p0_i = &bufs.p0_cell[cell_base..cell_base + ng];
    let p0h_i = if bufs.p0h_cell.is_empty() {
        p0_i
    } else {
        &bufs.p0h_cell[cell_base..cell_base + ng]
    };
    let scat_cell = &cache.scat_col[i * gc * ng..(i + 1) * gc * ng];
    let unw_cell = &cache.sum_s_unw[i * gc * gc..(i + 1) * gc * gc];

    for c_dst in 0..gc {
        let col_dst = &scat_cell[c_dst * ng..(c_dst + 1) * ng];
        for (c_src, &(gs_s, ge_s)) in group_map.coarse_bounds.iter().enumerate() {
            let mut acc = 0.0_f64;
            for g_src in gs_s..ge_s {
                acc += col_dst[g_src] * p0_i[g_src];
            }
            bufs.scat_rates[c_dst * gc + c_src] = acc;
        }
    }

    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        let (mut sum_p0, mut sum_st, mut sum_d0, mut sum_d0h, mut sum_nsf) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for g in gs..ge {
            let idx = xs_base + g;
            let p0 = p0_i[g];
            sum_p0 += p0;
            sum_st += st_arr[idx] * p0;
            sum_d0 += d0_arr[idx] * p0;
            if cache.bz2 != 0.0 {
                sum_d0h += d0_arr[idx] * p0h_i[g];
            }
            sum_nsf += prod[idx] * p0;
        }

        bufs.phi_c_raw[c * nc + i] = sum_p0;
        let out_idx = i * gc + c;
        if sum_p0 > flux_floor {
            bufs.phi_c_pos[c * nc + i] = sum_p0;
            bufs.sig_r_coarse[out_idx] = (sum_st - bufs.scat_rates[c * gc + c]) / sum_p0;
            let d_val = sum_d0 / sum_p0;
            bufs.d_coarse[out_idx] = if d_val > 0.0 && d_val.is_finite() {
                d_val
            } else {
                d0_arr[xs_base + gs..xs_base + ge].iter().sum::<f64>()
                    / usize_to_f64(ge - gs)
            };
            bufs.sig_bz_coarse[out_idx] = if cache.bz2 == 0.0 {
                0.0
            } else {
                cache.bz2 * sum_d0h / sum_p0
            };
            bufs.nu_sig_f[out_idx] = sum_nsf / sum_p0;
        } else {
            let count_f = usize_to_f64(ge - gs);
            let uw_st: f64 = st_arr[xs_base + gs..xs_base + ge].iter().sum();
            let uw_d0: f64 = d0_arr[xs_base + gs..xs_base + ge].iter().sum();
            let uw_nsf: f64 = prod[xs_base + gs..xs_base + ge].iter().sum();
            bufs.phi_c_pos[c * nc + i] = flux_floor;
            bufs.sig_r_coarse[out_idx] = (uw_st - unw_cell[c * gc + c]) / count_f;
            bufs.d_coarse[out_idx] = uw_d0 / count_f;
            bufs.sig_bz_coarse[out_idx] = cache.bz2 * bufs.d_coarse[out_idx];
            bufs.nu_sig_f[out_idx] = uw_nsf / count_f;
        }
    }

    let s_base = i * gc * gc;
    for c_dst in 0..gc {
        for c_src in 0..gc {
            if c_src == c_dst {
                continue;
            }
            let (gs_s, ge_s) = group_map.coarse_bounds[c_src];
            let val = if bufs.phi_c_raw[c_src * nc + i] > flux_floor {
                bufs.scat_rates[c_dst * gc + c_src] / bufs.phi_c_raw[c_src * nc + i]
            } else {
                unw_cell[c_dst * gc + c_src] / usize_to_f64(ge_s - gs_s)
            };
            bufs.sig_s_offdiag[s_base + c_dst * gc + c_src] = val;
            bufs.has_upscatter |= c_src > c_dst && val != 0.0;
        }
    }
}

/// Computes area-integrated coarse-group net current `A * J` across one interior face from
/// external `face_j0` or fine `P1`/`SP3` harmonic transmissibilities.
#[inline]
pub(super) fn compute_interior_aj(
    cache: &CmfdMeshCache,
    bufs: &CellCollapseBuffers,
    int_idx: usize,
    iface: &InteriorFaceSlot,
    gs: usize,
    ge: usize,
    face_j0: Option<&[f64]>,
) -> f64 {
    if let Some(j0) = face_j0 {
        let nf = cache.n_faces;
        let mut sum = 0.0_f64;
        for g in gs..ge {
            sum += iface.area * j0[g * nf + iface.f_idx];
        }
        return sum;
    }
    let ng = cache.n_groups;
    let p0h = if bufs.p0h_cell.is_empty() {
        &bufs.p0_cell
    } else {
        &bufs.p0h_cell
    };
    let p_own = &p0h[iface.owner * ng + gs..iface.owner * ng + ge];
    let p_nei = &p0h[iface.neighbor * ng + gs..iface.neighbor * ng + ge];
    let tau_f = &cache.fine_tau0_fm[int_idx * ng + gs..int_idx * ng + ge];
    let (t4, t_rem) = tau_f.as_chunks::<4>();
    let (o4, o_rem) = p_own.as_chunks::<4>();
    let (n4, n_rem) = p_nei.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ((tc, oc), nc) in t4.iter().zip(o4).zip(n4) {
        s0 += tc[0] * (oc[0] - nc[0]);
        s1 += tc[1] * (oc[1] - nc[1]);
        s2 += tc[2] * (oc[2] - nc[2]);
        s3 += tc[3] * (oc[3] - nc[3]);
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for ((&t, &o), &n) in t_rem.iter().zip(o_rem).zip(n_rem) {
        sum += t * (o - n);
    }
    sum
}

/// Computes area-integrated coarse-group outward boundary current `A * J` from external `face_j0`
/// or fine Marshak `[h00, h02]` surface coefficients.
#[inline]
pub(super) fn compute_boundary_aj(
    cache: &CmfdMeshCache,
    bufs: &CellCollapseBuffers,
    phi: &[f64],
    bface: &BoundaryFaceSlot,
    gs: usize,
    ge: usize,
    face_j0: Option<&[f64]>,
) -> f64 {
    if let Some(j0) = face_j0 {
        let nf = cache.n_faces;
        let mut sum = 0.0_f64;
        for g in gs..ge {
            sum += bface.area * j0[g * nf + bface.f_idx];
        }
        return sum;
    }
    let ng = cache.n_groups;
    let nc = cache.n_cells;
    let b_h = &cache.fine_bnd_h_fm[bface.bnd_idx * ng + gs..bface.bnd_idx * ng + ge];
    let mut sum = 0.0_f64;
    match cache.mode {
        TransportMode::DiffusionP1 => {
            let p_own = &bufs.p0_cell[bface.owner * ng + gs..bface.owner * ng + ge];
            for k in 0..(ge - gs) {
                sum += b_h[k][0] * p_own[k];
            }
        }
        TransportMode::TransportSp3 => {
            let p_own = &bufs.p0h_cell[bface.owner * ng + gs..bface.owner * ng + ge];
            let dof_g = 2 * nc;
            let p2_idx = 2 * bface.owner + 1;
            for (k, g) in (gs..ge).enumerate() {
                sum += b_h[k][0] * p_own[k] + b_h[k][1] * phi[g * dof_g + p2_idx];
            }
        }
    }
    bface.area * sum
}

/// Assembles one coarse group's non-symmetric CSR diffusion+drift matrix (`odCMFD` nonlinear
/// coupling factor `D_hat`) and optional face-diagnostic outputs.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation per-coarse-group CSR matrix and face-coupling assembly helper"
)]
pub(super) fn assemble_coarse_group_within_into(
    cache: &CmfdMeshCache,
    bufs: &CellCollapseBuffers,
    phi: &[f64],
    c: usize,
    gs_ge: (usize, usize),
    gc: usize,
    od_damping: f64,
    face_j0: Option<&[f64]>,
    aj_int: &mut [f64],
    values: &mut [f64],
    mut face_diag_out: Option<(&mut [f64], &mut [f64], &mut [f64])>,
) {
    let nc = cache.n_cells;
    let nf = cache.n_faces;
    let (gs, ge) = gs_ge;
    values.fill(0.0);
    let c_cell_off = c * nc;
    let c_face_off = c * nf;

    for (i, (&vol, &ds)) in cache.cell_volumes.iter().zip(&cache.diag_slots).enumerate() {
        let idx = i * gc + c;
        // `C31`: a negative collapsed removal (the fine scalar flux can still have negative
        // entries early in the iteration) is clamped to zero so the coarse diagonal stays
        // non-negative; NaN propagates. Inactive at convergence.
        let removal = bufs.sig_r_coarse[idx] + bufs.sig_bz_coarse[idx];
        values[ds] += vol * if removal < 0.0 { 0.0 } else { removal };
    }
    let phi_c_slice = &bufs.phi_c_pos[c_cell_off..c_cell_off + nc];
    let phi_max = phi_c_slice.iter().copied().fold(0.0_f64, f64::max);
    let safe_phi_floor = (1.0e-10 * phi_max).max(1.0e-30);

    let par_aj = face_j0.is_none() && cache.interior_faces.len() * (ge - gs) >= 131_072;
    if par_aj {
        let slabs = rayon::current_num_threads().clamp(2, 8);
        let chunk = cache.interior_faces.len().div_ceil(slabs).max(256);
        aj_int
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(blk, aj_c)| {
                let start = blk * chunk;
                for (loc, aj_out) in aj_c.iter_mut().enumerate() {
                    let int_idx = start + loc;
                    *aj_out = compute_interior_aj(
                        cache,
                        bufs,
                        int_idx,
                        &cache.interior_faces[int_idx],
                        gs,
                        ge,
                        None,
                    );
                }
            });
    }

    for (int_idx, iface) in cache.interior_faces.iter().enumerate() {
        let aj = if par_aj {
            aj_int[int_idx]
        } else {
            compute_interior_aj(cache, bufs, int_idx, iface, gs, ge, face_j0)
        };
        let phi_i = bufs.phi_c_pos[c_cell_off + iface.owner];
        let phi_j = bufs.phi_c_pos[c_cell_off + iface.neighbor];
        let d_i = bufs.d_coarse[iface.owner * gc + c];
        let d_j = bufs.d_coarse[iface.neighbor * gc + c];
        let h_f = iface.d_own + iface.d_nei;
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
        let tau_raw = iface.area / (iface.d_own / d_od_i + iface.d_nei / d_od_j);
        let raw_d_hat = (tau_raw * (phi_i - phi_j) - aj) / (phi_i + phi_j);
        // `C31`: beyond `|d_hat| <= tau` switch to the current-consistent upwind pair so the coarse
        // operator stays an M-matrix (the floor-guarded clamp keeps its own band).
        let (tau_c, d_hat) = if phi_i < safe_phi_floor || phi_j < safe_phi_floor {
            (
                tau_raw,
                atome_kernel::nodal::nodal_d_hat_clamp_f64(raw_d_hat, tau_raw, 0.95)
                    .unwrap_or_else(|_| raw_d_hat.clamp(-0.95 * tau_raw, 0.95 * tau_raw)),
            )
        } else {
            consistent_face_coupling_f64(tau_raw, raw_d_hat, aj, phi_i, phi_j)
        };

        if let Some((tau_faces, d_hat_faces, _)) = &mut face_diag_out {
            tau_faces[c_face_off + iface.f_idx] = tau_c;
            d_hat_faces[c_face_off + iface.f_idx] = d_hat;
        }
        values[iface.k_ii] += tau_c - d_hat;
        values[iface.k_jj] += tau_c + d_hat;
        values[iface.k_ij] -= tau_c + d_hat;
        values[iface.k_ji] -= tau_c - d_hat;
    }

    for bface in &cache.boundary_faces {
        let aj = compute_boundary_aj(cache, bufs, phi, bface, gs, ge, face_j0);
        let phi_i = bufs.phi_c_pos[c_cell_off + bface.owner];
        let ah_b = if phi_i < safe_phi_floor {
            let d_i = bufs.d_coarse[bface.owner * gc + c];
            let h_diff =
                bface.area * (d_i / cache.cell_volumes[bface.owner].cbrt().max(1.0));
            (aj / safe_phi_floor).clamp(0.0, 100.0 * h_diff.max(1.0))
        } else {
            aj / phi_i
        };
        // `C31`: an inward net boundary current (inconsistent early iterates) would make the
        // coefficient negative; it is clamped to zero (inactive at convergence, where boundary
        // currents leave the core). NaN propagates.
        let ah_b = if ah_b < 0.0 { 0.0 } else { ah_b };
        if let Some((_, _, h_bnd_faces)) = &mut face_diag_out {
            h_bnd_faces[c_face_off + bface.f_idx] = ah_b / bface.area;
        }
        values[bface.k_ii] += ah_b;
    }
}

pub(super) fn condense_with_cache(
    cache: &CmfdMeshCache,
    phi: &[f64],
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    od_damping: f64,
    flux_floor: f64,
    face_j0: Option<&[f64]>,
) -> Result<CoarseCmfdOperator, NeutronicsError> {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let nf = cache.n_faces;
    let gc = group_map.n_coarse;
    let dof_g = match cache.mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    if phi.len() != ng * dof_g {
        return Err(NeutronicsError::InvalidInput(
            "condense_cmfd_operator flux vector length mismatch".to_string(),
        ));
    }
    if !od_damping.is_finite()
        || od_damping < 0.0
        || !flux_floor.is_finite()
        || flux_floor <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid od_damping or flux_floor in CMFD condensation".to_string(),
        ));
    }
    if let Some(j0) = face_j0
        && j0.len() != ng * nf
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "face_j0 length ({}) != n_groups * n_faces ({})",
            j0.len(),
            ng * nf
        )));
    }

    let mut bufs = CellCollapseBuffers::new(nc, ng, gc, cache.mode);
    collapse_cell_xs_into(cache, xs, phi, group_map, flux_floor, &mut bufs);

    let nc_u32 = usize_to_u32(nc)?;
    let nnz = cache.indices.len();
    let mut within_group = Vec::with_capacity(gc);
    let mut tau_faces = vec![0.0_f64; gc * nf];
    let mut d_hat_faces = vec![0.0_f64; gc * nf];
    let mut h_bnd_faces = vec![0.0_f64; gc * nf];
    let mut aj_int = vec![0.0_f64; cache.interior_faces.len()];

    for (c, &gs_ge) in group_map.coarse_bounds.iter().enumerate() {
        let mut values = vec![0.0_f64; nnz];
        assemble_coarse_group_within_into(
            cache,
            &bufs,
            phi,
            c,
            gs_ge,
            gc,
            od_damping,
            face_j0,
            &mut aj_int,
            &mut values,
            Some((&mut tau_faces, &mut d_hat_faces, &mut h_bnd_faces)),
        );
        within_group.push(CsrMatrixF64 {
            n_rows: nc_u32,
            n_cols: nc_u32,
            indptr: cache.indptr.clone(),
            indices: cache.indices.clone(),
            values,
        });
    }

    Ok(CoarseCmfdOperator {
        n_cells: nc,
        n_coarse: gc,
        cell_volumes: cache.cell_volumes.clone(),
        within_group,
        diag_slots: cache.diag_slots.clone(),
        sig_r_coarse: bufs.sig_r_coarse,
        d_coarse: bufs.d_coarse,
        sig_s_offdiag: bufs.sig_s_offdiag,
        has_upscatter: bufs.has_upscatter,
        nu_sig_f: bufs.nu_sig_f,
        chi: bufs.chi,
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
/// Returns [`NeutronicsError`] if mesh/XS/flux/current dimensions or parameters fail validation.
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
) -> Result<CoarseCmfdOperator, NeutronicsError> {
    if group_map.n_fine != xs.n_groups {
        return Err(NeutronicsError::InvalidInput(format!(
            "CoarseGroupMap n_fine ({}) != xs.n_groups ({})",
            group_map.n_fine, xs.n_groups
        )));
    }
    let cache =
        CmfdMeshCache::build(mesh, xs, mode, group_map, Direction::Forward, None)?;
    condense_with_cache(&cache, phi, xs, group_map, od_damping, flux_floor, face_j0)
}

/// Condenses `mesh`, `xs`, `op`, and fine-group flux `phi` into a [`CoarseCmfdOperator`]
/// (matching `sp3.rs` transmissibilities/Marshak matrices or accepting external `face_j0`).
///
/// # Errors
/// Returns [`NeutronicsError`] if mesh, `xs`, `op`, `phi`, or `face_j0` fail validation.
pub fn condense_cmfd_operator(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    cfg: &CmfdConfig,
    face_j0: Option<&[f64]>,
) -> Result<CoarseCmfdOperator, NeutronicsError> {
    if op.n_cells != xs.n_cells || op.n_groups != xs.n_groups {
        return Err(NeutronicsError::InvalidInput(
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

/// Validates that all four [`EigenTol`] tolerances are finite and strictly positive.
pub(super) fn validate_eigen_tol(tol: &EigenTol) -> Result<(), NeutronicsError> {
    if !tol.k_tol.is_finite()
        || tol.k_tol <= 0.0
        || !tol.flux_tol.is_finite()
        || tol.flux_tol <= 0.0
        || !tol.fiss_tol.is_finite()
        || tol.fiss_tol <= 0.0
        || !tol.inner_floor.is_finite()
        || tol.inner_floor <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid EigenTol (all tolerances must be finite and > 0.0): {tol:?}"
        )));
    }
    Ok(())
}

/// Computes relative eigenpair residual `||M phi - q / k||_2 / ||q||_2` (forward or adjoint).
pub(super) fn fine_eigen_residual_ws(
    op: &MultiGroupOperator,
    dir: Direction,
    keff: f64,
    phi: &[f64],
    q: &[f64],
    scalar_scratch: &mut Vec<f64>,
    m_buf: &mut [f64],
) -> Result<f64, NeutronicsError> {
    dir.apply_m_into(op, phi, scalar_scratch, m_buf)?;
    let f_norm = dot(q, q).sqrt();
    if f_norm <= 1.0e-30 || !f_norm.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "fission source F * Phi vanished".to_string(),
        ));
    }
    let inv_k = 1.0 / keff;
    let res_sq: f64 = m_buf
        .iter()
        .zip(q)
        .map(|(&mi, &qi)| (mi - inv_k * qi).powi(2))
        .sum();
    Ok(res_sq.sqrt() / f_norm)
}

/// Flips `phi` in place so the largest-magnitude physical scalar flux is non-negative.
pub(crate) fn canonicalize_sign_meta(
    n_groups: usize,
    n_cells: usize,
    mode: TransportMode,
    phi: &mut [f64],
) {
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * n_cells,
        TransportMode::DiffusionP1 => n_cells,
    };
    let mut best_abs = 0.0_f64;
    let mut best_val = 1.0_f64;
    for g in 0..n_groups {
        let g_off = g * dof_g;
        for i in 0..n_cells {
            let s = match mode {
                TransportMode::TransportSp3 => {
                    phi[g_off + 2 * i] - 2.0 * phi[g_off + 2 * i + 1]
                }
                TransportMode::DiffusionP1 => phi[g_off + i],
            };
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

pub(super) fn canonicalize_sign(op: &MultiGroupOperator, phi: &mut [f64]) {
    canonicalize_sign_meta(op.n_groups, op.n_cells, op.mode, phi);
}

/// Applies optimally damped multiplicative coarse-to-fine prolongation ratios to `phi`; returns
/// `false` if sign canonicalization fails or more than 25% of coarse values are non-positive.
pub(super) fn prolong_multiplicative(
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
            let ratio = if old_v > cfg.flux_floor && new_v > 0.0 && new_v.is_finite() {
                atome_kernel::nodal::cmfd_prolong_damped_f64(
                    new_v / old_v,
                    omega,
                    cfg.min_prolong_ratio,
                    cfg.max_prolong_ratio,
                )
                .unwrap_or(1.0)
            } else {
                1.0
            };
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
