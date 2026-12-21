// SPDX-License-Identifier: MIT

//! Bilinear forward-adjoint subcell `TDMA` rod-cusping macroscopic cross-section blending.

use std::collections::HashMap;
use std::sync::Arc;

use atome_data::{CsrMatrixF64, FluxVec, MacroXsField, MacroXsState};
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::tdma::solve_tdma_f64;
use atome_kernel::transpose::reverse_group_index;
use atome_mesh::{FaceKind, GeometryEngine};

use super::topo::unit_normal;
use crate::NeutronicsError;

// === Bilinear Flux-Weighted Rod-Cusping Macro-XS Blending ===

/// Extracts physical scalar flux `phi_0` in `[g * nc + cell]` layout from either a `P1`
/// (`nc * ng`) or `SP3` (`2 * nc * ng`) [`FluxVec`].
pub(super) fn extract_scalar_flux(
    flux: &FluxVec,
    nc: usize,
    ng: usize,
) -> Result<Vec<f64>, NeutronicsError> {
    if flux.0.len() == nc * ng {
        Ok(flux.0.clone())
    } else if flux.0.len() == 2 * nc * ng {
        let mut out = Vec::with_capacity(nc * ng);
        for g in 0..ng {
            let g_off = g * 2 * nc;
            for i in 0..nc {
                out.push(flux.0[g_off + 2 * i] - 2.0 * flux.0[g_off + 2 * i + 1]);
            }
        }
        Ok(out)
    } else {
        Err(NeutronicsError::InvalidInput(format!(
            "reference flux length {} mismatches nc*ng ({}) or 2*nc*ng ({})",
            flux.0.len(),
            nc * ng,
            2 * nc * ng
        )))
    }
}

/// Returns `(dz_cm, bottom_cell, top_cell)` for `cell` from axial faces (`|n_z| > 0.9`),
/// defaulting `dz` to `10.0 cm` when `mesh` is `None` or lacks axial faces.
pub(super) fn find_axial_neighbors_and_dz(
    mesh: Option<&dyn GeometryEngine>,
    cell: usize,
) -> (f64, Option<usize>, Option<usize>) {
    let Some(m) = mesh else {
        return (10.0_f64, None, None);
    };
    let centroids = m.cell_centroids();
    let cz = centroids[cell][2];
    let mut bot = None;
    let mut top = None;
    let mut d_sum = 0.0_f64;
    let mut d_cnt = 0_usize;
    for f in m.faces() {
        if f.area_cm2 == 0.0 {
            continue;
        }
        let involves_cell = f.owner == cell
            || matches!(f.kind, FaceKind::Interior { neighbor, .. } if neighbor == cell);
        if !involves_cell {
            continue;
        }
        let n = unit_normal(centroids[cell], f.center_cm);
        if n[2].abs() <= 0.9 {
            continue;
        }
        let d_self = if f.owner == cell {
            f.d_owner_cm
        } else if let FaceKind::Interior { d_neighbor_cm, .. } = f.kind {
            d_neighbor_cm
        } else {
            continue;
        };
        d_sum += d_self;
        d_cnt += 1;
        if let FaceKind::Interior { neighbor, .. } = f.kind {
            let other = if f.owner == cell { neighbor } else { f.owner };
            if centroids[other][2] < cz {
                bot = Some(other);
            } else {
                top = Some(other);
            }
        }
    }
    let dz = if d_cnt > 0 {
        2.0 * d_sum / usize_to_f64(d_cnt)
    } else {
        10.0
    };
    (dz, bot, top)
}

// - structures section                                                               - //

/// Preallocated tridiagonal matrix and Thomas-algorithm scratch buffers for 1D subcell solves.
pub(super) struct SubcellTdmaWork {
    pub(super) a: Vec<f64>,
    pub(super) b: Vec<f64>,
    pub(super) c: Vec<f64>,
    pub(super) d: Vec<f64>,
    pub(super) x: Vec<f64>,
    pub(super) cp: Vec<f64>,
    pub(super) dp: Vec<f64>,
}

impl SubcellTdmaWork {
    // constructors
    /// Allocates zero-initialized tridiagonal buffers of length `n_sub`.
    pub(super) fn new(n_sub: usize) -> Self {
        Self {
            a: vec![0.0_f64; n_sub],
            b: vec![0.0_f64; n_sub],
            c: vec![0.0_f64; n_sub],
            d: vec![0.0_f64; n_sub],
            x: vec![0.0_f64; n_sub],
            cp: vec![0.0_f64; n_sub],
            dp: vec![0.0_f64; n_sub],
        }
    }
}

// - functions section                                                                - //

/// Populates the `2 * n_half`-subcell harmonic-averaged 1D axial diffusion stencil across
/// unrodded (lower) and rodded (upper) halves, returning boundary conductances `(tau_l, tau_r)`.
#[allow(
    clippy::too_many_arguments,
    reason = "fills 16-subcell tridiagonal stencil for forward and adjoint 1D TDMA rod-tip solves"
)]
pub(super) fn fill_subcell_tridiag_stencil(
    du: f64,
    dr: f64,
    sru: f64,
    srr: f64,
    hz_u: f64,
    hz_r: f64,
    n_half: usize,
    w: &mut SubcellTdmaWork,
) -> (f64, f64) {
    let n_sub = 2 * n_half;
    let mut tau_l_bnd = 0.0_f64;
    let mut tau_r_bnd = 0.0_f64;
    for k in 0..n_sub {
        let is_r = k >= n_half;
        let hk = if is_r { hz_r } else { hz_u };
        let dk = if is_r { dr } else { du };
        let srk = if is_r { srr } else { sru };
        let tau_l = if k == 0 {
            tau_l_bnd = 2.0 * du / hz_u;
            tau_l_bnd
        } else {
            let d_prev = if k > n_half { dr } else { du };
            let h_prev = if k > n_half { hz_r } else { hz_u };
            1.0 / (0.5 * h_prev / d_prev + 0.5 * hk / dk)
        };
        let tau_r = if k + 1 == n_sub {
            tau_r_bnd = 2.0 * dr / hz_r;
            tau_r_bnd
        } else {
            let d_next = if k + 1 >= n_half { dr } else { du };
            let h_next = if k + 1 >= n_half { hz_r } else { hz_u };
            1.0 / (0.5 * hk / dk + 0.5 * h_next / d_next)
        };
        w.a[k] = if k == 0 { 0.0 } else { -tau_l };
        w.c[k] = if k + 1 == n_sub { 0.0 } else { -tau_r };
        w.b[k] = srk * hk + tau_l + tau_r;
    }
    (tau_l_bnd, tau_r_bnd)
}

/// Solves the 1D forward down-scatter multi-group problem across the `2 * n_half` axial subcells
/// of a partially rodded node using Dirichlet boundary fluxes from axial neighbors.
#[allow(
    clippy::too_many_arguments,
    reason = "1D forward 16-subcell TDMA sweep for partially rodded tip cell"
)]
pub(super) fn subcell_forward_sweep(
    xs_u: &MacroXsField,
    xs_r: &MacroXsField,
    cell: usize,
    hz_u: f64,
    hz_r: f64,
    n_half: usize,
    bot_top: (Option<usize>, Option<usize>),
    phi_fwd: &[f64],
    nc: usize,
    w: &mut SubcellTdmaWork,
) -> Result<Vec<f64>, NeutronicsError> {
    let n_sub = 2 * n_half;
    let ng = xs_u.n_groups;
    let (bot_cell, top_cell) = bot_top;
    let s0_u = xs_u.sig_s0_cell(cell);
    let s0_r = xs_r.sig_s0_cell(cell);
    let st_u = xs_u.cell_sig_t(cell);
    let st_r = xs_r.cell_sig_t(cell);
    let d0_u = xs_u.cell_d0(cell);
    let d0_r = xs_r.cell_d0(cell);
    let chi_u = xs_u.cell_chi(cell);
    let chi_r = xs_r.cell_chi(cell);
    let nsf_u = xs_u.cell_nu_sig_f(cell);
    let nsf_r = xs_r.cell_nu_sig_f(cell);
    let mut fwd_sub = vec![0.0_f64; ng * n_sub];

    for g in 0..ng {
        let sru = (st_u[g] - s0_u.diag_entry(g)).max(0.0);
        let srr = (st_r[g] - s0_r.diag_entry(g)).max(0.0);
        let (tl_bnd, tr_bnd) = fill_subcell_tridiag_stencil(
            d0_u[g], d0_r[g], sru, srr, hz_u, hz_r, n_half, w,
        );
        let phi_ref = phi_fwd[g * nc + cell].abs().max(1.0e-30);
        let phi_bot =
            bot_cell.map_or(phi_ref, |bc| phi_fwd[g * nc + bc].abs().max(1.0e-30));
        let phi_top =
            top_cell.map_or(phi_ref, |tc| phi_fwd[g * nc + tc].abs().max(1.0e-30));
        let (rs_u, re_u) = csr_row_range(&s0_u.indptr, g);
        let (rs_r, re_r) = csr_row_range(&s0_r.indptr, g);

        for k in 0..n_sub {
            let is_r = k >= n_half;
            let hk = if is_r { hz_r } else { hz_u };
            let (rs, re, s0) = if is_r {
                (rs_r, re_r, s0_r)
            } else {
                (rs_u, re_u, s0_u)
            };
            let mut src = 0.0_f64;
            for p in rs..re {
                let sg = u32_to_usize(s0.indices[p]);
                if sg < g {
                    src += s0.values[p] * fwd_sub[sg * n_sub + k];
                }
            }
            let chi_g = if is_r { chi_r[g] } else { chi_u[g] };
            if chi_g != 0.0 {
                let nsf_s = if is_r { nsf_r } else { nsf_u };
                let fiss: f64 = (0..ng)
                    .map(|gs| nsf_s[gs] * phi_fwd[gs * nc + cell].abs())
                    .sum();
                src += chi_g * fiss;
            }
            w.d[k] = src * hk
                + if k == 0 { tl_bnd * phi_bot } else { 0.0 }
                + if k + 1 == n_sub {
                    tr_bnd * phi_top
                } else {
                    0.0
                };
        }
        solve_tdma_f64(&w.a, &w.b, &w.c, &w.d, &mut w.x, &mut w.cp, &mut w.dp)?;
        fwd_sub[g * n_sub..(g + 1) * n_sub].copy_from_slice(&w.x);
    }
    Ok(fwd_sub)
}

/// Solves the 1D reverse-group adjoint problem across the `2 * n_half` axial subcells of a
/// partially rodded node using Dirichlet adjoint boundary values from axial neighbors.
#[allow(
    clippy::too_many_arguments,
    reason = "1D adjoint 16-subcell TDMA sweep for partially rodded tip cell"
)]
pub(super) fn subcell_adjoint_sweep(
    xs_u: &MacroXsField,
    xs_r: &MacroXsField,
    cell: usize,
    hz_u: f64,
    hz_r: f64,
    n_half: usize,
    bot_top: (Option<usize>, Option<usize>),
    phi_adj: &[f64],
    nc: usize,
    w: &mut SubcellTdmaWork,
) -> Result<Vec<f64>, NeutronicsError> {
    let n_sub = 2 * n_half;
    let ng = xs_u.n_groups;
    let (bot_cell, top_cell) = bot_top;
    let s0_u = xs_u.sig_s0_cell(cell);
    let s0_r = xs_r.sig_s0_cell(cell);
    let st_u = xs_u.cell_sig_t(cell);
    let st_r = xs_r.cell_sig_t(cell);
    let d0_u = xs_u.cell_d0(cell);
    let d0_r = xs_r.cell_d0(cell);
    let chi_u = xs_u.cell_chi(cell);
    let chi_r = xs_r.cell_chi(cell);
    let nsf_u = xs_u.cell_nu_sig_f(cell);
    let nsf_r = xs_r.cell_nu_sig_f(cell);
    let mut adj_sub = vec![0.0_f64; ng * n_sub];

    for step in 0..ng {
        let g = reverse_group_index(ng, step);
        let sru = (st_u[g] - s0_u.diag_entry(g)).max(0.0);
        let srr = (st_r[g] - s0_r.diag_entry(g)).max(0.0);
        let (tl_bnd, tr_bnd) = fill_subcell_tridiag_stencil(
            d0_u[g], d0_r[g], sru, srr, hz_u, hz_r, n_half, w,
        );
        let adj_ref = phi_adj[g * nc + cell].abs().max(1.0e-30);
        let adj_bot =
            bot_cell.map_or(adj_ref, |bc| phi_adj[g * nc + bc].abs().max(1.0e-30));
        let adj_top =
            top_cell.map_or(adj_ref, |tc| phi_adj[g * nc + tc].abs().max(1.0e-30));

        for k in 0..n_sub {
            let is_r = k >= n_half;
            let hk = if is_r { hz_r } else { hz_u };
            let s0 = if is_r { s0_r } else { s0_u };
            let mut src = 0.0_f64;
            for gd in (g + 1)..ng {
                let (rs, re) = csr_row_range(&s0.indptr, gd);
                for p in rs..re {
                    if u32_to_usize(s0.indices[p]) == g {
                        src += s0.values[p] * adj_sub[gd * n_sub + k];
                    }
                }
            }
            let nsf_g = if is_r { nsf_r[g] } else { nsf_u[g] };
            if nsf_g != 0.0 {
                let chi_s = if is_r { chi_r } else { chi_u };
                let adj_f: f64 = (0..ng)
                    .map(|gd| chi_s[gd] * phi_adj[gd * nc + cell].abs())
                    .sum();
                src += nsf_g * adj_f;
            }
            w.d[k] = src * hk
                + if k == 0 { tl_bnd * adj_bot } else { 0.0 }
                + if k + 1 == n_sub {
                    tr_bnd * adj_top
                } else {
                    0.0
                };
        }
        solve_tdma_f64(&w.a, &w.b, &w.c, &w.d, &mut w.x, &mut w.cp, &mut w.dp)?;
        adj_sub[g * n_sub..(g + 1) * n_sub].copy_from_slice(&w.x);
    }
    Ok(adj_sub)
}

/// Computes per-group diagonal (`w_diag`) and group-pair scattering (`w_scat`) bilinear blending
/// weights in `[0, 1]` via a 16-subcell (`N_HALF = 8`) 1D forward/adjoint `TDMA` solve.
#[allow(
    clippy::too_many_arguments,
    reason = "1D adaptive 16-subcell forward-adjoint TDMA solve inside a partially rodded node"
)]
pub(super) fn subcell_bilinear_weights(
    xs_u: &MacroXsField,
    xs_r: &MacroXsField,
    cell: usize,
    eta: f64,
    dz: f64,
    bot_top: (Option<usize>, Option<usize>),
    phi_fwd: &[f64],
    phi_adj: &[f64],
    nc: usize,
) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
    const N_HALF: usize = 8;
    let hz_u = ((1.0 - eta) * dz) / usize_to_f64(N_HALF);
    let hz_r = (eta * dz) / usize_to_f64(N_HALF);
    let mut w = SubcellTdmaWork::new(2 * N_HALF);
    let fwd_sub = subcell_forward_sweep(
        xs_u, xs_r, cell, hz_u, hz_r, N_HALF, bot_top, phi_fwd, nc, &mut w,
    )?;
    let adj_sub = subcell_adjoint_sweep(
        xs_u, xs_r, cell, hz_u, hz_r, N_HALF, bot_top, phi_adj, nc, &mut w,
    )?;
    Ok(integrate_subcell_bilinear_weights(
        xs_u.n_groups,
        N_HALF,
        hz_u,
        hz_r,
        eta,
        &fwd_sub,
        &adj_sub,
    ))
}

/// Integrates `|phi_fwd(g_src) * phi_adj(g_dst)| * dz_k` over rodded vs total subcells to form
/// `(w_diag[g], w_scat[g_dst * ng + g_src])`, falling back to volume fraction `eta` if degenerate.
pub(super) fn integrate_subcell_bilinear_weights(
    ng: usize,
    n_half: usize,
    hz_u: f64,
    hz_r: f64,
    eta: f64,
    fwd_sub: &[f64],
    adj_sub: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_sub = 2 * n_half;
    let mut w_diag = vec![eta; ng];
    let mut w_scat = vec![eta; ng * ng];
    for g_dst in 0..ng {
        for g_src in 0..ng {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for k in 0..n_sub {
                let is_r = k >= n_half;
                let hk = if is_r { hz_r } else { hz_u };
                let term = hk
                    * fwd_sub[g_src * n_sub + k].abs()
                    * adj_sub[g_dst * n_sub + k].abs();
                den += term;
                if is_r {
                    num += term;
                }
            }
            let w = if den > 1.0e-30 {
                (num / den).clamp(0.0, 1.0)
            } else {
                eta
            };
            w_scat[g_dst * ng + g_src] = w;
            if g_dst == g_src {
                w_diag[g_dst] = w;
            }
        }
    }
    (w_diag, w_scat)
}

/// Merges unrodded and rodded isotropic scattering CSR matrices for one cell using per-entry
/// weights `w_scat[dst * ng + src]`, keeping diagonal and nonzero off-diagonal entries sorted.
pub(super) fn blend_scatter_csr(
    s_u: &CsrMatrixF64,
    s_r: &CsrMatrixF64,
    ng: usize,
    w_scat: &[f64],
) -> Result<CsrMatrixF64, NeutronicsError> {
    let mut row_map: HashMap<usize, f64> = HashMap::new();
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);

    for dst in 0..ng {
        row_map.clear();
        let (rsu, reu) = csr_row_range(&s_u.indptr, dst);
        for p in rsu..reu {
            let src = u32_to_usize(s_u.indices[p]);
            let w = w_scat[dst * ng + src];
            *row_map.entry(src).or_insert(0.0) += (1.0 - w) * s_u.values[p];
        }
        let (rsr, rer) = csr_row_range(&s_r.indptr, dst);
        for p in rsr..rer {
            let src = u32_to_usize(s_r.indices[p]);
            let w = w_scat[dst * ng + src];
            *row_map.entry(src).or_insert(0.0) += w * s_r.values[p];
        }
        let mut cols: Vec<usize> = row_map.keys().copied().collect();
        cols.sort_unstable();
        for c in cols {
            let val = row_map.get(&c).copied().unwrap_or(0.0);
            if val != 0.0 || c == dst {
                indices.push(usize_to_u32(c)?);
                values.push(val);
            }
        }
        indptr.push(usize_to_u32(indices.len())?);
    }
    let ng_u32 = usize_to_u32(ng)?;
    Ok(CsrMatrixF64 {
        n_rows: ng_u32,
        n_cols: ng_u32,
        indptr,
        indices,
        values,
    })
}

/// Blends unrodded (`xs_unrodded`) and rodded (`xs_rodded`) macroscopic cross sections across
/// partially rodded tip cells (`0 < rodded_frac[i] < 1`) using bilinear forward-adjoint flux
/// weighting (`ATOME-SPEC-01` Sec. 3, or volume weighting when `ref_flux` is `None`), eliminating
/// control-rod cusping across arbitrary fractional insertions.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if field dimensions mismatch, `rodded_frac` contains
/// out-of-range (`< 0` or `> 1`) / non-finite fractions, or `ref_flux` dimensions mismatch.
#[expect(
    clippy::float_cmp,
    reason = "exact endpoints eta == 0.0 and eta == 1.0 select unrodded/rodded XS without blending"
)]
pub fn blend_partial_rod_macro_xs(
    xs_unrodded: &MacroXsField,
    xs_rodded: &MacroXsField,
    rodded_frac: &[f64],
    ref_flux: Option<(&FluxVec, &FluxVec)>,
    mesh: Option<&dyn GeometryEngine>,
) -> Result<MacroXsField, NeutronicsError> {
    let nc = xs_unrodded.n_cells;
    let ng = xs_unrodded.n_groups;
    let idel = xs_unrodded.delayed_groups;
    if xs_rodded.n_cells != nc
        || xs_rodded.n_groups != ng
        || xs_rodded.delayed_groups != idel
        || rodded_frac.len() != nc
    {
        return Err(NeutronicsError::InvalidInput(
            "blend_partial_rod_macro_xs dimension mismatch".to_string(),
        ));
    }
    if rodded_frac
        .iter()
        .any(|&eta| !eta.is_finite() || eta < 0.0 || eta > 1.0)
    {
        return Err(NeutronicsError::InvalidInput(
            "rodded_frac values must be finite and in [0.0, 1.0]".to_string(),
        ));
    }
    if let Some(m) = mesh
        && m.num_cells() != nc
    {
        return Err(NeutronicsError::InvalidInput(
            "mesh cell count mismatch in blend_partial_rod_macro_xs".to_string(),
        ));
    }

    let scalar_refs = match ref_flux {
        Some((pf, pa)) => Some((
            extract_scalar_flux(pf, nc, ng)?,
            extract_scalar_flux(pa, nc, ng)?,
        )),
        None => None,
    };

    // Preserve state-indexed compression: keep unrodded states, deduplicate fully rodded
    // states, and append only the distinct blended partial-rod states.
    let (mut out_c2s, mut out_arrays) = xs_unrodded.clone().into_arrays();
    let mut rodded_map: HashMap<u32, u32> = HashMap::new();
    let mut linear_blend_map: HashMap<(u32, u32, u64), u32> = HashMap::new();

    for (cell, &eta) in rodded_frac.iter().enumerate() {
        if eta == 0.0 {
            continue;
        }
        let s_r_u32 = xs_rodded.cell_to_state()[cell];
        if eta == 1.0 {
            let mapped = if let Some(&id) = rodded_map.get(&s_r_u32) {
                id
            } else {
                let id = usize_to_u32(out_arrays.sig_s0.len())?;
                append_state_to_arrays(
                    &mut out_arrays,
                    &xs_rodded.extract_state(u32_to_usize(s_r_u32)),
                );
                rodded_map.insert(s_r_u32, id);
                id
            };
            out_c2s[cell] = mapped;
            continue;
        }

        let s_u_u32 = xs_unrodded.cell_to_state()[cell];
        if scalar_refs.is_none()
            && let Some(&id) = linear_blend_map.get(&(s_u_u32, s_r_u32, eta.to_bits()))
        {
            out_c2s[cell] = id;
            continue;
        }

        let (w_diag, w_scat) = if let Some((ref pf, ref pa)) = scalar_refs {
            let (dz, bot, top) = find_axial_neighbors_and_dz(mesh, cell);
            subcell_bilinear_weights(
                xs_unrodded,
                xs_rodded,
                cell,
                eta,
                dz,
                (bot, top),
                pf,
                pa,
                nc,
            )?
        } else {
            (vec![eta; ng], vec![eta; ng * ng])
        };

        let st = blend_cell_macro_state(
            xs_unrodded,
            xs_rodded,
            cell,
            &w_diag,
            &w_scat,
            ng,
            idel,
        )?;
        let id = usize_to_u32(out_arrays.sig_s0.len())?;
        append_state_to_arrays(&mut out_arrays, &st);
        if scalar_refs.is_none() {
            linear_blend_map.insert((s_u_u32, s_r_u32, eta.to_bits()), id);
        }
        out_c2s[cell] = id;
    }

    MacroXsField::from_state_arrays(out_c2s, ng, idel, out_arrays)
        .map_err(NeutronicsError::Data)
}

/// Appends one [`MacroXsState`] into flat state-indexed [`atome_data::MacroXsArrays`].
pub(super) fn append_state_to_arrays(
    dst: &mut atome_data::MacroXsArrays,
    st: &MacroXsState,
) {
    dst.sig_t.extend_from_slice(&st.sig_t);
    dst.sig_tr.extend_from_slice(&st.sig_tr);
    dst.sig_t2.extend_from_slice(&st.sig_t2);
    dst.d0.extend_from_slice(&st.d0);
    dst.d2.extend_from_slice(&st.d2);
    dst.sig_a.extend_from_slice(&st.sig_a);
    dst.nu_sig_f.extend_from_slice(&st.nu_sig_f);
    dst.kappa_prompt_sig_f
        .extend_from_slice(&st.kappa_prompt_sig_f);
    dst.kappa_decay_sig_f
        .extend_from_slice(&st.kappa_decay_sig_f);
    dst.chi.extend_from_slice(&st.chi);
    dst.chi_p.extend_from_slice(&st.chi_p);
    dst.chi_d.extend_from_slice(&st.chi_d);
    dst.beta_i.extend_from_slice(&st.beta_i);
    dst.inv_vel.extend_from_slice(&st.inv_vel);
    dst.sig_s0.push(Arc::clone(&st.sig_s0));
}

/// Computes the weighted blend of `xs_unrodded` and `xs_rodded` at `cell` into a [`MacroXsState`].
pub(super) fn blend_cell_macro_state(
    xs_u: &MacroXsField,
    xs_r: &MacroXsField,
    cell: usize,
    w_diag: &[f64],
    w_scat: &[f64],
    ng: usize,
    idel: usize,
) -> Result<MacroXsState, NeutronicsError> {
    let mut st = MacroXsState::zeros(ng, idel);
    for (g, &w) in w_diag.iter().enumerate() {
        let u = 1.0 - w;
        st.sig_t[g] = u * xs_u.sig_t(cell, g) + w * xs_r.sig_t(cell, g);
        st.sig_tr[g] = u * xs_u.sig_tr(cell, g) + w * xs_r.sig_tr(cell, g);
        st.sig_t2[g] = u * xs_u.sig_t2(cell, g) + w * xs_r.sig_t2(cell, g);
        st.d0[g] = u * xs_u.d0(cell, g) + w * xs_r.d0(cell, g);
        st.d2[g] = u * xs_u.d2(cell, g) + w * xs_r.d2(cell, g);
        st.sig_a[g] = u * xs_u.sig_a(cell, g) + w * xs_r.sig_a(cell, g);
        st.nu_sig_f[g] = u * xs_u.nu_sig_f(cell, g) + w * xs_r.nu_sig_f(cell, g);
        st.kappa_prompt_sig_f[g] =
            u * xs_u.kappa_prompt_sig_f(cell, g) + w * xs_r.kappa_prompt_sig_f(cell, g);
        st.kappa_decay_sig_f[g] =
            u * xs_u.kappa_decay_sig_f(cell, g) + w * xs_r.kappa_decay_sig_f(cell, g);
        st.chi[g] = u * xs_u.chi(cell, g) + w * xs_r.chi(cell, g);
        st.chi_p[g] = u * xs_u.chi_p(cell, g) + w * xs_r.chi_p(cell, g);
        st.inv_vel[g] = u * xs_u.inv_vel(cell, g) + w * xs_r.inv_vel(cell, g);
    }
    let w_mean: f64 = w_diag.iter().sum::<f64>() / usize_to_f64(ng);
    let u_mean = 1.0 - w_mean;
    for d in 0..idel {
        st.beta_i[d] = u_mean * xs_u.beta_i(cell, d) + w_mean * xs_r.beta_i(cell, d);
        for (g, &w) in w_diag.iter().enumerate() {
            st.chi_d[d * ng + g] =
                (1.0 - w) * xs_u.chi_d(cell, d, g) + w * xs_r.chi_d(cell, d, g);
        }
    }
    st.sig_s0 = Arc::new(blend_scatter_csr(
        xs_u.sig_s0_cell(cell),
        xs_r.sig_s0_cell(cell),
        ng,
        w_scat,
    )?);
    Ok(st)
}
