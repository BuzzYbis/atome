// SPDX-License-Identifier: MIT

//! Insight 2: Adjoint-/fission-importance-weighted `ATG-TT` compression analysis for 3D
//! `DGFEM-P1` `S_N` `P_3` angular flux tensors `psi[cell_2d, z, angle, g]`.

use atome_data::MacroXsField;
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{GeometryEngine, HexZMesh};

use crate::NeutronicsError;
use crate::atg::layout::{ANTI_BLOAT_RATIO_CAP, AtgLayoutOptimizer, TtTensor};
use crate::atg::linalg::rel_l2_err;
use crate::sn::{DiscreteAngle, SnEigenSolution};

// - constants section                                                                - //

/// Reference full-core `Tri(1) x 40L` cell count (`919 * 6 * 40`).
pub const FULL_CORE_CELLS: usize = 220_560;
/// Reference full-core `S_N` quadrature angle count (`ChebyshevLegendre` `4 x 24` -> `96`).
pub const FULL_CORE_ANGLES: usize = 96;
/// Reference `ECCO-33` energy group count.
pub const FULL_CORE_GROUPS: usize = 33;
/// Bytes per `GiB`.
const GIB_F64: f64 = 1_073_741_824.0;

// - structures section                                                               - //

/// One `(tolerance, weighted)` row of an `S_N` `P_3` `ATG-TT` compression benchmark.
#[derive(Clone, Debug)]
pub struct SnAtgCompressionRow {
    /// Requested relative Frobenius error tolerance.
    pub rel_eps: f64,
    /// `false` for unweighted `L2` TT-SVD; `true` for fission-importance-weighted TT-SVD.
    pub weighted: bool,
    /// `true` iff realized TT storage satisfies [`ANTI_BLOAT_RATIO_CAP`].
    pub accepted: bool,
    /// Mode permutation chosen by [`AtgLayoutOptimizer`] (`0=c2d, 1=z, 2=angle, 3=g`).
    pub best_perm: Vec<usize>,
    /// Interior TT bond ranks.
    pub ranks: Vec<usize>,
    /// Uncompressed angular flux element count.
    pub dense_params: usize,
    /// Compressed TT parameter count.
    pub compressed_params: usize,
    /// Storage ratio `dense_params / compressed_params`.
    pub compression_ratio: f64,
    /// Eckart-Young Frobenius tail bound.
    pub eckart_young_bound: f64,
    /// Relative `L2` reconstruction error on the quadrature-integrated scalar flux `phi0`.
    pub phi0_rel_l2_err: f64,
    /// Induced reactivity perturbation `|dk_eff|` `[pcm]` relative to full-rank `S_N`.
    pub delta_keff_pcm: f64,
    /// Projected dense cell-average VRAM `[GiB]` at `220,560 x 96 x 33` `f64`.
    pub proj_220k_96ang_33g_dense_gib: f64,
    /// Projected TT VRAM `[GiB]` at `220,560 x 96 x 33` scaling by realized ratio.
    pub proj_220k_96ang_33g_tt_gib: f64,
}

/// Certified manifest describing a compressed or dense-fallback `S_N` angular flux.
#[derive(Clone, Debug)]
pub struct SnAtgManifest {
    /// Original tensor shape `[n2d, nz, n_angles, n_groups]`.
    pub dims: [usize; 4],
    /// Mode permutation chosen by [`AtgLayoutOptimizer`] (`0=c2d, 1=z, 2=angle, 3=g`).
    pub best_perm: Vec<usize>,
    /// Interior TT bond ranks (empty on dense fallback).
    pub ranks: Vec<usize>,
    /// Requested relative Frobenius tolerance.
    pub rel_eps: f64,
    /// `true` iff fission-importance weighting was applied during TT-SVD.
    pub weighted: bool,
    /// `true` iff realized TT storage satisfied [`ANTI_BLOAT_RATIO_CAP`].
    pub accepted: bool,
    /// Uncompressed angular flux element count.
    pub dense_params: usize,
    /// Stored element count (`<= dense_params`).
    pub compressed_params: usize,
    /// Storage ratio `dense_params / compressed_params`.
    pub compression_ratio: f64,
    /// Eckart-Young Frobenius tail bound.
    pub eckart_young_bound: f64,
    /// Relative `L2` error on quadrature-integrated scalar flux `phi0`.
    pub phi0_rel_l2_err: f64,
    /// Induced reactivity perturbation `|dk_eff|` `[pcm]` relative to full-rank `S_N`.
    pub delta_keff_pcm: f64,
    /// Projected dense VRAM `[GiB]` at `220,560 x 96 x 33` `f64`.
    pub proj_220k_96ang_33g_dense_gib: f64,
    /// Projected TT VRAM `[GiB]` at `220,560 x 96 x 33` `f64`.
    pub proj_220k_96ang_33g_tt_gib: f64,
}

/// Production `ATG-TT` compressed `S_N` angular flux with automatic `0.85x` anti-bloat
/// fallback to lossless dense storage.
#[derive(Clone, Debug)]
pub enum SnCompressedAngularFlux {
    /// Accepted TT representation satisfying [`ANTI_BLOAT_RATIO_CAP`].
    Tt {
        /// Compressed TT cores in `best_perm` mode order.
        tensor: TtTensor,
        /// Certified compression and reactivity audit metadata.
        manifest: SnAtgManifest,
    },
    /// Lossless dense fallback `[cell * n_angles * ng + ang * ng + g]`.
    DenseFallback {
        /// Exact dense angular flux values.
        psi: Vec<f64>,
        /// Manifest documenting why TT was rejected.
        manifest: SnAtgManifest,
    },
}

impl SnCompressedAngularFlux {
    // functions
    /// Borrows the certified manifest regardless of TT vs. dense-fallback selection.
    #[must_use]
    pub const fn manifest(&self) -> &SnAtgManifest {
        match self {
            Self::Tt { manifest, .. } | Self::DenseFallback { manifest, .. } => manifest,
        }
    }

    /// Reconstructs the dense angular flux in solver layout
    /// `[cell * n_angles * n_groups + ang * n_groups + g]`.
    #[must_use]
    pub fn reconstruct_psi(&self) -> Vec<f64> {
        match self {
            Self::DenseFallback { psi, .. } => psi.clone(),
            Self::Tt { tensor, manifest } => {
                let [n2d, nz, n_ang, ng] = manifest.dims;
                let rec = tensor.reconstruct();
                let mut out = vec![0.0_f64; rec.len()];
                for iz in 0..nz {
                    for c2d in 0..n2d {
                        let cell = iz * n2d + c2d;
                        for m in 0..n_ang {
                            for g in 0..ng {
                                let src = ((c2d * nz + iz) * n_ang + m) * ng + g;
                                let dst = (cell * n_ang + m) * ng + g;
                                out[dst] = rec[src];
                            }
                        }
                    }
                }
                out
            }
        }
    }

    /// Reconstructs quadrature-integrated scalar flux `phi0[cell * n_groups + g]`.
    #[must_use]
    pub fn reconstruct_phi0(&self, angles: &[DiscreteAngle]) -> Vec<f64> {
        let [n2d, nz, n_ang, ng] = self.manifest().dims;
        let n_cells = n2d * nz;
        let psi = self.reconstruct_psi();
        let mut phi0 = vec![0.0_f64; n_cells * ng];
        for cell in 0..n_cells {
            for (m, ang) in angles.iter().take(n_ang).enumerate() {
                for g in 0..ng {
                    phi0[cell * ng + g] += ang.weight * psi[(cell * n_ang + m) * ng + g];
                }
            }
        }
        phi0
    }
}

// - functions section                                                                - //

/// Compresses a converged 3D `S_N` angular flux tensor into certified [`SnCompressedAngularFlux`],
/// applying the hard `0.85x` anti-bloat gate with automatic fallback to lossless dense storage.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on shape mismatches or invalid tolerances.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "reorders angular flux, applies optional importance weighting, verifies phi0/keff impact, and enforces anti-bloat fallback"
)]
pub fn compress_sn_angular_flux_atg(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    sol: &SnEigenSolution,
    psi_cell_ang_g: &[f64],
    angles: &[DiscreteAngle],
    rel_eps: f64,
    importance_weighted: bool,
) -> Result<SnCompressedAngularFlux, NeutronicsError> {
    let nz = mesh.nz();
    let n_cells = mesh.num_cells();
    let n2d = n_cells / nz.max(1);
    let n_ang = angles.len();
    let ng = xs.n_groups;
    let expected = n_cells
        .checked_mul(n_ang)
        .and_then(|v| v.checked_mul(ng))
        .ok_or_else(|| {
            NeutronicsError::InvalidInput("SN angular flux size overflow".to_owned())
        })?;
    if psi_cell_ang_g.len() != expected {
        return Err(NeutronicsError::InvalidInput(format!(
            "psi_cell_ang_g len {} != expected {expected}",
            psi_cell_ang_g.len()
        )));
    }
    let dims = [n2d, nz, n_ang, ng];
    let full_dense_gib =
        usize_to_f64(FULL_CORE_CELLS * FULL_CORE_ANGLES * FULL_CORE_GROUPS)
            * usize_to_f64(std::mem::size_of::<f64>())
            / GIB_F64;

    let mut tensor = vec![0.0_f64; expected];
    let mut weights = vec![0.0_f64; expected];
    let vols = mesh.cell_volumes();
    let mut phi0_ref = vec![0.0_f64; n_cells * ng];
    for iz in 0..nz {
        for c2d in 0..n2d {
            let cell = iz * n2d + c2d;
            let vol = vols[cell];
            for (m, ang) in angles.iter().enumerate() {
                for g in 0..ng {
                    let src = (cell * n_ang + m) * ng + g;
                    let dst = ((c2d * nz + iz) * n_ang + m) * ng + g;
                    let psi = psi_cell_ang_g[src];
                    tensor[dst] = psi;
                    if importance_weighted {
                        let phi_g = sol.phi0[cell * ng + g].max(0.0);
                        let fiss_w = xs.nu_sig_f(cell, g) * vol;
                        let abs_w = xs.sig_a(cell, g) * vol;
                        weights[dst] = ang.weight
                            * (fiss_w + 0.1 * abs_w).max(1.0e-6)
                            * phi_g.max(1.0e-8);
                    }
                    phi0_ref[cell * ng + g] += ang.weight * psi;
                }
            }
        }
    }

    let dec = AtgLayoutOptimizer::analyze(&tensor, &dims, rel_eps)?;
    if !dec.accepted {
        return Ok(SnCompressedAngularFlux::DenseFallback {
            psi: psi_cell_ang_g.to_vec(),
            manifest: SnAtgManifest {
                dims,
                best_perm: dec.best_perm,
                ranks: Vec::new(),
                rel_eps,
                weighted: importance_weighted,
                accepted: false,
                dense_params: expected,
                compressed_params: expected,
                compression_ratio: 1.0,
                eckart_young_bound: 0.0,
                phi0_rel_l2_err: 0.0,
                delta_keff_pcm: 0.0,
                proj_220k_96ang_33g_dense_gib: full_dense_gib,
                proj_220k_96ang_33g_tt_gib: full_dense_gib,
            },
        });
    }

    let (tt, rec) = if importance_weighted {
        TtTensor::compress_weighted(&tensor, &dims, &weights, &dec.best_perm, rel_eps)?
    } else {
        let t = TtTensor::compress(&tensor, &dims, &dec.best_perm, rel_eps)?;
        let r = t.reconstruct();
        (t, r)
    };
    let param_ratio =
        usize_to_f64(tt.num_params()) / usize_to_f64(tt.dense_params().max(1));
    if param_ratio > ANTI_BLOAT_RATIO_CAP {
        return Ok(SnCompressedAngularFlux::DenseFallback {
            psi: psi_cell_ang_g.to_vec(),
            manifest: SnAtgManifest {
                dims,
                best_perm: dec.best_perm,
                ranks: tt.ranks,
                rel_eps,
                weighted: importance_weighted,
                accepted: false,
                dense_params: expected,
                compressed_params: expected,
                compression_ratio: 1.0,
                eckart_young_bound: tt.eckart_young_bound,
                phi0_rel_l2_err: 0.0,
                delta_keff_pcm: 0.0,
                proj_220k_96ang_33g_dense_gib: full_dense_gib,
                proj_220k_96ang_33g_tt_gib: full_dense_gib,
            },
        });
    }

    let ref_fiss = integrated_fission(mesh, xs, &phi0_ref);
    let ref_abs = integrated_absorption(mesh, xs, &phi0_ref);
    let ref_ratio = ref_fiss / ref_abs.max(1.0e-30);
    let mut phi0_tt = vec![0.0_f64; n_cells * ng];
    for iz in 0..nz {
        for c2d in 0..n2d {
            let cell = iz * n2d + c2d;
            for (m, ang) in angles.iter().enumerate() {
                for g in 0..ng {
                    let idx = ((c2d * nz + iz) * n_ang + m) * ng + g;
                    phi0_tt[cell * ng + g] += ang.weight * rec[idx];
                }
            }
        }
    }
    let phi0_err = rel_l2_err(&phi0_ref, &phi0_tt);
    let tt_fiss = integrated_fission(mesh, xs, &phi0_tt);
    let tt_abs = integrated_absorption(mesh, xs, &phi0_tt);
    let tt_ratio = tt_fiss / tt_abs.max(1.0e-30);
    let k_tt = sol.keff * (tt_ratio / ref_ratio.max(1.0e-30));
    let delta_keff_pcm = (k_tt - sol.keff).abs() * 1.0e5;
    let comp_ratio = tt.compression_ratio();
    let manifest = SnAtgManifest {
        dims,
        best_perm: dec.best_perm,
        ranks: tt.ranks.clone(),
        rel_eps,
        weighted: importance_weighted,
        accepted: true,
        dense_params: expected,
        compressed_params: tt.num_params(),
        compression_ratio: comp_ratio,
        eckart_young_bound: tt.eckart_young_bound,
        phi0_rel_l2_err: phi0_err,
        delta_keff_pcm,
        proj_220k_96ang_33g_dense_gib: full_dense_gib,
        proj_220k_96ang_33g_tt_gib: full_dense_gib / comp_ratio.max(1.0e-30),
    };
    Ok(SnCompressedAngularFlux::Tt {
        tensor: tt,
        manifest,
    })
}

// - functions section                                                                - //

/// Evaluates unweighted and fission-importance-weighted `ATG-TT` compression across
/// `tolerances` on a converged 3D `S_N` angular flux tensor `psi[cell * n_ang + ang][g]`.
///
/// Expected layout of `psi_cell_ang_g`: `[cell * n_ang * ng + ang * ng + g]`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on shape mismatches.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "evaluates both unweighted and importance-weighted ATG-TT across tolerance sweeps"
)]
pub fn analyze_sn_angular_flux_atg(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    sol: &SnEigenSolution,
    psi_cell_ang_g: &[f64],
    angles: &[DiscreteAngle],
    tolerances: &[f64],
) -> Result<Vec<SnAtgCompressionRow>, NeutronicsError> {
    let nz = mesh.nz();
    let n_cells = mesh.num_cells();
    let n2d = n_cells / nz.max(1);
    let n_ang = angles.len();
    let ng = xs.n_groups;
    let expected = n_cells
        .checked_mul(n_ang)
        .and_then(|v| v.checked_mul(ng))
        .ok_or_else(|| {
            NeutronicsError::InvalidInput("SN angular flux size overflow".to_owned())
        })?;
    if psi_cell_ang_g.len() != expected {
        return Err(NeutronicsError::InvalidInput(format!(
            "psi_cell_ang_g len {} != expected {expected}",
            psi_cell_ang_g.len()
        )));
    }

    // Reorder into [c2d, z, ang, g] matching `mesh` cell indexing `iz * n2d + c2d`.
    let dims = [n2d, nz, n_ang, ng];
    let mut tensor = vec![0.0_f64; expected];
    let mut weights = vec![0.0_f64; expected];
    let vols = mesh.cell_volumes();
    let mut phi0_ref = vec![0.0_f64; n_cells * ng];

    for iz in 0..nz {
        for c2d in 0..n2d {
            let cell = iz * n2d + c2d;
            let vol = vols[cell];
            for (m, ang) in angles.iter().enumerate() {
                for g in 0..ng {
                    let src = (cell * n_ang + m) * ng + g;
                    let dst = ((c2d * nz + iz) * n_ang + m) * ng + g;
                    let psi = psi_cell_ang_g[src];
                    tensor[dst] = psi;
                    let phi_g = sol.phi0[cell * ng + g].max(0.0);
                    let fiss_w = xs.nu_sig_f(cell, g) * vol;
                    let abs_w = xs.sig_a(cell, g) * vol;
                    weights[dst] = ang.weight
                        * (fiss_w + 0.1 * abs_w).max(1.0e-6)
                        * phi_g.max(1.0e-8);
                    phi0_ref[cell * ng + g] += ang.weight * psi;
                }
            }
        }
    }

    let ref_fiss = integrated_fission(mesh, xs, &phi0_ref);
    let ref_abs = integrated_absorption(mesh, xs, &phi0_ref);
    let ref_ratio = ref_fiss / ref_abs.max(1.0e-30);

    let full_dense_gib =
        usize_to_f64(FULL_CORE_CELLS * FULL_CORE_ANGLES * FULL_CORE_GROUPS)
            * usize_to_f64(std::mem::size_of::<f64>())
            / GIB_F64;

    let mut rows = Vec::with_capacity(tolerances.len() * 2);
    for &rel_eps in tolerances {
        let dec = AtgLayoutOptimizer::analyze(&tensor, &dims, rel_eps)?;
        for weighted in [false, true] {
            let (tt, rec) = if weighted {
                TtTensor::compress_weighted(
                    &tensor,
                    &dims,
                    &weights,
                    &dec.best_perm,
                    rel_eps,
                )?
            } else {
                let t = TtTensor::compress(&tensor, &dims, &dec.best_perm, rel_eps)?;
                let r = t.reconstruct();
                (t, r)
            };
            let mut phi0_tt = vec![0.0_f64; n_cells * ng];
            for iz in 0..nz {
                for c2d in 0..n2d {
                    let cell = iz * n2d + c2d;
                    for (m, ang) in angles.iter().enumerate() {
                        for g in 0..ng {
                            let idx = ((c2d * nz + iz) * n_ang + m) * ng + g;
                            phi0_tt[cell * ng + g] += ang.weight * rec[idx];
                        }
                    }
                }
            }
            let phi0_err = rel_l2_err(&phi0_ref, &phi0_tt);
            let tt_fiss = integrated_fission(mesh, xs, &phi0_tt);
            let tt_abs = integrated_absorption(mesh, xs, &phi0_tt);
            let tt_ratio = tt_fiss / tt_abs.max(1.0e-30);
            // First-order balance shift keeping leakage fixed at the reference value.
            let k_tt = sol.keff * (tt_ratio / ref_ratio.max(1.0e-30));
            let delta_keff_pcm = (k_tt - sol.keff).abs() * 1.0e5;

            let param_ratio =
                usize_to_f64(tt.num_params()) / usize_to_f64(tt.dense_params().max(1));
            let accepted = param_ratio <= ANTI_BLOAT_RATIO_CAP;
            let comp_ratio = tt.compression_ratio();
            let proj_tt_gib = if accepted {
                full_dense_gib / comp_ratio.max(1.0e-30)
            } else {
                full_dense_gib
            };

            rows.push(SnAtgCompressionRow {
                rel_eps,
                weighted,
                accepted,
                best_perm: dec.best_perm.clone(),
                ranks: tt.ranks.clone(),
                dense_params: tt.dense_params(),
                compressed_params: tt.num_params(),
                compression_ratio: comp_ratio,
                eckart_young_bound: tt.eckart_young_bound,
                phi0_rel_l2_err: phi0_err,
                delta_keff_pcm,
                proj_220k_96ang_33g_dense_gib: full_dense_gib,
                proj_220k_96ang_33g_tt_gib: proj_tt_gib,
            });
        }
    }
    Ok(rows)
}

fn integrated_fission(mesh: &HexZMesh, xs: &MacroXsField, phi0: &[f64]) -> f64 {
    let ng = xs.n_groups;
    mesh.cell_volumes()
        .iter()
        .enumerate()
        .map(|(c, &v)| {
            let mut sum = 0.0_f64;
            for g in 0..ng {
                sum += xs.nu_sig_f(c, g) * phi0[c * ng + g];
            }
            v * sum
        })
        .sum()
}

fn integrated_absorption(mesh: &HexZMesh, xs: &MacroXsField, phi0: &[f64]) -> f64 {
    let ng = xs.n_groups;
    mesh.cell_volumes()
        .iter()
        .enumerate()
        .map(|(c, &v)| {
            let mut sum = 0.0_f64;
            for g in 0..ng {
                sum += xs.sig_a(c, g) * phi0[c * ng + g];
            }
            v * sum
        })
        .sum()
}
