// SPDX-License-Identifier: MIT

//! Insight 5: Multi-step depletion, transient, and BEPU flux trajectory `ATG-TT` compression
//! with optional dyadic core quantization and hard `0.85x` anti-bloat fallback to dense storage.

use atome_kernel::cast::usize_to_f64;

use crate::NeutronicsError;
use crate::atg::dyadic::quantize_dyadic;
use crate::atg::layout::{ANTI_BLOAT_RATIO_CAP, AtgLayoutOptimizer, TtTensor};
use crate::atg::linalg::rel_l2_err;

// - structures section                                                               - //

/// Certified manifest describing a compressed or dense-fallback flux trajectory.
#[derive(Clone, Debug)]
pub struct AtgTrajectoryManifest {
    /// Original tensor dimensions (e.g. `[n_r, n_z, n_g, n_steps]`).
    pub dims: Vec<usize>,
    /// Selected TT chain permutation.
    pub perm: Vec<usize>,
    /// Interior TT bond ranks (empty on dense fallback).
    pub ranks: Vec<usize>,
    /// Target relative Frobenius tolerance.
    pub rel_eps: f64,
    /// Optional dyadic fractional bits applied to TT cores (`None` = FP64 cores).
    pub dyadic_bits: Option<u32>,
    /// Eckart-Young truncation bound from TT-SVD.
    pub eckart_young_bound: f64,
    /// Worst relative `L2` error introduced by core dyadic quantization (`0.0` if FP64).
    pub dyadic_err_bound: f64,
    /// `true` iff TT compression beat the `0.85x` anti-bloat gate.
    pub accepted_tt: bool,
    /// Uncompressed dense byte size (`FP64`).
    pub dense_bytes: usize,
    /// Realized stored byte size (accounting for `dyadic_bits` when set).
    pub compressed_bytes: usize,
    /// Compression ratio `dense_bytes / compressed_bytes`.
    pub compression_ratio: f64,
    /// Realized relative `L2` reconstruction error against the input trajectory.
    pub flux_rel_l2_err: f64,
    /// Relative error on peak element magnitude.
    pub peak_rel_err: f64,
}

/// Compressed trajectory payload or lossless dense fallback when TT would bloat storage.
#[derive(Clone, Debug)]
pub enum AtgCompressedTrajectory {
    /// Accepted TT representation satisfying [`ANTI_BLOAT_RATIO_CAP`].
    Tt {
        /// Compressed TT cores.
        tensor: TtTensor,
        /// Certified manifest metadata.
        manifest: AtgTrajectoryManifest,
    },
    /// Lossless dense fallback triggered by the anti-bloat gate.
    DenseFallback {
        /// Original dense FP64 trajectory.
        data: Vec<f64>,
        /// Manifest explaining rejection.
        manifest: AtgTrajectoryManifest,
    },
}

impl AtgCompressedTrajectory {
    // functions
    /// Borrows the certified manifest regardless of TT vs. dense-fallback selection.
    #[must_use]
    pub const fn manifest(&self) -> &AtgTrajectoryManifest {
        match self {
            Self::Tt { manifest, .. } | Self::DenseFallback { manifest, .. } => manifest,
        }
    }

    /// Reconstructs the dense trajectory in original mode order.
    #[must_use]
    pub fn reconstruct(&self) -> Vec<f64> {
        match self {
            Self::Tt { tensor, .. } => tensor.reconstruct(),
            Self::DenseFallback { data, .. } => data.clone(),
        }
    }
}

// - functions section                                                                - //

/// Compresses an N-D flux trajectory `(r, z, g, t/s)` into certified `ATG-TT` format,
/// falling back cleanly to dense storage whenever the `0.85x` anti-bloat gate rejects TT.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on invalid dimensions or tolerance.
pub fn compress_flux_trajectory_atg(
    data: &[f64],
    dims: &[usize],
    rel_eps: f64,
    dyadic_bits: Option<u32>,
) -> Result<AtgCompressedTrajectory, NeutronicsError> {
    let dec = AtgLayoutOptimizer::analyze(data, dims, rel_eps)?;
    let dense_bytes = dec.dense_params.saturating_mul(std::mem::size_of::<f64>());
    if !dec.accepted {
        let manifest = AtgTrajectoryManifest {
            dims: dims.to_vec(),
            perm: dec.best_perm,
            ranks: Vec::new(),
            rel_eps,
            dyadic_bits,
            eckart_young_bound: 0.0,
            dyadic_err_bound: 0.0,
            accepted_tt: false,
            dense_bytes,
            compressed_bytes: dense_bytes,
            compression_ratio: 1.0,
            flux_rel_l2_err: 0.0,
            peak_rel_err: 0.0,
        };
        return Ok(AtgCompressedTrajectory::DenseFallback {
            data: data.to_vec(),
            manifest,
        });
    }

    let mut tensor = TtTensor::compress(data, dims, &dec.best_perm, rel_eps)?;
    let mut dyadic_err = 0.0_f64;
    if let Some(bits) = dyadic_bits {
        for core in &mut tensor.cores {
            let (q_core, err) = quantize_dyadic(core, bits);
            *core = q_core;
            dyadic_err = dyadic_err.max(err);
        }
    }
    let param_ratio =
        usize_to_f64(tensor.num_params()) / usize_to_f64(tensor.dense_params().max(1));
    if param_ratio > ANTI_BLOAT_RATIO_CAP {
        let manifest = AtgTrajectoryManifest {
            dims: dims.to_vec(),
            perm: dec.best_perm,
            ranks: tensor.ranks,
            rel_eps,
            dyadic_bits,
            eckart_young_bound: tensor.eckart_young_bound,
            dyadic_err_bound: dyadic_err,
            accepted_tt: false,
            dense_bytes,
            compressed_bytes: dense_bytes,
            compression_ratio: 1.0,
            flux_rel_l2_err: 0.0,
            peak_rel_err: 0.0,
        };
        return Ok(AtgCompressedTrajectory::DenseFallback {
            data: data.to_vec(),
            manifest,
        });
    }

    let bytes_per_elem = match dyadic_bits {
        Some(b) if b <= 10 => 2_usize,
        Some(b) if b <= 23 => 4_usize,
        _ => std::mem::size_of::<f64>(),
    };
    let compressed_bytes = tensor.num_params().saturating_mul(bytes_per_elem);
    let rec = tensor.reconstruct();
    let flux_err = rel_l2_err(data, &rec);
    let peak_ref = data.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let peak_rec = rec.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let peak_rel_err = (peak_rec - peak_ref).abs() / peak_ref.max(1.0e-30);
    let ratio = usize_to_f64(dense_bytes) / usize_to_f64(compressed_bytes.max(1));

    let manifest = AtgTrajectoryManifest {
        dims: dims.to_vec(),
        perm: dec.best_perm,
        ranks: tensor.ranks.clone(),
        rel_eps,
        dyadic_bits,
        eckart_young_bound: tensor.eckart_young_bound,
        dyadic_err_bound: dyadic_err,
        accepted_tt: true,
        dense_bytes,
        compressed_bytes,
        compression_ratio: ratio,
        flux_rel_l2_err: flux_err,
        peak_rel_err,
    };
    Ok(AtgCompressedTrajectory::Tt { tensor, manifest })
}
