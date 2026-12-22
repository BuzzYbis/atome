// SPDX-License-Identifier: MIT

//! Insight 5: Multi-step depletion, transient, and BEPU flux trajectory `ATG-TT` compression
//! with optional dyadic core quantization and hard `0.85x` anti-bloat fallback to dense storage.

use atome_kernel::atg_codec::{
    ATG_TT_HEADER_LEN, ATG_TT_MAGIC, ATG_TT_MAX_ELEMS, ATG_TT_VERSION,
    checked_atgtt_f64_payload_bytes, checked_slice_advance, validate_atgtt_header,
    validate_atgtt_tt_meta,
};
use atome_kernel::cast::usize_to_f64;

use crate::NeutronicsError;
use crate::atg::dyadic::quantize_dyadic;
use crate::atg::layout::{AtgLayoutOptimizer, TtTensor};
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

    /// Formats a single-row manifest CSV (`*_atg_manifest.csv`) for production audits.
    #[must_use]
    pub fn format_manifest_csv(&self) -> String {
        use std::fmt::Write as _;
        let m = self.manifest();
        let dims_s: Vec<String> = m.dims.iter().map(ToString::to_string).collect();
        let perm_s: Vec<String> = m.perm.iter().map(ToString::to_string).collect();
        let rank_s: Vec<String> = m.ranks.iter().map(ToString::to_string).collect();
        let bits_s = m
            .dyadic_bits
            .map_or_else(|| "f64".to_owned(), |b| b.to_string());
        let mut out = String::from(
            "dims,perm,ranks,rel_eps,dyadic_bits,accepted_tt,dense_bytes,compressed_bytes,ratio,ey_bound,dyadic_err_bound,flux_rel_l2_err,peak_rel_err\n",
        );
        let _ = writeln!(
            out,
            "\"[{}]\",\"[{}]\",\"[{}]\",{:.1e},{bits_s},{},{},{},{:.3},{:.3e},{:.3e},{:.3e},{:.3e}",
            dims_s.join(" "),
            perm_s.join(" "),
            rank_s.join(" "),
            m.rel_eps,
            m.accepted_tt,
            m.dense_bytes,
            m.compressed_bytes,
            m.compression_ratio,
            m.eckart_young_bound,
            m.dyadic_err_bound,
            m.flux_rel_l2_err,
            m.peak_rel_err
        );
        out
    }

    /// Serializes this trajectory (manifest + TT cores or dense `f64` fallback) into a
    /// deterministic little-endian `.atgtt` binary payload.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(256);
        let m = self.manifest();
        buf.extend_from_slice(&ATG_TT_MAGIC);
        push_u32(&mut buf, ATG_TT_VERSION);
        buf.push(u8::from(matches!(self, Self::Tt { .. })));
        push_u32(&mut buf, u32::try_from(m.dims.len()).unwrap_or(0));
        for &d in &m.dims {
            push_u64(&mut buf, u64::try_from(d).unwrap_or(0));
        }
        push_u32(&mut buf, u32::try_from(m.perm.len()).unwrap_or(0));
        for &p in &m.perm {
            push_u32(&mut buf, u32::try_from(p).unwrap_or(0));
        }
        push_u32(&mut buf, u32::try_from(m.ranks.len()).unwrap_or(0));
        for &r in &m.ranks {
            push_u32(&mut buf, u32::try_from(r).unwrap_or(0));
        }
        push_f64(&mut buf, m.rel_eps);
        push_u32(&mut buf, m.dyadic_bits.unwrap_or(u32::MAX));
        push_f64(&mut buf, m.eckart_young_bound);
        push_f64(&mut buf, m.dyadic_err_bound);
        buf.push(u8::from(m.accepted_tt));
        push_u64(&mut buf, u64::try_from(m.dense_bytes).unwrap_or(0));
        push_u64(&mut buf, u64::try_from(m.compressed_bytes).unwrap_or(0));
        push_f64(&mut buf, m.compression_ratio);
        push_f64(&mut buf, m.flux_rel_l2_err);
        push_f64(&mut buf, m.peak_rel_err);
        match self {
            Self::Tt { tensor, .. } => {
                push_u32(&mut buf, u32::try_from(tensor.cores.len()).unwrap_or(0));
                for core in &tensor.cores {
                    push_u64(&mut buf, u64::try_from(core.len()).unwrap_or(0));
                    for &v in core {
                        push_f64(&mut buf, v);
                    }
                }
            }
            Self::DenseFallback { data, .. } => {
                push_u64(&mut buf, u64::try_from(data.len()).unwrap_or(0));
                for &v in data {
                    push_f64(&mut buf, v);
                }
            }
        }
        buf
    }

    /// Deserializes a `.atgtt` binary payload written by [`Self::to_bytes`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on bad magic, unsupported version, truncated
    /// bytes, or inconsistent tensor dimensions.
    #[allow(
        clippy::too_many_lines,
        reason = "validates header, manifest fields, and TT/dense payload sequentially with bounds checks"
    )]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NeutronicsError> {
        let is_tt = validate_atgtt_header(bytes).ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "invalid or unsupported .atgtt header".to_owned(),
            )
        })?;
        let mut r = ByteReader::new(bytes);
        let _ = r.take(ATG_TT_HEADER_LEN)?;
        let ndims = r.read_usize_u32()?;
        let mut dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            dims.push(r.read_usize_u64()?);
        }
        let nperm = r.read_usize_u32()?;
        let mut perm = Vec::with_capacity(nperm);
        for _ in 0..nperm {
            perm.push(r.read_usize_u32()?);
        }
        let nranks = r.read_usize_u32()?;
        let mut ranks = Vec::with_capacity(nranks);
        for _ in 0..nranks {
            ranks.push(r.read_usize_u32()?);
        }
        let rel_eps = r.read_f64()?;
        let bits_raw = r.read_u32()?;
        let dyadic_bits = (bits_raw != u32::MAX).then_some(bits_raw);
        let eckart_young_bound = r.read_f64()?;
        let dyadic_err_bound = r.read_f64()?;
        let accepted_tt = r.read_u8()? != 0;
        let dense_bytes = r.read_usize_u64()?;
        let compressed_bytes = r.read_usize_u64()?;
        let compression_ratio = r.read_f64()?;
        let flux_rel_l2_err = r.read_f64()?;
        let peak_rel_err = r.read_f64()?;
        let manifest = AtgTrajectoryManifest {
            dims: dims.clone(),
            perm: perm.clone(),
            ranks: ranks.clone(),
            rel_eps,
            dyadic_bits,
            eckart_young_bound,
            dyadic_err_bound,
            accepted_tt,
            dense_bytes,
            compressed_bytes,
            compression_ratio,
            flux_rel_l2_err,
            peak_rel_err,
        };
        if is_tt {
            let ncores = r.read_usize_u32()?;
            if !validate_atgtt_tt_meta(dims.len(), perm.len(), ranks.len(), ncores) {
                return Err(NeutronicsError::InvalidInput(
                    "inconsistent .atgtt TT core/rank/perm/dims count".to_owned(),
                ));
            }
            let mut cores = Vec::with_capacity(ncores);
            for _ in 0..ncores {
                let clen = r.read_usize_u64()?;
                let _ = checked_atgtt_f64_payload_bytes(clen, ATG_TT_MAX_ELEMS)
                    .ok_or_else(|| {
                        NeutronicsError::InvalidInput(
                            ".atgtt TT core element count exceeds cap".to_owned(),
                        )
                    })?;
                let mut core = Vec::with_capacity(clen);
                for _ in 0..clen {
                    core.push(r.read_f64()?);
                }
                cores.push(core);
            }
            let perm_dims: Vec<usize> = perm
                .iter()
                .map(|&ax| {
                    dims.get(ax).copied().ok_or_else(|| {
                        NeutronicsError::InvalidInput(
                            "out-of-range axis in .atgtt perm".to_owned(),
                        )
                    })
                })
                .collect::<Result<_, _>>()?;
            let tensor = TtTensor {
                dims_orig: dims,
                perm,
                dims_p: perm_dims,
                ranks,
                cores,
                rel_eps,
                eckart_young_bound,
            };
            Ok(Self::Tt { tensor, manifest })
        } else {
            let dlen = r.read_usize_u64()?;
            let _ = checked_atgtt_f64_payload_bytes(dlen, ATG_TT_MAX_ELEMS).ok_or_else(
                || {
                    NeutronicsError::InvalidInput(
                        ".atgtt dense payload element count exceeds cap".to_owned(),
                    )
                },
            )?;
            let mut data = Vec::with_capacity(dlen);
            for _ in 0..dlen {
                data.push(r.read_f64()?);
            }
            Ok(Self::DenseFallback { data, manifest })
        }
    }
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

/// Bounds-checked sequential little-endian byte reader for `.atgtt` deserialization.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], NeutronicsError> {
        let end =
            checked_slice_advance(self.pos, n, self.data.len()).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "truncated .atgtt payload or overflow".to_owned(),
                )
            })?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, NeutronicsError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, NeutronicsError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, NeutronicsError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f64(&mut self) -> Result<f64, NeutronicsError> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_usize_u32(&mut self) -> Result<usize, NeutronicsError> {
        usize::try_from(self.read_u32()?).map_err(|_| {
            NeutronicsError::InvalidInput(".atgtt u32 length overflow".to_owned())
        })
    }

    fn read_usize_u64(&mut self) -> Result<usize, NeutronicsError> {
        usize::try_from(self.read_u64()?).map_err(|_| {
            NeutronicsError::InvalidInput(".atgtt u64 length overflow".to_owned())
        })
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
    if !atome_kernel::atg_layout::passes_anti_bloat_ratio(
        tensor.num_params(),
        tensor.dense_params(),
    ) {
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
