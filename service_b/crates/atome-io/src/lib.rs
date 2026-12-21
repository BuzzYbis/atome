// SPDX-License-Identifier: MIT

//! Sole IO boundary for Atome (`std::fs`, HDF5, JSON manifest, and SHA-256 verification).
//!
//! No physics, mesh, neutronics, depletion, or TH crate may depend on `atome-io`.
//! Responsibilities:
//! - SHA-256 and `TOCTOU`-verified loading of `NuclearDataBundle` archives
//!   (`manifest.json` + `bundle.h5`, schema `1.0.0`/`1.5.0`/`2.0.0`), including
//!   `sigma_0`-axis reversal so `ln(sigma_0)` is strictly ascending;
//! - canonical JSON serialization for core maps and validation scorecards;
//! - `OpenMC` statepoint `/k_combined` and tally readers;
//! - [`oracle`]: SHA-256-sealed CPU-vs-GPU parity fixture suites.

pub mod error;
mod hdf5;
pub mod oracle;
pub use error::{IoError, Result as IoResult};

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::time::SystemTime;

use atome_data::{
    AssemblyEntry, AssemblyZone, BenchmarkScorecard, ControlRodBank, CoreMap,
    CsrMatrixF64, DecayBranching, DecayHeatMetadata, EV_TO_JOULE, EscapeXsMetadata,
    FissionYields, Manifest, NuclearDataBundle, NuclideCovariance, NuclideData,
    TransmutationBranching, encode_strictly_ascending_f64_keys,
};
use atome_kernel::cast::{usize_to_u32, usize_to_u64};
use atome_kernel::zai::{is_lfp_zai, zai_decode_checked};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::hdf5::Hdf5File;
pub use crate::hdf5::MAX_DATASET_ELEMS;

// - constants section                                                                - //

/// Enforces the lightweight metadata-only JSON contract (`<= 64 KiB`).
pub const MAX_MANIFEST_BYTES: usize = 64 * 1024;
/// Safe upper bound on serialized `CoreMap` JSON files (`<= 16 MiB`).
pub const MAX_CORE_MAP_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on scattering Legendre expansion order `L_max` before allocation.
pub const MAX_LEGENDRE_ORDER: usize = 16;

// - structures section                                                               - //

/// Raw deserialized schema for `NuclearDataBundle`'s `manifest.json` before normalization.
#[derive(Deserialize)]
struct ManifestJson {
    schema_version: String,
    library_id: String,
    sha256_provenance: String,
    bundle_sha256: String,
    njoy_version: String,
    openmc_version: String,
    hdf5_version: String,
    energy_bounds_ev: Vec<f64>,
    num_groups: usize,
    delayed_group_count: usize,
    delayed_lambda_s_inv: Vec<f64>,
    legendre_order_max: usize,
    allow_upscatter: bool,
    temperature_grid_k: Vec<f64>,
    sigma0_grid_b: Vec<f64>,
    region_ids: Vec<String>,
    rx_names: Vec<String>,
    rx_ss_names: Vec<String>,
    nuclide_zais: Vec<u32>,
    /// Schema `2.0.0`: the nuclides with `/uq/covariances/` entries.
    #[serde(default)]
    uq_covariance_zais: Vec<u32>,
}

/// Filesystem identity snapshot used to detect `TOCTOU` swaps during hashing/opening.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FileIdentity {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    modified: Option<SystemTime>,
}

/// Captures regular-file metadata (`len`, `dev`/`ino` on Unix, `mtime`) for `TOCTOU` checks.
fn capture_file_identity(file: &File, path: &Path) -> Result<FileIdentity, IoError> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(IoError::InvalidInput(format!(
            "'{}' is not a regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(FileIdentity {
            len: meta.len(),
            dev: meta.dev(),
            ino: meta.ino(),
            modified: meta.modified().ok(),
        })
    }
    #[cfg(not(unix))]
    {
        Ok(FileIdentity {
            len: meta.len(),
            modified: meta.modified().ok(),
        })
    }
}

/// Streams SHA-256 of `path` while keeping the `File` open and rejecting metadata drift.
fn sha256_file_with_identity(
    path: &Path,
) -> Result<(String, File, FileIdentity), IoError> {
    let mut f = File::open(path)?;
    let id_before = capture_file_identity(&f, path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 65_536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let id_after = capture_file_identity(&f, path)?;
    if id_after != id_before {
        return Err(IoError::Integrity(format!(
            "TOCTOU metadata mismatch while hashing '{}'",
            path.display()
        )));
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    Ok((out, f, id_before))
}

/// Maps a `ZAI` key to its HDF5 group suffix (`lfp/{zai}` or `{Z}_{A}_{M}`).
fn nuclide_hdf5_group(zai: u32) -> Result<String, IoError> {
    if is_lfp_zai(zai) {
        Ok(format!("lfp/{zai}"))
    } else if let Some((z, a, m)) = zai_decode_checked(zai) {
        Ok(format!("{z}_{a}_{m}"))
    } else {
        Err(IoError::InvalidInput(format!("invalid ZAI key {zai}")))
    }
}

/// Returns the full `/nuclides/...` HDF5 path prefix for `zai`.
fn nuclide_hdf5_prefix(zai: u32) -> Result<String, IoError> {
    Ok(format!("/nuclides/{}", nuclide_hdf5_group(zai)?))
}

/// Reverses the `sigma_0` axis in place in a flat `[n_rx_ss, n_t, n_s0, g]` self-shielding
/// `f_factors` buffer so downstream interpolation always sees ascending `ln(sigma_0)`.
fn flip_s0_axis_in_place(
    buf: &mut [f64],
    n_rx_ss: usize,
    n_t: usize,
    n_s0: usize,
    g: usize,
) -> Result<(), IoError> {
    let expected = n_rx_ss
        .checked_mul(n_t)
        .and_then(|v| v.checked_mul(n_s0))
        .and_then(|v| v.checked_mul(g))
        .ok_or_else(|| {
            IoError::InvalidInput("f_factors dimensions overflow usize".to_string())
        })?;
    if buf.len() != expected {
        return Err(IoError::InvalidInput(
            "f_factors length mismatch before s0 normalization".to_string(),
        ));
    }
    let plane_stride = n_s0 * g;
    if plane_stride == 0 || n_s0 <= 1 {
        return Ok(());
    }
    for plane in buf.chunks_exact_mut(plane_stride) {
        for s in 0..(n_s0 / 2) {
            let rev_s = n_s0 - 1 - s;
            let (left, right) = plane.split_at_mut(rev_s * g);
            left[s * g..(s + 1) * g].swap_with_slice(&mut right[..g]);
        }
    }
    Ok(())
}

/// Reverses the `sigma_0` axis in a flat `[n_rx_ss, n_t, n_s0, g]` slice, returning a new `Vec`.
#[cfg(test)]
fn flip_s0_axis(
    raw: &[f64],
    n_rx_ss: usize,
    n_t: usize,
    n_s0: usize,
    g: usize,
) -> Result<Vec<f64>, IoError> {
    let mut out = raw.to_vec();
    flip_s0_axis_in_place(&mut out, n_rx_ss, n_t, n_s0, g)?;
    Ok(out)
}

/// Validates schema version, bounds, path-safe region IDs, and precomputes total-order
/// `sqrt(T)` and strictly ascending `ln(sigma_0)` lookup keys.
fn normalize_manifest(raw: ManifestJson) -> Result<Manifest, IoError> {
    if !matches!(raw.schema_version.as_str(), "1.0.0" | "1.5.0" | "2.0.0") {
        return Err(IoError::InvalidInput(format!(
            "unsupported NuclearDataBundle schema_version '{}' (expected '1.0.0', '1.5.0' or '2.0.0')",
            raw.schema_version
        )));
    }
    if raw.schema_version != "2.0.0" && !raw.uq_covariance_zais.is_empty() {
        return Err(IoError::InvalidInput(
            "uq_covariance_zais requires schema_version '2.0.0'".to_string(),
        ));
    }
    if raw.legendre_order_max > MAX_LEGENDRE_ORDER {
        return Err(IoError::InvalidInput(format!(
            "legendre_order_max {} exceeds MAX_LEGENDRE_ORDER ({MAX_LEGENDRE_ORDER})",
            raw.legendre_order_max
        )));
    }
    if raw
        .temperature_grid_k
        .iter()
        .any(|&t| t <= 0.0 || !t.is_finite())
    {
        return Err(IoError::InvalidInput(
            "temperature_grid_k must be finite and positive".to_string(),
        ));
    }
    let sqrt_t_grid: Vec<f64> = raw.temperature_grid_k.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t_grid, "sqrt_t_grid")?;

    if raw.sigma0_grid_b.len() < 2
        || raw
            .sigma0_grid_b
            .iter()
            .any(|&s| s <= 0.0 || !s.is_finite())
    {
        return Err(IoError::InvalidInput(
            "sigma0_grid_b must contain >= 2 positive finite values".to_string(),
        ));
    }
    let is_asc = raw.sigma0_grid_b.windows(2).all(|w| w[0] < w[1]);
    let is_desc = raw.sigma0_grid_b.windows(2).all(|w| w[0] > w[1]);
    if !is_asc && !is_desc {
        return Err(IoError::InvalidInput(
            "sigma0_grid_b must be strictly monotonic (ascending or descending)"
                .to_string(),
        ));
    }
    // NJOY/ACE libraries store dilution descending (inf -> 0); reverse to ascending
    // so binary-search bracket interpolation uses a single orientation everywhere.
    let sigma0_was_reversed = is_desc;
    let mut sigma0_grid_b_asc = raw.sigma0_grid_b.clone();
    if sigma0_was_reversed {
        sigma0_grid_b_asc.reverse();
    }
    let ln_sigma0_grid_asc: Vec<f64> = sigma0_grid_b_asc.iter().map(|s| s.ln()).collect();
    let ln_sigma0_keys =
        encode_strictly_ascending_f64_keys(&ln_sigma0_grid_asc, "ln_sigma0_grid_asc")?;

    if raw.region_ids.is_empty() {
        return Err(IoError::InvalidInput(
            "region_ids cannot be empty".to_string(),
        ));
    }
    for reg_id in &raw.region_ids {
        if reg_id.is_empty()
            || reg_id.contains('/')
            || reg_id.contains('\\')
            || reg_id.contains('\0')
            || reg_id == "."
            || reg_id.contains("..")
        {
            return Err(IoError::InvalidInput(format!(
                "unsafe region_id '{reg_id}' in manifest.json"
            )));
        }
    }

    Ok(Manifest {
        schema_version: raw.schema_version,
        library_id: raw.library_id,
        sha256_provenance: raw.sha256_provenance,
        bundle_sha256: raw.bundle_sha256,
        njoy_version: raw.njoy_version,
        openmc_version: raw.openmc_version,
        hdf5_version: raw.hdf5_version,
        energy_bounds_ev: raw.energy_bounds_ev,
        num_groups: raw.num_groups,
        delayed_group_count: raw.delayed_group_count,
        delayed_lambda_s_inv: raw.delayed_lambda_s_inv,
        legendre_order_max: raw.legendre_order_max,
        allow_upscatter: raw.allow_upscatter,
        temperature_grid_k: raw.temperature_grid_k,
        sqrt_t_grid,
        sqrt_t_keys,
        sigma0_grid_b_raw: raw.sigma0_grid_b,
        sigma0_grid_b_asc,
        ln_sigma0_grid_asc,
        ln_sigma0_keys,
        sigma0_was_reversed,
        region_ids: raw.region_ids,
        rx_names: raw.rx_names,
        rx_ss_names: raw.rx_ss_names,
        nuclide_zais: raw.nuclide_zais,
    })
}

/// Reads `manifest.json` capped at [`MAX_MANIFEST_BYTES`] and returns the normalized
/// [`Manifest`] alongside optional schema `2.0.0` covariance `ZAI` keys.
fn load_and_verify_manifest(
    manifest_path: &Path,
) -> Result<(Manifest, Vec<u32>), IoError> {
    let mut manifest_bytes = Vec::new();
    let manifest_file = File::open(manifest_path)?;
    let max_bytes_u64 = usize_to_u64(MAX_MANIFEST_BYTES)?;
    manifest_file
        .take(max_bytes_u64 + 1)
        .read_to_end(&mut manifest_bytes)?;
    if manifest_bytes.len() > MAX_MANIFEST_BYTES {
        return Err(IoError::InvalidInput(format!(
            "manifest.json (> {MAX_MANIFEST_BYTES} bytes) exceeds lightweight metadata cap"
        )));
    }
    let raw_manifest: ManifestJson = serde_json::from_slice(&manifest_bytes)?;
    let cov_zais = raw_manifest.uq_covariance_zais.clone();
    Ok((normalize_manifest(raw_manifest)?, cov_zais))
}

/// Reads one schema `2.0.0` nuclide covariance (`/uq/covariances/{Z}_{A}_{M}/...` or
/// `/uq/covariances/lfp/{zai}/...` matching `service_a` `writer.ml`).
fn load_nuclide_covariance(
    h5: &Hdf5File,
    zai: u32,
    n_groups: usize,
) -> Result<NuclideCovariance, IoError> {
    let grp = nuclide_hdf5_group(zai)?;
    let prefix = format!("/uq/covariances/{grp}");
    let stored = h5.read_u32_scalar(&format!("{prefix}/zai"))?;
    if stored != zai {
        return Err(IoError::InvalidInput(format!(
            "{prefix}/zai holds {stored}, expected {zai}"
        )));
    }
    let (_, reactions) = h5.read_u32_vec(&format!("{prefix}/reactions"))?;
    let n = reactions.len().checked_mul(n_groups).ok_or_else(|| {
        IoError::InvalidInput(format!("{prefix}: covariance order overflows"))
    })?;
    let rel_cov = h5.read_f64_shaped(&format!("{prefix}/rel_cov"), &[n, n])?;
    let factor = h5.read_f64_shaped(&format!("{prefix}/factor"), &[n, n])?;
    let clip_frobenius_rel =
        h5.read_f64_scalar(&format!("{prefix}/clip_frobenius_rel"))?;
    Ok(NuclideCovariance {
        zai,
        reactions,
        n_groups,
        rel_cov,
        factor,
        clip_frobenius_rel,
    })
}

/// Verifies `bundle.h5` SHA-256 and cross-checks `fstat` identity across the Rust `File`
/// and opened `libhdf5` handle to prevent `TOCTOU` file replacement.
fn open_verified_hdf5(h5_path: &Path, expected_sha: &str) -> Result<Hdf5File, IoError> {
    let (actual_sha, h5_os_file, hashed_id) = sha256_file_with_identity(h5_path)?;
    if actual_sha != expected_sha {
        return Err(IoError::Integrity(format!(
            "bundle.h5 SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )));
    }
    let h5 = Hdf5File::open_readonly(h5_path)?;
    let (h5_dev, h5_ino, h5_size) = h5.fstat_identity()?;
    // Compare dev/ino/size across the hashed OS fd, the opened libhdf5 fd, and a
    // final stat on the OS fd so no symlink/rename swap can sneak past SHA-256.
    #[cfg(unix)]
    if h5_dev != hashed_id.dev || h5_ino != hashed_id.ino || h5_size != hashed_id.len {
        return Err(IoError::Integrity(
            "bundle.h5 TOCTOU mismatch: opened HDF5 inode/size differs from hashed file"
                .to_string(),
        ));
    }
    #[cfg(not(unix))]
    {
        let _ = (h5_dev, h5_ino);
        if h5_size != hashed_id.len {
            return Err(IoError::Integrity(
                "bundle.h5 TOCTOU mismatch: opened HDF5 size differs from hashed file"
                    .to_string(),
            ));
        }
    }
    let after_open_id = capture_file_identity(&h5_os_file, h5_path)?;
    if after_open_id != hashed_id {
        return Err(IoError::Integrity(
            "bundle.h5 TOCTOU mismatch: file modified during open".to_string(),
        ));
    }
    Ok(h5)
}

/// Reads `/metadata` core arrays: `inv_velocity_s_per_cm` `[n_reg, g]`, escape XS, and
/// `ANS-5.1` decay-heat parameters.
fn load_core_metadata(
    h5: &Hdf5File,
    n_reg: usize,
    g: usize,
) -> Result<(Vec<f64>, EscapeXsMetadata, DecayHeatMetadata), IoError> {
    let inv_velocity_s_per_cm =
        h5.read_f64_shaped("/metadata/inv_velocity_s_per_cm", &[n_reg, g])?;

    let bell_factor = h5.read_f64_scalar("/metadata/escape_xs/bell_factor")?;
    let mean_chord_cm =
        h5.read_f64_shaped("/metadata/escape_xs/mean_chord_cm", &[n_reg])?;
    let dancoff = h5.read_f64_shaped("/metadata/escape_xs/dancoff", &[n_reg, g])?;
    let sigma_e_cm_inv =
        h5.read_f64_shaped("/metadata/escape_xs/sigma_e_cm_inv", &[n_reg, g])?;
    let escape_xs = EscapeXsMetadata {
        bell_factor,
        mean_chord_cm,
        dancoff,
        sigma_e_cm_inv,
    };

    let (alpha_shape, alpha_h) = h5.read_f64_vec("/metadata/decay_heat_ans51/alpha_h")?;
    if alpha_shape.len() != 1 {
        return Err(IoError::InvalidInput(format!(
            "/metadata/decay_heat_ans51/alpha_h expected 1D shape, got {alpha_shape:?}"
        )));
    }
    let lambda_h_s_inv =
        h5.read_f64_shaped("/metadata/decay_heat_ans51/lambda_h_s_inv", &alpha_shape)?;
    let decay_heat = DecayHeatMetadata {
        alpha_h,
        lambda_h_s_inv,
    };
    Ok((inv_velocity_s_per_cm, escape_xs, decay_heat))
}

/// Reads optional decay branching, transmutation isomeric ratios `[kt, g]`, and
/// neutron-induced/spontaneous fission yields under `prefix`.
fn load_nuclide_branching(
    h5: &Hdf5File,
    prefix: &str,
    g: usize,
) -> Result<(DecayBranching, TransmutationBranching, FissionYields), IoError> {
    let db_mode_p = format!("{prefix}/decay_branching/mode_id");
    let db_tgt_p = format!("{prefix}/decay_branching/target_zais");
    let db_br_p = format!("{prefix}/decay_branching/branching_ratios");
    let has_db =
        h5.exists(&db_mode_p)? || h5.exists(&db_tgt_p)? || h5.exists(&db_br_p)?;
    let decay_branching = if has_db {
        let (kd_shape, mode_id) = h5.read_u8_vec(&db_mode_p)?;
        if kd_shape.len() != 1 {
            return Err(IoError::InvalidInput(format!(
                "{db_mode_p} expected 1D shape, got {kd_shape:?}"
            )));
        }
        DecayBranching {
            mode_id,
            target_zais: h5.read_u32_shaped(&db_tgt_p, &kd_shape)?,
            branching_ratios: h5.read_f64_shaped(&db_br_p, &kd_shape)?,
        }
    } else {
        DecayBranching {
            mode_id: Vec::new(),
            target_zais: Vec::new(),
            branching_ratios: Vec::new(),
        }
    };

    let tb_rx_p = format!("{prefix}/transmutation_branching/rx_id");
    let tb_tgt_p = format!("{prefix}/transmutation_branching/target_zais");
    let tb_iso_p = format!("{prefix}/transmutation_branching/isomeric_ratios");
    let has_tb = h5.exists(&tb_rx_p)? || h5.exists(&tb_tgt_p)? || h5.exists(&tb_iso_p)?;
    let transmutation_branching = if has_tb {
        let (kt_shape, rx_id) = h5.read_u8_vec(&tb_rx_p)?;
        if kt_shape.len() != 1 {
            return Err(IoError::InvalidInput(format!(
                "{tb_rx_p} expected 1D shape, got {kt_shape:?}"
            )));
        }
        let kt = kt_shape[0];
        TransmutationBranching {
            rx_id,
            target_zais: h5.read_u32_shaped(&tb_tgt_p, &[kt])?,
            isomeric_ratios: h5.read_f64_shaped(&tb_iso_p, &[kt, g])?,
        }
    } else {
        TransmutationBranching {
            rx_id: Vec::new(),
            target_zais: Vec::new(),
            isomeric_ratios: Vec::new(),
        }
    };

    let fy_ne_p = format!("{prefix}/fission_yields/incident_energies_ev");
    let fy_ky_p = format!("{prefix}/fission_yields/product_zais");
    let fy_ind_p = format!("{prefix}/fission_yields/indep_yields");
    let fy_cum_p = format!("{prefix}/fission_yields/cum_yields");
    let has_nf_yields = h5.exists(&fy_ne_p)?
        || h5.exists(&fy_ky_p)?
        || h5.exists(&fy_ind_p)?
        || h5.exists(&fy_cum_p)?;
    let (incident_energies_ev, product_zais, indep_yields, cum_yields) = if has_nf_yields
    {
        let (ne_shape, incident_energies_ev) = h5.read_f64_vec(&fy_ne_p)?;
        let (ky_shape, product_zais) = h5.read_u32_vec(&fy_ky_p)?;
        if ne_shape.len() != 1 || ky_shape.len() != 1 {
            return Err(IoError::InvalidInput(format!(
                "{prefix}/fission_yields expected 1D axes, got ne={ne_shape:?}, ky={ky_shape:?}"
            )));
        }
        let ne = ne_shape[0];
        let ky = ky_shape[0];
        let indep_yields = h5.read_f64_shaped(&fy_ind_p, &[ne, ky])?;
        let cum_yields = h5.read_f64_shaped(&fy_cum_p, &[ne, ky])?;
        (incident_energies_ev, product_zais, indep_yields, cum_yields)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    let sf_z_p = format!("{prefix}/fission_yields/sf_product_zais");
    let sf_y_p = format!("{prefix}/fission_yields/sf_yields");
    let has_sf_yields = h5.exists(&sf_z_p)? || h5.exists(&sf_y_p)?;
    let (sf_product_zais, sf_yields) = if has_sf_yields {
        let (ksf_shape, sf_product_zais) = h5.read_u32_vec(&sf_z_p)?;
        if ksf_shape.len() != 1 {
            return Err(IoError::InvalidInput(format!(
                "{sf_z_p} expected 1D shape, got {ksf_shape:?}"
            )));
        }
        let sf_yields = h5.read_f64_shaped(&sf_y_p, &ksf_shape)?;
        (sf_product_zais, sf_yields)
    } else {
        (Vec::new(), Vec::new())
    };

    let fission_yields = FissionYields {
        incident_energies_ev,
        product_zais,
        indep_yields,
        cum_yields,
        sf_product_zais,
        sf_yields,
    };
    Ok((decay_branching, transmutation_branching, fission_yields))
}

/// Reads one nuclide group at `prefix`, converting `kappa_*` from `eV` to `J` and
/// reversing `f_factors` along `sigma_0` when `manifest.sigma0_was_reversed` is set.
fn load_nuclide_record_at_prefix(
    h5: &Hdf5File,
    manifest: &Manifest,
    prefix: &str,
    zai_expected: u32,
) -> Result<NuclideData, IoError> {
    let g = manifest.num_groups;
    let n_rx = manifest.rx_names.len();
    let n_rx_ss = manifest.rx_ss_names.len();
    let n_t = manifest.temperature_grid_k.len();
    let n_s0 = manifest.sigma0_grid_b_asc.len();
    let i_del = manifest.delayed_group_count;

    let zai = h5.read_u32_scalar(&format!("{prefix}/scalars/zai"))?;
    if zai != zai_expected {
        return Err(IoError::InvalidInput(format!(
            "nuclide scalar ZAI {zai} != manifest {zai_expected}"
        )));
    }
    let atomic_mass_amu =
        h5.read_f64_scalar(&format!("{prefix}/scalars/atomic_mass_amu"))?;
    let decay_lambda_s_inv =
        h5.read_f64_scalar(&format!("{prefix}/scalars/decay_lambda_s_inv"))?;
    let lambda_sf_s_inv =
        h5.read_f64_scalar(&format!("{prefix}/scalars/lambda_sf_s_inv"))?;
    let kappa_prompt_j =
        h5.read_f64_scalar(&format!("{prefix}/scalars/kappa_prompt_ev"))? * EV_TO_JOULE;
    let kappa_decay_j =
        h5.read_f64_scalar(&format!("{prefix}/scalars/kappa_decay_ev"))? * EV_TO_JOULE;
    let kappa_capture_j =
        h5.read_f64_scalar(&format!("{prefix}/scalars/kappa_capture_ev"))? * EV_TO_JOULE;

    let (decay_branching, transmutation_branching, fission_yields) =
        load_nuclide_branching(h5, prefix, g)?;

    let sigma_inf = h5.read_f64_shaped(&format!("{prefix}/sigma_inf"), &[n_rx, g])?;
    let mut f_factors_raw =
        h5.read_f64_shaped(&format!("{prefix}/f_factors"), &[n_rx_ss, n_t, n_s0, g])?;
    if manifest.sigma0_was_reversed {
        flip_s0_axis_in_place(&mut f_factors_raw, n_rx_ss, n_t, n_s0, g)?;
    }
    let f_factors = f_factors_raw.into();

    let g_u32 = usize_to_u32(g)?;
    let mut scatter_l = Vec::with_capacity(manifest.legendre_order_max + 1);
    for l in 0..=manifest.legendre_order_max {
        let indptr =
            h5.read_u32_shaped(&format!("{prefix}/scatter_l{l}/indptr"), &[g + 1])?;
        let (nnz_shape, indices) =
            h5.read_u32_vec(&format!("{prefix}/scatter_l{l}/indices"))?;
        if nnz_shape.len() != 1 {
            return Err(IoError::InvalidInput(format!(
                "{prefix}/scatter_l{l}/indices expected 1D shape, got {nnz_shape:?}"
            )));
        }
        let values =
            h5.read_f64_shaped(&format!("{prefix}/scatter_l{l}/values"), &nnz_shape)?;
        scatter_l.push(CsrMatrixF64 {
            n_rows: g_u32,
            n_cols: g_u32,
            indptr,
            indices,
            values,
        });
    }

    let chi_prompt =
        h5.read_f64_shaped(&format!("{prefix}/fission_spectra/chi_prompt"), &[g])?;
    let chi_delayed = h5.read_f64_shaped(
        &format!("{prefix}/fission_spectra/chi_delayed"),
        &[i_del, g],
    )?;
    let nu_prompt =
        h5.read_f64_shaped(&format!("{prefix}/fission_spectra/nu_prompt"), &[g])?;
    let nu_delayed =
        h5.read_f64_shaped(&format!("{prefix}/fission_spectra/nu_delayed"), &[i_del, g])?;

    Ok(NuclideData {
        zai,
        atomic_mass_amu,
        decay_lambda_s_inv,
        lambda_sf_s_inv,
        kappa_prompt_j,
        kappa_decay_j,
        kappa_capture_j,
        sigma_inf,
        f_factors,
        scatter_l,
        chi_prompt,
        chi_delayed,
        nu_prompt,
        nu_delayed,
        decay_branching,
        transmutation_branching,
        fission_yields,
    })
}

/// Loads a nuclide from the default `/nuclides/...` group.
fn load_nuclide_record(
    h5: &Hdf5File,
    manifest: &Manifest,
    zai_expected: u32,
) -> Result<NuclideData, IoError> {
    let prefix = nuclide_hdf5_prefix(zai_expected)?;
    load_nuclide_record_at_prefix(h5, manifest, &prefix, zai_expected)
}

/// Loads optional region-specific microscopic nuclide overrides under `/region_nuclides`.
fn load_region_nuclides(
    h5: &Hdf5File,
    manifest: &Manifest,
    n_reg: usize,
) -> Result<Option<Vec<Option<Vec<NuclideData>>>>, IoError> {
    if !h5.exists("/region_nuclides")? {
        return Ok(None);
    }
    let mut by_reg = vec![None; n_reg];
    let mut any = false;
    for (r_idx, reg_id) in manifest.region_ids.iter().enumerate() {
        let reg_prefix = format!("/region_nuclides/{reg_id}");
        if !h5.exists(&reg_prefix)? {
            continue;
        }
        let mut reg_nucs = Vec::with_capacity(manifest.nuclide_zais.len());
        for &zai_expected in &manifest.nuclide_zais {
            let grp = nuclide_hdf5_group(zai_expected)?;
            let prefix = format!("{reg_prefix}/{grp}");
            reg_nucs.push(load_nuclide_record_at_prefix(
                h5,
                manifest,
                &prefix,
                zai_expected,
            )?);
        }
        by_reg[r_idx] = Some(reg_nucs);
        any = true;
    }
    Ok(if any { Some(by_reg) } else { None })
}

/// Loads optional `/macro_tables/{region}/sph_factors` laid out `[r * g + g_idx]`,
/// defaulting absent regions to `1.0`.
fn load_sph_factors(
    h5: &Hdf5File,
    manifest: &Manifest,
    n_reg: usize,
    g: usize,
) -> Result<Option<Vec<f64>>, IoError> {
    let total = n_reg.checked_mul(g).ok_or_else(|| {
        IoError::InvalidInput("sph_factors n_reg * g overflow".to_string())
    })?;
    let mut sph_buf = vec![1.0_f64; total];
    let mut any_sph = false;
    for (r_idx, reg_id) in manifest.region_ids.iter().enumerate() {
        let sph_path = format!("/macro_tables/{reg_id}/sph_factors");
        if h5.exists(&sph_path)? {
            let vals = h5.read_f64_shaped(&sph_path, &[g])?;
            sph_buf[r_idx * g..(r_idx + 1) * g].copy_from_slice(&vals);
            any_sph = true;
        }
    }
    Ok(if any_sph { Some(sph_buf) } else { None })
}

/// Loads optional `/pin_recon/{region}/form_factors` 1D pin-power form factors.
fn load_pin_form_factors(
    h5: &Hdf5File,
    manifest: &Manifest,
) -> Result<Option<Vec<Option<Vec<f64>>>>, IoError> {
    let n_reg = manifest.region_ids.len();
    let mut by_reg = vec![None; n_reg];
    let mut any_pin = false;
    for (r_idx, reg_id) in manifest.region_ids.iter().enumerate() {
        let pin_path = format!("/pin_recon/{reg_id}/form_factors");
        if h5.exists(&pin_path)? {
            let (shape, vals) = h5.read_f64_vec(&pin_path)?;
            if shape.len() != 1 || vals.is_empty() {
                return Err(IoError::InvalidInput(format!(
                    "{pin_path} expected non-empty 1D array, got {shape:?}"
                )));
            }
            by_reg[r_idx] = Some(vals);
            any_pin = true;
        }
    }
    Ok(if any_pin { Some(by_reg) } else { None })
}

/// Loads, cryptographically verifies (`bundle_sha256`), normalizes, and validates a
/// `NuclearDataBundle` (schema `1.0.0`, `1.5.0`, or `2.0.0`) directory (`manifest.json` +
/// `bundle.h5`).
///
/// # Errors
/// Returns [`IoError::InvalidInput`] if JSON/HDF5 files are malformed or exceed size caps, or
/// [`IoError::Integrity`] if SHA-256 verification or `TOCTOU` file-identity checks fail.
pub fn load_bundle(bundle_dir: &Path) -> Result<NuclearDataBundle, IoError> {
    let _span = tracing::debug_span!(
        "load_bundle",
        dir = %bundle_dir.display()
    )
    .entered();
    let manifest_path = bundle_dir.join("manifest.json");
    let h5_path = bundle_dir.join("bundle.h5");
    let (manifest, cov_zais) = load_and_verify_manifest(&manifest_path)?;
    let h5 = open_verified_hdf5(&h5_path, &manifest.bundle_sha256)?;

    let g = manifest.num_groups;
    let n_reg = manifest.region_ids.len();
    let (inv_velocity_s_per_cm, escape_xs, decay_heat) =
        load_core_metadata(&h5, n_reg, g)?;

    let mut nuclides = Vec::with_capacity(manifest.nuclide_zais.len());
    for &zai_expected in &manifest.nuclide_zais {
        nuclides.push(load_nuclide_record(&h5, &manifest, zai_expected)?);
    }
    let sph_factors = load_sph_factors(&h5, &manifest, n_reg, g)?;
    let pin_recon = load_pin_form_factors(&h5, &manifest)?;
    let region_nuclides = load_region_nuclides(&h5, &manifest, n_reg)?;
    let covariances = cov_zais
        .iter()
        .map(|&zai| load_nuclide_covariance(&h5, zai, g))
        .collect::<Result<Vec<_>, _>>()?;

    let mut bundle = NuclearDataBundle::try_new_with_pin_recon(
        manifest,
        inv_velocity_s_per_cm,
        escape_xs,
        decay_heat,
        sph_factors,
        pin_recon,
        nuclides,
    )?;
    if let Some(reg_nucs) = region_nuclides {
        bundle = bundle.with_region_nuclides(reg_nucs)?;
    }
    Ok(bundle.with_covariances(covariances)?)
}

/// JSON DTO for a single hexagonal subassembly entry in a core map file.
#[derive(Serialize, Deserialize)]
struct AssemblyJson {
    index: usize,
    q: i32,
    r: i32,
    ring: usize,
    zone: String,
    region_id: String,
    orifice_zone: usize,
    cr_bank: String,
    n_pins: usize,
}

/// JSON DTO for a serialized [`CoreMap`] document.
#[derive(Serialize, Deserialize)]
struct CoreMapJson {
    schema_version: String,
    name: String,
    outer_ring: usize,
    pitch_cold_cm: f64,
    sector_120: bool,
    assemblies: Vec<AssemblyJson>,
}

/// Loads and validates a core map JSON file (`data/core_maps/superphenix_919.json`),
/// enforcing [`MAX_CORE_MAP_BYTES`] and supported `schema_version` (`1.0.0`, `1.5.0`, `2.0.0`).
///
/// # Errors
/// Returns `IoError::StdIo`, `IoError::Json`, `IoError::InvalidInput`, or `IoError::Data`
/// on file I/O, size-cap violation, JSON syntax, unsupported schema version, or inventory mismatch.
pub fn load_core_map(path: &Path) -> Result<CoreMap, IoError> {
    let mut bytes = Vec::new();
    let file = File::open(path)?;
    let max_bytes_u64 = usize_to_u64(MAX_CORE_MAP_BYTES)?;
    file.take(max_bytes_u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_CORE_MAP_BYTES {
        return Err(IoError::InvalidInput(format!(
            "core map '{}' (> {MAX_CORE_MAP_BYTES} bytes) exceeds size cap",
            path.display()
        )));
    }
    let dto: CoreMapJson = serde_json::from_slice(&bytes)?;
    if !matches!(dto.schema_version.as_str(), "1.0.0" | "1.5.0" | "2.0.0") {
        return Err(IoError::InvalidInput(format!(
            "unsupported CoreMap schema_version '{}' (expected '1.0.0', '1.5.0', or '2.0.0')",
            dto.schema_version
        )));
    }
    let mut assemblies = Vec::with_capacity(dto.assemblies.len());
    for a in dto.assemblies {
        assemblies.push(AssemblyEntry {
            index: a.index,
            q: a.q,
            r: a.r,
            ring: a.ring,
            zone: AssemblyZone::parse(&a.zone)?,
            region_id: a.region_id,
            orifice_zone: a.orifice_zone,
            cr_bank: ControlRodBank::parse(&a.cr_bank)?,
            n_pins: a.n_pins,
        });
    }
    let map = CoreMap {
        name: dto.name,
        outer_ring: dto.outer_ring,
        pitch_cold_cm: dto.pitch_cold_cm,
        sector_120: dto.sector_120,
        assemblies,
    };
    let _ = map.validate()?;
    Ok(map)
}

/// Canonical JSON text of a validated [`CoreMap`] (exactly what [`write_core_map_json`] writes,
/// trailing newline included), e.g. for a content digest that does not depend on where the map
/// came from.
///
/// # Errors
/// Returns `IoError::InvalidInput` if validation or serialization fails.
pub fn core_map_json_string(map: &CoreMap) -> Result<String, IoError> {
    let _ = map.validate()?;
    let dto = CoreMapJson {
        schema_version: "1.5.0".to_string(),
        name: map.name.clone(),
        outer_ring: map.outer_ring,
        pitch_cold_cm: map.pitch_cold_cm,
        sector_120: map.sector_120,
        assemblies: map
            .assemblies
            .iter()
            .map(|a| AssemblyJson {
                index: a.index,
                q: a.q,
                r: a.r,
                ring: a.ring,
                zone: a.zone.as_str().to_string(),
                region_id: a.region_id.clone(),
                orifice_zone: a.orifice_zone,
                cr_bank: a.cr_bank.as_str().to_string(),
                n_pins: a.n_pins,
            })
            .collect(),
    };
    let json = serde_json::to_string_pretty(&dto)?;
    Ok(format!("{json}\n"))
}

/// Serializes a validated [`CoreMap`] cleanly to JSON.
///
/// # Errors
/// Returns `IoError::Data`, `IoError::Json`, or `IoError::StdIo` if validation or file writing fails.
pub fn write_core_map_json(path: &Path, map: &CoreMap) -> Result<(), IoError> {
    let json = core_map_json_string(map)?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, json)?;
    Ok(())
}

/// JSON DTO for scorecard provenance metadata.
#[derive(Serialize)]
struct ProvenanceJson<'a> {
    git_sha: &'a str,
    bundle_sha256: &'a str,
    schema_version: &'a str,
    library_id: &'a str,
    njoy_version: &'a str,
    openmc_version: &'a str,
    host_hardware: &'a str,
    core_map_source: &'a str,
    core_map_sha256: &'a str,
}

/// JSON DTO for Superphénix startup validation metrics.
#[derive(Serialize)]
struct SpxStartupJson {
    n_assemblies: usize,
    n_cells_3d: usize,
    n_axial: usize,
    n_reconstructed_pins: usize,
    n_explicit_tdma_pins: usize,
    keff_conf1: f64,
    keff_conf2: f64,
    adjoint_mismatch_pcm: f64,
    sector120_mismatch_pcm: f64,
    beta_eff_pcm: f64,
    lambda_gen_s: f64,
    doppler_kd_pcm: f64,
    na_void_total_pcm: f64,
    na_void_ic_pcm: f64,
    csd_total_worth_pcm: f64,
    th_energy_bal_rel_err: f64,
    rb_flow_frac_pct: f64,
    t_fuel_avg_max_k: f64,
    t_fuel_peak_max_k: f64,
    t_clad_inner_peak_k: f64,
    t_na_out_max_k: f64,
    pin_recon_cons_err: f64,
    wall_time_s: f64,
    mesh_subdivision: String,
    cells_per_hex: usize,
    n_groups: usize,
}

/// JSON DTO for OECD burnup benchmark metrics.
#[derive(Serialize)]
struct OecdBurnupJson {
    n_steps: usize,
    final_burnup_gwd_thm: f64,
    keff_boc: f64,
    keff_eoc: f64,
    delta_rho_pcm: f64,
    br_boc: f64,
    br_eoc: f64,
    fissile_pu_change_pct: f64,
    wall_time_s: f64,
}

/// JSON DTO for control-rod withdrawal transient metrics.
#[derive(Serialize)]
struct CrwTransientJson {
    spx_nri_max_macro_dt_ms: f64,
    spx_nri_final_rel_power: f64,
    phenix_crw_aclp_peak_rel_power: f64,
    phenix_crw_no_aclp_peak_rel_power: f64,
    phenix_crw_aclp_dt_out_k: f64,
    phenix_crw_no_aclp_dt_out_k: f64,
    phenix_crw_peak_fuel_k: f64,
    phenix_crw_peak_clad_inner_k: f64,
    wall_time_s: f64,
}

/// Top-level JSON DTO serialized by [`write_scorecard_json`].
#[derive(Serialize)]
struct ScorecardJson<'a> {
    milestone: &'static str,
    provenance: ProvenanceJson<'a>,
    spx_startup: SpxStartupJson,
    oecd_burnup: OecdBurnupJson,
    crw_transient: CrwTransientJson,
    total_wall_time_s: f64,
}

/// Serializes the M7a reproducible validation [`BenchmarkScorecard`] to JSON.
///
/// # Errors
/// Returns `IoError::StdIo` or `IoError::Json` if directory creation, serialization, or writing fails.
pub fn write_scorecard_json(
    path: &Path,
    card: &BenchmarkScorecard,
) -> Result<(), IoError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let s = &card.spx_startup;
    let o = &card.oecd_burnup;
    let c = &card.crw_transient;
    let dto = ScorecardJson {
        milestone: "M7a-Tier1-v1.5",
        provenance: ProvenanceJson {
            git_sha: &card.provenance.git_sha,
            bundle_sha256: &card.provenance.bundle_sha256,
            schema_version: &card.provenance.schema_version,
            library_id: &card.provenance.library_id,
            njoy_version: &card.provenance.njoy_version,
            openmc_version: &card.provenance.openmc_version,
            host_hardware: &card.provenance.host_hardware,
            core_map_source: &card.provenance.core_map_source,
            core_map_sha256: &card.provenance.core_map_sha256,
        },
        spx_startup: SpxStartupJson {
            n_assemblies: s.n_assemblies,
            n_cells_3d: s.n_cells_3d,
            n_axial: s.n_axial,
            n_reconstructed_pins: s.n_reconstructed_pins,
            n_explicit_tdma_pins: s.n_explicit_tdma_pins,
            keff_conf1: s.keff_conf1,
            keff_conf2: s.keff_conf2,
            adjoint_mismatch_pcm: s.adjoint_mismatch_pcm,
            sector120_mismatch_pcm: s.sector120_mismatch_pcm,
            beta_eff_pcm: s.beta_eff_pcm,
            lambda_gen_s: s.lambda_gen_s,
            doppler_kd_pcm: s.doppler_kd_pcm,
            na_void_total_pcm: s.na_void_total_pcm,
            na_void_ic_pcm: s.na_void_ic_pcm,
            csd_total_worth_pcm: s.csd_total_worth_pcm,
            th_energy_bal_rel_err: s.th_energy_bal_rel_err,
            rb_flow_frac_pct: s.rb_flow_frac_pct,
            t_fuel_avg_max_k: s.t_fuel_avg_max_k,
            t_fuel_peak_max_k: s.t_fuel_peak_max_k,
            t_clad_inner_peak_k: s.t_clad_inner_peak_k,
            t_na_out_max_k: s.t_na_out_max_k,
            pin_recon_cons_err: s.pin_recon_cons_err,
            wall_time_s: s.wall_time_s,
            mesh_subdivision: s.mesh_subdivision.clone(),
            cells_per_hex: s.cells_per_hex,
            n_groups: s.n_groups,
        },
        oecd_burnup: OecdBurnupJson {
            n_steps: o.n_steps,
            final_burnup_gwd_thm: o.final_burnup_gwd_thm,
            keff_boc: o.keff_boc,
            keff_eoc: o.keff_eoc,
            delta_rho_pcm: o.delta_rho_pcm,
            br_boc: o.br_boc,
            br_eoc: o.br_eoc,
            fissile_pu_change_pct: o.fissile_pu_change_pct,
            wall_time_s: o.wall_time_s,
        },
        crw_transient: CrwTransientJson {
            spx_nri_max_macro_dt_ms: c.spx_nri_max_macro_dt_ms,
            spx_nri_final_rel_power: c.spx_nri_final_rel_power,
            phenix_crw_aclp_peak_rel_power: c.phenix_crw_aclp_peak_rel_power,
            phenix_crw_no_aclp_peak_rel_power: c.phenix_crw_no_aclp_peak_rel_power,
            phenix_crw_aclp_dt_out_k: c.phenix_crw_aclp_dt_out_k,
            phenix_crw_no_aclp_dt_out_k: c.phenix_crw_no_aclp_dt_out_k,
            phenix_crw_peak_fuel_k: c.phenix_crw_peak_fuel_k,
            phenix_crw_peak_clad_inner_k: c.phenix_crw_peak_clad_inner_k,
            wall_time_s: c.wall_time_s,
        },
        total_wall_time_s: card.total_wall_time_s,
    };
    let json = serde_json::to_string_pretty(&dto)?;
    fs::write(path, format!("{json}\n"))?;
    Ok(())
}

/// Parsed global `k_combined` and optional tally-1 per-bin score-0 statistics from an `OpenMC`
/// v18.2 (`0.15.x`) HDF5 statepoint archive.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenMcCoreStatepoint {
    /// Combined multiplication factor mean (`k_combined[0]`).
    pub k_combined: f64,
    /// Combined multiplication factor 1-sigma uncertainty (`k_combined[1]`).
    pub k_std: f64,
    /// Number of active realizations scored into tally `tally_id` (`0` if absent).
    pub n_realizations: u64,
    /// Score-0 mean tally per filter bin (`sum / n_realizations`).
    pub bin_means: Vec<f64>,
    /// Score-0 1-sigma sample standard deviation per filter bin.
    pub bin_stds: Vec<f64>,
}

/// Every score of one `OpenMC` tally: means and 1-sigma uncertainties laid out
/// `[bin * n_scores + score]`, with filter bins in `OpenMC` order (first filter slowest).
#[derive(Clone, Debug, PartialEq)]
pub struct OpenMcTally {
    /// Number of active realizations scored into the tally.
    pub n_realizations: u64,
    /// Product of the tally's filter bin counts.
    pub n_bins: usize,
    /// Number of scores per bin.
    pub n_scores: usize,
    /// Mean per `(bin, score)` (`sum / n_realizations`).
    pub means: Vec<f64>,
    /// 1-sigma standard deviation of the mean per `(bin, score)`.
    pub stds: Vec<f64>,
}

impl OpenMcTally {
    /// Mean of `score` in filter bin `bin`.
    #[must_use]
    pub fn mean(&self, bin: usize, score: usize) -> f64 {
        self.means[bin * self.n_scores + score]
    }

    /// 1-sigma uncertainty of `score` in filter bin `bin`.
    #[must_use]
    pub fn std(&self, bin: usize, score: usize) -> f64 {
        self.stds[bin * self.n_scores + score]
    }

    /// Checked mean of `score` in filter bin `bin`.
    #[must_use]
    pub fn get_mean(&self, bin: usize, score: usize) -> Option<f64> {
        let idx = bin.checked_mul(self.n_scores)?.checked_add(score)?;
        self.means.get(idx).copied()
    }

    /// Checked 1-sigma uncertainty of `score` in filter bin `bin`.
    #[must_use]
    pub fn get_std(&self, bin: usize, score: usize) -> Option<f64> {
        let idx = bin.checked_mul(self.n_scores)?.checked_add(score)?;
        self.stds.get(idx).copied()
    }
}

/// Computes `(mean, std)` from an `OpenMC` `(sum, sum_sq)` tally pair, rejecting non-finite
/// values or negative `sum_sq` instead of masking `NaN` variance via `f64::max`.
fn openmc_pair_mean_std(
    sum: f64,
    sum_sq: f64,
    n_real_u: u64,
    n_real_f: f64,
    tally_id: u32,
) -> Result<(f64, f64), IoError> {
    if !sum.is_finite() || !sum_sq.is_finite() || sum_sq < 0.0 {
        return Err(IoError::InvalidInput(format!(
            "OpenMC tally {tally_id} contains invalid (sum={sum}, sum_sq={sum_sq})"
        )));
    }
    let mean = sum / n_real_f;
    let std = if n_real_u > 1 {
        let raw_var = (sum_sq / n_real_f) - mean.powi(2);
        if !raw_var.is_finite() {
            return Err(IoError::InvalidInput(format!(
                "OpenMC tally {tally_id} variance overflowed ({raw_var})"
            )));
        }
        // Clamp tiny negative variance from catastrophic cancellation on constant scores.
        let var = if raw_var > 0.0 {
            raw_var / atome_kernel::cast::u64_to_f64(n_real_u - 1)
        } else {
            0.0
        };
        var.sqrt()
    } else {
        0.0
    };
    Ok((mean, std))
}

/// Reads every score of tally `tally_id` from an `OpenMC` v18.2 (`0.15.x`) HDF5 statepoint, plus
/// `k_combined`. Returns `Ok(None)` for the tally when the statepoint does not contain it.
///
/// # Errors
/// Returns [`IoError::Hdf5`] if the file cannot be opened or datasets are missing, or
/// [`IoError::InvalidInput`] if `/k_combined` or tally values are invalid/non-finite.
pub fn load_openmc_tally(
    path: &Path,
    tally_id: u32,
) -> Result<(f64, f64, Option<OpenMcTally>), IoError> {
    let _span = tracing::debug_span!(
        "load_openmc_tally",
        path = %path.display(),
        tally_id
    )
    .entered();
    let h5 = Hdf5File::open_readonly(path)?;
    let k_pair = h5.read_f64_shaped("/k_combined", &[2])?;
    let (k_combined, k_std) = (k_pair[0], k_pair[1]);
    if !k_combined.is_finite() || k_combined <= 0.0 || !k_std.is_finite() || k_std < 0.0 {
        return Err(IoError::InvalidInput(format!(
            "invalid OpenMC /k_combined values ({k_combined}, {k_std}) in '{}'",
            path.display()
        )));
    }
    let prefix = format!("/tallies/tally {tally_id}");
    let results_path = format!("{prefix}/results");
    let nreal_path = format!("{prefix}/n_realizations");
    if !h5.exists(&results_path)? || !h5.exists(&nreal_path)? {
        return Ok((k_combined, k_std, None));
    }
    let n_real_i = h5.read_i64_scalar(&nreal_path)?;
    let n_real_u = u64::try_from(n_real_i)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            IoError::InvalidInput(format!(
                "OpenMC tally {tally_id} has non-positive n_realizations ({n_real_i})"
            ))
        })?;
    let n_real_f = atome_kernel::cast::u64_to_f64(n_real_u);
    let (shape, raw) = h5.read_f64_vec(&results_path)?;
    if shape.len() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] != 2 {
        return Err(IoError::InvalidInput(format!(
            "OpenMC tally {tally_id} results shape {shape:?} must be [n_bins > 0, n_scores > 0, 2]"
        )));
    }
    let (n_bins, n_scores) = (shape[0], shape[1]);
    if !atome_kernel::hdf5_schema::validate_hdf5_openmc_tally_len(
        n_bins,
        n_scores,
        raw.len(),
    ) {
        return Err(IoError::InvalidInput(format!(
            "OpenMC tally {tally_id} buffer len {} does not match [{n_bins}, {n_scores}, 2]",
            raw.len()
        )));
    }
    let n_entries = n_bins.checked_mul(n_scores).ok_or_else(|| {
        IoError::InvalidInput(format!("OpenMC tally {tally_id} dimensions overflow"))
    })?;
    let mut means = Vec::with_capacity(n_entries);
    let mut stds = Vec::with_capacity(n_entries);
    for &[sum, sum_sq] in raw.as_chunks::<2>().0 {
        let (mean, std) =
            openmc_pair_mean_std(sum, sum_sq, n_real_u, n_real_f, tally_id)?;
        means.push(mean);
        stds.push(std);
    }
    Ok((
        k_combined,
        k_std,
        Some(OpenMcTally {
            n_realizations: n_real_u,
            n_bins,
            n_scores,
            means,
            stds,
        }),
    ))
}

/// Reads an `OpenMC` v18.2 (`0.15.x`) HDF5 statepoint (`k_combined` and optional `tally_id`
/// score-0 bin means and 1-sigma uncertainties).
///
/// # Errors
/// Returns [`IoError::Hdf5`] or [`IoError::InvalidInput`] if the file cannot be opened,
/// `/k_combined` is invalid, or tally datasets have malformed shapes or non-finite values.
pub fn load_openmc_core_statepoint(
    path: &Path,
    tally_id: u32,
) -> Result<OpenMcCoreStatepoint, IoError> {
    let (k_combined, k_std, tally_opt) = load_openmc_tally(path, tally_id)?;
    let (n_realizations, bin_means, bin_stds) = match tally_opt {
        None => (0, Vec::new(), Vec::new()),
        Some(t) => {
            let mut means = Vec::with_capacity(t.n_bins);
            let mut stds = Vec::with_capacity(t.n_bins);
            for b in 0..t.n_bins {
                means.push(t.mean(b, 0));
                stds.push(t.std(b, 0));
            }
            (t.n_realizations, means, stds)
        }
    };
    Ok(OpenMcCoreStatepoint {
        k_combined,
        k_std,
        n_realizations,
        bin_means,
        bin_stds,
    })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest_json(sigma0_grid_b: Vec<f64>) -> ManifestJson {
        ManifestJson {
            schema_version: "1.0.0".to_string(),
            library_id: "TEST".to_string(),
            sha256_provenance: "0".repeat(64),
            bundle_sha256: "0".repeat(64),
            njoy_version: "2016.78".to_string(),
            openmc_version: "0.15.0".to_string(),
            hdf5_version: "2.3.0".to_string(),
            energy_bounds_ev: vec![1.0e7, 1.0e5, 1.0e-5],
            num_groups: 2,
            delayed_group_count: 1,
            delayed_lambda_s_inv: vec![0.08],
            legendre_order_max: 3,
            allow_upscatter: false,
            temperature_grid_k: vec![300.0, 900.0],
            sigma0_grid_b,
            region_ids: vec!["core".to_string()],
            rx_names: vec!["total".to_string()],
            rx_ss_names: vec!["total".to_string()],
            nuclide_zais: vec![922_350],
            uq_covariance_zais: Vec::new(),
        }
    }

    #[test]
    fn oversize_manifest_is_rejected() {
        let dir = std::env::temp_dir().join("atome_io_oversize_manifest_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let big = vec![b' '; MAX_MANIFEST_BYTES + 1];
        std::fs::write(dir.join("manifest.json"), &big).unwrap();
        std::fs::write(dir.join("bundle.h5"), b"").unwrap();
        let err = load_bundle(&dir).unwrap_err();
        assert!(matches!(err, IoError::InvalidInput(_)), "got {err:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalize_manifest_reverses_descending_sigma0_and_rejects_non_monotonic() {
        let m =
            normalize_manifest(sample_manifest_json(vec![1.0e4, 1.0e2, 1.0])).unwrap();
        assert!(m.sigma0_was_reversed);
        assert_eq!(m.sigma0_grid_b_asc, vec![1.0, 1.0e2, 1.0e4]);
        assert!(m.ln_sigma0_grid_asc.windows(2).all(|w| w[0] < w[1]));

        let err = normalize_manifest(sample_manifest_json(vec![1.0, 1.0e4, 1.0e2]))
            .unwrap_err();
        assert!(matches!(err, IoError::InvalidInput(_)), "got {err:?}");
    }

    #[test]
    fn flip_s0_axis_is_involution() {
        let raw: Vec<f64> = (0..24).map(atome_kernel::cast::usize_to_f64).collect();
        let flipped = flip_s0_axis(&raw, 2, 2, 3, 2).unwrap();
        assert!(
            flipped
                .iter()
                .zip(&raw)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        );
        let double_flipped = flip_s0_axis(&flipped, 2, 2, 3, 2).unwrap();
        assert!(
            double_flipped
                .iter()
                .zip(&raw)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn unsafe_region_id_rejected_in_manifest_normalization() {
        let mut raw = sample_manifest_json(vec![1.0, 100.0]);
        raw.region_ids = vec!["bad/region".to_string()];
        let err = normalize_manifest(raw).unwrap_err();
        assert!(matches!(err, IoError::InvalidInput(_)), "got {err:?}");
    }

    #[test]
    fn oversize_legendre_order_rejected_in_manifest_normalization() {
        for bad in [MAX_LEGENDRE_ORDER + 1, usize::MAX] {
            let mut raw = sample_manifest_json(vec![1.0, 100.0]);
            raw.legendre_order_max = bad;
            let err = normalize_manifest(raw).unwrap_err();
            assert!(matches!(err, IoError::InvalidInput(_)), "got {err:?}");
        }
    }

    #[test]
    fn core_map_919_json_roundtrip_preserves_inventory() {
        let dir = std::env::temp_dir().join("atome_io_core_map_919_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("superphenix_919.json");

        let map = CoreMap::superphenix_919().unwrap();
        write_core_map_json(&path, &map).unwrap();
        let loaded = load_core_map(&path).unwrap();
        assert_eq!(loaded.assemblies.len(), 919);
        assert_eq!(
            loaded.validate().unwrap().total_fuel_and_blanket_pins(),
            117_493
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "test-helpers")]
    #[test]
    fn openmc_statepoint_reader_parses_k_and_tally_means_and_stds() {
        let dir = std::env::temp_dir().join("atome_io_openmc_sp_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("statepoint.10.h5");

        // 2 realizations of bin0 = [2.0, 4.0] (mean=3.0, std=1.0), bin1 = [5.0, 5.0] (mean=5.0, std=0.0).
        // Each bin has 2 scores; score 0 is read.
        let results = vec![
            6.0_f64, 20.0, 0.0, 0.0, // bin 0, scores 0..1
            10.0, 50.0, 1.0, 1.0, // bin 1, scores 0..1
        ];
        crate::hdf5::create_mock_openmc_sp(
            &path,
            crate::hdf5::MockOpenMcSp {
                k_mean: 1.00234,
                k_std: 0.00018,
                n_realizations: 2,
                tally_id: 1,
                results: &results,
                n_bins: 2,
                n_scores: 2,
            },
        )
        .unwrap();

        let sp = load_openmc_core_statepoint(&path, 1).unwrap();
        assert!((sp.k_combined - 1.00234).abs() < 1e-14);
        assert!((sp.k_std - 0.00018).abs() < 1e-14);
        assert_eq!(sp.n_realizations, 2);
        assert_eq!(sp.bin_means.len(), 2);
        assert!((sp.bin_means[0] - 3.0).abs() < 1e-14);
        assert!((sp.bin_stds[0] - 1.0).abs() < 1e-14);
        assert!((sp.bin_means[1] - 5.0).abs() < 1e-14);
        assert!(sp.bin_stds[1].abs() < 1e-14);

        let absent_tally = load_openmc_core_statepoint(&path, 9).unwrap();
        assert_eq!(absent_tally.n_realizations, 0);
        assert_eq!(absent_tally.bin_means, [0.0_f64; 0]);

        // Multi-score reader: every (bin, score) mean and std, absent tally -> None.
        let (k, k_std, t) = load_openmc_tally(&path, 1).unwrap();
        assert!((k - 1.00234).abs() < 1e-14 && (k_std - 0.00018).abs() < 1e-14);
        let t = t.unwrap();
        assert_eq!((t.n_realizations, t.n_bins, t.n_scores), (2, 2, 2));
        assert!((t.mean(0, 0) - 3.0).abs() < 1e-14 && (t.std(0, 0) - 1.0).abs() < 1e-14);
        assert!(t.mean(0, 1).abs() < 1e-14);
        assert!((t.mean(1, 1) - 0.5).abs() < 1e-14 && (t.std(1, 1) - 0.5).abs() < 1e-14);
        assert!(load_openmc_tally(&path, 9).unwrap().2.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "test-helpers")]
    #[test]
    fn openmc_mock_writer_and_reader_reject_bad_len_and_nan() {
        let dir = std::env::temp_dir().join("atome_io_openmc_sp_neg_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("statepoint_nan.h5");

        // Mismatched results buffer length must fail closed before entering C FFI.
        assert!(matches!(
            crate::hdf5::create_mock_openmc_sp(
                &path,
                crate::hdf5::MockOpenMcSp {
                    k_mean: 1.0,
                    k_std: 0.001,
                    n_realizations: 2,
                    tally_id: 1,
                    results: &[1.0, 2.0],
                    n_bins: 2,
                    n_scores: 2,
                },
            ),
            Err(IoError::InvalidInput(_))
        ));

        // NaN sum_sq must be rejected, not silently masked to std = 0.0.
        crate::hdf5::create_mock_openmc_sp(
            &path,
            crate::hdf5::MockOpenMcSp {
                k_mean: 1.0,
                k_std: 0.0001,
                n_realizations: 2,
                tally_id: 1,
                results: &[2.0, f64::NAN],
                n_bins: 1,
                n_scores: 1,
            },
        )
        .unwrap();
        assert!(matches!(
            load_openmc_tally(&path, 1),
            Err(IoError::InvalidInput(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn openmc_statepoint_reader_rejects_missing_file() {
        let missing = std::env::temp_dir().join("atome_io_nonexistent_sp_99999.h5");
        let err = load_openmc_core_statepoint(&missing, 1).unwrap_err();
        assert!(matches!(err, IoError::Hdf5(_)), "got {err:?}");
    }

    #[test]
    fn load_core_map_rejects_unsupported_schema_version() {
        let dir = std::env::temp_dir().join("atome_io_core_map_schema_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad_schema.json");
        let map = CoreMap::superphenix_919().unwrap();
        let bad_json = core_map_json_string(&map)
            .unwrap()
            .replace("\"1.5.0\"", "\"9.9.9\"");
        std::fs::write(&path, bad_json).unwrap();
        assert!(matches!(
            load_core_map(&path),
            Err(IoError::InvalidInput(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lfp_covariance_group_matches_service_a() {
        assert_eq!(nuclide_hdf5_group(9_900_001).unwrap(), "lfp/9900001");
        assert_eq!(nuclide_hdf5_group(942_390).unwrap(), "94_239_0");
    }
}
