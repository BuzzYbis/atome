// SPDX-License-Identifier: MIT

//! JSON serialization and SHA-256 manifest sealing for M8b CPU-oracle parity fixtures.
//!
//! Writes and verifies four golden suites (`spmv_1g_33g_tri1`, `spx_919_steady_pins`,
//! `cram16_batched_64zones`, and `m8a_subchannel_slot`). Each suite file is hashed with
//! SHA-256 on write and recorded in `manifest.json`; [`read_cpu_oracle_dir`] recomputes
//! every digest before deserializing to reject tampered or mismatched fixtures.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};

use crate::IoError;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

// - structures section                                                               - //

/// Single golden parity suite entry recorded inside `manifest.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct OracleSuiteManifestEntry {
    /// Suite identifier (`spmv_1g_33g_tri1`, `spx_919_steady_pins`, etc.).
    pub suite: String,
    /// Relative JSON filename in the oracle directory.
    pub file: String,
    /// Cryptographic SHA-256 hex digest of the written suite file.
    pub sha256: String,
    /// Mathematical tolerance gate enforced when comparing GPU vs CPU oracle.
    pub tolerance_note: String,
}

/// Top-level SHA-256-sealed manifest for CPU-vs-GPU parity verification.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CpuOracleManifest {
    /// Oracle fixture schema version (`"1.0.0"`).
    pub schema_version: String,
    /// Generating command identifier (`atome-cli dump-oracle`).
    pub generator: String,
    /// Host CPU platform provenance string.
    pub host_hardware: String,
    /// Sealed golden fixture suites.
    pub suites: Vec<OracleSuiteManifestEntry>,
}

/// One `FVM-SP3` BSR matrix-vector and diagonal-preconditioner parity case (`i32` indices).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SpmvCaseJson {
    /// Case identifier (`1g_tri1_hexz` or `33g_ecco33_tri1_hexz`).
    pub name: String,
    /// Number of 2x2 BSR block rows/cells.
    pub n_cells: i32,
    /// Number of stored nonzero 2x2 blocks.
    pub nnz_blocks: i32,
    /// `cuSPARSE` `i32` row offset pointers (`len == n_cells + 1`).
    pub row_ptr: Vec<i32>,
    /// `cuSPARSE` `i32` block column indices (`len == nnz_blocks`).
    pub col_idx: Vec<i32>,
    /// Row-major `f64` BSR matrix blocks (`len == 4 * nnz_blocks`).
    pub values_f64: Vec<f64>,
    /// Narrowed `f32` diagonal-block inverse preconditioner entries (`len == 4 * n_cells`).
    pub diag_inv_f32: Vec<f32>,
    /// Deterministic FP64 probe vector (`len == 2 * n_cells`).
    pub x: Vec<f64>,
    /// Reference CPU matrix-vector product `y = A * x`.
    pub y_matvec_cpu: Vec<f64>,
    /// Reference CPU block-Jacobi preconditioner action `z = P^{-1} x`.
    pub z_jacobi_precond_cpu: Vec<f64>,
    /// Maximum relative `L_inf` tolerance expected on GPU (`1e-13` for FP64 `SpMV`).
    pub tol_rel_inf: f64,
}

/// Suite 1: `1G` & `33G` `Tri(1)` `FVM-SP3` `SpMV` + preconditioner parity fixtures.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SpmvOracleSuiteJson {
    /// Suite name.
    pub suite: String,
    /// Golden `SpMV` and preconditioner test cases.
    pub cases: Vec<SpmvCaseJson>,
}

/// Suite 2: Full 919-SA Superphénix steady `k_eff`, discrete adjoint `k_eff^+`, and 117,493 pins.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Spx919OracleSuiteJson {
    /// Suite name.
    pub suite: String,
    /// Total hexagonal subassemblies (`919`).
    pub n_assemblies: usize,
    /// Total reconstructed fuel + blanket pins (`117,493`).
    pub n_pins: usize,
    /// Forward `Conf1` effective multiplication factor.
    pub k_eff_conf1: f64,
    /// Discrete transposed adjoint `k_eff^+` on `Conf1`/`Conf2` reference.
    pub k_adj_conf1: f64,
    /// Absolute discrete adjoint mismatch `[pcm]`.
    pub adjoint_mismatch_pcm: f64,
    /// Effective delayed neutron fraction `[pcm]`.
    pub beta_eff_pcm: f64,
    /// Prompt neutron generation time `[s]`.
    pub lambda_gen_s: f64,
    /// Assembly thermal powers `[W]` (`len == 919`).
    pub sa_powers_w: Vec<f64>,
    /// Reconstructed fuel/blanket pin powers `[W]` (`len == 117,493`).
    pub pin_powers_w: Vec<f64>,
    /// Little-endian FP64 SHA-256 digest of `pin_powers_w`.
    pub pin_powers_sha256: String,
    /// Maximum pin-reconstruction energy conservation error.
    pub pin_recon_cons_err: f64,
    /// Multiplication factor parity tolerance (`1e-10`).
    pub tol_dk_eff: f64,
    /// Relative pin-power parity tolerance (`1e-8`).
    pub tol_pin_rel: f64,
    /// Radial mesh subdivision of the reference solve (`hex1`, `tri1`, ...): a GPU parity run
    /// must solve the same discretization.
    pub mesh_subdivision: String,
    /// Prism cells per hexagon and axial layer.
    pub cells_per_hex: usize,
    /// Axial layers.
    pub n_axial: usize,
    /// Total 3D cells.
    pub n_cells: usize,
    /// Energy groups.
    pub n_groups: usize,
    /// Nuclear-data library of the bundle used.
    pub library_id: String,
    /// SHA-256 of the core map's canonical JSON.
    pub core_map_sha256: String,
}

/// One burnup zone inside the 64-zone batched `CRAM-16` parity fixture.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CramZoneOracleJson {
    /// Zone index (`0..64`).
    pub zone_id: usize,
    /// Number of nuclides in the Bateman chain.
    pub n_rows: i32,
    /// Number of stored nonzero CSR entries in the chain matrix.
    pub nnz: i32,
    /// Depletion time step `[s]`.
    pub dt_s: f64,
    /// `cuSPARSE` `i32` CSR row pointers (`len == n_rows + 1`).
    pub row_ptr: Vec<i32>,
    /// `cuSPARSE` `i32` CSR column indices (`len == nnz`).
    pub col_idx: Vec<i32>,
    /// Matrix entries `A_z` (`len == nnz`).
    pub values: Vec<f64>,
    /// Initial nuclide inventory vector `N(0)`.
    pub n_init: Vec<f64>,
    /// Reference CPU `CRAM-16` `IPF` solution `N(dt)`.
    pub n_final_cpu: Vec<f64>,
    /// Relative total-atom conservation error on closed chain.
    pub closed_chain_atom_err: f64,
}

/// Suite 3: Batched 64-zone `CRAM-16` `IPF` golden parity fixtures.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Cram16OracleSuiteJson {
    /// Suite name.
    pub suite: String,
    /// CRAM order (`16`).
    pub order: u32,
    /// CRAM factorization form (`"IPF"`).
    pub form: String,
    /// Number of independent burnup zones (`64`).
    pub n_zones: usize,
    /// Maximum atom-balance conservation error across all zones (`< 1e-13`).
    pub max_closed_chain_atom_err: f64,
    /// Relative GPU parity tolerance (`1e-12`).
    pub tol_rel_diff: f64,
    /// Per-zone Bateman matrices and reference inventories.
    pub zones: Vec<CramZoneOracleJson>,
}

/// Suite 4: Single 271-pin MOX assembly thermal reference (`546` subchannels + `271` explicit pins).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SubchannelOracleSuiteJson {
    /// Suite name.
    pub suite: String,
    /// Pins in a fissile MOX bundle (`271`).
    pub n_pins_bundle: usize,
    /// Subchannels in a fissile MOX wire-wrapped bundle (`546`).
    pub n_subchannels: usize,
    /// Active axial layers solved (`10`).
    pub n_axial: usize,
    /// Subassembly sodium mass flow rate `[kg/s]`.
    pub mdot_kg_s: f64,
    /// Total assembly thermal power `[W]`.
    pub total_power_w: f64,
    /// Linear radial power tilt slope applied across flat-to-flat hexcan.
    pub pin_tilt_slope: f64,
    /// Cryptographic SHA-256 hex digest of the flat `i32` CSR subchannel & pin adjacency graphs.
    pub graph_csr_sha256: String,
    /// Total axial pressure drop `[Pa]`.
    pub delta_p_pa: f64,
    /// Cheng–Todreas subchannel velocity flow-split factors `[X_1, X_2, X_3]`.
    pub flow_split_x: [f64; 3],
    /// Turbulent wire-sweep mixing parameter `eps_1_star`.
    pub eps_1_star: f64,
    /// Directional perimeter wire-swirl parameter `C_1L`.
    pub c_1l: f64,
    /// Molecular sodium conduction shape factor `kappa_s`.
    pub kappa_s: f64,
    /// Per-subchannel sodium mass flow rates `[kg/s]` (`len == 546`).
    pub mdot_sub_kg_s: Vec<f64>,
    /// Outlet-plane sodium temperatures across all 546 subchannels `[K]` (`len == 546`).
    pub t_na_sub_out_k: Vec<f64>,
    /// Axial average MOX fuel temperatures across the 271 pins `[K]`.
    pub t_fuel_avg_k: Vec<f64>,
    /// Axial centerline peak MOX fuel temperatures across the 271 pins `[K]`.
    pub t_fuel_max_k: Vec<f64>,
    /// Axial peak inner cladding surface temperatures `[K]`.
    pub t_clad_in_k: Vec<f64>,
    /// Axial peak outer cladding surface temperatures `[K]`.
    pub t_clad_out_k: Vec<f64>,
    /// Axial mass-flow-weighted sodium temperatures across the 546 subchannels `[K]`.
    pub t_na_k: Vec<f64>,
    /// Per-pin peak fuel centerline temperature `[K]` (`len == 271`).
    pub t_fuel_max_pin_k: Vec<f64>,
    /// Per-pin peak inner cladding wall temperature `[K]` (`len == 271`).
    pub t_clad_in_max_pin_k: Vec<f64>,
    /// Outlet subchannel temperature spread `T_max - T_min` `[K]`.
    pub intra_bundle_dt_out_k: f64,
    /// Relative enthalpy conservation error across the 546-subchannel bundle.
    pub energy_balance_rel_err: f64,
    /// Schema status for M8a 546-subchannel expansion (`"verified_m8a_546_subchannel"`).
    pub subchannel_546_status: String,
    /// Maximum temperature parity tolerance `[K]`.
    pub tol_temp_k: f64,
}

/// Complete set of golden CPU-oracle payloads written by [`write_cpu_oracle_dir`].
#[derive(Clone, Debug)]
pub struct CpuOracleArtifacts {
    /// Generator label recorded in `manifest.json`.
    pub manifest_generator: String,
    /// Host CPU provenance string recorded in `manifest.json`.
    pub host_hardware: String,
    /// Suite 1 (`SpMV` & preconditioner).
    pub spmv: SpmvOracleSuiteJson,
    /// Suite 2 (919-SA Superphénix + 117,493 pins).
    pub spx: Spx919OracleSuiteJson,
    /// Suite 3 (64-zone batched `CRAM-16`).
    pub cram16: Cram16OracleSuiteJson,
    /// Suite 4 (271-pin MOX assembly + subchannel slot).
    pub subchannel_slot: SubchannelOracleSuiteJson,
}

// - functions section                                                                - //

/// Computes lowercase 64-character SHA-256 hex digest of an arbitrary byte slice.
#[must_use]
pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Streaming writer computing a SHA-256 digest while forwarding bytes to an inner `Write`.
struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish(mut self) -> Result<String, IoError> {
        self.inner.flush()?;
        let digest = self.hasher.finalize();
        let mut out = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        Ok(out)
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Rejects absolute paths, parent traversals (`..`), path separators, or NUL bytes in manifest
/// suite filenames so `dir.join(file)` can never escape `dir`.
fn validate_suite_filename(file: &str) -> Result<(), IoError> {
    if file.is_empty() || file.contains('/') || file.contains('\\') || file.contains('\0')
    {
        return Err(IoError::InvalidInput(format!(
            "unsafe oracle suite filename '{file}'"
        )));
    }
    let mut comps = Path::new(file).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(IoError::InvalidInput(format!(
            "unsafe oracle suite filename '{file}'"
        ))),
    }
}

/// Streams `value` as JSON directly to `path` via a buffered hashing writer (avoiding full-file
/// RAM buffering) and returns its lowercase SHA-256 hex digest.
fn write_json_and_hash<T: Serialize>(path: &Path, value: &T) -> Result<String, IoError> {
    let file = File::create(path)?;
    let mut writer = HashingWriter::new(BufWriter::with_capacity(65_536, file));
    serde_json::to_writer(&mut writer, value)?;
    writer.finish()
}

/// Writes all 4 CPU-oracle golden fixture suites and seals them into `manifest.json` with SHA-256.
///
/// # Errors
/// Returns [`IoError::StdIo`] or [`IoError::Json`] if directory creation, serialization, or file writing fails.
pub fn write_cpu_oracle_dir(
    dir: &Path,
    artifacts: &CpuOracleArtifacts,
) -> Result<PathBuf, IoError> {
    fs::create_dir_all(dir)?;

    let spmv_file = "spmv_1g_33g_tri1.json";
    let spx_file = "spx_919_steady_pins.json";
    let cram_file = "cram16_batched_64zones.json";
    let m8a_file = "m8a_subchannel_slot.json";

    let spmv_sha = write_json_and_hash(&dir.join(spmv_file), &artifacts.spmv)?;
    let spx_sha = write_json_and_hash(&dir.join(spx_file), &artifacts.spx)?;
    let cram_sha = write_json_and_hash(&dir.join(cram_file), &artifacts.cram16)?;
    let m8a_sha = write_json_and_hash(&dir.join(m8a_file), &artifacts.subchannel_slot)?;

    let manifest = CpuOracleManifest {
        schema_version: "1.0.0".to_owned(),
        generator: artifacts.manifest_generator.clone(),
        host_hardware: artifacts.host_hardware.clone(),
        suites: vec![
            OracleSuiteManifestEntry {
                suite: artifacts.spmv.suite.clone(),
                file: spmv_file.to_owned(),
                sha256: spmv_sha,
                tolerance_note: "||y_gpu - y_cpu||_inf / ||y_cpu||_inf <= 1e-13".to_owned(),
            },
            OracleSuiteManifestEntry {
                suite: artifacts.spx.suite.clone(),
                file: spx_file.to_owned(),
                sha256: spx_sha,
                tolerance_note: "|dk_eff| <= 1e-10; max |dP_pin|/P_pin <= 1e-8".to_owned(),
            },
            OracleSuiteManifestEntry {
                suite: artifacts.cram16.suite.clone(),
                file: cram_file.to_owned(),
                sha256: cram_sha,
                tolerance_note: "atom conservation < 1e-13; GPU rel diff <= 1e-12".to_owned(),
            },
            OracleSuiteManifestEntry {
                suite: artifacts.subchannel_slot.suite.clone(),
                file: m8a_file.to_owned(),
                sha256: m8a_sha,
                tolerance_note:
                    "max |dT| <= 1e-8 K across 546 subchannels & 271 pins; energy bal < 1e-12"
                        .to_owned(),
            },
        ],
    };

    let manifest_path = dir.join("manifest.json");
    let _ = write_json_and_hash(&manifest_path, &manifest)?;
    Ok(manifest_path)
}

/// Complete verified CPU-oracle fixture set loaded and SHA-256-checked from disk.
#[derive(Clone, Debug)]
pub struct LoadedCpuOracle {
    /// Parsed `manifest.json`.
    pub manifest: CpuOracleManifest,
    /// Suite 1: `1G` & `33G` `Tri(1)` `SpMV` + preconditioner cases.
    pub spmv: SpmvOracleSuiteJson,
    /// Suite 2: 919-SA Superphénix steady `k_eff`, discrete adjoint, and 117,493 pins.
    pub spx: Spx919OracleSuiteJson,
    /// Suite 3: 64-zone batched `CRAM-16` `IPF` fixtures.
    pub cram16: Cram16OracleSuiteJson,
    /// Suite 4: Single 271-pin MOX 546-subchannel thermal fixture.
    pub subchannel_slot: SubchannelOracleSuiteJson,
}

/// Reads one suite listed in `manifest`, rejecting unsafe filenames, missing entries, or
/// SHA-256 mismatches before JSON deserialization.
fn read_verified_suite<T: DeserializeOwned>(
    dir: &Path,
    manifest: &CpuOracleManifest,
    expected_suite: &str,
) -> Result<T, IoError> {
    let entry = manifest
        .suites
        .iter()
        .find(|s| s.suite == expected_suite)
        .ok_or_else(|| {
            IoError::InvalidInput(format!(
                "oracle manifest missing suite '{expected_suite}'"
            ))
        })?;
    validate_suite_filename(&entry.file)?;
    let path = dir.join(&entry.file);
    let bytes = fs::read(&path)?;
    let actual_sha = sha256_hex_bytes(&bytes);
    if actual_sha != entry.sha256 {
        return Err(IoError::Integrity(format!(
            "oracle SHA-256 mismatch for {}: expected {}, got {actual_sha}",
            entry.file, entry.sha256
        )));
    }
    Ok(serde_json::from_slice(&bytes)?)
}

/// Reads and SHA-256 verifies all 4 CPU-oracle suites from `dir/manifest.json`.
///
/// # Errors
/// Returns [`IoError::StdIo`], [`IoError::Json`], [`IoError::InvalidInput`], or
/// [`IoError::Integrity`] if any file is missing, unreadable, unsafe, malformed, or fails
/// SHA-256 verification against `manifest.json`.
pub fn read_cpu_oracle_dir(dir: &Path) -> Result<LoadedCpuOracle, IoError> {
    let manifest_bytes = fs::read(dir.join("manifest.json"))?;
    let manifest: CpuOracleManifest = serde_json::from_slice(&manifest_bytes)?;
    let spmv = read_verified_suite(dir, &manifest, "spmv_1g_33g_tri1")?;
    let spx = read_verified_suite(dir, &manifest, "spx_919_steady_pins")?;
    let cram16 = read_verified_suite(dir, &manifest, "cram16_batched_64zones")?;
    let subchannel_slot = read_verified_suite(dir, &manifest, "m8a_subchannel_slot")?;
    Ok(LoadedCpuOracle {
        manifest,
        spmv,
        spx,
        cram16,
        subchannel_slot,
    })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn oracle_manifest_roundtrip_detects_tampering() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("atome_io_oracle_test_{nanos}"));
        let art = CpuOracleArtifacts {
            manifest_generator: "test".to_owned(),
            host_hardware: "test-cpu".to_owned(),
            spmv: SpmvOracleSuiteJson {
                suite: "spmv_1g_33g_tri1".to_owned(),
                cases: Vec::new(),
            },
            spx: Spx919OracleSuiteJson {
                suite: "spx_919_steady_pins".to_owned(),
                n_assemblies: 1,
                n_pins: 1,
                k_eff_conf1: 1.0,
                k_adj_conf1: 1.0,
                adjoint_mismatch_pcm: 0.0,
                beta_eff_pcm: 350.0,
                lambda_gen_s: 4.0e-7,
                sa_powers_w: vec![1.0],
                pin_powers_w: vec![1.0],
                pin_powers_sha256: "00".to_owned(),
                pin_recon_cons_err: 0.0,
                tol_dk_eff: 1.0e-10,
                tol_pin_rel: 1.0e-8,
                mesh_subdivision: "hex1".to_owned(),
                cells_per_hex: 1,
                n_axial: 1,
                n_cells: 1,
                n_groups: 2,
                library_id: "test".to_owned(),
                core_map_sha256: "00".to_owned(),
            },
            cram16: Cram16OracleSuiteJson {
                suite: "cram16_batched_64zones".to_owned(),
                order: 16,
                form: "IPF".to_owned(),
                n_zones: 0,
                max_closed_chain_atom_err: 0.0,
                tol_rel_diff: 1.0e-12,
                zones: Vec::new(),
            },
            subchannel_slot: SubchannelOracleSuiteJson {
                suite: "m8a_subchannel_slot".to_owned(),
                n_pins_bundle: 271,
                n_subchannels: 546,
                n_axial: 1,
                mdot_kg_s: 42.7,
                total_power_w: 1.0,
                pin_tilt_slope: 0.2,
                graph_csr_sha256: "00".to_owned(),
                delta_p_pa: 1.0,
                flow_split_x: [1.0, 1.0, 1.0],
                eps_1_star: 0.02,
                c_1l: 0.1,
                kappa_s: 1.3,
                mdot_sub_kg_s: vec![42.7],
                t_na_sub_out_k: vec![700.0],
                t_fuel_avg_k: vec![1000.0],
                t_fuel_max_k: vec![1200.0],
                t_clad_in_k: vec![720.0],
                t_clad_out_k: vec![710.0],
                t_na_k: vec![700.0],
                t_fuel_max_pin_k: vec![1200.0],
                t_clad_in_max_pin_k: vec![720.0],
                intra_bundle_dt_out_k: 0.0,
                energy_balance_rel_err: 0.0,
                subchannel_546_status: "verified_m8a_546_subchannel".to_owned(),
                tol_temp_k: 1.0e-8,
            },
        };
        write_cpu_oracle_dir(&dir, &art).expect("write");
        let loaded = read_cpu_oracle_dir(&dir).expect("read verified");
        assert_eq!(loaded.spmv.suite, "spmv_1g_33g_tri1");

        fs::write(dir.join("spmv_1g_33g_tri1.json"), b"{\"tampered\":true}")
            .expect("tamper");
        assert!(matches!(
            read_cpu_oracle_dir(&dir),
            Err(IoError::Integrity(_))
        ));

        // Reject path traversal and absolute paths in manifest suite filenames.
        for evil in ["../outside.json", "/etc/passwd", "sub/file.json", ".."] {
            let mut bad_manifest = loaded.manifest.clone();
            bad_manifest.suites[0].file = evil.to_owned();
            fs::write(
                dir.join("manifest.json"),
                serde_json::to_vec(&bad_manifest).expect("serialize bad manifest"),
            )
            .expect("write bad manifest");
            assert!(
                matches!(read_cpu_oracle_dir(&dir), Err(IoError::InvalidInput(_))),
                "expected InvalidInput for traversal filename '{evil}'"
            );
        }
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
