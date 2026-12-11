//! JSON serialization and SHA-256 manifest sealing for M8b CPU-oracle parity fixtures.

use std::fs;
use std::path::{Path, PathBuf};

use atome_data::SolverErr;
use serde::Serialize;
use sha2::{Digest, Sha256};

/// Single golden parity suite entry recorded inside `manifest.json`.
#[derive(Clone, Debug, Serialize)]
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
#[derive(Clone, Debug, Serialize)]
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
#[derive(Clone, Debug, Serialize)]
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
#[derive(Clone, Debug, Serialize)]
pub struct SpmvOracleSuiteJson {
    /// Suite name.
    pub suite: String,
    /// Golden `SpMV` and preconditioner test cases.
    pub cases: Vec<SpmvCaseJson>,
}

/// Suite 2: Full 919-SA Superphénix steady `k_eff`, discrete adjoint `k_eff^+`, and 117,493 pins.
#[derive(Clone, Debug, Serialize)]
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
#[derive(Clone, Debug, Serialize)]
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
#[derive(Clone, Debug, Serialize)]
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

/// Suite 4: Single 271-pin MOX assembly thermal reference + M8a 546-subchannel parity slot.
#[derive(Clone, Debug, Serialize)]
pub struct M8aSingleSaOracleSuiteJson {
    /// Suite name.
    pub suite: String,
    /// Pins in a fissile MOX bundle (`271`).
    pub n_pins_bundle: usize,
    /// Active axial layers solved (`10`).
    pub n_axial: usize,
    /// Subassembly sodium mass flow rate `[kg/s]`.
    pub mdot_kg_s: f64,
    /// Total assembly thermal power `[W]`.
    pub total_power_w: f64,
    /// Total axial pressure drop `[Pa]`.
    pub delta_p_pa: f64,
    /// Axial average MOX fuel temperatures `[K]`.
    pub t_fuel_avg_k: Vec<f64>,
    /// Axial centerline peak MOX fuel temperatures `[K]`.
    pub t_fuel_max_k: Vec<f64>,
    /// Axial inner cladding surface temperatures `[K]`.
    pub t_clad_in_k: Vec<f64>,
    /// Axial outer cladding surface temperatures `[K]`.
    pub t_clad_out_k: Vec<f64>,
    /// Axial bulk liquid-sodium temperatures `[K]`.
    pub t_na_k: Vec<f64>,
    /// Schema status for M8a 546-subchannel expansion (`"pending_m8a_subchannel_model"`).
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
    /// Suite 4 (271-pin MOX assembly + M8a subchannel slot).
    pub m8a_slot: M8aSingleSaOracleSuiteJson,
}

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

fn write_json_and_hash<T: Serialize>(path: &Path, value: &T) -> Result<String, SolverErr> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| SolverErr::InvalidInput(format!("oracle json serialize: {e}")))?;
    fs::write(path, &bytes)
        .map_err(|e| SolverErr::InvalidInput(format!("oracle write {}: {e}", path.display())))?;
    Ok(sha256_hex_bytes(&bytes))
}

/// Writes all 4 CPU-oracle golden fixture suites and seals them into `manifest.json` with SHA-256.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if directory creation, serialization, or file writing fails.
pub fn write_cpu_oracle_dir(
    dir: &Path,
    artifacts: &CpuOracleArtifacts,
) -> Result<PathBuf, SolverErr> {
    fs::create_dir_all(dir)
        .map_err(|e| SolverErr::InvalidInput(format!("oracle mkdir {}: {e}", dir.display())))?;

    let spmv_file = "spmv_1g_33g_tri1.json";
    let spx_file = "spx_919_steady_pins.json";
    let cram_file = "cram16_batched_64zones.json";
    let m8a_file = "m8a_subchannel_slot.json";

    let spmv_sha = write_json_and_hash(&dir.join(spmv_file), &artifacts.spmv)?;
    let spx_sha = write_json_and_hash(&dir.join(spx_file), &artifacts.spx)?;
    let cram_sha = write_json_and_hash(&dir.join(cram_file), &artifacts.cram16)?;
    let m8a_sha = write_json_and_hash(&dir.join(m8a_file), &artifacts.m8a_slot)?;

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
                suite: artifacts.m8a_slot.suite.clone(),
                file: m8a_file.to_owned(),
                sha256: m8a_sha,
                tolerance_note: "max |dT| <= 1e-8 K; await M8a 546-subchannel expansion".to_owned(),
            },
        ],
    };

    let manifest_path = dir.join("manifest.json");
    let _ = write_json_and_hash(&manifest_path, &manifest)?;
    Ok(manifest_path)
}
