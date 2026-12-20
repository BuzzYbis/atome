// SPDX-License-Identifier: MIT

//! Unified simulation precision presets (`fast | standard | fine | ultra | extreme`) and
//! per-milestone resolution / solver-tolerance overrides shared across CPU and CUDA backends.
//!
//! `SimPrecision` carries per-driver mesh, axial, burnup, and Krylov tolerances, plus helpers to
//! clamp GPU pin-shell counts to `GPU_MAX_PIN_SHELLS` and emit `precision_config.csv`.

use std::fs;
use std::io::Write;
use std::path::Path;

use atome_data::EigenTol;
use atome_mesh::HexSubdivision;

// - constants section                                                                - //

/// Maximum fuel + cladding shells supported by the GPU Tier 2b constant-register TDMA kernel.
pub(crate) const GPU_MAX_PIN_SHELLS: usize = 64;

// - enumerations section                                                             - //

/// Named simulation precision tier selectable via `--precision <tier>` or `PRECISION=<tier>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionTier {
    /// Lightweight smoke preset for unit tests and rapid iteration.
    Fast,
    /// Verified CPU default preset (`ATOME-REPORT-01` reference fidelity).
    Standard,
    /// High-precision CPU/GPU intermediate preset.
    Fine,
    /// Default GPU high-precision preset (`~1M` cells, `8,192` CRAM zones, `64`-shell pins).
    Ultra,
    /// Maximum research preset (`~1.6M` cells, `16,384` CRAM zones, `1e-14` criticality tol).
    Extreme,
}

impl PrecisionTier {
    // functions

    /// Parses a named precision tier case-insensitively.
    ///
    /// # Errors
    /// Returns an explanatory message if `s` is not a recognized tier name.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" => Ok(Self::Fast),
            "standard" | "std" => Ok(Self::Standard),
            "fine" => Ok(Self::Fine),
            "ultra" => Ok(Self::Ultra),
            "extreme" => Ok(Self::Extreme),
            other => Err(format!(
                "unsupported precision tier '{other}' (expected fast | standard | fine | ultra | extreme)"
            )),
        }
    }

    /// Canonical lowercase tier identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Standard => "standard",
            Self::Fine => "fine",
            Self::Ultra => "ultra",
            Self::Extreme => "extreme",
        }
    }
}

// - structures section                                                               - //

/// Unified precision, mesh, and solver-tolerance parameters spanning Milestones M2–M8b.
#[derive(Clone, Debug, PartialEq)]
pub struct SimPrecision {
    /// Selected base tier.
    pub tier: PrecisionTier,
    /// Neutronics forward/adjoint outer & inner tolerances.
    pub eigen_tol: EigenTol,
    /// Multiphysics TH convergence tolerance floor (`|Delta T|` scale `[K]`).
    pub th_tol: f64,
    /// Skip multi-GB `.vtu`/`.pvd` mesh serialization during automated report runs.
    pub skip_vtk: bool,

    // M2 viz_demo
    /// Planar triangle subdivision order `k` (`6*k^2` cells/hex) for `viz_demo` Hex-Z mesh.
    pub viz_hex_subdiv: usize,
    /// Axial layer count for `viz_demo` Hex-Z mesh.
    pub viz_hex_nz: usize,
    /// Radial ring count for `viz_demo` RZ mesh.
    pub viz_rz_nr: usize,
    /// Axial plane count for `viz_demo` RZ mesh.
    pub viz_rz_nz: usize,

    // M3 solve-eigen-demo
    /// Planar triangle subdivision order `k` for `eigen_demo` Hex-Z mesh.
    pub eigen_hex_subdiv: usize,
    /// Axial layer count for `eigen_demo` Hex-Z mesh.
    pub eigen_hex_nz: usize,

    // M4 deplete-demo
    /// Radial cell count for `deplete_demo` RZ mesh (commensurate with `5`).
    pub deplete_nr: usize,
    /// Axial cell count for `deplete_demo` RZ mesh (commensurate with `8`).
    pub deplete_nz: usize,
    /// Burnup step count across the `120` EFPD cycle.
    pub deplete_steps: usize,
    /// Use predictor-corrector LE/QI (`true`) vs. CE/LI (`false`).
    pub deplete_leqi: bool,

    // M5 th-demo & M6 kgh-bench
    /// Radial channel split `(n_ic, n_oc, n_rb)` for TH & KGH RZ rings.
    pub th_rings: (usize, usize, usize),
    /// Axial planes for TH & KGH channels.
    pub th_nz: usize,
    /// Pin radial shells `(n_fuel, n_clad)`.
    pub th_pin_shells: (usize, usize),

    // M6 transient-demo
    /// Radial rings for coupled transient RZ mesh.
    pub trans_nr: usize,
    /// Axial planes for coupled transient RZ mesh.
    pub trans_nz: usize,
    /// Pin radial shells `(n_fuel, n_clad)` for coupled transient mesh.
    pub trans_pin_shells: (usize, usize),
    /// Direct BDF-2 time steps over the `12 ms` prompt rod-ejection transient.
    pub trans_bdf2_steps: usize,

    // M7a spx-bench
    /// Planar assembly tessellation (`Hex1`, `Tri(1)`, `Tri(2)`).
    pub spx_subdiv: HexSubdivision,
    /// Total axial layers across the 5-zone Superphénix stack.
    pub spx_nz: usize,
    /// Number of points along the `21`-SCP control-rod S-curve sweep.
    pub spx_scurve_pts: usize,
    /// Pin radial shells `(n_fuel, n_clad)` for Superphénix pin TDMA.
    pub spx_pin_shells: (usize, usize),

    // M7a oecd-sfr-bench
    /// Radial cell count for OECD/NEA SFR RZ core (commensurate with `10` / `0.70`).
    pub oecd_nr: usize,
    /// Axial cell count for OECD/NEA SFR RZ core (commensurate with `20` / `0.15, 0.85`).
    pub oecd_nz: usize,
    /// Burnup step count for OECD/NEA SFR benchmark.
    pub oecd_steps: usize,

    // M7a phenix-crw-bench
    /// Radial rings for Phénix CRW transient RZ mesh.
    pub phenix_nr: usize,
    /// Axial planes for Phénix CRW transient RZ mesh.
    pub phenix_nz: usize,
    /// Pin radial shells `(n_fuel, n_clad)` for Phénix CRW mesh.
    pub phenix_pin_shells: (usize, usize),

    // M7b nem-cmfd-bench
    /// Reference axial planes for M7b axial convergence benchmark.
    pub m7b_conv_ref_nz: usize,
    /// Maximum tested axial layers in M7b convergence sweep.
    pub m7b_conv_max_nz: usize,
    /// Reference planar subdivision `Tri(k)` for M7b radial convergence oracle.
    pub m7b_conv_ref_tri: usize,
    /// Control-rod cusping sweep step increment in percent (`%`).
    pub m7b_cusp_step_pct: usize,
    /// Baseline 307-SA sector axial layers in M7b.
    pub m7b_sector_nz: usize,
    /// High-resolution 307-SA sector axial oracle layers in M7b.
    pub m7b_sector_ref_nz: usize,

    // M8a subchannel-bench
    /// Number of limiting MOX assemblies zoomed to 546 subchannels / 271 pins.
    pub m8a_nhot: usize,
    /// Axial planes for M8a Tier 2a subchannel solve.
    pub m8a_nz: usize,
    /// Pin radial shells `(n_fuel, n_clad)` for M8a Tier 2a pin TDMA.
    pub m8a_pin_shells: (usize, usize),

    // M8b gpu-kernels-bench
    /// Planar subdivision for M8b GPU `Conf1` neutronics core.
    pub m8b_subdiv: HexSubdivision,
    /// Axial layers for M8b GPU `Conf1` neutronics core.
    pub m8b_nz: usize,
    /// Batched GPU `CRAM-16` independent burnup zone count.
    pub m8b_cram_zones: usize,
    /// Axial planes for M8b GPU Tier 2b full-core subchannel TH.
    pub m8b_th_nz: usize,
    /// Pin radial shells `(n_fuel, n_clad)` for M8b GPU Tier 2b TH (`nf + nc <= 64`).
    pub m8b_th_pin_shells: (usize, usize),
    /// Solve both `358` MOX (`97,018` pins) AND `225` RB (`20,475` pins) in M8b Tier 2b TH.
    pub m8b_full_117k: bool,
}

impl Default for SimPrecision {
    fn default() -> Self {
        Self::from_tier(PrecisionTier::Standard)
    }
}

impl SimPrecision {
    // constructors

    /// Constructs the named preset for `tier`.
    #[must_use]
    pub fn from_tier(tier: PrecisionTier) -> Self {
        match tier {
            PrecisionTier::Fast => Self::preset_fast(),
            PrecisionTier::Standard => Self::preset_standard(),
            PrecisionTier::Fine => Self::preset_fine(),
            PrecisionTier::Ultra => Self::preset_ultra(),
            PrecisionTier::Extreme => Self::preset_extreme(),
        }
    }

    /// Lightweight `Fast` smoke preset.
    #[must_use]
    pub const fn fast() -> Self {
        Self::preset_fast()
    }

    /// Verified CPU default `Standard` preset.
    #[must_use]
    pub const fn standard() -> Self {
        Self::preset_standard()
    }

    /// High-precision `Fine` preset.
    #[must_use]
    pub const fn fine() -> Self {
        Self::preset_fine()
    }

    /// GPU high-precision `Ultra` preset.
    #[must_use]
    pub const fn ultra() -> Self {
        Self::preset_ultra()
    }

    /// Maximum-resolution `Extreme` preset.
    #[must_use]
    pub const fn extreme() -> Self {
        Self::preset_extreme()
    }

    /// Fast smoke-test preset with coarse meshes and relaxed `1e-8` criticality tolerance.
    const fn preset_fast() -> Self {
        Self {
            tier: PrecisionTier::Fast,
            eigen_tol: EigenTol {
                k_tol: 1.0e-8,
                flux_tol: 1.0e-7,
                fiss_tol: 1.0e-8,
                inner_floor: 1.0e-9,
            },
            th_tol: 1.0e-5,
            skip_vtk: false,
            viz_hex_subdiv: 2,
            viz_hex_nz: 4,
            viz_rz_nr: 16,
            viz_rz_nz: 16,
            eigen_hex_subdiv: 1,
            eigen_hex_nz: 6,
            deplete_nr: 10,
            deplete_nz: 8,
            deplete_steps: 4,
            deplete_leqi: false,
            th_rings: (4, 2, 2),
            th_nz: 8,
            th_pin_shells: (12, 4),
            trans_nr: 4,
            trans_nz: 6,
            trans_pin_shells: (12, 4),
            trans_bdf2_steps: 800,
            spx_subdiv: HexSubdivision::Hex1,
            spx_nz: 8,
            spx_scurve_pts: 3,
            spx_pin_shells: (10, 3),
            oecd_nr: 20,
            oecd_nz: 20,
            oecd_steps: 8,
            phenix_nr: 4,
            phenix_nz: 6,
            phenix_pin_shells: (12, 4),
            m7b_conv_ref_nz: 24,
            m7b_conv_max_nz: 8,
            m7b_conv_ref_tri: 1,
            m7b_cusp_step_pct: 25,
            m7b_sector_nz: 6,
            m7b_sector_ref_nz: 12,
            m8a_nhot: 2,
            m8a_nz: 8,
            m8a_pin_shells: (12, 4),
            m8b_subdiv: HexSubdivision::Hex1,
            m8b_nz: 8,
            m8b_cram_zones: 256,
            m8b_th_nz: 10,
            m8b_th_pin_shells: (12, 4),
            m8b_full_117k: false,
        }
    }

    /// Verified CPU default preset matching `ATOME-REPORT-01` reference fidelity (`1e-12` `k_tol`).
    const fn preset_standard() -> Self {
        Self {
            tier: PrecisionTier::Standard,
            eigen_tol: EigenTol {
                k_tol: 1.0e-12,
                flux_tol: 1.0e-11,
                fiss_tol: 1.0e-12,
                inner_floor: 1.0e-13,
            },
            th_tol: 1.0e-7,
            skip_vtk: false,
            viz_hex_subdiv: 8,
            viz_hex_nz: 120,
            viz_rz_nr: 80,
            viz_rz_nz: 160,
            eigen_hex_subdiv: 8,
            eigen_hex_nz: 120,
            deplete_nr: 100,
            deplete_nz: 100,
            deplete_steps: 120,
            deplete_leqi: true,
            th_rings: (10, 5, 5),
            th_nz: 400,
            th_pin_shells: (80, 24),
            trans_nr: 8,
            trans_nz: 20,
            trans_pin_shells: (32, 12),
            trans_bdf2_steps: 2400,
            spx_subdiv: HexSubdivision::Tri(1),
            spx_nz: 40,
            spx_scurve_pts: 11,
            spx_pin_shells: (24, 8),
            oecd_nr: 60,
            oecd_nz: 60,
            oecd_steps: 48,
            phenix_nr: 8,
            phenix_nz: 18,
            phenix_pin_shells: (32, 12),
            m7b_conv_ref_nz: 80,
            m7b_conv_max_nz: 20,
            m7b_conv_ref_tri: 3,
            m7b_cusp_step_pct: 2,
            m7b_sector_nz: 18,
            m7b_sector_ref_nz: 60,
            m8a_nhot: 7,
            m8a_nz: 16,
            m8a_pin_shells: (20, 8),
            m8b_subdiv: HexSubdivision::Hex1,
            m8b_nz: 18,
            m8b_cram_zones: 2048,
            m8b_th_nz: 20,
            m8b_th_pin_shells: (20, 8),
            m8b_full_117k: false,
        }
    }

    /// High-resolution CPU/GPU intermediate preset enabling full `117k` pin reconstruction.
    const fn preset_fine() -> Self {
        Self {
            tier: PrecisionTier::Fine,
            eigen_tol: EigenTol {
                k_tol: 1.0e-12,
                flux_tol: 1.0e-11,
                fiss_tol: 1.0e-12,
                inner_floor: 1.0e-13,
            },
            th_tol: 1.0e-7,
            skip_vtk: false,
            viz_hex_subdiv: 10,
            viz_hex_nz: 160,
            viz_rz_nr: 120,
            viz_rz_nz: 240,
            eigen_hex_subdiv: 10,
            eigen_hex_nz: 160,
            deplete_nr: 160,
            deplete_nz: 160,
            deplete_steps: 160,
            deplete_leqi: true,
            th_rings: (14, 7, 7),
            th_nz: 600,
            th_pin_shells: (96, 32),
            trans_nr: 10,
            trans_nz: 24,
            trans_pin_shells: (40, 14),
            trans_bdf2_steps: 3000,
            spx_subdiv: HexSubdivision::Tri(1),
            spx_nz: 60,
            spx_scurve_pts: 21,
            spx_pin_shells: (32, 12),
            oecd_nr: 80,
            oecd_nz: 80,
            oecd_steps: 73,
            phenix_nr: 10,
            phenix_nz: 24,
            phenix_pin_shells: (40, 14),
            m7b_conv_ref_nz: 100,
            m7b_conv_max_nz: 25,
            m7b_conv_ref_tri: 3,
            m7b_cusp_step_pct: 1,
            m7b_sector_nz: 20,
            m7b_sector_ref_nz: 60,
            m8a_nhot: 13,
            m8a_nz: 24,
            m8a_pin_shells: (32, 12),
            m8b_subdiv: HexSubdivision::Tri(1),
            m8b_nz: 40,
            m8b_cram_zones: 4096,
            m8b_th_nz: 30,
            m8b_th_pin_shells: (30, 10),
            m8b_full_117k: true,
        }
    }

    /// Default GPU high-precision preset (`Tri(2)` `M8b`, `8,192` `CRAM` zones, `1e-13` `k_tol`).
    const fn preset_ultra() -> Self {
        Self {
            tier: PrecisionTier::Ultra,
            eigen_tol: EigenTol {
                k_tol: 1.0e-13,
                flux_tol: 1.0e-12,
                fiss_tol: 1.0e-12,
                inner_floor: 1.0e-14,
            },
            th_tol: 1.0e-8,
            skip_vtk: false,
            viz_hex_subdiv: 12,
            viz_hex_nz: 180,
            viz_rz_nr: 200,
            viz_rz_nz: 400,
            eigen_hex_subdiv: 12,
            eigen_hex_nz: 180,
            deplete_nr: 160,
            deplete_nz: 160,
            deplete_steps: 240,
            deplete_leqi: true,
            th_rings: (20, 10, 10),
            th_nz: 800,
            th_pin_shells: (128, 32),
            trans_nr: 12,
            trans_nz: 32,
            trans_pin_shells: (48, 16),
            trans_bdf2_steps: 3600,
            spx_subdiv: HexSubdivision::Tri(2),
            spx_nz: 40,
            spx_scurve_pts: 21,
            spx_pin_shells: (48, 16),
            oecd_nr: 100,
            oecd_nz: 100,
            oecd_steps: 120,
            phenix_nr: 12,
            phenix_nz: 30,
            phenix_pin_shells: (48, 16),
            m7b_conv_ref_nz: 100,
            m7b_conv_max_nz: 25,
            m7b_conv_ref_tri: 3,
            m7b_cusp_step_pct: 1,
            m7b_sector_nz: 20,
            m7b_sector_ref_nz: 80,
            m8a_nhot: 19,
            m8a_nz: 40,
            m8a_pin_shells: (48, 16),
            m8b_subdiv: HexSubdivision::Tri(2),
            m8b_nz: 40,
            m8b_cram_zones: 8192,
            m8b_th_nz: 40,
            m8b_th_pin_shells: (48, 16),
            m8b_full_117k: true,
        }
    }

    /// Maximum research preset (`16,384` `CRAM` zones, `1e-14` `k_tol`, `1e-9` `th_tol`).
    const fn preset_extreme() -> Self {
        Self {
            tier: PrecisionTier::Extreme,
            eigen_tol: EigenTol {
                k_tol: 1.0e-14,
                flux_tol: 1.0e-12,
                fiss_tol: 1.0e-12,
                inner_floor: 1.0e-14,
            },
            th_tol: 1.0e-9,
            skip_vtk: false,
            viz_hex_subdiv: 14,
            viz_hex_nz: 200,
            viz_rz_nr: 250,
            viz_rz_nz: 500,
            eigen_hex_subdiv: 14,
            eigen_hex_nz: 200,
            deplete_nr: 200,
            deplete_nz: 200,
            deplete_steps: 360,
            deplete_leqi: true,
            th_rings: (24, 12, 12),
            th_nz: 1000,
            th_pin_shells: (160, 40),
            trans_nr: 16,
            trans_nz: 40,
            trans_pin_shells: (64, 16),
            trans_bdf2_steps: 4800,
            spx_subdiv: HexSubdivision::Tri(2),
            spx_nz: 60,
            spx_scurve_pts: 21,
            spx_pin_shells: (48, 16),
            oecd_nr: 140,
            oecd_nz: 140,
            oecd_steps: 180,
            phenix_nr: 16,
            phenix_nz: 36,
            phenix_pin_shells: (64, 16),
            m7b_conv_ref_nz: 120,
            m7b_conv_max_nz: 30,
            m7b_conv_ref_tri: 4,
            m7b_cusp_step_pct: 1,
            m7b_sector_nz: 40,
            m7b_sector_ref_nz: 80,
            m8a_nhot: 37,
            m8a_nz: 60,
            m8a_pin_shells: (48, 16),
            m8b_subdiv: HexSubdivision::Tri(2),
            m8b_nz: 60,
            m8b_cram_zones: 16384,
            m8b_th_nz: 60,
            m8b_th_pin_shells: (48, 16),
            m8b_full_117k: true,
        }
    }

    // functions

    /// Returns `(subdiv, nz)` for `spx-bench` / `gpu-kernels-bench`, automatically capping `Tri(2)` to
    /// `Tri(1) x 40L` when `n_groups >= 16` (e.g., `ECCO-33`) so all 33 BSR groups remain resident
    /// (`~1.75 GiB <= MAX_RESIDENT_BSR_BYTES`) inside the `6 GiB` single-core VRAM budget.
    #[must_use]
    pub const fn effective_spx_grid(&self, n_groups: usize) -> (HexSubdivision, usize) {
        if n_groups >= 16 && matches!(self.spx_subdiv, HexSubdivision::Tri(k) if k >= 2) {
            (HexSubdivision::Tri(1), 40)
        } else {
            (self.spx_subdiv, self.spx_nz)
        }
    }

    /// Same `33`-group `< 6 GiB` VRAM cap (`Tri(1) x 40L`) applied to `m8b_subdiv` / `m8b_nz`.
    #[must_use]
    pub const fn effective_m8b_grid(&self, n_groups: usize) -> (HexSubdivision, usize) {
        if n_groups >= 16 && matches!(self.m8b_subdiv, HexSubdivision::Tri(k) if k >= 2) {
            (HexSubdivision::Tri(1), 40)
        } else {
            (self.m8b_subdiv, self.m8b_nz)
        }
    }

    /// Clamps GPU Tier 2b pin shells `(nf, nc)` strictly to `nf + nc <= 64` (`ATOME_MAX_NR`).
    #[must_use]
    pub fn clamped_gpu_pin_shells(&self) -> (usize, usize) {
        clamp_gpu_shells(self.m8b_th_pin_shells)
    }

    /// Applies an axial plane override across Hex/RZ/TH milestones cleanly.
    pub fn apply_nz_override(&mut self, nz: usize) {
        let nz_safe = nz.max(4);
        self.viz_hex_nz = nz_safe;
        self.eigen_hex_nz = nz_safe;
        self.deplete_nz = nz_safe.div_ceil(8).max(1) * 8;
        self.th_nz = nz_safe;
        self.trans_nz = nz_safe;
        self.spx_nz = nz_safe;
        self.oecd_nz = nz_safe.div_ceil(20).max(1) * 20;
        self.phenix_nz = nz_safe;
        self.m8a_nz = nz_safe;
        self.m8b_nz = nz_safe;
        self.m8b_th_nz = nz_safe;
    }

    /// Applies a hexagonal subdivision override (`hex1 | tri1 | tri2 | N`).
    ///
    /// # Errors
    /// Returns an error string if `spec` cannot be parsed or `N == 0`.
    pub fn apply_subdiv_override(&mut self, spec: &str) -> Result<(), String> {
        let low = spec.trim().to_ascii_lowercase();
        match low.as_str() {
            "hex1" => {
                self.spx_subdiv = HexSubdivision::Hex1;
                self.m8b_subdiv = HexSubdivision::Hex1;
                self.viz_hex_subdiv = 1;
                self.eigen_hex_subdiv = 1;
            }
            "tri1" => {
                self.spx_subdiv = HexSubdivision::Tri(1);
                self.m8b_subdiv = HexSubdivision::Tri(1);
                self.viz_hex_subdiv = 1;
                self.eigen_hex_subdiv = 1;
            }
            "tri2" => {
                self.spx_subdiv = HexSubdivision::Tri(2);
                self.m8b_subdiv = HexSubdivision::Tri(2);
                self.viz_hex_subdiv = 2;
                self.eigen_hex_subdiv = 2;
            }
            _ => {
                let k = low.parse::<usize>().map_err(|_| {
                    format!(
                        "invalid subdivision '{spec}' (expected hex1 | tri1 | tri2 | <N>)"
                    )
                })?;
                if k == 0 {
                    return Err("subdivision N must be >= 1".to_owned());
                }
                self.spx_subdiv = HexSubdivision::Tri(k);
                self.m8b_subdiv = HexSubdivision::Tri(k);
                self.viz_hex_subdiv = k;
                self.eigen_hex_subdiv = k;
            }
        }
        Ok(())
    }

    /// Applies a pin radial shell override `(n_fuel, n_clad)`.
    ///
    /// # Errors
    /// Returns an error if either shell count is zero.
    pub fn apply_pin_shells_override(
        &mut self,
        nf: usize,
        nc: usize,
    ) -> Result<(), String> {
        if nf == 0 || nc == 0 {
            return Err(format!("pin shell counts ({nf}, {nc}) must be >= 1"));
        }
        self.th_pin_shells = (nf, nc);
        self.trans_pin_shells = (nf, nc);
        self.spx_pin_shells = (nf, nc);
        self.phenix_pin_shells = (nf, nc);
        self.m8a_pin_shells = (nf, nc);
        self.m8b_th_pin_shells = clamp_gpu_shells((nf, nc));
        Ok(())
    }
}

// - functions section                                                                - //

/// Clamps `(n_fuel, n_clad)` so `n_fuel + n_clad <= GPU_MAX_PIN_SHELLS` (`64`).
#[must_use]
pub(crate) fn clamp_gpu_shells(shells: (usize, usize)) -> (usize, usize) {
    let nf = shells.0.max(1);
    let nc = shells.1.max(1);
    if nf + nc <= GPU_MAX_PIN_SHELLS {
        return (nf, nc);
    }
    let nc_clamped = nc.min(16).clamp(1, GPU_MAX_PIN_SHELLS - 1);
    let nf_clamped = (GPU_MAX_PIN_SHELLS - nc_clamped).max(1);
    (nf_clamped, nc_clamped)
}

/// Canonical string label for [`HexSubdivision`].
#[must_use]
pub(crate) fn subdiv_label(s: HexSubdivision) -> String {
    match s {
        HexSubdivision::Hex1 => "Hex1".to_owned(),
        HexSubdivision::Tri(k) => format!("Tri({k})"),
    }
}

/// Consumes the next CLI token after `flag` and advances `i` by 2.
fn next_val<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
) -> Result<&'a str, String> {
    let Some(val) = args.get(*i + 1) else {
        return Err(format!("{flag} requires an argument"));
    };
    *i += 2;
    Ok(val.as_str())
}

/// Parses a CLI integer flag enforcing `>= min`.
fn parse_usize_flag(
    args: &[String],
    i: &mut usize,
    flag: &str,
    min: usize,
) -> Result<usize, String> {
    let raw = next_val(args, i, flag)?;
    let v = raw
        .parse::<usize>()
        .map_err(|_| format!("{flag} expects a positive integer, got '{raw}'"))?;
    if v < min {
        return Err(format!("{flag} requires >= {min}, got {v}"));
    }
    Ok(v)
}

/// Parses a strictly positive, finite `f64` tolerance flag.
fn parse_pos_f64_flag(args: &[String], i: &mut usize, flag: &str) -> Result<f64, String> {
    let raw = next_val(args, i, flag)?;
    let v = raw
        .parse::<f64>()
        .map_err(|_| format!("{flag} expects a floating-point tolerance, got '{raw}'"))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{flag} must be finite and > 0, got '{raw}'"));
    }
    Ok(v)
}

/// Handles numeric mesh/shell override flags (`--hex-subdiv`, `--nz`, `--rz-nr`, `--rz-nz`, `--pin-shells`).
/// Returns `Ok(true)` if `arg` matched, `Ok(false)` to let callers handle other flags.
fn parse_precision_numeric_flag(
    arg: &str,
    args: &[String],
    i: &mut usize,
    prec: &mut SimPrecision,
) -> Result<bool, String> {
    match arg {
        "--hex-subdiv" => {
            let k = parse_usize_flag(args, i, "--hex-subdiv", 1)?;
            prec.viz_hex_subdiv = k;
            prec.eigen_hex_subdiv = k;
            prec.spx_subdiv = HexSubdivision::Tri(k);
            prec.m8b_subdiv = HexSubdivision::Tri(k);
            Ok(true)
        }
        "--nz" => {
            let nz = parse_usize_flag(args, i, "--nz", 4)?;
            prec.apply_nz_override(nz);
            Ok(true)
        }
        "--rz-nr" => {
            let nr = parse_usize_flag(args, i, "--rz-nr", 4)?;
            prec.viz_rz_nr = nr;
            // Round up so depletion (5-wide) and OECD (10-wide) radial zone boundaries stay aligned.
            prec.deplete_nr = nr.div_ceil(5).max(2) * 5;
            prec.oecd_nr = nr.div_ceil(10).max(1) * 10;
            Ok(true)
        }
        "--rz-nz" => {
            let nz = parse_usize_flag(args, i, "--rz-nz", 4)?;
            prec.viz_rz_nz = nz;
            // Round up so depletion (8-high) and OECD (20-high) axial zone boundaries stay aligned.
            prec.deplete_nz = nz.div_ceil(8).max(1) * 8;
            prec.oecd_nz = nz.div_ceil(20).max(1) * 20;
            Ok(true)
        }
        "--pin-shells" => {
            let raw = next_val(args, i, "--pin-shells")?;
            let (a, b) = raw
                .split_once(',')
                .ok_or_else(|| format!("--pin-shells expects NF,NC, got '{raw}'"))?;
            let nf = a
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid NF in --pin-shells '{raw}'"))?;
            let nc = b
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid NC in --pin-shells '{raw}'"))?;
            prec.apply_pin_shells_override(nf, nc)?;
            Ok(true)
        }
        "--burnup-steps" => {
            let s = parse_usize_flag(args, i, "--burnup-steps", 4)?;
            prec.deplete_steps = s.div_ceil(4).max(1) * 4;
            prec.oecd_steps = s;
            Ok(true)
        }
        "--transient-steps" => {
            prec.trans_bdf2_steps = parse_usize_flag(args, i, "--transient-steps", 100)?;
            Ok(true)
        }
        "--scurve-points" => {
            prec.spx_scurve_pts = parse_usize_flag(args, i, "--scurve-points", 3)?;
            Ok(true)
        }
        "--nhot" => {
            prec.m8a_nhot = parse_usize_flag(args, i, "--nhot", 1)?.min(358);
            Ok(true)
        }
        "--cram-zones" => {
            prec.m8b_cram_zones = parse_usize_flag(args, i, "--cram-zones", 1)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Parses one precision flag at `args[*i]` into `prec`, returning `Ok(true)` if consumed or
/// `Ok(false)` if `args[*i]` is not a precision flag.
///
/// # Errors
/// Returns an error message on invalid flag syntax or out-of-range values.
pub(crate) fn parse_precision_flag(
    args: &[String],
    i: &mut usize,
    prec: &mut SimPrecision,
) -> Result<bool, String> {
    let Some(arg) = args.get(*i).map(String::as_str) else {
        return Ok(false);
    };
    match arg {
        "--precision" => {
            let tier = PrecisionTier::parse(next_val(args, i, "--precision")?)?;
            let skip = prec.skip_vtk;
            *prec = SimPrecision::from_tier(tier);
            prec.skip_vtk = skip;
            Ok(true)
        }
        "--fast" => {
            let skip = prec.skip_vtk;
            *prec = SimPrecision::fast();
            prec.skip_vtk = skip;
            *i += 1;
            Ok(true)
        }
        "--subdivision" => {
            let s = next_val(args, i, "--subdivision")?;
            prec.apply_subdiv_override(s)?;
            Ok(true)
        }
        "--tol" => {
            let tier = crate::benchmarks::cpu_drivers::SolverTolTier::parse(next_val(
                args, i, "--tol",
            )?)?;
            prec.eigen_tol = tier.eigen_tol();
            Ok(true)
        }
        "--k-tol" => {
            prec.eigen_tol.k_tol = parse_pos_f64_flag(args, i, "--k-tol")?;
            Ok(true)
        }
        "--flux-tol" => {
            prec.eigen_tol.flux_tol = parse_pos_f64_flag(args, i, "--flux-tol")?;
            Ok(true)
        }
        "--fiss-tol" => {
            prec.eigen_tol.fiss_tol = parse_pos_f64_flag(args, i, "--fiss-tol")?;
            Ok(true)
        }
        "--th-tol" => {
            prec.th_tol = parse_pos_f64_flag(args, i, "--th-tol")?;
            Ok(true)
        }
        "--skip-vtk" => {
            prec.skip_vtk = true;
            *i += 1;
            Ok(true)
        }
        "--full-117k" => {
            prec.m8b_full_117k = true;
            *i += 1;
            Ok(true)
        }
        other => parse_precision_numeric_flag(other, args, i, prec),
    }
}

/// Writes `precision_config.csv` (`parameter,value`) summarizing all resolved precision settings.
///
/// # Errors
/// Returns an error if creating parent directories or writing the CSV fails.
pub(crate) fn write_precision_config_csv(
    path: &Path,
    prec: &SimPrecision,
) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir precision csv: {e}"))?;
    }
    let mut f =
        fs::File::create(path).map_err(|e| format!("create precision csv: {e}"))?;
    let gpu_shells = prec.clamped_gpu_pin_shells();
    let rows = [
        ("tier", prec.tier.as_str().to_owned()),
        ("k_tol", format!("{:.3e}", prec.eigen_tol.k_tol)),
        ("flux_tol", format!("{:.3e}", prec.eigen_tol.flux_tol)),
        ("fiss_tol", format!("{:.3e}", prec.eigen_tol.fiss_tol)),
        ("inner_floor", format!("{:.3e}", prec.eigen_tol.inner_floor)),
        ("th_tol_k", format!("{:.3e}", prec.th_tol)),
        (
            "m2_viz_hexz",
            format!("Tri({})x{}", prec.viz_hex_subdiv, prec.viz_hex_nz),
        ),
        (
            "m2_viz_rz",
            format!("{}x{}", prec.viz_rz_nr, prec.viz_rz_nz),
        ),
        (
            "m3_eigen_hexz",
            format!("Tri({})x{}", prec.eigen_hex_subdiv, prec.eigen_hex_nz),
        ),
        (
            "m4_deplete",
            format!(
                "{}x{}x{}_{}",
                prec.deplete_nr,
                prec.deplete_nz,
                prec.deplete_steps,
                if prec.deplete_leqi { "LEQI" } else { "CELI" }
            ),
        ),
        (
            "m5_th_rz",
            format!(
                "({}+{}+{})x{} ({}+{}sh)",
                prec.th_rings.0,
                prec.th_rings.1,
                prec.th_rings.2,
                prec.th_nz,
                prec.th_pin_shells.0,
                prec.th_pin_shells.1
            ),
        ),
        (
            "m6_transient",
            format!(
                "{}x{}_steps={}",
                prec.trans_nr, prec.trans_nz, prec.trans_bdf2_steps
            ),
        ),
        (
            "m7a_spx",
            format!(
                "{}x{}_scurve={}",
                subdiv_label(prec.spx_subdiv),
                prec.spx_nz,
                prec.spx_scurve_pts
            ),
        ),
        (
            "m7a_oecd",
            format!("{}x{}x{}", prec.oecd_nr, prec.oecd_nz, prec.oecd_steps),
        ),
        (
            "m7b_nem",
            format!(
                "ref_tri={} sector={}L/{}L cusp={}%",
                prec.m7b_conv_ref_tri,
                prec.m7b_sector_nz,
                prec.m7b_sector_ref_nz,
                prec.m7b_cusp_step_pct
            ),
        ),
        (
            "m8a_subchannel",
            format!(
                "nhot={} nz={} shells({}+{})",
                prec.m8a_nhot, prec.m8a_nz, prec.m8a_pin_shells.0, prec.m8a_pin_shells.1
            ),
        ),
        (
            "m8b_gpu",
            format!(
                "{}x{} cram={} th_nz={} shells({}+{}) full117k={}",
                subdiv_label(prec.m8b_subdiv),
                prec.m8b_nz,
                prec.m8b_cram_zones,
                prec.m8b_th_nz,
                gpu_shells.0,
                gpu_shells.1,
                prec.m8b_full_117k
            ),
        ),
    ];
    writeln!(f, "parameter,value").map_err(|e| format!("write precision hdr: {e}"))?;
    for (k, v) in rows {
        writeln!(f, "{k},\"{}\"", v.replace('"', "\"\""))
            .map_err(|e| format!("write precision row: {e}"))?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_tiers_and_gpu_caps_match_spec() {
        let u = SimPrecision::ultra();
        assert_eq!(u.viz_hex_subdiv, 12);
        assert_eq!(u.viz_hex_nz, 180);
        assert_eq!(u.viz_rz_nr, 200);
        assert_eq!(u.viz_rz_nz, 400);
        assert_eq!(u.deplete_nr % 5, 0);
        assert_eq!(u.deplete_nz % 8, 0);
        assert_eq!(u.oecd_nr % 10, 0);
        assert_eq!(u.oecd_nz % 20, 0);
        assert_eq!(u.effective_spx_grid(2), (HexSubdivision::Tri(2), 40));
        assert_eq!(u.effective_spx_grid(33), (HexSubdivision::Tri(1), 40));
        let (nf, nc) = u.clamped_gpu_pin_shells();
        assert!(nf + nc <= GPU_MAX_PIN_SHELLS);

        let e = SimPrecision::extreme();
        assert_eq!(e.m8b_cram_zones, 16_384);
        assert_eq!(e.effective_m8b_grid(33), (HexSubdivision::Tri(1), 40));
        assert_eq!(e.th_pin_shells.0 + e.th_pin_shells.1, 200);
        let (gnf, gnc) = clamp_gpu_shells(e.th_pin_shells);
        assert!(gnf + gnc <= GPU_MAX_PIN_SHELLS);
    }

    #[test]
    fn precision_cli_flag_parser_overrides_granular_knobs() {
        let args: Vec<String> = [
            "atome-cli",
            "spx-bench",
            "out",
            "--precision",
            "fine",
            "--nz",
            "24",
            "--subdivision",
            "tri2",
            "--pin-shells",
            "80,16",
            "--nhot",
            "19",
            "--cram-zones",
            "4096",
            "--k-tol",
            "1e-13",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let mut prec = SimPrecision::standard();
        let mut i = 3_usize;
        while i < args.len() {
            assert!(parse_precision_flag(&args, &mut i, &mut prec).unwrap());
        }
        assert_eq!(prec.tier, PrecisionTier::Fine);
        assert_eq!(prec.spx_subdiv, HexSubdivision::Tri(2));
        assert_eq!(prec.spx_nz, 24);
        assert_eq!(prec.th_pin_shells, (80, 16));
        assert_eq!(prec.m8b_th_pin_shells, (48, 16));
        assert_eq!(prec.m8a_nhot, 19);
        assert_eq!(prec.m8b_cram_zones, 4096);
        assert!((prec.eigen_tol.k_tol - 1.0e-13).abs() < 1.0e-18);
    }

    #[test]
    fn parse_m10_tol_tier_preserves_mesh_precision() {
        for (tier_str, exp_k, exp_flux) in
            [("precision", 1.0e-7, 1.0e-5), ("basic", 1.0e-5, 1.0e-3)]
        {
            let args: Vec<String> = ["--precision", "extreme", "--tol", tier_str]
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            let mut prec = SimPrecision::standard();
            let mut i = 0_usize;
            while i < args.len() {
                assert!(parse_precision_flag(&args, &mut i, &mut prec).unwrap());
            }
            assert_eq!(prec.tier, PrecisionTier::Extreme);
            assert!((prec.eigen_tol.k_tol - exp_k).abs() < 1.0e-18);
            assert!((prec.eigen_tol.flux_tol - exp_flux).abs() < 1.0e-18);
        }
    }

    #[test]
    fn precision_config_csv_is_valid_two_column_csv() -> Result<(), String> {
        let dir =
            std::env::temp_dir().join(format!("atome_prec_csv_{}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|e| format!("mkdir: {e}"))?;
        for tier in [
            PrecisionTier::Fast,
            PrecisionTier::Standard,
            PrecisionTier::Fine,
            PrecisionTier::Ultra,
            PrecisionTier::Extreme,
        ] {
            let p = dir.join(format!("{}.csv", tier.as_str()));
            let prec = SimPrecision::from_tier(tier);
            write_precision_config_csv(&p, &prec)?;
            let text = fs::read_to_string(&p).map_err(|e| format!("read: {e}"))?;
            let mut lines = text.lines();
            assert_eq!(lines.next(), Some("parameter,value"));
            for line in lines {
                let (key, val) = line
                    .split_once(',')
                    .ok_or_else(|| format!("missing delimiter in '{line}'"))?;
                assert!(!key.is_empty() && !key.contains(','));
                assert!(
                    val.starts_with('"') && val.ends_with('"'),
                    "value column must be RFC-4180 quoted in '{line}'"
                );
                let inner = &val[1..val.len() - 1];
                assert!(
                    !inner.contains(','),
                    "unexpected comma in precision value '{line}'"
                );
            }
        }
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
