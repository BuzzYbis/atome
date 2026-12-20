// SPDX-License-Identifier: MIT

//! Full-core `919`-assembly Superphénix continuous-energy (`CE`) `OpenMC` XML deck emitter
//! supporting homogeneous (`hom`) and explicit pin/lattice heterogeneous (`het`) geometries
//! across `CMP`, `C1D`, and `Nominal` commissioning presets.
//!
//! Emits `materials.xml` (IDs `1..=11` match `HOM_MATERIAL_REGIONS`, `21..=26` are `het` pellets,
//! clad, and pure sodium), `geometry.xml` (`fill_lattice_y` hex scanline order), `settings.xml`,
//! `tallies.xml` (reaction-rate/scatter/current tallies `5..=9`), `core_lattice_index.csv`, and
//! `deck_meta.json`.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use atome_data::{AssemblyZone, ControlRodBank, CoreMap, Kelvin, Pascal, SpxCorePreset};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::SpxRegionIndices;
use atome_th::{CoolantEos, SodiumFinkLeibowitz};

use crate::benchmarks::spx_core::{
    FULL_23_SPX_ZAIS, STARTER_SPX_ZAIS, density_for_spx_region_in_bundle,
    load_spx_core_map_for_preset, resolve_spx_region_indices,
};

// - enumerations section                                                             - //

/// Geometry fidelity for emitted full-core `OpenMC` decks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenMcCoreMode {
    /// Assembly-homogenized `HexZ` regions matching Atome Tier 1 (`11` regions).
    Hom,
    /// Explicit pin-by-pin (`271` MOX, `91` RB, `31` B4C pins) + 6-plane hex wrapper lattices.
    Het,
}

impl OpenMcCoreMode {
    // functions

    /// Parses `hom` or `het`.
    ///
    /// # Errors
    /// Returns `Err(String)` on invalid mode string.
    pub(crate) fn parse(tag: &str) -> Result<Self, String> {
        match tag.to_ascii_lowercase().as_str() {
            "hom" | "homogeneous" => Ok(Self::Hom),
            "het" | "heterogeneous" => Ok(Self::Het),
            _ => Err(format!(
                "unknown OpenMC core mode '{tag}' (expected hom | het)"
            )),
        }
    }

    /// Canonical CLI/directory label.
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Hom => "hom",
            Self::Het => "het",
        }
    }
}

// - structures section                                                               - //

/// Configuration for [`emit_openmc_core_decks`].
#[derive(Clone, Debug)]
pub(crate) struct OpenMcCoreOpts {
    /// Superphénix core presets to emit (`CMP`, `C1D`, `Nominal`).
    pub presets: Vec<SpxCorePreset>,
    /// Homogeneous or explicit pin/hex heterogeneous geometry.
    pub mode: OpenMcCoreMode,
    /// Optional bundle directory supplying `nuclide_zais` and `energy_bounds_ev`.
    pub bundle_dir: Option<PathBuf>,
    /// Use the 10-nuclide starter isotope list instead of full 23 when `bundle_dir` is `None`.
    pub starter_zais: bool,
    /// Fuel and blanket temperature `[K]`.
    pub t_fuel_k: f64,
    /// Coolant and non-fuel structure temperature `[K]`.
    pub t_na_k: f64,
    /// Active insertion fraction (`0.0..=1.0`) of inner 6-rod `SCP` curtain.
    pub scp_inner_ins: f64,
    /// Active insertion fraction (`0.0..=1.0`) of outer 15-rod `SCP` curtain.
    pub scp_outer_ins: f64,
    /// Active insertion fraction (`0.0..=1.0`) of backup 3-rod `SAC` curtain.
    pub sac_ins: f64,
    /// Sodium-voided core (`hom` only): no sodium in the `ic_mox` / `oc_mox` mixtures, i.e. the
    /// active core height of every MOX assembly (Atome's `na_void_total` state).
    pub na_void_core: bool,
    /// Neutrons per batch in `settings.xml`.
    pub particles: usize,
    /// Total batches (`inactive + active`) in `settings.xml`.
    pub batches: usize,
    /// Inactive batches in `settings.xml`.
    pub inactive: usize,
}

impl Default for OpenMcCoreOpts {
    fn default() -> Self {
        Self {
            presets: vec![SpxCorePreset::Cmp],
            mode: OpenMcCoreMode::Hom,
            bundle_dir: None,
            starter_zais: false,
            t_fuel_k: 900.0,
            t_na_k: 720.0,
            scp_inner_ins: 0.0,
            scp_outer_ins: 0.0,
            sac_ins: 0.0,
            na_void_core: false,
            particles: 100_000,
            batches: 600,
            inactive: 200,
        }
    }
}

// - constants section                                                                - //

/// Default `ECCO-33` energy group boundaries in descending order `[eV]` (length `34` for `33` groups).
pub(crate) const ECCO33_BOUNDS_EV: [f64; 34] = [
    1.9640e7, 1.0000e7, 6.0653e6, 3.6788e6, 2.2313e6, 1.3534e6, 8.2085e5, 4.9787e5,
    3.0197e5, 1.8316e5, 1.1109e5, 6.7379e4, 4.0868e4, 2.4788e4, 1.5034e4, 9.1188e3,
    5.5308e3, 3.3546e3, 2.0347e3, 1.2341e3, 7.4852e2, 4.5400e2, 3.0432e2, 1.4863e2,
    9.1661e1, 6.7904e1, 4.0169e1, 2.2603e1, 1.3710e1, 8.3153, 4.0000, 0.5400, 0.1000,
    1.0000e-5,
];

// - functions section                                                                - //

/// Canonical 0-based `SpxRegionIndices` layout matching `HOM_MATERIAL_REGIONS` (offset by `-1` from XML material IDs).
const fn canonical_spx_lut() -> SpxRegionIndices {
    SpxRegionIndices {
        ic_mox: 0,
        oc_mox: 1,
        rad_blanket: 2,
        ax_blanket: 3,
        scp_abs: 4,
        scp_foll: 5,
        sac_abs: 6,
        dimep_dil: 7,
        neutron_guide: 8,
        steel_refl: 9,
        na_plenum: 10,
    }
}

/// Maps Atome `ZAI` (`10000 Z + 10 A + M`) to `OpenMC` `JEFF-3.3` nuclide naming (`C0` for carbon).
fn zai_to_openmc_name(zai: u32) -> Result<String, String> {
    match zai {
        60_000 | 60_120 => Ok("C0".to_string()),
        50_100 => Ok("B10".to_string()),
        50_110 => Ok("B11".to_string()),
        80_160 => Ok("O16".to_string()),
        110_230 => Ok("Na23".to_string()),
        240_520 => Ok("Cr52".to_string()),
        240_530 => Ok("Cr53".to_string()),
        250_550 => Ok("Mn55".to_string()),
        260_540 => Ok("Fe54".to_string()),
        260_560 => Ok("Fe56".to_string()),
        260_570 => Ok("Fe57".to_string()),
        280_580 => Ok("Ni58".to_string()),
        280_600 => Ok("Ni60".to_string()),
        420_950 => Ok("Mo95".to_string()),
        420_980 => Ok("Mo98".to_string()),
        922_350 => Ok("U235".to_string()),
        922_380 => Ok("U238".to_string()),
        942_380 => Ok("Pu238".to_string()),
        942_390 => Ok("Pu239".to_string()),
        942_400 => Ok("Pu240".to_string()),
        942_410 => Ok("Pu241".to_string()),
        942_420 => Ok("Pu242".to_string()),
        952_410 => Ok("Am241".to_string()),
        _ => Err(format!("unmapped OpenMC nuclide name for ZAI {zai}")),
    }
}

/// Generates one horizontal top-to-bottom scanline row of `(i_x, i_a)` axial hex coordinates,
/// then restores the cursor to the start of the row for the next line offset.
fn emit_scanline_row(
    i_x: &mut i32,
    i_a: &mut i32,
    row_len: usize,
) -> Option<Vec<(i32, i32)>> {
    let rl_i32 = i32::try_from(row_len).ok()?;
    let mut row = Vec::with_capacity(row_len);
    for _ in 0..row_len {
        row.push((*i_x, *i_a));
        *i_x += 2;
        *i_a -= 1;
    }
    *i_x -= 2 * rl_i32;
    *i_a += rl_i32;
    Some(row)
}

/// Returns flat-topped `(q, r)` lattice rows in `OpenMC` `HexLattice::fill_lattice_y`
/// (`<hex_lattice orientation="y">`) XML scanline order: top-to-bottom horizontal rows
/// where `i_x == q` and `i_a == r`.
#[must_use]
pub(crate) fn openmc_hex_lattice_xml_rows(outer_ring: usize) -> Vec<Vec<(i32, i32)>> {
    let Ok(r_i32) = i32::try_from(outer_ring) else {
        return Vec::new();
    };
    let n_rings = outer_ring + 1;
    let mut rows = Vec::with_capacity(4 * outer_ring + 1);
    let mut i_x = 1_i32;
    let mut i_a = r_i32;

    for k in 0..outer_ring {
        i_x -= 1;
        let Some(row) = emit_scanline_row(&mut i_x, &mut i_a, k + 1) else {
            return rows;
        };
        rows.push(row);
    }
    for k in 0..(2 * n_rings - 1) {
        if k % 2 == 0 {
            i_x -= 1;
        } else {
            i_x += 1;
            i_a -= 1;
        }
        let Some(row) = emit_scanline_row(&mut i_x, &mut i_a, n_rings - (k % 2)) else {
            return rows;
        };
        rows.push(row);
    }
    for k in 0..outer_ring {
        i_x += 1;
        i_a -= 1;
        let Some(row) = emit_scanline_row(&mut i_x, &mut i_a, outer_ring - k) else {
            return rows;
        };
        rows.push(row);
    }
    rows
}

/// Returns flat-topped `(q, r)` lattice coordinates in `OpenMC` `<hex_lattice orientation="y">`
/// XML scanline order (`fill_lattice_y`, `i_x == q` and `i_a == r`).
#[cfg(test)]
#[must_use]
pub(crate) fn openmc_hex_lattice_coords(outer_ring: usize) -> Vec<(i32, i32)> {
    openmc_hex_lattice_xml_rows(outer_ring)
        .into_iter()
        .flatten()
        .collect()
}

/// Returns `true` when `(q, r)` is one of the six corners of ring `outer_ring`.
fn is_hex_ring_corner(q: i32, r: i32, outer_ring: i32) -> bool {
    outer_ring > 0
        && ((q == 0 && r.abs() == outer_ring)
            || (r == 0 && q.abs() == outer_ring)
            || (q == -r && q.abs() == outer_ring))
}

/// Formats one `<material>` XML block with atom densities in `[atom/b-cm]` and temperature in `[K]`.
fn format_material_xml(
    id: usize,
    name: &str,
    temp_k: f64,
    nuclide_dens: &[(String, f64)],
) -> String {
    let total_dens: f64 = nuclide_dens.iter().map(|(_, d)| *d).sum();
    let mut s = format!(
        "  <material id=\"{id}\" name=\"{name}\" temperature=\"{temp_k:.2}\">\n    <density units=\"atom/b-cm\" value=\"{total_dens:.10e}\"/>\n"
    );
    for (nuc, dens) in nuclide_dens {
        let _ = writeln!(s, "    <nuclide name=\"{nuc}\" ao=\"{dens:.10e}\"/>");
    }
    s.push_str("  </material>\n");
    s
}

/// Returns `true` for oxygen (`O16`) and actinides (`Z >= 90`).
fn is_fuel_or_actinide_zai(z: u32) -> bool {
    z >= 900_000 || z == 80_160
}

/// Returns `true` for `B4C` absorber nuclides (`B10`, `B11`, `C0`/`C12`).
fn is_absorber_zai(z: u32) -> bool {
    matches!(z, 50_100 | 50_110 | 60_000 | 60_120)
}

/// Collects filtered `(openmc_name, density_atom_b_cm)` pairs for one homogenized region, scaled by `scale`.
fn build_hom_material_nuclides(
    reg: usize,
    lut: SpxRegionIndices,
    zais: &[u32],
    n_na_pure: f64,
    scale: f64,
    filter: fn(u32) -> bool,
) -> Result<Vec<(String, f64)>, String> {
    let mut out = Vec::new();
    for &z in zais {
        if !filter(z) {
            continue;
        }
        let d =
            density_for_spx_region_in_bundle(reg, lut, z, zais, n_na_pure, 1.0) * scale;
        if d > 0.0 {
            out.push((zai_to_openmc_name(z)?, d));
        }
    }
    Ok(out)
}

/// Pass-through filter accepting every `ZAI` in a homogenized mixture.
fn all_zais(_: u32) -> bool {
    true
}

/// Filter selecting `316Ti` structural steel constituents (`Cr`, `Mn`, `Fe`, `Ni`, `Mo`).
fn steel_only_zais(z: u32) -> bool {
    matches!(
        z,
        240_520
            | 240_530
            | 250_550
            | 260_540
            | 260_560
            | 260_570
            | 280_580
            | 280_600
            | 420_950
            | 420_980
    )
}

/// Builds `materials.xml` for homogenized regions (`id=1..=11`) and optional `het` pellets/clad/sodium (`id=21..=26`).
fn build_materials_xml(
    lut: SpxRegionIndices,
    zais: &[u32],
    (t_fuel_k, t_na_k): (f64, f64),
    pitch_cm: f64,
    mode: OpenMcCoreMode,
    na_void_core: bool,
) -> Result<String, String> {
    if na_void_core && mode == OpenMcCoreMode::Het {
        return Err("--na-void core is only defined for --mode hom".to_string());
    }
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density at {t_na_k}K: {e:?}"))?;
    let n_na_pure = SodiumFinkLeibowitz::atom_density_b_cm(rho_na)
        .map_err(|e| format!("Na atom density: {e:?}"))?;

    let hom_defs = [
        (1, "ic_mox", lut.ic_mox, t_fuel_k),
        (2, "oc_mox", lut.oc_mox, t_fuel_k),
        (3, "rad_blanket", lut.rad_blanket, t_fuel_k),
        (4, "ax_blanket", lut.ax_blanket, t_fuel_k),
        (5, "scp_abs", lut.scp_abs, t_na_k),
        (6, "scp_foll", lut.scp_foll, t_na_k),
        (7, "sac_abs", lut.sac_abs, t_na_k),
        (8, "dimep_dil", lut.dimep_dil, t_na_k),
        (9, "neutron_guide", lut.neutron_guide, t_na_k),
        (10, "steel_refl", lut.steel_refl, t_na_k),
        (11, "na_plenum", lut.na_plenum, t_na_k),
    ];

    let mut xml = String::from("<?xml version=\"1.0\"?>\n<materials>\n");
    for (id, name, reg, temp) in hom_defs {
        // Voided core: the MOX active-core mixtures keep fuel and steel, lose their sodium.
        let n_na = if na_void_core && (id == 1 || id == 2) {
            0.0
        } else {
            n_na_pure
        };
        let dens = build_hom_material_nuclides(reg, lut, zais, n_na, 1.0, all_zais)?;
        xml.push_str(&format_material_xml(id, name, temp, &dens));
    }

    if mode == OpenMcCoreMode::Het {
        let hex_area = 0.5 * 3.0_f64.sqrt() * pitch_cm * pitch_cm;
        let f_mox = 271.0 * PI * (0.357_f64.powi(2) - 0.100_f64.powi(2)) / hex_area;
        let f_rb = 91.0 * PI * 0.718_f64.powi(2) / hex_area;
        let f_b4c = 31.0 * PI * 0.950_f64.powi(2) / hex_area;

        let ic_pel = build_hom_material_nuclides(
            lut.ic_mox,
            lut,
            zais,
            n_na_pure,
            1.0 / f_mox,
            is_fuel_or_actinide_zai,
        )?;
        let oc_pel = build_hom_material_nuclides(
            lut.oc_mox,
            lut,
            zais,
            n_na_pure,
            1.0 / f_mox,
            is_fuel_or_actinide_zai,
        )?;
        let rb_pel = build_hom_material_nuclides(
            lut.rad_blanket,
            lut,
            zais,
            n_na_pure,
            1.0 / f_rb,
            is_fuel_or_actinide_zai,
        )?;
        let b4c_pel = build_hom_material_nuclides(
            lut.scp_abs,
            lut,
            zais,
            n_na_pure,
            1.0 / f_b4c,
            is_absorber_zai,
        )?;
        // Pure 316Ti steel corresponds to `steel_f = 1.0`, while `steel_refl` has `steel_f = 0.84`.
        let clad_steel = build_hom_material_nuclides(
            lut.steel_refl,
            lut,
            zais,
            n_na_pure,
            1.0 / 0.84,
            steel_only_zais,
        )?;
        let pure_na = vec![(zai_to_openmc_name(110_230)?, n_na_pure)];

        xml.push_str(&format_material_xml(21, "ic_mox_pellet", t_fuel_k, &ic_pel));
        xml.push_str(&format_material_xml(22, "oc_mox_pellet", t_fuel_k, &oc_pel));
        xml.push_str(&format_material_xml(23, "rb_uo2_pellet", t_fuel_k, &rb_pel));
        xml.push_str(&format_material_xml(
            24,
            "b4c_90pct_pellet",
            t_na_k,
            &b4c_pel,
        ));
        xml.push_str(&format_material_xml(
            25,
            "clad_wrapper_316ti",
            t_na_k,
            &clad_steel,
        ));
        xml.push_str(&format_material_xml(26, "pure_sodium", t_na_k, &pure_na));
    }
    xml.push_str("</materials>\n");
    Ok(xml)
}

/// Formats the `fill_lattice_y` universe-ID grid for a pin bundle, optionally overriding the six outer corners.
fn pin_lattice_universes_str(
    n_rings_radial: usize,
    pin_u: usize,
    corner_u: Option<usize>,
) -> String {
    let mut s = String::new();
    let r_i32 = i32::try_from(n_rings_radial).unwrap_or(0);
    for row in openmc_hex_lattice_xml_rows(n_rings_radial) {
        s.push_str("      ");
        let n_cols = row.len();
        for (idx, (q, r)) in row.into_iter().enumerate() {
            let u = match corner_u {
                Some(cu) if is_hex_ring_corner(q, r, r_i32) => cu,
                _ => pin_u,
            };
            if idx + 1 < n_cols {
                let _ = write!(s, "{u} ");
            } else {
                let _ = writeln!(s, "{u}");
            }
        }
    }
    s
}

/// Appends cylindrical pin surfaces, hex wrapper planes, pin universes (`31..=34`), and bundle lattices (`41..=44`).
#[allow(
    clippy::too_many_lines,
    reason = "sequential XML emission for heterogeneous pin universes and lattices exceeds 120 lines after 90-col wrapping"
)]
fn append_het_pin_universes(xml: &mut String) {
    xml.push_str("  <!-- Pin universes and 2D hexagonal pin lattices (het mode) -->\n");
    xml.push_str(
        "  <surface id=\"50\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.1000\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"51\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.3570\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"52\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.3685\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"53\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.4250\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"54\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.7180\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"55\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.7330\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"56\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.79175\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"57\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.9500\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"58\" type=\"z-cylinder\" coeffs=\"0.0 0.0 0.9600\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"59\" type=\"z-cylinder\" coeffs=\"0.0 0.0 1.0500\"/>\n",
    );

    let c60 = 0.5 * 3.0_f64.sqrt();
    let hex_planes = [
        (61, "y-plane", 8.40_f64),
        (62, "y-plane", -8.40),
        (63, "y-plane", 8.80),
        (64, "y-plane", -8.80),
    ];
    for (sid, stype, d) in hex_planes {
        let _ = writeln!(
            xml,
            "  <surface id=\"{sid}\" type=\"{stype}\" coeffs=\"{d:.6}\"/>"
        );
    }
    let tilted = [
        (65, c60, 0.5, 8.40_f64),
        (66, c60, 0.5, -8.40),
        (67, c60, -0.5, 8.40),
        (68, c60, -0.5, -8.40),
        (69, c60, 0.5, 8.80),
        (70, c60, 0.5, -8.80),
        (71, c60, -0.5, 8.80),
        (72, c60, -0.5, -8.80),
    ];
    for (sid, a, b, d) in tilted {
        let _ = writeln!(
            xml,
            "  <surface id=\"{sid}\" type=\"plane\" coeffs=\"{a:.10} {b:.10} 0.0 {d:.6}\"/>"
        );
    }

    // Coolant universe 29
    xml.push_str("  <cell id=\"500\" universe=\"29\" material=\"26\"/>\n");
    // IC MOX pin (u=31), OC MOX pin (u=32)
    xml.push_str(
        "  <cell id=\"501\" universe=\"31\" material=\"void\" region=\"-50\"/>\n",
    );
    xml.push_str(
        "  <cell id=\"502\" universe=\"31\" material=\"21\" region=\"50 -51\"/>\n",
    );
    xml.push_str(
        "  <cell id=\"503\" universe=\"31\" material=\"void\" region=\"51 -52\"/>\n",
    );
    xml.push_str(
        "  <cell id=\"504\" universe=\"31\" material=\"25\" region=\"52 -53\"/>\n",
    );
    xml.push_str("  <cell id=\"505\" universe=\"31\" material=\"26\" region=\"53\"/>\n");
    xml.push_str(
        "  <cell id=\"506\" universe=\"32\" material=\"void\" region=\"-50\"/>\n",
    );
    xml.push_str(
        "  <cell id=\"507\" universe=\"32\" material=\"22\" region=\"50 -51\"/>\n",
    );
    xml.push_str(
        "  <cell id=\"508\" universe=\"32\" material=\"void\" region=\"51 -52\"/>\n",
    );
    xml.push_str(
        "  <cell id=\"509\" universe=\"32\" material=\"25\" region=\"52 -53\"/>\n",
    );
    xml.push_str("  <cell id=\"510\" universe=\"32\" material=\"26\" region=\"53\"/>\n");
    // RB 91-pin (u=33)
    xml.push_str("  <cell id=\"511\" universe=\"33\" material=\"23\" region=\"-54\"/>\n");
    xml.push_str(
        "  <cell id=\"512\" universe=\"33\" material=\"void\" region=\"54 -55\"/>\n",
    );
    xml.push_str(
        "  <cell id=\"513\" universe=\"33\" material=\"25\" region=\"55 -56\"/>\n",
    );
    xml.push_str("  <cell id=\"514\" universe=\"33\" material=\"26\" region=\"56\"/>\n");
    // SCP/SAC 31-pin (u=34)
    xml.push_str("  <cell id=\"515\" universe=\"34\" material=\"24\" region=\"-57\"/>\n");
    xml.push_str(
        "  <cell id=\"516\" universe=\"34\" material=\"void\" region=\"57 -58\"/>\n",
    );
    xml.push_str(
        "  <cell id=\"517\" universe=\"34\" material=\"25\" region=\"58 -59\"/>\n",
    );
    xml.push_str("  <cell id=\"518\" universe=\"34\" material=\"26\" region=\"59\"/>\n");

    let lattices = [
        (41, 10, 0.980, pin_lattice_universes_str(9, 31, None)),
        (42, 10, 0.980, pin_lattice_universes_str(9, 32, None)),
        (43, 6, 1.690, pin_lattice_universes_str(5, 33, None)),
        (44, 4, 2.450, pin_lattice_universes_str(3, 34, Some(29))),
    ];
    for (lid, n_rings, pitch, univs) in lattices {
        let _ = write!(
            xml,
            "  <hex_lattice id=\"{lid}\" n_rings=\"{n_rings}\" orientation=\"y\">\n    <center>0.0 0.0</center>\n    <pitch>{pitch:.6}</pitch>\n    <outer>29</outer>\n    <universes>\n{univs}    </universes>\n  </hex_lattice>\n"
        );
    }

    let reg_in = "-61 62 -65 66 -67 68";
    let reg_wrap = "(-63 64 -69 70 -71 72) ~(-61 62 -65 66 -67 68)";
    let reg_out = "~(-63 64 -69 70 -71 72)";
    let bundle_univs = [(51, 41), (52, 42), (53, 43), (54, 44)];
    for (idx, (bu, lid)) in bundle_univs.into_iter().enumerate() {
        let base_c = 520 + idx * 4;
        let _ = writeln!(
            xml,
            "  <cell id=\"{base_c}\" universe=\"{bu}\" fill=\"{lid}\" region=\"{reg_in}\"/>"
        );
        let _ = writeln!(
            xml,
            "  <cell id=\"{}\" universe=\"{bu}\" material=\"25\" region=\"{reg_wrap}\"/>",
            base_c + 1
        );
        let _ = writeln!(
            xml,
            "  <cell id=\"{}\" universe=\"{bu}\" material=\"26\" region=\"{reg_out}\"/>",
            base_c + 2
        );
    }
}

/// Writes a `<cell>` element inside universe `u` and increments `cid`.
fn push_geom_cell(xml: &mut String, cid: &mut usize, u: usize, fill: &str, reg: &str) {
    let _ = writeln!(
        xml,
        "  <cell id=\"{cid}\" universe=\"{u}\" {fill} region=\"{reg}\"/>"
    );
    *cid += 1;
}

/// Emits the two axial follower/absorber cells for a control-rod stack universe cut at `ins_frac`.
fn append_rod_stack_cells(
    xml: &mut String,
    cell_id: &mut usize,
    univ: usize,
    ins_frac: f64,
    z_cut_surf: usize,
    abs_fill: &str,
) {
    let f = ins_frac.clamp(0.0, 1.0);
    if f <= 1.0e-6 {
        // Uninserted (ARO): sodium follower fills core + lower structures (`1 -4`),
        // while parked absorber sits in upper blanket/plenum (`4 -6`), matching
        // `atome_mesh::build_core_regions_3d`.
        let _ = writeln!(
            xml,
            "  <cell id=\"{cell_id}\" universe=\"{univ}\" material=\"6\" region=\"1 -4\"/>"
        );
        *cell_id += 1;
        let _ = writeln!(
            xml,
            "  <cell id=\"{cell_id}\" universe=\"{univ}\" {abs_fill} region=\"4 -6\"/>"
        );
    } else if f >= 1.0 - 1.0e-6 {
        let _ = writeln!(
            xml,
            "  <cell id=\"{cell_id}\" universe=\"{univ}\" material=\"6\" region=\"1 -3\"/>"
        );
        *cell_id += 1;
        let _ = writeln!(
            xml,
            "  <cell id=\"{cell_id}\" universe=\"{univ}\" {abs_fill} region=\"3 -6\"/>"
        );
    } else {
        let _ = writeln!(
            xml,
            "  <cell id=\"{cell_id}\" universe=\"{univ}\" material=\"6\" region=\"1 -{z_cut_surf}\"/>"
        );
        *cell_id += 1;
        let _ = writeln!(
            xml,
            "  <cell id=\"{cell_id}\" universe=\"{univ}\" {abs_fill} region=\"{z_cut_surf} -6\"/>"
        );
    }
    *cell_id += 1;
}

/// Maps assembly `(zone, cr_bank)` to its canonical axial-stack universe ID (`101..=109`).
fn stack_universe_for_sa(zone: AssemblyZone, cr_bank: ControlRodBank) -> usize {
    match (zone, cr_bank) {
        (AssemblyZone::InnerCoreMox, _) => 101,
        (AssemblyZone::OuterCoreMox, _) => 102,
        (AssemblyZone::RadialBlanket, _) => 103,
        (AssemblyZone::MainControlRod, ControlRodBank::ScpInner) => 104,
        (AssemblyZone::MainControlRod, _) => 105,
        (AssemblyZone::BackupShutdown, _) => 106,
        (AssemblyZone::SteelDiluent, _) => 107,
        (AssemblyZone::NeutronGuide, _) => 108,
        (AssemblyZone::SteelReflector, _) => 109,
    }
}

/// Emits axial-stack cell definitions only for stack universes referenced by the active `CoreMap`.
fn append_used_stack_universes(
    xml: &mut String,
    cid: &mut usize,
    used: &HashSet<usize>,
    opts: &OpenMcCoreOpts,
) {
    let (ic_fill, oc_fill, rb_fill, scp_fill) = match opts.mode {
        OpenMcCoreMode::Hom => (
            "material=\"1\"",
            "material=\"2\"",
            "material=\"3\"",
            "material=\"5\"",
        ),
        OpenMcCoreMode::Het => {
            ("fill=\"51\"", "fill=\"52\"", "fill=\"53\"", "fill=\"54\"")
        }
    };

    for (u, fill) in [(101, ic_fill), (102, oc_fill)] {
        if used.contains(&u) {
            push_geom_cell(xml, cid, u, "material=\"11\"", "1 -2");
            push_geom_cell(xml, cid, u, "material=\"4\"", "2 -3");
            push_geom_cell(xml, cid, u, fill, "3 -4");
            push_geom_cell(xml, cid, u, "material=\"4\"", "4 -5");
            push_geom_cell(xml, cid, u, "material=\"11\"", "5 -6");
        }
    }
    if used.contains(&103) {
        push_geom_cell(xml, cid, 103, "material=\"11\"", "1 -2");
        push_geom_cell(xml, cid, 103, rb_fill, "2 -5");
        push_geom_cell(xml, cid, 103, "material=\"11\"", "5 -6");
    }
    if used.contains(&104) {
        append_rod_stack_cells(xml, cid, 104, opts.scp_inner_ins, 11, scp_fill);
    }
    if used.contains(&105) {
        append_rod_stack_cells(xml, cid, 105, opts.scp_outer_ins, 12, scp_fill);
    }
    if used.contains(&106) {
        let sac_fill = if opts.mode == OpenMcCoreMode::Het {
            "fill=\"54\""
        } else {
            "material=\"7\""
        };
        append_rod_stack_cells(xml, cid, 106, opts.sac_ins, 13, sac_fill);
    }
    for (u, mat) in [
        (107, "material=\"8\""),
        (108, "material=\"9\""),
        (109, "material=\"10\""),
    ] {
        if used.contains(&u) {
            push_geom_cell(xml, cid, u, mat, "1 -6");
        }
    }
}

/// Builds `geometry.xml` with axial cut planes (`z=0..200 cm`), outer cylinder (`R=320 cm`), and root `hex_lattice` `1000`.
fn build_geometry_xml(map: &CoreMap, opts: &OpenMcCoreOpts) -> Result<String, String> {
    let mut xml = String::from("<?xml version=\"1.0\"?>\n<geometry>\n");
    xml.push_str(
        "  <surface id=\"1\" type=\"z-plane\" coeffs=\"0.0\" boundary=\"vacuum\"/>\n",
    );
    xml.push_str("  <surface id=\"2\" type=\"z-plane\" coeffs=\"20.0\"/>\n");
    xml.push_str("  <surface id=\"3\" type=\"z-plane\" coeffs=\"50.0\"/>\n");
    xml.push_str("  <surface id=\"4\" type=\"z-plane\" coeffs=\"150.0\"/>\n");
    xml.push_str("  <surface id=\"5\" type=\"z-plane\" coeffs=\"180.0\"/>\n");
    xml.push_str(
        "  <surface id=\"6\" type=\"z-plane\" coeffs=\"200.0\" boundary=\"vacuum\"/>\n",
    );
    xml.push_str(
        "  <surface id=\"10\" type=\"z-cylinder\" coeffs=\"0.0 0.0 320.0\" boundary=\"vacuum\"/>\n",
    );

    let z_cut = |f: f64| 150.0 - 100.0 * f.clamp(0.0, 1.0);
    let _ = writeln!(
        xml,
        "  <surface id=\"11\" type=\"z-plane\" coeffs=\"{:.4}\"/>",
        z_cut(opts.scp_inner_ins)
    );
    let _ = writeln!(
        xml,
        "  <surface id=\"12\" type=\"z-plane\" coeffs=\"{:.4}\"/>",
        z_cut(opts.scp_outer_ins)
    );
    let _ = writeln!(
        xml,
        "  <surface id=\"13\" type=\"z-plane\" coeffs=\"{:.4}\"/>",
        z_cut(opts.sac_ins)
    );

    if opts.mode == OpenMcCoreMode::Het {
        append_het_pin_universes(&mut xml);
    }

    let used_stacks: HashSet<usize> = map
        .assemblies
        .iter()
        .map(|sa| stack_universe_for_sa(sa.zone, sa.cr_bank))
        .collect();
    let mut cid = 100_usize;
    append_used_stack_universes(&mut xml, &mut cid, &used_stacks, opts);

    xml.push_str("  <cell id=\"999\" universe=\"9999\" material=\"void\"/>\n");
    for (sa_idx, sa) in map.assemblies.iter().enumerate() {
        let u = 2000 + sa_idx;
        let fill_u = stack_universe_for_sa(sa.zone, sa.cr_bank);
        let _ = writeln!(
            xml,
            "  <cell id=\"{}\" universe=\"{u}\" fill=\"{fill_u}\"/>",
            20_000 + sa_idx
        );
    }

    let coord_to_idx: HashMap<(i32, i32), usize> = map
        .assemblies
        .iter()
        .map(|sa| ((sa.q, sa.r), sa.index))
        .collect();
    let rows = openmc_hex_lattice_xml_rows(map.outer_ring);
    let total_cells: usize = rows.iter().map(Vec::len).sum();
    if total_cells != map.assemblies.len() {
        return Err(format!(
            "lattice size mismatch: expected {}, got {total_cells}",
            map.assemblies.len()
        ));
    }

    let mut univ_grid = String::new();
    for row in rows {
        univ_grid.push_str("      ");
        let row_len = row.len();
        for (k, coord) in row.into_iter().enumerate() {
            let sa_idx = coord_to_idx
                .get(&coord)
                .copied()
                .ok_or_else(|| format!("missing core map coordinate {coord:?}"))?;
            let u = 2000 + sa_idx;
            if k + 1 < row_len {
                let _ = write!(univ_grid, "{u} ");
            } else {
                let _ = writeln!(univ_grid, "{u}");
            }
        }
    }

    let n_rings_lat = map.outer_ring + 1;
    let _ = write!(
        xml,
        "  <hex_lattice id=\"1000\" n_rings=\"{n_rings_lat}\" orientation=\"y\">\n    <center>0.0 0.0</center>\n    <pitch>{:.6}</pitch>\n    <outer>9999</outer>\n    <universes>\n{univ_grid}    </universes>\n  </hex_lattice>\n  <cell id=\"1\" fill=\"1000\" region=\"-10 1 -6\"/>\n</geometry>\n",
        map.pitch_cold_cm
    );
    Ok(xml)
}

/// `settings.xml` of a core deck. The text `tallies.out` is disabled: every consumer reads the HDF5
/// statepoint, and the current tally alone would make `tallies.out` hundreds of MB.
fn build_settings_xml(opts: &OpenMcCoreOpts) -> String {
    format!(
        "<?xml version=\"1.0\"?>\n<settings>\n  <run_mode>eigenvalue</run_mode>\n  <batches>{}</batches>\n  <inactive>{}</inactive>\n  <particles>{}</particles>\n  <temperature_method>interpolation</temperature_method>\n  <temperature_tolerance>1000.0</temperature_tolerance>\n  <mesh id=\"1\">\n    <dimension>10 10 10</dimension>\n    <lower_left>-260.0 -260.0 20.0</lower_left>\n    <upper_right>260.0 260.0 180.0</upper_right>\n  </mesh>\n  <entropy_mesh>1</entropy_mesh>\n  <output>\n    <tallies>false</tallies>\n  </output>\n  <source>\n    <space type=\"box\">\n      <parameters>-220.0 -220.0 52.0 220.0 220.0 148.0</parameters>\n      <only_fissionable>true</only_fissionable>\n    </space>\n  </source>\n</settings>\n",
        opts.batches, opts.inactive, opts.particles
    )
}

// - constants section                                                                - //

/// Tally id of the per-material 33-group reaction rates (filters material x energy).
pub(crate) const ACC_TALLY_RATES: u32 = 5;
/// Tally id of the per-material `P0`-`P3` nu-scatter matrix (material x energy x energyout x legendre).
pub(crate) const ACC_TALLY_NUSCATTER: u32 = 6;
/// Tally id of the per-material fission emission spectrum (material x energyout, `nu-fission`).
pub(crate) const ACC_TALLY_CHI: u32 = 7;
/// Tally id of the per-material nu-scatter matrix binned in the lab scattering cosine
/// (material x energy x energyout x mu, [`ACC_MU_BINS`] equal bins on `[-1, 1]`): the tabulated
/// angular distribution for an `OpenMC` MG histogram-scatter reference with no `P_N` truncation.
pub(crate) const ACC_TALLY_NUSCATTER_MU: u32 = 8;
/// Tally id of the per-material `l <= 1` spherical-harmonics flux and total reaction rate on the
/// cylindrical current mesh (material x mesh x energy x `Y_lm`, scores `flux total`): the
/// current-weighted `Sigma_t1` reference (`Sigma_t1 = sum s T_1m / sum s J_1m`, `s = sign J_1m`).
pub(crate) const ACC_TALLY_CURRENT: u32 = 9;
/// Equal-width lab scattering-cosine bins of [`ACC_TALLY_NUSCATTER_MU`].
pub(crate) const ACC_MU_BINS: usize = 64;
/// Radial, azimuthal and axial bins of the [`ACC_TALLY_CURRENT`] cylindrical mesh (`r <= 320` cm,
/// four quadrants, `z` in `[0, 200]` cm with a bin edge on the core midplane `z = 100` cm): every
/// bin is small enough that each current component keeps one sign over it.
pub(crate) const ACC_CURRENT_MESH: (usize, usize, usize) = (16, 4, 10);
/// Spherical-harmonics bins of [`ACC_TALLY_CURRENT`] (`order 1`: `Y00`, `Y1,-1`, `Y10`, `Y11`).
pub(crate) const ACC_SH_BINS: usize = 4;
/// The axial (`z`) current component among the [`ACC_TALLY_CURRENT`] `Y_lm` bins: `Y10`. Bins `1`
/// and `3` are the two radial components. On the CMP reference the fuel's bin-2 current reverses
/// sign at the core midplane (`-0.96` below, `+1.01` above, energy-integrated), while bins 1 and 3
/// follow the azimuthal quadrant.
pub(crate) const ACC_SH_AXIAL: usize = 2;
/// Scores of [`ACC_TALLY_RATES`], in order.
pub(crate) const ACC_RATE_SCORES: &str =
    "flux total absorption fission nu-fission inverse-velocity";
/// Homogenized material ids `1..=11` of the `hom` deck, in id order, by Atome region name.
pub(crate) const HOM_MATERIAL_REGIONS: [&str; 11] = [
    "ic_mox",
    "oc_mox",
    "rad_blanket",
    "ax_blanket",
    "scp_abs",
    "scp_foll",
    "sac_abs",
    "dimep_dil",
    "neutron_guide",
    "steel_refl",
    "na_plenum",
];

// - functions section                                                                - //

/// Space-separated `n + 1` equally spaced values on `[lo, hi]` (exact end points).
fn linspace_xml(lo: f64, hi: f64, n: usize) -> String {
    let mut s = String::new();
    for i in 0..=n {
        if i > 0 {
            s.push(' ');
        }
        let v = if i == n {
            hi
        } else {
            lo + (hi - lo) * usize_to_f64(i) / usize_to_f64(n)
        };
        let _ = write!(s, "{v}");
    }
    s
}

/// Angular accuracy-pass tallies 8 and 9 (cylindrical mesh 2, filters 8-10): the `mu`-binned
/// nu-scatter matrix ([`ACC_TALLY_NUSCATTER_MU`]) and the `l <= 1` spherical-harmonics flux and
/// total on the current mesh ([`ACC_TALLY_CURRENT`]). Mesh id 2 (settings' entropy mesh is 1).
fn angular_accuracy_tallies_xml() -> String {
    let (nr, nphi, nz) = ACC_CURRENT_MESH;
    let mu = linspace_xml(-1.0, 1.0, ACC_MU_BINS);
    let r = linspace_xml(0.0, 320.0, nr);
    let phi = linspace_xml(0.0, std::f64::consts::TAU, nphi);
    let z = linspace_xml(0.0, 200.0, nz);
    format!(
        "  <mesh id=\"2\" type=\"cylindrical\">\n    <r_grid>{r}</r_grid>\n    <phi_grid>{phi}</phi_grid>\n    <z_grid>{z}</z_grid>\n    <origin>0.0 0.0 0.0</origin>\n  </mesh>\n  <filter id=\"8\" type=\"mu\">\n    <bins>{mu}</bins>\n  </filter>\n  <filter id=\"9\" type=\"sphericalharmonics\" cosine=\"particle\">\n    <order>1</order>\n  </filter>\n  <filter id=\"10\" type=\"mesh\">\n    <bins>2</bins>\n  </filter>\n  <tally id=\"{ACC_TALLY_NUSCATTER_MU}\" name=\"mat_33g_nuscatter_mu\">\n    <filters>5 2 6 8</filters>\n    <scores>nu-scatter</scores>\n  </tally>\n  <tally id=\"{ACC_TALLY_CURRENT}\" name=\"mat_33g_current_sh\">\n    <filters>5 10 2 9</filters>\n    <scores>flux total</scores>\n  </tally>\n"
    )
}

/// Builds `tallies.xml` with assembly power tally `1`, global spectrum `2`, `MOX` `MGXS` `3..=4`,
/// and accuracy-pass tallies `5..=9` using ascending energy bins `[eV]`.
fn build_tallies_xml(
    n_assemblies: usize,
    energy_bounds_ev: &[f64],
    mode: OpenMcCoreMode,
) -> Result<String, String> {
    if energy_bounds_ev.len() < 2 {
        return Err("energy_bounds_ev must have at least 2 entries".to_string());
    }
    let mut bins_u = String::new();
    for i in 0..n_assemblies {
        if i > 0 {
            bins_u.push(' ');
        }
        let _ = write!(bins_u, "{}", 2000 + i);
    }
    // OpenMC energy filters require ascending [eV] edges, reversing Atome's descending ECCO-33 order.
    let mut eb_asc = String::new();
    for (idx, &e) in energy_bounds_ev.iter().rev().enumerate() {
        if idx > 0 {
            eb_asc.push(' ');
        }
        let _ = write!(eb_asc, "{e:.8e}");
    }
    // Material IDs for IC_MOX and OC_MOX (1/2 homogenized; 21/22 explicit fuel pellets in het).
    let mox_mat_bins = match mode {
        OpenMcCoreMode::Hom => "1 2",
        OpenMcCoreMode::Het => "21 22",
    };
    // Accuracy-pass tallies (5-7) over every material: 33G reaction rates, the P0-P3 nu-scatter
    // matrix and the fission emission spectrum, so `accuracy-pass` can condense OpenMC's own
    // 33-group cross sections for each Atome region and split the k error into data and solver.
    let all_mat_bins = match mode {
        OpenMcCoreMode::Hom => "1 2 3 4 5 6 7 8 9 10 11",
        OpenMcCoreMode::Het => "1 2 3 4 5 6 7 8 9 10 11 21 22 23 24 25 26",
    };
    let mut accuracy_tallies = format!(
        "  <filter id=\"5\" type=\"material\">\n    <bins>{all_mat_bins}</bins>\n  </filter>\n  <filter id=\"6\" type=\"energyout\">\n    <bins>{eb_asc}</bins>\n  </filter>\n  <filter id=\"7\" type=\"legendre\">\n    <order>3</order>\n  </filter>\n  <tally id=\"{ACC_TALLY_RATES}\" name=\"mat_33g_rates\">\n    <filters>5 2</filters>\n    <scores>{ACC_RATE_SCORES}</scores>\n  </tally>\n  <tally id=\"{ACC_TALLY_NUSCATTER}\" name=\"mat_33g_nuscatter_p3\">\n    <filters>5 2 6 7</filters>\n    <scores>nu-scatter</scores>\n  </tally>\n  <tally id=\"{ACC_TALLY_CHI}\" name=\"mat_33g_chi\">\n    <filters>5 6</filters>\n    <scores>nu-fission</scores>\n  </tally>\n"
    );
    accuracy_tallies.push_str(&angular_accuracy_tallies_xml());
    Ok(format!(
        "<?xml version=\"1.0\"?>\n<tallies>\n  <filter id=\"1\" type=\"universe\">\n    <bins>{bins_u}</bins>\n  </filter>\n  <filter id=\"2\" type=\"energy\">\n    <bins>{eb_asc}</bins>\n  </filter>\n  <filter id=\"3\" type=\"material\">\n    <bins>{mox_mat_bins}</bins>\n  </filter>\n  <filter id=\"4\" type=\"legendre\">\n    <order>1</order>\n  </filter>\n  <tally id=\"1\">\n    <filters>1</filters>\n    <scores>kappa-fission fission</scores>\n  </tally>\n  <tally id=\"2\">\n    <filters>2</filters>\n    <scores>flux fission</scores>\n  </tally>\n  <tally id=\"3\" name=\"mox_33g_mgxs\">\n    <filters>3 2</filters>\n    <scores>flux total fission absorption nu-fission scatter</scores>\n  </tally>\n  <tally id=\"4\" name=\"mox_33g_scatter_p1\">\n    <filters>3 2 4</filters>\n    <scores>scatter</scores>\n  </tally>\n{accuracy_tallies}</tallies>\n"
    ))
}

/// Formats `core_lattice_index.csv` mapping assembly indices and universe IDs (`2000 + sa_idx`) to `(q, r, ring, zone)`.
fn build_core_lattice_index_csv(map: &CoreMap) -> String {
    let mut csv =
        String::from("sa_idx,universe_id,q,r,ring,zone,region_id,orifice_zone\n");
    for sa in &map.assemblies {
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{},{},{}",
            sa.index,
            2000 + sa.index,
            sa.q,
            sa.r,
            sa.ring,
            sa.zone.as_str(),
            sa.region_id,
            sa.orifice_zone
        );
    }
    csv
}

/// Loads `nuclide_zais`, descending `energy_bounds_ev`, and `library_id` from `bundle_dir` or built-in defaults.
fn resolve_zais_and_bounds(
    opts: &OpenMcCoreOpts,
) -> Result<(Vec<u32>, Vec<f64>, String), String> {
    if let Some(dir) = &opts.bundle_dir {
        let bundle =
            atome_io::load_bundle(dir).map_err(|e| format!("load bundle: {e:?}"))?;
        let m = bundle.manifest();
        return Ok((
            m.nuclide_zais.clone(),
            m.energy_bounds_ev.clone(),
            m.library_id.clone(),
        ));
    }
    let zais = if opts.starter_zais {
        STARTER_SPX_ZAIS.to_vec()
    } else {
        FULL_23_SPX_ZAIS.to_vec()
    };
    let lib_id = format!("analytic-{}iso", zais.len());
    Ok((zais, ECCO33_BOUNDS_EV.to_vec(), lib_id))
}

/// Emits complete `OpenMC` continuous-energy XML decks (`materials.xml`, `geometry.xml`,
/// `settings.xml`, `tallies.xml`, `core_lattice_index.csv`, `deck_meta.json`) into
/// `<out_dir>/<preset>/` for every requested Superphénix preset.
///
/// # Errors
/// Returns `Err(String)` if presets, bundle loading, geometry generation, or file I/O fails.
pub(crate) fn emit_openmc_core_decks(
    out_dir: &Path,
    opts: &OpenMcCoreOpts,
) -> Result<Vec<PathBuf>, String> {
    if opts.presets.is_empty() {
        return Err("emit_openmc_core_decks: at least one preset is required".to_string());
    }
    if opts.batches <= opts.inactive {
        return Err(format!(
            "batches ({}) must exceed inactive ({})",
            opts.batches, opts.inactive
        ));
    }
    let (zais, bounds_ev, lib_id) = resolve_zais_and_bounds(opts)?;
    let lut = if let Some(dir) = &opts.bundle_dir {
        let b = atome_io::load_bundle(dir).map_err(|e| format!("load bundle: {e:?}"))?;
        resolve_spx_region_indices(&b)?
    } else {
        canonical_spx_lut()
    };
    let materials_xml = build_materials_xml(
        lut,
        &zais,
        (opts.t_fuel_k, opts.t_na_k),
        17.90,
        opts.mode,
        opts.na_void_core,
    )?;
    let settings_xml = build_settings_xml(opts);
    let mut emitted_dirs = Vec::with_capacity(opts.presets.len());

    for &preset in &opts.presets {
        let map = load_spx_core_map_for_preset(Some(preset))?.map;
        let p_dir = out_dir.join(preset.as_str());
        fs::create_dir_all(&p_dir)
            .map_err(|e| format!("mkdir '{}': {e}", p_dir.display()))?;
        let geometry_xml = build_geometry_xml(&map, opts)?;
        let tallies_xml = build_tallies_xml(map.assemblies.len(), &bounds_ev, opts.mode)?;
        let index_csv = build_core_lattice_index_csv(&map);
        let meta_json = format!(
            "{{\n  \"preset\": \"{}\",\n  \"mode\": \"{}\",\n  \"library_id\": \"{lib_id}\",\n  \"n_nuclides\": {},\n  \"n_assemblies\": {},\n  \"t_fuel_k\": {:.2},\n  \"t_na_k\": {:.2},\n  \"scp_inner_ins\": {:.4},\n  \"scp_outer_ins\": {:.4},\n  \"sac_ins\": {:.4},\n  \"na_void_core\": {},\n  \"particles\": {},\n  \"batches\": {},\n  \"inactive\": {}\n}}\n",
            preset.as_str(),
            opts.mode.as_str(),
            zais.len(),
            map.assemblies.len(),
            opts.t_fuel_k,
            opts.t_na_k,
            opts.scp_inner_ins,
            opts.scp_outer_ins,
            opts.sac_ins,
            opts.na_void_core,
            opts.particles,
            opts.batches,
            opts.inactive,
        );
        let files = [
            ("materials.xml", materials_xml.as_str()),
            ("geometry.xml", geometry_xml.as_str()),
            ("settings.xml", settings_xml.as_str()),
            ("tallies.xml", tallies_xml.as_str()),
            ("core_lattice_index.csv", index_csv.as_str()),
            ("deck_meta.json", meta_json.as_str()),
        ];
        for (fname, content) in files {
            fs::write(p_dir.join(fname), content)
                .map_err(|e| format!("write '{}': {e}", p_dir.join(fname).display()))?;
        }
        emitted_dirs.push(p_dir);
    }
    Ok(emitted_dirs)
}

// - constants section                                                                - //

/// Usage string printed by `emit-openmc-core` on argument errors.
const EMIT_CORE_USAGE: &str = "usage: atome-cli emit-openmc-core <out_dir> [--preset cmp|c1d|nominal|all] [--mode hom|het] [--bundle <dir>] [--starter] [--t-fuel <K>] [--t-na <K>] [--scp-ins <F>] [--na-void none|core] [--particles <N>] [--batches <N>] [--inactive <N>]";

// - functions section                                                                - //

/// Parses a comma-separated `--preset` list or `"all"` into `SpxCorePreset` values.
pub(crate) fn parse_presets_arg(raw: &str) -> Result<Vec<SpxCorePreset>, String> {
    if raw.eq_ignore_ascii_case("all") {
        return Ok(vec![
            SpxCorePreset::Cmp,
            SpxCorePreset::C1d,
            SpxCorePreset::Nominal,
        ]);
    }
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            out.push(
                SpxCorePreset::parse(t).map_err(|e| format!("preset '{t}': {e:?}"))?,
            );
        }
    }
    if out.is_empty() {
        return Err("--preset must list cmp, c1d, nominal, or all".to_string());
    }
    Ok(out)
}

/// Parses CLI flags for `emit-openmc-core` into `(out_dir, OpenMcCoreOpts)`.
fn parse_openmc_core_args(args: &[String]) -> Result<(PathBuf, OpenMcCoreOpts), String> {
    let dir = args.get(2).ok_or_else(|| EMIT_CORE_USAGE.to_owned())?;
    let mut opts = OpenMcCoreOpts::default();
    let mut i = 3_usize;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--starter" {
            opts.starter_zais = true;
            i += 1;
            continue;
        }
        let val = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value after {flag}\n{EMIT_CORE_USAGE}"))?
            .as_str();
        match flag {
            "--preset" | "--presets" => opts.presets = parse_presets_arg(val)?,
            "--mode" => opts.mode = OpenMcCoreMode::parse(val)?,
            "--bundle" => opts.bundle_dir = Some(PathBuf::from(val)),
            "--t-fuel" => {
                opts.t_fuel_k = val
                    .parse()
                    .map_err(|_| format!("invalid --t-fuel '{val}'"))?;
            }
            "--t-na" => {
                opts.t_na_k =
                    val.parse().map_err(|_| format!("invalid --t-na '{val}'"))?;
            }
            "--na-void" => {
                opts.na_void_core = match val {
                    "none" => false,
                    "core" => true,
                    other => {
                        return Err(format!("unknown --na-void '{other}' (none | core)"));
                    }
                };
            }
            "--scp-ins" => {
                let f: f64 = val
                    .parse()
                    .map_err(|_| format!("invalid --scp-ins '{val}'"))?;
                opts.scp_inner_ins = f;
                opts.scp_outer_ins = f;
            }
            "--particles" => {
                opts.particles = val
                    .parse()
                    .map_err(|_| format!("invalid --particles '{val}'"))?;
            }
            "--batches" => {
                opts.batches = val
                    .parse()
                    .map_err(|_| format!("invalid --batches '{val}'"))?;
            }
            "--inactive" => {
                opts.inactive = val
                    .parse()
                    .map_err(|_| format!("invalid --inactive '{val}'"))?;
            }
            other => {
                return Err(format!(
                    "emit-openmc-core: unknown flag '{other}'\n{EMIT_CORE_USAGE}"
                ));
            }
        }
        i += 2;
    }
    Ok((PathBuf::from(dir), opts))
}

/// CLI entrypoint for `atome-cli emit-openmc-core <out_dir> [options]`.
#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI dispatch prints emitted OpenMC core deck summary"
)]
pub(crate) fn dispatch_emit_openmc_core(args: &[String]) -> ExitCode {
    let (dir, opts) = match parse_openmc_core_args(args) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    match emit_openmc_core_decks(&dir, &opts) {
        Ok(paths) => {
            for p in paths {
                println!(
                    "emit-openmc-core ok: mode={} -> {}",
                    opts.mode.as_str(),
                    p.display()
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("emit-openmc-core error: {e}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit tests unwrap validated temporary OpenMC deck paths"
)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn assert_matches_fill_lattice_y(univ_tokens: &[usize], map: &CoreMap) {
        let r_i32 = 17_i32;
        let n_rings = 18_i32;
        let mut input_idx = 0_usize;
        let mut i_x = 1_i32;
        let mut i_a = r_i32;
        let check_cell = |ix: i32, ia: i32, u: usize| {
            let sa_idx = u - 2000;
            let sa = &map.assemblies[sa_idx];
            assert_eq!(
                (sa.q, sa.r),
                (ix, ia),
                "mismatch at OpenMC ({ix}, {ia}) vs sa {sa_idx}"
            );
        };
        for k in 0..(n_rings - 1) {
            i_x -= 1;
            for _ in 0..=k {
                check_cell(i_x, i_a, univ_tokens[input_idx]);
                input_idx += 1;
                i_x += 2;
                i_a -= 1;
            }
            i_x -= 2 * (k + 1);
            i_a += k + 1;
        }
        for k in 0..(2 * n_rings - 1) {
            if k % 2 == 0 {
                i_x -= 1;
            } else {
                i_x += 1;
                i_a -= 1;
            }
            let rl = n_rings - (k % 2);
            for _ in 0..rl {
                check_cell(i_x, i_a, univ_tokens[input_idx]);
                input_idx += 1;
                i_x += 2;
                i_a -= 1;
            }
            i_x -= 2 * rl;
            i_a += rl;
        }
        for k in 0..(n_rings - 1) {
            i_x += 1;
            i_a -= 1;
            let rl = n_rings - 1 - k;
            for _ in 0..rl {
                check_cell(i_x, i_a, univ_tokens[input_idx]);
                input_idx += 1;
                i_x += 2;
                i_a -= 1;
            }
            i_x -= 2 * rl;
            i_a += rl;
        }
        assert_eq!(input_idx, 919);
    }

    fn parse_xml_universe_tokens(geom: &str) -> Vec<usize> {
        let mut tokens = Vec::new();
        let mut in_univs = false;
        for line in geom.lines() {
            let t = line.trim();
            if t == "<universes>" {
                in_univs = true;
            } else if t == "</universes>" {
                break;
            } else if in_univs {
                for tok in t.split_whitespace() {
                    tokens.push(tok.parse::<usize>().unwrap());
                }
            }
        }
        tokens
    }

    #[test]
    fn openmc_hex_lattice_xml_rows_match_fill_lattice_y_exact() {
        let rows = openmc_hex_lattice_xml_rows(17);
        let coords: Vec<(i32, i32)> = rows.iter().flatten().copied().collect();
        assert_eq!(coords.len(), 919);
        let uniq: BTreeSet<(i32, i32)> = coords.iter().copied().collect();
        assert_eq!(uniq.len(), 919);
        assert_eq!(coords[0], (0, 17));
        assert_eq!(coords[459], (0, 0));
        assert_eq!(coords[918], (0, -17));
        for &(q, r) in &coords {
            let ring = q.abs().max(r.abs()).max((q + r).abs());
            assert!(ring <= 17);
        }
        let mut prev_y2 = i32::MAX;
        for row in &rows {
            assert_ne!(row, &[]);
            let row_y2 = 2 * row[0].1 + row[0].0;
            assert!(
                row_y2 < prev_y2,
                "row y2 must decrease: {row_y2} vs {prev_y2}"
            );
            prev_y2 = row_y2;
            for w in row.windows(2) {
                assert_eq!(2 * w[1].1 + w[1].0, row_y2);
                assert_eq!(w[1].0 - w[0].0, 2);
                assert_eq!(w[1].1 - w[0].1, -1);
            }
        }

        // Simulate OpenMC v0.15.3 HexLattice::fill_lattice_y on emitted CMP geometry.xml
        let dir = std::env::temp_dir().join("atome_cli_openmc_fill_lattice_y_test");
        let _ = fs::remove_dir_all(&dir);
        let opts = OpenMcCoreOpts {
            presets: vec![SpxCorePreset::Cmp],
            mode: OpenMcCoreMode::Hom,
            ..OpenMcCoreOpts::default()
        };
        let dirs = emit_openmc_core_decks(&dir, &opts).unwrap();
        let geom = fs::read_to_string(dirs[0].join("geometry.xml")).unwrap();
        let map = load_spx_core_map_for_preset(Some(SpxCorePreset::Cmp))
            .unwrap()
            .map;

        let univ_tokens = parse_xml_universe_tokens(&geom);
        assert_eq!(univ_tokens.len(), 919);
        assert_matches_fill_lattice_y(&univ_tokens, &map);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pin_lattice_universes_str_places_corners_in_scanline_order() {
        let grid = pin_lattice_universes_str(3, 34, Some(29));
        let coords = openmc_hex_lattice_coords(3);
        let tokens: Vec<usize> = grid
            .split_whitespace()
            .map(|t| t.parse::<usize>().unwrap())
            .collect();
        assert_eq!(tokens.len(), 37);
        assert_eq!(coords.len(), 37);
        let corners: BTreeSet<(i32, i32)> =
            [(0, 3), (-3, 3), (3, 0), (-3, 0), (3, -3), (0, -3)]
                .into_iter()
                .collect();
        let mut corner_count = 0_usize;
        for (coord, &tok) in coords.iter().zip(&tokens) {
            if corners.contains(coord) {
                assert_eq!(tok, 29, "expected corner 29 at {coord:?}");
                corner_count += 1;
            } else {
                assert_eq!(tok, 34, "expected pin 34 at {coord:?}");
            }
        }
        assert_eq!(corner_count, 6);
    }

    #[test]
    fn emit_openmc_core_hom_and_het_conserve_inventory_and_c0_naming() {
        let dir = std::env::temp_dir().join("atome_cli_openmc_core_test");
        let _ = fs::remove_dir_all(&dir);
        let opts_hom = OpenMcCoreOpts {
            presets: vec![
                SpxCorePreset::Cmp,
                SpxCorePreset::C1d,
                SpxCorePreset::Nominal,
            ],
            mode: OpenMcCoreMode::Hom,
            scp_inner_ins: 0.40,
            scp_outer_ins: 0.40,
            ..OpenMcCoreOpts::default()
        };
        let emitted = emit_openmc_core_decks(&dir.join("hom"), &opts_hom).unwrap();
        assert_eq!(emitted.len(), 3);

        let cmp_dir = &emitted[0];
        let mats = fs::read_to_string(cmp_dir.join("materials.xml")).unwrap();
        assert!(mats.contains("name=\"C0\""));
        assert!(!mats.contains("name=\"C12\""));
        assert!(mats.contains("temperature=\"900.00\""));
        assert!(mats.contains("temperature=\"720.00\""));

        let geom = fs::read_to_string(cmp_dir.join("geometry.xml")).unwrap();
        assert!(
            geom.contains("<hex_lattice id=\"1000\" n_rings=\"18\" orientation=\"y\">")
        );
        assert!(geom.contains("universe=\"2918\""));
        assert!(geom.contains("universe=\"106\" material=\"6\" region=\"1 -4\""));
        assert!(geom.contains("universe=\"106\" material=\"7\" region=\"4 -6\""));

        let tallies = fs::read_to_string(cmp_dir.join("tallies.xml")).unwrap();
        assert!(tallies.contains("type=\"universe\""));
        assert!(tallies.contains("2000 "));
        assert!(tallies.contains(" 2918</bins>"));

        let nom_settings = fs::read_to_string(emitted[2].join("settings.xml")).unwrap();
        assert!(nom_settings.contains("<batches>600</batches>"));
        assert!(nom_settings.contains("<inactive>200</inactive>"));
        assert!(nom_settings.contains("<mesh id=\"1\">"));
        assert!(nom_settings.contains("<entropy_mesh>1</entropy_mesh>"));

        let opts_het = OpenMcCoreOpts {
            presets: vec![SpxCorePreset::Cmp],
            mode: OpenMcCoreMode::Het,
            ..OpenMcCoreOpts::default()
        };
        let het_dir = emit_openmc_core_decks(&dir.join("het"), &opts_het).unwrap();
        let het_geom = fs::read_to_string(het_dir[0].join("geometry.xml")).unwrap();
        assert!(het_geom.contains("<hex_lattice id=\"41\" n_rings=\"10\""));
        assert!(het_geom.contains("<hex_lattice id=\"43\" n_rings=\"6\""));
        assert!(het_geom.contains("<hex_lattice id=\"44\" n_rings=\"4\""));

        let _ = fs::remove_dir_all(&dir);
    }

    /// Angular tallies: `mu`-binned nu-scatter and the `l <= 1` current on mesh 2.
    fn assert_angular_tallies(tallies: &str) {
        for id in [ACC_TALLY_NUSCATTER_MU, ACC_TALLY_CURRENT] {
            assert!(
                tallies.contains(&format!("<tally id=\"{id}\"")),
                "tally {id}"
            );
        }
        assert!(tallies.contains("<filters>5 2 6 8</filters>"));
        assert!(tallies.contains("<filters>5 10 2 9</filters>"));
        assert!(tallies.contains("type=\"sphericalharmonics\" cosine=\"particle\""));
        assert!(tallies.contains("<mesh id=\"2\" type=\"cylindrical\">"));
        let mu_line = tallies
            .lines()
            .skip_while(|l| !l.contains("type=\"mu\""))
            .nth(1)
            .unwrap();
        let mu: Vec<f64> = mu_line
            .trim()
            .trim_start_matches("<bins>")
            .trim_end_matches("</bins>")
            .split(' ')
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(mu.len(), ACC_MU_BINS + 1);
        assert!((mu[0] + 1.0).abs() < 1e-15 && (mu[ACC_MU_BINS] - 1.0).abs() < 1e-15);
        assert!(mu.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn emit_openmc_core_emits_mox_33g_mgxs_and_p1_legendre_tallies() {
        let dir = std::env::temp_dir().join("atome_cli_openmc_mgxs_tally_test");
        let _ = fs::remove_dir_all(&dir);
        for (tag, mode, expected_bins) in [
            ("hom", OpenMcCoreMode::Hom, "<bins>1 2</bins>"),
            ("het", OpenMcCoreMode::Het, "<bins>21 22</bins>"),
        ] {
            let opts = OpenMcCoreOpts {
                presets: vec![SpxCorePreset::Cmp],
                mode,
                ..OpenMcCoreOpts::default()
            };
            let dirs = emit_openmc_core_decks(&dir.join(tag), &opts).unwrap();
            let tallies = fs::read_to_string(dirs[0].join("tallies.xml")).unwrap();
            assert!(tallies.contains(expected_bins));
            assert!(tallies.contains("name=\"mox_33g_mgxs\""));
            assert!(tallies.contains("name=\"mox_33g_scatter_p1\""));
            assert!(tallies.contains("type=\"legendre\""));
            // Accuracy-pass tallies over every material.
            for id in [ACC_TALLY_RATES, ACC_TALLY_NUSCATTER, ACC_TALLY_CHI] {
                assert!(
                    tallies.contains(&format!("<tally id=\"{id}\"")),
                    "tally {id}"
                );
            }
            assert!(tallies.contains(&format!("<scores>{ACC_RATE_SCORES}</scores>")));
            assert!(tallies.contains("<filters>5 2 6 7</filters>"));
            assert!(tallies.contains("<order>3</order>"));
            assert!(tallies.contains("type=\"energyout\""));
            assert_angular_tallies(&tallies);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn na_void_core_removes_sodium_from_mox_mixtures_only() {
        let dir = std::env::temp_dir().join("atome_cli_openmc_na_void_test");
        let _ = fs::remove_dir_all(&dir);
        let na_in = |opts: &OpenMcCoreOpts, sub: &str| -> Vec<String> {
            let dirs = emit_openmc_core_decks(&dir.join(sub), opts).unwrap();
            let mats = fs::read_to_string(dirs[0].join("materials.xml")).unwrap();
            mats.split("<material ")
                .filter(|m| m.contains("\"Na23\""))
                .filter_map(|m| m.split("name=\"").nth(1)?.split('"').next())
                .map(str::to_owned)
                .collect()
        };
        let base = OpenMcCoreOpts::default();
        let void = OpenMcCoreOpts {
            na_void_core: true,
            ..OpenMcCoreOpts::default()
        };
        let with_na = na_in(&base, "base");
        let with_na_void = na_in(&void, "void");
        assert!(
            with_na.iter().any(|n| n == "ic_mox")
                && with_na.iter().any(|n| n == "oc_mox")
        );
        let removed: Vec<&String> = with_na
            .iter()
            .filter(|n| !with_na_void.contains(n))
            .collect();
        assert_eq!(removed, vec!["ic_mox", "oc_mox"]);
        let het_void = OpenMcCoreOpts {
            na_void_core: true,
            mode: OpenMcCoreMode::Het,
            ..OpenMcCoreOpts::default()
        };
        assert!(emit_openmc_core_decks(&dir.join("het"), &het_void).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hom_material_ids_match_accuracy_pass_region_order() {
        // `accuracy-pass` maps tally material bin m to HOM_MATERIAL_REGIONS[m]: the hom deck must
        // give material id m + 1 that region's name, and the material filter must list 1..=11.
        let dir = std::env::temp_dir().join("atome_cli_openmc_hom_material_order_test");
        let _ = fs::remove_dir_all(&dir);
        let opts = OpenMcCoreOpts {
            presets: vec![SpxCorePreset::Cmp],
            mode: OpenMcCoreMode::Hom,
            ..OpenMcCoreOpts::default()
        };
        let dirs = emit_openmc_core_decks(&dir, &opts).unwrap();
        let mats = fs::read_to_string(dirs[0].join("materials.xml")).unwrap();
        for (m, name) in HOM_MATERIAL_REGIONS.iter().enumerate() {
            let tag = format!("<material id=\"{}\" name=\"{name}\"", m + 1);
            assert!(mats.contains(&tag), "missing {tag}");
        }
        let tallies = fs::read_to_string(dirs[0].join("tallies.xml")).unwrap();
        assert!(tallies.contains("<bins>1 2 3 4 5 6 7 8 9 10 11</bins>"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn openmc_geometry_has_unique_root_universe_across_all_presets() {
        let dir = std::env::temp_dir().join("atome_cli_openmc_root_univ_test");
        let _ = fs::remove_dir_all(&dir);
        for (tag, mode) in [("hom", OpenMcCoreMode::Hom), ("het", OpenMcCoreMode::Het)] {
            let opts = OpenMcCoreOpts {
                presets: vec![
                    SpxCorePreset::Cmp,
                    SpxCorePreset::C1d,
                    SpxCorePreset::Nominal,
                ],
                mode,
                ..OpenMcCoreOpts::default()
            };
            let dirs = emit_openmc_core_decks(&dir.join(tag), &opts).unwrap();
            let cmp_geom = fs::read_to_string(dirs[0].join("geometry.xml")).unwrap();
            let nom_geom = fs::read_to_string(dirs[2].join("geometry.xml")).unwrap();
            assert!(cmp_geom.contains("universe=\"107\""));
            assert!(!nom_geom.contains("universe=\"107\""));

            for (idx, pdir) in dirs.iter().enumerate() {
                let geom = fs::read_to_string(pdir.join("geometry.xml")).unwrap();
                let mut declared = BTreeSet::new();
                let mut filled = BTreeSet::new();
                let mut in_univs = false;
                for line in geom.lines() {
                    let t = line.trim();
                    if t == "<universes>" {
                        in_univs = true;
                        continue;
                    }
                    if t == "</universes>" {
                        in_univs = false;
                        continue;
                    }
                    if in_univs {
                        for tok in t.split_whitespace() {
                            filled.insert(tok.to_owned());
                        }
                        continue;
                    }
                    if let Some(u) = t
                        .split("universe=\"")
                        .nth(1)
                        .and_then(|s| s.split('"').next())
                    {
                        declared.insert(u.to_owned());
                    }
                    if let Some(f) =
                        t.split("fill=\"").nth(1).and_then(|s| s.split('"').next())
                    {
                        filled.insert(f.to_owned());
                    }
                    if let Some(o) = t
                        .strip_prefix("<outer>")
                        .and_then(|s| s.strip_suffix("</outer>"))
                    {
                        filled.insert(o.to_owned());
                    }
                }
                let orphans: Vec<_> = declared.difference(&filled).collect();
                assert!(
                    orphans.is_empty(),
                    "{tag} preset #{idx} has unused universes (ambiguous OpenMC root): {orphans:?}"
                );
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
