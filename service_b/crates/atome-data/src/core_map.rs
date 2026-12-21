// SPDX-License-Identifier: MIT

//! Full-core 919-assembly Superphénix lattice map, 120° rotational sector symmetry,
//! 117,493-pin power reconstruction (`C16`/`C17`), and reproducible M7a benchmark scorecard structs.
//!
//! All three commissioning presets (`CMP`, `Nominal`, `C1D`) are defined strictly in the 120°
//! `C3` fundamental wedge (`307` SAs for `R = 17`) in axial `(q, r)` hex coordinates; every
//! full-core lattice site maps through [`canonical_sector120_coord`] before classification.

use std::collections::BTreeSet;

use atome_kernel::cast::usize_to_u32;
use atome_kernel::hexgeom::{HEX_MAX_RING, hex_patch_count, hex_sector120_count};
use atome_kernel::hexsym::{
    hex_ring_checked, hex_sector120_canonical, sector120_contains,
};
use atome_kernel::prefix::exclusive_prefix_sum;

use crate::{DataError, NuclearDataBundle};

// - enumerations section                                                             - //

/// Physical zone classification for each hexagonal subassembly in the 919-SA Superphénix core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssemblyZone {
    /// Inner-core annular MOX fissile subassembly (`271` pins, `region_id = "ic_mox"`).
    InnerCoreMox,
    /// Outer-core higher-enrichment annular MOX subassembly (`271` pins, `region_id = "oc_mox"`).
    OuterCoreMox,
    /// Radial blanket depleted UO2 fertile subassembly (`91` pins, `region_id = "rad_blanket"`).
    RadialBlanket,
    /// Main control & shutdown bank `SCP` (`31` 90%-enriched B4C pins, `region_id = "scp_abs"`).
    MainControlRod,
    /// Backup complementary shutdown bank `SAC` (`31` B4C pins, `region_id = "sac_abs"`).
    BackupShutdown,
    /// Steel/sodium flux-flattening diluent `DIMEP` (`region_id = "dimep_dil"`).
    SteelDiluent,
    /// Peripheral helium/steel neutron guide channel `GDN` (`region_id = "neutron_guide"`).
    NeutronGuide,
    /// Outer 316Ti stainless steel shielding/reflector subassembly (`region_id = "steel_refl"`).
    SteelReflector,
}

impl AssemblyZone {
    /// Default `NuclearDataBundle` region string for active/main axial zone.
    #[must_use]
    pub const fn default_region_id(self) -> &'static str {
        match self {
            Self::InnerCoreMox => "ic_mox",
            Self::OuterCoreMox => "oc_mox",
            Self::RadialBlanket => "rad_blanket",
            Self::MainControlRod => "scp_abs",
            Self::BackupShutdown => "sac_abs",
            Self::SteelDiluent => "dimep_dil",
            Self::NeutronGuide => "neutron_guide",
            Self::SteelReflector => "steel_refl",
        }
    }

    /// Physical fuel, blanket, or absorber pin count (`271` MOX, `91` RB, `31` B4C, `0` bypass).
    #[must_use]
    pub const fn default_pin_count(self) -> usize {
        match self {
            Self::InnerCoreMox | Self::OuterCoreMox => 271,
            Self::RadialBlanket => 91,
            Self::MainControlRod | Self::BackupShutdown => 31,
            Self::SteelDiluent | Self::NeutronGuide | Self::SteelReflector => 0,
        }
    }

    /// Integer tag `0..=7` for categorical heatmap visualization.
    #[must_use]
    pub const fn category_id(self) -> usize {
        match self {
            Self::InnerCoreMox => 0,
            Self::OuterCoreMox => 1,
            Self::RadialBlanket => 2,
            Self::MainControlRod => 3,
            Self::BackupShutdown => 4,
            Self::SteelDiluent => 5,
            Self::NeutronGuide => 6,
            Self::SteelReflector => 7,
        }
    }

    /// Parse canonical zone identifier string.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` on unknown zone tag.
    pub fn parse(tag: &str) -> Result<Self, DataError> {
        match tag {
            "InnerCoreMox" | "ic_mox" => Ok(Self::InnerCoreMox),
            "OuterCoreMox" | "oc_mox" => Ok(Self::OuterCoreMox),
            "RadialBlanket" | "rad_blanket" => Ok(Self::RadialBlanket),
            "MainControlRod" | "scp" => Ok(Self::MainControlRod),
            "BackupShutdown" | "sac" => Ok(Self::BackupShutdown),
            "SteelDiluent" | "dimep" => Ok(Self::SteelDiluent),
            "NeutronGuide" | "neutron_guide" | "NEUTRON_GUIDE" | "ng" => {
                Ok(Self::NeutronGuide)
            }
            "SteelReflector" | "steel_refl" => Ok(Self::SteelReflector),
            _ => Err(DataError::InvalidInput(format!(
                "unknown AssemblyZone '{tag}'"
            ))),
        }
    }

    /// Canonical serialized tag string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InnerCoreMox => "InnerCoreMox",
            Self::OuterCoreMox => "OuterCoreMox",
            Self::RadialBlanket => "RadialBlanket",
            Self::MainControlRod => "MainControlRod",
            Self::BackupShutdown => "BackupShutdown",
            Self::SteelDiluent => "SteelDiluent",
            Self::NeutronGuide => "NeutronGuide",
            Self::SteelReflector => "SteelReflector",
        }
    }
}

/// Superphénix 919-SA core commissioning configuration preset (Garcia, Sciora & Rimpault 2019).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpxCorePreset {
    /// *Cœur de Montée en Puissance* (`358` MOX = `190` IC + `168` OC, `18` DIMEP dummies, `3` NG).
    Cmp,
    /// Nominal design core (`376` MOX = `208` IC + `168` OC with the `18` CMP dummies replaced by MOX).
    Nominal,
    /// *Cœur de Première Divergence* (`325` MOX = `157` IC + `168` OC, `18` CMP + `33` checkerboard IC dummies).
    C1d,
}

impl SpxCorePreset {
    /// Parses a preset string (`cmp`, `nominal`, or `c1d`).
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if unrecognized.
    pub fn parse(tag: &str) -> Result<Self, DataError> {
        match tag.to_ascii_lowercase().as_str() {
            "cmp" => Ok(Self::Cmp),
            "nominal" | "nom" => Ok(Self::Nominal),
            "c1d" => Ok(Self::C1d),
            _ => Err(DataError::InvalidInput(format!(
                "unknown SpxCorePreset '{tag}' (expected cmp | nominal | c1d)"
            ))),
        }
    }

    /// Canonical serialized preset name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cmp => "cmp",
            Self::Nominal => "nominal",
            Self::C1d => "c1d",
        }
    }
}

/// Control-rod curtain / bank membership for axially movable absorbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlRodBank {
    /// Not a movable absorber rod.
    None,
    /// Inner curtain main control rod (`6` SCP SAs).
    ScpInner,
    /// Outer curtain main control rod (`15` SCP SAs).
    ScpOuter,
    /// Backup complementary shutdown rod (`3` SAC SAs).
    Sac,
}

impl ControlRodBank {
    /// Parse bank string tag.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if unrecognized.
    pub fn parse(tag: &str) -> Result<Self, DataError> {
        match tag {
            "None" | "none" => Ok(Self::None),
            "ScpInner" | "scp_inner" => Ok(Self::ScpInner),
            "ScpOuter" | "scp_outer" => Ok(Self::ScpOuter),
            "Sac" | "sac" => Ok(Self::Sac),
            _ => Err(DataError::InvalidInput(format!(
                "unknown ControlRodBank '{tag}'"
            ))),
        }
    }

    /// Canonical serialized tag string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::ScpInner => "ScpInner",
            Self::ScpOuter => "ScpOuter",
            Self::Sac => "Sac",
        }
    }
}

// - structures section                                                               - //

/// Metadata for a single hexagonal subassembly in `(q, r)` core coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssemblyEntry {
    /// Zero-based subassembly index in the core map.
    pub index: usize,
    /// Axial hex lattice coordinate `q`.
    pub q: i32,
    /// Axial hex lattice coordinate `r`.
    pub r: i32,
    /// Hexagonal ring index `max(|q|, |r|, |q + r|)`.
    pub ring: usize,
    /// Subassembly core zone.
    pub zone: AssemblyZone,
    /// Active/midplane `NuclearDataBundle` region ID string.
    pub region_id: String,
    /// Inlet orificing gagging zone (`0..=10`: `0..=6` fuel/blanket, `7` absorbers,
    /// `8` diluent, `9` reflector, `10` neutron guide).
    pub orifice_zone: usize,
    /// Control-rod bank tag (or `None`).
    pub cr_bank: ControlRodBank,
    /// Number of fuel, blanket, or absorber pins inside this subassembly.
    pub n_pins: usize,
}

/// Verified inventory summary across assemblies and physical pins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreInventory {
    /// Total hexagonal subassemblies (`919` full core, `307` 120° sector).
    pub n_total: usize,
    /// Inner-core MOX subassemblies (`190` full / `64` sector).
    pub n_ic_mox: usize,
    /// Outer-core MOX subassemblies (`168` full / `56` sector).
    pub n_oc_mox: usize,
    /// Radial blanket UO2 subassemblies (`225` full / `75` sector).
    pub n_rb: usize,
    /// Main SCP control-rod subassemblies (`21` full / `7` sector).
    pub n_scp: usize,
    /// Inner SCP curtain count (`6` full / `2` sector).
    pub n_scp_inner: usize,
    /// Outer SCP curtain count (`15` full / `5` sector).
    pub n_scp_outer: usize,
    /// Backup SAC shutdown subassemblies (`3` full / `1` sector).
    pub n_sac: usize,
    /// Steel diluent DIMEP subassemblies (`18` full / `6` sector in `CMP`).
    pub n_dimep: usize,
    /// Neutron guide subassemblies (`3` full / `1` sector).
    pub n_neutron_guide: usize,
    /// 316Ti steel reflector subassemblies (`291` full / `97` sector).
    pub n_refl: usize,
    /// Total physical MOX fuel pins (`97,018` full / `32,520` sector).
    pub total_mox_pins: usize,
    /// Total physical depleted UO2 blanket pins (`20,475` full / `6,825` sector).
    pub total_rb_pins: usize,
    /// Total physical B4C absorber pins (`744` full / `248` sector).
    pub total_absorber_pins: usize,
}

impl CoreInventory {
    /// Sum of fuel (`MOX`) and radial blanket (`UO2`) pins (`117,493` full core).
    #[must_use]
    pub const fn total_fuel_and_blanket_pins(&self) -> usize {
        self.total_mox_pins + self.total_rb_pins
    }
}

/// Canonical validated 2D core map (`919` full core or `307` 120° rotational sector).
#[derive(Clone, Debug, PartialEq)]
pub struct CoreMap {
    /// Descriptive core map identifier.
    pub name: String,
    /// Outermost hexagonal ring index (`R = 17` for Superphénix).
    pub outer_ring: usize,
    /// Cold (20 °C) diagrid flat-to-flat assembly pitch `[cm]` (`17.90` cm for Superphénix).
    pub pitch_cold_cm: f64,
    /// True if this map represents the `120°` (`307`-SA) rotational sector.
    pub sector_120: bool,
    /// Ordered assembly descriptors.
    pub assemblies: Vec<AssemblyEntry>,
}

// - functions section                                                                - //

/// Returns true if `(q, r)` belongs to the connected 120° fundamental wedge (`r > 0 && q + r >= 0`,
/// or center `(0, 0)`), whose 3-fold orbits `R120(q, r) = (-q - r, q)` tile the entire hexagon
/// (Creusot `C23`: exactly one orbit image per non-centre hexagon). Total on `i32`.
#[must_use]
pub fn in_sector120_fundamental(q: i32, r: i32) -> bool {
    sector120_contains(q, r)
}

/// Hexagonal ring index `max(|q|, |r|, |q + r|)` (Creusot `C23`), or `usize::MAX` for coordinates
/// outside `|q|, |r| <= HEX_COORD_MAX`, which therefore fail every ring check instead of
/// overflowing (`load_core_map` reads them from untrusted JSON).
#[must_use]
pub fn hex_ring_of(q: i32, r: i32) -> usize {
    hex_ring_checked(q, r)
        .map_or(usize::MAX, |m| usize::try_from(m).unwrap_or(usize::MAX))
}

/// Canonical 120° fundamental representative `(fq, fr)` of the orbit of `(q, r)` under
/// `R120(q, r) = (-q - r, q)` (Creusot `C23`: inside the sector, same ring, an orbit image), or
/// `None` outside the coordinate domain `|q|, |r| <= HEX_COORD_MAX`.
#[must_use]
pub fn canonical_sector120_coord(q: i32, r: i32) -> Option<(i32, i32)> {
    hex_sector120_canonical(q, r)
}

/// Inner-core MOX Ring-9 flat extensions completing the circularized 217-hex IC envelope (`6` full).
const SPX_IC_RING9_SECTOR: [(i32, i32); 2] = [(5, 4), (-5, 9)];
/// Ring-8 corners excluded from the circularized Inner Core (`6` full; become OC/SCP/RB).
const SPX_IC_EXCL_RING8_SECTOR: [(i32, i32); 2] = [(0, 8), (-8, 8)];
/// Ring-11 corners excluded from the circularized Outer Core (`6` full; become inner RB).
const SPX_OC_EXCL_RING11_SECTOR: [(i32, i32); 2] = [(0, 11), (-11, 11)];
/// Smooth 3-hex Ring-12 flat strips completing the 183-hex OC envelope (`9` full, `400` core total).
const SPX_OC_RING12_SECTOR: [(i32, i32); 3] = [(5, 7), (6, 6), (7, 5)];
/// `3` protruding Neutron Guides on Ring 12 (`0°, 120°, 240°`), each poking 1 hex into RB (`2` OC + `4` RB nbrs).
const SPX_NEUTRON_GUIDE_SECTOR: [(i32, i32); 1] = [(-6, 12)];
/// `6` inner-curtain SCP rods (B1--B6): regular 6-fold hexagon on Ring 4 (`0°,60°,120°,180°,240°,300°`).
const SPX_SCP_INNER_SECTOR: [(i32, i32); 2] = [(2, 2), (-2, 4)];
/// `15` outer-curtain SCP rods (B7--B21): `5` per 120° sector along the IC/OC interface (pairwise dist `>= 3`).
const SPX_SCP_OUTER_SECTOR: [(i32, i32); 5] = [(7, 2), (4, 5), (0, 8), (-4, 9), (-7, 9)];
/// `3` backup SAC shutdown rods on Ring 5 (`30°, 150°, 270°`), strictly inside IC between SCP curtains.
const SPX_SAC_SECTOR: [(i32, i32); 1] = [(-5, 5)];
/// `3` central start-up DIMEP dummies on Ring 2 (`90°, 210°, 330°`), inside the Ring-4 inner SCP curtain.
const SPX_DIMEP_CENTRAL_SECTOR: [(i32, i32); 1] = [(0, 2)];
/// `15` outer DIMEP dummies directly face-adjacent (`1`-for-`1`, `hex_dist == 1`) to the `15` outer SCPs on IC side.
const SPX_DIMEP_OUTER_SECTOR: [(i32, i32); 5] =
    [(6, 2), (3, 5), (0, 7), (-3, 8), (-6, 8)];
/// `3` Ring-14 corners assigned to `SteelReflector` to preserve exact `225` RB / `291` Refl inventory.
const SPX_RB_EXCL_RING14_SECTOR: [(i32, i32); 1] = [(-14, 14)];
/// `33` C1D checkerboard inner-core dummies (`11` per sector, pairwise dist `>= 2` across the full core).
const SPX_C1D_EXTRA_DUMMY_SECTOR: [(i32, i32); 11] = [
    (-3, 3),
    (4, 1),
    (-4, 5),
    (1, 4),
    (-1, 5),
    (3, 3),
    (-3, 6),
    (5, 2),
    (-5, 7),
    (2, 5),
    (-2, 7),
];

/// Classifies a canonical 120° sector coordinate `(fq, fr)` on `ring` into
/// `(zone, cr_bank, orifice_zone)` with precedence: absorber banks & neutron guides,
/// `DIMEP` diluents (replaced by `IC_MOX` in `Nominal`), `IC_MOX` (minus `C1D` extras),
/// `OC_MOX`, `RadialBlanket`, then `SteelReflector`.
fn classify_spx_sector_coord(
    fq: i32,
    fr: i32,
    ring: usize,
    preset: SpxCorePreset,
) -> (AssemblyZone, ControlRodBank, usize) {
    if SPX_SCP_INNER_SECTOR.contains(&(fq, fr)) {
        return (AssemblyZone::MainControlRod, ControlRodBank::ScpInner, 7);
    }
    if SPX_SCP_OUTER_SECTOR.contains(&(fq, fr)) {
        return (AssemblyZone::MainControlRod, ControlRodBank::ScpOuter, 7);
    }
    if SPX_SAC_SECTOR.contains(&(fq, fr)) {
        return (AssemblyZone::BackupShutdown, ControlRodBank::Sac, 7);
    }
    if SPX_NEUTRON_GUIDE_SECTOR.contains(&(fq, fr)) {
        return (AssemblyZone::NeutronGuide, ControlRodBank::None, 10);
    }
    if SPX_DIMEP_CENTRAL_SECTOR.contains(&(fq, fr))
        || SPX_DIMEP_OUTER_SECTOR.contains(&(fq, fr))
    {
        if preset == SpxCorePreset::Nominal {
            let orif = usize::from(ring > 3);
            return (AssemblyZone::InnerCoreMox, ControlRodBank::None, orif);
        }
        return (AssemblyZone::SteelDiluent, ControlRodBank::None, 8);
    }
    if ring <= 7
        || (ring == 8 && !SPX_IC_EXCL_RING8_SECTOR.contains(&(fq, fr)))
        || SPX_IC_RING9_SECTOR.contains(&(fq, fr))
    {
        if preset == SpxCorePreset::C1d && SPX_C1D_EXTRA_DUMMY_SECTOR.contains(&(fq, fr))
        {
            return (AssemblyZone::SteelDiluent, ControlRodBank::None, 8);
        }
        let orif = usize::from(ring > 3);
        return (AssemblyZone::InnerCoreMox, ControlRodBank::None, orif);
    }
    if ring <= 10
        || (ring == 11 && !SPX_OC_EXCL_RING11_SECTOR.contains(&(fq, fr)))
        || SPX_OC_RING12_SECTOR.contains(&(fq, fr))
    {
        let orif = if ring <= 10 { 2 } else { 3 };
        return (AssemblyZone::OuterCoreMox, ControlRodBank::None, orif);
    }
    if ring <= 13 || (ring == 14 && !SPX_RB_EXCL_RING14_SECTOR.contains(&(fq, fr))) {
        let orif = if ring <= 12 {
            4
        } else if ring == 13 {
            5
        } else {
            6
        };
        return (AssemblyZone::RadialBlanket, ControlRodBank::None, orif);
    }
    (AssemblyZone::SteelReflector, ControlRodBank::None, 9)
}

impl CoreMap {
    /// Builds the canonical 919-assembly Superphénix CMP core map (`R = 17`, `P_SA = 17.90 cm`)
    /// matching Garcia, Sciora & Rimpault (2019) Figs. 1--4 (`190 IC, 168 OC, 225 RB, 21 SCP,
    /// 3 SAC, 18 DIMEP, 3 NG, 291 Refl`, `117,493` fuel+blanket pins and `744` B4C pins).
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if any `atome-kernel` `hexgeom` or inventory check fails.
    pub fn superphenix_919() -> Result<Self, DataError> {
        Self::superphenix_919_preset(SpxCorePreset::Cmp)
    }

    /// Builds the Superphénix nominal 919-assembly core map with all `18` start-up `DIMEP`
    /// diluents replaced by `IC_MOX` fuel (`208 IC, 168 OC = 376 MOX, 0 DIMEP`).
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if any `atome-kernel` `hexgeom` or inventory check fails.
    pub fn superphenix_919_nominal() -> Result<Self, DataError> {
        Self::superphenix_919_preset(SpxCorePreset::Nominal)
    }

    /// Builds the Superphénix *Cœur de Première Divergence* (`C1D`) 919-assembly core map
    /// (`325` MOX = `157 IC + 168 OC`, `51 DIMEP` = `18 CMP + 33 checkerboard IC dummies`).
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if any `atome-kernel` `hexgeom` or inventory check fails.
    pub fn superphenix_919_c1d() -> Result<Self, DataError> {
        Self::superphenix_919_preset(SpxCorePreset::C1d)
    }

    /// Builds the 919-assembly Superphénix core map for the given [`SpxCorePreset`].
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if any `atome-kernel` `hexgeom` or inventory check fails.
    pub fn superphenix_919_preset(preset: SpxCorePreset) -> Result<Self, DataError> {
        let outer_ring = 17_usize;
        let expected_total = hex_patch_count(outer_ring);
        let n_i32 = i32::try_from(outer_ring)
            .map_err(|_| DataError::InvalidInput("outer_ring overflow".to_string()))?;
        let mut assemblies = Vec::with_capacity(expected_total);
        for q in -n_i32..=n_i32 {
            // Clip `r` to the regular axial hexagon `max(|q|, |r|, |q + r|) <= R`.
            let r1 = (-n_i32).max(-q - n_i32);
            let r2 = n_i32.min(-q + n_i32);
            for r in r1..=r2 {
                let ring = hex_ring_of(q, r);
                let (fq, fr) = canonical_sector120_coord(q, r).ok_or_else(|| {
                    DataError::InvalidInput(format!(
                        "coordinate ({q}, {r}) outside C23 domain"
                    ))
                })?;
                let (zone, cr_bank, orifice_zone) =
                    classify_spx_sector_coord(fq, fr, ring, preset);
                assemblies.push(AssemblyEntry {
                    index: assemblies.len(),
                    q,
                    r,
                    ring,
                    zone,
                    region_id: zone.default_region_id().to_string(),
                    orifice_zone,
                    cr_bank,
                    n_pins: zone.default_pin_count(),
                });
            }
        }
        let name = match preset {
            SpxCorePreset::Cmp => "Superphenix-919-CMP",
            SpxCorePreset::Nominal => "Superphenix-919-Nominal",
            SpxCorePreset::C1d => "Superphenix-919-C1D",
        };
        let map = Self {
            name: name.to_string(),
            outer_ring,
            pitch_cold_cm: 17.90,
            sector_120: false,
            assemblies,
        };
        let inv = map.validate()?;
        let (exp_ic, exp_oc, exp_dimep, exp_pins) = match preset {
            SpxCorePreset::Cmp => (190, 168, 18, 117_493),
            SpxCorePreset::Nominal => (208, 168, 0, 122_371),
            SpxCorePreset::C1d => (157, 168, 51, 108_550),
        };
        if inv.n_total != 919
            || inv.n_ic_mox != exp_ic
            || inv.n_oc_mox != exp_oc
            || inv.n_rb != 225
            || inv.n_scp != 21
            || inv.n_scp_inner != 6
            || inv.n_scp_outer != 15
            || inv.n_sac != 3
            || inv.n_dimep != exp_dimep
            || inv.n_neutron_guide != 3
            || inv.n_refl != 291
            || inv.total_fuel_and_blanket_pins() != exp_pins
        {
            return Err(DataError::InvalidCoreMap(format!(
                "canonical Superphenix-919 ({}) inventory mismatch: {inv:?}",
                preset.as_str()
            )));
        }
        Ok(map)
    }

    /// Extracts the connected 120° rotational symmetry sector (`307` SAs for `R = 17`)
    /// verified against `atome_kernel::hexgeom::hex_sector120_count`.
    ///
    /// # Errors
    /// Returns `DataError::InvalidCoreMap` if sector count mismatches `hex_sector120_count`.
    pub fn to_sector_120(&self) -> Result<Self, DataError> {
        let mut sector_assemblies = Vec::new();
        for sa in &self.assemblies {
            if in_sector120_fundamental(sa.q, sa.r) {
                let mut entry = sa.clone();
                entry.index = sector_assemblies.len();
                sector_assemblies.push(entry);
            }
        }
        let expected = hex_sector120_count(self.outer_ring);
        if sector_assemblies.len() != expected {
            return Err(DataError::InvalidCoreMap(format!(
                "120-deg sector count {} != C17 hex_sector120_count({})={expected}",
                sector_assemblies.len(),
                self.outer_ring
            )));
        }
        let sector = Self {
            name: format!("{}-Sector120", self.name),
            outer_ring: self.outer_ring,
            pitch_cold_cm: self.pitch_cold_cm,
            sector_120: true,
            assemblies: sector_assemblies,
        };
        let _ = sector.validate()?;
        Ok(sector)
    }

    /// Validates coordinates, pin counts, index ordering, bank/zone consistency, and returns the [`CoreInventory`].
    ///
    /// # Errors
    /// Returns `DataError::InvalidCoreMap` on invalid pitch, duplicates, out-of-range coordinates, or pin mismatches.
    pub fn validate(&self) -> Result<CoreInventory, DataError> {
        if !self.pitch_cold_cm.is_finite() || self.pitch_cold_cm <= 0.0 {
            return Err(DataError::InvalidCoreMap(
                "CoreMap pitch_cold_cm must be finite and > 0".to_string(),
            ));
        }
        // The C17 counts are proved only for `outer_ring <= HEX_MAX_RING` (their precondition);
        // a map read from untrusted JSON must be rejected before calling them.
        if self.outer_ring > HEX_MAX_RING {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap outer_ring {} exceeds the supported maximum {HEX_MAX_RING}",
                self.outer_ring
            )));
        }
        let expected_n = if self.sector_120 {
            hex_sector120_count(self.outer_ring)
        } else {
            hex_patch_count(self.outer_ring)
        };
        if self.assemblies.len() != expected_n {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly count {} != expected {expected_n} (outer_ring={}, sector_120={})",
                self.assemblies.len(),
                self.outer_ring,
                self.sector_120
            )));
        }
        let mut seen = BTreeSet::new();
        let mut inv = CoreInventory {
            n_total: self.assemblies.len(),
            n_ic_mox: 0,
            n_oc_mox: 0,
            n_rb: 0,
            n_scp: 0,
            n_scp_inner: 0,
            n_scp_outer: 0,
            n_sac: 0,
            n_dimep: 0,
            n_neutron_guide: 0,
            n_refl: 0,
            total_mox_pins: 0,
            total_rb_pins: 0,
            total_absorber_pins: 0,
        };
        for (idx, sa) in self.assemblies.iter().enumerate() {
            self.validate_assembly_entry(idx, sa, &mut seen, &mut inv)?;
        }
        Ok(inv)
    }

    /// Validates one assembly entry's index, ring, uniqueness, sector membership, pin count,
    /// region ID safety, orifice zone, and control-rod bank consistency, updating `inv`.
    fn validate_assembly_entry(
        &self,
        idx: usize,
        sa: &AssemblyEntry,
        seen: &mut BTreeSet<(i32, i32)>,
        inv: &mut CoreInventory,
    ) -> Result<(), DataError> {
        if sa.index != idx {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap entry index {} != position {idx}",
                sa.index
            )));
        }
        let ring = hex_ring_of(sa.q, sa.r);
        if ring != sa.ring || ring > self.outer_ring {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} ring {} invalid for ({}, {})",
                sa.ring, sa.q, sa.r
            )));
        }
        if !seen.insert((sa.q, sa.r)) {
            return Err(DataError::InvalidCoreMap(format!(
                "duplicate CoreMap coordinate ({}, {})",
                sa.q, sa.r
            )));
        }
        // With the count (`C17`) and distinctness checks, sector membership pins a 120° map
        // to exactly the fundamental sector: `C23` enumerates its `R(R + 1) + 1` hexagons.
        if self.sector_120 && !in_sector120_fundamental(sa.q, sa.r) {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} ({}, {}) lies outside the 120-deg sector (C23)",
                sa.q, sa.r
            )));
        }
        if sa.n_pins != sa.zone.default_pin_count() {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} pin count {} mismatches zone {:?}",
                sa.n_pins, sa.zone
            )));
        }
        if sa.region_id.is_empty()
            || sa.region_id.contains('/')
            || sa.region_id.contains('\\')
            || sa.region_id.contains('\0')
            || sa.region_id == "."
            || sa.region_id.contains("..")
        {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} has unsafe region_id '{}'",
                sa.region_id
            )));
        }
        if sa.orifice_zone > 10 {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} orifice_zone {} exceeds maximum 10",
                sa.orifice_zone
            )));
        }
        let bank_ok = match sa.zone {
            AssemblyZone::MainControlRod => {
                matches!(
                    sa.cr_bank,
                    ControlRodBank::ScpInner | ControlRodBank::ScpOuter
                )
            }
            AssemblyZone::BackupShutdown => sa.cr_bank == ControlRodBank::Sac,
            _ => sa.cr_bank == ControlRodBank::None,
        };
        if !bank_ok {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} cr_bank {:?} inconsistent with zone {:?}",
                sa.cr_bank, sa.zone
            )));
        }
        match sa.zone {
            AssemblyZone::InnerCoreMox => {
                inv.n_ic_mox += 1;
                inv.total_mox_pins += sa.n_pins;
            }
            AssemblyZone::OuterCoreMox => {
                inv.n_oc_mox += 1;
                inv.total_mox_pins += sa.n_pins;
            }
            AssemblyZone::RadialBlanket => {
                inv.n_rb += 1;
                inv.total_rb_pins += sa.n_pins;
            }
            AssemblyZone::MainControlRod => {
                inv.n_scp += 1;
                inv.total_absorber_pins += sa.n_pins;
                match sa.cr_bank {
                    ControlRodBank::ScpInner => inv.n_scp_inner += 1,
                    ControlRodBank::ScpOuter => inv.n_scp_outer += 1,
                    _ => {}
                }
            }
            AssemblyZone::BackupShutdown => {
                inv.n_sac += 1;
                inv.total_absorber_pins += sa.n_pins;
            }
            AssemblyZone::SteelDiluent => inv.n_dimep += 1,
            AssemblyZone::NeutronGuide => inv.n_neutron_guide += 1,
            AssemblyZone::SteelReflector => inv.n_refl += 1,
        }
        Ok(())
    }
}

/// Tier 1 reconstructed pin-by-pin core power map (`117,493` fuel+blanket pins in full core).
#[derive(Clone, Debug, PartialEq)]
pub struct PinReconResult {
    /// Exclusive prefix-sum offset array (`len == n_sa + 1`) built via Creusot `C16`.
    pub sa_pin_offsets: Vec<u32>,
    /// Reconstructed individual pin powers `[W]` (`len == total_fuel_and_blanket_pins`).
    pub pin_powers_w: Vec<f64>,
    /// Intra-assembly peaking factor `F_q_sa = P_pin_max / P_pin_avg` per assembly (`1.0` for non-fuel).
    pub fq_per_sa: Vec<f64>,
    /// Maximum single-pin power `[W]` per assembly (`0.0` if non-fuel).
    pub peak_pin_power_w_per_sa: Vec<f64>,
    /// 0-based pin index of the peak pin within each assembly.
    pub peak_pin_local_idx: Vec<usize>,
    /// Maximum relative power conservation error `|sum_i P_pin[i] - P_SA| / P_SA`.
    pub max_conservation_rel_err: f64,
    /// Global peak pin index `(sa_idx, local_pin_idx, power_w)` across the entire core.
    pub global_peak_pin: (usize, usize, f64),
}

/// Writes reconstructed pin powers `[W]` into `pin_slice` (`len == np`) using bundle form
/// factors weighted by a capped radial cosine tilt (`<= 0.15`), renormalized to conserve `p_sa`.
/// Returns `(peak_pin_w, peak_local_idx, fq, conservation_rel_err)`.
fn reconstruct_single_sa_pins(
    sa: &AssemblyEntry,
    np: usize,
    p_sa: f64,
    tilt_opt: Option<f64>,
    bundle: &NuclearDataBundle,
    pin_slice: &mut [f64],
) -> Result<(f64, usize, f64, f64), DataError> {
    let reg_idx = bundle
        .manifest()
        .region_ids
        .iter()
        .position(|r| r == &sa.region_id);
    let form_opt = reg_idx.and_then(|ri| bundle.pin_form_factors(ri));
    let tilt = tilt_opt.unwrap_or(0.0).min(0.15);
    let np_f = f64::from(usize_to_u32(np)?);
    let p_avg = p_sa / np_f;

    let mut weights = Vec::with_capacity(np);
    let mut w_sum = 0.0_f64;
    for local_p in 0..np {
        let base_f = form_opt
            .and_then(|ff| ff.get(local_p).copied())
            .unwrap_or(1.0);
        let tilt_phase = if local_p == 0 {
            0.0
        } else {
            let (ring, pos) = atome_kernel::hexgeom::hex_index_to_ring_pos(local_p);
            let ring_len = 6 * ring;
            let angle = 2.0 * std::f64::consts::PI * f64::from(usize_to_u32(pos)?)
                / f64::from(usize_to_u32(ring_len)?);
            // Linear radial attenuation reaching 1.0 at ring 9 (271-pin MOX outer edge).
            angle.cos() * (f64::from(usize_to_u32(ring)?) / 9.0).min(1.0)
        };
        // Floor weights above zero so skewed tilts never produce negative pin powers.
        let w = (base_f * (1.0 + tilt * tilt_phase)).max(1.0e-6);
        w_sum += w;
        weights.push(w);
    }

    let scale = np_f / w_sum;
    let mut sa_sum = 0.0_f64;
    let mut local_max = 0.0_f64;
    let mut local_best = 0_usize;
    for (local_p, dst) in pin_slice.iter_mut().enumerate() {
        let pw = p_avg * weights[local_p] * scale;
        *dst = pw;
        sa_sum += pw;
        if pw > local_max {
            local_max = pw;
            local_best = local_p;
        }
    }
    let rel_err = if p_sa > 0.0 {
        (sa_sum - p_sa).abs() / p_sa
    } else {
        0.0
    };
    let fq = if p_avg > 0.0 { local_max / p_avg } else { 1.0 };
    Ok((local_max, local_best, fq, rel_err))
}

/// Reconstructs individual pin powers for every fuel and blanket pin (`117,493` pins on `919`-SA
/// core) by combining per-assembly power `sa_power_w[sa]` with Schema v1.5 `/pin_recon/{reg}/form_factors`
/// and optional intra-assembly flux gradient tilt `sa_tilt_amp[sa]`.
///
/// Exact assembly power conservation `sum_p P_pin[p] == P_SA` is preserved to machine precision.
///
/// # Errors
/// Returns `DataError::InvalidInput` if lengths mismatch or power inputs are negative/non-finite.
pub fn reconstruct_core_pin_powers(
    map: &CoreMap,
    sa_power_w: &[f64],
    sa_tilt_amp: Option<&[f64]>,
    bundle: &NuclearDataBundle,
) -> Result<PinReconResult, DataError> {
    let n_sa = map.assemblies.len();
    if sa_power_w.len() != n_sa || sa_power_w.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(DataError::InvalidInput(
            "sa_power_w length mismatch or negative/non-finite value".to_string(),
        ));
    }
    if let Some(tilt) = sa_tilt_amp
        && (tilt.len() != n_sa || tilt.iter().any(|&v| !v.is_finite() || v < 0.0))
    {
        return Err(DataError::InvalidInput(
            "sa_tilt_amp length mismatch or invalid value".to_string(),
        ));
    }

    let pin_counts: Vec<usize> = map
        .assemblies
        .iter()
        .map(|sa| match sa.zone {
            AssemblyZone::InnerCoreMox
            | AssemblyZone::OuterCoreMox
            | AssemblyZone::RadialBlanket => sa.n_pins,
            _ => 0,
        })
        .collect();
    let ptr_usize = exclusive_prefix_sum(&pin_counts)?;
    let mut sa_pin_offsets = Vec::with_capacity(ptr_usize.len());
    for &p in &ptr_usize {
        sa_pin_offsets.push(usize_to_u32(p)?);
    }
    let total_pins = *ptr_usize.last().unwrap_or(&0);
    let mut pin_powers_w = vec![0.0_f64; total_pins];
    let mut fq_per_sa = vec![1.0_f64; n_sa];
    let mut peak_pin_power_w_per_sa = vec![0.0_f64; n_sa];
    let mut peak_pin_local_idx = vec![0_usize; n_sa];
    let mut max_conservation_rel_err = 0.0_f64;
    let mut global_peak = (0_usize, 0_usize, 0.0_f64);

    for (a_idx, sa) in map.assemblies.iter().enumerate() {
        let np = pin_counts[a_idx];
        if np == 0 {
            continue;
        }
        let start = ptr_usize[a_idx];
        let end = ptr_usize[a_idx + 1];
        let (local_max, local_best, fq, err) = reconstruct_single_sa_pins(
            sa,
            np,
            sa_power_w[a_idx],
            sa_tilt_amp.map(|t| t[a_idx]),
            bundle,
            &mut pin_powers_w[start..end],
        )?;
        fq_per_sa[a_idx] = fq;
        peak_pin_power_w_per_sa[a_idx] = local_max;
        peak_pin_local_idx[a_idx] = local_best;
        max_conservation_rel_err = max_conservation_rel_err.max(err);
        if local_max > global_peak.2 {
            global_peak = (a_idx, local_best, local_max);
        }
    }

    Ok(PinReconResult {
        sa_pin_offsets,
        pin_powers_w,
        fq_per_sa,
        peak_pin_power_w_per_sa,
        peak_pin_local_idx,
        max_conservation_rel_err,
        global_peak_pin: global_peak,
    })
}

/// Cryptographic provenance stamped into every M7a validation scorecard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScorecardProvenance {
    /// Repository Git SHA (`git rev-parse HEAD` or `"unknown"`).
    pub git_sha: String,
    /// Loaded `NuclearDataBundle` SHA-256 digest (or `"builtin-synthetic-spx-v15"`).
    pub bundle_sha256: String,
    /// Schema version string (`"1.0.0"` or `"1.5.0"`).
    pub schema_version: String,
    /// Library tag (`"JEFF-3.3"` or `"SYNTHETIC-SPX-V15"`).
    pub library_id: String,
    /// Upstream NJOY version recorded in manifest.
    pub njoy_version: String,
    /// Upstream `OpenMC` version recorded in manifest.
    pub openmc_version: String,
    /// Host CPU/OS description.
    pub host_hardware: String,
    /// Where the Superphénix core map came from (`file:<repo-relative path>`, `env:<path>` or
    /// `builtin:superphenix_919`).
    pub core_map_source: String,
    /// SHA-256 of the core map's canonical JSON (identical for the committed file and the
    /// builtin map exactly when their content is identical).
    pub core_map_sha256: String,
}

/// Superphénix Start-Up Part I (`Conf1`/`Conf2`) scorecard metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct SpxStartupResult {
    /// Number of hexagonal subassemblies simulated (`919` full core or `307` sector).
    pub n_assemblies: usize,
    /// Total 3D prism FVM cells solved.
    pub n_cells_3d: usize,
    /// Axial layer count.
    pub n_axial: usize,
    /// Total reconstructed fuel+blanket pins (`117,493` full / `39,345` sector).
    pub n_reconstructed_pins: usize,
    /// Total explicit radial TDMA pins solved (`941` full / `315` sector).
    pub n_explicit_tdma_pins: usize,
    /// `Conf1` (all rods out) effective multiplication factor at the bench state temperatures.
    pub keff_conf1: f64,
    /// `Conf2` (both SCP banks inserted 40 %) effective multiplication factor at the bench state
    /// temperatures.
    pub keff_conf2: f64,
    /// Discrete adjoint criticality mismatch `|k_adj - k_fwd|` `[pcm]`.
    pub adjoint_mismatch_pcm: f64,
    /// `1/3` (`120°`, `307`-SA) rotational sector vs. `919`-SA full-core `k_eff` parity `[pcm]`;
    /// `NaN` when not evaluated (sector runs, or Tri(k) meshes whose sector is not an exact
    /// quotient).
    pub sector120_mismatch_pcm: f64,
    /// Effective delayed neutron fraction `beta_eff` `[pcm]`.
    pub beta_eff_pcm: f64,
    /// Prompt neutron generation time `Lambda` `[s]` (using unscaled `F`).
    pub lambda_gen_s: f64,
    /// Whole-core fuel Doppler constant `K_D = d rho / d ln T_fuel` `[pcm]` (U/Pu temperatures
    /// raised from 600 K to 1500 K).
    pub doppler_kd_pcm: f64,
    /// Total fissile sodium void worth `(k_void - k_ref)/(k_void*k_ref)` `[pcm]`.
    pub na_void_total_pcm: f64,
    /// Inner-core (`IC`) sodium void worth `[pcm]`.
    pub na_void_ic_pcm: f64,
    /// Total 21-SCP bank reactivity worth (100% - 0%) `[pcm]`.
    pub csd_total_worth_pcm: f64,
    /// Coupled global TH steady energy balance relative error.
    pub th_energy_bal_rel_err: f64,
    /// Radial blanket sodium flow fraction `[%]`.
    pub rb_flow_frac_pct: f64,
    /// Peak average-pin fuel centerline temperature `[K]`.
    pub t_fuel_avg_max_k: f64,
    /// Peak hot-pin (reconstructed `F_q`) fuel centerline temperature `[K]`.
    pub t_fuel_peak_max_k: f64,
    /// Peak inner cladding wall temperature `[K]`.
    pub t_clad_inner_peak_k: f64,
    /// Maximum sodium outlet temperature `[K]`.
    pub t_na_out_max_k: f64,
    /// Peak pin-power reconstruction conservation relative error.
    pub pin_recon_cons_err: f64,
    /// Wall-clock runtime `[s]`.
    pub wall_time_s: f64,
    /// Radial mesh subdivision (`hex1`, `tri1`, ...).
    pub mesh_subdivision: String,
    /// Prism cells per hexagon in each axial layer (`1` for `hex1`, `6 k^2` for `tri<k>`).
    pub cells_per_hex: usize,
    /// Energy groups of the bundle used.
    pub n_groups: usize,
    /// Where the core map came from (see [`ScorecardProvenance::core_map_source`]).
    pub core_map_source: String,
    /// SHA-256 of the core map's canonical JSON.
    pub core_map_sha256: String,
}

/// OECD/NEA SFR 365-EFPD burnup benchmark metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct OecdBurnupResult {
    /// Depletion steps simulated.
    pub n_steps: usize,
    /// Final cycle burnup `[GWd/tHM]`.
    pub final_burnup_gwd_thm: f64,
    /// Beginning-of-cycle `k_eff`.
    pub keff_boc: f64,
    /// End-of-cycle `k_eff`.
    pub keff_eoc: f64,
    /// Cycle reactivity swing `[pcm]`.
    pub delta_rho_pcm: f64,
    /// Beginning-of-cycle breeding ratio `BR`.
    pub br_boc: f64,
    /// End-of-cycle breeding ratio `BR`.
    pub br_eoc: f64,
    /// Net fissile Plutonium change `(Pu_EOC - Pu_BOC) / Pu_BOC` `[%]`.
    pub fissile_pu_change_pct: f64,
    /// Wall-clock runtime `[s]`.
    pub wall_time_s: f64,
}

/// Superphénix Part II & Phénix EOL Control Rod Withdrawal (`IAEA-TECDOC-1742`) transient metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct CrwTransientResult {
    /// Superphénix `-25 pcm` NRI peak PCQM macro-step reached `[ms]`.
    pub spx_nri_max_macro_dt_ms: f64,
    /// Superphénix `-25 pcm` NRI settled relative power at `t = 20 s`.
    pub spx_nri_final_rel_power: f64,
    /// Phénix EOL CRW peak relative power (with `w_pad > 0` ACLP flowering).
    pub phenix_crw_aclp_peak_rel_power: f64,
    /// Phénix EOL CRW peak relative power without ACLP flowering (`w_pad = 0.0`).
    pub phenix_crw_no_aclp_peak_rel_power: f64,
    /// Phénix EOL CRW peak outlet sodium temperature rise (`w_pad = 0.5`) `[K]`.
    pub phenix_crw_aclp_dt_out_k: f64,
    /// Phénix EOL CRW peak outlet sodium temperature rise (`w_pad = 0.0`) `[K]`.
    pub phenix_crw_no_aclp_dt_out_k: f64,
    /// Phénix EOL CRW peak fuel temperature `[K]`.
    pub phenix_crw_peak_fuel_k: f64,
    /// Phénix EOL CRW peak inner cladding temperature `[K]`.
    pub phenix_crw_peak_clad_inner_k: f64,
    /// Wall-clock runtime `[s]`.
    pub wall_time_s: f64,
}

/// Complete Milestone 7a international SFR validation scorecard.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkScorecard {
    /// Provenance & tool metadata.
    pub provenance: ScorecardProvenance,
    /// Superphénix Start-Up Part I full-core results.
    pub spx_startup: SpxStartupResult,
    /// OECD/NEA SFR burnup cycle results.
    pub oecd_burnup: OecdBurnupResult,
    /// Superphénix Part II & Phénix EOL CRW transient results.
    pub crw_transient: CrwTransientResult,
    /// Total scorecard wall-clock time `[s]`.
    pub total_wall_time_s: f64,
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit tests fail closed via Result unwrap"
)]
mod tests {
    use super::*;

    #[test]
    fn superphenix_919_inventory_is_exact() {
        let map = CoreMap::superphenix_919().unwrap();
        let inv = map.validate().unwrap();
        assert_eq!(
            (inv.n_total, inv.n_ic_mox, inv.n_oc_mox, inv.n_rb),
            (919, 190, 168, 225)
        );
        assert_eq!(
            (
                inv.n_scp,
                inv.n_scp_inner,
                inv.n_scp_outer,
                inv.n_sac,
                inv.n_dimep,
                inv.n_neutron_guide,
                inv.n_refl
            ),
            (21, 6, 15, 3, 18, 3, 291)
        );
        assert_eq!(
            (
                inv.total_mox_pins,
                inv.total_rb_pins,
                inv.total_fuel_and_blanket_pins(),
                inv.total_absorber_pins
            ),
            (97_018, 20_475, 117_493, 744)
        );
    }

    #[test]
    fn superphenix_sector120_inventory_is_exact() {
        let sec = CoreMap::superphenix_919().unwrap().to_sector_120().unwrap();
        let sec_inv = sec.validate().unwrap();
        assert_eq!(
            (
                sec_inv.n_total,
                sec_inv.n_ic_mox,
                sec_inv.n_oc_mox,
                sec_inv.n_rb
            ),
            (307, 64, 56, 75)
        );
        assert_eq!(
            (
                sec_inv.n_scp,
                sec_inv.n_scp_inner,
                sec_inv.n_scp_outer,
                sec_inv.n_sac,
                sec_inv.n_dimep,
                sec_inv.n_neutron_guide,
                sec_inv.n_refl
            ),
            (7, 2, 5, 1, 6, 1, 97)
        );
        assert_eq!(sec_inv.total_fuel_and_blanket_pins(), 39_345);
    }

    fn hex_dist(a: (i32, i32), b: (i32, i32)) -> i32 {
        let dq = a.0 - b.0;
        let dr = a.1 - b.1;
        dq.abs().max(dr.abs()).max((dq + dr).abs())
    }

    fn hex_xy_unit(q: i32, r: i32) -> (f64, f64) {
        let qf = f64::from(q);
        let rf = f64::from(r);
        (0.5 * 3.0_f64.sqrt() * qf, rf + 0.5 * qf)
    }

    #[test]
    fn superphenix_cmp_topological_and_c3_invariants() {
        use std::collections::BTreeMap;

        let map = CoreMap::superphenix_919().unwrap();
        let by_qr: BTreeMap<(i32, i32), &AssemblyEntry> =
            map.assemblies.iter().map(|a| ((a.q, a.r), a)).collect();

        // 1. Exact C3 (120°) rotational symmetry across every zone, bank, orifice, region, and pin count.
        for sa in &map.assemblies {
            let rot = (-sa.q - sa.r, sa.q);
            let partner = by_qr[&rot];
            assert_eq!(
                (
                    partner.zone,
                    partner.cr_bank,
                    partner.orifice_zone,
                    &partner.region_id,
                    partner.n_pins
                ),
                (
                    sa.zone,
                    sa.cr_bank,
                    sa.orifice_zone,
                    &sa.region_id,
                    sa.n_pins
                ),
                "C3 symmetry broken between ({}, {}) and {:?}",
                sa.q,
                sa.r,
                rot
            );
        }

        // 2. 6 inner SCP rods form a regular 6-fold hexagon on Ring 4.
        let scp_in: Vec<&AssemblyEntry> = map
            .assemblies
            .iter()
            .filter(|a| {
                a.zone == AssemblyZone::MainControlRod
                    && a.cr_bank == ControlRodBank::ScpInner
            })
            .collect();
        assert_eq!(scp_in.len(), 6);
        let mut in_angles: Vec<f64> = scp_in
            .iter()
            .map(|a| {
                assert_eq!(a.ring, 4);
                let (x, y) = hex_xy_unit(a.q, a.r);
                let rad = x.hypot(y);
                assert!((rad - 2.0 * 3.0_f64.sqrt()).abs() < 1.0e-12);
                y.atan2(x).to_degrees().rem_euclid(360.0)
            })
            .collect();
        in_angles.sort_by(f64::total_cmp);
        for (k, &deg) in in_angles.iter().enumerate() {
            assert!((deg - f64::from(u32::try_from(k).unwrap()) * 60.0).abs() < 1.0e-9);
        }

        // 3. 15 outer SCP rods along IC/OC interface with no adjacent double-rod pairs.
        let scp_out: Vec<&AssemblyEntry> = map
            .assemblies
            .iter()
            .filter(|a| {
                a.zone == AssemblyZone::MainControlRod
                    && a.cr_bank == ControlRodBank::ScpOuter
            })
            .collect();
        assert_eq!(scp_out.len(), 15);
        let all_scp: Vec<(i32, i32)> = scp_in
            .iter()
            .chain(scp_out.iter())
            .map(|a| (a.q, a.r))
            .collect();
        for (i, &a) in all_scp.iter().enumerate() {
            for &b in &all_scp[i + 1..] {
                assert!(hex_dist(a, b) >= 2, "stacked SCP pair {a:?} and {b:?}");
            }
        }
        let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)];
        for s in &scp_out {
            let oc_nbrs = dirs
                .iter()
                .filter(|&&(dq, dr)| {
                    by_qr
                        .get(&(s.q + dq, s.r + dr))
                        .is_some_and(|n| n.zone == AssemblyZone::OuterCoreMox)
                })
                .count();
            assert!(
                oc_nbrs >= 1,
                "outer SCP ({}, {}) not on OC interface",
                s.q,
                s.r
            );
        }
    }

    #[test]
    fn superphenix_cmp_dimep_sac_ng_topology() {
        use std::collections::BTreeMap;

        let map = CoreMap::superphenix_919().unwrap();
        let by_qr: BTreeMap<(i32, i32), &AssemblyEntry> =
            map.assemblies.iter().map(|a| ((a.q, a.r), a)).collect();
        let scp_in: Vec<&AssemblyEntry> = map
            .assemblies
            .iter()
            .filter(|a| {
                a.zone == AssemblyZone::MainControlRod
                    && a.cr_bank == ControlRodBank::ScpInner
            })
            .collect();
        let scp_out: Vec<&AssemblyEntry> = map
            .assemblies
            .iter()
            .filter(|a| {
                a.zone == AssemblyZone::MainControlRod
                    && a.cr_bank == ControlRodBank::ScpOuter
            })
            .collect();
        let all_scp: Vec<(i32, i32)> = scp_in
            .iter()
            .chain(scp_out.iter())
            .map(|a| (a.q, a.r))
            .collect();

        // 4. 18 DIMEP diluents: 3 central on Ring 2 + 15 outer 1-for-1 face-adjacent to outer SCPs.
        let dimep_central: Vec<&AssemblyEntry> = map
            .assemblies
            .iter()
            .filter(|a| a.zone == AssemblyZone::SteelDiluent && a.ring <= 4)
            .collect();
        let dimep_outer: Vec<&AssemblyEntry> = map
            .assemblies
            .iter()
            .filter(|a| a.zone == AssemblyZone::SteelDiluent && a.ring > 4)
            .collect();
        assert_eq!(dimep_central.len(), 3);
        for a in &dimep_central {
            assert_eq!(a.ring, 2);
        }
        assert_eq!(dimep_outer.len(), 15);
        let mut matched_scp_out = BTreeSet::new();
        for d in &dimep_outer {
            let adj_scps: Vec<(i32, i32)> = scp_out
                .iter()
                .filter(|s| hex_dist((d.q, d.r), (s.q, s.r)) == 1)
                .map(|s| (s.q, s.r))
                .collect();
            assert_eq!(
                adj_scps.len(),
                1,
                "outer DIMEP ({}, {}) must share a hex face with exactly 1 outer SCP, got {adj_scps:?}",
                d.q,
                d.r
            );
            assert!(matched_scp_out.insert(adj_scps[0]));
        }
        assert_eq!(matched_scp_out.len(), 15);

        // 5. 3 SAC rods sit strictly inside IC between inner (Ring 4) and outer SCP curtains.
        let sacs: Vec<&AssemblyEntry> = map
            .assemblies
            .iter()
            .filter(|a| a.zone == AssemblyZone::BackupShutdown)
            .collect();
        assert_eq!(sacs.len(), 3);
        let r_in = hex_xy_unit(scp_in[0].q, scp_in[0].r);
        let r_in_norm = r_in.0.hypot(r_in.1);
        let r_out_min = scp_out
            .iter()
            .map(|a| {
                let (x, y) = hex_xy_unit(a.q, a.r);
                x.hypot(y)
            })
            .fold(f64::INFINITY, f64::min);
        for s in &sacs {
            let (x, y) = hex_xy_unit(s.q, s.r);
            let rs = x.hypot(y);
            assert!(rs > r_in_norm && rs < r_out_min);
            for a in &all_scp {
                assert!(hex_dist((s.q, s.r), *a) >= 2);
            }
        }

        // 6. 3 Neutron Guides on Ring 12 protrude 1 hex into RB (2 OC + 4 RB face neighbors each).
        let ngs: Vec<&AssemblyEntry> = map
            .assemblies
            .iter()
            .filter(|a| a.zone == AssemblyZone::NeutronGuide)
            .collect();
        assert_eq!(ngs.len(), 3);
        let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)];
        for g in &ngs {
            assert_eq!(g.ring, 12);
            let oc_nbrs = dirs
                .iter()
                .filter(|&&(dq, dr)| {
                    by_qr
                        .get(&(g.q + dq, g.r + dr))
                        .is_some_and(|n| n.zone == AssemblyZone::OuterCoreMox)
                })
                .count();
            let rb_nbrs = dirs
                .iter()
                .filter(|&&(dq, dr)| {
                    by_qr
                        .get(&(g.q + dq, g.r + dr))
                        .is_some_and(|n| n.zone == AssemblyZone::RadialBlanket)
                })
                .count();
            assert_eq!((oc_nbrs, rb_nbrs), (2, 4));
        }
    }

    #[test]
    fn superphenix_nominal_and_c1d_presets_are_exact() {
        use std::collections::BTreeMap;

        let nom = CoreMap::superphenix_919_nominal().unwrap();
        let nom_inv = nom.validate().unwrap();
        assert_eq!(
            (
                nom_inv.n_ic_mox,
                nom_inv.n_oc_mox,
                nom_inv.n_dimep,
                nom_inv.n_neutron_guide,
                nom_inv.n_rb,
                nom_inv.n_refl,
                nom_inv.total_fuel_and_blanket_pins()
            ),
            (208, 168, 0, 3, 225, 291, 122_371)
        );
        let nom_sec = nom.to_sector_120().unwrap().validate().unwrap();
        assert_eq!(
            (nom_sec.n_ic_mox, nom_sec.n_oc_mox, nom_sec.n_dimep),
            (70, 56, 0)
        );

        let c1d = CoreMap::superphenix_919_c1d().unwrap();
        let c1d_inv = c1d.validate().unwrap();
        assert_eq!(
            (
                c1d_inv.n_ic_mox,
                c1d_inv.n_oc_mox,
                c1d_inv.n_dimep,
                c1d_inv.n_neutron_guide,
                c1d_inv.n_rb,
                c1d_inv.n_refl,
                c1d_inv.total_fuel_and_blanket_pins()
            ),
            (157, 168, 51, 3, 225, 291, 108_550)
        );

        let cmp = CoreMap::superphenix_919().unwrap();
        let cmp_by_qr: BTreeMap<(i32, i32), AssemblyZone> = cmp
            .assemblies
            .iter()
            .map(|a| ((a.q, a.r), a.zone))
            .collect();
        let c1d_by_qr: BTreeMap<(i32, i32), &AssemblyEntry> =
            c1d.assemblies.iter().map(|a| ((a.q, a.r), a)).collect();

        let extra_dummies: Vec<(i32, i32)> = c1d
            .assemblies
            .iter()
            .filter(|a| {
                a.zone == AssemblyZone::SteelDiluent
                    && cmp_by_qr[&(a.q, a.r)] == AssemblyZone::InnerCoreMox
            })
            .map(|a| (a.q, a.r))
            .collect();
        assert_eq!(extra_dummies.len(), 33);
        for (i, &a) in extra_dummies.iter().enumerate() {
            for &b in &extra_dummies[i + 1..] {
                assert!(
                    hex_dist(a, b) >= 2,
                    "C1D checkerboard dummies {a:?} and {b:?} must be non-adjacent"
                );
            }
            let rot = (-a.0 - a.1, a.0);
            assert_eq!(c1d_by_qr[&rot].zone, AssemblyZone::SteelDiluent);
        }
    }

    #[test]
    fn extreme_and_off_sector_coordinates_fail_closed() {
        assert_eq!(hex_ring_of(i32::MIN, 0), usize::MAX);
        assert_eq!(hex_ring_of(i32::MAX, i32::MAX), usize::MAX);
        assert_eq!(canonical_sector120_coord(i32::MIN, i32::MIN), None);
        assert!(!in_sector120_fundamental(i32::MIN, i32::MIN));

        // A map read from untrusted JSON with an `i32::MIN` coordinate is rejected, not a panic.
        let mut map = CoreMap::superphenix_919().unwrap();
        map.assemblies[5].q = i32::MIN;
        assert!(matches!(map.validate(), Err(DataError::InvalidCoreMap(_))));

        // An outer ring beyond the proved C17 domain is rejected before the counts are computed.
        let mut huge = CoreMap::superphenix_919().unwrap();
        huge.outer_ring = usize::MAX;
        assert!(matches!(huge.validate(), Err(DataError::InvalidCoreMap(_))));

        // A 120-deg map whose hexagon was rotated out of the fundamental sector is rejected.
        let mut sec = CoreMap::superphenix_919().unwrap().to_sector_120().unwrap();
        let sa = &mut sec.assemblies[1];
        let (q, r) = (sa.q, sa.r);
        (sa.q, sa.r) = (-q - r, q);
        assert!(matches!(sec.validate(), Err(DataError::InvalidCoreMap(_))));

        // Inconsistent control-rod bank or out-of-range orifice zone is rejected.
        let mut bad_bank = CoreMap::superphenix_919().unwrap();
        bad_bank.assemblies[0].cr_bank = ControlRodBank::ScpInner;
        assert!(matches!(
            bad_bank.validate(),
            Err(DataError::InvalidCoreMap(_))
        ));
        let mut bad_orif = CoreMap::superphenix_919().unwrap();
        bad_orif.assemblies[0].orifice_zone = 11;
        assert!(matches!(
            bad_orif.validate(),
            Err(DataError::InvalidCoreMap(_))
        ));
    }
}
