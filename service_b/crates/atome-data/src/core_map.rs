//! Full-core 919-assembly Superphénix lattice map, 120° rotational sector symmetry,
//! 117,493-pin power reconstruction (`C16`/`C17`), and reproducible M7a benchmark scorecard structs.

use std::collections::BTreeSet;

use atome_kernel::cast::usize_to_u32;
use atome_kernel::hexgeom::{HEX_MAX_RING, hex_patch_count, hex_sector120_count};
use atome_kernel::hexsym::{hex_ring_checked, hex_sector120_canonical, sector120_contains};
use atome_kernel::prefix::exclusive_prefix_sum;

use crate::{NuclearDataBundle, SolverErr};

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
            Self::SteelDiluent | Self::SteelReflector => 0,
        }
    }

    /// Integer tag `0..=6` for categorical heatmap visualization.
    #[must_use]
    pub const fn category_id(self) -> usize {
        match self {
            Self::InnerCoreMox => 0,
            Self::OuterCoreMox => 1,
            Self::RadialBlanket => 2,
            Self::MainControlRod => 3,
            Self::BackupShutdown => 4,
            Self::SteelDiluent => 5,
            Self::SteelReflector => 6,
        }
    }

    /// Parse canonical zone identifier string.
    ///
    /// # Errors
    /// Returns `SolverErr::InvalidInput` on unknown zone tag.
    pub fn parse(tag: &str) -> Result<Self, SolverErr> {
        match tag {
            "InnerCoreMox" | "ic_mox" => Ok(Self::InnerCoreMox),
            "OuterCoreMox" | "oc_mox" => Ok(Self::OuterCoreMox),
            "RadialBlanket" | "rad_blanket" => Ok(Self::RadialBlanket),
            "MainControlRod" | "scp" => Ok(Self::MainControlRod),
            "BackupShutdown" | "sac" => Ok(Self::BackupShutdown),
            "SteelDiluent" | "dimep" => Ok(Self::SteelDiluent),
            "SteelReflector" | "steel_refl" => Ok(Self::SteelReflector),
            _ => Err(SolverErr::InvalidInput(format!(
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
            Self::SteelReflector => "SteelReflector",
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
    /// Returns `SolverErr::InvalidInput` if unrecognized.
    pub fn parse(tag: &str) -> Result<Self, SolverErr> {
        match tag {
            "None" | "none" => Ok(Self::None),
            "ScpInner" | "scp_inner" => Ok(Self::ScpInner),
            "ScpOuter" | "scp_outer" => Ok(Self::ScpOuter),
            "Sac" | "sac" => Ok(Self::Sac),
            _ => Err(SolverErr::InvalidInput(format!(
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
    /// Inlet orificing gagging zone (`0..=8`).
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
    /// Steel diluent DIMEP subassemblies (`18` full / `6` sector).
    pub n_dimep: usize,
    /// 316Ti steel reflector subassemblies (`294` full / `98` sector).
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
    hex_ring_checked(q, r).map_or(usize::MAX, |m| usize::try_from(m).unwrap_or(usize::MAX))
}

/// Canonical 120° fundamental representative `(fq, fr)` of the orbit of `(q, r)` under
/// `R120(q, r) = (-q - r, q)` (Creusot `C23`: inside the sector, same ring, an orbit image), or
/// `None` outside the coordinate domain `|q|, |r| <= HEX_COORD_MAX`.
#[must_use]
pub fn canonical_sector120_coord(q: i32, r: i32) -> Option<(i32, i32)> {
    hex_sector120_canonical(q, r)
}

const SPX_SCP_INNER_SECTOR: [(i32, i32); 2] = [(-1, 5), (-4, 5)];
const SPX_SCP_OUTER_SECTOR: [(i32, i32); 5] = [(-1, 9), (-4, 9), (-7, 9), (2, 7), (6, 3)];
const SPX_SAC_SECTOR: [(i32, i32); 1] = [(3, 2)];
const SPX_DIMEP_SECTOR: [(i32, i32); 6] = [(-1, 8), (2, 6), (-1, 6), (-4, 6), (-2, 4), (4, 3)];
const SPX_OC_RING12_SECTOR: [(i32, i32); 1] = [(-6, 12)];

fn classify_spx_sector_coord(
    fq: i32,
    fr: i32,
    ring: usize,
) -> (AssemblyZone, ControlRodBank, usize) {
    if ring <= 8 {
        if SPX_SCP_INNER_SECTOR.contains(&(fq, fr)) {
            return (AssemblyZone::MainControlRod, ControlRodBank::ScpInner, 7);
        }
        if SPX_SAC_SECTOR.contains(&(fq, fr)) {
            return (AssemblyZone::BackupShutdown, ControlRodBank::Sac, 7);
        }
        if SPX_DIMEP_SECTOR.contains(&(fq, fr)) {
            return (AssemblyZone::SteelDiluent, ControlRodBank::None, 8);
        }
        let orif = usize::from(ring > 3);
        return (AssemblyZone::InnerCoreMox, ControlRodBank::None, orif);
    }
    if ring <= 11 || (ring == 12 && SPX_OC_RING12_SECTOR.contains(&(fq, fr))) {
        if SPX_SCP_OUTER_SECTOR.contains(&(fq, fr)) {
            return (AssemblyZone::MainControlRod, ControlRodBank::ScpOuter, 7);
        }
        let orif = if ring <= 10 { 2 } else { 3 };
        return (AssemblyZone::OuterCoreMox, ControlRodBank::None, orif);
    }
    if ring == 12 {
        return (AssemblyZone::RadialBlanket, ControlRodBank::None, 4);
    }
    if ring == 13 {
        return (AssemblyZone::RadialBlanket, ControlRodBank::None, 5);
    }
    if ring == 14 {
        let is_corner = (fq == -14 || fq == 0) && fr == 14;
        if is_corner {
            return (AssemblyZone::SteelReflector, ControlRodBank::None, 9);
        }
        return (AssemblyZone::RadialBlanket, ControlRodBank::None, 6);
    }
    (AssemblyZone::SteelReflector, ControlRodBank::None, 9)
}

impl CoreMap {
    /// Builds the canonical 919-assembly Superphénix core map (`R = 17`, `P_SA = 17.90 cm`) with
    /// exact 3-fold rotational symmetry (`190 IC, 168 OC, 225 RB, 21 SCP, 3 SAC, 18 DIMEP, 294 Refl`,
    /// `117,493` fuel+blanket pins and `744` B4C pins).
    ///
    /// # Errors
    /// Returns `SolverErr::InvalidInput` if any `atome-kernel` `hexgeom` or inventory check fails.
    pub fn superphenix_919() -> Result<Self, SolverErr> {
        let outer_ring = 17_usize;
        let expected_total = hex_patch_count(outer_ring);
        let n_i32 = i32::try_from(outer_ring)
            .map_err(|_| SolverErr::InvalidInput("outer_ring overflow".to_string()))?;
        let mut assemblies = Vec::with_capacity(expected_total);
        for q in -n_i32..=n_i32 {
            let r1 = (-n_i32).max(-q - n_i32);
            let r2 = n_i32.min(-q + n_i32);
            for r in r1..=r2 {
                let ring = hex_ring_of(q, r);
                let (fq, fr) = canonical_sector120_coord(q, r).ok_or_else(|| {
                    SolverErr::InvalidInput(format!("coordinate ({q}, {r}) outside C23 domain"))
                })?;
                let (zone, cr_bank, orifice_zone) = classify_spx_sector_coord(fq, fr, ring);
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
        let map = Self {
            name: "Superphenix-919-Clean".to_string(),
            outer_ring,
            pitch_cold_cm: 17.90,
            sector_120: false,
            assemblies,
        };
        let inv = map.validate()?;
        if inv.n_total != 919
            || inv.n_ic_mox != 190
            || inv.n_oc_mox != 168
            || inv.n_rb != 225
            || inv.n_scp != 21
            || inv.n_scp_inner != 6
            || inv.n_scp_outer != 15
            || inv.n_sac != 3
            || inv.n_dimep != 18
            || inv.n_refl != 294
            || inv.total_fuel_and_blanket_pins() != 117_493
        {
            return Err(SolverErr::InvalidInput(format!(
                "canonical Superphenix-919 inventory mismatch: {inv:?}"
            )));
        }
        Ok(map)
    }

    /// Extracts the connected 120° rotational symmetry sector (`307` SAs for `R = 17`)
    /// verified against `atome_kernel::hexgeom::hex_sector120_count`.
    ///
    /// # Errors
    /// Returns `SolverErr::InvalidInput` if sector count mismatches `hex_sector120_count`.
    pub fn to_sector_120(&self) -> Result<Self, SolverErr> {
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
            return Err(SolverErr::InvalidInput(format!(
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

    /// Validates coordinates, pin counts, index ordering, and returns the [`CoreInventory`].
    ///
    /// # Errors
    /// Returns `SolverErr::InvalidInput` on invalid pitch, duplicates, out-of-range coordinates, or pin mismatches.
    pub fn validate(&self) -> Result<CoreInventory, SolverErr> {
        if !self.pitch_cold_cm.is_finite() || self.pitch_cold_cm <= 0.0 {
            return Err(SolverErr::InvalidInput(
                "CoreMap pitch_cold_cm must be finite and > 0".to_string(),
            ));
        }
        // The C17 counts are proved only for `outer_ring <= HEX_MAX_RING` (their precondition);
        // a map read from untrusted JSON must be rejected before calling them.
        if self.outer_ring > HEX_MAX_RING {
            return Err(SolverErr::InvalidInput(format!(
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
            return Err(SolverErr::InvalidInput(format!(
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
            n_refl: 0,
            total_mox_pins: 0,
            total_rb_pins: 0,
            total_absorber_pins: 0,
        };
        for (idx, sa) in self.assemblies.iter().enumerate() {
            if sa.index != idx {
                return Err(SolverErr::InvalidInput(format!(
                    "CoreMap entry index {} != position {idx}",
                    sa.index
                )));
            }
            let ring = hex_ring_of(sa.q, sa.r);
            if ring != sa.ring || ring > self.outer_ring {
                return Err(SolverErr::InvalidInput(format!(
                    "CoreMap assembly {idx} ring {} invalid for ({}, {})",
                    sa.ring, sa.q, sa.r
                )));
            }
            if !seen.insert((sa.q, sa.r)) {
                return Err(SolverErr::InvalidInput(format!(
                    "duplicate CoreMap coordinate ({}, {})",
                    sa.q, sa.r
                )));
            }
            // With the count (`C17`) and distinctness checks, sector membership pins a 120° map
            // to exactly the fundamental sector: `C23` enumerates its `R(R + 1) + 1` hexagons.
            if self.sector_120 && !in_sector120_fundamental(sa.q, sa.r) {
                return Err(SolverErr::InvalidInput(format!(
                    "CoreMap assembly {idx} ({}, {}) lies outside the 120-deg sector (C23)",
                    sa.q, sa.r
                )));
            }
            if sa.n_pins != sa.zone.default_pin_count() {
                return Err(SolverErr::InvalidInput(format!(
                    "CoreMap assembly {idx} pin count {} mismatches zone {:?}",
                    sa.n_pins, sa.zone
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
                AssemblyZone::SteelReflector => inv.n_refl += 1,
            }
        }
        Ok(inv)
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
    /// Maximum single-pin linear power rating `[W/cm]` across `1.00 m` active core (`0.0` if non-fuel).
    pub peak_pin_power_w_per_sa: Vec<f64>,
    /// 0-based pin index of the peak pin within each assembly.
    pub peak_pin_local_idx: Vec<usize>,
    /// Maximum relative power conservation error `|sum_i P_pin[i] - P_SA| / P_SA`.
    pub max_conservation_rel_err: f64,
    /// Global peak pin index `(sa_idx, local_pin_idx, power_w)` across the entire core.
    pub global_peak_pin: (usize, usize, f64),
}

fn reconstruct_single_sa_pins(
    sa: &AssemblyEntry,
    np: usize,
    p_sa: f64,
    tilt_opt: Option<f64>,
    bundle: &NuclearDataBundle,
    pin_slice: &mut [f64],
) -> Result<(f64, usize, f64, f64), SolverErr> {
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
            angle.cos() * (f64::from(usize_to_u32(ring)?) / 9.0).min(1.0)
        };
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
/// Returns `SolverErr::InvalidInput` if lengths mismatch or power inputs are negative/non-finite.
pub fn reconstruct_core_pin_powers(
    map: &CoreMap,
    sa_power_w: &[f64],
    sa_tilt_amp: Option<&[f64]>,
    bundle: &NuclearDataBundle,
) -> Result<PinReconResult, SolverErr> {
    let n_sa = map.assemblies.len();
    if sa_power_w.len() != n_sa || sa_power_w.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(SolverErr::InvalidInput(
            "sa_power_w length mismatch or negative/non-finite value".to_string(),
        ));
    }
    if let Some(tilt) = sa_tilt_amp
        && (tilt.len() != n_sa || tilt.iter().any(|&v| !v.is_finite() || v < 0.0))
    {
        return Err(SolverErr::InvalidInput(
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
                inv.n_refl
            ),
            (21, 6, 15, 3, 18, 294)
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
                sec_inv.n_sac,
                sec_inv.n_dimep,
                sec_inv.n_refl
            ),
            (7, 1, 6, 98)
        );
        assert_eq!(sec_inv.total_fuel_and_blanket_pins(), 39_345);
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
        assert!(matches!(map.validate(), Err(SolverErr::InvalidInput(_))));

        // An outer ring beyond the proved C17 domain is rejected before the counts are computed.
        let mut huge = CoreMap::superphenix_919().unwrap();
        huge.outer_ring = usize::MAX;
        assert!(matches!(huge.validate(), Err(SolverErr::InvalidInput(_))));

        // A 120-deg map whose hexagon was rotated out of the fundamental sector is rejected.
        let mut sec = CoreMap::superphenix_919().unwrap().to_sector_120().unwrap();
        let sa = &mut sec.assemblies[1];
        let (q, r) = (sa.q, sa.r);
        (sa.q, sa.r) = (-q - r, q);
        assert!(matches!(sec.validate(), Err(SolverErr::InvalidInput(_))));
    }
}
