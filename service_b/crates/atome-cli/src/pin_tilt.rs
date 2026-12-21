// SPDX-License-Identifier: MIT

//! Shared hexagonal-lattice lookup (`(q, r) -> assembly_index`) and neighbor-gradient pin-power
//! tilt helpers reused across `pin_cutout`, `subchannel_th`, `bepu::hero_80gb`, `gpu::bench`,
//! and `validation::ce_scorecard`.

use std::collections::HashMap;

use atome_data::{CoreMap, NuclearDataBundle};
use atome_kernel::cast::usize_to_f64;
use atome_th::SubchannelGraph;

// - constants section                                                                - //

/// Six nearest-neighbor axial direction offsets `(dq, dr)` on a flat-topped hex lattice.
const HEX_NEIGHBOR_DIRS: [(i32, i32); 6] =
    [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];

// - functions section                                                                - //

/// Builds an axial-coordinate lookup `(q, r) -> assembly index` for `map`.
#[must_use]
pub(crate) fn build_qr_map(map: &CoreMap) -> HashMap<(i32, i32), usize> {
    let mut qr_map = HashMap::with_capacity(map.assemblies.len());
    for (idx, a) in map.assemblies.iter().enumerate() {
        qr_map.insert((a.q, a.r), idx);
    }
    qr_map
}

/// Computes normalized per-pin power factors for `sa_idx` by modulating optional ring-major
/// `form_factors` with a clamped hex-neighbor power-gradient tilt (`[0.65, 1.35]`).
#[must_use]
pub(crate) fn build_sa_pin_factors(
    map: &CoreMap,
    sa_powers_w: &[f64],
    sa_idx: usize,
    graph: &SubchannelGraph,
    qr_map: &HashMap<(i32, i32), usize>,
    form_factors: Option<&[f64]>,
) -> Vec<f64> {
    let sa = &map.assemblies[sa_idx];
    let p_sa = sa_powers_w[sa_idx].max(1.0);
    let sqrt3_half = 0.5 * 3.0_f64.sqrt();
    let (mut gx, mut gy) = (0.0_f64, 0.0_f64);
    for (dq, dr) in HEX_NEIGHBOR_DIRS {
        if let Some(&nbr) = qr_map.get(&(sa.q + dq, sa.r + dr)) {
            let ux = f64::from(dq) + 0.5 * f64::from(dr);
            let uy = sqrt3_half * f64::from(dr);
            let rel = ((sa_powers_w[nbr] - p_sa) / p_sa).clamp(-0.6, 0.6);
            gx += rel * ux / 3.0;
            gy += rel * uy / 3.0;
        }
    }
    let half_flat = 0.5 * graph.bundle.d_flat_in_m;
    let mut factors = Vec::with_capacity(graph.n_pins);
    for p in 0..graph.n_pins {
        let base_f = form_factors
            .and_then(|ff| ff.get(graph.pin_ring_major_index(p)).copied())
            .unwrap_or(1.0);
        let xr = graph.pin_x_m[p] / half_flat;
        let yr = graph.pin_y_m[p] / half_flat;
        let tilt = (1.0 + 0.25 * (gx * xr + gy * yr)).clamp(0.65, 1.35);
        factors.push(base_f * tilt);
    }
    let f_mean = factors.iter().sum::<f64>() / usize_to_f64(graph.n_pins);
    if f_mean > 0.0 {
        for v in &mut factors {
            *v /= f_mean;
        }
    }
    factors
}

/// Computes normalized per-pin power factors for `sa_idx` using bundle ring form factors for
/// `map.assemblies[sa_idx].region_id` modulated by the hex-neighbor power-gradient tilt.
#[must_use]
pub(crate) fn build_sa_pin_factors_from_bundle(
    map: &CoreMap,
    bundle: &NuclearDataBundle,
    sa_powers_w: &[f64],
    sa_idx: usize,
    graph: &SubchannelGraph,
    qr_map: &HashMap<(i32, i32), usize>,
) -> Vec<f64> {
    let sa = &map.assemblies[sa_idx];
    let form_opt = bundle
        .manifest()
        .region_ids
        .iter()
        .position(|r| r == &sa.region_id)
        .and_then(|ri| bundle.pin_form_factors(ri));
    build_sa_pin_factors(map, sa_powers_w, sa_idx, graph, qr_map, form_opt)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qr_map_and_uniform_pin_factors_preserve_mean_one() {
        let map = CoreMap::superphenix_919().expect("superphenix_919 core map");
        let qr = build_qr_map(&map);
        assert_eq!(qr.len(), map.assemblies.len());
        let center = qr[&(0, 0)];
        let graph = SubchannelGraph::superphenix_mox_271().expect("271-pin graph");
        let uniform = vec![1.0e7_f64; map.assemblies.len()];
        let f_uniform = build_sa_pin_factors(&map, &uniform, center, &graph, &qr, None);
        assert_eq!(f_uniform.len(), 271);
        let mean = f_uniform.iter().sum::<f64>() / 271.0;
        assert!((mean - 1.0).abs() < 1e-13);
        assert!(f_uniform.iter().all(|&v| (v - 1.0).abs() < 1e-13));

        // Asymmetric neighbor power induces a tilt while preserving mean 1.0.
        let mut tilted = uniform;
        if let Some(&east) = qr.get(&(1, 0)) {
            tilted[east] *= 1.4;
        }
        let f_tilt = build_sa_pin_factors(&map, &tilted, center, &graph, &qr, None);
        let mean_t = f_tilt.iter().sum::<f64>() / 271.0;
        assert!((mean_t - 1.0).abs() < 1e-13);
        let min_f = f_tilt.iter().copied().fold(f64::INFINITY, f64::min);
        let max_f = f_tilt.iter().copied().fold(0.0_f64, f64::max);
        assert!(max_f > 1.0 && min_f < 1.0);
    }
}
