#!/usr/bin/env python3
"""Multigroup OpenMC reference for the M10 Feat 1 accuracy pass (toward-m10.md, Part V, plan step 1).

Builds a 33-group macroscopic MGXS library from the tallies of an existing continuous-energy (CE)
OpenMC `hom` run (no NJOY, no new JEFF processing), runs OpenMC in multigroup mode on the *same*
geometry, and reports:

    condensation error  = rho(k_MG) - rho(k_CE)
        error of the flux-weighted 33-group cross sections themselves, with no angular or
        spatial discretisation error (exact transport of the 33G problem);
    solver error        = rho(k_Atome, CE XS) - rho(k_MG)
        computed afterwards from the accuracy-pass k_ce values (SP3 NEM, S_N).

Inputs (all produced by `scripts/colab_openmc_ce.sh --mode hom`):
    <deck>/geometry.xml, <deck>/materials.xml, <deck>/settings.xml
    <deck>/statepoint.<N>.h5 (or --statepoint), with the accuracy-pass tallies
        'mat_33g_rates'        material x energy: flux total absorption fission nu-fission inverse-velocity
        'mat_33g_nuscatter_p3' material x energy x energyout x legendre(3): nu-scatter
        'mat_33g_chi'          material x energyout: nu-fission
        'mat_33g_nuscatter_mu' material x energy x energyout x mu (equal bins): nu-scatter
                               (optional; decks from emit-openmc-core after 2026-12-17)

Processing mirrors `service_b/crates/atome-cli/src/accuracy_pass.rs::condense_region_xs`:
    * energy bins ascend in OpenMC tallies; MG group 0 is the highest energy;
    * sigma_x = rate_x / flux per material and group;
    * below the (n,2n) threshold (MG group >= 3) the P0 scatter row is closed on
      sigma_t - sigma_a (analog nu-scatter vs track-length total noise), multiplicity 1;
      groups 0-2 keep nu-scatter as scatter x multiplicity (row-wise multiplicity);
    * P1..P3 moments are kept as tallied (scaled with their P0 entry); entries whose Legendre
      series goes negative on mu in [-1, 1] get their l >= 1 moments scaled down until it is
      non-negative (APOLLO3-style fixup, counted and reported).

Usage (Colab, OpenMC installed by colab_openmc_ce.sh):
    python3 scripts/openmc_mg_reference.py \
        --deck export/colab_m10_ce/openmc/cmp \
        --statepoint export/statepoint.350.h5 \
        --out /content/atome_local/mg_ref --orders 3,1

`--orders 3,1` runs the P3 library and a P1-truncated one (to compare with the S_N P1 / P3 runs).
`--orders h` runs the histogram-scatter library built from 'mat_33g_nuscatter_mu': the tallied
lab-frame angular distribution itself, with no P_N truncation and no positivity fixup (the
clean 33-group reference). `--dry-run` builds the library and XML without running OpenMC.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TALLY_RATES = "mat_33g_rates"
TALLY_NUSCATTER = "mat_33g_nuscatter_p3"
TALLY_CHI = "mat_33g_chi"
TALLY_NUSCATTER_MU = "mat_33g_nuscatter_mu"
N2N_GROUPS = 3  # MG groups 0..2 (E > 3.6788 MeV) may carry (n,2n) multiplicity
MU_GRID = np.linspace(-1.0, 1.0, 401)
# OpenMC 0.15 MG mode cannot transport through void cells: Particle::speed() indexes the macro XS
# of material() without a void check, so a particle in a void cell (the deck's lattice `outer`
# universe between the hex lattice and the core cylinder) segfaults silently. Void cells are
# filled with this near-void material instead (collision probability ~1e-8 over the void band).
VOID_XS_NAME = "mg_void"
VOID_MAT_ID = 99999
VOID_T = 720.0
VOID_SIGMA = 1.0e-10

# accuracy-pass D1 values for the archived CMP statepoint (k_CE = 1.03817161), ic_mox,
# Atome/MG group index -> sigma_t [1/cm]; used only as a self-check of the tally processing.
CMP_REFERENCE_K = 1.03817161
CMP_IC_MOX_SIGMA_T = {
    0: 0.14084, 2: 0.18024, 4: 0.17273, 6: 0.21155, 8: 0.24577, 10: 0.28642,
    12: 0.38576, 16: 0.50525, 17: 1.00107, 19: 0.42397, 22: 0.48389,
}
CMP_IC_MOX_MU_BAR_G0 = 0.4086


# --------------------------------------------------------------------------------------------
# Pure numerics (no OpenMC import): testable anywhere with numpy.
# --------------------------------------------------------------------------------------------


def legendre_table(order: int, mu: np.ndarray = MU_GRID) -> np.ndarray:
    """P_l(mu) for l = 0..order, shape (order + 1, len(mu))."""
    p = np.zeros((order + 1, mu.size))
    p[0] = 1.0
    if order >= 1:
        p[1] = mu
    for l in range(2, order + 1):
        p[l] = ((2 * l - 1) * mu * p[l - 1] - (l - 1) * p[l - 2]) / l
    return p


def fix_legendre_moments(moments: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Make every (g_in, g_out) Legendre series non-negative on mu in [-1, 1].

    `moments` has shape (G, G, L + 1) with moments[..., 0] = P0 entry (>= 0).
    The normalised density is f(mu) = 1/2 + sum_{l>=1} (2l+1)/2 * (a_l / a_0) P_l(mu).
    Entries with a_0 <= 0 get all higher moments zeroed. Entries where min f < 0 get
    their l >= 1 moments scaled by the largest alpha in [0, 1] keeping min f >= 0.
    Returns (fixed moments, number of entries changed, P0 weight fraction changed).
    """
    out = moments.copy()
    order = out.shape[2] - 1
    if order == 0:
        return out, 0, 0.0
    p = legendre_table(order)
    coef = np.array([(2 * l + 1) / 2.0 for l in range(order + 1)])
    a0 = out[:, :, 0]
    n_fixed = 0
    w_fixed = 0.0
    w_total = float(np.sum(np.clip(a0, 0.0, None)))
    zero = a0 <= 0.0
    if np.any(zero & np.any(out[:, :, 1:] != 0.0, axis=2)):
        n_fixed += int(np.sum(zero & np.any(out[:, :, 1:] != 0.0, axis=2)))
    out[zero, 1:] = 0.0
    out[zero, 0] = 0.0
    pos = ~zero
    c = np.zeros_like(out)
    c[pos] = out[pos] / a0[pos][:, None]
    f = np.einsum("ijl,l,lm->ijm", c * 1.0, coef, p)
    f[zero] = 0.5
    bad = np.argwhere(pos & (f.min(axis=2) < 0.0))
    for gi, go in bad:
        cl = c[gi, go].copy()
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            trial = cl.copy()
            trial[1:] *= mid
            if np.min(trial @ (coef[:, None] * p)) >= 0.0:
                lo = mid
            else:
                hi = mid
        out[gi, go, 1:] *= lo
        n_fixed += 1
        w_fixed += float(a0[gi, go])
    return out, n_fixed, (w_fixed / w_total if w_total > 0.0 else 0.0)


def condense_material(
    flux: np.ndarray,
    flux_std: np.ndarray,
    total: np.ndarray,
    absorption: np.ndarray,
    nu_fission: np.ndarray,
    nuscatter: np.ndarray,
    chi_raw: np.ndarray,
    max_rel_std: float,
    nuscatter_mu: np.ndarray | None = None,
) -> dict:
    """Condense one material's tallies (MG order: index 0 = highest energy).

    nuscatter has shape (L + 1, G_in, G_out) (rates, not yet divided by flux); nuscatter_mu,
    if given, (G_in, G_out, N_mu) nu-scatter rates per equal-width lab-cosine bin. Each histogram
    entry is rescaled to its closed P0 entry (same closure / multiplicity as the Legendre moments).
    Returns a dict of MG arrays plus bookkeeping about fallback groups.
    """
    ng = flux.size
    n_l = nuscatter.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(flux > 0.0, flux_std / flux, np.inf)
    ok = (flux > 0.0) & np.isfinite(rel) & (rel <= max_rel_std)
    sig_t = np.zeros(ng)
    sig_a = np.zeros(ng)
    nusf = np.zeros(ng)
    scat = np.zeros((ng, ng, n_l))  # [g_in, g_out, l]
    n_mu = nuscatter_mu.shape[2] if nuscatter_mu is not None else 0
    hist = np.zeros((ng, ng, n_mu))  # [g_in, g_out, mu bin], integrated over each bin
    mult = np.ones((ng, ng))
    mu_bar_raw = np.zeros(ng)
    s1_out = np.zeros(ng)  # raw nu-scatter P1 out-scatter per g_in (Atome's transport correction)
    fallback = []
    for g in range(ng):
        if not ok[g]:
            fallback.append(g)
            continue
        st = total[g] / flux[g]
        sa = min(max(absorption[g] / flux[g], 0.0), st)
        sig_t[g] = st
        sig_a[g] = sa
        nusf[g] = max(nu_fission[g] / flux[g], 0.0)
        row = nuscatter[:, g, :] / flux[g]  # (L+1, G_out)
        mu_bar_raw[g] = row[1].sum() / st if n_l > 1 and st > 0.0 else 0.0
        s1_out[g] = row[1].sum() if n_l > 1 else 0.0
        sig_s = max(st - sa, 0.0)
        p0 = np.clip(row[0].copy(), 0.0, None)
        p0_old = p0.copy()
        if g >= N2N_GROUPS:
            # Close the P0 row on sigma_t - sigma_a (multiplicity 1).
            off = p0.sum() - p0[g]
            if off <= sig_s:
                p0[g] = sig_s - off
            else:
                p0 *= sig_s / p0.sum() if p0.sum() > 0.0 else 0.0
            m_g = 1.0
        else:
            nu_s = p0.sum()
            m_g = min(max(nu_s / sig_s, 1.0), 1.5) if sig_s > 0.0 else 1.0
            p0 = p0 / m_g
        # Keep each entry's angular shape: scale its l >= 1 moments with its P0 change
        # (closure of the diagonal for g >= 3, division by the multiplicity for g < 3).
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(p0_old > 0.0, p0 / p0_old, 0.0)
        ratio = np.where(np.isfinite(ratio), ratio, 0.0)
        scat[g, :, 0] = p0
        for l in range(1, n_l):
            scat[g, :, l] = row[l] * ratio
        mult[g, :] = m_g
        if n_mu:
            h = np.clip(nuscatter_mu[g] / flux[g], 0.0, None)  # (G_out, N_mu)
            hs = h.sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                shape = np.where(hs[:, None] > 0.0, h / hs[:, None], 1.0 / n_mu)
            hist[g] = shape * p0[:, None]
    # Fallback groups (empty or noisy tallies, negligible flux): copy the nearest valid group's
    # total / absorption, no fission, isotropic self-scatter closing sigma_t - sigma_a.
    for g in fallback:
        src = None
        for d in range(1, ng):
            for cand in (g - d, g + d):
                if 0 <= cand < ng and ok[cand]:
                    src = cand
                    break
            if src is not None:
                break
        if src is None:
            raise ValueError("material has no valid group at all")
        sig_t[g] = sig_t[src]
        sig_a[g] = sig_a[src]
        nusf[g] = 0.0
        scat[g, :, :] = 0.0
        scat[g, g, 0] = max(sig_t[g] - sig_a[g], 0.0)
        mult[g, :] = 1.0
        if n_mu:
            hist[g] = 0.0
            hist[g, g, :] = scat[g, g, 0] / n_mu
    chi_sum = chi_raw.sum()
    chi = chi_raw / chi_sum if chi_sum > 0.0 else np.zeros(ng)
    chi = np.clip(chi, 0.0, None)
    if chi.sum() > 0.0:
        chi /= chi.sum()
    flux_tot = flux.sum()
    fb_flux_frac = float(flux[fallback].sum() / flux_tot) if fallback and flux_tot > 0.0 else 0.0
    return {
        "sig_t": sig_t,
        "sig_a": sig_a,
        "nu_fission": nusf,
        "scatter": scat,
        "multiplicity": mult,
        "chi": chi,
        "fissionable": bool(nusf.sum() > 0.0 and chi.sum() > 0.0),
        "fallback_groups": fallback,
        "fallback_flux_frac": fb_flux_frac,
        "mu_bar_raw": mu_bar_raw,
        "s1_out": s1_out,
        "flux": flux,
        "scatter_mu": hist if n_mu else None,
    }


def histogram_vs_legendre(nuscatter: np.ndarray, nuscatter_mu: np.ndarray) -> dict:
    """Consistency of the mu-binned tally with the Legendre one (same analog events).

    Returns the max relative difference of the histogram sum vs the P0 moment and the max
    absolute difference of the bin-centre P1 moment vs the tallied P1 (normalised to P0), over
    entries holding at least 1e-4 of their source row (raw rates, any layout [l, g_in, g_out] /
    [g_in, g_out, mu]).
    """
    n_mu = nuscatter_mu.shape[2]
    centres = -1.0 + (np.arange(n_mu) + 0.5) * 2.0 / n_mu
    p0 = nuscatter[0]
    hs = nuscatter_mu.sum(axis=2)
    row = np.clip(p0, 0.0, None).sum(axis=1, keepdims=True)
    big = p0 > 1.0e-4 * np.where(row > 0.0, row, np.inf)
    out = {"entries": int(big.sum()), "p0_max_rel_diff": 0.0, "mu_bar_max_abs_diff": 0.0}
    if big.any():
        out["p0_max_rel_diff"] = float(np.max(np.abs(hs[big] / p0[big] - 1.0)))
        if nuscatter.shape[0] > 1:
            mu_h = (nuscatter_mu @ centres)[big] / hs[big]
            mu_l = nuscatter[1][big] / p0[big]
            out["mu_bar_max_abs_diff"] = float(np.max(np.abs(mu_h - mu_l)))
    return out


def drho_pcm(k_from: float, k_to: float) -> float:
    """rho(k_to) - rho(k_from) [pcm]."""
    return (1.0 / k_from - 1.0 / k_to) * 1.0e5


# --------------------------------------------------------------------------------------------
# OpenMC I/O
# --------------------------------------------------------------------------------------------


def _tally_arrays(tally):
    mean = np.asarray(tally.mean)[:, 0, :]
    std = np.asarray(tally.std_dev)[:, 0, :]
    return mean, std


def read_statepoint(sp_path: Path):
    import openmc

    with openmc.StatePoint(str(sp_path)) as sp:
        t_rates = sp.get_tally(name=TALLY_RATES)
        t_nusc = sp.get_tally(name=TALLY_NUSCATTER)
        t_chi = sp.get_tally(name=TALLY_CHI)
        k = sp.keff
        k_ce = (float(k.nominal_value), float(k.std_dev))

        mat_filter = next(f for f in t_rates.filters if isinstance(f, openmc.MaterialFilter))
        e_filter = next(f for f in t_rates.filters if type(f) is openmc.EnergyFilter)
        leg = next(f for f in t_nusc.filters if isinstance(f, openmc.LegendreFilter))
        mat_ids = [int(b) for b in np.asarray(mat_filter.bins).ravel()]
        edges = np.asarray(e_filter.values, dtype=float)  # ascending, G + 1
        ng = edges.size - 1
        n_mat = len(mat_ids)
        n_l = int(leg.order) + 1

        # Filter order must be (material, energy[, energyout, legendre]) as written by
        # `atome-cli emit-openmc-core`; reshape relies on it.
        kinds = [type(f).__name__ for f in t_nusc.filters]
        if kinds != ["MaterialFilter", "EnergyFilter", "EnergyoutFilter", "LegendreFilter"]:
            raise RuntimeError(f"unexpected {TALLY_NUSCATTER} filter order: {kinds}")
        kinds_r = [type(f).__name__ for f in t_rates.filters]
        if kinds_r != ["MaterialFilter", "EnergyFilter"]:
            raise RuntimeError(f"unexpected {TALLY_RATES} filter order: {kinds_r}")

        rm, rs = _tally_arrays(t_rates)
        sc = list(t_rates.scores)
        idx = {s: sc.index(s) for s in ("flux", "total", "absorption", "nu-fission")}
        nm, _ = _tally_arrays(t_nusc)
        cm, _ = _tally_arrays(t_chi)
        try:
            t_mu = sp.get_tally(name=TALLY_NUSCATTER_MU)
        except LookupError:
            t_mu = None
        mu_arr = None
        if t_mu is not None:
            kinds_m = [type(f).__name__ for f in t_mu.filters]
            if kinds_m != ["MaterialFilter", "EnergyFilter", "EnergyoutFilter", "MuFilter"]:
                raise RuntimeError(f"unexpected {TALLY_NUSCATTER_MU} filter order: {kinds_m}")
            mu_edges = np.asarray(t_mu.filters[3].values, dtype=float)
            n_mu = mu_edges.size - 1
            if not np.allclose(mu_edges, np.linspace(-1.0, 1.0, n_mu + 1), atol=1e-12):
                raise RuntimeError(f"{TALLY_NUSCATTER_MU}: mu bins must be equal-width on [-1, 1] "
                                   "(OpenMC MG histogram format)")
            mm, _ = _tally_arrays(t_mu)
            mu_arr = mm.reshape(n_mat, ng, ng, n_mu, -1)[..., 0]  # [m, e_in, e_out, mu]

        rm = rm.reshape(n_mat, ng, len(sc))
        rs = rs.reshape(n_mat, ng, len(sc))
        nm = nm.reshape(n_mat, ng, ng, n_l, -1)[..., 0]  # [m, e_in, e_out, l]
        cm = cm.reshape(n_mat, ng, -1)[..., 0]  # [m, e_out]

    rev = slice(None, None, -1)
    data = {}
    for i, mid in enumerate(mat_ids):
        data[mid] = {
            "flux": rm[i, rev, idx["flux"]].copy(),
            "flux_std": rs[i, rev, idx["flux"]].copy(),
            "total": rm[i, rev, idx["total"]].copy(),
            "absorption": rm[i, rev, idx["absorption"]].copy(),
            "nu_fission": rm[i, rev, idx["nu-fission"]].copy(),
            # [l, g_in, g_out] in MG order
            "nuscatter": np.transpose(nm[i][rev][:, rev, :], (2, 0, 1)).copy(),
            "chi": cm[i, rev].copy(),
            # [g_in, g_out, mu] in MG order (mu bins stay ascending)
            "nuscatter_mu": mu_arr[i][rev][:, rev, :].copy() if mu_arr is not None else None,
        }
    return data, edges, k_ce


def read_deck_materials(deck: Path) -> list[dict]:
    root = ET.parse(deck / "materials.xml").getroot()
    mats = []
    for m in root.findall("material"):
        t = m.get("temperature")
        mats.append(
            {
                "id": int(m.get("id")),
                "name": m.get("name") or f"mat{m.get('id')}",
                "temperature": float(t) if t is not None else 294.0,
            }
        )
    return mats


def transport_corrected_p0(c: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Isotropic P0 data with the out-scatter transport correction Atome's `--sn-scatter p0` uses:
    sigma_tr = sigma_t - s1_out and the P0 nu-scatter diagonal reduced by the same s1_out.

    Where s1_out exceeds the diagonal the correction is capped at the diagonal (OpenMC needs
    non-negative entries; Atome would keep a negative diagonal). Returns
    (sigma_tr, P0 scatter matrix [g_in, g_out], multiplicity [g_in, g_out], capped groups, P0 weight capped).
    """
    ng = c["sig_t"].size
    idx = np.arange(ng)
    p0_nu = c["scatter"][:, :, 0] * c["multiplicity"]  # back to nu-scatter rows
    s1o = c["s1_out"]
    s1o_eff = np.clip(np.minimum(s1o, p0_nu[idx, idx]), 0.0, None)
    capped = s1o_eff < s1o - 1.0e-14 * np.maximum(c["sig_t"], 1.0e-30)
    w_cap = float(p0_nu[capped].sum() / p0_nu.sum()) if p0_nu.sum() > 0.0 else 0.0
    sig_tr = c["sig_t"] - s1o_eff
    p0_nu = p0_nu.copy()
    p0_nu[idx, idx] -= s1o_eff
    sig_s_tr = np.maximum(sig_tr - c["sig_a"], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(sig_s_tr > 0.0, p0_nu.sum(axis=1) / sig_s_tr, 1.0)
    m = np.where(np.isfinite(m) & (m > 0.0), m, 1.0)
    return sig_tr, p0_nu / m[:, None], np.repeat(m[:, None], ng, axis=1), int(capped.sum()), w_cap


def build_library(
    cond: dict, mats: list[dict], edges: np.ndarray, order: int, path: Path, tc: bool = False,
    fixup: bool = True,
    part: str = "all",
    histogram: bool = False,
) -> dict:
    """MGXS library of every deck material (+ the near-void material).

    histogram=True writes the tallied mu histograms (scatter_format 'histogram', `order` = number
    of bins); otherwise Legendre moments up to `order` (tc: transport-corrected P0)."""
    import openmc
    import openmc.mgxs

    groups = openmc.mgxs.EnergyGroups(group_edges=edges)
    lib = openmc.MGXSLibrary(groups)
    report = {}
    for m in mats:
        c = cond[m["id"]]
        name = f"m{m['id']}_{m['name']}"
        temp = m["temperature"]
        if histogram:
            moments, n_fix, w_fix = c["scatter_mu"], 0, 0.0
            sig_t_lib, mult_lib = c["sig_t"], c["multiplicity"]
        elif tc:
            sig_t_lib, p0_tc, mult_lib, n_fix, w_fix = transport_corrected_p0(c)
            moments = p0_tc[:, :, None]
        elif fixup:
            sc = c["scatter"][:, :, : order + 1].copy()
            if part != "all":
                eye = np.eye(sc.shape[0], dtype=bool)
                keep = eye if part == "diag" else ~eye
                sc[:, :, 1:] *= keep[:, :, None]
            moments, n_fix, w_fix = fix_legendre_moments(sc)
            sig_t_lib, mult_lib = c["sig_t"], c["multiplicity"]
        else:
            # Raw moments: OpenMC's Legendre->tabular conversion clamps f(mu) < 0 to 0 itself.
            moments, n_fix, w_fix = c["scatter"][:, :, : order + 1], 0, 0.0
            sig_t_lib, mult_lib = c["sig_t"], c["multiplicity"]
        xs = openmc.XSdata(name, groups, temperatures=[temp], representation="isotropic")
        if histogram:
            xs.scatter_format = "histogram"
        xs.order = order
        xs.set_total(sig_t_lib, temperature=temp)
        xs.set_absorption(c["sig_a"], temperature=temp)
        xs.set_scatter_matrix(moments, temperature=temp)
        xs.set_multiplicity_matrix(mult_lib, temperature=temp)
        if c["fissionable"]:
            xs.set_nu_fission(c["nu_fission"], temperature=temp)
            xs.set_chi(c["chi"], temperature=temp)
        lib.add_xsdata(xs)
        report[m["name"]] = {
            "xs_name": name,
            "fissionable": c["fissionable"],
            "fallback_groups": c["fallback_groups"],
            "fallback_flux_frac": c["fallback_flux_frac"],
            "legendre_fixups": n_fix,
            "legendre_fixup_p0_weight_frac": w_fix,
            "copied_from": c.get("copied_from"),
        }
    ng = edges.size - 1
    vx = openmc.XSdata(VOID_XS_NAME, groups, temperatures=[VOID_T], representation="isotropic")
    if histogram:
        vx.scatter_format = "histogram"
    vx.order = order
    vx.set_total(np.full(ng, 2.0 * VOID_SIGMA), temperature=VOID_T)
    vx.set_absorption(np.full(ng, VOID_SIGMA), temperature=VOID_T)
    if histogram:
        sm = np.zeros((ng, ng, order))
        sm[np.arange(ng), np.arange(ng), :] = VOID_SIGMA / order
    else:
        sm = np.zeros((ng, ng, order + 1))
        sm[np.arange(ng), np.arange(ng), 0] = VOID_SIGMA
    vx.set_scatter_matrix(sm, temperature=VOID_T)
    lib.add_xsdata(vx)
    lib.export_to_hdf5(str(path))
    return report


def run_mg(deck: Path, run_dir: Path, mgxs_path: Path, mats: list[dict], edges: np.ndarray, args) -> Path:
    import openmc

    run_dir.mkdir(parents=True, exist_ok=True)
    materials = openmc.Materials()
    for m in mats:
        mat = openmc.Material(material_id=m["id"], name=m["name"], temperature=m["temperature"])
        mat.set_density("macro", 1.0)
        mat.add_macroscopic(f"m{m['id']}_{m['name']}")
        materials.append(mat)
    materials.cross_sections = str(mgxs_path.resolve())
    geometry = openmc.Geometry.from_xml(str(deck / "geometry.xml"), materials=materials)
    void_cells = [c for c in geometry.get_all_cells().values() if c.fill is None]
    if void_cells:
        vmat = openmc.Material(material_id=VOID_MAT_ID, name=VOID_XS_NAME, temperature=VOID_T)
        vmat.set_density("macro", 1.0)
        vmat.add_macroscopic(VOID_XS_NAME)
        materials.append(vmat)
        for c in void_cells:
            c.fill = vmat
        print(f"[mg-ref] {len(void_cells)} void cell(s) filled with near-void '{VOID_XS_NAME}' "
              f"(sigma_t {2.0 * VOID_SIGMA:.0e}/cm; OpenMC MG cannot track through void)")
    settings = openmc.Settings.from_xml(str(deck / "settings.xml"))
    settings.energy_mode = "multi-group"
    settings.particles = args.particles
    settings.batches = args.batches
    settings.inactive = args.inactive
    settings.temperature = {"method": "nearest", "tolerance": 1000.0}
    if args.seed is not None:
        settings.seed = args.seed
    tal = openmc.Tally(name="mg_mat_flux")
    tal.filters = [
        openmc.MaterialFilter([m["id"] for m in mats]),
        openmc.EnergyFilter(edges),
    ]
    tal.scores = ["flux"]
    tallies = openmc.Tallies([tal])
    model = openmc.Model(geometry=geometry, materials=materials, settings=settings, tallies=tallies)
    model.export_to_xml(str(run_dir))
    if args.dry_run:
        return run_dir
    for old in run_dir.glob("statepoint.*.h5"):
        old.unlink()
    openmc.run(cwd=str(run_dir), threads=args.threads)
    sps = sorted(run_dir.glob("statepoint.*.h5"), key=lambda p: int(p.stem.split(".")[1]))
    if not sps:
        raise RuntimeError(f"no statepoint written in {run_dir}")
    return sps[-1]


def read_mg_result(sp_path: Path, mats: list[dict]):
    import openmc

    with openmc.StatePoint(str(sp_path)) as sp:
        k = sp.keff
        t = sp.get_tally(name="mg_mat_flux")
        mean = np.asarray(t.mean)[:, 0, 0]
    ng = mean.size // len(mats)
    flux = mean.reshape(len(mats), ng)[:, ::-1]  # MG order
    return (float(k.nominal_value), float(k.std_dev)), {m["id"]: flux[i] for i, m in enumerate(mats)}


# --------------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", type=Path, required=True, help="hom deck dir (geometry/materials/settings.xml)")
    ap.add_argument("--statepoint", type=Path, help="CE statepoint (default: newest in --deck)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--orders", default="3",
                    help="comma list of Legendre orders, e.g. 3,1; '0tc' = isotropic with the out-scatter "
                         "transport correction (same data as Atome --sn-scatter p0); '<l>d' / '<l>o' = "
                         "only within-group / cross-group l >= 1 moments (Atome --aniso-part diag/offdiag)")
    ap.add_argument("--particles", type=int, default=100_000)
    ap.add_argument("--batches", type=int, default=350)
    ap.add_argument("--inactive", type=int, default=150)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-rel-std", type=float, default=0.25, help="flux rel. std above which a group falls back")
    ap.add_argument("--dry-run", action="store_true", help="build library + XML only")
    ap.add_argument("--force", action="store_true", help="continue even if the self-check fails")
    ap.add_argument("--no-legendre-fixup", action="store_true",
                    help="write raw Legendre moments (OpenMC's tabular conversion clamps negative f(mu))")
    args = ap.parse_args()

    deck = args.deck
    sp_path = args.statepoint
    if sp_path is None:
        cands = sorted(deck.glob("statepoint.*.h5"), key=lambda p: int(p.stem.split(".")[1]))
        if not cands:
            print(f"error: no statepoint.*.h5 in {deck}; pass --statepoint", file=sys.stderr)
            return 2
        sp_path = cands[-1]
    args.out.mkdir(parents=True, exist_ok=True)

    data, edges, k_ce = read_statepoint(sp_path)
    mats = read_deck_materials(deck)
    cond = {}
    for m in mats:
        d = data.get(m["id"])
        if d is None or d["flux"].sum() <= 0.0:
            continue
        cond[m["id"]] = condense_material(
            d["flux"], d["flux_std"], d["total"], d["absorption"], d["nu_fission"],
            d["nuscatter"], d["chi"], args.max_rel_std, d["nuscatter_mu"],
        )
    # Materials with no flux in this preset (absent from the geometry or never reached):
    # copy a non-fissile structural material so the library is complete.
    for m in mats:
        if m["id"] in cond:
            continue
        donor = next(
            (mm for mm in mats if mm["id"] in cond and not cond[mm["id"]]["fissionable"]),
            next(mm for mm in mats if mm["id"] in cond),
        )
        cond[m["id"]] = dict(cond[donor["id"]])
        cond[m["id"]]["copied_from"] = donor["name"]
        print(f"[mg-ref] material {m['name']} has no flux in the CE run: copying {donor['name']}")

    # Self-check of the tally processing against accuracy-pass D1 (archived CMP statepoint only).
    check = None
    if abs(k_ce[0] - CMP_REFERENCE_K) < 5.0e-8:
        ic = next(m for m in mats if m["name"] == "ic_mox")
        st = cond[ic["id"]]["sig_t"]
        worst = max(abs(st[g] / v - 1.0) for g, v in CMP_IC_MOX_SIGMA_T.items())
        mu0 = cond[ic["id"]]["mu_bar_raw"][0]
        check = {"ic_mox_sigma_t_max_rel_diff": worst, "ic_mox_mu_bar_g0": mu0}
        status = "OK" if worst < 1.0e-4 and abs(mu0 - CMP_IC_MOX_MU_BAR_G0) < 5.0e-4 else "MISMATCH"
        print(f"[mg-ref] self-check vs accuracy-pass D1: sigma_t max rel diff {worst:.2e}, "
              f"mu_bar(g0) {mu0:+.4f} (expected {CMP_IC_MOX_MU_BAR_G0:+.4f}) -> {status}")
        if status != "OK":
            print("[mg-ref] ERROR: tally processing disagrees with the Rust accuracy pass "
                  "(rerun with --force to continue anyway)", file=sys.stderr)
            if not args.force:
                return 3

    # The mu-binned and Legendre nu-scatter tallies score the same analog events: their P0 must
    # agree to round-off and their mean cosines to the bin-centre quadrature error.
    hist_check = {}
    for m in mats:
        d = data.get(m["id"])
        if d is None or d["nuscatter_mu"] is None or d["flux"].sum() <= 0.0:
            continue
        hist_check[m["name"]] = histogram_vs_legendre(d["nuscatter"], d["nuscatter_mu"])
    if hist_check:
        w_p0 = max(v["p0_max_rel_diff"] for v in hist_check.values())
        w_mu = max(v["mu_bar_max_abs_diff"] for v in hist_check.values())
        print(f"[mg-ref] mu-histogram vs Legendre tally: P0 max rel diff {w_p0:.1e}, "
              f"mu_bar max abs diff {w_mu:.4f} (bin-centre quadrature, "
              f"{next(iter(data.values()))['nuscatter_mu'].shape[2]} bins)")
        if w_p0 > 1.0e-6:
            print("[mg-ref] ERROR: mu-binned and Legendre nu-scatter tallies disagree", file=sys.stderr)
            if not args.force:
                return 3

    summary = {
        "statepoint": str(sp_path),
        "k_ce": k_ce,
        "groups": int(edges.size - 1),
        "self_check": check,
        "histogram_check": hist_check,
        "runs": {},
    }
    n_l_tallied = next(iter(cond.values()))["scatter"].shape[2]
    has_mu = all(c.get("scatter_mu") is not None for c in cond.values())
    for tok in [o.strip() for o in args.orders.split(",") if o.strip()]:
        if tok == "h":
            if not has_mu:
                print(f"error: order 'h' needs the '{TALLY_NUSCATTER_MU}' tally (re-emit the deck "
                      "with emit-openmc-core and rerun OpenMC CE)", file=sys.stderr)
                return 2
            tag = "hist"
            lib_path = args.out / f"mgxs_{tag}.h5"
            n_mu = next(iter(cond.values()))["scatter_mu"].shape[2]
            report = build_library(cond, mats, edges, n_mu, lib_path, histogram=True)
            print(f"[mg-ref] {tag}: library {lib_path} ({n_mu} equal mu bins)")
            entry = run_and_report(deck, args, tag, lib_path, mats, edges, report, data, cond, k_ce)
            summary["runs"][tag] = entry
            continue
        tc = tok.endswith("tc")
        part = {"d": "diag", "o": "offdiag"}.get(tok[-1], "all") if not tc else "all"
        num = tok[:-2] if tc else (tok[:-1] if part != "all" else tok)
        order = int(num)
        if not 0 <= order < n_l_tallied or (tc and order != 0) or (part != "all" and order == 0):
            print(f"error: order '{tok}' not available (P0..P{n_l_tallied - 1}, 0tc, or <l>d / <l>o)",
                  file=sys.stderr)
            return 2
        tag = f"p{order}tc" if tc else f"p{order}" + {"all": "", "diag": "d", "offdiag": "o"}[part]
        lib_path = args.out / f"mgxs_{tag}.h5"
        report = build_library(cond, mats, edges, order, lib_path, tc=tc,
                               fixup=not args.no_legendre_fixup, part=part)
        print(f"[mg-ref] {tag}: library {lib_path}")
        for name, r in report.items():
            if r["fallback_groups"] or r["legendre_fixups"] or r["copied_from"]:
                print(f"    {name:14s} fallback groups {r['fallback_groups']} "
                      f"(flux frac {r['fallback_flux_frac']:.2e}), "
                      f"{'TC-capped groups' if tc else 'Legendre fixups'} {r['legendre_fixups']} "
                      f"(P0 weight {r['legendre_fixup_p0_weight_frac']:.2e})"
                      + (f", copied from {r['copied_from']}" if r["copied_from"] else ""))
        summary["runs"][tag] = run_and_report(deck, args, tag, lib_path, mats, edges, report, data, cond, k_ce)

    out_json = args.out / "mg_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"[mg-ref] summary -> {out_json}")
    return 0


def run_and_report(deck, args, tag, lib_path, mats, edges, report, data, cond, k_ce) -> dict:
    """Run one MG library and compare k and region spectra with the CE run."""
    res = run_mg(deck, args.out / tag, lib_path, mats, edges, args)
    entry = {"library": str(lib_path), "materials": report}
    if args.dry_run:
        return entry
    k_mg, flux_mg = read_mg_result(res, mats)
    d = drho_pcm(k_ce[0], k_mg[0])
    sig = 1.0e5 * math.hypot(k_ce[1] / k_ce[0] ** 2, k_mg[1] / k_mg[0] ** 2)
    entry.update({"statepoint": str(res), "k_mg": k_mg, "drho_condensation_pcm": d,
                  "drho_condensation_sigma_pcm": sig})
    # Region spectra: MG vs CE flux shape (each normalised to its own total).
    spec = {}
    for m in mats:
        if m["id"] not in data or cond[m["id"]].get("copied_from"):
            continue
        f_ce = data[m["id"]]["flux"]
        f_mg = flux_mg[m["id"]]
        if f_ce.sum() > 0.0 and f_mg.sum() > 0.0:
            r = (f_mg / f_mg.sum()) / np.where(f_ce > 0.0, f_ce / f_ce.sum(), np.nan)
            spec[m["name"]] = {
                "region_flux_ratio_mg_over_ce": float(f_mg.sum() / f_ce.sum()),
                "shape_ratio_groups_0_12": [round(float(x), 4) for x in r[:13]],
            }
    entry["spectra"] = spec
    print(f"[mg-ref] {tag}: k_MG = {k_mg[0]:.6f} +/- {k_mg[1] * 1e5:.1f} pcm | "
          f"k_CE = {k_ce[0]:.6f} +/- {k_ce[1] * 1e5:.1f} pcm | "
          f"condensation drho = {d:+.1f} +/- {sig:.1f} pcm")
    return entry


if __name__ == "__main__":
    sys.exit(main())
