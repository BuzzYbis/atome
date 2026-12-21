// SPDX-License-Identifier: MIT

//! Creusot-verified empirical material and hydraulic closure laws (`ATOME-SPEC-01` Ch. 5).
//!
//! Every polynomial/rational coefficient is defined once via `define_rat_const!` and shared
//! between Creusot `Real` proofs (with strict safety margins) and runtime `f64` evaluators.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

use crate::define_rat_const;
#[cfg(not(creusot))]
use crate::units::SolverErr;

// - constants section                                                                - //

// --- 1. MOX / UO2 / PuO2 Fuel Closures (ORNL/TM-2000/351, IAEA-TECDOC-1496, Lucuta 1996, Eqs. 5.3-5.9) ---

define_rat_const!(
    FPOR_DEN_C_NUM,
    FPOR_DEN_C_DEN,
    FPOR_DEN_C_RAT,
    fpor_den_c_real,
    fpor_den_c_f64,
    2,
    1
);

define_rat_const!(
    MOX_A1_NUM,
    MOX_A1_DEN,
    MOX_A1_RAT,
    mox_a1_real,
    mox_a1_f64,
    57,
    20
);
define_rat_const!(
    MOX_A0_NUM,
    MOX_A0_DEN,
    MOX_A0_RAT,
    mox_a0_real,
    mox_a0_f64,
    7,
    200
);
define_rat_const!(
    MOX_C1_NUM,
    MOX_C1_DEN,
    MOX_C1_RAT,
    mox_c1_real,
    mox_c1_f64,
    -143,
    200_000
);
define_rat_const!(
    MOX_C0_NUM,
    MOX_C0_DEN,
    MOX_C0_RAT,
    mox_c0_real,
    mox_c0_f64,
    143,
    500_000
);

define_rat_const!(
    MOX_K100_PHONON_NUM,
    MOX_K100_PHONON_DEN,
    MOX_K100_PHONON_RAT,
    mox_k100_phonon_num_real,
    mox_k100_phonon_num_f64,
    11_579,
    10_000
);
define_rat_const!(
    MOX_K100_ELEC_C_NUM,
    MOX_K100_ELEC_C_DEN,
    MOX_K100_ELEC_C_RAT,
    mox_k100_elec_c_real,
    mox_k100_elec_c_f64,
    234_340_000_000,
    1
);
define_rat_const!(
    MOX_K100_ELEC_E_NUM,
    MOX_K100_ELEC_E_DEN,
    MOX_K100_ELEC_E_RAT,
    mox_k100_elec_e_real,
    mox_k100_elec_e_f64,
    16_350,
    1
);

define_rat_const!(
    MOX_BU_AT_PCT_DIV_NUM,
    MOX_BU_AT_PCT_DIV_DEN,
    MOX_BU_AT_PCT_DIV_RAT,
    mox_bu_at_pct_div_real,
    mox_bu_at_pct_div_f64,
    47,
    5
);
define_rat_const!(
    LUCUTA_FD_C1_NUM,
    LUCUTA_FD_C1_DEN,
    LUCUTA_FD_C1_RAT,
    lucuta_fd_c1_real,
    lucuta_fd_c1_f64,
    109,
    100
);
define_rat_const!(
    LUCUTA_FD_EXP_NUM,
    LUCUTA_FD_EXP_DEN,
    LUCUTA_FD_EXP_RAT,
    lucuta_fd_exp_real,
    lucuta_fd_exp_f64,
    653,
    200
);
define_rat_const!(
    LUCUTA_FD_C2_NUM,
    LUCUTA_FD_C2_DEN,
    LUCUTA_FD_C2_RAT,
    lucuta_fd_c2_real,
    lucuta_fd_c2_f64,
    643,
    10_000
);
define_rat_const!(
    LUCUTA_FD_ASYMPT_NUM,
    LUCUTA_FD_ASYMPT_DEN,
    LUCUTA_FD_ASYMPT_RAT,
    lucuta_fd_asympt_real,
    lucuta_fd_asympt_f64,
    1,
    3
);
define_rat_const!(
    LUCUTA_PFP_C_NUM,
    LUCUTA_PFP_C_DEN,
    LUCUTA_PFP_C_RAT,
    lucuta_pfp_c_real,
    lucuta_pfp_c_f64,
    19,
    1_000
);
define_rat_const!(
    LUCUTA_PFP_LIM_NUM,
    LUCUTA_PFP_LIM_DEN,
    LUCUTA_PFP_LIM_RAT,
    lucuta_pfp_lim_real,
    lucuta_pfp_lim_f64,
    3,
    1
);
define_rat_const!(
    LUCUTA_PFP_T0_NUM,
    LUCUTA_PFP_T0_DEN,
    LUCUTA_PFP_T0_RAT,
    lucuta_pfp_t0_real,
    lucuta_pfp_t0_f64,
    1_200,
    1
);
define_rat_const!(
    LUCUTA_PFP_DT_NUM,
    LUCUTA_PFP_DT_DEN,
    LUCUTA_PFP_DT_RAT,
    lucuta_pfp_dt_real,
    lucuta_pfp_dt_f64,
    100,
    1
);
define_rat_const!(
    LUCUTA_FR_AMP_NUM,
    LUCUTA_FR_AMP_DEN,
    LUCUTA_FR_AMP_RAT,
    lucuta_fr_amp_real,
    lucuta_fr_amp_f64,
    1,
    5
);
define_rat_const!(
    LUCUTA_FR_T0_NUM,
    LUCUTA_FR_T0_DEN,
    LUCUTA_FR_T0_RAT,
    lucuta_fr_t0_real,
    lucuta_fr_t0_f64,
    900,
    1
);
define_rat_const!(
    LUCUTA_FR_DT_NUM,
    LUCUTA_FR_DT_DEN,
    LUCUTA_FR_DT_RAT,
    lucuta_fr_dt_real,
    lucuta_fr_dt_f64,
    80,
    1
);

define_rat_const!(
    UO2_MOLAR_MASS_NUM,
    UO2_MOLAR_MASS_DEN,
    UO2_MOLAR_MASS_RAT,
    uo2_molar_mass_real,
    uo2_molar_mass_f64,
    27_003,
    100_000
);
define_rat_const!(
    PUO2_MOLAR_MASS_NUM,
    PUO2_MOLAR_MASS_DEN,
    PUO2_MOLAR_MASS_RAT,
    puo2_molar_mass_real,
    puo2_molar_mass_f64,
    5_421,
    20_000
);

define_rat_const!(
    UO2_CP_T_SCALE_NUM,
    UO2_CP_T_SCALE_DEN,
    UO2_CP_T_SCALE_RAT,
    uo2_cp_t_scale_real,
    uo2_cp_t_scale_f64,
    1_000,
    1
);
define_rat_const!(
    UO2_CP_C0_NUM,
    UO2_CP_C0_DEN,
    UO2_CP_C0_RAT,
    uo2_cp_c0_real,
    uo2_cp_c0_f64,
    521_743,
    10_000
);
define_rat_const!(
    UO2_CP_C1_NUM,
    UO2_CP_C1_DEN,
    UO2_CP_C1_RAT,
    uo2_cp_c1_real,
    uo2_cp_c1_f64,
    87_951,
    1_000
);
define_rat_const!(
    UO2_CP_C2_NUM,
    UO2_CP_C2_DEN,
    UO2_CP_C2_RAT,
    uo2_cp_c2_real,
    uo2_cp_c2_f64,
    -842_411,
    10_000
);
define_rat_const!(
    UO2_CP_C3_NUM,
    UO2_CP_C3_DEN,
    UO2_CP_C3_RAT,
    uo2_cp_c3_real,
    uo2_cp_c3_f64,
    15_771,
    500
);
define_rat_const!(
    UO2_CP_C4_NUM,
    UO2_CP_C4_DEN,
    UO2_CP_C4_RAT,
    uo2_cp_c4_real,
    uo2_cp_c4_f64,
    -13_167,
    5_000
);
define_rat_const!(
    UO2_CP_CM2_NUM,
    UO2_CP_CM2_DEN,
    UO2_CP_CM2_RAT,
    uo2_cp_cm2_real,
    uo2_cp_cm2_f64,
    -71_391,
    100_000
);

define_rat_const!(
    PUO2_CP_C1_NUM,
    PUO2_CP_C1_DEN,
    PUO2_CP_C1_RAT,
    puo2_cp_c1_real,
    puo2_cp_c1_f64,
    32_249,
    100
);
define_rat_const!(
    PUO2_CP_C2_NUM,
    PUO2_CP_C2_DEN,
    PUO2_CP_C2_RAT,
    puo2_cp_c2_real,
    puo2_cp_c2_f64,
    14_679,
    1_000_000
);
define_rat_const!(
    PUO2_CP_THETA_NUM,
    PUO2_CP_THETA_DEN,
    PUO2_CP_THETA_RAT,
    puo2_cp_theta_real,
    puo2_cp_theta_f64,
    58_741,
    100
);

define_rat_const!(
    SOL_C0_NUM,
    SOL_C0_DEN,
    SOL_C0_RAT,
    sol_c0_real,
    sol_c0_f64,
    3120,
    1
);
define_rat_const!(
    SOL_C1_NUM,
    SOL_C1_DEN,
    SOL_C1_RAT,
    sol_c1_real,
    sol_c1_f64,
    -6553,
    10
);
define_rat_const!(
    SOL_C2_NUM,
    SOL_C2_DEN,
    SOL_C2_RAT,
    sol_c2_real,
    sol_c2_f64,
    1682,
    5
);
define_rat_const!(
    SOL_C3_NUM,
    SOL_C3_DEN,
    SOL_C3_RAT,
    sol_c3_real,
    sol_c3_f64,
    -999,
    10
);
define_rat_const!(
    SOL_BU_NUM,
    SOL_BU_DEN,
    SOL_BU_RAT,
    sol_bu_real,
    sol_bu_f64,
    -1,
    2
);

// --- 2. Fink-Leibowitz Liquid Sodium EOS (ANL/RE-95/2, Eqs. 5.25-5.29) ---

define_rat_const!(
    NA_TC_NUM, NA_TC_DEN, NA_TC_RAT, na_tc_real, na_tc_f64, 25_037, 10
);

define_rat_const!(
    NA_RHO_C0_NUM,
    NA_RHO_C0_DEN,
    NA_RHO_C0_RAT,
    na_rho_c0_real,
    na_rho_c0_f64,
    219,
    1
);
define_rat_const!(
    NA_RHO_C1_NUM,
    NA_RHO_C1_DEN,
    NA_RHO_C1_RAT,
    na_rho_c1_real,
    na_rho_c1_f64,
    27_532,
    100
);
define_rat_const!(
    NA_RHO_C2_NUM,
    NA_RHO_C2_DEN,
    NA_RHO_C2_RAT,
    na_rho_c2_real,
    na_rho_c2_f64,
    51_158,
    100
);

define_rat_const!(
    NA_CP_C2_NUM,
    NA_CP_C2_DEN,
    NA_CP_C2_RAT,
    na_cp_c2_real,
    na_cp_c2_f64,
    8291,
    5
);
define_rat_const!(
    NA_CP_C3_NUM,
    NA_CP_C3_DEN,
    NA_CP_C3_RAT,
    na_cp_c3_real,
    na_cp_c3_f64,
    -8479,
    10_000
);
define_rat_const!(
    NA_CP_C4_NUM,
    NA_CP_C4_DEN,
    NA_CP_C4_RAT,
    na_cp_c4_real,
    na_cp_c4_f64,
    44_541,
    100_000_000
);
define_rat_const!(
    NA_CP_C0_NUM,
    NA_CP_C0_DEN,
    NA_CP_C0_RAT,
    na_cp_c0_real,
    na_cp_c0_f64,
    -2_992_600,
    1
);

define_rat_const!(
    NA_K_C0_NUM,
    NA_K_C0_DEN,
    NA_K_C0_RAT,
    na_k_c0_real,
    na_k_c0_f64,
    12_467,
    100
);
define_rat_const!(
    NA_K_C1_NUM,
    NA_K_C1_DEN,
    NA_K_C1_RAT,
    na_k_c1_real,
    na_k_c1_f64,
    -11_381,
    100_000
);
define_rat_const!(
    NA_K_C2_NUM,
    NA_K_C2_DEN,
    NA_K_C2_RAT,
    na_k_c2_real,
    na_k_c2_f64,
    27_613,
    500_000_000
);
define_rat_const!(
    NA_K_C3_NUM,
    NA_K_C3_DEN,
    NA_K_C3_RAT,
    na_k_c3_real,
    na_k_c3_f64,
    -5_921,
    500_000_000_000
);

define_rat_const!(
    NA_MU_C0_NUM,
    NA_MU_C0_DEN,
    NA_MU_C0_RAT,
    na_mu_c0_real,
    na_mu_c0_f64,
    -64_406,
    10_000
);
define_rat_const!(
    NA_MU_C1_NUM,
    NA_MU_C1_DEN,
    NA_MU_C1_RAT,
    na_mu_c1_real,
    na_mu_c1_f64,
    -3_958,
    10_000
);
define_rat_const!(
    NA_MU_C2_NUM,
    NA_MU_C2_DEN,
    NA_MU_C2_RAT,
    na_mu_c2_real,
    na_mu_c2_f64,
    556_835,
    1_000
);

define_rat_const!(
    NA_PSAT_C0_NUM,
    NA_PSAT_C0_DEN,
    NA_PSAT_C0_RAT,
    na_psat_c0_real,
    na_psat_c0_f64,
    119_463,
    10_000
);
define_rat_const!(
    NA_PSAT_C1_NUM,
    NA_PSAT_C1_DEN,
    NA_PSAT_C1_RAT,
    na_psat_c1_real,
    na_psat_c1_f64,
    -1_263_373,
    100
);
define_rat_const!(
    NA_PSAT_C2_NUM,
    NA_PSAT_C2_DEN,
    NA_PSAT_C2_RAT,
    na_psat_c2_real,
    na_psat_c2_f64,
    -4_672,
    10_000
);

// --- 3. Hydraulics Closures (Cheng & Todreas 1986; Schad-Modified, Mikityuk, Ushakov, Lyon-Martinelli, Eqs. 5.19-5.25) ---

define_rat_const!(
    CT_L0_NUM, CT_L0_DEN, CT_L0_RAT, ct_l0_real, ct_l0_f64, -4873, 5
);
define_rat_const!(
    CT_L1_NUM, CT_L1_DEN, CT_L1_RAT, ct_l1_real, ct_l1_f64, 1612, 1
);
define_rat_const!(
    CT_L2_NUM, CT_L2_DEN, CT_L2_RAT, ct_l2_real, ct_l2_f64, -1197, 2
);

define_rat_const!(
    LOG10_300_UB_NUM,
    LOG10_300_UB_DEN,
    LOG10_300_UB_RAT,
    log10_300_ub_real,
    log10_300_ub_f64,
    2478,
    1000
);
define_rat_const!(
    CT_REB_L_COEFF_NUM,
    CT_REB_L_COEFF_DEN,
    CT_REB_L_COEFF_RAT,
    ct_reb_l_coeff_real,
    ct_reb_l_coeff_f64,
    300,
    1
);
define_rat_const!(
    CT_REB_T_COEFF_NUM,
    CT_REB_T_COEFF_DEN,
    CT_REB_T_COEFF_RAT,
    ct_reb_t_coeff_real,
    ct_reb_t_coeff_f64,
    10_000,
    1
);
define_rat_const!(
    CT_SLOPE_L_NUM,
    CT_SLOPE_L_DEN,
    CT_SLOPE_L_RAT,
    ct_slope_l_real,
    ct_slope_l_f64,
    17,
    10
);
define_rat_const!(
    CT_SLOPE_T_NUM,
    CT_SLOPE_T_DEN,
    CT_SLOPE_T_RAT,
    ct_slope_t_real,
    ct_slope_t_f64,
    7,
    10
);

define_rat_const!(
    CT_HL_EXP0_NUM,
    CT_HL_EXP0_DEN,
    CT_HL_EXP0_RAT,
    ct_hl_exp0_real,
    ct_hl_exp0_f64,
    3,
    50
);
define_rat_const!(
    CT_HL_EXP1_NUM,
    CT_HL_EXP1_DEN,
    CT_HL_EXP1_RAT,
    ct_hl_exp1_real,
    ct_hl_exp1_f64,
    -17,
    200
);
define_rat_const!(
    CT_T_P0_NUM,
    CT_T_P0_DEN,
    CT_T_P0_RAT,
    ct_t_p0_real,
    ct_t_p0_f64,
    8_063,
    10_000
);
define_rat_const!(
    CT_T_P1_NUM,
    CT_T_P1_DEN,
    CT_T_P1_RAT,
    ct_t_p1_real,
    ct_t_p1_f64,
    -4_511,
    5_000
);
define_rat_const!(
    CT_T_P2_NUM,
    CT_T_P2_DEN,
    CT_T_P2_RAT,
    ct_t_p2_real,
    ct_t_p2_f64,
    1_763,
    5_000
);
define_rat_const!(
    CT_T_PD_EXP_NUM,
    CT_T_PD_EXP_DEN,
    CT_T_PD_EXP_RAT,
    ct_t_pd_exp_real,
    ct_t_pd_exp_f64,
    97,
    10
);
define_rat_const!(
    CT_HT_EXP0_NUM,
    CT_HT_EXP0_DEN,
    CT_HT_EXP0_RAT,
    ct_ht_exp0_real,
    ct_ht_exp0_f64,
    89,
    50
);
define_rat_const!(
    CT_HT_EXP1_NUM,
    CT_HT_EXP1_DEN,
    CT_HT_EXP1_RAT,
    ct_ht_exp1_real,
    ct_ht_exp1_f64,
    -2,
    1
);
define_rat_const!(
    CT_TURB_RE_EXP_NUM,
    CT_TURB_RE_EXP_DEN,
    CT_TURB_RE_EXP_RAT,
    ct_turb_re_exp_real,
    ct_turb_re_exp_f64,
    9,
    50
);

define_rat_const!(
    SCHAD_C0_NUM,
    SCHAD_C0_DEN,
    SCHAD_C0_RAT,
    schad_c0_real,
    schad_c0_f64,
    -323,
    20
);
define_rat_const!(
    SCHAD_C1_NUM,
    SCHAD_C1_DEN,
    SCHAD_C1_RAT,
    schad_c1_real,
    schad_c1_f64,
    624,
    25
);
define_rat_const!(
    SCHAD_C2_NUM,
    SCHAD_C2_DEN,
    SCHAD_C2_RAT,
    schad_c2_real,
    schad_c2_f64,
    -171,
    20
);
define_rat_const!(
    SCHAD_LOW_PE_NUM,
    SCHAD_LOW_PE_DEN,
    SCHAD_LOW_PE_RAT,
    schad_low_pe_real_c,
    schad_low_pe_f64,
    4_496,
    1_000
);
define_rat_const!(
    SCHAD_PE_SPLIT_NUM,
    SCHAD_PE_SPLIT_DEN,
    SCHAD_PE_SPLIT_RAT,
    schad_pe_split_real,
    schad_pe_split_f64,
    150,
    1
);
define_rat_const!(
    SCHAD_PE_EXP_NUM,
    SCHAD_PE_EXP_DEN,
    SCHAD_PE_EXP_RAT,
    schad_pe_exp_real,
    schad_pe_exp_f64,
    3,
    10
);

define_rat_const!(
    MIK_COEFF_NUM,
    MIK_COEFF_DEN,
    MIK_COEFF_RAT,
    mik_coeff_real,
    mik_coeff_f64,
    47,
    1_000
);
define_rat_const!(
    MIK_EXP_COEFF_NUM,
    MIK_EXP_COEFF_DEN,
    MIK_EXP_COEFF_RAT,
    mik_exp_coeff_real,
    mik_exp_coeff_f64,
    19,
    5
);
define_rat_const!(
    MIK_PE_EXP_NUM,
    MIK_PE_EXP_DEN,
    MIK_PE_EXP_RAT,
    mik_pe_exp_real,
    mik_pe_exp_f64,
    77,
    100
);
define_rat_const!(
    MIK_PE_OFFSET_NUM,
    MIK_PE_OFFSET_DEN,
    MIK_PE_OFFSET_RAT,
    mik_pe_offset_real,
    mik_pe_offset_f64,
    250,
    1
);

define_rat_const!(
    USH_C1_NUM,
    USH_C1_DEN,
    USH_C1_RAT,
    ush_c1_real,
    ush_c1_f64,
    151,
    20
);
define_rat_const!(
    USH_C2_NUM,
    USH_C2_DEN,
    USH_C2_RAT,
    ush_c2_real,
    ush_c2_f64,
    20,
    1
);
define_rat_const!(
    USH_C3_NUM_NUM,
    USH_C3_NUM_DEN,
    USH_C3_NUM_RAT,
    ush_c3_num_real,
    ush_c3_num_f64,
    367,
    100
);
define_rat_const!(
    USH_C3_DEN_NUM,
    USH_C3_DEN_DEN,
    USH_C3_DEN_RAT,
    ush_c3_den_real,
    ush_c3_den_f64,
    90,
    1
);
define_rat_const!(
    USH_PE_E0_NUM,
    USH_PE_E0_DEN,
    USH_PE_E0_RAT,
    ush_pe_e0_real,
    ush_pe_e0_f64,
    14,
    25
);
define_rat_const!(
    USH_PE_E1_NUM,
    USH_PE_E1_DEN,
    USH_PE_E1_RAT,
    ush_pe_e1_real,
    ush_pe_e1_f64,
    19,
    100
);

define_rat_const!(
    LYON_C0_NUM,
    LYON_C0_DEN,
    LYON_C0_RAT,
    lyon_c0_real,
    lyon_c0_f64,
    7,
    1
);
define_rat_const!(
    LYON_C1_NUM,
    LYON_C1_DEN,
    LYON_C1_RAT,
    lyon_c1_real,
    lyon_c1_f64,
    1,
    40
);
define_rat_const!(
    LYON_PE_EXP_NUM,
    LYON_PE_EXP_DEN,
    LYON_PE_EXP_RAT,
    lyon_pe_exp_real,
    lyon_pe_exp_f64,
    4,
    5
);

// --- 4. Cladding 316Ti, Ross-Stoute Gap & Wire-Wrap Mixing Closures (C40) ---

define_rat_const!(
    CLAD_316TI_K0_NUM,
    CLAD_316TI_K0_DEN,
    CLAD_316TI_K0_RAT,
    clad_316ti_k0_real,
    clad_316ti_k0_f64,
    9_248,
    1_000
);
define_rat_const!(
    CLAD_316TI_K1_NUM,
    CLAD_316TI_K1_DEN,
    CLAD_316TI_K1_RAT,
    clad_316ti_k1_real,
    clad_316ti_k1_f64,
    1_571,
    100_000
);
define_rat_const!(
    CLAD_316TI_CP0_NUM,
    CLAD_316TI_CP0_DEN,
    CLAD_316TI_CP0_RAT,
    clad_316ti_cp0_real,
    clad_316ti_cp0_f64,
    459,
    1
);
define_rat_const!(
    CLAD_316TI_CP1_NUM,
    CLAD_316TI_CP1_DEN,
    CLAD_316TI_CP1_RAT,
    clad_316ti_cp1_real,
    clad_316ti_cp1_f64,
    133,
    1_000
);
define_rat_const!(
    CT_MIX_CM_LAM_NUM,
    CT_MIX_CM_LAM_DEN,
    CT_MIX_CM_LAM_RAT,
    ct_mix_cm_lam_real,
    ct_mix_cm_lam_f64,
    77,
    1_000
);
define_rat_const!(
    CT_MIX_CM_TURB_NUM,
    CT_MIX_CM_TURB_DEN,
    CT_MIX_CM_TURB_RAT,
    ct_mix_cm_turb_real,
    ct_mix_cm_turb_f64,
    7,
    50
);
define_rat_const!(
    CT_MIX_CS_LAM_NUM,
    CT_MIX_CS_LAM_DEN,
    CT_MIX_CS_LAM_RAT,
    ct_mix_cs_lam_real,
    ct_mix_cs_lam_f64,
    11,
    200
);
define_rat_const!(
    CT_MIX_CS_TURB_NUM,
    CT_MIX_CS_TURB_DEN,
    CT_MIX_CS_TURB_RAT,
    ct_mix_cs_turb_real,
    ct_mix_cs_turb_f64,
    3,
    4
);
define_rat_const!(
    CT_MIX_KAPPA_NUM,
    CT_MIX_KAPPA_DEN,
    CT_MIX_KAPPA_RAT,
    ct_mix_kappa_real,
    ct_mix_kappa_f64,
    33,
    50
);

// - functions section                                                                - //

// === Logic Real Specifications (Algebraic / Polynomial / Rational) ===

#[logic(open)]
pub fn f_por_real(p: Real) -> Real {
    pearlite! { (Real::from_int(1) - p) / (Real::from_int(1) + fpor_den_c_real() * p) }
}

#[logic(open)]
pub fn mox_a_real(x: Real) -> Real {
    pearlite! { mox_a1_real() * x + mox_a0_real() }
}

#[logic(open)]
pub fn mox_c_real(x: Real) -> Real {
    pearlite! { mox_c1_real() * x + mox_c0_real() }
}

#[logic(open)]
pub fn mox_phonon_denom_real(x: Real, t: Real) -> Real {
    pearlite! { mox_a_real(x) + mox_c_real(x) * t }
}

#[logic(open)]
pub fn mox_k100_phonon_real(x: Real, t: Real) -> Real {
    pearlite! { mox_k100_phonon_num_real() / mox_phonon_denom_real(x, t) }
}

#[logic(open)]
pub fn lucuta_fd_asympt_poly_real(omega: Real) -> Real {
    pearlite! { Real::from_int(1) - lucuta_fd_asympt_real() / (omega * omega) }
}

#[logic(open)]
pub fn lucuta_pfp_real(bu: Real, sig: Real) -> Real {
    pearlite! {
        let b = bu / mox_bu_at_pct_div_real();
        let coeff = lucuta_pfp_c_real() * b;
        Real::from_int(1) + (coeff / (lucuta_pfp_lim_real() - coeff)) * sig
    }
}

#[logic(open)]
pub fn lucuta_fr_real(sig: Real) -> Real {
    pearlite! { Real::from_int(1) - lucuta_fr_amp_real() * sig }
}

#[logic(open)]
pub fn uo2_cp_scaled_real(t_scaled: Real) -> Real {
    pearlite! {
        let t2 = t_scaled * t_scaled;
        let t3 = t2 * t_scaled;
        let t4 = t3 * t_scaled;
        let t5 = t4 * t_scaled;
        let t6 = t5 * t_scaled;
        uo2_cp_c0_real() * t2
            + uo2_cp_c1_real() * t3
            + uo2_cp_c2_real() * t4
            + uo2_cp_c3_real() * t5
            + uo2_cp_c4_real() * t6
            + uo2_cp_cm2_real()
    }
}

#[logic(open)]
pub fn puo2_cp_algebraic_real(t: Real, einstein_fac: Real) -> Real {
    pearlite! {
        puo2_cp_c1_real() * (puo2_cp_theta_real() * puo2_cp_theta_real() / (t * t)) * einstein_fac
            + Real::from_int(2) * puo2_cp_c2_real() * t
    }
}

#[logic(open)]
pub fn mox_molar_mass_real(y: Real) -> Real {
    pearlite! { (Real::from_int(1) - y) * uo2_molar_mass_real() + y * puo2_molar_mass_real() }
}

#[logic(open)]
pub fn mox_cp_neumann_kopp_real(y: Real, cp_uo2_mol: Real, cp_puo2_kg: Real) -> Real {
    pearlite! {
        ((Real::from_int(1) - y) * cp_uo2_mol + y * (puo2_molar_mass_real() * cp_puo2_kg))
            / mox_molar_mass_real(y)
    }
}

#[logic(open)]
pub fn mox_solidus_real(y: Real, bu: Real) -> Real {
    pearlite! {
        sol_c0_real()
            + sol_c1_real() * y
            + sol_c2_real() * y * y
            + sol_c3_real() * y * y * y
            + sol_bu_real() * bu
    }
}

#[logic(open)]
pub fn na_rho_u_real(u: Real) -> Real {
    pearlite! { na_rho_c0_real() + na_rho_c1_real() * u * u + na_rho_c2_real() * u }
}

#[logic(open)]
pub fn na_cp_scaled_real(t: Real) -> Real {
    pearlite! {
        na_cp_c2_real() * t * t
            + na_cp_c3_real() * t * t * t
            + na_cp_c4_real() * t * t * t * t
            + na_cp_c0_real()
    }
}

#[logic(open)]
pub fn na_k_real(t: Real) -> Real {
    pearlite! {
        na_k_c0_real()
            + na_k_c1_real() * t
            + na_k_c2_real() * t * t
            + na_k_c3_real() * t * t * t
    }
}

#[logic(open)]
pub fn na_ln_mu_real(t: Real, ln_t: Real) -> Real {
    pearlite! { na_mu_c0_real() + na_mu_c1_real() * ln_t + na_mu_c2_real() / t }
}

#[logic(open)]
pub fn na_ln_psat_real(t: Real, ln_t: Real) -> Real {
    pearlite! { na_psat_c0_real() + na_psat_c1_real() / t + na_psat_c2_real() * ln_t }
}

#[logic(open)]
pub fn schad_pitch_poly_real(r: Real) -> Real {
    pearlite! { schad_c0_real() + schad_c1_real() * r + schad_c2_real() * r * r }
}

#[logic(open)]
pub fn ct_laminar_poly_real(r: Real) -> Real {
    pearlite! { ct_l0_real() + ct_l1_real() * r + ct_l2_real() * r * r }
}

#[logic(open)]
pub fn ct_turbulent_log_poly_real(log_hw: Real) -> Real {
    pearlite! { ct_t_p0_real() + ct_t_p1_real() * log_hw + ct_t_p2_real() * log_hw * log_hw }
}

#[logic(open)]
pub fn ct_intermittency_real(log_re: Real, log_re_l: Real, log_re_t: Real) -> Real {
    pearlite! { (log_re - log_re_l) / (log_re_t - log_re_l) }
}

#[logic(open)]
pub fn ct_transition_blend_real(
    f_lam: Real,
    f_turb: Real,
    one_minus_psi_cbrt: Real,
    psi_cbrt: Real,
) -> Real {
    pearlite! { f_lam * one_minus_psi_cbrt + f_turb * psi_cbrt }
}

#[logic(open)]
pub fn mikityuk_nusselt_real(exp_neg: Real, pe_pow: Real) -> Real {
    pearlite! { mik_coeff_real() * (Real::from_int(1) - exp_neg) * (pe_pow + mik_pe_offset_real()) }
}

#[logic(open)]
pub fn ushakov_base_real(r: Real, r13: Real) -> Real {
    pearlite! { ush_c1_real() * r - ush_c2_real() / r13 }
}

#[logic(open)]
pub fn ushakov_pe_coeff_real(r: Real) -> Real {
    pearlite! { ush_c3_num_real() / (ush_c3_den_real() * r * r) }
}

#[logic(open)]
pub fn ushakov_pe_exp_real(r: Real) -> Real {
    pearlite! { ush_pe_e0_real() + ush_pe_e1_real() * r }
}

#[logic(open)]
pub fn lyon_nusselt_real(pe_pow: Real) -> Real {
    pearlite! { lyon_c0_real() + lyon_c1_real() * pe_pow }
}

/// Type 316Ti cladding thermal conductivity `k_clad(T) = 9.248 + 1.571e-2 * T` (`C40`).
#[logic(open)]
pub fn clad_316ti_k_real(t: Real) -> Real {
    pearlite! { clad_316ti_k0_real() + clad_316ti_k1_real() * t }
}

/// Type 316Ti cladding specific heat `c_p(T) = 459.0 + 0.133 * T` (`C40`).
#[logic(open)]
pub fn clad_316ti_cp_real(t: Real) -> Real {
    pearlite! { clad_316ti_cp0_real() + clad_316ti_cp1_real() * t }
}

/// Ross-Stoute harmonic-mean solid conductivity `2 * k_f * k_c / (k_f + k_c)` (`C40`).
#[logic(open)]
pub fn ross_stoute_harmonic_k_real(k_f: Real, k_c: Real) -> Real {
    pearlite! { (Real::from_int(2) * k_f * k_c) / (k_f + k_c) }
}

/// Ross-Stoute radiation view-factor denominator `1/eps_f + (r_fo/r_ci) * (1/eps_c - 1)` (`C40`).
#[logic(open)]
pub fn ross_stoute_view_denom_real(
    eps_f: Real,
    eps_c: Real,
    r_fo: Real,
    r_ci: Real,
) -> Real {
    pearlite! {
        Real::from_int(1) / eps_f
            + (r_fo / r_ci) * (Real::from_int(1) / eps_c - Real::from_int(1))
    }
}

/// Proves Type 316Ti cladding `k_clad(T) > 13 W/(m*K)`, `cp_clad(T) > 490 J/(kg*K)`, and strict
/// monotonic increase across `[298.15, 2500] K` (`C40`).
#[logic]
#[requires(Real::from_int(5963) / Real::from_int(20) <= t1 && t1 < t2 && t2 <= Real::from_int(2500))]
#[ensures(clad_316ti_k_real(t1) > Real::from_int(13))]
#[ensures(clad_316ti_k_real(t1) < clad_316ti_k_real(t2))]
#[ensures(clad_316ti_cp_real(t1) > Real::from_int(490))]
#[ensures(clad_316ti_cp_real(t1) < clad_316ti_cp_real(t2))]
pub fn clad_316ti_props_positive(t1: Real, t2: Real) {}

/// Proves Ross-Stoute gap conductance algebraic positivity (`C40`): harmonic mean `k_m > 0`,
/// radiative view denominator `>= 1`, factored radiation polynomial `(T_fo^2 + T_ci^2)(T_fo + T_ci) > 0`,
/// and scaled total conductance `(h_f + h_s + h_r) * h_scale > 0`.
#[logic]
#[requires(t_fo > Real::from_int(0) && t_ci > Real::from_int(0))]
#[requires(k_f > Real::from_int(0) && k_c > Real::from_int(0))]
#[requires(Real::from_int(0) < eps_f && eps_f <= Real::from_int(1))]
#[requires(Real::from_int(0) < eps_c && eps_c <= Real::from_int(1))]
#[requires(Real::from_int(0) < r_fo && r_fo <= r_ci)]
#[requires(h_f > Real::from_int(0) && h_s >= Real::from_int(0) && h_r > Real::from_int(0) && h_scale > Real::from_int(0))]
#[ensures(ross_stoute_harmonic_k_real(k_f, k_c) > Real::from_int(0))]
#[ensures(ross_stoute_view_denom_real(eps_f, eps_c, r_fo, r_ci) >= Real::from_int(1))]
#[ensures((t_fo * t_fo + t_ci * t_ci) * (t_fo + t_ci) > Real::from_int(0))]
#[ensures((h_f + h_s + h_r) * h_scale > Real::from_int(0))]
pub fn ross_stoute_conductance_positive(
    t_fo: Real,
    t_ci: Real,
    k_f: Real,
    k_c: Real,
    eps_f: Real,
    eps_c: Real,
    r_fo: Real,
    r_ci: Real,
    h_f: Real,
    h_s: Real,
    h_r: Real,
    h_scale: Real,
) {
}

/// Proves Cheng-Todreas wire-wrap mixing linear interpolants (`c_m`, `c_s`) stay strictly positive
/// for intermittency `psi in [0, 1]` and positive geometry ratios (`C40`).
#[logic]
#[requires(Real::from_int(0) <= psi && psi <= Real::from_int(1))]
#[requires(gap_pow > Real::from_int(0) && hw_pow > Real::from_int(0))]
#[requires(tan_theta > Real::from_int(0) && area_fac > Real::from_int(0))]
#[ensures({
    let cm_base = ct_mix_cm_lam_real() + (ct_mix_cm_turb_real() - ct_mix_cm_lam_real()) * psi;
    let cs_base = ct_mix_cs_lam_real() + (ct_mix_cs_turb_real() - ct_mix_cs_lam_real()) * psi;
    cm_base >= ct_mix_cm_lam_real()
        && cs_base >= ct_mix_cs_lam_real()
        && cm_base * gap_pow * area_fac * tan_theta > Real::from_int(0)
        && cs_base * hw_pow * area_fac * tan_theta > Real::from_int(0)
})]
pub fn ct_wire_mixing_positive(
    psi: Real,
    gap_pow: Real,
    hw_pow: Real,
    tan_theta: Real,
    area_fac: Real,
) {
}

// === Creusot Formal Proofs (Why3 -> Z3 / Alt-Ergo / CVC5) ===

/// Proves `F_por(p) > 0.6` and strict monotonic decrease on `p in [0, 0.15]`.
#[logic]
#[requires(Real::from_int(0) <= p1 && p1 <= Real::from_int(3) / Real::from_int(20))]
#[requires(Real::from_int(0) <= p2 && p2 <= Real::from_int(3) / Real::from_int(20))]
#[requires(p1 < p2)]
#[ensures(f_por_real(p1) > Real::from_int(3) / Real::from_int(5))]
#[ensures(f_por_real(p2) > Real::from_int(3) / Real::from_int(5))]
#[ensures(f_por_real(p1) > f_por_real(p2))]
pub fn mox_f_por_positive_and_decreasing(p1: Real, p2: Real) {}

/// Proves `C(x) > 0`, `A(x) + C(x)*T in (0.03, 1)`, and phonon `k_100` component `> 1` on
/// `x in [0, 0.05]`, `T in [298.15, 3100]`.
#[logic]
#[requires(Real::from_int(0) <= x && x <= Real::from_int(1) / Real::from_int(20))]
#[requires(Real::from_int(5963) / Real::from_int(20) <= t && t <= Real::from_int(3100))]
#[ensures(mox_c_real(x) > Real::from_int(0))]
#[ensures(mox_phonon_denom_real(x, t) > Real::from_int(3) / Real::from_int(100))]
#[ensures(mox_phonon_denom_real(x, t) < Real::from_int(1))]
#[ensures(mox_k100_phonon_real(x, t) > Real::from_int(1))]
pub fn mox_phonon_denom_positive(x: Real, t: Real) {}

/// Proves Lucuta `F_D` asymptotic limit `1 - 1/(3*omega^2) in (0.99, 1)` for `omega > 1e8`,
/// `F_PFP >= 1` for `Bu in [0, 80]`, `F_R in (0.8, 1)` for `sig in (0, 1)`, and product positivity.
#[logic]
#[requires(omega > Real::from_int(100_000_000))]
#[requires(Real::from_int(0) <= bu && bu <= Real::from_int(80))]
#[requires(Real::from_int(0) < sig_pfp && sig_pfp < Real::from_int(1))]
#[requires(Real::from_int(0) < sig_r && sig_r < Real::from_int(1))]
#[requires(k100 > Real::from_int(1) && f_por > Real::from_int(3) / Real::from_int(5))]
#[ensures(lucuta_fd_asympt_poly_real(omega) > Real::from_int(99) / Real::from_int(100))]
#[ensures(lucuta_fd_asympt_poly_real(omega) < Real::from_int(1))]
#[ensures(lucuta_pfp_real(bu, sig_pfp) >= Real::from_int(1))]
#[ensures(lucuta_fr_real(sig_r) > Real::from_int(4) / Real::from_int(5))]
#[ensures(lucuta_fr_real(sig_r) < Real::from_int(1))]
#[ensures(
    k100 * f_por * lucuta_fd_asympt_poly_real(omega) * lucuta_pfp_real(bu, sig_pfp) * lucuta_fr_real(sig_r)
        > Real::from_int(2) / Real::from_int(5)
)]
pub fn mox_lucuta_factors_valid(
    omega: Real,
    bu: Real,
    sig_pfp: Real,
    sig_r: Real,
    k100: Real,
    f_por: Real,
) {
}

/// Proves IAEA-TECDOC-1496 `UO2` molar `Cp(T) > 50 J/(mol*K)` on `t = T/1000 in [0.29815, 3.120]`.
#[logic]
#[requires(Real::from_int(5963) / Real::from_int(20_000) <= t_s && t_s <= Real::from_int(78) / Real::from_int(25))]
#[ensures(uo2_cp_scaled_real(t_s) > Real::from_int(50) * t_s * t_s)]
pub fn uo2_cp_strictly_positive(t_s: Real) {
    // Split at t_s = 1 and group adjacent degree-3/4/5/6 terms so SMT solvers close cleanly.
    proof_assert! {
        let t2 = t_s * t_s;
        let t3 = t2 * t_s;
        let t5 = t2 * t3;
        t_s <= Real::from_int(1) ==>
            (uo2_cp_c0_real() - Real::from_int(50)) * t2 + uo2_cp_cm2_real()
                + t3 * (uo2_cp_c1_real() + uo2_cp_c2_real() * t_s)
                + t5 * (uo2_cp_c3_real() + uo2_cp_c4_real() * t_s)
                > Real::from_int(0)
    };
    proof_assert! {
        let t2 = t_s * t_s;
        let t3 = t2 * t_s;
        t_s >= Real::from_int(1) ==>
            (uo2_cp_c0_real() - Real::from_int(50)) * t2 + uo2_cp_cm2_real() > Real::from_int(0)
                && uo2_cp_c1_real() + uo2_cp_c2_real() * t_s + uo2_cp_c3_real() * t2
                    + uo2_cp_c4_real() * t3 > Real::from_int(0)
    };
}

/// Proves ORNL/TM-2000/351 `PuO2` algebraic `cp(T) > 0`, `2*C2*T` strictly increasing, and
/// Neumann-Kopp `cp_MOX(T, y) > 150 J/(kg*K)` for `y in [0, 1]`.
#[logic]
#[requires(Real::from_int(5963) / Real::from_int(20) <= t1 && t1 < t2 && t2 <= Real::from_int(2701))]
#[requires(e1 > Real::from_int(0) && e2 > Real::from_int(0))]
#[requires(Real::from_int(0) <= y && y <= Real::from_int(1))]
#[requires(cp_uo2_mol > Real::from_int(50) && cp_puo2_kg > Real::from_int(150))]
#[ensures(puo2_cp_algebraic_real(t1, e1) > Real::from_int(0))]
#[ensures(puo2_cp_algebraic_real(t2, e2) > Real::from_int(0))]
#[ensures(Real::from_int(2) * puo2_cp_c2_real() * t1 < Real::from_int(2) * puo2_cp_c2_real() * t2)]
#[ensures(mox_molar_mass_real(y) >= uo2_molar_mass_real())]
#[ensures(mox_cp_neumann_kopp_real(y, cp_uo2_mol, cp_puo2_kg) > Real::from_int(150))]
pub fn puo2_and_mox_cp_positive(
    t1: Real,
    t2: Real,
    e1: Real,
    e2: Real,
    y: Real,
    cp_uo2_mol: Real,
    cp_puo2_kg: Real,
) {
}

/// Proves `T_solidus(y, Bu) > 2500 K` on `y in [0, 0.30]`, `Bu in [0, 80]`.
#[logic]
#[requires(Real::from_int(0) <= y && y <= Real::from_int(3) / Real::from_int(10))]
#[requires(Real::from_int(0) <= bu && bu <= Real::from_int(80))]
#[ensures(mox_solidus_real(y, bu) > Real::from_int(2500))]
pub fn mox_solidus_above_2500(y: Real, bu: Real) {}

/// Proves Fink-Leibowitz `rho_Na >= 219 kg/m^3` and strictly decreasing in `T` (increasing in `u = sqrt(1 - T/Tc)`).
#[logic]
#[requires(Real::from_int(0) <= u2 && u2 < u1 && u1 <= Real::from_int(1))]
#[ensures(na_rho_u_real(u1) >= Real::from_int(219))]
#[ensures(na_rho_u_real(u2) >= Real::from_int(219))]
#[ensures(na_rho_u_real(u1) > na_rho_u_real(u2))]
pub fn sodium_rho_positive_and_monotone(u1: Real, u2: Real) {}

/// Proves Fink-Leibowitz `cp_Na(T) > 1000 J/(kg*K)` (strict margin) on `T in [371, 1644] K`.
#[logic]
#[requires(Real::from_int(371) <= t && t <= Real::from_int(1644))]
#[ensures(na_cp_scaled_real(t) > Real::from_int(1000) * t * t)]
pub fn sodium_cp_strictly_positive(t: Real) {}

/// Proves Fink-Leibowitz `k_Na(T) > 30 W/(m*K)` (strict margin) on `T in [371, 1500] K`.
#[logic]
#[requires(Real::from_int(371) <= t && t <= Real::from_int(1500))]
#[ensures(na_k_real(t) > Real::from_int(30))]
pub fn sodium_k_strictly_positive(t: Real) {}

/// Proves Fink-Leibowitz `ln(mu_Na)` strictly decreasing and `ln(P_sat)` strictly increasing on
/// `[371, 2500]` / `[371, 2503.7]` using the algebraic concavity bound `0 < ln(T2) - ln(T1) <= (T2 - T1) / T1`.
#[logic]
#[requires(Real::from_int(371) <= t1 && t1 < t2 && t2 <= Real::from_int(2500))]
#[requires(ln_t1 < ln_t2 && ln_t2 - ln_t1 <= (t2 - t1) / t1)]
#[ensures(na_ln_mu_real(t1, ln_t1) > na_ln_mu_real(t2, ln_t2))]
#[ensures(na_ln_psat_real(t1, ln_t1) < na_ln_psat_real(t2, ln_t2))]
pub fn sodium_mu_and_psat_monotone(t1: Real, t2: Real, ln_t1: Real, ln_t2: Real) {}

/// Proves `ln(P_sat)` strictly increasing all the way to `T_c = 2503.7 K`.
#[logic]
#[requires(Real::from_int(371) <= t1 && t1 < t2 && t2 <= na_tc_real())]
#[requires(ln_t1 < ln_t2 && ln_t2 - ln_t1 <= (t2 - t1) / t1)]
#[ensures(na_ln_psat_real(t1, ln_t1) < na_ln_psat_real(t2, ln_t2))]
pub fn sodium_psat_increasing_to_tc(t1: Real, t2: Real, ln_t1: Real, ln_t2: Real) {}

/// Proves Schad-Modified pitch polynomial `> 0.5` and `Nu > 2` on `p/D in [1.1, 1.5]`.
#[logic]
#[requires(Real::from_int(11) / Real::from_int(10) <= r && r <= Real::from_int(3) / Real::from_int(2))]
#[requires(pe_pow >= schad_low_pe_real_c())]
#[ensures(schad_pitch_poly_real(r) > Real::from_int(1) / Real::from_int(2))]
#[ensures(schad_low_pe_real_c() * schad_pitch_poly_real(r) > Real::from_int(2))]
#[ensures(schad_pitch_poly_real(r) * pe_pow > Real::from_int(2))]
pub fn schad_pitch_poly_positive(r: Real, pe_pow: Real) {}

/// Proves Cheng-Todreas laminar polynomial `> 30`, turbulent log-polynomial `> 0.2`,
/// `Re_bL < Re_bT` on `p/D in [1.067, 1.35]`, and transition blend positivity.
#[logic]
#[requires(Real::from_int(1067) / Real::from_int(1000) <= r && r <= Real::from_int(27) / Real::from_int(20))]
#[requires(log_re_l < log_re && log_re < log_re_t)]
#[requires(f_lam > Real::from_int(0) && f_turb > Real::from_int(0))]
#[requires(one_minus_psi_cbrt > Real::from_int(0) && psi_cbrt > Real::from_int(0))]
#[ensures(ct_laminar_poly_real(r) > Real::from_int(30))]
#[ensures(ct_turbulent_log_poly_real(log_hw) > Real::from_int(1) / Real::from_int(5))]
#[ensures(
    log10_300_ub_real() + ct_slope_l_real() * (r - Real::from_int(1))
        < Real::from_int(4) + ct_slope_t_real() * (r - Real::from_int(1))
)]
#[ensures(Real::from_int(0) < ct_intermittency_real(log_re, log_re_l, log_re_t))]
#[ensures(ct_intermittency_real(log_re, log_re_l, log_re_t) < Real::from_int(1))]
#[ensures(ct_transition_blend_real(f_lam, f_turb, one_minus_psi_cbrt, psi_cbrt) > Real::from_int(0))]
pub fn cheng_todreas_domain_valid(
    r: Real,
    log_hw: Real,
    log_re: Real,
    log_re_l: Real,
    log_re_t: Real,
    f_lam: Real,
    f_turb: Real,
    one_minus_psi_cbrt: Real,
    psi_cbrt: Real,
) {
}

/// Proves algebraic positivity of Mikityuk, Ushakov/Subbotin, and Lyon-Martinelli Nusselt laws.
#[logic]
#[requires(Real::from_int(11) / Real::from_int(10) <= r_mik && r_mik <= Real::from_int(39) / Real::from_int(20))]
#[requires(Real::from_int(0) < exp_neg && exp_neg <= Real::from_int(3) / Real::from_int(4))]
#[requires(Real::from_int(6) / Real::from_int(5) <= r_ush && r_ush <= Real::from_int(2))]
#[requires(r13 >= Real::from_int(10))]
#[requires(pe_pow > Real::from_int(0))]
#[ensures(mik_exp_coeff_real() * (r_mik - Real::from_int(1)) > Real::from_int(0))]
#[ensures(mikityuk_nusselt_real(exp_neg, pe_pow) > Real::from_int(29) / Real::from_int(10))]
#[ensures(ushakov_base_real(r_ush, r13) > Real::from_int(7))]
#[ensures(ushakov_pe_coeff_real(r_ush) > Real::from_int(0))]
#[ensures(ushakov_pe_exp_real(r_ush) > Real::from_int(3) / Real::from_int(4))]
#[ensures(ushakov_base_real(r_ush, r13) + ushakov_pe_coeff_real(r_ush) * pe_pow > Real::from_int(7))]
#[ensures(lyon_nusselt_real(pe_pow) > Real::from_int(7))]
pub fn liquid_metal_nusselt_positive(
    r_mik: Real,
    exp_neg: Real,
    r_ush: Real,
    r13: Real,
    pe_pow: Real,
) {
}

// === Executable f64 Evaluators (Single Source of Truth) ===

/// Evaluates MOX porosity correction factor `F_por(p) = (1 - p) / (1 + 2p)` (`ATOME-SPEC-01` Eq. 5.5).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if porosity `p` is non-finite or outside `[0, 0.15]`.
#[cfg(not(creusot))]
pub fn f_por_f64(p: f64) -> Result<f64, SolverErr> {
    if !p.is_finite() || p < 0.0 || p > 0.15 {
        return Err(SolverErr::InvalidInput(
            "MOX porosity outside [0, 0.15]".to_string(),
        ));
    }
    Ok((1.0 - p) / (1.0 + fpor_den_c_f64() * p))
}

/// Evaluates MOX phonon thermal-resistivity denominator `A(x) + C(x) * T` (`ATOME-SPEC-01` Eq. 5.4).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `x` is outside `[0, 0.05]` or `t_k` is outside `[298.15, 3100] K`.
#[cfg(not(creusot))]
pub fn mox_phonon_denom_f64(x: f64, t_k: f64) -> Result<f64, SolverErr> {
    if !x.is_finite()
        || x < 0.0
        || x > 0.05
        || !t_k.is_finite()
        || t_k < 298.15
        || t_k > 3100.0
    {
        return Err(SolverErr::InvalidInput(
            "MOX (x, T) outside [0,0.05]x[298.15,3100]".to_string(),
        ));
    }
    let a = mox_a1_f64() * x + mox_a0_f64();
    let c = mox_c1_f64() * x + mox_c0_f64();
    Ok(a + c * t_k)
}

/// Evaluates `k_100(T, x)` [W/(m*K)] for solid MOX at 100% TD (`ATOME-SPEC-01` Eq. 5.3).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `(x_stoich, t_k)` lies outside validity domain.
#[cfg(not(creusot))]
pub fn mox_k100_f64(t_k: f64, x_stoich: f64) -> Result<f64, SolverErr> {
    let denom = mox_phonon_denom_f64(x_stoich, t_k)?;
    let phonon = mox_k100_phonon_num_f64() / denom;
    let elec = mox_k100_elec_c_f64() * (-(mox_k100_elec_e_f64()) / t_k).exp()
        / (t_k * t_k * t_k.sqrt());
    Ok(phonon + elec)
}

/// Evaluates Lucuta dissolved fission-product factor `F_D(Bu, T)` (`ATOME-SPEC-01` Eq. 5.6).
/// Returns `1.0` identically at `bu_gwd_thm == 0.0`, and uses `1 - 1/(3*omega^2)` for `omega > 1e8`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `(t_k, bu_gwd_thm)` lies outside `[298.15, 3100] x [0, 80]`.
#[cfg(not(creusot))]
pub fn lucuta_fd_f64(t_k: f64, bu_gwd_thm: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite()
        || t_k < 298.15
        || t_k > 3100.0
        || !bu_gwd_thm.is_finite()
        || bu_gwd_thm < 0.0
        || bu_gwd_thm > 80.0
    {
        return Err(SolverErr::InvalidInput(
            "Lucuta F_D (T, Bu) outside [298.15,3100]x[0,80]".to_string(),
        ));
    }
    if bu_gwd_thm == 0.0 {
        return Ok(1.0);
    }
    let b_at_pct = bu_gwd_thm / mox_bu_at_pct_div_f64();
    let omega = lucuta_fd_c1_f64() / b_at_pct.powf(lucuta_fd_exp_f64())
        + lucuta_fd_c2_f64() * (t_k / b_at_pct).sqrt();
    if !omega.is_finite() {
        return Ok(1.0);
    }
    if omega > 1.0e8 {
        Ok(1.0 - lucuta_fd_asympt_f64() / (omega * omega))
    } else {
        Ok(omega * (1.0 / omega).atan())
    }
}

/// Evaluates Lucuta precipitated fission-product factor `F_PFP(Bu, T)` (`ATOME-SPEC-01` Eq. 5.6).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `(t_k, bu_gwd_thm)` lies outside `[298.15, 3100] x [0, 80]`.
#[cfg(not(creusot))]
pub fn lucuta_pfp_f64(t_k: f64, bu_gwd_thm: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite()
        || t_k < 298.15
        || t_k > 3100.0
        || !bu_gwd_thm.is_finite()
        || bu_gwd_thm < 0.0
        || bu_gwd_thm > 80.0
    {
        return Err(SolverErr::InvalidInput(
            "Lucuta F_PFP (T, Bu) outside [298.15,3100]x[0,80]".to_string(),
        ));
    }
    if bu_gwd_thm == 0.0 {
        return Ok(1.0);
    }
    let b_at_pct = bu_gwd_thm / mox_bu_at_pct_div_f64();
    let cb = lucuta_pfp_c_f64() * b_at_pct;
    let sig = 1.0 / (1.0 + (-(t_k - lucuta_pfp_t0_f64()) / lucuta_pfp_dt_f64()).exp());
    Ok(1.0 + (cb / (lucuta_pfp_lim_f64() - cb)) * sig)
}

/// Evaluates Lucuta radiation point-defect factor `F_R(T)` (`ATOME-SPEC-01` Eq. 5.6).
/// Returns `1.0` identically at `bu_gwd_thm == 0.0`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `(t_k, bu_gwd_thm)` lies outside `[298.15, 3100] x [0, 80]`.
#[cfg(not(creusot))]
pub fn lucuta_fr_f64(t_k: f64, bu_gwd_thm: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite()
        || t_k < 298.15
        || t_k > 3100.0
        || !bu_gwd_thm.is_finite()
        || bu_gwd_thm < 0.0
        || bu_gwd_thm > 80.0
    {
        return Err(SolverErr::InvalidInput(
            "Lucuta F_R (T, Bu) outside [298.15,3100]x[0,80]".to_string(),
        ));
    }
    if bu_gwd_thm == 0.0 {
        return Ok(1.0);
    }
    let sig = 1.0 / (1.0 + ((t_k - lucuta_fr_t0_f64()) / lucuta_fr_dt_f64()).exp());
    Ok(1.0 - lucuta_fr_amp_f64() * sig)
}

/// Evaluates full irradiated MOX thermal conductivity `k_mox(T, x, p, Bu)` [W/(m*K)]
/// (`ATOME-SPEC-01` Eqs. 5.3-5.6).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if any thermodynamic or burnup input lies outside its correlation range.
#[cfg(not(creusot))]
pub fn mox_k_f64(
    t_k: f64,
    x_stoich: f64,
    p_porosity: f64,
    bu_gwd_thm: f64,
) -> Result<f64, SolverErr> {
    let k100 = mox_k100_f64(t_k, x_stoich)?;
    let f_por = f_por_f64(p_porosity)?;
    let f_d = lucuta_fd_f64(t_k, bu_gwd_thm)?;
    let f_pfp = lucuta_pfp_f64(t_k, bu_gwd_thm)?;
    let f_r = lucuta_fr_f64(t_k, bu_gwd_thm)?;
    Ok(k100 * f_por * f_d * f_pfp * f_r)
}

// - structures section                                                               - //

/// Precomputed per-pin MOX thermal-conductivity evaluator (`toward-m10.md` §3.2 E).
/// Hoists temperature-independent stoichiometry, porosity, and burnup terms once per pin while
/// reproducing [`mox_k_f64`] bit for bit on every in-domain shell temperature `t_k in [298.15, 3100]`.
#[cfg(not(creusot))]
#[derive(Clone, Copy, Debug)]
pub struct MoxKPin {
    a_x: f64,
    c_x: f64,
    f_por: f64,
    bu_zero: bool,
    b_at_pct: f64,
    fd_base: f64,
    pfp_coeff: f64,
}

#[cfg(not(creusot))]
impl MoxKPin {
    // constructors
    /// Validates `(x_stoich, p_porosity, bu_gwd_thm)` once and hoists all pin-constant terms.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if any pin parameter lies outside correlation bounds.
    pub fn try_new(
        x_stoich: f64,
        p_porosity: f64,
        bu_gwd_thm: f64,
    ) -> Result<Self, SolverErr> {
        if !x_stoich.is_finite() || !(0.0..=0.05).contains(&x_stoich) {
            return Err(SolverErr::InvalidInput(
                "MOX x_stoich outside [0, 0.05]".to_string(),
            ));
        }
        let f_por = f_por_f64(p_porosity)?;
        if !bu_gwd_thm.is_finite() || !(0.0..=80.0).contains(&bu_gwd_thm) {
            return Err(SolverErr::InvalidInput(
                "MOX burnup outside [0, 80] GWd/tHM".to_string(),
            ));
        }
        let a_x = mox_a1_f64() * x_stoich + mox_a0_f64();
        let c_x = mox_c1_f64() * x_stoich + mox_c0_f64();
        let bu_zero = bu_gwd_thm == 0.0;
        let b_at_pct = if bu_zero {
            0.0
        } else {
            bu_gwd_thm / mox_bu_at_pct_div_f64()
        };
        let fd_base = if bu_zero {
            0.0
        } else {
            lucuta_fd_c1_f64() / b_at_pct.powf(lucuta_fd_exp_f64())
        };
        let pfp_coeff = if bu_zero {
            0.0
        } else {
            let cb = lucuta_pfp_c_f64() * b_at_pct;
            cb / (lucuta_pfp_lim_f64() - cb)
        };
        Ok(Self {
            a_x,
            c_x,
            f_por,
            bu_zero,
            b_at_pct,
            fd_base,
            pfp_coeff,
        })
    }

    // functions
    /// Evaluates `k_mox(t_k)` bit-identically to [`mox_k_f64`].
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `t_k` lies outside `[298.15, 3100] K`.
    #[inline]
    pub fn eval(&self, t_k: f64) -> Result<f64, SolverErr> {
        if !t_k.is_finite() || !(298.15..=3100.0).contains(&t_k) {
            return Err(SolverErr::InvalidInput(
                "MOX T outside [298.15, 3100] K".to_string(),
            ));
        }
        let phonon = mox_k100_phonon_num_f64() / (self.a_x + self.c_x * t_k);
        let elec = mox_k100_elec_c_f64() * (-(mox_k100_elec_e_f64()) / t_k).exp()
            / (t_k * t_k * t_k.sqrt());
        let k100 = phonon + elec;
        if self.bu_zero {
            return Ok(k100 * self.f_por * 1.0 * 1.0 * 1.0);
        }
        let omega = self.fd_base + lucuta_fd_c2_f64() * (t_k / self.b_at_pct).sqrt();
        let f_d = if !omega.is_finite() {
            1.0
        } else if omega > 1.0e8 {
            1.0 - lucuta_fd_asympt_f64() / (omega * omega)
        } else {
            omega * (1.0 / omega).atan()
        };
        let sig_pfp =
            1.0 / (1.0 + (-(t_k - lucuta_pfp_t0_f64()) / lucuta_pfp_dt_f64()).exp());
        let f_pfp = 1.0 + self.pfp_coeff * sig_pfp;
        let sig_fr =
            1.0 / (1.0 + ((t_k - lucuta_fr_t0_f64()) / lucuta_fr_dt_f64()).exp());
        let f_r = 1.0 - lucuta_fr_amp_f64() * sig_fr;
        Ok(k100 * self.f_por * f_d * f_pfp * f_r)
    }
}

/// Piecewise degree-9 Chebyshev lookup table for `k_mox(T)` on `[298.15, 3100.0] K` across 64
/// uniform intervals (`5 KiB`, max sampled relative error `~6.9e-15`, `toward-m10.md` §3.5).
/// Opt-in behind a flag (`ATOME_MOX_K_CHEBYSHEV=1`); exact [`mox_k_f64`] stays the regression oracle.
#[cfg(not(creusot))]
#[derive(Clone, Debug)]
pub struct MoxKChebyshevTable {
    coeffs: [[f64; 10]; 64],
}

#[cfg(not(creusot))]
impl MoxKChebyshevTable {
    // constants
    /// Lower temperature bound `[K]` of the tabulated `MOX` conductivity domain.
    const T_MIN: f64 = 298.15;
    /// Upper temperature bound `[K]` of the tabulated `MOX` conductivity domain.
    const T_MAX: f64 = 3100.0;
    /// Number of uniform temperature sub-intervals partitioning `[T_MIN, T_MAX]`.
    const N_INT: usize = 64;
    /// Number of Chebyshev coefficients per interval (`degree + 1`, degree `9`).
    const DEG_P1: usize = 10;

    // constructors
    /// Builds the 64-interval degree-9 Chebyshev table for one `(x_stoich, p_porosity, bu_gwd_thm)`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if any MOX state parameter is out of range.
    pub fn try_new(
        x_stoich: f64,
        p_porosity: f64,
        bu_gwd_thm: f64,
    ) -> Result<Self, SolverErr> {
        let pin = MoxKPin::try_new(x_stoich, p_porosity, bu_gwd_thm)?;
        let mut coeffs = [[0.0_f64; Self::DEG_P1]; Self::N_INT];
        let dt = (Self::T_MAX - Self::T_MIN) / 64.0;
        let pi = core::f64::consts::PI;
        let mut nodes = [0.0_f64; Self::DEG_P1];
        for (j, slot) in nodes.iter_mut().enumerate() {
            let jf = f64::from(u32::try_from(j).unwrap_or(0));
            *slot = (pi * (jf + 0.5) / 10.0).cos();
        }
        for (seg, seg_c) in coeffs.iter_mut().enumerate() {
            let sf = f64::from(u32::try_from(seg).unwrap_or(0));
            let a = Self::T_MIN + sf * dt;
            let b = if seg + 1 == Self::N_INT {
                Self::T_MAX
            } else {
                a + dt
            };
            let mid = f64::midpoint(a, b);
            let half = 0.5 * (b - a);
            let mut fvals = [0.0_f64; Self::DEG_P1];
            for j in 0..Self::DEG_P1 {
                let t = (mid + half * nodes[j]).clamp(Self::T_MIN, Self::T_MAX);
                fvals[j] = pin.eval(t)?;
            }
            for (k, ck) in seg_c.iter_mut().enumerate() {
                let kf = f64::from(u32::try_from(k).unwrap_or(0));
                let mut sum = 0.0_f64;
                for (j, &fv) in fvals.iter().enumerate() {
                    let jf = f64::from(u32::try_from(j).unwrap_or(0));
                    sum += fv * (pi * kf * (jf + 0.5) / 10.0).cos();
                }
                *ck = if k == 0 { 0.1 * sum } else { 0.2 * sum };
            }
        }
        Ok(Self { coeffs })
    }

    // functions
    /// Evaluates the degree-9 Chebyshev approximation via Clenshaw recurrence (no transcendentals).
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `t_k` is outside `[298.15, 3100.0] K`.
    #[inline]
    pub fn eval(&self, t_k: f64) -> Result<f64, SolverErr> {
        if !t_k.is_finite() || !(Self::T_MIN..=Self::T_MAX).contains(&t_k) {
            return Err(SolverErr::InvalidInput(
                "MOX Chebyshev T outside [298.15, 3100] K".to_string(),
            ));
        }
        let dt = (Self::T_MAX - Self::T_MIN) / 64.0;
        let scaled = ((t_k - Self::T_MIN) / dt).floor();
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "t_k is range-checked to [T_MIN, T_MAX], so scaled lies in [0, 64]"
        )]
        let seg = (scaled as usize).min(Self::N_INT - 1);
        let sf = f64::from(u32::try_from(seg).unwrap_or(0));
        let a = Self::T_MIN + sf * dt;
        let b = if seg + 1 == Self::N_INT {
            Self::T_MAX
        } else {
            a + dt
        };
        let u = (2.0 * t_k - (a + b)) / (b - a);
        let two_u = 2.0 * u;
        let c = &self.coeffs[seg];
        let mut b1 = 0.0_f64;
        let mut b2 = 0.0_f64;
        for &ck in c[1..].iter().rev() {
            let b0 = two_u * b1 - b2 + ck;
            b2 = b1;
            b1 = b0;
        }
        Ok(u * b1 - b2 + c[0])
    }
}

// - functions section                                                                - //

/// Evaluates solid UO2 molar heat capacity `Cp(T)` [J/(mol*K)] (`IAEA-TECDOC-1496`, Eq. 5.8).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `t_k` is outside `[298.15, 3120] K`.
#[cfg(not(creusot))]
pub fn uo2_molar_cp_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || t_k < 298.15 || t_k > 3120.0 {
        return Err(SolverErr::InvalidInput(
            "UO2 Cp temperature outside [298.15, 3120] K".to_string(),
        ));
    }
    let t = t_k / uo2_cp_t_scale_f64();
    let poly = (((uo2_cp_c4_f64() * t + uo2_cp_c3_f64()) * t + uo2_cp_c2_f64()) * t
        + uo2_cp_c1_f64())
        * t
        + uo2_cp_c0_f64();
    Ok(poly + uo2_cp_cm2_f64() / (t * t))
}

/// Evaluates solid `PuO2` specific heat `cp(T)` [J/(kg*K)] (`ORNL/TM-2000/351` Eq. 4.2, Eq. 5.9).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `t_k` is outside `[298.15, 2701] K`.
#[cfg(not(creusot))]
pub fn puo2_cp_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || t_k < 298.15 || t_k > 2701.0 {
        return Err(SolverErr::InvalidInput(
            "PuO2 cp temperature outside [298.15, 2701] K".to_string(),
        ));
    }
    let u = puo2_cp_theta_f64() / t_k;
    let exp_u = u.exp();
    let expm1_u = u.exp_m1();
    let einstein = puo2_cp_c1_f64() * (u * u) * exp_u / (expm1_u * expm1_u);
    Ok(einstein + 2.0 * puo2_cp_c2_f64() * t_k)
}

/// Evaluates Neumann-Kopp MOX specific heat `cp_MOX(T, y)` [J/(kg*K)] (`ATOME-SPEC-01` Eq. 5.7).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `y_pu` is outside `[0, 1]` or temperature exceeds phase range.
#[cfg(not(creusot))]
pub fn mox_cp_f64(t_k: f64, y_pu: f64) -> Result<f64, SolverErr> {
    if !y_pu.is_finite() || y_pu < 0.0 || y_pu > 1.0 {
        return Err(SolverErr::InvalidInput(
            "MOX PuO2 mole fraction y outside [0, 1]".to_string(),
        ));
    }
    let cp_uo2_mol = uo2_molar_cp_f64(t_k)?;
    if y_pu == 0.0 {
        return Ok(cp_uo2_mol / uo2_molar_mass_f64());
    }
    let cp_puo2_mol = puo2_molar_mass_f64() * puo2_cp_f64(t_k)?;
    let m_mox = (1.0 - y_pu) * uo2_molar_mass_f64() + y_pu * puo2_molar_mass_f64();
    Ok(((1.0 - y_pu) * cp_uo2_mol + y_pu * cp_puo2_mol) / m_mox)
}

/// Evaluates MOX solidus temperature `T_solidus(y, Bu)` `[K]` (`ATOME-SPEC-01` Eq. 5.9).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if Plutonium fraction `y` is outside `[0, 0.30]` or `bu_gwd_thm` is outside `[0, 80]`.
#[cfg(not(creusot))]
pub fn mox_solidus_f64(y: f64, bu_gwd_thm: f64) -> Result<f64, SolverErr> {
    if !y.is_finite()
        || y < 0.0
        || y > 0.30
        || !bu_gwd_thm.is_finite()
        || bu_gwd_thm < 0.0
        || bu_gwd_thm > 80.0
    {
        return Err(SolverErr::InvalidInput(
            "MOX solidus (y, Bu) outside [0,0.30]x[0,80]".to_string(),
        ));
    }
    Ok(((sol_c3_f64() * y + sol_c2_f64()) * y + sol_c1_f64()) * y
        + sol_c0_f64()
        + sol_bu_f64() * bu_gwd_thm)
}

/// Evaluates Fink-Leibowitz liquid sodium density `rho_Na(T)` [kg/m^3] (`ANL/RE-95/2`, Eq. 5.25).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `t_k` is outside `[371, 2503.7] K`.
#[cfg(not(creusot))]
pub fn na_rho_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || t_k < 371.0 || t_k > na_tc_f64() {
        return Err(SolverErr::InvalidInput(
            "Na rho temperature outside [371, 2503.7] K".to_string(),
        ));
    }
    let tau = (1.0 - t_k / na_tc_f64()).max(0.0);
    Ok(na_rho_c0_f64() + na_rho_c1_f64() * tau + na_rho_c2_f64() * tau.sqrt())
}

/// Evaluates Fink-Leibowitz liquid sodium isobaric heat capacity `c_p,Na(T)` `[J/(kg*K)]`
/// for a caller that has already proven `t_k` is finite and lies in `[371, 1644] K`
/// (`toward-m10.md` §3.2 D, bit-exact with [`na_cp_f64`]).
#[cfg(not(creusot))]
#[inline]
#[must_use]
pub fn na_cp_in_domain_f64(t_k: f64) -> f64 {
    debug_assert!(t_k.is_finite() && (371.0..=1644.0).contains(&t_k));
    na_cp_c2_f64()
        + t_k * (na_cp_c3_f64() + na_cp_c4_f64() * t_k)
        + na_cp_c0_f64() / (t_k * t_k)
}

/// Evaluates Fink-Leibowitz liquid sodium isobaric heat capacity `c_p,Na(T)` `[J/(kg*K)]` (`ANL/RE-95/2`).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if temperature `t_k` is outside `[371, 1644] K`.
#[cfg(not(creusot))]
pub fn na_cp_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || t_k < 371.0 || t_k > 1644.0 {
        return Err(SolverErr::InvalidInput(
            "Na cp temperature outside [371, 1644] K".to_string(),
        ));
    }
    Ok(na_cp_in_domain_f64(t_k))
}

/// Evaluates Fink-Leibowitz liquid sodium thermal conductivity `k_Na(T)` `[W/(m*K)]` (`ANL/RE-95/2`).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if temperature `t_k` is outside `[371, 1500] K`.
#[cfg(not(creusot))]
pub fn na_k_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || t_k < 371.0 || t_k > 1500.0 {
        return Err(SolverErr::InvalidInput(
            "Na k temperature outside [371, 1500] K".to_string(),
        ));
    }
    Ok(
        ((na_k_c3_f64() * t_k + na_k_c2_f64()) * t_k + na_k_c1_f64()) * t_k
            + na_k_c0_f64(),
    )
}

/// Evaluates Fink-Leibowitz liquid sodium dynamic viscosity `mu_Na(T)` `[Pa*s]` (`ANL/RE-95/2`, Eq. 5.28).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `t_k` is outside `[371, 2500] K`.
#[cfg(not(creusot))]
pub fn na_mu_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || t_k < 371.0 || t_k > 2500.0 {
        return Err(SolverErr::InvalidInput(
            "Na mu temperature outside [371, 2500] K".to_string(),
        ));
    }
    Ok((na_mu_c0_f64() + na_mu_c1_f64() * t_k.ln() + na_mu_c2_f64() / t_k).exp())
}

/// Evaluates Fink-Leibowitz sodium vapor pressure `P_sat(T)` `[MPa]` (`ANL/RE-95/2`, Eq. 5.29).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `t_k` is outside `[371, 2503.7] K`.
#[cfg(not(creusot))]
pub fn na_psat_mpa_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || t_k < 371.0 || t_k > na_tc_f64() {
        return Err(SolverErr::InvalidInput(
            "Na P_sat temperature outside [371, 2503.7] K".to_string(),
        ));
    }
    Ok((na_psat_c0_f64() + na_psat_c1_f64() / t_k + na_psat_c2_f64() * t_k.ln()).exp())
}

/// Evaluates Schad-Modified pitch-to-diameter base polynomial in `p/D` (`ATOME-SPEC-01` Eq. 5.18).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `p_over_d` is outside `[1.1, 1.5]`.
#[cfg(not(creusot))]
pub fn schad_pitch_poly_f64(p_over_d: f64) -> Result<f64, SolverErr> {
    if !p_over_d.is_finite() || p_over_d < 1.1 || p_over_d > 1.5 {
        return Err(SolverErr::InvalidInput(
            "Schad-Modified p/D outside [1.1, 1.5]".to_string(),
        ));
    }
    Ok((schad_c2_f64() * p_over_d + schad_c1_f64()) * p_over_d + schad_c0_f64())
}

/// Evaluates Cheng-Todreas laminar bundle polynomial in `p/D` (`ATOME-SPEC-01` Eq. 5.21).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `p_over_d` is outside `[1.067, 1.35]`.
#[cfg(not(creusot))]
pub fn ct_laminar_poly_f64(p_over_d: f64) -> Result<f64, SolverErr> {
    if !p_over_d.is_finite() || p_over_d < 1.067 || p_over_d > 1.35 {
        return Err(SolverErr::InvalidInput(
            "Cheng-Todreas p/D outside [1.067, 1.35]".to_string(),
        ));
    }
    Ok((ct_l2_f64() * p_over_d + ct_l1_f64()) * p_over_d + ct_l0_f64())
}

/// Evaluates Cheng-Todreas regime boundaries `(Re_bL, Re_bT)` (`ATOME-SPEC-01` Eq. 5.20).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `p_over_d` is outside `[1.067, 1.35]`.
#[cfg(not(creusot))]
pub fn ct_regime_bounds_f64(p_over_d: f64) -> Result<(f64, f64), SolverErr> {
    if !p_over_d.is_finite() || p_over_d < 1.067 || p_over_d > 1.35 {
        return Err(SolverErr::InvalidInput(
            "Cheng-Todreas p/D outside [1.067, 1.35]".to_string(),
        ));
    }
    let dp = p_over_d - 1.0;
    let re_bl = ct_reb_l_coeff_f64() * 10.0_f64.powf(ct_slope_l_f64() * dp);
    let re_bt = ct_reb_t_coeff_f64() * 10.0_f64.powf(ct_slope_t_f64() * dp);
    Ok((re_bl, re_bt))
}

/// Evaluates Cheng-Todreas geometry friction coefficients `(C_fL, C_fT)` (`ATOME-SPEC-01` Eq. 5.21).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `p_over_d` is outside `[1.067, 1.35]` or `hw_over_d` is outside `[4, 52]`.
#[cfg(not(creusot))]
pub fn ct_coeffs_f64(p_over_d: f64, hw_over_d: f64) -> Result<(f64, f64), SolverErr> {
    let lam_poly = ct_laminar_poly_f64(p_over_d)?;
    if !hw_over_d.is_finite() || hw_over_d < 4.0 || hw_over_d > 52.0 {
        return Err(SolverErr::InvalidInput(
            "Cheng-Todreas H_w/D outside [4, 52]".to_string(),
        ));
    }
    let c_fl = lam_poly * hw_over_d.powf(ct_hl_exp0_f64() + ct_hl_exp1_f64() * p_over_d);
    let log_hw = hw_over_d.log10();
    let turb_poly = (ct_t_p2_f64() * log_hw + ct_t_p1_f64()) * log_hw + ct_t_p0_f64();
    let c_ft = turb_poly
        * p_over_d.powf(ct_t_pd_exp_f64())
        * hw_over_d.powf(ct_ht_exp0_f64() + ct_ht_exp1_f64() * p_over_d);
    Ok((c_fl, c_ft))
}

/// Evaluates Cheng-Todreas (1986) wire-wrapped bundle friction factor `f_b` (`ATOME-SPEC-01` Eq. 5.19).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `re_b <= 0` or geometry ratios are out of range, or
/// `SolverErr::NonConverged` if the resulting friction factor is non-finite.
#[cfg(not(creusot))]
pub fn ct_friction_factor_f64(
    re_b: f64,
    p_over_d: f64,
    hw_over_d: f64,
) -> Result<f64, SolverErr> {
    if !re_b.is_finite() || re_b <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "Cheng-Todreas Re_b must be finite and > 0".to_string(),
        ));
    }
    let (re_bl, re_bt) = ct_regime_bounds_f64(p_over_d)?;
    let (c_fl, c_ft) = ct_coeffs_f64(p_over_d, hw_over_d)?;
    let fb = if re_b <= re_bl {
        c_fl / re_b
    } else if re_b >= re_bt {
        c_ft / re_b.powf(ct_turb_re_exp_f64())
    } else {
        let psi_b = (re_b / re_bl).ln() / (re_bt / re_bl).ln();
        let f_lam = c_fl / re_b;
        let f_turb = c_ft / re_b.powf(ct_turb_re_exp_f64());
        f_lam * (1.0 - psi_b).cbrt() + f_turb * psi_b.cbrt()
    };
    if !fb.is_finite() {
        return Err(SolverErr::NonConverged(
            "Cheng-Todreas friction factor non-finite".to_string(),
        ));
    }
    Ok(fb)
}

/// Evaluates Schad-Modified (Kazimi & Carelli, 1976) Nusselt number (`ATOME-SPEC-01` Eq. 5.22).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `p_over_d` is outside `[1.1, 1.5]` or `pe` is outside `[0, 1000]`.
#[cfg(not(creusot))]
pub fn schad_nusselt_f64(p_over_d: f64, pe: f64) -> Result<f64, SolverErr> {
    let poly = schad_pitch_poly_f64(p_over_d)?;
    if !pe.is_finite() || pe < 0.0 || pe > 1000.0 {
        return Err(SolverErr::InvalidInput(
            "Schad-Modified Pe outside [0, 1000]".to_string(),
        ));
    }
    if pe < schad_pe_split_f64() {
        Ok(schad_low_pe_f64() * poly)
    } else {
        Ok(poly * pe.powf(schad_pe_exp_f64()))
    }
}

/// Evaluates Mikityuk (2009) triangular/square bundle Nusselt number (`ATOME-SPEC-01` Eq. 5.23).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `(p_over_d, pe)` lies outside `[1.1, 1.95] x [30, 5000]`.
#[cfg(not(creusot))]
pub fn mikityuk_nusselt_f64(p_over_d: f64, pe: f64) -> Result<f64, SolverErr> {
    if !p_over_d.is_finite()
        || p_over_d < 1.1
        || p_over_d > 1.95
        || !pe.is_finite()
        || pe < 30.0
        || pe > 5000.0
    {
        return Err(SolverErr::InvalidInput(
            "Mikityuk (p/D, Pe) outside [1.1,1.95]x[30,5000]".to_string(),
        ));
    }
    let pitch_fac = -(-mik_exp_coeff_f64() * (p_over_d - 1.0)).exp_m1();
    Ok(mik_coeff_f64() * pitch_fac * (pe.powf(mik_pe_exp_f64()) + mik_pe_offset_f64()))
}

/// Evaluates Ushakov / Subbotin (1977) bundle Nusselt number (`ATOME-SPEC-01` Eq. 5.24).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `(p_over_d, pe)` lies outside `[1.2, 2.0] x [1, 4000]`.
#[cfg(not(creusot))]
pub fn ushakov_nusselt_f64(p_over_d: f64, pe: f64) -> Result<f64, SolverErr> {
    if !p_over_d.is_finite()
        || p_over_d < 1.2
        || p_over_d > 2.0
        || !pe.is_finite()
        || pe < 1.0
        || pe > 4000.0
    {
        return Err(SolverErr::InvalidInput(
            "Ushakov (p/D, Pe) outside [1.2,2.0]x[1,4000]".to_string(),
        ));
    }
    let base = ush_c1_f64() * p_over_d - ush_c2_f64() * p_over_d.powi(-13);
    let coeff = ush_c3_num_f64() / (ush_c3_den_f64() * p_over_d * p_over_d);
    let exp = ush_pe_e0_f64() + ush_pe_e1_f64() * p_over_d;
    Ok(base + coeff * pe.powf(exp))
}

/// Evaluates Lyon-Martinelli (1951) circular-tube liquid-metal Nusselt number (`ATOME-SPEC-01` Eq. 5.25).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `pe` lies outside `[100, 10_000]`.
#[cfg(not(creusot))]
pub fn lyon_martinelli_nusselt_f64(pe: f64) -> Result<f64, SolverErr> {
    if !pe.is_finite() || pe < 100.0 || pe > 10_000.0 {
        return Err(SolverErr::InvalidInput(
            "Lyon-Martinelli Pe outside [100, 10000]".to_string(),
        ));
    }
    Ok(lyon_c0_f64() + lyon_c1_f64() * pe.powf(lyon_pe_exp_f64()))
}

/// Evaluates Type 316Ti stainless steel cladding conductivity `k_clad(T)` `[W/(m*K)]`
/// (Kim, ANL-75-55, `C40`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` lies outside `[298.15, 2500] K`.
#[cfg(not(creusot))]
pub fn clad_316ti_k_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || !(298.15..=2500.0).contains(&t_k) {
        return Err(SolverErr::InvalidInput(
            "316Ti clad temperature outside [298.15, 2500] K".to_string(),
        ));
    }
    Ok(clad_316ti_k0_f64() + clad_316ti_k1_f64() * t_k)
}

/// Evaluates Type 316Ti stainless steel cladding specific heat `cp_clad(T)` `[J/(kg*K)]`
/// (Kim, ANL-75-55, `C40`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` lies outside `[298.15, 2500] K`.
#[cfg(not(creusot))]
pub fn clad_316ti_cp_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || !(298.15..=2500.0).contains(&t_k) {
        return Err(SolverErr::InvalidInput(
            "316Ti clad temperature outside [298.15, 2500] K".to_string(),
        ));
    }
    Ok(clad_316ti_cp0_f64() + clad_316ti_cp1_f64() * t_k)
}

/// Evaluates Ross-Stoute harmonic-mean solid conductivity `2 * k_f * k_c / (k_f + k_c)` (`C40`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if either conductivity is non-finite or `<= 0`.
#[cfg(not(creusot))]
pub fn ross_stoute_harmonic_k_f64(k_fuel: f64, k_clad: f64) -> Result<f64, SolverErr> {
    if !k_fuel.is_finite() || k_fuel <= 0.0 || !k_clad.is_finite() || k_clad <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "Ross-Stoute conductivities must be finite and > 0".to_string(),
        ));
    }
    let km = 2.0 * k_fuel * k_clad / (k_fuel + k_clad);
    if !km.is_finite() || km <= 0.0 {
        return Err(SolverErr::NonConverged(
            "Ross-Stoute harmonic conductivity overflowed".to_string(),
        ));
    }
    Ok(km)
}

/// Evaluates Ross-Stoute cancellation-free radiative gap conductance `h_r` `[W/(m^2*K)]` (`C40`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on invalid temperatures, radii, or emissivities.
#[cfg(not(creusot))]
pub fn ross_stoute_radiation_f64(
    t_fo_k: f64,
    t_ci_k: f64,
    r_fo_m: f64,
    r_ci_m: f64,
    eps_fuel: f64,
    eps_clad: f64,
) -> Result<f64, SolverErr> {
    const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
    if !t_fo_k.is_finite()
        || t_fo_k <= 0.0
        || !t_ci_k.is_finite()
        || t_ci_k <= 0.0
        || !r_fo_m.is_finite()
        || r_fo_m <= 0.0
        || !r_ci_m.is_finite()
        || r_ci_m < r_fo_m
        || !eps_fuel.is_finite()
        || eps_fuel <= 0.0
        || eps_fuel > 1.0
        || !eps_clad.is_finite()
        || eps_clad <= 0.0
        || eps_clad > 1.0
    {
        return Err(SolverErr::InvalidInput(
            "invalid Ross-Stoute radiative gap inputs".to_string(),
        ));
    }
    let view_denom = 1.0 / eps_fuel + (r_fo_m / r_ci_m) * (1.0 / eps_clad - 1.0);
    let h_r = STEFAN_BOLTZMANN * (t_fo_k * t_fo_k + t_ci_k * t_ci_k) * (t_fo_k + t_ci_k)
        / view_denom;
    if !h_r.is_finite() || h_r <= 0.0 {
        return Err(SolverErr::NonConverged(
            "Ross-Stoute radiative conductance non-finite or <= 0".to_string(),
        ));
    }
    Ok(h_r)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod mox_k_tests {
    use super::*;

    #[test]
    fn mox_k_pin_is_bit_exact_and_chebyshev_table_meets_1e13_gate() {
        for &bu in &[0.0_f64, 40.0_f64] {
            let pin = MoxKPin::try_new(0.02, 0.05, bu).expect("valid MOX pin");
            let cheb =
                MoxKChebyshevTable::try_new(0.02, 0.05, bu).expect("valid MOX cheb");
            let mut max_rel = 0.0_f64;
            for i in 0..=5000 {
                let frac = f64::from(i) / 5000.0;
                let t = 298.15 + frac * (3100.0 - 298.15);
                let exact = mox_k_f64(t, 0.02, 0.05, bu).expect("exact");
                let hoisted = pin.eval(t).expect("hoisted");
                assert_eq!(
                    exact.to_bits(),
                    hoisted.to_bits(),
                    "MoxKPin bit mismatch at T={t}, bu={bu}"
                );
                let approx = cheb.eval(t).expect("cheb");
                let rel = (approx - exact).abs() / exact.abs();
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            assert!(
                max_rel < 1.0e-13,
                "MoxKChebyshevTable max rel err {max_rel:.3e} >= 1e-13 at bu={bu}"
            );
        }
    }
}
