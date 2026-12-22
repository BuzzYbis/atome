// SPDX-License-Identifier: MIT

//! Space-time neutronics transients: Predictor-Corrector Quasi-Static Method (`PCQM`),
//! 3-stage 5th-order Radau IIA Point Reactor Kinetics (`PRK`), 23-group `ANSI/ANS-5.1` decay heat,
//! and verification `DirectImplicit` `BDF-1`/`BDF-2` fallback (`ATOME-SPEC-02` Ch. 3).

pub mod kinetics;
pub mod solver;
pub mod state;

pub use kinetics::{
    ExpDiffWeights, IrradiationHistory, PrkParams, PrkState,
    advance_decay_heat_precursors, advance_delayed_precursors,
    decay_heat_power_from_precursors, exp_diff_weights, init_decay_heat_precursors,
    init_delayed_precursors, integrate_prk_radau_iia, radau_iia_prk_step,
};
pub use solver::{
    FvmTransientSolver, SpaceTimeLinearBackend, TransientSolver,
    take_transient_phase_secs,
};
pub use state::{
    CrossSectionProvider, FixedThModel, TransientConfig, TransientExpansionConfig,
    TransientState, compute_dynamic_prk_params,
};
