// SPDX-License-Identifier: MIT

//! Multi-group `SP3`/`P1` neutronics, `DGFEM` `S_N` transport, Bondarenko `XS` evaluation,
//! eigenvalue (`odCMFD`, Wielandt, Krylov-Schur), discrete adjoint, and `PCQM` transient solvers.
//!
//! Public entry points are re-exported at the crate root for `service_b` callers.
//! Internal helpers cover envelope/nested-dissection `2x2` block Cholesky (`envelope`, `ndchol`)
//! and slab-parallel coarse `ILU(0)` `BiCGSTAB` (`coarse_krylov`).

pub mod atg;
pub mod cmfd;
mod coarse_krylov;
pub mod eigen;
mod envelope;
pub mod error;
pub mod krylov;
mod ndchol;
pub mod nem;
pub mod sn;
pub mod sp3;
pub mod sph;
pub mod transient;
pub mod wielandt_iter;
pub mod xs;

pub use error::{NeutronicsError, Result as NeutronicsResult};

pub use atg::{
    ANTI_BLOAT_RATIO_CAP, AtgCompressedTrajectory, AtgDyadicCertifier, AtgLayoutDecision,
    AtgLayoutOptimizer, AtgTrajectoryManifest, BipartitionRank, OZAKI_GUARD_BITS_MIN,
    OZAKI_MAX_SLICES, OZAKI_SCALE_F64, OZAKI_SLICE_BITS, PackedOzakiMatrix,
    SnAtgCompressionRow, SnAtgManifest, SnCompressedAngularFlux, ThinSvd, TtTensor,
    TwoErrorBudget, analyze_sn_angular_flux_atg, bipartition_eps_rank,
    compress_flux_trajectory_atg, compress_sn_angular_flux_atg, dp4a_packed_ref,
    ozaki_gemm_packed_cpu_ref, quantize_dyadic,
};
pub use cmfd::coarse_iter::{
    COARSE_REDUCE_BLOCK, COARSE_REDUCE_MAX_BLOCKS, CoarseEigenSolver, CoarseLinAlg,
    CoarseOutcome, CoarseRequest, CoarseSlot, CoarseSystem, HostCoarseEigen,
    HostCoarseLinAlg, blocked_dot3, coarse_eigen_iterate, coarse_reduce_grid,
    validate_coarse_system,
};
pub use cmfd::resident::{
    BatchMember, BatchedResidentBackend, BatchedStageTimings, CoarseRestriction,
    HostBatchedBackend, HostResidentBackend, HostRestrict, HostRestrictScratch,
    HostStreamingBackend, InnerCfg, ResidentCmfdBackend, ResidentTables,
    StreamingBatchedBackend, resident_cmfd_unsupported, solve_adjoint_cmfd_resident,
    solve_adjoint_cmfd_resident_partitioned, solve_eigenvalue_cmfd_resident,
    solve_eigenvalue_cmfd_resident_batched,
    solve_eigenvalue_cmfd_resident_batched_shared_base,
    solve_eigenvalue_cmfd_resident_batched_streaming,
    solve_eigenvalue_cmfd_resident_batched_streaming_pipelined,
    solve_eigenvalue_cmfd_resident_partitioned,
};
pub use cmfd::{
    CmfdConfig, CmfdEigenSolution, CmfdGroupMode, CoarseCmfdOperator, CoarseGroupMap,
    CpuFineGroupSweeper, FineGroupSweeper, SpatialPartition, condense_cmfd_operator,
    condense_cmfd_operator_with_mode, condense_coarse_flux, solve_adjoint_cmfd,
    solve_adjoint_cmfd_partitioned, solve_adjoint_cmfd_partitioned_with_sweeper,
    solve_adjoint_cmfd_with_sweeper, solve_eigenvalue_cmfd,
    solve_eigenvalue_cmfd_partitioned, solve_eigenvalue_cmfd_partitioned_with_sweeper,
    solve_eigenvalue_cmfd_with_sweeper,
};
pub use eigen::{
    AssembleProfile, EigenConfig, EigenProfile, EigenSolution, EigenSolverKind,
    FlatScatterView, FvmNeutronicsSolver, KineticsParams, MultiGroupOperator,
    NeutronicsOperator, SpaceTimeCmfd, SpaceTimeLinearCache, StateScatter,
    StateScatterView, TimeShiftedMPrecond, compute_kinetics_params,
    exact_perturbation_rho, normalize_power,
};
pub use envelope::BlockEnvelopeCholesky;
pub use krylov::{
    Block2x2Precond, CompactSp3View, KrylovProfile, PrecondKind, ScalarPrecond,
    bicgstab_matrix_free, eisenstat_walker_tol, gmres_matrix_free, p1_matvec,
    solve_p1_pcg_precond, solve_p1_pcg_profiled, solve_sp3_pcg_precond,
    solve_sp3_pcg_profiled, sp3_matvec,
};
pub use ndchol::BlockNdCholesky;
pub use nem::{
    NemMeshSetup, NemNode1d, NemWarmState, NodalEigenSolution, NodalKrylovSolver,
    NodalOperator, Sp3EigenModes, TransverseLeakageOrder, TrigonalNemConfig,
    TrigonalNemSolver, TwoNodeSp3Current, blend_partial_rod_macro_xs,
    compute_nodal_kinetics_params, solve_boundary_sp3_current,
    solve_two_node_sp3_current, sp3_1d_eigen_modes,
};
pub use sn::{
    DiscreteAngle, SnAnisoScatter, SnConfig, SnEigenSolution, SnPrismSolver,
    SnQuadrature, SnScatterOrder, build_quadrature, eval_real_sh,
};
pub use sp3::{
    CompactSp3CellSubset, MeshSparsityPattern, TransportMode, WithinGroupOperator,
    assemble_compact_sp3_cell_subset, assemble_within_group, assemble_within_group_p1,
    assemble_within_group_p1_with_pattern, assemble_within_group_sp3,
    assemble_within_group_sp3_with_pattern, assemble_within_group_with_pattern,
    build_mesh_bsr_pattern, collect_incident_faces, solve_p1_pcg, solve_sp3_pcg,
    solve_within_group_pcg,
};
pub use sph::{
    MeshSphConfig, MeshSphResult, apply_region_sph_to_macro_xs, calibrate_tri1_mesh_sph,
    coarsen_macro_xs_tri_k_to_tri1,
};
pub use transient::{
    CrossSectionProvider, ExpDiffWeights, FixedThModel, FvmTransientSolver,
    IrradiationHistory, PrkParams, PrkState, SpaceTimeLinearBackend, TransientConfig,
    TransientExpansionConfig, TransientSolver, TransientState,
    advance_decay_heat_precursors, advance_delayed_precursors,
    compute_dynamic_prk_params, decay_heat_power_from_precursors, exp_diff_weights,
    init_decay_heat_precursors, init_delayed_precursors, integrate_prk_radau_iia,
    radau_iia_prk_step, take_transient_phase_secs,
};
pub use wielandt_iter::{
    HostWielandtLinAlg, WielandtLinAlg, WielandtSlot, WielandtStats, wielandt_solve,
};
pub use xs::{BondarenkoXsProvider, ShieldedMicroXs, two_group_kinf};

// - constants section                                                                - //

/// Human-readable crate identifier returned by CLI diagnostics.
pub const CRATE_NAME: &str = "atome-neutronics";

// - functions section                                                                - //

/// Smoke link check exercising `atome-mesh` and `atome-kernel` linkage.
#[must_use]
pub fn smoke_link() -> (&'static str, u32) {
    (
        atome_mesh::CRATE_NAME,
        atome_kernel::smoke_checked_add(1, 1),
    )
}
