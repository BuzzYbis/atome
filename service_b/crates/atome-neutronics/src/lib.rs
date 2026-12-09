//! Multi-group SP3/P1 neutronics, Bondarenko XS evaluation, eigenvalue, discrete adjoint, and PCQM solvers.

pub mod eigen;
mod envelope;
pub mod krylov;
pub mod sp3;
pub mod xs;

pub use eigen::{
    AssembleProfile, EigenConfig, EigenProfile, EigenSolution, EigenSolverKind,
    FvmNeutronicsSolver, KineticsParams, MultiGroupOperator, NeutronicsOperator,
    compute_kinetics_params, exact_perturbation_rho, normalize_power,
};
pub use envelope::BlockEnvelopeCholesky;
pub use krylov::{
    Block2x2Precond, KrylovProfile, PrecondKind, ScalarPrecond, bicgstab_matrix_free,
    eisenstat_walker_tol, gmres_matrix_free, p1_matvec, solve_p1_pcg_precond,
    solve_p1_pcg_profiled, solve_sp3_pcg_precond, solve_sp3_pcg_profiled, sp3_matvec,
};
pub use sp3::{
    MeshSparsityPattern, TransportMode, WithinGroupOperator, assemble_within_group,
    assemble_within_group_p1, assemble_within_group_p1_with_pattern, assemble_within_group_sp3,
    assemble_within_group_sp3_with_pattern, assemble_within_group_with_pattern,
    build_mesh_bsr_pattern, solve_p1_pcg, solve_sp3_pcg, solve_within_group_pcg,
};
pub use xs::{BondarenkoXsProvider, ShieldedMicroXs, two_group_kinf};

/// Human-readable crate identifier returned by CLI diagnostics.
pub const CRATE_NAME: &str = "atome-neutronics";

/// Smoke link check exercising `atome-mesh` and `atome-kernel` linkage.
#[must_use]
pub fn smoke_link() -> (&'static str, u32) {
    (
        atome_mesh::CRATE_NAME,
        atome_kernel::smoke_checked_add(1, 1),
    )
}
