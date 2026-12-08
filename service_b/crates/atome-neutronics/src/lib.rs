//! Multi-group SP3/P1 neutronics, Bondarenko XS evaluation, eigenvalue, discrete adjoint, and PCQM solvers.

pub mod eigen;
pub mod krylov;
pub mod sp3;
pub mod xs;

pub use eigen::{
    EigenConfig, EigenSolution, EigenSolverKind, FvmNeutronicsSolver, KineticsParams,
    MultiGroupOperator, NeutronicsOperator, compute_kinetics_params, exact_perturbation_rho,
    normalize_power,
};
pub use krylov::{
    Block2x2Precond, PrecondKind, ScalarPrecond, bicgstab_matrix_free, eisenstat_walker_tol,
    gmres_matrix_free, solve_p1_pcg_precond, solve_sp3_pcg_precond,
};
pub use sp3::{
    TransportMode, WithinGroupOperator, assemble_within_group, assemble_within_group_p1,
    assemble_within_group_sp3, build_mesh_bsr_pattern, solve_p1_pcg, solve_sp3_pcg,
    solve_within_group_pcg,
};
pub use xs::{BondarenkoXsProvider, ShieldedMicroXs, two_group_kinf};

pub const CRATE_NAME: &str = "atome-neutronics";

pub fn smoke_link() -> (&'static str, u32) {
    (
        atome_mesh::CRATE_NAME,
        atome_kernel::smoke_checked_add(1, 1),
    )
}
