//! Multi-group SP3/P1 neutronics, eigenvalue, discrete adjoint, and PCQM solvers.

pub const CRATE_NAME: &str = "atome-neutronics";

pub fn smoke_link() -> (&'static str, u32) {
    (atome_mesh::CRATE_NAME, atome_kernel::smoke_checked_add(1, 1))
}
