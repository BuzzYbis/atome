//! Radial fuel pin TDMA, 1D liquid-sodium channel thermal-hydraulics, and Picard AA.

pub const CRATE_NAME: &str = "atome-th";

pub fn smoke_link() -> (&'static str, u32) {
    (atome_mesh::CRATE_NAME, atome_kernel::smoke_checked_add(2, 2))
}
