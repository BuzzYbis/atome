//! Bateman assembly and substepped CRAM-14/16 isotopic depletion engine.

pub const CRATE_NAME: &str = "atome-depletion";

pub fn smoke_link() -> u32 {
    atome_kernel::smoke_checked_add(2, 1)
}
