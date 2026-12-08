//! Unified polyhedral cell-face mesh and thermal expansion (`RZ`, `Hex2D`, `HexZ`).

pub const CRATE_NAME: &str = "atome-mesh";

pub fn smoke_link() -> u32 {
    atome_kernel::smoke_checked_add(1, 0)
}
