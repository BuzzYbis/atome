fn main() {
    let smoke = atome_kernel::smoke_checked_add(1, 2);
    println!(
        "atome-cli ready (smoke={smoke}, crates=[{}, {}, {}, {}])",
        atome_mesh::CRATE_NAME,
        atome_neutronics::CRATE_NAME,
        atome_depletion::CRATE_NAME,
        atome_th::CRATE_NAME,
    );
}
