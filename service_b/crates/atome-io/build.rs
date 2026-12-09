//! Build script compiling the C `libhdf5` FFI shim for `atome-io`.

fn main() {
    println!("cargo:rerun-if-changed=c/hdf5_shim.c");
    let mut build = cc::Build::new();
    build.file("c/hdf5_shim.c");

    if let Ok(lib) = pkg_config::Config::new().probe("hdf5") {
        for inc in &lib.include_paths {
            build.include(inc);
        }
    } else if std::path::Path::new("/opt/homebrew/opt/hdf5/include/hdf5.h").exists() {
        build.include("/opt/homebrew/opt/hdf5/include");
        println!("cargo:rustc-link-search=native=/opt/homebrew/opt/hdf5/lib");
        println!("cargo:rustc-link-lib=hdf5");
    } else if std::path::Path::new("/usr/local/opt/hdf5/include/hdf5.h").exists() {
        build.include("/usr/local/opt/hdf5/include");
        println!("cargo:rustc-link-search=native=/usr/local/opt/hdf5/lib");
        println!("cargo:rustc-link-lib=hdf5");
    } else {
        println!("cargo:rustc-link-lib=hdf5");
    }

    build.compile("atome_hdf5_shim");
}
