//! GPU tests of the device-resident CMFD path (`--features cuda`).
//!
//! - Every coarse-solver primitive, and whole coarse eigensolves, against the bit-exact host
//!   mirror `HostCoarseLinAlg` (the resident module is compiled without FMA contraction).
//! - The resident backend in lockstep with the CPU backend: at every restriction, prolongation,
//!   sweep, delta and residual of a CPU-driven solve the device repeats the operation on the same
//!   state (restriction and the device coarse solve bit for bit, normalized vectors to `1e-13`,
//!   sweeps to their inner tolerance).
//! - End-to-end device solves (device coarse solve on and off) against the CPU CMFD, forward and
//!   adjoint, including a core large enough for grid-stride reductions.
//! - Fault injection: aliased slots, short buffers, wrong argument kinds, block-size violations,
//!   malformed coarse systems, NaN and non-fissile inputs.
//!
//! Without a CUDA driver each test prints a skip line and passes, unless `ATOME_REQUIRE_GPU=1`
//! (`make cuda-test-gpu`), where a skip fails the test.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stderr,
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "GPU test assertions unwrap fixtures, compare exact bits and log the checks made"
)]

use std::sync::Arc;

use atome_data::{CsrMatrixF64, EigenTol, MacroXsField, SolverErr};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{
    BoundaryCond, Hex2dMesh, HexSubdivision, HexZMesh, hex_ring_coords, hex_sector120_coords,
};
use atome_neutronics::{
    CmfdConfig, CoarseLinAlg, CoarseOutcome, CoarseRequest, CoarseRestriction, CoarseSlot,
    CoarseSystem, EigenConfig, EigenSolverKind, FvmNeutronicsSolver, HostCoarseLinAlg,
    HostResidentBackend, HostRestrict, MultiGroupOperator, NeutronicsOperator, PrecondKind,
    ResidentCmfdBackend, ResidentTables, TransportMode, coarse_eigen_iterate, solve_adjoint_cmfd,
    solve_adjoint_cmfd_resident, solve_eigenvalue_cmfd, solve_eigenvalue_cmfd_resident,
};
use cudarc::driver::CudaStream;

use crate::context::{CudaRuntime, cuda_libraries_present};
use crate::kernels::GpuKernelLibrary;
use crate::launch::CheckedLaunch;
use crate::sp3_gpu::coarse::{DeviceCoarseBuffers, DeviceCoarseLinAlg};
use crate::{GpuResidentCmfd, GpuSp3SessionCache, GpuSp3Solver, PtxDiskCache, ResidentGpuStats};

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

struct Gpu {
    rt: CudaRuntime,
    lib: GpuKernelLibrary,
}

impl Gpu {
    fn stream(&self) -> Arc<CudaStream> {
        self.rt.context().default_stream()
    }
}

/// The CUDA device of the tests, or `None` (skip) without a driver unless `ATOME_REQUIRE_GPU=1`.
fn gpu(test: &str) -> Option<Gpu> {
    let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
    let skip = |why: &str| -> Option<Gpu> {
        assert!(
            !require,
            "{test}: GPU required (ATOME_REQUIRE_GPU=1) but {why}"
        );
        eprintln!("[gpu-test] {test}: skipped ({why})");
        None
    };
    if !cuda_libraries_present() {
        return skip("no CUDA driver or NVRTC library");
    }
    let rt = match CudaRuntime::try_init(0) {
        Ok(rt) => rt,
        Err(e) => return skip(&format!("no usable device: {e:?}")),
    };
    // The PTX cache of `scripts/gpu_bench` when set (keys include source and options), else a
    // per-process temporary directory.
    let dir = std::env::var_os("ATOME_PTX_CACHE_DIR").map_or_else(
        || std::env::temp_dir().join(format!("atome_gpu_tests_{}", std::process::id())),
        std::path::PathBuf::from,
    );
    let cache = PtxDiskCache::new(&dir);
    let lib = GpuKernelLibrary::compile_and_load(&rt, &cache)
        .expect("the kernel library must compile and load on a CUDA device");
    Some(Gpu { rt, lib })
}

/// Deterministic pseudo-random numbers in `[0, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(self.0 >> 40).unwrap()) / 16_777_216.0
    }
}

/// Owned coarse system (the borrowed [`CoarseSystem`] view is built on demand).
#[derive(Clone, Debug)]
struct OwnedSystem {
    n: usize,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    values: Vec<f64>,
    diag: Vec<f64>,
    diag_f: Vec<f64>,
    phi_init: Vec<f64>,
}

impl OwnedSystem {
    fn view(&self) -> CoarseSystem<'_> {
        CoarseSystem {
            n: self.n,
            indptr: &self.indptr,
            indices: &self.indices,
            values: &self.values,
            diag: &self.diag,
            diag_f: &self.diag_f,
            phi_init: &self.phi_init,
        }
    }

    fn from_view(sys: &CoarseSystem<'_>) -> Self {
        Self {
            n: sys.n,
            indptr: sys.indptr.to_vec(),
            indices: sys.indices.to_vec(),
            values: sys.values.to_vec(),
            diag: sys.diag.to_vec(),
            diag_f: sys.diag_f.to_vec(),
            phi_init: sys.phi_init.to_vec(),
        }
    }
}

/// Row-dominant non-symmetric M-matrix on `n` nodes with a 2D-like 5-point pattern, a diagonal
/// fission operator with non-fissile nodes, and a positive start.
fn synthetic_system(n: usize, seed: u64) -> OwnedSystem {
    let mut rng = Lcg(seed);
    let mut m = 1_usize;
    while m * m < n {
        m += 1;
    }
    let (mut indptr, mut indices, mut values, mut diag) = (vec![0_u32], vec![], vec![], vec![]);
    for i in 0..n {
        let cols: Vec<usize> = [
            i.checked_sub(m),
            i.checked_sub(1),
            Some(i),
            Some(i + 1),
            Some(i + m),
        ]
        .into_iter()
        .flatten()
        .filter(|&c| c < n)
        .collect();
        let mut off = 0.0_f64;
        let mut diag_slot = 0;
        for &c in &cols {
            indices.push(usize_to_u32(c).unwrap());
            if c == i {
                diag_slot = values.len();
                values.push(0.0);
            } else {
                let v = -(0.5 + rng.next());
                off += v.abs();
                values.push(v);
            }
        }
        let d = off + 0.05 + 0.3 * rng.next();
        values[diag_slot] = d;
        diag.push(d);
        indptr.push(usize_to_u32(values.len()).unwrap());
    }
    let diag_f = (0..n)
        .map(|i| {
            if i % 7 == 3 {
                0.0
            } else {
                0.1 + 0.4 * rng.next()
            }
        })
        .collect();
    let phi_init = (0..n).map(|_| 0.5 + rng.next()).collect();
    OwnedSystem {
        n,
        indptr,
        indices,
        values,
        diag,
        diag_f,
        phi_init,
    }
}

fn assert_bits(what: &str, dev: &[f64], host: &[f64]) {
    assert_eq!(dev.len(), host.len(), "{what}: length");
    for (i, (d, h)) in dev.iter().zip(host).enumerate() {
        assert!(
            d.to_bits() == h.to_bits(),
            "{what}[{i}]: device {d:e} vs host {h:e}"
        );
    }
}

fn rel_diff(a: &[f64], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0e-300);
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

fn flux_rel_l2(a: &[f64], b: &[f64]) -> f64 {
    let na = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    let nb = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| (x / na - y / nb).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Dense `[dst][src]` group-to-group matrix as the CSR `sig_s0` of a cell.
fn dense_to_csr(ng: usize, dense: &[f64]) -> CsrMatrixF64 {
    let (mut indptr, mut indices, mut values) = (vec![0_u32], vec![], vec![]);
    for r in 0..ng {
        for c in 0..ng {
            let v = dense[r * ng + c];
            if v != 0.0 {
                indices.push(usize_to_u32(c).unwrap());
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).unwrap());
    }
    let n = usize_to_u32(ng).unwrap();
    CsrMatrixF64 {
        n_rows: n,
        n_cols: n,
        indptr,
        indices,
        values,
    }
}

/// `ng`-group cross sections: region `0` fissile fuel, `1` blanket (weakly fissile), `2` reflector;
/// downscatter only, or with a small upscatter from the last group into the one above.
fn build_xs(regions: &[usize], ng: usize, upscatter: bool) -> MacroXsField {
    let nc = regions.len();
    let mut xs = MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: 1,
        sig_t: Vec::with_capacity(nc * ng),
        sig_tr: Vec::with_capacity(nc * ng),
        sig_t2: Vec::with_capacity(nc * ng),
        d0: Vec::with_capacity(nc * ng),
        d2: Vec::with_capacity(nc * ng),
        sig_a: Vec::with_capacity(nc * ng),
        nu_sig_f: Vec::with_capacity(nc * ng),
        kappa_prompt_sig_f: Vec::with_capacity(nc * ng),
        kappa_decay_sig_f: Vec::with_capacity(nc * ng),
        chi: Vec::with_capacity(nc * ng),
        chi_p: Vec::with_capacity(nc * ng),
        chi_d: Vec::with_capacity(nc * ng),
        beta_i: Vec::with_capacity(nc),
        inv_vel: Vec::with_capacity(nc * ng),
        sig_s0_cells: Vec::with_capacity(nc),
    };
    let chi_spec: Vec<f64> = {
        let raw: Vec<f64> = (0..ng)
            .map(|g| 0.5_f64.powi(i32::try_from(g).unwrap()))
            .collect();
        let s: f64 = raw.iter().sum();
        raw.iter().map(|v| v / s).collect()
    };
    for &reg in regions {
        let mut dense = vec![0.0_f64; ng * ng];
        for g in 0..ng {
            let gf = usize_to_f64(g);
            let (st, sa, nsf) = match reg {
                0 => (0.18 + 0.03 * gf, 0.008 + 0.005 * gf, 0.014 + 0.004 * gf),
                1 => (0.20 + 0.04 * gf, 0.006 + 0.006 * gf, 0.0025 + 0.0004 * gf),
                _ => (0.17 + 0.035 * gf, 0.002 + 0.001 * gf, 0.0),
            };
            let down = if g + 1 < ng { 0.02 } else { 0.0 };
            let up = if upscatter && g + 1 == ng && ng > 1 {
                0.004
            } else {
                0.0
            };
            dense[g * ng + g] = st - sa - down - up;
            if g + 1 < ng {
                dense[(g + 1) * ng + g] = down;
            }
            if up > 0.0 {
                dense[(g - 1) * ng + g] = up;
            }
            xs.sig_t.push(st);
            xs.sig_tr.push(st);
            xs.sig_t2.push(st);
            xs.d0.push(1.0 / (3.0 * st));
            xs.d2.push(9.0 / (35.0 * st));
            xs.sig_a.push(sa);
            xs.nu_sig_f.push(nsf);
            let c = if reg == 2 { 0.0 } else { chi_spec[g] };
            xs.chi.push(c);
            xs.chi_p.push(c);
            xs.chi_d.push(c);
            xs.kappa_prompt_sig_f.push(1.0e-12);
            xs.kappa_decay_sig_f.push(1.0e-13);
            xs.inv_vel.push(5.0e-9 * (1.0 + gf));
        }
        xs.beta_i.push(0.0037);
        xs.sig_s0_cells.push(dense_to_csr(ng, &dense));
    }
    xs
}

/// One test core: label, mesh, cross sections, operator, CMFD and eigen configurations.
type Core = (
    String,
    HexZMesh,
    MacroXsField,
    MultiGroupOperator,
    CmfdConfig,
    EigenConfig,
);

fn eigen_cfg() -> EigenConfig {
    EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::BlockJacobi,
        ..Default::default()
    }
}

fn test_tol() -> EigenTol {
    EigenTol {
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-12,
    }
}

/// Hexagonal core of `rings` rings (sector or full), `Tri(k_sub)` cells, `nz` layers, `ng` groups,
/// fuel inside, blanket on the outer ring, reflector at the axial ends.
fn core(sector: bool, rings: usize, k_sub: usize, nz: usize, ng: usize, upscatter: bool) -> Core {
    let coords = if sector {
        hex_sector120_coords(rings)
    } else {
        hex_ring_coords(rings)
    };
    let cph = 6 * k_sub * k_sub;
    let reg_2d: Vec<usize> = coords
        .iter()
        .map(|c| {
            let ring =
                c.q.unsigned_abs()
                    .max(c.r.unsigned_abs())
                    .max((c.q + c.r).unsigned_abs());
            usize::from(usize::try_from(ring).unwrap() == rings)
        })
        .collect();
    let z_edges: Vec<f64> = (0..=nz)
        .map(|k| 100.0 * usize_to_f64(k) / usize_to_f64(nz))
        .collect();
    let mut reg_3d = Vec::with_capacity(nz * coords.len() * cph);
    for iz in 0..nz {
        for &r in &reg_2d {
            let reg = if iz == 0 || iz + 1 == nz { 2 } else { r };
            reg_3d.extend(std::iter::repeat_n(reg, cph));
        }
    }
    let mut base = Hex2dMesh::new(
        &coords,
        &reg_2d,
        17.90,
        HexSubdivision::Tri(k_sub),
        None,
        BoundaryCond::Albedo(vec![0.0; ng]),
    )
    .unwrap();
    if sector {
        base.apply_sector120_symmetry_bcs(rings, ng).unwrap();
    }
    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(reg_3d.clone()),
        BoundaryCond::Albedo(vec![0.0; ng]),
    )
    .unwrap();
    let xs = build_xs(&reg_3d, ng, upscatter);
    let ecfg = EigenConfig {
        allow_upscatter: upscatter,
        ..eigen_cfg()
    };
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, ecfg);
    let op = fvm.assemble_system(&mesh, &xs).unwrap();
    assert_eq!(op.has_upscatter, upscatter);
    let cfg = CmfdConfig {
        spatial_block: cph,
        ..Default::default()
    };
    let label =
        format!("sector={sector} rings={rings} Tri({k_sub}) nz={nz} ng={ng} up={upscatter}");
    (label, mesh, xs, op, cfg, ecfg)
}

fn small_cores() -> Vec<Core> {
    vec![
        core(false, 2, 1, 4, 2, false),
        core(true, 2, 2, 4, 3, false),
        core(false, 3, 1, 6, 5, false),
        core(false, 3, 1, 6, 4, true),
        cell_level(core(false, 2, 1, 4, 3, false)),
    ]
}

/// The same core with cell-level CMFD (`spatial_block = 1`, trivial aggregation).
fn cell_level(c: Core) -> Core {
    let (label, mesh, xs, op, cfg, ecfg) = c;
    let cfg = CmfdConfig {
        spatial_block: 1,
        ..cfg
    };
    (format!("{label} cell"), mesh, xs, op, cfg, ecfg)
}

// ---------------------------------------------------------------------------------------------
// Coarse solver primitives and eigensolves (bit for bit against the host mirror)
// ---------------------------------------------------------------------------------------------

fn compare_slots(
    what: &str,
    dev: &mut DeviceCoarseLinAlg<'_>,
    host: &mut HostCoarseLinAlg,
    n: usize,
) {
    let (mut a, mut b) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    for slot in [
        CoarseSlot::Phi,
        CoarseSlot::Q,
        CoarseSlot::PhiT,
        CoarseSlot::QT,
        CoarseSlot::Rhs,
        CoarseSlot::R,
        CoarseSlot::R0,
        CoarseSlot::P,
        CoarseSlot::V,
        CoarseSlot::S,
        CoarseSlot::T,
        CoarseSlot::Y,
        CoarseSlot::Z,
    ] {
        dev.read(slot, &mut a).unwrap();
        host.read(slot, &mut b).unwrap();
        assert_bits(&format!("{what} slot {slot:?}"), &a, &b);
    }
}

#[test]
fn gpu_coarse_primitives_match_host_mirror_bitwise() {
    use CoarseSlot::{P, Phi, PhiT, Q, QT, R, R0, S, T, V, Y, Z};
    let Some(g) = gpu("gpu_coarse_primitives_match_host_mirror_bitwise") else {
        return;
    };
    let stream = g.stream();
    for (case, &n) in [1_usize, 7, 255, 256, 257, 4_097, 140_000]
        .iter()
        .enumerate()
    {
        let sys = synthetic_system(n, 17 + u64::try_from(case).unwrap());
        let nnz = sys.indices.len();
        let mut buffers = DeviceCoarseBuffers::new(&stream, n, nnz).unwrap();
        let mut bytes = 0_usize;
        let mut dev = DeviceCoarseLinAlg {
            lib: &g.lib,
            stream: &stream,
            b: &mut buffers,
            bytes: &mut bytes,
        };
        let mut host = HostCoarseLinAlg::new();
        dev.load(&sys.view()).unwrap();
        host.load(&sys.view()).unwrap();
        compare_slots(&format!("n={n} load"), &mut dev, &mut host, n);
        let ops: Vec<(&str, Op)> = vec![
            ("apply_f", Box::new(|l| l.apply_f(Phi, Q).map(|()| None))),
            ("spmv0", Box::new(|l| l.spmv(0.0, Phi, V).map(|()| None))),
            (
                "spmv_shift",
                Box::new(|l| l.spmv(0.37, Phi, T).map(|()| None)),
            ),
            (
                "axpby",
                Box::new(|l| l.axpby(1.0, V, -1.3, Q, R).map(|()| None)),
            ),
            (
                "axpby_same",
                Box::new(|l| l.axpby(0.5, Q, 0.25, Q, S).map(|()| None)),
            ),
            ("jacobi0", Box::new(|l| l.jacobi(0.0, R, Y).map(|()| None))),
            (
                "jacobi_shift",
                Box::new(|l| l.jacobi(0.9, R, Z).map(|()| None)),
            ),
            (
                "copy",
                Box::new(|l| l.scale_copy(1.0, R, R0).map(|()| None)),
            ),
            (
                "scale_copy",
                Box::new(|l| l.scale_copy(-0.25, R, P).map(|()| None)),
            ),
            ("axpy", Box::new(|l| l.axpy(0.6, Y, P).map(|()| None))),
            ("dot3_rr0", Box::new(|l| l.dot3(R, R0).map(Some))),
            ("dot3_vt", Box::new(|l| l.dot3(V, T).map(Some))),
            ("dot3_self", Box::new(|l| l.dot3(Phi, Phi).map(Some))),
            ("bicg_xr", Box::new(|l| l.bicg_xr(0.3, -0.7).map(|()| None))),
            ("bicg_p", Box::new(|l| l.bicg_p(1.1, 0.2).map(|()| None))),
            ("scale", Box::new(|l| l.scale(3.0, Q).map(|()| None))),
            (
                "scale_copy_qt",
                Box::new(|l| l.scale_copy(2.0, Q, QT).map(|()| None)),
            ),
            (
                "spmv_phit",
                Box::new(|l| l.spmv(0.1, PhiT, V).map(|()| None)),
            ),
        ];
        for (name, op) in &ops {
            let rd = op(&mut dev).unwrap();
            let rh = op(&mut host).unwrap();
            if let (Some(d), Some(h)) = (rd, rh) {
                assert_bits(&format!("n={n} {name} dot3"), &d, &h);
            }
            compare_slots(&format!("n={n} after {name}"), &mut dev, &mut host, n);
        }
        eprintln!(
            "[gpu-test] coarse primitives n={n}: {} ops bit-identical",
            ops.len()
        );
    }
}

/// One primitive applied to a coarse solver (a `dot3` returns its sums).
type Op = Box<dyn Fn(&mut dyn CoarseLinAlg) -> Result<Option<[f64; 3]>, SolverErr>>;

/// Runs the device coarse solve and its host mirror on `sys` and asserts identical outcomes.
fn check_coarse_solve(
    g: &Gpu,
    what: &str,
    sys: &OwnedSystem,
    req: &CoarseRequest,
) -> CoarseOutcome {
    let stream = g.stream();
    let mut buffers = DeviceCoarseBuffers::new(&stream, sys.n, sys.indices.len()).unwrap();
    let mut bytes = 0_usize;
    let mut dev = DeviceCoarseLinAlg {
        lib: &g.lib,
        stream: &stream,
        b: &mut buffers,
        bytes: &mut bytes,
    };
    let mut host = HostCoarseLinAlg::new();
    let (mut pd, mut ph) = (vec![0.0_f64; sys.n], vec![0.0_f64; sys.n]);
    let od = coarse_eigen_iterate(&mut dev, &sys.view(), req, &mut pd).unwrap();
    let oh = coarse_eigen_iterate(&mut host, &sys.view(), req, &mut ph).unwrap();
    match (od, oh) {
        (
            CoarseOutcome::Solved {
                k: kd,
                outers: od_o,
                inner_iters: od_i,
            },
            CoarseOutcome::Solved {
                k: kh,
                outers: oh_o,
                inner_iters: oh_i,
            },
        ) => {
            assert!(kd.to_bits() == kh.to_bits(), "{what}: k {kd:e} vs {kh:e}");
            assert_eq!((od_o, od_i), (oh_o, oh_i), "{what}: iteration counts");
            assert_bits(&format!("{what} phi"), &pd, &ph);
        }
        (a, b) => assert_eq!(a, b, "{what}: outcomes"),
    }
    od
}

#[test]
fn gpu_coarse_eigensolve_matches_host_mirror_bitwise() {
    let Some(g) = gpu("gpu_coarse_eigensolve_matches_host_mirror_bitwise") else {
        return;
    };
    // Synthetic systems, including grid-stride reductions (n > 512 * 256).
    for (case, &n) in [1_usize, 300, 4_097, 140_000].iter().enumerate() {
        let sys = synthetic_system(n, 101 + u64::try_from(case).unwrap());
        for req in [
            CoarseRequest::new(1.0, 1.0e-3, 8, 500),
            CoarseRequest::new(0.9, 1.0e-9, 100, 500),
        ] {
            let out = check_coarse_solve(
                &g,
                &format!("synthetic n={n} tol={:e}", req.tol),
                &sys,
                &req,
            );
            eprintln!(
                "[gpu-test] coarse solve synthetic n={n} tol={:e}: {out:?}",
                req.tol
            );
        }
    }
    // Real node systems captured from CPU-driven solves of the test cores.
    for (label, mesh, xs, op, cfg, ecfg) in small_cores() {
        let rec = std::cell::RefCell::new(Vec::new());
        solve_eigenvalue_cmfd_resident(&mesh, &xs, &op, &ecfg, &cfg, &test_tol(), None, |t| {
            Ok(Recorder {
                inner: HostResidentBackend::new(&op, t).with_device_coarse(),
                sink: &rec,
            })
        })
        .unwrap();
        let captured: Vec<(OwnedSystem, CoarseRequest)> = rec.into_inner();
        assert!(!captured.is_empty(), "{label}: no coarse systems captured");
        for (i, (sys, req)) in captured.iter().enumerate() {
            check_coarse_solve(&g, &format!("{label} cycle {i}"), sys, req);
        }
        eprintln!(
            "[gpu-test] coarse solve {label}: {} captured node systems bit-identical",
            captured.len()
        );
    }
}

/// Host backend wrapper recording the first node systems it is asked to solve.
struct Recorder<'r, B> {
    inner: B,
    sink: &'r std::cell::RefCell<Vec<(OwnedSystem, CoarseRequest)>>,
}

impl<B: ResidentCmfdBackend> ResidentCmfdBackend for Recorder<'_, B> {
    fn init_warm(&mut self, phi: &[f64]) -> Result<bool, SolverErr> {
        self.inner.init_warm(phi)
    }
    fn init_flat(&mut self) -> Result<(), SolverErr> {
        self.inner.init_flat()
    }
    fn init_sweep(&mut self, cfg: (f64, bool, usize), r: bool) -> Result<f64, SolverErr> {
        self.inner.init_sweep(cfg, r)
    }
    fn restrict(
        &mut self,
        host: &HostRestrict<'_>,
        out: &mut CoarseRestriction,
    ) -> Result<(), SolverErr> {
        self.inner.restrict(host, out)
    }
    fn prolong_work(&mut self, ratio: Option<&[f64]>) -> Result<bool, SolverErr> {
        self.inner.prolong_work(ratio)
    }
    fn sweep_work(&mut self, k: &mut f64, cfg: (f64, bool, usize)) -> Result<(), SolverErr> {
        self.inner.sweep_work(k, cfg)
    }
    fn deltas(&mut self) -> Result<(f64, f64), SolverErr> {
        self.inner.deltas()
    }
    fn commit(&mut self) {
        self.inner.commit();
    }
    fn save_best(&mut self) -> Result<(), SolverErr> {
        self.inner.save_best()
    }
    fn residual(&mut self, k: f64) -> Result<f64, SolverErr> {
        self.inner.residual(k)
    }
    fn download(&mut self, best: bool, out: &mut [f64]) -> Result<(), SolverErr> {
        self.inner.download(best, out)
    }
    fn offers_coarse_eigen(&self) -> bool {
        self.inner.offers_coarse_eigen()
    }
    fn coarse_eigen(
        &mut self,
        sys: &CoarseSystem<'_>,
        req: &CoarseRequest,
        phi_out: &mut [f64],
    ) -> Result<CoarseOutcome, SolverErr> {
        let mut sink = self.sink.borrow_mut();
        if sink.len() < 12 {
            sink.push((OwnedSystem::from_view(sys), *req));
        }
        drop(sink);
        self.inner.coarse_eigen(sys, req, phi_out)
    }
}

// ---------------------------------------------------------------------------------------------
// Lockstep: every device operation repeated on the CPU backend's state
// ---------------------------------------------------------------------------------------------

#[derive(Default, Debug)]
struct LockstepStats {
    restrict: usize,
    prolong: usize,
    sweeps: usize,
    deltas: usize,
    residual: usize,
    coarse: usize,
    worst_sweep: f64,
}

struct Lockstep<'a, 's> {
    host: HostResidentBackend<'a>,
    gpu: GpuResidentCmfd<'a>,
    n: usize,
    gpu_out: CoarseRestriction,
    stats: &'s std::cell::RefCell<LockstepStats>,
}

impl Lockstep<'_, '_> {
    /// Device vector `which` := host vector `which` (`0` `phi`, `1` `q`, `2` `phi_w`, `3` `q_w`).
    fn push(&mut self, which: usize) {
        let v = self.host.debug_state()[which].to_vec();
        self.gpu.debug_upload(which, &v).unwrap();
    }

    fn push_all(&mut self) {
        for w in 0..4 {
            self.push(w);
        }
    }

    fn device(&self, which: usize) -> Vec<f64> {
        let mut v = vec![0.0_f64; self.n];
        self.gpu.debug_download(which, &mut v).unwrap();
        v
    }
}

impl ResidentCmfdBackend for Lockstep<'_, '_> {
    fn init_warm(&mut self, phi: &[f64]) -> Result<bool, SolverErr> {
        let r = self.host.init_warm(phi)?;
        self.push_all();
        Ok(r)
    }
    fn init_flat(&mut self) -> Result<(), SolverErr> {
        self.host.init_flat()?;
        self.push_all();
        Ok(())
    }
    fn init_sweep(&mut self, cfg: (f64, bool, usize), r: bool) -> Result<f64, SolverErr> {
        let k = self.host.init_sweep(cfg, r)?;
        self.push_all();
        Ok(k)
    }
    fn restrict(
        &mut self,
        hr: &HostRestrict<'_>,
        out: &mut CoarseRestriction,
    ) -> Result<(), SolverErr> {
        self.host.restrict(hr, out)?;
        self.push(0);
        let mut g_out = std::mem::replace(&mut self.gpu_out, CoarseRestriction::zeros(0, 0));
        self.gpu.restrict(hr, &mut g_out)?;
        for (name, d, h) in [
            ("raw", &g_out.raw, &out.raw),
            ("pos", &g_out.pos, &out.pos),
            ("sig_r", &g_out.sig_r, &out.sig_r),
            ("sig_bz", &g_out.sig_bz, &out.sig_bz),
            ("d", &g_out.d, &out.d),
            ("nsf", &g_out.nsf, &out.nsf),
            ("chi", &g_out.chi, &out.chi),
            ("j0", &g_out.j0, &out.j0),
        ] {
            assert_bits(&format!("restriction {name}"), d, h);
        }
        self.gpu_out = g_out;
        self.stats.borrow_mut().restrict += 1;
        Ok(())
    }
    fn prolong_work(&mut self, ratio: Option<&[f64]>) -> Result<bool, SolverErr> {
        self.push(0);
        self.push(1);
        let h = self.host.prolong_work(ratio)?;
        let d = self.gpu.prolong_work(ratio)?;
        assert_eq!(h, d, "prolongation accepted");
        for w in [2, 3] {
            let e = rel_diff(&self.device(w), self.host.debug_state()[w]);
            assert!(e <= 1.0e-13, "prolongation vector {w}: rel diff {e:e}");
        }
        self.push(2);
        self.push(3);
        self.stats.borrow_mut().prolong += 1;
        Ok(h)
    }
    fn sweep_work(&mut self, k: &mut f64, cfg: (f64, bool, usize)) -> Result<(), SolverErr> {
        self.push(2);
        self.push(3);
        let mut kd = *k;
        self.gpu.sweep_work(&mut kd, cfg)?;
        self.host.sweep_work(k, cfg)?;
        // Two different inner solvers (device f32-preconditioned PCG, CPU sweep) stopped at the same
        // relative residual. On the A100 (`38733e3`) the worst sweep used 2.3e-7 of the former bound
        // `min(1000 tol + 1e-9, 0.5)`; this one is 100x tighter and still leaves a ~4e4 margin, so
        // a single wrong group, scatter entry or source term fails the test.
        let bound = (10.0 * cfg.0 + 1.0e-11).min(5.0e-3);
        let dk = (kd - *k).abs() / k.abs();
        let df = flux_rel_l2(&self.device(2), self.host.debug_state()[2]);
        assert!(dk <= bound, "sweep k: {kd} vs {k} (inner tol {:e})", cfg.0);
        assert!(
            df <= bound,
            "sweep flux rel L2 {df:e} (inner tol {:e})",
            cfg.0
        );
        self.push(2);
        self.push(3);
        let mut st = self.stats.borrow_mut();
        st.sweeps += 1;
        st.worst_sweep = st.worst_sweep.max(df / bound);
        Ok(())
    }
    fn deltas(&mut self) -> Result<(f64, f64), SolverErr> {
        self.push_all();
        let (hp, hq) = self.host.deltas()?;
        let (dp, dq) = self.gpu.deltas()?;
        assert!(
            (hp - dp).abs() <= 1.0e-13 * hp.abs().max(1.0e-300),
            "deltas dphi {dp:e} vs {hp:e}"
        );
        assert!(
            (hq - dq).abs() <= 1.0e-12 * hq.abs().max(1.0e-300),
            "deltas dq {dq:e} vs {hq:e}"
        );
        self.stats.borrow_mut().deltas += 1;
        Ok((hp, hq))
    }
    fn commit(&mut self) {
        self.host.commit();
        self.gpu.commit();
    }
    fn save_best(&mut self) -> Result<(), SolverErr> {
        self.push(0);
        self.host.save_best()?;
        self.gpu.save_best()
    }
    fn residual(&mut self, k: f64) -> Result<f64, SolverErr> {
        self.push(0);
        self.push(1);
        let h = self.host.residual(k)?;
        let d = self.gpu.residual(k)?;
        assert!(
            (h - d).abs() <= 1.0e-9 * h.abs() + 1.0e-12,
            "residual device {d:e} vs host {h:e}"
        );
        self.stats.borrow_mut().residual += 1;
        Ok(h)
    }
    fn download(&mut self, best: bool, out: &mut [f64]) -> Result<(), SolverErr> {
        self.host.download(best, out)
    }
    fn offers_coarse_eigen(&self) -> bool {
        self.host.offers_coarse_eigen()
    }
    fn coarse_eigen(
        &mut self,
        sys: &CoarseSystem<'_>,
        req: &CoarseRequest,
        phi_out: &mut [f64],
    ) -> Result<CoarseOutcome, SolverErr> {
        let mut pd = vec![0.0_f64; sys.n];
        let od = self.gpu.coarse_eigen(sys, req, &mut pd)?;
        let oh = self.host.coarse_eigen(sys, req, phi_out)?;
        assert_eq!(od, oh, "device coarse outcome");
        if matches!(oh, CoarseOutcome::Solved { .. }) {
            assert_bits("device coarse phi", &pd, phi_out);
        }
        self.stats.borrow_mut().coarse += 1;
        Ok(oh)
    }
}

/// Builds the lockstep backend of one solve (host backend driving, device repeating).
#[allow(
    clippy::too_many_arguments,
    reason = "test fixture threading the solve context"
)]
fn make_lockstep<'a, 's>(
    g: &'a Gpu,
    op: &'a MultiGroupOperator,
    t: &ResidentTables<'_>,
    device_coarse: bool,
    cache: &'a mut GpuSp3SessionCache,
    gst: &'a mut ResidentGpuStats,
    stats: &'s std::cell::RefCell<LockstepStats>,
) -> Result<Lockstep<'a, 's>, SolverErr> {
    let host = HostResidentBackend::new(op, t);
    let host = if device_coarse {
        host.with_device_coarse()
    } else {
        host
    };
    let gpu =
        GpuResidentCmfd::new(&g.rt, &g.lib, cache, op, t, gst)?.with_device_coarse(device_coarse);
    Ok(Lockstep {
        host,
        gpu,
        n: op.total_dof(),
        gpu_out: CoarseRestriction::zeros(t.n_nodes, t.n_coarse_faces()),
        stats,
    })
}

#[test]
fn gpu_resident_lockstep_matches_cpu_backend() {
    let Some(g) = gpu("gpu_resident_lockstep_matches_cpu_backend") else {
        return;
    };
    for (label, mesh, xs, op, cfg, ecfg) in small_cores() {
        for device_coarse in [false, true] {
            for adjoint in [false, true] {
                let stats = std::cell::RefCell::new(LockstepStats::default());
                let mut cache = GpuSp3SessionCache::new();
                let mut gst = ResidentGpuStats::default();
                let (g_ref, op_ref, st_ref) = (&g, &op, &stats);
                let (cache_ref, gst_ref) = (&mut cache, &mut gst);
                let sol = if adjoint {
                    let fwd =
                        solve_eigenvalue_cmfd(&mesh, &xs, &op, &ecfg, &cfg, &test_tol(), None)
                            .unwrap();
                    let k = fwd.solution.keff;
                    solve_adjoint_cmfd_resident(
                        &mesh,
                        &xs,
                        &op,
                        &ecfg,
                        &cfg,
                        &test_tol(),
                        Some(k),
                        Some((&fwd.solution.flux, k)),
                        move |t| {
                            make_lockstep(
                                g_ref,
                                op_ref,
                                t,
                                device_coarse,
                                cache_ref,
                                gst_ref,
                                st_ref,
                            )
                        },
                    )
                } else {
                    solve_eigenvalue_cmfd_resident(
                        &mesh,
                        &xs,
                        &op,
                        &ecfg,
                        &cfg,
                        &test_tol(),
                        None,
                        move |t| {
                            make_lockstep(
                                g_ref,
                                op_ref,
                                t,
                                device_coarse,
                                cache_ref,
                                gst_ref,
                                st_ref,
                            )
                        },
                    )
                }
                .unwrap();
                let st = stats.borrow();
                eprintln!(
                    "[gpu-test] lockstep {label} adjoint={adjoint} device_coarse={device_coarse}: k={:.12} {st:?}",
                    sol.solution.keff
                );
                assert!(st.restrict > 0 && st.prolong > 0 && st.sweeps > 0 && st.deltas > 0);
                assert_eq!(st.coarse > 0, device_coarse);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// End to end: device solves against the CPU CMFD
// ---------------------------------------------------------------------------------------------

#[test]
fn gpu_resident_solves_match_cpu_cmfd() {
    let Some(g) = gpu("gpu_resident_solves_match_cpu_cmfd") else {
        return;
    };
    let mut cores = small_cores();
    // 271 hexagons x 6 cells x 16 layers x 5 groups x 2 moments > 512 * 256 (grid-stride reductions).
    cores.push(core(false, 9, 1, 16, 5, false));
    let tol = test_tol();
    for (label, mesh, xs, op, cfg, ecfg) in cores {
        let cpu = solve_eigenvalue_cmfd(&mesh, &xs, &op, &ecfg, &cfg, &tol, None).unwrap();
        let k_cpu = cpu.solution.keff;
        let cpu_adj = solve_adjoint_cmfd(
            &mesh,
            &xs,
            &op,
            &ecfg,
            &cfg,
            &tol,
            Some(k_cpu),
            Some((&cpu.solution.flux, k_cpu)),
        )
        .unwrap();
        for device_coarse in [true, false] {
            let mut cache = GpuSp3SessionCache::new();
            let mut gst = ResidentGpuStats::default();
            let (g_ref, op_ref) = (&g, &op);
            let (cache_ref, gst_ref) = (&mut cache, &mut gst);
            let dev = solve_eigenvalue_cmfd_resident(
                &mesh,
                &xs,
                &op,
                &ecfg,
                &cfg,
                &tol,
                None,
                move |t| {
                    Ok(
                        GpuResidentCmfd::new(&g_ref.rt, &g_ref.lib, cache_ref, op_ref, t, gst_ref)?
                            .with_device_coarse(device_coarse),
                    )
                },
            )
            .unwrap();
            let dk = (dev.solution.keff - k_cpu).abs();
            let df = flux_rel_l2(&dev.solution.flux.0, &cpu.solution.flux.0);
            eprintln!(
                "[gpu-test] e2e {label} device_coarse={device_coarse}: cycles {} vs {} |dk| {dk:.2e} flux {df:.2e} coarse outers {} inner {} failed {}",
                dev.cmfd_cycles,
                cpu.cmfd_cycles,
                gst.coarse_outers,
                gst.coarse_inner_iters,
                gst.coarse_failed
            );
            // A100 (`38733e3`): |dk| <= 1.3e-12 and flux <= 3.1e-11 over all cores; ~30x margins.
            assert!(dk <= 1.0e-10, "{label}: |dk| {dk:e}");
            assert!(df <= 1.0e-9, "{label}: flux rel L2 {df:e}");
            assert_eq!(gst.coarse_failed, 0, "{label}: device coarse breakdowns");

            let mut gst_adj = ResidentGpuStats::default();
            let (cache_ref, gst_ref) = (&mut cache, &mut gst_adj);
            let dev_adj = solve_adjoint_cmfd_resident(
                &mesh,
                &xs,
                &op,
                &ecfg,
                &cfg,
                &tol,
                Some(k_cpu),
                Some((&cpu.solution.flux, k_cpu)),
                move |t| {
                    Ok(
                        GpuResidentCmfd::new(&g_ref.rt, &g_ref.lib, cache_ref, op_ref, t, gst_ref)?
                            .with_device_coarse(device_coarse),
                    )
                },
            )
            .unwrap();
            let dk_a = (dev_adj.solution.keff - cpu_adj.solution.keff).abs();
            let df_a = flux_rel_l2(&dev_adj.solution.flux.0, &cpu_adj.solution.flux.0);
            eprintln!(
                "[gpu-test] e2e {label} device_coarse={device_coarse}: adjoint cycles {} vs {} |dk| {dk_a:.2e} flux {df_a:.2e}",
                dev_adj.cmfd_cycles, cpu_adj.cmfd_cycles
            );
            assert!(dk_a <= 1.0e-9, "{label}: adjoint |dk| {dk_a:e}");
            assert!(df_a <= 1.0e-7, "{label}: adjoint flux rel L2 {df_a:e}");
        }
        // The public GPU entry point (resident path) agrees as well.
        let sp3 = GpuSp3Solver::new(&g.rt, &g.lib);
        let mut cache = GpuSp3SessionCache::new();
        let (sol, bytes) = sp3
            .solve_eigen_cmfd_gpu_cached(&mesh, &xs, &op, &ecfg, &cfg, &tol, None, &mut cache)
            .unwrap();
        assert!(
            (sol.solution.keff - k_cpu).abs() <= 1.0e-9,
            "{label}: entry point k"
        );
        assert!(bytes > 0);
    }
}

// ---------------------------------------------------------------------------------------------
// Fault injection
// ---------------------------------------------------------------------------------------------

#[test]
fn gpu_checked_launch_refuses_misuse() {
    let Some(g) = gpu("gpu_checked_launch_refuses_misuse") else {
        return;
    };
    let stream = g.stream();
    let n = 1_000_usize;
    let n_l = i64::try_from(n).unwrap();
    let src = stream.clone_htod(&vec![1.5_f64; n]).unwrap();
    let mut dst = stream.clone_htod(&vec![-1.0_f64; n]).unwrap();
    let mut short = stream.clone_htod(&vec![-1.0_f64; n - 1]).unwrap();
    let mut part = stream.alloc_zeros::<f64>(3 * 512).unwrap();
    let alpha = 2.0_f64;
    let read = |s: &cudarc::driver::CudaSlice<f64>| stream.clone_dtoh(s).unwrap();
    // Short destination: refused before launching (the buffer is untouched).
    let e = CheckedLaunch::new(&stream, &g.lib.cmfd_scale_copy_f64, "cmfd_scale_copy_f64")
        .unwrap()
        .long(&n_l)
        .real(&alpha)
        .src_f64(&src, n)
        .dst_f64(&mut short, n)
        .launch(4, 256);
    assert!(e.is_err(), "short destination must be refused");
    assert!(read(&short).iter().all(|&v| v == -1.0));
    // Wrong argument kinds (an int where the kernel takes a long long).
    let n_i = i32::try_from(n).unwrap();
    let e = CheckedLaunch::new(&stream, &g.lib.cmfd_scale_copy_f64, "cmfd_scale_copy_f64")
        .unwrap()
        .int(&n_i)
        .real(&alpha)
        .src_f64(&src, n)
        .dst_f64(&mut dst, n)
        .launch(4, 256);
    assert!(e.is_err(), "wrong argument kinds must be refused");
    // Missing argument.
    let e = CheckedLaunch::new(&stream, &g.lib.cmfd_scale_copy_f64, "cmfd_scale_copy_f64")
        .unwrap()
        .long(&n_l)
        .real(&alpha)
        .src_f64(&src, n)
        .launch(4, 256);
    assert!(e.is_err(), "missing argument must be refused");
    assert!(read(&dst).iter().all(|&v| v == -1.0));
    // Block-size rule: the 256-slot reductions refuse 128 threads.
    let e = CheckedLaunch::new(
        &stream,
        &g.lib.cmfd_dot3_partials_f64,
        "cmfd_dot3_partials_f64",
    )
    .unwrap()
    .long(&n_l)
    .src_f64(&src, n)
    .src_f64(&src, n)
    .dst_f64(&mut part, 3 * 8)
    .launch(8, 128);
    assert!(e.is_err(), "block-size violation must be refused");
    // Unknown kernel name.
    assert!(CheckedLaunch::new(&stream, &g.lib.cmfd_scale_f64, "not_a_kernel").is_err());
    // A zero grid is a no-op, a correct launch runs.
    CheckedLaunch::new(&stream, &g.lib.cmfd_scale_copy_f64, "cmfd_scale_copy_f64")
        .unwrap()
        .long(&n_l)
        .real(&alpha)
        .src_f64(&src, n)
        .dst_f64(&mut dst, n)
        .launch(0, 256)
        .unwrap();
    assert!(read(&dst).iter().all(|&v| v == -1.0));
    CheckedLaunch::new(&stream, &g.lib.cmfd_scale_copy_f64, "cmfd_scale_copy_f64")
        .unwrap()
        .long(&n_l)
        .real(&alpha)
        .src_f64(&src, n)
        .dst_f64(&mut dst, n)
        .launch(4, 256)
        .unwrap();
    assert!(read(&dst).iter().all(|&v| v == 3.0));
}

#[test]
fn gpu_coarse_solver_rejects_bad_inputs() {
    let Some(g) = gpu("gpu_coarse_solver_rejects_bad_inputs") else {
        return;
    };
    let stream = g.stream();
    let sys = synthetic_system(500, 7);
    let mut buffers = DeviceCoarseBuffers::new(&stream, 500, sys.indices.len()).unwrap();
    let mut bytes = 0_usize;
    let mut dev = DeviceCoarseLinAlg {
        lib: &g.lib,
        stream: &stream,
        b: &mut buffers,
        bytes: &mut bytes,
    };
    // Buffers of another size.
    let other = synthetic_system(400, 8);
    assert!(
        dev.load(&other.view()).is_err(),
        "size mismatch must be refused"
    );
    // Malformed CSR: a column out of range, a non-monotone row pointer.
    let mut bad = sys.clone();
    bad.indices[3] = 10_000;
    assert!(
        dev.load(&bad.view()).is_err(),
        "column out of range must be refused"
    );
    let mut bad = sys.clone();
    bad.indptr.swap(5, 6);
    assert!(
        dev.load(&bad.view()).is_err(),
        "non-monotone row pointer must be refused"
    );
    // Aliased slots are refused, never launched.
    dev.load(&sys.view()).unwrap();
    assert!(dev.spmv(0.0, CoarseSlot::P, CoarseSlot::P).is_err());
    assert!(dev.jacobi(0.0, CoarseSlot::R, CoarseSlot::R).is_err());
    assert!(
        dev.axpby(1.0, CoarseSlot::R, 1.0, CoarseSlot::V, CoarseSlot::R)
            .is_err()
    );
    assert!(dev.scale_copy(1.0, CoarseSlot::Q, CoarseSlot::Q).is_err());
    let mut wrong = vec![0.0_f64; 499];
    assert!(dev.read(CoarseSlot::Phi, &mut wrong).is_err());
    // NaN start and a non-fissile system break down cleanly (no panic), like the host mirror.
    let req = CoarseRequest::new(1.0, 1.0e-6, 20, 200);
    let mut nan = sys.clone();
    nan.phi_init[17] = f64::NAN;
    assert_eq!(
        check_coarse_solve(&g, "NaN start", &nan, &req),
        CoarseOutcome::Failed
    );
    let mut dead = sys.clone();
    dead.diag_f.iter_mut().for_each(|v| *v = 0.0);
    assert_eq!(
        check_coarse_solve(&g, "non-fissile", &dead, &req),
        CoarseOutcome::Failed
    );
    // Invalid requests are errors.
    let mut phi = vec![0.0_f64; 500];
    let bad_req = CoarseRequest::new(-1.0, 1.0e-6, 20, 200);
    let mut host = HostCoarseLinAlg::new();
    assert!(coarse_eigen_iterate(&mut host, &sys.view(), &bad_req, &mut phi).is_err());
}
