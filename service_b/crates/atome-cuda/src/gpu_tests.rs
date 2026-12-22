// SPDX-License-Identifier: MIT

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
//! - The device Wielandt solve (`GpuWielandt`): every primitive in lockstep with the host backend
//!   inside whole solves, end-to-end solves against the CPU Wielandt solve (forward, warm,
//!   adjoint, upscatter), and its refusals (non-`SP3` operator, the CPU's failure modes, misused
//!   primitives).
//! - The NEM accelerator's 1G eigensolves on the device (`GpuCoarseEigen`): whole NEM solves equal
//!   to the host-mirror offload bit for bit and to the CPU nodal eigenpair.
//! - Stalled resident solves finished by the device Wielandt solve on the backend's own session
//!   (CMFD capped at two cycles): the CPU fallback's eigenpair, forward and adjoint.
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

use crate::CudaError;
use std::sync::Arc;

use atome_data::{CsrMatrixF64, EigenTol, FluxVec, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{
    BoundaryCond, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh, hex_ring_coords,
    hex_sector120_coords,
};
use atome_neutronics::{
    BatchMember, CmfdConfig, CoarseLinAlg, CoarseOutcome, CoarseRequest,
    CoarseRestriction, CoarseSlot, CoarseSystem, EigenConfig, EigenSolverKind,
    FvmNeutronicsSolver, HostBatchedBackend, HostCoarseLinAlg, HostResidentBackend,
    HostRestrict, MultiGroupOperator, NeutronicsOperator, PrecondKind,
    ResidentCmfdBackend, ResidentTables, TransportMode, WielandtLinAlg, WielandtSlot,
    coarse_eigen_iterate, solve_adjoint_cmfd, solve_adjoint_cmfd_resident,
    solve_eigenvalue_cmfd, solve_eigenvalue_cmfd_resident,
    solve_eigenvalue_cmfd_resident_batched,
};
use cudarc::driver::CudaStream;

use crate::context::{CudaRuntime, cuda_libraries_present};
use crate::kernels::GpuKernelLibrary;
use crate::launch::CheckedLaunch;
use crate::sp3_gpu::coarse::{DeviceCoarseBuffers, DeviceCoarseLinAlg};
use crate::{
    GpuBatchedResidentCmfd, GpuResidentCmfd, GpuSp3SessionCache, GpuSp3Solver,
    PtxDiskCache, ResidentGpuStats,
};

// - structures section                                                               - //

// Fixtures

/// Live CUDA runtime and compiled kernel library shared by a GPU test case.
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
    let (mut indptr, mut indices, mut values, mut diag) =
        (vec![0_u32], vec![], vec![], vec![]);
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
    let chi_spec: Vec<f64> = {
        let raw: Vec<f64> = (0..ng)
            .map(|g| 0.5_f64.powi(i32::try_from(g).unwrap()))
            .collect();
        let s: f64 = raw.iter().sum();
        raw.iter().map(|v| v / s).collect()
    };
    let states: Vec<atome_data::MacroXsState> = (0..3_usize)
        .map(|reg| {
            let mut dense = vec![0.0_f64; ng * ng];
            let mut st = atome_data::MacroXsState {
                sig_t: Vec::with_capacity(ng),
                sig_tr: Vec::with_capacity(ng),
                sig_t2: Vec::with_capacity(ng),
                d0: Vec::with_capacity(ng),
                d2: Vec::with_capacity(ng),
                sig_a: Vec::with_capacity(ng),
                nu_sig_f: Vec::with_capacity(ng),
                kappa_prompt_sig_f: vec![1.0e-12; ng],
                kappa_decay_sig_f: vec![1.0e-13; ng],
                chi: Vec::with_capacity(ng),
                chi_p: Vec::with_capacity(ng),
                chi_d: Vec::with_capacity(ng),
                beta_i: vec![0.0037],
                inv_vel: Vec::with_capacity(ng),
                sig_s0: std::sync::Arc::new(CsrMatrixF64 {
                    n_rows: 0,
                    n_cols: 0,
                    indptr: vec![0],
                    indices: Vec::new(),
                    values: Vec::new(),
                }),
            };
            for g in 0..ng {
                let gf = usize_to_f64(g);
                let (s_t, sa, nsf) = match reg {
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
                dense[g * ng + g] = s_t - sa - down - up;
                if g + 1 < ng {
                    dense[(g + 1) * ng + g] = down;
                }
                if up > 0.0 {
                    dense[(g - 1) * ng + g] = up;
                }
                st.sig_t.push(s_t);
                st.sig_tr.push(s_t);
                st.sig_t2.push(s_t);
                st.d0.push(1.0 / (3.0 * s_t));
                st.d2.push(9.0 / (35.0 * s_t));
                st.sig_a.push(sa);
                st.nu_sig_f.push(nsf);
                let c = if reg == 2 { 0.0 } else { chi_spec[g] };
                st.chi.push(c);
                st.chi_p.push(c);
                st.chi_d.push(c);
                st.inv_vel.push(5.0e-9 * (1.0 + gf));
            }
            st.sig_s0 = std::sync::Arc::new(dense_to_csr(ng, &dense));
            st
        })
        .collect();
    let cell_to_state: Vec<u32> = regions
        .iter()
        .map(|&reg| u32::try_from(reg.min(2)).unwrap())
        .collect();
    MacroXsField::from_states(cell_to_state, ng, 1, &states).unwrap()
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
fn core(
    sector: bool,
    rings: usize,
    k_sub: usize,
    nz: usize,
    ng: usize,
    upscatter: bool,
) -> Core {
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
        BoundaryCond::Vacuum,
    )
    .unwrap();
    if sector {
        base.apply_sector120_symmetry_bcs(rings, ng).unwrap();
    }
    let mesh =
        HexZMesh::new(base, z_edges, Some(reg_3d.clone()), BoundaryCond::Vacuum).unwrap();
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
    let label = format!(
        "sector={sector} rings={rings} Tri({k_sub}) nz={nz} ng={ng} up={upscatter}"
    );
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

// - functions section                                                                - //

// Coarse solver primitives and eigensolves (bit for bit against the host mirror)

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
type Op = Box<
    dyn Fn(
        &mut dyn CoarseLinAlg,
    ) -> Result<Option<[f64; 3]>, atome_neutronics::NeutronicsError>,
>;

/// Runs the device coarse solve and its host mirror on `sys` and asserts identical outcomes.
fn check_coarse_solve(
    g: &Gpu,
    what: &str,
    sys: &OwnedSystem,
    req: &CoarseRequest,
) -> CoarseOutcome {
    let stream = g.stream();
    let mut buffers =
        DeviceCoarseBuffers::new(&stream, sys.n, sys.indices.len()).unwrap();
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
        solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &ecfg,
            &cfg,
            &test_tol(),
            None,
            |t| {
                Ok(Recorder {
                    inner: HostResidentBackend::new(&op, t).with_device_coarse(),
                    sink: &rec,
                })
            },
        )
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
    fn init_warm(
        &mut self,
        phi: &[f64],
    ) -> Result<bool, atome_neutronics::NeutronicsError> {
        self.inner.init_warm(phi)
    }
    fn init_flat(&mut self) -> Result<(), atome_neutronics::NeutronicsError> {
        self.inner.init_flat()
    }
    fn init_sweep(
        &mut self,
        cfg: (f64, bool, usize),
        r: bool,
    ) -> Result<f64, atome_neutronics::NeutronicsError> {
        self.inner.init_sweep(cfg, r)
    }
    fn restrict(
        &mut self,
        host: &HostRestrict<'_>,
        out: &mut CoarseRestriction,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.inner.restrict(host, out)
    }
    fn prolong_work(
        &mut self,
        ratio: Option<&[f64]>,
    ) -> Result<bool, atome_neutronics::NeutronicsError> {
        self.inner.prolong_work(ratio)
    }
    fn sweep_work(
        &mut self,
        k: &mut f64,
        cfg: (f64, bool, usize),
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.inner.sweep_work(k, cfg)
    }
    fn deltas(&mut self) -> Result<(f64, f64), atome_neutronics::NeutronicsError> {
        self.inner.deltas()
    }
    fn commit(&mut self) {
        self.inner.commit();
    }
    fn save_best(&mut self) -> Result<(), atome_neutronics::NeutronicsError> {
        self.inner.save_best()
    }
    fn residual(&mut self, k: f64) -> Result<f64, atome_neutronics::NeutronicsError> {
        self.inner.residual(k)
    }
    fn download(
        &mut self,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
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
    ) -> Result<CoarseOutcome, atome_neutronics::NeutronicsError> {
        let mut sink = self.sink.borrow_mut();
        if sink.len() < 12 {
            sink.push((OwnedSystem::from_view(sys), *req));
        }
        drop(sink);
        self.inner.coarse_eigen(sys, req, phi_out)
    }
}

// - structures section                                                               - //

// Lockstep: every device operation repeated on the CPU backend's state

/// Operation counts and worst sweep residual ratio collected by [`Lockstep`].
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

/// Resident CMFD backend wrapper executing every operation on both host and GPU against the
/// host state to verify step-by-step parity.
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
    fn init_warm(
        &mut self,
        phi: &[f64],
    ) -> Result<bool, atome_neutronics::NeutronicsError> {
        let r = self.host.init_warm(phi)?;
        self.push_all();
        Ok(r)
    }
    fn init_flat(&mut self) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.init_flat()?;
        self.push_all();
        Ok(())
    }
    fn init_sweep(
        &mut self,
        cfg: (f64, bool, usize),
        r: bool,
    ) -> Result<f64, atome_neutronics::NeutronicsError> {
        let k = self.host.init_sweep(cfg, r)?;
        self.push_all();
        Ok(k)
    }
    fn restrict(
        &mut self,
        hr: &HostRestrict<'_>,
        out: &mut CoarseRestriction,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.restrict(hr, out)?;
        self.push(0);
        let mut g_out =
            std::mem::replace(&mut self.gpu_out, CoarseRestriction::zeros(0, 0));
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
    fn prolong_work(
        &mut self,
        ratio: Option<&[f64]>,
    ) -> Result<bool, atome_neutronics::NeutronicsError> {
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
    fn sweep_work(
        &mut self,
        k: &mut f64,
        cfg: (f64, bool, usize),
    ) -> Result<(), atome_neutronics::NeutronicsError> {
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
    fn deltas(&mut self) -> Result<(f64, f64), atome_neutronics::NeutronicsError> {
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
    fn save_best(&mut self) -> Result<(), atome_neutronics::NeutronicsError> {
        self.push(0);
        self.host.save_best()?;
        self.gpu.save_best()
    }
    fn residual(&mut self, k: f64) -> Result<f64, atome_neutronics::NeutronicsError> {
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
    fn download(
        &mut self,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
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
    ) -> Result<CoarseOutcome, atome_neutronics::NeutronicsError> {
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
) -> Result<Lockstep<'a, 's>, CudaError> {
    let host = HostResidentBackend::new(op, t);
    let host = if device_coarse {
        host.with_device_coarse()
    } else {
        host
    };
    let gpu = GpuResidentCmfd::new(&g.rt, &g.lib, cache, op, t, gst)?
        .with_device_coarse(device_coarse);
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
                    let fwd = solve_eigenvalue_cmfd(
                        &mesh,
                        &xs,
                        &op,
                        &ecfg,
                        &cfg,
                        &test_tol(),
                        None,
                    )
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
                            .map_err(Into::into)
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
                            .map_err(Into::into)
                        },
                    )
                }
                .unwrap();
                let st = stats.borrow();
                eprintln!(
                    "[gpu-test] lockstep {label} adjoint={adjoint} device_coarse={device_coarse}: k={:.12} {st:?}",
                    sol.solution.keff
                );
                assert!(
                    st.restrict > 0 && st.prolong > 0 && st.sweeps > 0 && st.deltas > 0
                );
                assert_eq!(st.coarse > 0, device_coarse);
            }
        }
    }
}

// - functions section                                                                - //

// End to end: device solves against the CPU CMFD

/// `RZ` depletion on the device: a sequence of warm solves with a falling fuel `nu Sigma_f`
/// through one session cache (the `deplete-demo` path of `ComputeBackend::solve_eigen_rz`), on
/// the `deplete-demo` node layout (100-cell rows, five 20-cell nodes per row). Every step takes
/// the resident path without a Wielandt fallback, solves its 200-node coarse systems on the CPU
/// (below `DEVICE_COARSE_MIN_NODES`) and matches the CPU CMFD eigenpair (20 warm cycles per solve
/// on the CPU).
#[test]
fn gpu_rz_depletion_sequence_matches_cpu_cmfd() {
    let Some(g) = gpu("gpu_rz_depletion_sequence_matches_cpu_cmfd") else {
        return;
    };
    let (nr, nz, ng) = (100_usize, 40_usize, 2_usize);
    let edges = |n: usize| -> Vec<f64> {
        (0..=n)
            .map(|i| 100.0 * usize_to_f64(i) / usize_to_f64(n))
            .collect()
    };
    let (r_edges, z_edges) = (edges(nr), edges(nz));
    let mut regions = Vec::with_capacity(nr * nz);
    for iz in 0..nz {
        for ir in 0..nr {
            let r = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
            let z = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            regions.push(usize::from(!(r < 60.0 && (12.5..87.5).contains(&z))));
        }
    }
    let mesh =
        RzMesh::new(r_edges, z_edges, regions.clone(), BoundaryCond::Vacuum).unwrap();
    let ecfg = eigen_cfg();
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, ecfg);
    let cfg = CmfdConfig {
        spatial_block: 20,
        ..Default::default()
    };
    let tol = test_tol();
    let base = build_xs(&regions, ng, false);
    let sp3 = GpuSp3Solver::new(&g.rt, &g.lib);
    let mut cache = GpuSp3SessionCache::new();
    let mut prev_cpu: Option<(FluxVec, f64)> = None;
    let mut prev_dev: Option<(FluxVec, f64)> = None;
    for step in 0..5_usize {
        let mut xs = base.clone();
        for v in &mut xs.state_nu_sig_f_mut()[0..ng] {
            *v *= 1.0 - 0.002 * usize_to_f64(step);
        }
        let op = fvm.assemble_system(&mesh, &xs).unwrap();
        let guess_cpu = prev_cpu.as_ref().map(|(f, k)| (f, *k));
        let t_cpu = std::time::Instant::now();
        let cpu =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &ecfg, &cfg, &tol, guess_cpu).unwrap();
        let t_cpu = t_cpu.elapsed().as_secs_f64();
        let guess_dev = prev_dev.as_ref().map(|(f, k)| (f, *k));
        let t_dev = std::time::Instant::now();
        let (dev, _) = sp3
            .solve_eigen_cmfd_gpu_cached(
                &mesh, &xs, &op, &ecfg, &cfg, &tol, guess_dev, &mut cache,
            )
            .unwrap();
        let t_dev = t_dev.elapsed().as_secs_f64();
        let stats = cache
            .last_resident_stats()
            .expect("the RZ solve took the resident path");
        let dk = (dev.solution.keff - cpu.solution.keff).abs();
        let df = flux_rel_l2(&dev.solution.flux.0, &cpu.solution.flux.0);
        eprintln!(
            "[gpu-test] rz step {step}: k {:.12} cycles {} vs {} |dk| {dk:.2e} flux {df:.2e} fallbacks {} | device {:.1} ms vs cpu {:.1} ms",
            dev.solution.keff,
            dev.cmfd_cycles,
            cpu.cmfd_cycles,
            stats.wielandt_fallbacks,
            1.0e3 * t_dev,
            1.0e3 * t_cpu
        );
        assert_eq!(
            stats.coarse_outers,
            0,
            "step {step}: the {}-node coarse system belongs on the CPU",
            (nr / 20) * nz
        );
        assert!(dk <= 1.0e-10, "step {step}: |dk| {dk:e}");
        assert!(df <= 1.0e-9, "step {step}: flux rel L2 {df:e}");
        assert_eq!(
            stats.wielandt_fallbacks, 0,
            "step {step}: device Wielandt fallback"
        );
        prev_cpu = Some((cpu.solution.flux, cpu.solution.keff));
        prev_dev = Some((dev.solution.flux, dev.solution.keff));
    }
}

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
        let cpu =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &ecfg, &cfg, &tol, None).unwrap();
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
                    Ok(GpuResidentCmfd::new(
                        &g_ref.rt, &g_ref.lib, cache_ref, op_ref, t, gst_ref,
                    )?
                    .with_device_coarse(device_coarse))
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
                    Ok(GpuResidentCmfd::new(
                        &g_ref.rt, &g_ref.lib, cache_ref, op_ref, t, gst_ref,
                    )?
                    .with_device_coarse(device_coarse))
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
            .solve_eigen_cmfd_gpu_cached(
                &mesh, &xs, &op, &ecfg, &cfg, &tol, None, &mut cache,
            )
            .unwrap();
        assert!(
            (sol.solution.keff - k_cpu).abs() <= 1.0e-9,
            "{label}: entry point k"
        );
        assert!(bytes > 0);
    }
}

// Fault injection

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
    let e =
        CheckedLaunch::new(&stream, &g.lib.cmfd_scale_copy_f64, "cmfd_scale_copy_f64")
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
    let e =
        CheckedLaunch::new(&stream, &g.lib.cmfd_scale_copy_f64, "cmfd_scale_copy_f64")
            .unwrap()
            .int(&n_i)
            .real(&alpha)
            .src_f64(&src, n)
            .dst_f64(&mut dst, n)
            .launch(4, 256);
    assert!(e.is_err(), "wrong argument kinds must be refused");
    // Missing argument.
    let e =
        CheckedLaunch::new(&stream, &g.lib.cmfd_scale_copy_f64, "cmfd_scale_copy_f64")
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

// - structures section                                                               - //

// Device Wielandt solve (the M7b reference eigensolve on the GPU)

/// Worst deviations of the device primitives from the host ones seen by the Wielandt lockstep.
#[derive(Debug, Default)]
struct WielandtLockstepStats {
    /// Element-wise vector primitives and products (`loss`, `fission`, `shifted`, scalings).
    vector: f64,
    /// Reductions, relative to the norms of their operands.
    reduction: f64,
    /// Device sweep relative residual over `max(host relative residual, inner tolerance)`.
    sweep_ratio: f64,
    ops: usize,
    sweeps: usize,
}

/// Runs each primitive of a host-driven generic Wielandt solve on the host backend and on the
/// device, checks the device result, then copies the host result into the device slot so both
/// backends always start the next primitive from the same state. The driver only ever sees host
/// values, so the lockstep solve is the CPU solve bit for bit.
struct WielandtLockstep<'h, 'd> {
    host: atome_neutronics::HostWielandtLinAlg<'h>,
    dev: crate::GpuWielandt<'d>,
    calc: atome_neutronics::HostWielandtLinAlg<'h>,
    n: usize,
    st: WielandtLockstepStats,
}

impl WielandtLockstep<'_, '_> {
    fn pull(&mut self, s: WielandtSlot) -> (Vec<f64>, Vec<f64>) {
        let mut h = vec![0.0_f64; self.n];
        let mut d = vec![0.0_f64; self.n];
        self.host.read(s, &mut h).unwrap();
        self.dev.read(s, &mut d).unwrap();
        (h, d)
    }

    /// Checks slot `s` element-wise against `bound`, then syncs the device to the host.
    fn check_vector(&mut self, what: &str, s: WielandtSlot, bound: f64) {
        let (h, d) = self.pull(s);
        let dev_rel = rel_diff(&d, &h);
        assert!(
            dev_rel <= bound,
            "{what} {s:?}: device deviates by {dev_rel:e} > {bound:e}"
        );
        self.st.vector = self.st.vector.max(dev_rel);
        self.st.ops += 1;
        self.dev.load(s, &h).unwrap();
    }

    fn norm(&mut self, s: WielandtSlot) -> f64 {
        self.host.dot(s, s).unwrap().sqrt()
    }

    fn check_scalar(&mut self, what: &str, host: f64, dev: f64, scale: f64) -> f64 {
        let dev_abs = (host - dev).abs();
        let bound = 1.0e-12 * scale.max(1.0e-300);
        assert!(
            dev_abs <= bound || (host.is_nan() && dev.is_nan()),
            "{what}: device {dev:e} vs host {host:e} (|diff| {dev_abs:e} > {bound:e})"
        );
        self.st.reduction = self.st.reduction.max(dev_abs / scale.max(1.0e-300));
        self.st.ops += 1;
        host
    }

    /// `||rhs - M x|| / ||rhs||` of `x` in slot `x_slot` of `which` (host or device state).
    fn sweep_residual(&mut self, rhs: &[f64], x: &[f64]) -> f64 {
        self.calc.load(WielandtSlot::Phi, x).unwrap();
        self.calc.load(WielandtSlot::Q, rhs).unwrap();
        self.calc
            .loss(WielandtSlot::Phi, WielandtSlot::PhiT)
            .unwrap();
        let r = self
            .calc
            .diff_norm(WielandtSlot::Q, 1.0, WielandtSlot::PhiT)
            .unwrap();
        let b = self
            .calc
            .dot(WielandtSlot::Q, WielandtSlot::Q)
            .unwrap()
            .sqrt();
        r / b.max(1.0e-300)
    }
}

impl WielandtLinAlg for WielandtLockstep<'_, '_> {
    fn operator(&self) -> &MultiGroupOperator {
        self.host.operator()
    }

    fn flat_start(
        &mut self,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.flat_start(dst)?;
        self.dev.flat_start(dst)?;
        self.check_vector("flat_start", dst, 0.0);
        Ok(())
    }

    fn load(
        &mut self,
        dst: WielandtSlot,
        data: &[f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.load(dst, data)?;
        self.dev.load(dst, data)?;
        self.check_vector("load", dst, 0.0);
        Ok(())
    }

    fn read(
        &mut self,
        src: WielandtSlot,
        out: &mut [f64],
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        let mut d = vec![0.0_f64; out.len()];
        self.dev.read(src, &mut d)?;
        self.host.read(src, out)?;
        assert_bits("read", &d, out);
        Ok(())
    }

    fn copy(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.copy(src, dst)?;
        self.dev.copy(src, dst)?;
        self.check_vector("copy", dst, 0.0);
        Ok(())
    }

    fn zero(
        &mut self,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.zero(dst)?;
        self.dev.zero(dst)?;
        self.check_vector("zero", dst, 0.0);
        Ok(())
    }

    fn loss(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.loss(src, dst)?;
        self.dev.loss(src, dst)?;
        self.check_vector("loss", dst, 1.0e-12);
        Ok(())
    }

    fn fission(
        &mut self,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.fission(src, dst)?;
        self.dev.fission(src, dst)?;
        self.check_vector("fission", dst, 1.0e-13);
        Ok(())
    }

    fn shifted(
        &mut self,
        inv_ks: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.shifted(inv_ks, src, dst)?;
        self.dev.shifted(inv_ks, src, dst)?;
        // M src - F src / k_s cancels near the eigenvalue: bound against the unshifted scale.
        let (h, d) = self.pull(dst);
        self.calc.load(WielandtSlot::Phi, &{
            let mut v = vec![0.0_f64; self.n];
            self.host.read(src, &mut v)?;
            v
        })?;
        self.calc.loss(WielandtSlot::Phi, WielandtSlot::PhiT)?;
        let mut m_src = vec![0.0_f64; self.n];
        self.calc.read(WielandtSlot::PhiT, &mut m_src)?;
        let scale = m_src
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
            .max(1.0e-300);
        let dev_abs = d
            .iter()
            .zip(&h)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            dev_abs <= 1.0e-12 * scale,
            "shifted: device deviates by {dev_abs:e} (scale {scale:e})"
        );
        self.st.vector = self.st.vector.max(dev_abs / scale);
        self.st.ops += 1;
        self.dev.load(dst, &h)?;
        Ok(())
    }

    fn sweep(
        &mut self,
        rhs: WielandtSlot,
        start: Option<WielandtSlot>,
        dst: WielandtSlot,
        inner_tol: f64,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.sweep(rhs, start, dst, inner_tol)?;
        self.dev.sweep(rhs, start, dst, inner_tol)?;
        let (h, d) = self.pull(dst);
        let mut b = vec![0.0_f64; self.n];
        self.host.read(rhs, &mut b)?;
        let res_h = self.sweep_residual(&b, &h);
        let res_d = self.sweep_residual(&b, &d);
        let ratio = res_d / res_h.max(inner_tol);
        assert!(
            ratio <= 20.0,
            "sweep (tol {inner_tol:e}): device relative residual {res_d:e} vs host {res_h:e}"
        );
        self.st.sweep_ratio = self.st.sweep_ratio.max(ratio);
        self.st.sweeps += 1;
        self.dev.load(dst, &h)?;
        Ok(())
    }

    fn dot(
        &mut self,
        a: WielandtSlot,
        b: WielandtSlot,
    ) -> Result<f64, atome_neutronics::NeutronicsError> {
        let h = self.host.dot(a, b)?;
        let d = self.dev.dot(a, b)?;
        let scale = self.norm(a) * self.norm(b);
        Ok(self.check_scalar("dot", h, d, scale))
    }

    fn sub_scaled(
        &mut self,
        a: f64,
        x: WielandtSlot,
        y: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.sub_scaled(a, x, y)?;
        self.dev.sub_scaled(a, x, y)?;
        self.check_vector("sub_scaled", y, 0.0);
        Ok(())
    }

    fn add_scaled(
        &mut self,
        a: f64,
        x: WielandtSlot,
        y: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.add_scaled(a, x, y)?;
        self.dev.add_scaled(a, x, y)?;
        self.check_vector("add_scaled", y, 0.0);
        Ok(())
    }

    fn rsub(
        &mut self,
        b: WielandtSlot,
        y: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.rsub(b, y)?;
        self.dev.rsub(b, y)?;
        self.check_vector("rsub", y, 0.0);
        Ok(())
    }

    fn div(
        &mut self,
        d: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.div(d, src, dst)?;
        self.dev.div(d, src, dst)?;
        // The device multiplies by 1/d: one rounding apart.
        self.check_vector("div", dst, 4.0 * f64::EPSILON);
        Ok(())
    }

    fn scale(
        &mut self,
        a: f64,
        src: WielandtSlot,
        dst: WielandtSlot,
    ) -> Result<(), atome_neutronics::NeutronicsError> {
        self.host.scale(a, src, dst)?;
        self.dev.scale(a, src, dst)?;
        self.check_vector("scale", dst, 0.0);
        Ok(())
    }

    fn diff_norm(
        &mut self,
        a: WielandtSlot,
        c: f64,
        b: WielandtSlot,
    ) -> Result<f64, atome_neutronics::NeutronicsError> {
        let h = self.host.diff_norm(a, c, b)?;
        let d = self.dev.diff_norm(a, c, b)?;
        let scale = self.norm(a) + c.abs() * self.norm(b);
        Ok(self.check_scalar("diff_norm", h, d, scale))
    }

    fn normalize(
        &mut self,
        inv: f64,
    ) -> Result<(f64, f64), atome_neutronics::NeutronicsError> {
        let (dphi_h, dq_h) = self.host.normalize(inv)?;
        let (dphi_d, dq_d) = self.dev.normalize(inv)?;
        self.check_vector("normalize phi", WielandtSlot::PhiNext, 0.0);
        self.check_vector("normalize q", WielandtSlot::QNext, 0.0);
        let dphi = self.check_scalar("normalize dphi", dphi_h, dphi_d, 1.0);
        let q_scale = self.norm(WielandtSlot::QNext) + self.norm(WielandtSlot::Q);
        let dq = self.check_scalar("normalize dq", dq_h, dq_d, q_scale);
        Ok((dphi, dq))
    }

    fn swap_next(&mut self) {
        self.host.swap_next();
        self.dev.swap_next();
    }
}

/// The device Wielandt primitives, op by op inside whole solves, against the host backend
/// (forward and adjoint, upscatter, cold and warm): element-wise primitives bit for bit except
/// `div` (one rounding) and the products (`1e-12`), reductions to `1e-12` of their operand norms,
/// sweeps to their inner tolerance; the lockstep solve itself is the CPU solve bit for bit.
#[test]
fn gpu_wielandt_lockstep_matches_host_backend() {
    let Some(g) = gpu("gpu_wielandt_lockstep_matches_host_backend") else {
        return;
    };
    let tol = test_tol();
    for (label, _, _, op, _, ecfg) in small_cores() {
        let cpu = FvmNeutronicsSolver::new(op.mode, ecfg);
        let fwd = cpu.solve_eigenvalue_with_guess(&op, &tol, None).unwrap();
        // A perturbed warm start runs sweeps; the converged start legitimately needs none (its
        // shifted GMRES meets the tolerance before the first iteration), so only the others are
        // required to sweep.
        let mut warm = fwd.flux.clone();
        for (i, v) in warm.0.iter_mut().enumerate() {
            *v *= 1.0 + 0.01 * f64::from(u32::try_from(i % 5).unwrap());
        }
        let cases: [WielandtCase<'_>; 4] = [
            ("cold", false, None, None),
            ("warm", false, Some((&warm, fwd.keff * 1.002)), None),
            ("converged start", false, Some((&fwd.flux, fwd.keff)), None),
            ("adjoint", true, Some((&fwd.flux, fwd.keff)), Some(fwd.keff)),
        ];
        for (what, adjoint, g_arg, k_fwd) in cases {
            let mut cache = GpuSp3SessionCache::new();
            let mut ls = WielandtLockstep {
                host: atome_neutronics::HostWielandtLinAlg::new(&op, adjoint, &ecfg),
                dev: crate::GpuWielandt::new(
                    &g.rt, &g.lib, &mut cache, &op, adjoint, &ecfg,
                )
                .unwrap(),
                calc: atome_neutronics::HostWielandtLinAlg::new(&op, adjoint, &ecfg),
                n: op.total_dof(),
                st: WielandtLockstepStats::default(),
            };
            let (sol, _) = atome_neutronics::wielandt_solve(
                &mut ls, &ecfg, adjoint, &tol, g_arg, k_fwd,
            )
            .unwrap();
            let want = if adjoint {
                cpu.solve_adjoint_with_guess(&op, k_fwd, &tol, g_arg)
                    .unwrap()
            } else {
                cpu.solve_eigenvalue_with_guess(&op, &tol, g_arg).unwrap()
            };
            eprintln!(
                "[gpu-test] wielandt lockstep {label} {what}: {} ops, {} sweeps, worst vector {:.2e} reduction {:.2e} sweep ratio {:.2}",
                ls.st.ops, ls.st.sweeps, ls.st.vector, ls.st.reduction, ls.st.sweep_ratio
            );
            assert_eq!(
                sol.keff.to_bits(),
                want.keff.to_bits(),
                "{label} {what}: keff"
            );
            assert_eq!(sol.flux.0, want.flux.0, "{label} {what}: flux");
            assert!(
                ls.st.ops > ls.st.sweeps,
                "{label} {what}: no primitive compared"
            );
            if what != "converged start" {
                assert!(ls.st.sweeps > 0, "{label} {what}: no sweep compared");
            }
        }
    }
}

/// `(label, adjoint, guess, keff_fwd)` of one end-to-end device Wielandt case.
type WielandtCase<'a> = (
    &'a str,
    bool,
    Option<(&'a atome_data::FluxVec, f64)>,
    Option<f64>,
);

/// End-to-end device Wielandt solves against the CPU Wielandt solve: forward (cold and warm) and
/// adjoint, with upscatter, and a core large enough for grid-stride reductions.
#[test]
fn gpu_wielandt_solves_match_cpu_wielandt() {
    let Some(g) = gpu("gpu_wielandt_solves_match_cpu_wielandt") else {
        return;
    };
    let mut cores = small_cores();
    cores.push(core(false, 9, 1, 16, 5, false));
    let tol = test_tol();
    let sp3 = GpuSp3Solver::new(&g.rt, &g.lib);
    for (label, _, _, op, _, ecfg) in cores {
        let cpu = FvmNeutronicsSolver::new(op.mode, ecfg);
        let (fwd, prof) = cpu.solve_eigenvalue_profiled(&op, &tol).unwrap();
        let adj = cpu
            .solve_adjoint_with_guess(
                &op,
                Some(fwd.keff),
                &tol,
                Some((&fwd.flux, fwd.keff)),
            )
            .unwrap();
        let mut warm_guess = fwd.flux.clone();
        for (i, v) in warm_guess.0.iter_mut().enumerate() {
            *v *= 1.0 + 0.01 * f64::from(u32::try_from(i % 5).unwrap());
        }
        let mut cache = GpuSp3SessionCache::new();
        let cases: [WielandtCase<'_>; 3] = [
            ("forward", false, None, None),
            ("warm", false, Some((&warm_guess, fwd.keff * 1.002)), None),
            ("adjoint", true, Some((&fwd.flux, fwd.keff)), Some(fwd.keff)),
        ];
        for (what, adjoint, guess, k_fwd) in cases {
            let (sol, st, gst) = sp3
                .solve_wielandt_gpu_cached(
                    &op, &ecfg, adjoint, &tol, guess, k_fwd, &mut cache,
                )
                .unwrap();
            let want = if adjoint { &adj } else { &fwd };
            let dk = (sol.keff - want.keff).abs();
            let df = flux_rel_l2(&sol.flux.0, &want.flux.0);
            eprintln!(
                "[gpu-test] wielandt e2e {label} {what}: outers {} vs {} (gmres {}, backoffs {}) sweeps {} vs {} |dk| {dk:.2e} flux {df:.2e} residual {:.2e}",
                sol.outer_iters,
                want.outer_iters,
                st.gmres_iters,
                st.shift_backoffs,
                gst.group_sweeps,
                prof.group_sweeps,
                sol.residual
            );
            let (k_bound, f_bound) = if adjoint {
                (1.0e-9, 1.0e-7)
            } else {
                (1.0e-10, 1.0e-8)
            };
            assert!(dk <= k_bound, "{label} {what}: |dk| {dk:e}");
            assert!(df <= f_bound, "{label} {what}: flux rel L2 {df:e}");
            assert!(
                sol.residual <= 10.0 * tol.fiss_tol,
                "{label} {what}: residual"
            );
            assert!(gst.group_sweeps > 0 && gst.bytes_moved > 0);
        }
    }
}

/// Inputs the device Wielandt solve must refuse, and the CPU's failure modes reproduced.
#[test]
fn gpu_wielandt_rejects_bad_inputs() {
    let Some(g) = gpu("gpu_wielandt_rejects_bad_inputs") else {
        return;
    };
    let tol = test_tol();
    let sp3 = GpuSp3Solver::new(&g.rt, &g.lib);
    let (_, mesh, xs, op, _, ecfg) = core(false, 2, 1, 4, 2, false);
    let cpu_err = |op: &MultiGroupOperator, cfg: &EigenConfig, tol: &EigenTol| {
        FvmNeutronicsSolver::new(op.mode, *cfg)
            .solve_eigenvalue(op, tol)
            .unwrap_err()
    };
    let dev_err = |op: &MultiGroupOperator, cfg: &EigenConfig, tol: &EigenTol| {
        let mut cache = GpuSp3SessionCache::new();
        sp3.solve_wielandt_gpu_cached(op, cfg, false, tol, None, None, &mut cache)
            .unwrap_err()
    };

    // A P1 operator is not a device operator.
    let p1 = FvmNeutronicsSolver::new(TransportMode::DiffusionP1, ecfg)
        .assemble_system(&mesh, &xs)
        .unwrap();
    let e = dev_err(&p1, &ecfg, &tol);
    assert!(format!("{e:?}").contains("SP3 operators only"), "{e:?}");

    // The CPU's failures, message for message.
    let bad_tol = EigenTol {
        fiss_tol: -1.0,
        ..tol
    };
    let one_outer = EigenConfig {
        max_outer: 1,
        ..ecfg
    };
    let mut dead = op.clone();
    dead.nu_sig_f.fill(0.0);
    let (_, _, _, up_op, _, up_cfg) = core(false, 3, 1, 6, 4, true);
    let no_up = EigenConfig {
        allow_upscatter: false,
        ..up_cfg
    };
    for (what, o, c, t) in [
        ("invalid tolerance", &op, ecfg, bad_tol),
        ("one outer iteration", &op, one_outer, tol),
        ("non-fissile core", &dead, ecfg, tol),
        ("disallowed upscatter", &up_op, no_up, tol),
    ] {
        let want = cpu_err(o, &c, &t);
        let got = dev_err(o, &c, &t);
        eprintln!("[gpu-test] wielandt refuses {what}: {got:?}");
        // Same variant and message; the non-convergence message ends with the device's own last
        // k, which differs from the CPU's in the last digits (different inner preconditioner).
        let stem = |e: &dyn std::fmt::Debug| {
            let m = format!("{e:?}");
            m.split(" (last k=").next().unwrap_or_default().to_owned()
        };
        let got_inner: &dyn std::fmt::Debug = match &got {
            crate::CudaError::Neutronics(inner) => inner,
            other => other,
        };
        assert_eq!(stem(got_inner), stem(&want), "{what}");
    }

    // A non-finite or non-positive guess falls back to the flat start: the cold solve exactly.
    let mut cache = GpuSp3SessionCache::new();
    let (cold, _, _) = sp3
        .solve_wielandt_gpu_cached(&op, &ecfg, false, &tol, None, None, &mut cache)
        .unwrap();
    let mut nan_flux = cold.flux.clone();
    nan_flux.0[1] = f64::NAN;
    for guess in [(&nan_flux, cold.keff), (&cold.flux, 0.0)] {
        let (sol, _, _) = sp3
            .solve_wielandt_gpu_cached(
                &op,
                &ecfg,
                false,
                &tol,
                Some(guess),
                None,
                &mut cache,
            )
            .unwrap();
        assert_eq!(sol.keff.to_bits(), cold.keff.to_bits());
        assert_eq!(sol.flux.0, cold.flux.0);
    }

    // Misused primitives: aliased slots, wrong lengths, a NaN right-hand side.
    let mut cache = GpuSp3SessionCache::new();
    let mut dev =
        crate::GpuWielandt::new(&g.rt, &g.lib, &mut cache, &op, false, &ecfg).unwrap();
    let n = op.total_dof();
    assert!(dev.loss(WielandtSlot::Phi, WielandtSlot::Phi).is_err());
    assert!(dev.fission(WielandtSlot::Q, WielandtSlot::Q).is_err());
    assert!(dev.load(WielandtSlot::Phi, &vec![1.0; n - 1]).is_err());
    assert!(dev.read(WielandtSlot::Phi, &mut vec![0.0; n + 1]).is_err());
    let mut rhs = vec![1.0_f64; n];
    rhs[n / 2] = f64::NAN;
    dev.load(WielandtSlot::Rhs, &rhs).unwrap();
    let e = dev
        .sweep(WielandtSlot::Rhs, None, WielandtSlot::PhiT, 1.0e-8)
        .unwrap_err();
    assert!(format!("{e:?}").contains("non-finite"), "{e:?}");
    // A zero right-hand side gives a zero sweep without touching the device solver.
    dev.zero(WielandtSlot::Rhs).unwrap();
    dev.load(WielandtSlot::PhiT, &vec![3.0; n]).unwrap();
    dev.sweep(WielandtSlot::Rhs, None, WielandtSlot::PhiT, 1.0e-8)
        .unwrap();
    let mut out = vec![1.0_f64; n];
    dev.read(WielandtSlot::PhiT, &mut out).unwrap();
    assert!(out.iter().all(|&v| v == 0.0));
}

// - functions section                                                                - //

// NEM accelerator 1G eigensolves on the device

/// The NEM NLI cycles' cell-level 1G CMFD eigensolves on the device give the NEM solve of the host
/// mirror bit for bit (the device coarse primitives equal `HostCoarseLinAlg`), hence the CPU
/// nodal eigenpair; the device solver keeps its buffers across cycles and meshes.
#[test]
fn gpu_nem_coarse_offload_matches_host_mirror_bitwise() {
    use atome_neutronics::{
        HostCoarseEigen, TransverseLeakageOrder, TrigonalNemConfig, TrigonalNemSolver,
    };
    let Some(g) = gpu("gpu_nem_coarse_offload_matches_host_mirror_bitwise") else {
        return;
    };
    let tol = EigenTol::verification();
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode: TransportMode::TransportSp3,
        tl_order: TransverseLeakageOrder::Quadratic,
        d_hat_tol: 1.0e-10,
        ..Default::default()
    });
    let mut dev = crate::GpuCoarseEigen::new(&g.rt, &g.lib);
    for (label, mesh, xs, _, _, _) in [
        core(false, 2, 1, 6, 2, false),
        core(false, 3, 2, 8, 2, false),
        core(false, 4, 1, 10, 3, false),
    ] {
        let mut host = HostCoarseEigen::default();
        let h = nem
            .solve_eigenvalue_offload(&mesh, &xs, &tol, None, Some(&mut host))
            .unwrap();
        let before = dev.stats;
        let d = nem
            .solve_eigenvalue_offload(&mesh, &xs, &tol, None, Some(&mut dev))
            .unwrap();
        let cpu = nem.solve_eigenvalue(&mesh, &xs, &tol).unwrap();
        let dk = (d.keff - cpu.keff).abs();
        let df = flux_rel_l2(&d.flux.0, &cpu.flux.0);
        eprintln!(
            "[gpu-test] nem offload {label}: k {:.12} |dk| vs cpu {dk:.2e} flux {df:.2e} outers {} | device solves {} solved {} failed {} bicgstab {}",
            d.keff,
            d.outer_iters,
            dev.stats.solves - before.solves,
            dev.stats.solved - before.solved,
            dev.stats.failed - before.failed,
            dev.stats.inner_iters - before.inner_iters
        );
        assert_eq!(d.keff.to_bits(), h.keff.to_bits(), "{label}: k");
        assert_eq!(d.flux.0, h.flux.0, "{label}: flux");
        assert_eq!(d.outer_iters, h.outer_iters, "{label}: outers");
        assert_eq!(
            dev.stats.solved - before.solved,
            host.solved,
            "{label}: solved"
        );
        assert_eq!(
            dev.stats.failed - before.failed,
            host.failed,
            "{label}: failed"
        );
        assert_eq!(
            dev.stats.inner_iters - before.inner_iters,
            host.inner_iters,
            "{label}: BiCGSTAB iterations"
        );
        assert!(host.solved > 0, "{label}: offload unused");
        assert!(dk <= 1.0e-9, "{label}: |dk| {dk:e}");
        assert!(df <= 1.0e-7, "{label}: flux rel L2 {df:e}");
    }
}

/// A stalled resident solve (CMFD capped at two cycles) finishes with the device Wielandt solve
/// on the backend's own session instead of the CPU fallback, and lands on the CPU fallback's
/// eigenpair: forward and adjoint, with upscatter and a cell-level core.
#[test]
fn gpu_resident_wielandt_fallback_matches_cpu_fallback() {
    let Some(g) = gpu("gpu_resident_wielandt_fallback_matches_cpu_fallback") else {
        return;
    };
    let tol = test_tol();
    for (label, mesh, xs, op, cfg, ecfg) in small_cores() {
        let capped = CmfdConfig {
            max_cycles: 2,
            allow_wielandt_fallback: true,
            ..cfg
        };
        let cpu =
            solve_eigenvalue_cmfd(&mesh, &xs, &op, &ecfg, &capped, &tol, None).unwrap();
        let k = cpu.solution.keff;
        let guess = Some((&cpu.solution.flux, k));
        let cpu_adj =
            solve_adjoint_cmfd(&mesh, &xs, &op, &ecfg, &capped, &tol, Some(k), guess)
                .unwrap();
        let mut cache = GpuSp3SessionCache::new();
        let mut gst = ResidentGpuStats::default();
        let (g_ref, op_ref) = (&g, &op);
        let (cache_ref, gst_ref) = (&mut cache, &mut gst);
        let dev = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &ecfg,
            &capped,
            &tol,
            None,
            move |t| {
                GpuResidentCmfd::new(&g_ref.rt, &g_ref.lib, cache_ref, op_ref, t, gst_ref)
                    .map_err(Into::into)
            },
        )
        .unwrap();
        let mut gst_adj = ResidentGpuStats::default();
        let (cache_ref, gst_ref) = (&mut cache, &mut gst_adj);
        let dev_adj = solve_adjoint_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &ecfg,
            &capped,
            &tol,
            Some(k),
            guess,
            move |t| {
                GpuResidentCmfd::new(&g_ref.rt, &g_ref.lib, cache_ref, op_ref, t, gst_ref)
                    .map_err(Into::into)
            },
        )
        .unwrap();
        let dk = (dev.solution.keff - k).abs();
        let df = flux_rel_l2(&dev.solution.flux.0, &cpu.solution.flux.0);
        let dk_a = (dev_adj.solution.keff - cpu_adj.solution.keff).abs();
        let df_a = flux_rel_l2(&dev_adj.solution.flux.0, &cpu_adj.solution.flux.0);
        eprintln!(
            "[gpu-test] resident fallback {label}: device fallbacks {}+{} ({:.1} ms) |dk| {dk:.2e} flux {df:.2e} adjoint |dk| {dk_a:.2e} flux {df_a:.2e}",
            gst.wielandt_fallbacks,
            gst_adj.wielandt_fallbacks,
            atome_kernel::cast::u64_to_f64(gst.fallback_ns + gst_adj.fallback_ns)
                * 1.0e-6
        );
        assert_eq!(
            gst.wielandt_fallbacks, 1,
            "{label}: forward device fallback"
        );
        assert_eq!(
            gst_adj.wielandt_fallbacks, 1,
            "{label}: adjoint device fallback"
        );
        assert_eq!(dev.cmfd_cycles, 2, "{label}: cycles before the fallback");
        assert!(
            dk <= 1.0e-10 && df <= 1.0e-8,
            "{label}: |dk| {dk:e} flux {df:e}"
        );
        assert!(
            dk_a <= 1.0e-9 && df_a <= 1.0e-7,
            "{label}: adjoint |dk| {dk_a:e} flux {df_a:e}"
        );
    }
}

/// M8c Phase 2 on the device: a batch of perturbed `RZ` replicas (cold and warm lanes) solved by
/// the lockstep batched driver on `GpuBatchedResidentCmfd` (lane-batched PCG). Every lane matches
/// its single-lane device resident solve (same cycles, |Δk| <= 1e-12; reported bit for bit) and
/// the CPU batched reference (the M8c parity gate, |Δk| <= 1e-10).
#[test]
fn gpu_batched_lanes_match_single_lane_device_solves() {
    let Some(g) = gpu("gpu_batched_lanes_match_single_lane_device_solves") else {
        return;
    };
    let (nr, nz, ng) = (100_usize, 40_usize, 2_usize);
    let edges = |n: usize| -> Vec<f64> {
        (0..=n)
            .map(|i| 100.0 * usize_to_f64(i) / usize_to_f64(n))
            .collect()
    };
    let (r_edges, z_edges) = (edges(nr), edges(nz));
    let mut regions = Vec::with_capacity(nr * nz);
    for iz in 0..nz {
        for ir in 0..nr {
            let r = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
            let z = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            regions.push(usize::from(!(r < 60.0 && (12.5..87.5).contains(&z))));
        }
    }
    let mesh =
        RzMesh::new(r_edges, z_edges, regions.clone(), BoundaryCond::Vacuum).unwrap();
    let ecfg = eigen_cfg();
    let fvm = FvmNeutronicsSolver::new(TransportMode::TransportSp3, ecfg);
    let cfg = CmfdConfig {
        spatial_block: 20,
        ..Default::default()
    };
    let tol = test_tol();
    let base = build_xs(&regions, ng, false);
    let lanes = 6_usize;
    let xs: Vec<MacroXsField> = (0..lanes)
        .map(|l| {
            let mut x = base.clone();
            for v in &mut x.state_nu_sig_f_mut()[0..ng] {
                *v *= 1.0 - 0.004 * usize_to_f64(l);
            }
            x
        })
        .collect();
    let ops: Vec<MultiGroupOperator> = xs
        .iter()
        .map(|x| fvm.assemble_system(&mesh, x).unwrap())
        .collect();
    let warm =
        solve_eigenvalue_cmfd(&mesh, &xs[0], &ops[0], &ecfg, &cfg, &tol, None).unwrap();
    let guess: Option<(&FluxVec, f64)> = Some((&warm.solution.flux, warm.solution.keff));
    let members: Vec<BatchMember<'_>> = (0..lanes)
        .map(|l| BatchMember {
            xs: &xs[l],
            op: &ops[l],
            guess: if l % 2 == 1 { guess } else { None },
        })
        .collect();
    let mut caches: Vec<GpuSp3SessionCache> =
        (0..lanes).map(|_| GpuSp3SessionCache::new()).collect();
    let mut stats = vec![ResidentGpuStats::default(); lanes];
    let t0 = std::time::Instant::now();
    let batched = solve_eigenvalue_cmfd_resident_batched(
        &mesh,
        &members,
        &ecfg,
        &cfg,
        &tol,
        |o, t| {
            GpuBatchedResidentCmfd::new(&g.rt, &g.lib, &mut caches, &mut stats, o, t)
                .map_err(Into::into)
        },
    )
    .unwrap();
    let t_batched = t0.elapsed().as_secs_f64();
    let host = solve_eigenvalue_cmfd_resident_batched(
        &mesh,
        &members,
        &ecfg,
        &cfg,
        &tol,
        |o, t| Ok(HostBatchedBackend::new(o, t)),
    )
    .unwrap();
    let mut t_single = 0.0_f64;
    for (l, m) in members.iter().enumerate() {
        let got = batched[l].as_ref().unwrap();
        let mut cache = GpuSp3SessionCache::new();
        let mut st = ResidentGpuStats::default();
        let t1 = std::time::Instant::now();
        let single = solve_eigenvalue_cmfd_resident(
            &mesh,
            m.xs,
            m.op,
            &ecfg,
            &cfg,
            &tol,
            m.guess,
            |t| {
                Ok(
                    GpuResidentCmfd::new(&g.rt, &g.lib, &mut cache, m.op, t, &mut st)?
                        .with_device_coarse(false),
                )
            },
        )
        .unwrap();
        t_single += t1.elapsed().as_secs_f64();
        let cpu = host[l].as_ref().unwrap();
        let dk = (got.solution.keff - single.solution.keff).abs();
        let df = flux_rel_l2(&got.solution.flux.0, &single.solution.flux.0);
        let dk_cpu = (got.solution.keff - cpu.solution.keff).abs();
        let bits = got.solution.keff.to_bits() == single.solution.keff.to_bits()
            && got.solution.flux.0 == single.solution.flux.0;
        eprintln!(
            "[gpu-test] batched lane {l} ({}): k {:.12} cycles {} vs {} | vs single device |dk| {dk:.2e} flux {df:.2e} bit-identical {bits} | vs CPU batched |dk| {dk_cpu:.2e}",
            if m.guess.is_some() { "warm" } else { "cold" },
            got.solution.keff,
            got.cmfd_cycles,
            single.cmfd_cycles
        );
        assert_eq!(got.cmfd_cycles, single.cmfd_cycles, "lane {l} cycles");
        assert!(
            dk <= 1.0e-12 && df <= 1.0e-10,
            "lane {l}: |dk| {dk:e} flux {df:e}"
        );
        assert!(dk_cpu <= 1.0e-10, "lane {l}: parity gate |dk| {dk_cpu:e}");
    }
    eprintln!(
        "[gpu-test] batched {lanes} lanes in {:.1} ms vs {:.1} ms one by one",
        1.0e3 * t_batched,
        1.0e3 * t_single
    );
}

#[test]
fn gpu_atg_ozaki_tiled_matches_fp64_and_host_bitwise() {
    use crate::{AtgGemmMode, GpuAtgInt8Engine, build_deterministic_gemm_inputs};
    use atome_neutronics::atg::{
        PackedOzakiMatrix, ozaki_gemm_packed_cpu_ref, rel_l2_err,
    };

    let Some(g) = gpu("gpu_atg_ozaki_tiled_matches_fp64_and_host_bitwise") else {
        return;
    };
    let eng = GpuAtgInt8Engine::new(&g.rt, &g.lib);
    for (batch, m, n, k) in [(2_usize, 33, 33, 33), (2, 64, 64, 64), (2, 37, 29, 51)] {
        let (a_host, b_t_host) = build_deterministic_gemm_inputs(batch, m, n, k);
        let (fp64_c, fp64_cert) = eng
            .gemm_batched_f64(
                batch,
                m,
                n,
                k,
                &a_host,
                &b_t_host,
                1.0e-15,
                AtgGemmMode::NativeFp64,
            )
            .unwrap();
        assert_eq!(fp64_cert.mode, AtgGemmMode::NativeFp64);

        for (target_tol, expected_s, max_err) in [
            (1.0e-8, 4_usize, 1.0e-7),
            (1.0e-12, 6, 1.0e-11),
            (1.0e-15, 8, 1.0e-14),
        ] {
            let (dev_c, cert) = eng
                .gemm_batched_f64(
                    batch,
                    m,
                    n,
                    k,
                    &a_host,
                    &b_t_host,
                    target_tol,
                    AtgGemmMode::OzakiTiled,
                )
                .unwrap();
            assert_eq!(cert.mode, AtgGemmMode::OzakiTiled);
            assert_eq!(cert.n_slices, expected_s);
            assert!(cert.wraparound_free);

            let mut host_c = Vec::with_capacity(batch * m * n);
            let mut host_max_acc = 0_i64;
            for b in 0..batch {
                let pa = PackedOzakiMatrix::from_row_major_f64(
                    &a_host[b * m * k..(b + 1) * m * k],
                    m,
                    k,
                    expected_s,
                )
                .unwrap();
                let pb = PackedOzakiMatrix::from_row_major_f64(
                    &b_t_host[b * n * k..(b + 1) * n * k],
                    n,
                    k,
                    expected_s,
                )
                .unwrap();
                let (hc, hacc) = ozaki_gemm_packed_cpu_ref(&pa, &pb, expected_s).unwrap();
                host_c.extend_from_slice(&hc);
                host_max_acc = host_max_acc.max(hacc);
            }
            assert_bits(
                &format!("gpu_atg_tiled_{m}x{n}x{k}_s{expected_s}"),
                &dev_c,
                &host_c,
            );
            assert_eq!(cert.max_abs_i64_acc, host_max_acc);
            let err = rel_l2_err(&fp64_c, &dev_c);
            assert!(err < max_err, "{m}x{n}x{k} S={expected_s}: err={err:.3e}");
            eprintln!(
                "[gpu-test] atg_ozaki_tiled {m}x{n}x{k} S={expected_s}: BIT-EXACT vs host | err vs fp64 = {err:.3e}"
            );
        }
    }
}

#[test]
fn gpu_shared_base_batched_matches_single_lane() {
    let Some(g) = gpu("gpu_shared_base_batched_matches_single_lane") else {
        return;
    };
    let coords = hex_ring_coords(3);
    let n_hex = coords.len();
    let (nz, ng) = (4_usize, 3_usize);
    let cph = 6_usize;
    let reg_2d = vec![0_usize; n_hex];
    let z_edges: Vec<f64> = (0..=nz)
        .map(|k| 100.0 * usize_to_f64(k) / usize_to_f64(nz))
        .collect();
    let reg_3d = vec![0_usize; nz * n_hex * cph];
    let base = Hex2dMesh::new(
        &coords,
        &reg_2d,
        17.90,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let mesh = HexZMesh::new(base, z_edges, Some(reg_3d), BoundaryCond::Vacuum).unwrap();
    let pattern = atome_neutronics::MeshSparsityPattern::build(&mesh).unwrap();
    let nc = atome_mesh::GeometryEngine::num_cells(&mesh);

    let make_xs = |rod_layers: usize| -> MacroXsField {
        let mut regs = vec![0_usize; nc];
        for iz in 0..rod_layers.min(nz) {
            for s in 0..cph {
                regs[iz * n_hex * cph + s] = 1;
            }
        }
        build_xs(&regs, ng, false)
    };
    let lanes = 5_usize;
    let xs: Vec<MacroXsField> = (0..lanes).map(make_xs).collect();
    let ops: Vec<MultiGroupOperator> = xs
        .iter()
        .map(|x| {
            MultiGroupOperator::assemble_steady_compact_with_pattern(
                &mesh,
                x,
                PrecondKind::BlockJacobi,
                &pattern,
            )
            .unwrap()
        })
        .collect();
    let op_refs: Vec<&MultiGroupOperator> = ops.iter().collect();
    let map = crate::sp3_gpu::build_shared_base_pert_map(&op_refs, false)
        .expect("single-assembly rod sweep must activate shared-base overlay");
    assert!(map.n_pert() > 0 && map.n_pert() * 4 <= nc);

    let ecfg = EigenConfig {
        precond: PrecondKind::BlockJacobi,
        ..eigen_cfg()
    };
    let cfg = CmfdConfig {
        spatial_block: cph,
        ..Default::default()
    };
    let tol = test_tol();
    let members: Vec<BatchMember<'_>> = (0..lanes)
        .map(|l| BatchMember {
            xs: &xs[l],
            op: &ops[l],
            guess: None,
        })
        .collect();
    let mut caches: Vec<GpuSp3SessionCache> =
        (0..lanes).map(|_| GpuSp3SessionCache::new()).collect();
    let mut stats = vec![ResidentGpuStats::default(); lanes];
    let batched = solve_eigenvalue_cmfd_resident_batched(
        &mesh,
        &members,
        &ecfg,
        &cfg,
        &tol,
        |o, t| {
            GpuBatchedResidentCmfd::new(&g.rt, &g.lib, &mut caches, &mut stats, o, t)
                .map_err(Into::into)
        },
    )
    .unwrap();
    let sp3 = GpuSp3Solver::new(&g.rt, &g.lib);
    for (l, b_res) in batched.into_iter().enumerate() {
        let b = b_res.unwrap();
        let mut c_single = GpuSp3SessionCache::new();
        let (s, _) = sp3
            .solve_eigen_cmfd_gpu_cached(
                &mesh,
                &xs[l],
                &ops[l],
                &ecfg,
                &cfg,
                &tol,
                None,
                &mut c_single,
            )
            .unwrap();
        let dk = (b.solution.keff - s.solution.keff).abs();
        let df = rel_diff(&b.solution.flux.0, &s.solution.flux.0);
        assert!(
            dk <= 1.0e-12 && df <= 1.0e-11,
            "shared-base lane {l}: dk={dk:.2e} df={df:.2e}"
        );
    }
    // Two-batch `new_from_shared_base_xs` parity check (Batch 2 reuses `caches[0]` with xs[1] != xs[0]).
    let mut xs_caches: Vec<GpuSp3SessionCache> =
        (0..3).map(|_| GpuSp3SessionCache::new()).collect();
    let mut xs_stats = vec![ResidentGpuStats::default(); 3];
    let b1_idx = [0_usize, 2, 4];
    let b1_xs: Vec<&MacroXsField> = b1_idx.iter().map(|&i| &xs[i]).collect();
    let b1_g = vec![None; b1_idx.len()];
    let (b1_res, _) =
        atome_neutronics::solve_eigenvalue_cmfd_resident_batched_shared_base(
            &mesh,
            &xs[0],
            &ops[0],
            &b1_xs,
            &b1_g,
            &ecfg,
            &cfg,
            &tol,
            |tables| {
                GpuBatchedResidentCmfd::new_from_shared_base_xs(
                    &g.rt,
                    &g.lib,
                    &mut xs_caches,
                    &mut xs_stats,
                    &mesh,
                    &xs[0],
                    &ops[0],
                    &pattern,
                    &b1_xs,
                    tables,
                    false,
                )
                .map_err(Into::into)
            },
            |k| {
                MultiGroupOperator::assemble_with_pattern(
                    TransportMode::TransportSp3,
                    &mesh,
                    &xs[b1_idx[k]],
                    PrecondKind::BlockJacobi,
                    &pattern,
                )
            },
        )
        .unwrap();
    let b2_idx = [1_usize, 3];
    let b2_xs: Vec<&MacroXsField> = b2_idx.iter().map(|&i| &xs[i]).collect();
    let b2_g = vec![None; b2_idx.len()];
    let (b2_res, _) =
        atome_neutronics::solve_eigenvalue_cmfd_resident_batched_shared_base(
            &mesh,
            &xs[0],
            &ops[0],
            &b2_xs,
            &b2_g,
            &ecfg,
            &cfg,
            &tol,
            |tables| {
                GpuBatchedResidentCmfd::new_from_shared_base_xs(
                    &g.rt,
                    &g.lib,
                    &mut xs_caches[..2],
                    &mut xs_stats[..2],
                    &mesh,
                    &xs[0],
                    &ops[0],
                    &pattern,
                    &b2_xs,
                    tables,
                    true,
                )
                .map_err(Into::into)
            },
            |k| {
                MultiGroupOperator::assemble_with_pattern(
                    TransportMode::TransportSp3,
                    &mesh,
                    &xs[b2_idx[k]],
                    PrecondKind::BlockJacobi,
                    &pattern,
                )
            },
        )
        .unwrap();
    for (&l, res) in b1_idx
        .iter()
        .chain(&b2_idx)
        .zip(b1_res.into_iter().chain(b2_res))
    {
        let b = res.unwrap();
        let mut c_single = GpuSp3SessionCache::new();
        let (s, _) = sp3
            .solve_eigen_cmfd_gpu_cached(
                &mesh,
                &xs[l],
                &ops[l],
                &ecfg,
                &cfg,
                &tol,
                None,
                &mut c_single,
            )
            .unwrap();
        let dk = (b.solution.keff - s.solution.keff).abs();
        let df = rel_diff(&b.solution.flux.0, &s.solution.flux.0);
        assert!(
            dk <= 1.0e-12 && df <= 1.0e-11,
            "shared-base xs lane {l}: dk={dk:.2e} df={df:.2e}"
        );
    }
    eprintln!(
        "[gpu-test] shared-base K=4 compact batched ({lanes} lanes, n_pert={}/{nc}): matches single-lane <= 1e-12",
        map.n_pert()
    );
}

#[test]
fn gpu_batched_device_coarse_matches_single_lane() {
    let Some(g) = gpu("gpu_batched_device_coarse_matches_single_lane") else {
        return;
    };
    let coords = hex_ring_coords(3);
    let n_hex = coords.len();
    let (nz, ng, cph) = (4_usize, 3_usize, 6_usize);
    let z_edges: Vec<f64> = (0..=nz)
        .map(|k| 100.0 * usize_to_f64(k) / usize_to_f64(nz))
        .collect();
    let base = Hex2dMesh::new(
        &coords,
        &vec![0_usize; n_hex],
        17.90,
        HexSubdivision::Tri(1),
        None,
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let mesh = HexZMesh::new(
        base,
        z_edges,
        Some(vec![0_usize; nz * n_hex * cph]),
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let pattern = atome_neutronics::MeshSparsityPattern::build(&mesh).unwrap();
    let nc = atome_mesh::GeometryEngine::num_cells(&mesh);
    let lanes = 5_usize;
    let xs: Vec<MacroXsField> = (0..lanes)
        .map(|rod_layers| {
            let mut regs = vec![0_usize; nc];
            for iz in 0..rod_layers.min(nz) {
                for s in 0..cph {
                    regs[iz * n_hex * cph + s] = 1;
                }
            }
            build_xs(&regs, ng, false)
        })
        .collect();
    let base_op = MultiGroupOperator::assemble_steady_compact_with_pattern(
        &mesh,
        &xs[0],
        PrecondKind::BlockJacobi,
        &pattern,
    )
    .unwrap();
    let ecfg = EigenConfig {
        precond: PrecondKind::BlockJacobi,
        ..eigen_cfg()
    };
    let cfg = CmfdConfig {
        spatial_block: cph,
        ..Default::default()
    };
    let tol = test_tol();
    let xs_refs: Vec<&MacroXsField> = xs.iter().collect();
    let guesses = vec![None; lanes];
    let mut xs_caches: Vec<GpuSp3SessionCache> =
        (0..lanes).map(|_| GpuSp3SessionCache::new()).collect();
    let mut xs_stats = vec![ResidentGpuStats::default(); lanes];
    let (batched, _) =
        atome_neutronics::solve_eigenvalue_cmfd_resident_batched_shared_base(
            &mesh,
            &xs[0],
            &base_op,
            &xs_refs,
            &guesses,
            &ecfg,
            &cfg,
            &tol,
            |tables| {
                GpuBatchedResidentCmfd::new_from_shared_base_xs(
                    &g.rt,
                    &g.lib,
                    &mut xs_caches,
                    &mut xs_stats,
                    &mesh,
                    &xs[0],
                    &base_op,
                    &pattern,
                    &xs_refs,
                    tables,
                    false,
                )
                .map(|b| b.with_device_coarse(true))
                .map_err(Into::into)
            },
            |l| {
                MultiGroupOperator::assemble_with_pattern(
                    TransportMode::TransportSp3,
                    &mesh,
                    &xs[l],
                    PrecondKind::BlockJacobi,
                    &pattern,
                )
            },
        )
        .unwrap();
    for (l, res) in batched.into_iter().enumerate() {
        let b = res.unwrap();
        let op_l = MultiGroupOperator::assemble_steady_compact_with_pattern(
            &mesh,
            &xs[l],
            PrecondKind::BlockJacobi,
            &pattern,
        )
        .unwrap();
        let mut c_single = GpuSp3SessionCache::new();
        let mut st_single = ResidentGpuStats::default();
        let s = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs[l],
            &op_l,
            &ecfg,
            &cfg,
            &tol,
            None,
            |t| {
                Ok(GpuResidentCmfd::new(
                    &g.rt,
                    &g.lib,
                    &mut c_single,
                    &op_l,
                    t,
                    &mut st_single,
                )?
                .with_device_coarse(true))
            },
        )
        .unwrap();
        let dk = (b.solution.keff - s.solution.keff).abs();
        let df = rel_diff(&b.solution.flux.0, &s.solution.flux.0);
        assert_eq!(
            b.cmfd_cycles, s.cmfd_cycles,
            "device coarse lane {l} cycles"
        );
        assert!(
            dk <= 1.0e-12 && df <= 1.0e-11,
            "device coarse lane {l}: dk={dk:.2e} df={df:.2e}"
        );
        assert!(
            xs_stats[l].coarse_outers > 0 && xs_stats[l].coarse_inner_iters > 0,
            "device coarse lane {l} did not execute GPU coarse solves: {:?}",
            xs_stats[l]
        );
    }
    eprintln!(
        "[gpu-test] batched multi-stream device coarse ({lanes} lanes): matches single-lane <= 1e-12"
    );
}

#[test]
fn gpu_space_time_linear_matches_cpu() {
    use atome_data::DecayHeatMetadata;
    use atome_neutronics::{
        IrradiationHistory, SpaceTimeLinearBackend, TransientConfig, TransientState,
        exp_diff_weights,
    };
    let Some(g) = gpu("gpu_space_time_linear_matches_cpu") else {
        return;
    };
    let (label, mesh, xs, op, _cfg, ecfg) = core(false, 2, 1, 4, 3, false);
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 1.0e-8,
        fiss_tol: 1.0e-9,
        inner_floor: 1.0e-10,
    };
    let cmfd_cfg = CmfdConfig {
        spatial_block: 6,
        ..Default::default()
    };
    let fwd =
        solve_eigenvalue_cmfd(&mesh, &xs, &op, &ecfg, &cmfd_cfg, &tol, None).unwrap();
    let adj = atome_neutronics::solve_adjoint_cmfd(
        &mesh,
        &xs,
        &op,
        &ecfg,
        &cmfd_cfg,
        &tol,
        Some(fwd.solution.keff),
        None,
    )
    .unwrap();
    let th0 = atome_data::ThField {
        n_channels: 1,
        n_axial: 1,
        n_radial: 0,
        t_eff: vec![atome_data::Kelvin::new(900.0); 1],
        t_clad: vec![atome_data::Kelvin::new(700.0); 1],
        t_na: vec![atome_data::Kelvin::new(650.0); 1],
        rho_na: vec![860.0; 1],
        p_na: vec![atome_data::Pascal::new(1.0e5); 1],
        mdot_ch: vec![atome_data::KgPerS::new(10.0); 1],
        boiling_margin: vec![atome_data::Kelvin::new(300.0); 1],
        t_pin: Vec::new(),
        t_fuel_max: vec![atome_data::Kelvin::new(1000.0); 1],
        t_clad_inner: vec![atome_data::Kelvin::new(710.0); 1],
        t_clad_outer: vec![atome_data::Kelvin::new(690.0); 1],
        q_wall: vec![0.0; 1],
        q_node_w: vec![0.0; 1],
        h_na: vec![atome_data::JPerKg::new(5.0e5); 1],
        h_in_ch: vec![atome_data::JPerKg::new(4.5e5); 1],
        h_out_ch: vec![atome_data::JPerKg::new(5.5e5); 1],
        delta_p_core: atome_data::Pascal::new(1.0e5),
    };
    let state = TransientState::from_steady(
        &op,
        &mesh,
        fwd.solution.keff,
        &fwd.solution.flux,
        &adj.solution.flux,
        vec![0.0124],
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        Vec::new(),
        true,
    )
    .unwrap();
    let gamma_t = 2.0_f64;
    let dt = 0.5_f64;
    let w1 = exp_diff_weights(0.0124, dt).unwrap();
    let weights = [w1];
    let tcfg = TransientConfig {
        linear_tol: 1.0e-9,
        gmres_restart: 25,
        max_gmres_restarts: 4,
        ..TransientConfig::production()
    };
    let rhs: Vec<f64> = fwd.solution.flux.0.iter().map(|&v| v * 1.0e-2).collect();
    let guess = fwd.solution.flux.0.clone();

    let mut cpu_cache = GpuSp3SessionCache::new();
    let mut cpu_be = crate::GpuSpaceTimeLinear::new(&g.rt, &g.lib, &mut cpu_cache)
        .with_min_gpu_dof(usize::MAX);
    let (cpu_sol, cpu_it) = cpu_be
        .solve_space_time_linear(
            &op, &state, gamma_t, &weights, &rhs, &guess, &tcfg, true,
        )
        .unwrap();

    let mut gpu_cache = GpuSp3SessionCache::new();
    let mut gpu_be =
        crate::GpuSpaceTimeLinear::new(&g.rt, &g.lib, &mut gpu_cache).with_min_gpu_dof(0);
    let (gpu_sol, gpu_it) = gpu_be
        .solve_space_time_linear(
            &op, &state, gamma_t, &weights, &rhs, &guess, &tcfg, true,
        )
        .unwrap();
    let rel = rel_diff(&gpu_sol.0, &cpu_sol.0);
    assert!(
        rel <= 1.0e-7,
        "GpuSpaceTimeLinear vs CPU ({label}): rel={rel:.3e} (iters gpu={gpu_it}, cpu={cpu_it})"
    );
    eprintln!(
        "[gpu-test] space-time linear ({label}): rel={rel:.3e} iters gpu={gpu_it} cpu={cpu_it}"
    );
}
