//! Host emulation of the device-resident CUDA kernels (`kernels/cmfd_resident.cu`), checked bit for
//! bit against their Rust mirrors on any machine with a C++ compiler (no GPU needed).
//!
//! The embedded kernel source (`CMFD_RESIDENT_KERNEL_SRC`) is compiled as C++20 with
//! `-ffp-contract=off` (the device module is compiled with `--fmad=false`) and a small CUDA shim:
//! thread-independent kernels run serially over `(block, thread)`, kernels with `__syncthreads`
//! run on a 256-thread pool with a `std::barrier` per block. The kernel dispatcher is generated
//! from [`atome_cuda::KERNEL_SIGS`], so a signature drift breaks the build of the emulator.
//!
//! Checked bit for bit: the restriction kernels against the CPU restriction captured from real
//! CMFD solves (forward and adjoint), fission against `MultiGroupOperator::apply_f(_transpose)`,
//! prolongation and flat start against their formulas, every coarse-solver primitive against
//! `HostCoarseLinAlg`, and the three block reductions against the device-order mirror
//! `blocked_dot3`. Without a C++ compiler the tests print a skip line (`ATOME_REQUIRE_CXX=1`
//! turns that into a failure).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stderr,
    clippy::too_many_lines,
    clippy::panic,
    reason = "emulation test fixtures unwrap, compare exact bits and log the checks made"
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use atome_cuda::{
    BlockRule, CMFD_RESIDENT_KERNEL_SRC, KERNEL_SIGS, ParamKind, SP3_BSR_KERNEL_SRC,
};
use atome_data::{CsrMatrixF64, EigenTol, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{
    BoundaryCond, CutoutKind, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh,
    PinCutoutHex2dMesh, PinCutoutHexZMesh, hex_ring_coords, hex_sector120_coords,
};
use atome_neutronics::{
    CmfdConfig, CoarseLinAlg, CoarseOutcome, CoarseRequest, CoarseRestriction,
    CoarseSlot, CoarseSystem, EigenConfig, EigenSolverKind, FvmNeutronicsSolver,
    HostCoarseLinAlg, HostResidentBackend, HostRestrict, MultiGroupOperator,
    NeutronicsOperator, PrecondKind, ResidentCmfdBackend, ResidentTables,
    SpatialPartition, TransportMode, blocked_dot3, coarse_reduce_grid,
    solve_adjoint_cmfd_resident, solve_adjoint_cmfd_resident_partitioned,
    solve_eigenvalue_cmfd, solve_eigenvalue_cmfd_resident,
    solve_eigenvalue_cmfd_resident_partitioned,
};

// ---------------------------------------------------------------------------------------------
// Emulator: C++ build of the kernel source + a script runner
// ---------------------------------------------------------------------------------------------

const SHIM: &str = r#"
#include <math.h>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct Dim3 { unsigned x, y, z; };
thread_local Dim3 threadIdx;
thread_local Dim3 blockIdx;
static Dim3 blockDim;
static Dim3 gridDim;
static std::barrier<>* g_bar = nullptr;

#define __global__
#define __restrict__
#define __shared__ static
#define __syncthreads() (g_bar->arrive_and_wait())
#define __device__
#define __forceinline__ inline

// Blocks run one after another, so the last block to take a ticket is the last block launched.
static inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline int atomicAdd(int* p, int v) { return std::atomic_ref<int>(*p).fetch_add(v); }
template <class T> static inline T __ldcg(const T* p) { return *p; }

#include "cmfd_resident.cu"
#include "sp3_bsr_kernels.cu"

template <class F> static void launch_serial(unsigned grid, unsigned grid_y, unsigned block, F f) {
    gridDim = {grid, grid_y, 1};
    blockDim = {block, 1, 1};
    for (unsigned by = 0; by < grid_y; ++by) {
        for (unsigned b = 0; b < grid; ++b) {
            blockIdx = {b, by, 0};
            for (unsigned t = 0; t < block; ++t) {
                threadIdx = {t, 0, 0};
                f();
            }
        }
    }
}

// One OS thread per CUDA thread of a block, reused across blocks; __syncthreads is a barrier.
template <class F> static void launch_pool(unsigned grid, unsigned grid_y, unsigned block, F f) {
    gridDim = {grid, grid_y, 1};
    blockDim = {block, 1, 1};
    std::barrier<> bar(static_cast<std::ptrdiff_t>(block));
    std::barrier<> start(static_cast<std::ptrdiff_t>(block) + 1);
    std::barrier<> done(static_cast<std::ptrdiff_t>(block) + 1);
    g_bar = &bar;
    unsigned cur = 0;
    unsigned cur_y = 0;
    bool quit = false;
    std::vector<std::thread> ts;
    for (unsigned t = 0; t < block; ++t) {
        ts.emplace_back([&, t] {
            threadIdx = {t, 0, 0};
            for (;;) {
                start.arrive_and_wait();
                if (quit) return;
                blockIdx = {cur, cur_y, 0};
                f();
                done.arrive_and_wait();
            }
        });
    }
    for (unsigned by = 0; by < grid_y; ++by) {
        for (unsigned b = 0; b < grid; ++b) {
            cur = b;
            cur_y = by;
            start.arrive_and_wait();
            done.arrive_and_wait();
        }
    }
    quit = true;
    start.arrive_and_wait();
    for (auto& th : ts) th.join();
    g_bar = nullptr;
}

struct Arg { int32_t i = 0; long long l = 0; double d = 0.0; void* p = nullptr; };
struct Buf { std::vector<double> f; std::vector<int32_t> i; std::vector<float> s; std::vector<long long> l; bool is_i = false; bool is_s = false; bool is_l = false; };
static std::vector<Buf> bufs;

static void dispatch(const std::string& name, unsigned grid, unsigned grid_y, unsigned block, const std::vector<Arg>& a);
static void* buf_ptr(Buf& b) {
    if (b.is_i) return static_cast<void*>(b.i.data());
    if (b.is_s) return static_cast<void*>(b.s.data());
    if (b.is_l) return static_cast<void*>(b.l.data());
    return static_cast<void*>(b.f.data());
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::ifstream script(argv[1]);
    std::string line;
    while (std::getline(script, line)) {
        std::istringstream in(line);
        std::string op;
        in >> op;
        if (op == "buf") {
            size_t id, n; std::string ty, path;
            in >> id >> ty >> n >> path;
            if (bufs.size() <= id) bufs.resize(id + 1);
            Buf& b = bufs[id];
            b.is_i = (ty == "i");
            b.is_s = (ty == "s");
            if (b.is_i) b.i.assign(n, 0); else if (b.is_s) b.s.assign(n, 0.0f); else b.f.assign(n, 0.0);
            if (path != "-") {
                std::ifstream f(path, std::ios::binary);
                if (b.is_i) f.read(reinterpret_cast<char*>(b.i.data()), static_cast<std::streamsize>(n * 4));
                else if (b.is_s) f.read(reinterpret_cast<char*>(b.s.data()), static_cast<std::streamsize>(n * 4));
                else f.read(reinterpret_cast<char*>(b.f.data()), static_cast<std::streamsize>(n * 8));
                if (!f) { fprintf(stderr, "short buffer file %s\n", path.c_str()); return 3; }
            }
        } else if (op == "copy") {
            // copy <dst> <dst_off> <src> <src_off> <n>: f64 elements.
            size_t d, doff, sidx, soff, n;
            in >> d >> doff >> sidx >> soff >> n;
            std::memcpy(bufs[d].f.data() + doff, bufs[sidx].f.data() + soff, n * sizeof(double));
        } else if (op == "ptrs") {
            // ptrs <id> <buf ids...>: a long long table of the listed buffers' addresses.
            size_t id; in >> id;
            if (bufs.size() <= id) bufs.resize(id + 1);
            std::vector<long long> table;
            size_t src;
            while (in >> src) table.push_back(reinterpret_cast<long long>(buf_ptr(bufs[src])));
            Buf& b = bufs[id];
            b.is_l = true;
            b.l = table;
        } else if (op == "launch") {
            std::string name, grid_s; unsigned block;
            in >> name >> grid_s >> block;
            unsigned grid = 0, grid_y = 1;
            size_t xpos = grid_s.find('x');
            if (xpos == std::string::npos) {
                grid = static_cast<unsigned>(std::stoul(grid_s));
            } else {
                grid = static_cast<unsigned>(std::stoul(grid_s.substr(0, xpos)));
                grid_y = static_cast<unsigned>(std::stoul(grid_s.substr(xpos + 1)));
            }
            std::vector<Arg> args;
            std::string tok;
            while (in >> tok) {
                Arg a;
                char k = tok[0];
                std::string v = tok.substr(1);
                if (k == 'i') a.i = static_cast<int32_t>(std::stol(v));
                else if (k == 'l') a.l = std::stoll(v);
                else if (k == 'd') { uint64_t bits = std::stoull(v, nullptr, 16); std::memcpy(&a.d, &bits, 8); }
                else if (k == 'b') a.p = buf_ptr(bufs[std::stoul(v)]);
                args.push_back(a);
            }
            dispatch(name, grid, grid_y, block, args);
        } else if (op == "dump") {
            size_t id; std::string path;
            in >> id >> path;
            std::ofstream f(path, std::ios::binary);
            const Buf& b = bufs[id];
            f.write(reinterpret_cast<const char*>(b.f.data()), static_cast<std::streamsize>(b.f.size() * 8));
        }
    }
    return 0;
}
"#;

/// C++ expression of argument `k` of kind `kind`.
fn cxx_arg(kind: ParamKind, k: usize) -> String {
    match kind {
        ParamKind::I32 => format!("a[{k}].i"),
        ParamKind::I64 => format!("a[{k}].l"),
        ParamKind::F64 => format!("a[{k}].d"),
        ParamKind::ConstI32 => format!("static_cast<const int*>(a[{k}].p)"),
        ParamKind::MutI32 => format!("static_cast<int*>(a[{k}].p)"),
        ParamKind::ConstF64 => format!("static_cast<const double*>(a[{k}].p)"),
        ParamKind::MutF64 => format!("static_cast<double*>(a[{k}].p)"),
        ParamKind::F32 => format!("static_cast<float>(a[{k}].d)"),
        ParamKind::ConstF32 => format!("static_cast<const float*>(a[{k}].p)"),
        ParamKind::MutF32 => format!("static_cast<float*>(a[{k}].p)"),
        ParamKind::ConstI64 => {
            format!("static_cast<const long long*>(a[{k}].p)")
        }
        ParamKind::ConstI8 => {
            format!("static_cast<const signed char*>(a[{k}].p)")
        }
        ParamKind::MutI8 => format!("static_cast<signed char*>(a[{k}].p)"),
    }
}

/// Body of the kernel `name` in `src` (from its signature to the matching brace).
fn kernel_body<'s>(src: &'s str, name: &str) -> &'s str {
    let start = src
        .find(&format!("void {name}("))
        .unwrap_or_else(|| panic!("kernel {name} not in the source"));
    let open = start + src[start..].find('{').unwrap();
    let mut depth = 0_i32;
    for (off, ch) in src[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &src[open..=open + off];
                }
            }
            _ => {}
        }
    }
    panic!("unterminated kernel {name}");
}

/// Emulated modules and their sources.
const EMULATED: [(&str, &str); 2] = [
    ("cmfd_resident", CMFD_RESIDENT_KERNEL_SRC),
    ("sp3_bsr_kernels", SP3_BSR_KERNEL_SRC),
];

/// Generated dispatcher over every kernel of the [`EMULATED`] modules in `KERNEL_SIGS`.
fn dispatcher() -> String {
    let mut out = String::from(
        "static void dispatch(const std::string& name, unsigned grid, unsigned grid_y, unsigned block, const std::vector<Arg>& a) {\n",
    );
    for sig in KERNEL_SIGS {
        let Some(&(_, src)) = EMULATED.iter().find(|(m, _)| *m == sig.module) else {
            continue;
        };
        let args: Vec<String> = sig
            .params
            .iter()
            .enumerate()
            .map(|(k, &kind)| cxx_arg(kind, k))
            .collect();
        // Block-tree reductions (their barriers may sit in shared device helpers) run on the pool.
        let launcher = if sig.block == BlockRule::Exact(256)
            || kernel_body(src, sig.name).contains("__syncthreads")
        {
            "launch_pool"
        } else {
            "launch_serial"
        };
        writeln!(
            out,
            "    if (name == \"{n}\") {{ if (a.size() != {c}) {{ fprintf(stderr, \"{n}: argc\\n\"); exit(4); }} \
             {launcher}(grid, grid_y, block, [&] {{ {n}({args}); }}); return; }}",
            n = sig.name,
            c = sig.params.len(),
            args = args.join(", ")
        )
        .unwrap();
    }
    out.push_str(
        "    fprintf(stderr, \"unknown kernel %s\\n\", name.c_str());\n    exit(5);\n}\n",
    );
    out
}

struct Emu {
    dir: PathBuf,
    exe: PathBuf,
}

fn find_cxx() -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(c) = std::env::var("CXX") {
        candidates.push(c);
    }
    candidates.extend(
        [
            "/opt/homebrew/opt/llvm/bin/clang++",
            "clang++",
            "c++",
            "g++",
        ]
        .iter()
        .map(|s| (*s).to_owned()),
    );
    candidates.into_iter().find(|c| {
        Command::new(c)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn emulator() -> Option<&'static Emu> {
    static EMU: OnceLock<Option<Emu>> = OnceLock::new();
    EMU.get_or_init(|| {
        let require = std::env::var("ATOME_REQUIRE_CXX").is_ok_and(|v| v.trim() == "1");
        let Some(cxx) = find_cxx() else {
            assert!(
                !require,
                "ATOME_REQUIRE_CXX=1 but no C++ compiler was found"
            );
            eprintln!("[emu] skipped: no C++ compiler");
            return None;
        };
        let dir =
            std::env::temp_dir().join(format!("atome_kernel_emu_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (module, src) in EMULATED {
            std::fs::write(dir.join(format!("{module}.cu")), src).unwrap();
        }
        let src = format!("{SHIM}\n{}", dispatcher());
        std::fs::write(dir.join("emu.cpp"), src).unwrap();
        let exe = dir.join("emu");
        let mut cmd = Command::new(&cxx);
        cmd.args([
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-x",
            "c++",
        ])
        .arg(dir.join("emu.cpp"))
        .arg("-I")
        .arg(&dir)
        .arg("-o")
        .arg(&exe);
        if cxx.contains("/opt/homebrew/opt/llvm") {
            cmd.args([
                "-L/opt/homebrew/opt/llvm/lib/c++",
                "-Wl,-rpath,/opt/homebrew/opt/llvm/lib/c++",
            ]);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "emulator build failed with {cxx}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        eprintln!("[emu] kernels built with {cxx}");
        Some(Emu { dir, exe })
    })
    .as_ref()
}

/// A kernel argument of the script.
#[derive(Clone, Copy)]
enum Arg {
    I(i32),
    L(i64),
    D(f64),
    B(usize),
}

/// A script of buffer uploads, kernel launches and dumps for the emulator.
struct Script {
    name: String,
    lines: Vec<String>,
    bufs: usize,
    dumps: Vec<(String, PathBuf)>,
}

impl Script {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            lines: Vec::new(),
            bufs: 0,
            dumps: Vec::new(),
        }
    }

    fn path(&self, emu: &Emu, what: &str) -> PathBuf {
        emu.dir.join(format!("{}_{what}.bin", self.name))
    }

    fn f64s(&mut self, emu: &Emu, v: &[f64]) -> usize {
        let id = self.bufs;
        self.bufs += 1;
        let p = self.path(emu, &format!("buf{id}"));
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&p, bytes).unwrap();
        self.lines
            .push(format!("buf {id} f {} {}", v.len(), p.display()));
        id
    }

    fn i32s(&mut self, emu: &Emu, v: &[i32]) -> usize {
        let id = self.bufs;
        self.bufs += 1;
        let p = self.path(emu, &format!("buf{id}"));
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&p, bytes).unwrap();
        self.lines
            .push(format!("buf {id} i {} {}", v.len(), p.display()));
        id
    }

    fn f32s(&mut self, emu: &Emu, v: &[f32]) -> usize {
        let id = self.bufs;
        self.bufs += 1;
        let p = self.path(emu, &format!("buf{id}"));
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&p, bytes).unwrap();
        self.lines
            .push(format!("buf {id} s {} {}", v.len(), p.display()));
        id
    }

    /// Copies `n` doubles from `src[src_off..]` to `dst[dst_off..]`.
    fn copy(&mut self, dst: usize, dst_off: usize, src: usize, src_off: usize, n: usize) {
        self.lines
            .push(format!("copy {dst} {dst_off} {src} {src_off} {n}"));
    }

    /// A table of the device (here host) addresses of buffers `ids`, as `const long long*`.
    fn ptrs(&mut self, ids: &[usize]) -> usize {
        let id = self.bufs;
        self.bufs += 1;
        let list: Vec<String> = ids.iter().map(ToString::to_string).collect();
        self.lines.push(format!("ptrs {id} {}", list.join(" ")));
        id
    }

    fn zeros(&mut self, n: usize) -> usize {
        let id = self.bufs;
        self.bufs += 1;
        self.lines.push(format!("buf {id} f {} -", n.max(1)));
        id
    }

    fn launch(&mut self, name: &str, grid: usize, block: usize, args: &[Arg]) {
        self.launch_2d(name, (grid, 1), block, args);
    }

    /// A launch on a `grid.0 x grid.1` grid (`blockIdx.y` = lane for the lane-batched kernels).
    fn launch_2d(
        &mut self,
        name: &str,
        grid: (usize, usize),
        block: usize,
        args: &[Arg],
    ) {
        let mut l = if grid.1 == 1 {
            format!("launch {name} {} {block}", grid.0)
        } else {
            format!("launch {name} {}x{} {block}", grid.0, grid.1)
        };
        for a in args {
            match a {
                Arg::I(v) => write!(l, " i{v}").unwrap(),
                Arg::L(v) => write!(l, " l{v}").unwrap(),
                Arg::D(v) => write!(l, " d{:x}", v.to_bits()).unwrap(),
                Arg::B(id) => write!(l, " b{id}").unwrap(),
            }
        }
        self.lines.push(l);
    }

    fn dump(&mut self, emu: &Emu, key: &str, id: usize) {
        let p = self.path(emu, &format!("dump_{key}"));
        self.lines.push(format!("dump {id} {}", p.display()));
        self.dumps.push((key.to_owned(), p));
    }

    fn run(self, emu: &Emu) -> HashMap<String, Vec<f64>> {
        let sp = emu.dir.join(format!("{}.script", self.name));
        std::fs::write(&sp, self.lines.join("\n") + "\n").unwrap();
        let out = Command::new(&emu.exe).arg(&sp).output().unwrap();
        assert!(
            out.status.success(),
            "emulator run {} failed:\n{}",
            self.name,
            String::from_utf8_lossy(&out.stderr)
        );
        self.dumps
            .into_iter()
            .map(|(k, p)| {
                let bytes = std::fs::read(&p).unwrap();
                let v = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| f64::from_le_bytes(*c))
                    .collect();
                (k, v)
            })
            .collect()
    }
}

fn grid(n: usize) -> usize {
    n.div_ceil(256).max(1)
}

fn i32_of(n: usize) -> i32 {
    i32::try_from(n).unwrap()
}

fn i64_of(n: usize) -> i64 {
    i64::try_from(n).unwrap()
}

fn assert_bits(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{what}[{i}]: emulated {g:e} vs mirror {w:e}"
        );
    }
}

/// Sum of the first `3 g` partials in block order.
fn sum_partials3(p: &[f64], n: usize) -> [f64; 3] {
    let g = coarse_reduce_grid(n);
    let mut s = [0.0_f64; 3];
    for b in 0..g {
        s[0] += p[3 * b];
        s[1] += p[3 * b + 1];
        s[2] += p[3 * b + 2];
    }
    s
}

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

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

/// `(indptr, indices, values, diag, diag_f, phi)` of a 5-point M-matrix on `n` nodes.
type Synth = (Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn synthetic(n: usize, seed: u64) -> Synth {
    let mut rng = Lcg(seed);
    let mut m = 1_usize;
    while m * m < n {
        m += 1;
    }
    let (mut ptr, mut idx, mut val, mut diag) = (vec![0_u32], vec![], vec![], vec![]);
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
        let (mut off, mut ds) = (0.0_f64, 0);
        for &c in &cols {
            idx.push(usize_to_u32(c).unwrap());
            if c == i {
                ds = val.len();
                val.push(0.0);
            } else {
                let v = -(0.5 + rng.next());
                off += v.abs();
                val.push(v);
            }
        }
        let d = off + 0.05 + 0.3 * rng.next();
        val[ds] = d;
        diag.push(d);
        ptr.push(usize_to_u32(val.len()).unwrap());
    }
    let df = (0..n)
        .map(|i| {
            if i % 7 == 3 {
                0.0
            } else {
                0.1 + 0.4 * rng.next()
            }
        })
        .collect();
    let phi = (0..n).map(|_| 0.5 + rng.next()).collect();
    (ptr, idx, val, diag, df, phi)
}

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

fn build_xs(regions: &[usize], ng: usize) -> MacroXsField {
    let nc = regions.len();
    let mut xs = MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: 1,
        sig_t: vec![],
        sig_tr: vec![],
        sig_t2: vec![],
        d0: vec![],
        d2: vec![],
        sig_a: vec![],
        nu_sig_f: vec![],
        kappa_prompt_sig_f: vec![],
        kappa_decay_sig_f: vec![],
        chi: vec![],
        chi_p: vec![],
        chi_d: vec![],
        beta_i: vec![],
        inv_vel: vec![],
        sig_s0_cells: vec![],
    };
    let raw: Vec<f64> = (0..ng)
        .map(|g| 0.5_f64.powi(i32::try_from(g).unwrap()))
        .collect();
    let total: f64 = raw.iter().sum();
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
            dense[g * ng + g] = st - sa - down;
            if g + 1 < ng {
                dense[(g + 1) * ng + g] = down;
            }
            let c = if reg == 2 { 0.0 } else { raw[g] / total };
            xs.sig_t.push(st);
            xs.sig_tr.push(st);
            xs.sig_t2.push(st);
            xs.d0.push(1.0 / (3.0 * st));
            xs.d2.push(9.0 / (35.0 * st));
            xs.sig_a.push(sa);
            xs.nu_sig_f.push(nsf);
            xs.chi.push(c);
            xs.chi_p.push(c);
            xs.chi_d.push(c);
            xs.kappa_prompt_sig_f.push(1.0e-12);
            xs.kappa_decay_sig_f.push(1.0e-13);
            xs.inv_vel.push(5.0e-9);
        }
        xs.beta_i.push(0.0037);
        xs.sig_s0_cells.push(dense_to_csr(ng, &dense));
    }
    xs
}

fn eigen_cfg() -> EigenConfig {
    EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::BlockJacobi,
        ..Default::default()
    }
}

fn tol() -> EigenTol {
    EigenTol {
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-12,
    }
}

fn core(
    sector: bool,
    rings: usize,
    k_sub: usize,
    nz: usize,
    ng: usize,
) -> (HexZMesh, MacroXsField, MultiGroupOperator, CmfdConfig) {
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
    let z: Vec<f64> = (0..=nz)
        .map(|k| 100.0 * usize_to_f64(k) / usize_to_f64(nz))
        .collect();
    let mut reg_3d = Vec::new();
    for iz in 0..nz {
        for &r in &reg_2d {
            reg_3d.extend(std::iter::repeat_n(
                if iz == 0 || iz + 1 == nz { 2 } else { r },
                cph,
            ));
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
        z,
        Some(reg_3d.clone()),
        BoundaryCond::Albedo(vec![0.0; ng]),
    )
    .unwrap();
    let xs = build_xs(&reg_3d, ng);
    let op = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg())
        .assemble_system(&mesh, &xs)
        .unwrap();
    let cfg = CmfdConfig {
        spatial_block: cph,
        ..Default::default()
    };
    (mesh, xs, op, cfg)
}

// ---------------------------------------------------------------------------------------------
// Coarse-solver kernels against `HostCoarseLinAlg`
// ---------------------------------------------------------------------------------------------

#[test]
fn emulated_coarse_kernels_match_host_mirror_bitwise() {
    use CoarseSlot::{P, Phi, PhiT, Q, QT, R, R0, S, T, V, Y, Z};
    let Some(emu) = emulator() else {
        return;
    };
    for (case, &n) in [1_usize, 257, 4_097, 140_000].iter().enumerate() {
        let (ptr, idx, val, diag, df, phi) =
            synthetic(n, 31 + u64::try_from(case).unwrap());
        let nnz = idx.len();
        let mut host = HostCoarseLinAlg::new();
        host.load(&CoarseSystem {
            n,
            indptr: &ptr,
            indices: &idx,
            values: &val,
            diag: &diag,
            diag_f: &df,
            phi_init: &phi,
        })
        .unwrap();
        let mut sc = Script::new(&format!("coarse_n{n}"));
        let ptr_i: Vec<i32> = ptr.iter().map(|&v| i32::try_from(v).unwrap()).collect();
        let idx_i: Vec<i32> = idx.iter().map(|&v| i32::try_from(v).unwrap()).collect();
        let b_ptr = sc.i32s(emu, &ptr_i);
        let b_idx = sc.i32s(emu, &idx_i);
        let b_val = sc.f64s(emu, &val);
        let b_diag = sc.f64s(emu, &diag);
        let b_df = sc.f64s(emu, &df);
        let mut slot = [0_usize; CoarseSlot::COUNT];
        for (k, s) in slot.iter_mut().enumerate() {
            *s = if k == Phi.index() {
                sc.f64s(emu, &phi)
            } else {
                sc.zeros(n)
            };
        }
        let part = sc.zeros(3 * 512);
        let s = |x: CoarseSlot| Arg::B(slot[x.index()]);
        let (ni, nl, g) = (i32_of(n), i64_of(n), grid(n));
        let rg = coarse_reduce_grid(n);
        let mut dots: Vec<(&str, [f64; 3])> = Vec::new();
        // apply_f, spmv, spmv shifted
        sc.launch(
            "coarse_diag_mul_f64",
            g,
            256,
            &[Arg::I(ni), Arg::B(b_df), s(Phi), s(Q)],
        );
        host.apply_f(Phi, Q).unwrap();
        for (inv_ks, y) in [(0.0, V), (0.37, T)] {
            sc.launch(
                "coarse_spmv_f64",
                g,
                256,
                &[
                    Arg::I(ni),
                    Arg::B(b_ptr),
                    Arg::B(b_idx),
                    Arg::B(b_val),
                    Arg::B(b_df),
                    Arg::D(inv_ks),
                    s(Phi),
                    s(y),
                ],
            );
            host.spmv(inv_ks, Phi, y).unwrap();
        }
        for (a, x, b, y, out) in [(1.0, V, -1.3, Q, R), (0.5, Q, 0.25, Q, S)] {
            sc.launch(
                "coarse_axpby_f64",
                g,
                256,
                &[Arg::I(ni), Arg::D(a), s(x), Arg::D(b), s(y), s(out)],
            );
            host.axpby(a, x, b, y, out).unwrap();
        }
        for (inv_ks, z) in [(0.0, Y), (0.9, Z)] {
            sc.launch(
                "coarse_jacobi_f64",
                g,
                256,
                &[
                    Arg::I(ni),
                    Arg::B(b_diag),
                    Arg::B(b_df),
                    Arg::D(inv_ks),
                    s(R),
                    s(z),
                ],
            );
            host.jacobi(inv_ks, R, z).unwrap();
        }
        for (alpha, src, dst) in [(1.0, R, R0), (-0.25, R, P)] {
            sc.launch(
                "cmfd_scale_copy_f64",
                g,
                256,
                &[Arg::L(nl), Arg::D(alpha), s(src), s(dst)],
            );
            host.scale_copy(alpha, src, dst).unwrap();
        }
        sc.launch(
            "coarse_axpy_f64",
            g,
            256,
            &[Arg::I(ni), Arg::D(0.6), s(Y), s(P)],
        );
        host.axpy(0.6, Y, P).unwrap();
        for (k, (a, b)) in [(R, R0), (V, T), (Phi, Phi)].into_iter().enumerate() {
            sc.launch(
                "cmfd_dot3_partials_f64",
                rg,
                256,
                &[Arg::L(nl), s(a), s(b), Arg::B(part)],
            );
            sc.dump(emu, &format!("dot{k}"), part);
            dots.push(("dot", host.dot3(a, b).unwrap()));
        }
        sc.launch(
            "coarse_bicg_xr_f64",
            g,
            256,
            &[
                Arg::I(ni),
                Arg::D(0.3),
                Arg::D(-0.7),
                s(Y),
                s(Z),
                s(S),
                s(T),
                s(PhiT),
                s(R),
            ],
        );
        host.bicg_xr(0.3, -0.7).unwrap();
        sc.launch(
            "coarse_bicg_p_f64",
            g,
            256,
            &[Arg::I(ni), Arg::D(1.1), Arg::D(0.2), s(R), s(V), s(P)],
        );
        host.bicg_p(1.1, 0.2).unwrap();
        sc.launch("cmfd_scale_f64", g, 256, &[Arg::L(nl), Arg::D(3.0), s(Q)]);
        host.scale(3.0, Q).unwrap();
        sc.launch(
            "cmfd_scale_copy_f64",
            g,
            256,
            &[Arg::L(nl), Arg::D(2.0), s(Q), s(QT)],
        );
        host.scale_copy(2.0, Q, QT).unwrap();
        for (k, slot_id) in slot.iter().enumerate() {
            sc.dump(emu, &format!("slot{k}"), *slot_id);
        }
        let out = sc.run(emu);
        for (k, (_, want)) in dots.iter().enumerate() {
            let got = sum_partials3(&out[&format!("dot{k}")], n);
            assert_bits(&format!("n={n} dot3 #{k}"), &got, want);
        }
        let all = [Phi, Q, PhiT, QT, CoarseSlot::Rhs, R, R0, P, V, S, T, Y, Z];
        let mut buf = vec![0.0_f64; n];
        for sl in all {
            host.read(sl, &mut buf).unwrap();
            assert_bits(
                &format!("n={n} slot {sl:?}"),
                &out[&format!("slot{}", sl.index())][..n],
                &buf,
            );
        }
        eprintln!(
            "[emu] coarse kernels n={n} (nnz {nnz}): bit-identical to HostCoarseLinAlg"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Reductions against the device-order mirror
// ---------------------------------------------------------------------------------------------

#[test]
fn emulated_reductions_match_blocked_mirror_bitwise() {
    let Some(emu) = emulator() else {
        return;
    };
    for (case, &n) in [1_usize, 300, 70_000, 140_000].iter().enumerate() {
        let mut rng = Lcg(77 + u64::try_from(case).unwrap());
        let mk =
            |rng: &mut Lcg| -> Vec<f64> { (0..n).map(|_| rng.next() - 0.4).collect() };
        let (a, b, c, d) = (mk(&mut rng), mk(&mut rng), mk(&mut rng), mk(&mut rng));
        let mut sc = Script::new(&format!("red_n{n}"));
        let (ba, bb, bc, bd) = (
            sc.f64s(emu, &a),
            sc.f64s(emu, &b),
            sc.f64s(emu, &c),
            sc.f64s(emu, &d),
        );
        let part = sc.zeros(3 * 512);
        let rg = coarse_reduce_grid(n);
        let nl = i64_of(n);
        sc.launch(
            "cmfd_dot3_partials_f64",
            rg,
            256,
            &[Arg::L(nl), Arg::B(ba), Arg::B(bb), Arg::B(part)],
        );
        sc.dump(emu, "dot3", part);
        sc.launch(
            "cmfd_delta_partials_f64",
            rg,
            256,
            &[
                Arg::L(nl),
                Arg::B(ba),
                Arg::B(bb),
                Arg::B(bc),
                Arg::B(bd),
                Arg::B(part),
            ],
        );
        sc.dump(emu, "delta", part);
        sc.launch(
            "cmfd_sub_sq_partials_f64",
            rg,
            256,
            &[Arg::L(nl), Arg::B(ba), Arg::B(bc), Arg::B(part)],
        );
        sc.dump(emu, "subsq", part);
        let out = sc.run(emu);
        assert_bits(
            &format!("n={n} dot3"),
            &sum_partials3(&out["dot3"], n),
            &blocked_dot3(&a, &b),
        );
        // delta: (max |a - b|, max |a|, sum (c - d)^2) per block; maxima are order-free, the sum
        // follows the blocked order of `blocked_dot3` on the differences.
        let p = &out["delta"];
        let (mut md, mut ma, mut sq) = (0.0_f64, 0.0_f64, 0.0_f64);
        for blk in 0..rg {
            md = md.max(p[3 * blk]);
            ma = ma.max(p[3 * blk + 1]);
            sq += p[3 * blk + 2];
        }
        let want_md = a
            .iter()
            .zip(&b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        let want_ma = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let dq: Vec<f64> = c.iter().zip(&d).map(|(x, y)| x - y).collect();
        assert_bits(&format!("n={n} delta max"), &[md, ma], &[want_md, want_ma]);
        assert_bits(
            &format!("n={n} delta sum"),
            &[sq],
            &[blocked_dot3(&dq, &dq)[0]],
        );
        let p = &out["subsq"];
        let ss: f64 = p[..rg].iter().sum();
        let diff: Vec<f64> = a.iter().zip(&c).map(|(x, y)| x - y).collect();
        assert_bits(
            &format!("n={n} sub_sq"),
            &[ss],
            &[blocked_dot3(&diff, &diff)[0]],
        );
        eprintln!(
            "[emu] reductions n={n} (grid {rg}): bit-identical to the blocked mirror"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Restriction, fission, prolongation and flat start against the CPU
// ---------------------------------------------------------------------------------------------

/// Owned copy of the restriction tables of a resident solve.
#[derive(Default, Clone)]
struct Tables {
    adjoint: bool,
    n_cells: usize,
    n_groups: usize,
    block: usize,
    n_nodes: usize,
    flux_floor: f64,
    bz2: f64,
    cell_volumes: Vec<f64>,
    node_volumes: Vec<f64>,
    sig_t: Vec<f64>,
    d0: Vec<f64>,
    scat_col: Vec<f64>,
    prod: Vec<f64>,
    sum_s_unw: Vec<f64>,
    chi_cell: Vec<f64>,
    cif_ptr: Vec<i32>,
    cif_owner: Vec<i32>,
    cif_neighbor: Vec<i32>,
    cif_sign: Vec<f64>,
    cif_tau: Vec<f64>,
    cif_area: Vec<f64>,
    bnd_owner: Vec<i32>,
    bnd_area: Vec<f64>,
    bnd_h: Vec<f64>,
    node_indptr: Vec<i32>,
    cell_to_node: Vec<i32>,
}

impl Tables {
    fn from(t: &ResidentTables<'_>) -> Self {
        let i = |v: &[u32]| v.iter().map(|&x| i32::try_from(x).unwrap()).collect();
        Self {
            adjoint: t.adjoint,
            n_cells: t.n_cells,
            n_groups: t.n_groups,
            block: t.block,
            n_nodes: t.n_nodes,
            flux_floor: t.flux_floor,
            bz2: t.bz2,
            cell_volumes: t.cell_volumes.to_vec(),
            node_volumes: t.node_volumes.to_vec(),
            sig_t: t.sig_t.to_vec(),
            d0: t.d0.to_vec(),
            scat_col: t.scat_col.to_vec(),
            prod: t.prod.to_vec(),
            sum_s_unw: t.sum_s_unw.to_vec(),
            chi_cell: t.chi_cell.to_vec(),
            cif_ptr: i(&t.cif_ptr),
            cif_owner: i(&t.cif_owner),
            cif_neighbor: i(&t.cif_neighbor),
            cif_sign: t.cif_sign.clone(),
            cif_tau: t.cif_tau.clone(),
            cif_area: t.cif_area.clone(),
            bnd_owner: i(&t.bnd_owner),
            bnd_area: t.bnd_area.clone(),
            bnd_h: t.bnd_h.iter().flat_map(|h| [h[0], h[1]]).collect(),
            node_indptr: i(&t.node_indptr),
            cell_to_node: i(&t.cell_to_node),
        }
    }
}

/// Captured `(phi, restriction)` pairs of a CPU-driven resident solve.
#[derive(Default)]
struct Capture {
    tables: Option<Tables>,
    restrictions: Vec<(Vec<f64>, CoarseRestriction)>,
}

struct Tap<'c, B> {
    inner: B,
    n: usize,
    cap: &'c RefCell<Capture>,
}

impl<B: ResidentCmfdBackend> ResidentCmfdBackend for Tap<'_, B> {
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
        self.inner.restrict(host, out)?;
        let mut cap = self.cap.borrow_mut();
        if cap.restrictions.len() < 3 {
            let mut phi = vec![0.0_f64; self.n];
            self.inner.download(false, &mut phi)?;
            cap.restrictions.push((phi, out.clone()));
        }
        Ok(())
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
        self.inner.coarse_eigen(sys, req, phi_out)
    }
}

/// Runs the restriction, fission, prolongation and flat-start kernels on the captured states and
/// compares them with the CPU.
fn check_captured(emu: &Emu, label: &str, op: &MultiGroupOperator, cap: &Capture) {
    let t = cap.tables.as_ref().unwrap();
    let (nc, ng, nn) = (t.n_cells, t.n_groups, t.n_nodes);
    let (n_cif, n_bnd) = (t.cif_area.len(), t.bnd_area.len());
    let total = 2 * nc * ng;
    let (f_prod, f_emit) = if t.adjoint {
        (&op.chi, &op.nu_sig_f)
    } else {
        (&op.nu_sig_f, &op.chi)
    };
    for (case, (phi, want)) in cap.restrictions.iter().enumerate() {
        let mut sc = Script::new(&format!(
            "restrict_{}_{case}",
            label.replace([' ', '=', '(', ')'], "_")
        ));
        let bufs: Vec<usize> = [
            &t.sig_t,
            &t.scat_col,
            &t.d0,
            &t.prod,
            &t.sum_s_unw,
            &t.cell_volumes,
            &t.node_volumes,
            &t.chi_cell,
            &t.cif_sign,
            &t.cif_tau,
            &t.cif_area,
            &t.bnd_area,
            &t.bnd_h,
            phi,
        ]
        .iter()
        .map(|v| sc.f64s(emu, v))
        .collect();
        let [
            b_st,
            b_sc,
            b_d0,
            b_pr,
            b_su,
            b_vol,
            b_nvol,
            b_chi,
            b_sign,
            b_tau,
            b_area,
            b_barea,
            b_bh,
            b_phi,
        ] = bufs[..]
        else {
            unreachable!()
        };
        let b_ptr = sc.i32s(emu, &t.cif_ptr);
        let b_own = sc.i32s(emu, &t.cif_owner);
        let b_nei = sc.i32s(emu, &t.cif_neighbor);
        let b_bown = sc.i32s(emu, &t.bnd_owner);
        let var_part = !t.node_indptr.is_empty();
        let b_node_ptr = sc.i32s(emu, &t.node_indptr);
        let b_c2n = sc.i32s(emu, &t.cell_to_node);
        let cell_out = sc.zeros(6 * nc);
        let node_out = sc.zeros(7 * nn);
        let j0 = sc.zeros(n_cif + n_bnd);
        let (nci, ngi, nni) = (i32_of(nc), i32_of(ng), i32_of(nn));
        sc.launch(
            "cmfd_collapse_cells_1g_f64",
            grid(nc),
            256,
            &[
                Arg::I(nci),
                Arg::I(ngi),
                Arg::D(t.flux_floor),
                Arg::D(t.bz2),
                Arg::B(b_st),
                Arg::B(b_sc),
                Arg::B(b_d0),
                Arg::B(b_pr),
                Arg::B(b_su),
                Arg::B(b_phi),
                Arg::B(cell_out),
            ],
        );
        if var_part {
            sc.launch(
                "cmfd_aggregate_nodes_1g_var_f64",
                grid(nn),
                256,
                &[
                    Arg::I(nni),
                    Arg::I(nci),
                    Arg::D(t.flux_floor),
                    Arg::B(b_node_ptr),
                    Arg::B(b_vol),
                    Arg::B(b_nvol),
                    Arg::B(b_chi),
                    Arg::B(cell_out),
                    Arg::B(node_out),
                ],
            );
        } else {
            sc.launch(
                "cmfd_aggregate_nodes_1g_f64",
                grid(nn),
                256,
                &[
                    Arg::I(nni),
                    Arg::I(i32_of(t.block)),
                    Arg::I(nci),
                    Arg::D(t.flux_floor),
                    Arg::B(b_vol),
                    Arg::B(b_nvol),
                    Arg::B(b_chi),
                    Arg::B(cell_out),
                    Arg::B(node_out),
                ],
            );
        }
        sc.launch(
            "cmfd_restrict_faces_f64",
            grid(n_cif + n_bnd),
            256,
            &[
                Arg::I(i32_of(n_cif)),
                Arg::I(i32_of(n_bnd)),
                Arg::I(nci),
                Arg::I(ngi),
                Arg::B(b_ptr),
                Arg::B(b_own),
                Arg::B(b_nei),
                Arg::B(b_sign),
                Arg::B(b_tau),
                Arg::B(b_area),
                Arg::B(b_bown),
                Arg::B(b_barea),
                Arg::B(b_bh),
                Arg::B(b_phi),
                Arg::B(j0),
            ],
        );
        sc.dump(emu, "node", node_out);
        sc.dump(emu, "j0", j0);
        // Fission with the direction's production / spectrum.
        let b_fp = sc.f64s(emu, f_prod);
        let b_fe = sc.f64s(emu, f_emit);
        let y = sc.zeros(total);
        sc.launch(
            "cmfd_fission_f64",
            grid(nc),
            256,
            &[
                Arg::I(nci),
                Arg::I(ngi),
                Arg::B(b_vol),
                Arg::B(b_fp),
                Arg::B(b_fe),
                Arg::B(b_phi),
                Arg::B(y),
            ],
        );
        sc.dump(emu, "fission", y);
        // Prolongation with an arbitrary ratio per node, and the flat start.
        let ratio: Vec<f64> = (0..nn)
            .map(|a| 1.0 + 0.001 * usize_to_f64(a % 97))
            .collect();
        let b_ratio = sc.f64s(emu, &ratio);
        let pw = sc.zeros(total);
        if var_part {
            sc.launch(
                "cmfd_prolong_var_f64",
                grid(nc * ng),
                256,
                &[
                    Arg::I(nci),
                    Arg::I(ngi),
                    Arg::B(b_c2n),
                    Arg::B(b_ratio),
                    Arg::B(b_phi),
                    Arg::B(pw),
                ],
            );
        } else {
            sc.launch(
                "cmfd_prolong_f64",
                grid(nc * ng),
                256,
                &[
                    Arg::I(nci),
                    Arg::I(ngi),
                    Arg::I(i32_of(t.block)),
                    Arg::B(b_ratio),
                    Arg::B(b_phi),
                    Arg::B(pw),
                ],
            );
        }
        sc.dump(emu, "prolong", pw);
        let flat = sc.zeros(total);
        sc.launch(
            "cmfd_flat_init_f64",
            grid(nc * ng),
            256,
            &[Arg::I(nci), Arg::I(ngi), Arg::B(flat)],
        );
        sc.dump(emu, "flat", flat);
        let out = sc.run(emu);
        let node = &out["node"];
        for (k, (name, w)) in [
            ("raw", &want.raw),
            ("pos", &want.pos),
            ("sig_r", &want.sig_r),
            ("sig_bz", &want.sig_bz),
            ("d", &want.d),
            ("nsf", &want.nsf),
            ("chi", &want.chi),
        ]
        .into_iter()
        .enumerate()
        {
            assert_bits(
                &format!("{label} #{case} {name}"),
                &node[k * nn..(k + 1) * nn],
                &w[..nn],
            );
        }
        assert_bits(
            &format!("{label} #{case} j0"),
            &out["j0"],
            &want.j0[..n_cif + n_bnd],
        );
        let f_cpu = if t.adjoint {
            op.apply_f_transpose(phi).unwrap()
        } else {
            op.apply_f(phi).unwrap()
        };
        assert_bits(&format!("{label} #{case} fission"), &out["fission"], &f_cpu);
        let mut p_cpu = vec![0.0_f64; total];
        for g in 0..ng {
            for i in 0..nc {
                let off = 2 * (g * nc + i);
                let a = if var_part {
                    usize::try_from(t.cell_to_node[i]).unwrap()
                } else {
                    i / t.block
                };
                let r = ratio[a];
                p_cpu[off] = phi[off] * r;
                p_cpu[off + 1] = phi[off + 1] * r;
            }
        }
        assert_bits(&format!("{label} #{case} prolong"), &out["prolong"], &p_cpu);
        let flat_cpu: Vec<f64> = (0..total)
            .map(|k| if k % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        assert_bits(&format!("{label} #{case} flat"), &out["flat"], &flat_cpu);
    }
}

#[test]
fn emulated_restriction_kernels_match_cpu_bitwise() {
    let Some(emu) = emulator() else {
        return;
    };
    for (sector, rings, k_sub, nz, ng, cell_level) in [
        (false, 2, 1, 4, 2, false),
        (true, 2, 2, 4, 3, false),
        (false, 3, 1, 6, 5, false),
        (false, 2, 1, 4, 3, true),
    ] {
        let (mesh, xs, op, cfg) = core(sector, rings, k_sub, nz, ng);
        // `cell_level`: `spatial_block = 1`, the trivial aggregation (one node per cell).
        let cfg = if cell_level {
            CmfdConfig {
                spatial_block: 1,
                ..cfg
            }
        } else {
            cfg
        };
        let label = format!(
            "sector={sector} rings={rings} Tri({k_sub}) ng={ng} cell={cell_level}"
        );
        // Forward.
        let cap = RefCell::new(Capture::default());
        let fwd = solve_eigenvalue_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg(),
            &cfg,
            &tol(),
            None,
            |t| {
                cap.borrow_mut().tables = Some(Tables::from(t));
                Ok(Tap {
                    inner: HostResidentBackend::new(&op, t),
                    n: op.total_dof(),
                    cap: &cap,
                })
            },
        )
        .unwrap();
        check_captured(emu, &format!("{label} fwd"), &op, &cap.borrow());
        // Adjoint (transposed tables: S_0^T columns, production chi, spectrum nu_sig_f).
        let cap_adj = RefCell::new(Capture::default());
        let k = fwd.solution.keff;
        solve_adjoint_cmfd_resident(
            &mesh,
            &xs,
            &op,
            &eigen_cfg(),
            &cfg,
            &tol(),
            Some(k),
            Some((&fwd.solution.flux, k)),
            |t| {
                cap_adj.borrow_mut().tables = Some(Tables::from(t));
                Ok(Tap {
                    inner: HostResidentBackend::new(&op, t),
                    n: op.total_dof(),
                    cap: &cap_adj,
                })
            },
        )
        .unwrap();
        check_captured(emu, &format!("{label} adj"), &op, &cap_adj.borrow());
        if !cell_level {
            let cpu =
                solve_eigenvalue_cmfd(&mesh, &xs, &op, &eigen_cfg(), &cfg, &tol(), None)
                    .unwrap();
            assert_eq!(cpu.solution.keff.to_bits(), fwd.solution.keff.to_bits());
        }
        eprintln!(
            "[emu] restriction/fission/prolong/flat {label}: bit-identical to the CPU (fwd + adj)"
        );
    }
}

/// Every resident kernel of the signature table is exercised by the tests above.
#[test]
fn emulation_covers_every_resident_kernel() {
    let tested = [
        "cmfd_flat_init_f64",
        "cmfd_fission_f64",
        "cmfd_scale_copy_f64",
        "cmfd_scale_f64",
        "cmfd_prolong_f64",
        "cmfd_prolong_var_f64",
        "cmfd_collapse_cells_1g_f64",
        "cmfd_aggregate_nodes_1g_f64",
        "cmfd_aggregate_nodes_1g_var_f64",
        "cmfd_restrict_faces_f64",
        "cmfd_dot3_partials_f64",
        "cmfd_delta_partials_f64",
        "cmfd_sub_sq_partials_f64",
        "coarse_spmv_f64",
        "coarse_jacobi_f64",
        "coarse_diag_mul_f64",
        "coarse_axpby_f64",
        "coarse_axpy_f64",
        "coarse_bicg_xr_f64",
        "coarse_bicg_p_f64",
        "coarse_bicgstab_1block_f64",
    ];
    let resident: Vec<&str> = KERNEL_SIGS
        .iter()
        .filter(|s| s.module == "cmfd_resident")
        .map(|s| s.name)
        .collect();
    for name in &resident {
        assert!(
            tested.contains(name),
            "resident kernel {name} has no emulation test"
        );
    }
    assert_eq!(resident.len(), tested.len());
}

// ---------------------------------------------------------------------------------------------
// Fused PCG kernels against the five-launch sequence
// ---------------------------------------------------------------------------------------------

/// Reduction grid of the device PCG (`checked_grid_1d(n_cells, 256)` clamped to 512 blocks).
fn pcg_grid(n_cells: usize) -> usize {
    grid(n_cells).clamp(1, 512)
}

/// Runs `iters` PCG iterations on `A x = b` from the warm start `x0`, five launches per
/// iteration (`fused == false`) or three (`fused == true`), with the device tolerance (`tol`
/// relative to `|b|`) or an explicit `thresh_sq` (cold start), and dumps the iterates.
#[allow(
    clippy::too_many_arguments,
    reason = "one emulated PCG run and its options"
)]
fn run_pcg(
    emu: &Emu,
    label: &str,
    bsr: &atome_data::Bsr2x2MatrixF64,
    b: &[f64],
    x0: &[f64],
    devtol: Option<f64>,
    iters: usize,
    fused: bool,
) -> HashMap<String, Vec<f64>> {
    let n = usize::try_from(bsr.n_cells).unwrap();
    let ndof = 2 * n;
    let to_i32 = |v: &[u32]| -> Vec<i32> {
        v.iter().map(|&u| i32::try_from(u).unwrap()).collect()
    };
    let vals: Vec<f64> = bsr.blocks.iter().flatten().copied().collect();
    let mut sc = Script::new(&format!(
        "pcg_{label}_{}",
        if fused { "fused" } else { "five" }
    ));
    let rp = sc.i32s(emu, &to_i32(&bsr.indptr));
    let ci = sc.i32s(emu, &to_i32(&bsr.indices));
    let bv = sc.f64s(emu, &vals);
    let inv = sc.f32s(emu, &vec![0.0_f32; 4 * n]);
    let bb = sc.f64s(emu, b);
    let x = sc.f64s(emu, x0);
    let r = sc.f64s(emu, if devtol.is_some() { x0 } else { b });
    let (z, p, ap) = (sc.zeros(ndof), sc.zeros(ndof), sc.zeros(ndof));
    let part = sc.zeros(3 * 512);
    let scalars = sc.zeros(8);
    let ticket = sc.i32s(emu, &[0]);
    let (nc, nd) = (Arg::I(i32_of(n)), Arg::I(i32_of(ndof)));
    let rg = pcg_grid(n);
    let nb = Arg::I(i32_of(rg));
    sc.launch(
        "sp3_extract_diag_inv_f32",
        grid(n),
        256,
        &[nc, Arg::B(rp), Arg::B(ci), Arg::B(bv), Arg::B(inv)],
    );
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let thresh_sq = (1.0e-2 * b_norm).max(1.0e-30).powi(2);
    if let Some(tol) = devtol {
        sc.launch(
            "sp3_pcg_init_res_precond_f32_f64",
            rg,
            256,
            &[
                nc,
                Arg::I(0),
                Arg::B(rp),
                Arg::B(ci),
                Arg::B(bv),
                Arg::B(inv),
                Arg::B(bb),
                Arg::B(x),
                Arg::B(r),
                Arg::B(z),
                Arg::B(p),
                Arg::B(part),
            ],
        );
        sc.launch(
            "sp3_pcg_init_scalars_tol_f64",
            1,
            256,
            &[nb, Arg::D(tol), Arg::B(part), Arg::B(scalars)],
        );
    } else {
        // Cold start: x = 0, r = b, z = M^-1 r, p = z (beta is zero after the init).
        sc.launch(
            "sp3_precond_and_dots_f32_f64",
            rg,
            256,
            &[nc, Arg::B(inv), Arg::B(r), Arg::B(z), Arg::B(part)],
        );
        sc.launch(
            "sp3_pcg_init_scalars_f64",
            1,
            256,
            &[nb, Arg::D(thresh_sq), Arg::B(part), Arg::B(scalars)],
        );
        sc.launch(
            "sp3_pcg_update_p_dev_f64",
            grid(ndof),
            256,
            &[nd, Arg::B(scalars), Arg::B(z), Arg::B(p)],
        );
    }
    for _ in 0..iters {
        if fused {
            sc.launch(
                "sp3_bsr2x2_spmv_dot_alpha_f64",
                rg,
                256,
                &[
                    nc,
                    Arg::B(rp),
                    Arg::B(ci),
                    Arg::B(bv),
                    Arg::B(p),
                    Arg::B(scalars),
                    Arg::B(ap),
                    Arg::B(part),
                    Arg::B(ticket),
                ],
            );
            sc.launch(
                "sp3_pcg_xr_precond_dots_beta_f32_f64",
                rg,
                256,
                &[
                    nc,
                    Arg::I(i32::from(devtol.is_some())),
                    Arg::D(if devtol.is_some() { 0.0 } else { thresh_sq }),
                    Arg::B(inv),
                    Arg::B(p),
                    Arg::B(ap),
                    Arg::B(scalars),
                    Arg::B(x),
                    Arg::B(r),
                    Arg::B(z),
                    Arg::B(part),
                    Arg::B(ticket),
                ],
            );
        } else {
            sc.launch(
                "sp3_bsr2x2_spmv_and_dot_dev_f64",
                rg,
                256,
                &[
                    nc,
                    Arg::B(rp),
                    Arg::B(ci),
                    Arg::B(bv),
                    Arg::B(p),
                    Arg::B(scalars),
                    Arg::B(ap),
                    Arg::B(part),
                ],
            );
            sc.launch(
                "sp3_pcg_finalize_alpha_f64",
                1,
                256,
                &[nb, Arg::B(part), Arg::B(scalars)],
            );
            sc.launch(
                "sp3_pcg_xr_precond_dots_dev_f32_f64",
                rg,
                256,
                &[
                    nc,
                    Arg::B(inv),
                    Arg::B(p),
                    Arg::B(ap),
                    Arg::B(scalars),
                    Arg::B(x),
                    Arg::B(r),
                    Arg::B(z),
                    Arg::B(part),
                ],
            );
            if devtol.is_some() {
                sc.launch(
                    "sp3_pcg_finalize_beta_devtol_f64",
                    1,
                    256,
                    &[nb, Arg::B(part), Arg::B(scalars)],
                );
            } else {
                sc.launch(
                    "sp3_pcg_finalize_beta_f64",
                    1,
                    256,
                    &[nb, Arg::D(thresh_sq), Arg::B(part), Arg::B(scalars)],
                );
            }
        }
        sc.launch(
            "sp3_pcg_update_p_dev_f64",
            grid(ndof),
            256,
            &[nd, Arg::B(scalars), Arg::B(z), Arg::B(p)],
        );
    }
    for (key, id) in [
        ("x", x),
        ("r", r),
        ("z", z),
        ("p", p),
        ("ap", ap),
        ("scalars", scalars),
    ] {
        sc.dump(emu, key, id);
    }
    sc.run(emu)
}

/// One fused-PCG emulation case: `(rings, k_sub, nz)` of the hexagonal core, the group, the
/// device tolerance (`None`: an explicit threshold), the iterations and whether they converge.
struct PcgCase {
    label: &'static str,
    core: (usize, usize, usize),
    group: usize,
    devtol: Option<f64>,
    iters: usize,
    converges: bool,
}

/// The fused PCG step (`sp3_bsr2x2_spmv_dot_alpha_f64`, `sp3_pcg_xr_precond_dots_beta_f32_f64`,
/// `sp3_pcg_update_p_dev_f64`) reproduces the five-launch step bit for bit, with the device
/// tolerance (warm start) and with an explicit threshold (cold start), through convergence (the
/// converged iterations must stay no-ops) and on a grid of more than 256 reduction blocks.
#[test]
fn emulated_fused_pcg_matches_five_launch_sequence_bitwise() {
    let Some(emu) = emulator() else {
        return;
    };
    let cases = [
        PcgCase {
            label: "small_devtol_g1",
            core: (4, 1, 6),
            group: 1,
            devtol: Some(1.0e-2),
            iters: 22,
            converges: true,
        },
        PcgCase {
            label: "small_thresh_g1",
            core: (4, 1, 6),
            group: 1,
            devtol: None,
            iters: 22,
            converges: true,
        },
        PcgCase {
            label: "large_devtol_g0",
            core: (9, 2, 11),
            group: 0,
            devtol: Some(1.0e-12),
            iters: 1,
            converges: false,
        },
    ];
    for PcgCase {
        label,
        core: (rings, k_sub, nz),
        group,
        devtol,
        iters,
        converges,
    } in cases
    {
        let t0 = std::time::Instant::now();
        let (_, _, op, _) = core(false, rings, k_sub, nz, 2);
        let t_core = t0.elapsed().as_secs_f64();
        let bsr = op.within_group_sp3_bsr(group).unwrap();
        let n = usize::try_from(bsr.n_cells).unwrap();
        let mut rng = Lcg(901 + u64::try_from(n).unwrap());
        let b: Vec<f64> = (0..2 * n).map(|_| 0.2 + rng.next()).collect();
        let x0: Vec<f64> = (0..2 * n).map(|_| 0.5 * rng.next()).collect();
        let t1 = std::time::Instant::now();
        let five = run_pcg(emu, label, bsr, &b, &x0, devtol, iters, false);
        let fused = run_pcg(emu, label, bsr, &b, &x0, devtol, iters, true);
        for key in ["x", "r", "z", "p", "ap", "scalars"] {
            assert_bits(&format!("{label} {key}"), &fused[key], &five[key]);
        }
        let sc = &five["scalars"];
        assert_eq!(
            sc[7] != 0.0,
            converges,
            "{label}: converged flag {} after {} iterations",
            sc[7],
            sc[6]
        );
        eprintln!(
            "[emu] fused PCG {label}: {n} cells, {} reduction blocks, {} iterations active of {iters}, bit-identical (core {t_core:.1}s, runs {:.1}s)",
            pcg_grid(n),
            sc[6],
            t1.elapsed().as_secs_f64()
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Lane-batched PCG kernels against single-lane runs
// ---------------------------------------------------------------------------------------------

/// The BSR matrix of `base` with `shift` added to the diagonal entries of its diagonal blocks
/// (still SPD), for lanes with distinct operators on one pattern.
fn shifted(
    base: &atome_data::Bsr2x2MatrixF64,
    shift: f64,
) -> atome_data::Bsr2x2MatrixF64 {
    let mut m = base.clone();
    for row in 0..usize::try_from(m.n_cells).unwrap() {
        let (a, b) = (
            usize::try_from(m.indptr[row]).unwrap(),
            usize::try_from(m.indptr[row + 1]).unwrap(),
        );
        for k in a..b {
            if usize::try_from(m.indices[k]).unwrap() == row {
                m.blocks[k][0] += shift;
                m.blocks[k][3] += shift;
            }
        }
    }
    m
}

/// `iters` lane-batched PCG iterations of every lane (device tolerance, warm starts), each lane
/// first initialized by the single-lane kernels; `lane_on[l] == 0` keeps lane `l` out. Dumps
/// every lane's iterates (`x{l}`, ...) and its slot of the batch scalars (`scalars{l}`).
#[allow(
    clippy::too_many_arguments,
    reason = "one emulated lane-batched PCG run and its options"
)]
fn run_pcg_lanes(
    emu: &Emu,
    label: &str,
    bsrs: &[atome_data::Bsr2x2MatrixF64],
    bs: &[Vec<f64>],
    x0s: &[Vec<f64>],
    tols: &[f64],
    iters: usize,
    lane_on: &[i32],
    lane_init: bool,
) -> HashMap<String, Vec<f64>> {
    let lanes = bsrs.len();
    let n = usize::try_from(bsrs[0].n_cells).unwrap();
    let ndof = 2 * n;
    let to_i32 = |v: &[u32]| -> Vec<i32> {
        v.iter().map(|&u| i32::try_from(u).unwrap()).collect()
    };
    let mut sc = Script::new(&format!("lanes_{label}"));
    let rp = sc.i32s(emu, &to_i32(&bsrs[0].indptr));
    let ci = sc.i32s(emu, &to_i32(&bsrs[0].indices));
    let rg = pcg_grid(n);
    let part_stride = 3 * 512;
    let (nc, nd) = (Arg::I(i32_of(n)), Arg::I(i32_of(ndof)));
    let batch_scalars = sc.zeros(8 * lanes);
    let batch_part = sc.zeros(part_stride * lanes);
    let tickets = sc.i32s(emu, &vec![0; lanes]);
    let on = sc.i32s(emu, lane_on);
    let mut ids: Vec<[usize; 8]> = Vec::with_capacity(lanes);
    for l in 0..lanes {
        let vals: Vec<f64> = bsrs[l].blocks.iter().flatten().copied().collect();
        let bv = sc.f64s(emu, &vals);
        let inv = sc.f32s(emu, &vec![0.0_f32; 4 * n]);
        let bb = sc.f64s(emu, &bs[l]);
        let x = sc.f64s(emu, &x0s[l]);
        let r = sc.f64s(emu, &x0s[l]);
        let (z, p, ap) = (sc.zeros(ndof), sc.zeros(ndof), sc.zeros(ndof));
        let part = sc.zeros(3 * 512);
        let scalars = sc.zeros(8);
        sc.launch(
            "sp3_extract_diag_inv_f32",
            grid(n),
            256,
            &[nc, Arg::B(rp), Arg::B(ci), Arg::B(bv), Arg::B(inv)],
        );
        if !lane_init {
            sc.launch(
                "sp3_pcg_init_res_precond_f32_f64",
                rg,
                256,
                &[
                    nc,
                    Arg::I(0),
                    Arg::B(rp),
                    Arg::B(ci),
                    Arg::B(bv),
                    Arg::B(inv),
                    Arg::B(bb),
                    Arg::B(x),
                    Arg::B(r),
                    Arg::B(z),
                    Arg::B(p),
                    Arg::B(part),
                ],
            );
            sc.launch(
                "sp3_pcg_init_scalars_tol_f64",
                1,
                256,
                &[
                    Arg::I(i32_of(rg)),
                    Arg::D(tols[l]),
                    Arg::B(part),
                    Arg::B(scalars),
                ],
            );
            sc.copy(batch_scalars, 8 * l, scalars, 0, 8);
        }
        ids.push([bv, inv, x, r, z, p, ap, bb]);
    }
    let table = |sc: &mut Script, k: usize| -> usize {
        let v: Vec<usize> = ids.iter().map(|i| i[k]).collect();
        sc.ptrs(&v)
    };
    let (t_vals, t_inv, t_x, t_r, t_z, t_p, t_ap) = (
        table(&mut sc, 0),
        table(&mut sc, 1),
        table(&mut sc, 2),
        table(&mut sc, 3),
        table(&mut sc, 4),
        table(&mut sc, 5),
        table(&mut sc, 6),
    );
    if lane_init {
        // The PCG start of every lane in two launches, with per-lane tolerances.
        let t_b = table(&mut sc, 7);
        let tol_buf = sc.f64s(emu, tols);
        sc.launch_2d(
            "sp3_pcg_init_res_precond_lanes_f32_f64",
            (rg, lanes),
            256,
            &[
                nc,
                Arg::I(i32_of(part_stride)),
                Arg::B(rp),
                Arg::B(ci),
                Arg::B(t_vals),
                Arg::B(t_inv),
                Arg::B(t_b),
                Arg::B(t_x),
                Arg::B(t_r),
                Arg::B(t_z),
                Arg::B(t_p),
                Arg::B(on),
                Arg::B(batch_part),
            ],
        );
        sc.launch_2d(
            "sp3_pcg_init_scalars_tol_lanes_f64",
            (1, lanes),
            256,
            &[
                Arg::I(i32_of(rg)),
                Arg::I(i32_of(part_stride)),
                Arg::B(tol_buf),
                Arg::B(on),
                Arg::B(batch_part),
                Arg::B(batch_scalars),
            ],
        );
    }
    for _ in 0..iters {
        sc.launch_2d(
            "sp3_bsr2x2_spmv_dot_alpha_lanes_f64",
            (rg, lanes),
            256,
            &[
                nc,
                Arg::I(i32_of(part_stride)),
                Arg::B(rp),
                Arg::B(ci),
                Arg::B(t_vals),
                Arg::B(t_p),
                Arg::B(t_ap),
                Arg::B(on),
                Arg::B(batch_scalars),
                Arg::B(batch_part),
                Arg::B(tickets),
            ],
        );
        sc.launch_2d(
            "sp3_pcg_xr_precond_dots_beta_lanes_f32_f64",
            (rg, lanes),
            256,
            &[
                nc,
                Arg::I(i32_of(part_stride)),
                Arg::B(t_inv),
                Arg::B(t_p),
                Arg::B(t_ap),
                Arg::B(t_x),
                Arg::B(t_r),
                Arg::B(t_z),
                Arg::B(on),
                Arg::B(batch_scalars),
                Arg::B(batch_part),
                Arg::B(tickets),
            ],
        );
        sc.launch_2d(
            "sp3_pcg_update_p_lanes_f64",
            (grid(ndof), lanes),
            256,
            &[
                nd,
                Arg::B(t_z),
                Arg::B(t_p),
                Arg::B(on),
                Arg::B(batch_scalars),
            ],
        );
    }
    for (l, i) in ids.iter().enumerate() {
        for (key, id) in [
            ("x", i[2]),
            ("r", i[3]),
            ("z", i[4]),
            ("p", i[5]),
            ("ap", i[6]),
        ] {
            sc.dump(emu, &format!("{key}{l}"), id);
        }
    }
    sc.dump(emu, "batch_scalars", batch_scalars);
    let mut out = sc.run(emu);
    let all = out.remove("batch_scalars").unwrap();
    for l in 0..lanes {
        out.insert(format!("scalars{l}"), all[8 * l..8 * l + 8].to_vec());
    }
    out
}

/// The lane-batched PCG kernels reproduce, lane by lane, the single-lane fused kernels bit for
/// bit on lanes with distinct matrices and right-hand sides, and leave a disabled lane alone.
#[test]
fn emulated_lane_batched_pcg_matches_single_lanes_bitwise() {
    let Some(emu) = emulator() else {
        return;
    };
    let (_, _, op, _) = core(false, 4, 1, 6, 2);
    let base = op.within_group_sp3_bsr(1).unwrap();
    let n = usize::try_from(base.n_cells).unwrap();
    let bsrs: Vec<_> = [0.0, 0.002, 0.005]
        .iter()
        .map(|&d| shifted(base, d))
        .collect();
    let mut rng = Lcg(4242);
    let bs: Vec<Vec<f64>> = (0..3)
        .map(|_| (0..2 * n).map(|_| 0.2 + rng.next()).collect())
        .collect();
    let x0s: Vec<Vec<f64>> = (0..3)
        .map(|_| (0..2 * n).map(|_| 0.5 * rng.next()).collect())
        .collect();
    let (tols, iters) = ([1.0e-2, 3.0e-3, 2.0e-2], 22);
    let lanes = run_pcg_lanes(
        emu,
        "all",
        &bsrs,
        &bs,
        &x0s,
        &tols,
        iters,
        &[1, 1, 1],
        false,
    );
    let started = run_pcg_lanes(
        emu,
        "start",
        &bsrs,
        &bs,
        &x0s,
        &tols,
        iters,
        &[1, 1, 1],
        true,
    );
    for l in 0..3 {
        let single = run_pcg(
            emu,
            &format!("lane{l}"),
            &bsrs[l],
            &bs[l],
            &x0s[l],
            Some(tols[l]),
            iters,
            true,
        );
        for key in ["x", "r", "z", "p", "ap", "scalars"] {
            assert_bits(
                &format!("lane {l} {key}"),
                &lanes[&format!("{key}{l}")],
                &single[key],
            );
            assert_bits(
                &format!("lane-started lane {l} {key}"),
                &started[&format!("{key}{l}")],
                &single[key],
            );
        }
        eprintln!(
            "[emu] lane-batched PCG lane {l}: {} iterations active of {iters}, bit-identical to the single lane",
            single["scalars"][6]
        );
    }
    // A disabled lane keeps its post-initialization state (no iteration counted).
    let masked = run_pcg_lanes(
        emu,
        "masked",
        &bsrs,
        &bs,
        &x0s,
        &tols,
        iters,
        &[1, 0, 1],
        false,
    );
    let fresh =
        run_pcg_lanes(emu, "fresh", &bsrs, &bs, &x0s, &tols, 0, &[1, 1, 1], false);
    for key in ["x", "r", "z", "p", "scalars"] {
        assert_bits(
            &format!("masked lane {key}"),
            &masked[&format!("{key}1")],
            &fresh[&format!("{key}1")],
        );
    }
    for key in ["x", "scalars"] {
        assert_bits(
            &format!("lane 0 with lane 1 off {key}"),
            &masked[&format!("{key}0")],
            &lanes[&format!("{key}0")],
        );
    }
}

/// The lane-batched group set-up kernels (warm-start copy, scatter right-hand side, group flux
/// update) reproduce the single-lane kernels bit for bit on lanes with distinct data, and leave a
/// disabled lane alone.
#[test]
fn emulated_lane_batched_group_setup_matches_single_lanes_bitwise() {
    let Some(emu) = emulator() else {
        return;
    };
    let (nc, ng, n_mat, g) = (300_usize, 3_usize, 4_usize, 1_usize);
    let lanes = 3_usize;
    let mut rng = Lcg(31_337);
    let mut f64s =
        |n: usize, lo: f64| -> Vec<f64> { (0..n).map(|_| lo + rng.next()).collect() };
    let rhs: Vec<Vec<f64>> = (0..lanes).map(|_| f64s(ng * nc * 2, -0.5)).collect();
    let vol: Vec<Vec<f64>> = (0..lanes).map(|_| f64s(nc, 0.5)).collect();
    let phi0: Vec<Vec<f64>> = (0..lanes).map(|_| f64s(nc * ng, 0.1)).collect();
    let xg: Vec<Vec<f64>> = (0..lanes).map(|_| f64s(2 * nc, -0.3)).collect();
    let mat_id: Vec<i32> = (0..nc).map(|i| i32_of(i % n_mat)).collect();
    let mut indptr = vec![0_i32];
    let mut other = Vec::new();
    for m in 0..n_mat {
        for gg in 0..ng {
            for src in 0..ng {
                if src != gg && (m + gg + src) % 2 == 0 {
                    other.push(i32_of(src));
                }
            }
            indptr.push(i32_of(other.len()));
        }
    }
    let vals: Vec<Vec<f64>> =
        (0..lanes).map(|_| f64s(other.len().max(1), 0.01)).collect();
    let on = [1_i32, 0, 1];
    let mut sc = Script::new("lanes_setup");
    let id = sc.i32s(emu, &mat_id);
    let ip = sc.i32s(emu, &indptr);
    let ot = sc.i32s(emu, &other);
    let on_b = sc.i32s(emu, &on);
    let (nc_a, ng_a, g_a) = (Arg::I(i32_of(nc)), Arg::I(i32_of(ng)), Arg::I(i32_of(g)));
    // Two copies of every lane, `[rhs, vol, vals, phi0, b, x_g, x_all, copy target]`: one for the
    // single-lane kernels, one for the lane-batched ones.
    let mut copies: Vec<Vec<[usize; 8]>> = vec![Vec::new(), Vec::new()];
    for set in &mut copies {
        for l in 0..lanes {
            set.push([
                sc.f64s(emu, &rhs[l]),
                sc.f64s(emu, &vol[l]),
                sc.f64s(emu, &vals[l]),
                sc.f64s(emu, &phi0[l]),
                sc.zeros(2 * nc),
                sc.f64s(emu, &xg[l]),
                sc.f64s(emu, &rhs[l]),
                sc.zeros(2 * nc),
            ]);
        }
    }
    let (single, batched) = (copies[0].clone(), copies[1].clone());
    for (l, s) in single.iter().enumerate() {
        if on[l] == 0 {
            continue;
        }
        sc.launch(
            "sp3_group_scatter_rhs_f64",
            grid(nc),
            256,
            &[
                nc_a,
                ng_a,
                g_a,
                Arg::B(s[0]),
                Arg::B(s[1]),
                Arg::B(id),
                Arg::B(ip),
                Arg::B(ot),
                Arg::B(s[2]),
                Arg::B(s[3]),
                Arg::B(s[4]),
            ],
        );
        sc.copy(s[7], 0, s[6], g * 2 * nc, 2 * nc);
        sc.launch(
            "sp3_update_phi0_group_f64",
            grid(nc),
            256,
            &[nc_a, ng_a, g_a, Arg::B(s[5]), Arg::B(s[3]), Arg::B(s[6])],
        );
    }
    let t: Vec<usize> = (0..8)
        .map(|k| {
            let v: Vec<usize> = batched.iter().map(|i| i[k]).collect();
            sc.ptrs(&v)
        })
        .collect();
    let (t_id, t_ip, t_ot) = (sc.ptrs(&[id; 3]), sc.ptrs(&[ip; 3]), sc.ptrs(&[ot; 3]));
    sc.launch_2d(
        "sp3_group_scatter_rhs_lanes_f64",
        (grid(nc), lanes),
        256,
        &[
            nc_a,
            ng_a,
            g_a,
            Arg::B(t[0]),
            Arg::B(t[1]),
            Arg::B(t_id),
            Arg::B(t_ip),
            Arg::B(t_ot),
            Arg::B(t[2]),
            Arg::B(t[3]),
            Arg::B(t[4]),
            Arg::B(on_b),
        ],
    );
    sc.launch_2d(
        "sp3_copy_lanes_f64",
        (grid(2 * nc), lanes),
        256,
        &[
            Arg::I(i32_of(2 * nc)),
            Arg::L(i64_of(g * 2 * nc)),
            Arg::B(t[6]),
            Arg::B(t[7]),
            Arg::B(on_b),
        ],
    );
    sc.launch_2d(
        "sp3_update_phi0_group_lanes_f64",
        (grid(nc), lanes),
        256,
        &[
            nc_a,
            ng_a,
            g_a,
            Arg::B(t[5]),
            Arg::B(t[3]),
            Arg::B(t[6]),
            Arg::B(on_b),
        ],
    );
    let names = [(4_usize, "b"), (3, "phi0"), (6, "x_all"), (7, "copied")];
    for l in 0..lanes {
        for (k, name) in names {
            sc.dump(emu, &format!("single_{name}{l}"), single[l][k]);
            sc.dump(emu, &format!("batched_{name}{l}"), batched[l][k]);
        }
    }
    let out = sc.run(emu);
    for (l, &lane_on) in on.iter().enumerate() {
        for (_, name) in names {
            let got = &out[&format!("batched_{name}{l}")];
            let want = &out[&format!("single_{name}{l}")];
            // A disabled lane is untouched in both runs, so its buffers still agree.
            assert_bits(&format!("lane {l} (on {lane_on}) {name}"), got, want);
        }
    }
    eprintln!(
        "[emu] lane-batched group set-up ({lanes} lanes, one disabled): bit-identical to the single lanes"
    );
}

#[test]
fn emulate_var_partition_cmfd_bit_exact() {
    let Some(emu) = emulator() else {
        return;
    };
    let coords = hex_ring_coords(1);
    let center_sa = coords.iter().position(|c| c.q == 0 && c.r == 0).unwrap();
    let hex_regs: Vec<usize> = coords
        .iter()
        .enumerate()
        .map(|(i, _)| usize::from(i == center_sa))
        .collect();
    let cutouts = vec![
        (center_sa, CutoutKind::Scp31),
        (0_usize, CutoutKind::Mox271),
    ];
    let base = PinCutoutHex2dMesh::new(
        &coords,
        &hex_regs,
        17.90,
        HexSubdivision::Tri(1),
        &cutouts,
        None,
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let nz = 3_usize;
    let z: Vec<f64> = (0..=nz).map(|k| 100.0 * usize_to_f64(k) / 3.0).collect();
    let mut reg_3d = Vec::with_capacity(nz * base.num_cells());
    for iz in 0..nz {
        if iz == 0 || iz + 1 == nz {
            reg_3d.extend(std::iter::repeat_n(2_usize, base.num_cells()));
        } else {
            reg_3d.extend_from_slice(base.cell_regions());
        }
    }
    let mesh = PinCutoutHexZMesh::new(
        base,
        z,
        Some(reg_3d.clone()),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .unwrap();
    let (_, indptr) = mesh.sa_assembly_partition_3d().unwrap();
    let partition = SpatialPartition::try_new(mesh.num_cells(), indptr).unwrap();
    let xs = build_xs(&reg_3d, 2);
    let op = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg())
        .assemble_system(&mesh, &xs)
        .unwrap();
    let cfg = CmfdConfig::default();

    let cap_fwd = RefCell::new(Capture::default());
    let fwd = solve_eigenvalue_cmfd_resident_partitioned(
        &mesh,
        &xs,
        &op,
        &eigen_cfg(),
        &cfg,
        &tol(),
        None,
        &partition,
        |t| {
            cap_fwd.borrow_mut().tables = Some(Tables::from(t));
            Ok(Tap {
                inner: HostResidentBackend::new(&op, t),
                n: op.total_dof(),
                cap: &cap_fwd,
            })
        },
    )
    .unwrap();
    check_captured(emu, "m9_var_part_fwd", &op, &cap_fwd.borrow());

    let cap_adj = RefCell::new(Capture::default());
    let _adj = solve_adjoint_cmfd_resident_partitioned(
        &mesh,
        &xs,
        &op,
        &eigen_cfg(),
        &cfg,
        &tol(),
        Some(fwd.solution.keff),
        None,
        &partition,
        |t| {
            cap_adj.borrow_mut().tables = Some(Tables::from(t));
            Ok(Tap {
                inner: HostResidentBackend::new(&op, t),
                n: op.total_dof(),
                cap: &cap_adj,
            })
        },
    )
    .unwrap();
    check_captured(emu, "m9_var_part_adj", &op, &cap_adj.borrow());
}

#[test]
fn emulated_coarse_bicgstab_1block_matches_host_bitwise() {
    use CoarseSlot::{P, Phi, PhiT, Q, R, R0, Rhs, S, T, V, Y, Z};

    let Some(emu) = emulator() else {
        return;
    };

    for (case, &n) in [17_usize, 600].iter().enumerate() {
        let (ptr, idx, val, diag, df, phi) =
            synthetic(n, 101 + u64::try_from(case).unwrap());
        let sys = CoarseSystem {
            n,
            indptr: &ptr,
            indices: &idx,
            values: &val,
            diag: &diag,
            diag_f: &df,
            phi_init: &phi,
        };
        let mut host = HostCoarseLinAlg::new();
        host.load(&sys).unwrap();
        let inv_ks = 0.85_f64;
        let tol_lin = 1.0e-12_f64;
        let max_iter = 200_usize;
        host.apply_f(Phi, Q).unwrap();
        host.scale_copy(1.0 - inv_ks, Q, Rhs).unwrap();
        let mut b_vec = vec![0.0_f64; n];
        let mut x0_vec = vec![0.0_f64; n];
        host.read(Rhs, &mut b_vec).unwrap();
        host.read(Phi, &mut x0_vec).unwrap();

        // Exact primitive HostCoarseLinAlg BiCGSTAB reference (mirrors coarse_iter.rs::bicgstab).
        let [bb, _, _] = host.dot3(Rhs, Rhs).unwrap();
        let b_norm = bb.sqrt();
        let abs_tol = tol_lin * b_norm;
        let breakdown = 1.0e-30 * (b_norm * b_norm).max(1.0e-300);
        host.scale_copy(1.0, Phi, PhiT).unwrap();
        host.spmv(inv_ks, PhiT, V).unwrap();
        host.axpby(1.0, Rhs, -1.0, V, R).unwrap();
        let [rr, _, _] = host.dot3(R, R).unwrap();
        let mut host_iters = 0_usize;
        if rr.sqrt() > abs_tol {
            host.scale_copy(1.0, R, R0).unwrap();
            host.scale_copy(1.0, R, P).unwrap();
            let mut rho = rr;
            for iter in 0..max_iter {
                host.jacobi(inv_ks, P, Y).unwrap();
                host.spmv(inv_ks, Y, V).unwrap();
                let [_, rv, _] = host.dot3(V, R0).unwrap();
                assert!(rv.abs() > breakdown && rv.is_finite());
                let alpha = rho / rv;
                host.axpby(1.0, R, -alpha, V, S).unwrap();
                host.jacobi(inv_ks, S, Z).unwrap();
                host.spmv(inv_ks, Z, T).unwrap();
                let [tt, ts, ss] = host.dot3(T, S).unwrap();
                if ss.sqrt() <= abs_tol {
                    host.axpy(alpha, Y, PhiT).unwrap();
                    host_iters = iter + 1;
                    break;
                }
                let omega = ts / tt;
                host.bicg_xr(alpha, omega).unwrap();
                let [rr_new, rho_new, _] = host.dot3(R, R0).unwrap();
                if rr_new.sqrt() <= abs_tol {
                    host_iters = iter + 1;
                    break;
                }
                let beta = (rho_new / rho) * (alpha / omega);
                host.bicg_p(beta, omega).unwrap();
                rho = rho_new;
            }
        }
        assert!(
            host_iters > 0,
            "n={n} test case should run >=1 BiCGSTAB iteration"
        );
        let mut host_x = vec![0.0_f64; n];
        let mut host_r = vec![0.0_f64; n];
        host.read(PhiT, &mut host_x).unwrap();
        host.read(R, &mut host_r).unwrap();

        // Single-CTA persistent coarse_bicgstab_1block_f64 under C++20 -ffp-contract=off.
        let ptr_i: Vec<i32> = ptr.iter().map(|&v| i32::try_from(v).unwrap()).collect();
        let idx_i: Vec<i32> = idx.iter().map(|&v| i32::try_from(v).unwrap()).collect();
        let mut sc = Script::new(&format!("coarse_bicg_direct_n{n}"));
        let b_ptr = sc.i32s(emu, &ptr_i);
        let b_idx = sc.i32s(emu, &idx_i);
        let b_val = sc.f64s(emu, &val);
        let b_diag = sc.f64s(emu, &diag);
        let b_df = sc.f64s(emu, &df);
        let bb_buf = sc.f64s(emu, &b_vec);
        let bx0_buf = sc.f64s(emu, &x0_vec);
        let phit = sc.zeros(n);
        let r = sc.zeros(n);
        let r0 = sc.zeros(n);
        let p = sc.zeros(n);
        let y = sc.zeros(n);
        let v = sc.zeros(n);
        let s = sc.zeros(n);
        let z = sc.zeros(n);
        let t = sc.zeros(n);
        let status = sc.i32s(emu, &[0, 0]);
        let rg = coarse_reduce_grid(n);
        sc.launch(
            "coarse_bicgstab_1block_f64",
            1,
            256,
            &[
                Arg::I(i32_of(n)),
                Arg::I(i32_of(rg)),
                Arg::D(inv_ks),
                Arg::D(tol_lin),
                Arg::I(i32_of(max_iter)),
                Arg::B(b_ptr),
                Arg::B(b_idx),
                Arg::B(b_val),
                Arg::B(b_diag),
                Arg::B(b_df),
                Arg::B(bb_buf),
                Arg::B(bx0_buf),
                Arg::B(phit),
                Arg::B(r),
                Arg::B(r0),
                Arg::B(p),
                Arg::B(y),
                Arg::B(v),
                Arg::B(s),
                Arg::B(z),
                Arg::B(t),
                Arg::B(status),
            ],
        );
        sc.dump(emu, "phit", phit);
        sc.dump(emu, "r", r);
        let out = sc.run(emu);
        assert_bits(
            &format!("n={n} coarse_bicgstab_1block phi_t"),
            &out["phit"][..n],
            &host_x,
        );
        assert_bits(
            &format!("n={n} coarse_bicgstab_1block r"),
            &out["r"][..n],
            &host_r,
        );
        eprintln!(
            "[emu] coarse_bicgstab_1block_f64 n={n} (vblocks={rg}, iters={host_iters}): BIT-EXACT vs HostCoarseLinAlg"
        );
    }
}
