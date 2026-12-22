// SPDX-License-Identifier: MIT

//! Host emulation of the CUDA kernels (`cmfd_resident.cu`, `sp3_bsr_kernels.cu`,
//! `cram16_batched.cu`, `subchannel_th.cu`), checked bit for bit / against CPU mirrors on any
//! machine with a C++20 compiler (no GPU needed).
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
    ATG_INT8_KERNEL_SRC, BlockRule, CMFD_RESIDENT_KERNEL_SRC, CRAM16_BATCHED_KERNEL_SRC,
    KERNEL_SIGS, ParamKind, SP3_BSR_KERNEL_SRC, SUBCHANNEL_TH_KERNEL_SRC,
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
static std::barrier<>* g_warp0_bar = nullptr;
static double g_shfl_buf[32];
double atome_subchannel_dyn_shmem[16384];

#define __global__
#define __restrict__
#define __shared__ static
#define __constant__ static const
#define __launch_bounds__(...)
#define __syncthreads() (g_bar->arrive_and_wait())
#define __device__
#define __forceinline__ inline

// Warp-0 shuffle emulation (all reduction kernels invoke __shfl_down_sync inside `if (tid < 32)`).
static inline double __shfl_down_sync(unsigned /*mask*/, double val, unsigned delta) {
    unsigned lane = threadIdx.x & 31u;
    g_shfl_buf[lane] = val;
    g_warp0_bar->arrive_and_wait();
    double out = (lane + delta < 32u) ? g_shfl_buf[lane + delta] : val;
    g_warp0_bar->arrive_and_wait();
    return out;
}

// Blocks run one after another, so the last block to take a ticket is the last block launched.
static inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline int atomicAdd(int* p, int v) { return std::atomic_ref<int>(*p).fetch_add(v); }
template <class T> static inline T __ldcg(const T* p) { return *p; }

#include "cmfd_resident.cu"
#include "sp3_bsr_kernels.cu"
#include "cram16_batched.cu"
#include "subchannel_th.cu"
#include "atg_int8_kernels.cu"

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
    std::barrier<> warp0_bar(static_cast<std::ptrdiff_t>(block < 32u ? block : 32u));
    std::barrier<> start(static_cast<std::ptrdiff_t>(block) + 1);
    std::barrier<> done(static_cast<std::ptrdiff_t>(block) + 1);
    g_bar = &bar;
    g_warp0_bar = &warp0_bar;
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
    g_warp0_bar = nullptr;
}

struct Arg { int32_t i = 0; long long l = 0; double d = 0.0; void* p = nullptr; };
struct Buf {
    std::vector<double> f;
    std::vector<int32_t> i;
    std::vector<long long> l;
    std::vector<float> s;
    std::vector<unsigned long long> u;
    std::vector<signed char> c;
    bool is_i = false;
    bool is_l = false;
    bool is_s = false;
    bool is_u = false;
    bool is_c = false;
};
static std::vector<Buf> bufs;

static void dispatch(const std::string& name, unsigned grid, unsigned grid_y, unsigned block, const std::vector<Arg>& a);
static void* buf_ptr(Buf& b) {
    if (b.is_i) return static_cast<void*>(b.i.data());
    if (b.is_l) return static_cast<void*>(b.l.data());
    if (b.is_s) return static_cast<void*>(b.s.data());
    if (b.is_u) return static_cast<void*>(b.u.data());
    if (b.is_c) return static_cast<void*>(b.c.data());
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
            b.is_l = (ty == "l");
            b.is_s = (ty == "s");
            b.is_u = false;
            b.is_c = (ty == "c");
            if (b.is_i) b.i.assign(n, 0);
            else if (b.is_l) b.l.assign(n, 0);
            else if (b.is_s) b.s.assign(n, 0.0f);
            else if (b.is_c) b.c.assign(n, 0);
            else b.f.assign(n, 0.0);
            if (path != "-") {
                std::ifstream f(path, std::ios::binary);
                if (b.is_i) f.read(reinterpret_cast<char*>(b.i.data()), static_cast<std::streamsize>(n * 4));
                else if (b.is_l) f.read(reinterpret_cast<char*>(b.l.data()), static_cast<std::streamsize>(n * 8));
                else if (b.is_s) f.read(reinterpret_cast<char*>(b.s.data()), static_cast<std::streamsize>(n * 4));
                else if (b.is_c) f.read(reinterpret_cast<char*>(b.c.data()), static_cast<std::streamsize>(n));
                else f.read(reinterpret_cast<char*>(b.f.data()), static_cast<std::streamsize>(n * 8));
                if (!f) { fprintf(stderr, "short buffer file %s\n", path.c_str()); return 3; }
            }
        } else if (op == "copy") {
            // copy <dst> <dst_off> <src> <src_off> <n>: f64 elements.
            size_t d, doff, sidx, soff, n;
            in >> d >> doff >> sidx >> soff >> n;
            std::memcpy(bufs[d].f.data() + doff, bufs[sidx].f.data() + soff, n * sizeof(double));
        } else if (op == "ptrs") {
            // ptrs <id> <buf ids...>: an unsigned long long table of the listed buffers' addresses.
            size_t id; in >> id;
            if (bufs.size() <= id) bufs.resize(id + 1);
            std::vector<unsigned long long> table;
            size_t src;
            while (in >> src) table.push_back(reinterpret_cast<unsigned long long>(buf_ptr(bufs[src])));
            Buf& b = bufs[id];
            b.is_i = false; b.is_s = false; b.is_c = false; b.is_u = true;
            b.u = table;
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
            if (b.is_s) {
                std::vector<double> widened(b.s.size());
                for (size_t k = 0; k < b.s.size(); ++k) widened[k] = static_cast<double>(b.s[k]);
                f.write(reinterpret_cast<const char*>(widened.data()), static_cast<std::streamsize>(widened.size() * 8));
            } else if (b.is_l) {
                f.write(reinterpret_cast<const char*>(b.l.data()), static_cast<std::streamsize>(b.l.size() * 8));
            } else {
                f.write(reinterpret_cast<const char*>(b.f.data()), static_cast<std::streamsize>(b.f.size() * 8));
            }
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
        ParamKind::MutI64 => {
            format!("static_cast<long long*>(a[{k}].p)")
        }
        ParamKind::ConstU64 => {
            format!("static_cast<const unsigned long long*>(a[{k}].p)")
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
        .or_else(|| src.find(&format!("void\n{name}(")))
        .or_else(|| src.find(&format!("{name}(")))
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
const EMULATED: [(&str, &str); 5] = [
    ("cmfd_resident", CMFD_RESIDENT_KERNEL_SRC),
    ("sp3_bsr_kernels", SP3_BSR_KERNEL_SRC),
    ("cram16_batched", CRAM16_BATCHED_KERNEL_SRC),
    ("subchannel_th", SUBCHANNEL_TH_KERNEL_SRC),
    ("atg_int8_kernels", ATG_INT8_KERNEL_SRC),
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
        let launcher = if sig.block != BlockRule::Any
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

    fn i8s(&mut self, emu: &Emu, v: &[i8]) -> usize {
        let id = self.bufs;
        self.bufs += 1;
        let p = self.path(emu, &format!("buf{id}"));
        let bytes: Vec<u8> = v.iter().map(|&x| x.to_ne_bytes()[0]).collect();
        std::fs::write(&p, bytes).unwrap();
        self.lines
            .push(format!("buf {id} c {} {}", v.len(), p.display()));
        id
    }

    fn zeros_f32(&mut self, n: usize) -> usize {
        let id = self.bufs;
        self.bufs += 1;
        self.lines.push(format!("buf {id} s {n} -"));
        id
    }

    fn zeros_i64(&mut self, n: usize) -> usize {
        let id = self.bufs;
        self.bufs += 1;
        self.lines.push(format!("buf {id} l {} -", n.max(1)));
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
    let raw: Vec<f64> = (0..ng)
        .map(|g| 0.5_f64.powi(i32::try_from(g).unwrap()))
        .collect();
    let total: f64 = raw.iter().sum();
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
                inv_vel: vec![5.0e-9; ng],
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
                dense[g * ng + g] = s_t - sa - down;
                if g + 1 < ng {
                    dense[(g + 1) * ng + g] = down;
                }
                let c = if reg == 2 { 0.0 } else { raw[g] / total };
                st.sig_t.push(s_t);
                st.sig_tr.push(s_t);
                st.sig_t2.push(s_t);
                st.d0.push(1.0 / (3.0 * s_t));
                st.d2.push(9.0 / (35.0 * s_t));
                st.sig_a.push(sa);
                st.nu_sig_f.push(nsf);
                st.chi.push(c);
                st.chi_p.push(c);
                st.chi_d.push(c);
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
        BoundaryCond::Vacuum,
    )
    .unwrap();
    if sector {
        base.apply_sector120_symmetry_bcs(rings, ng).unwrap();
    }
    let mesh =
        HexZMesh::new(base, z, Some(reg_3d.clone()), BoundaryCond::Vacuum).unwrap();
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
            panic!("expected 13 f64 buffers")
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
        "coarse_bicg_init_r_f64",
        "coarse_bicg_p_y_f64",
        "coarse_bicg_spmv_rv_f64",
        "coarse_bicg_s_z_f64",
        "coarse_bicg_spmv_ts_f64",
        "coarse_bicg_xr_rho_f64",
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
        BoundaryCond::Vacuum,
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
    let mesh =
        PinCutoutHexZMesh::new(base, z, Some(reg_3d.clone()), BoundaryCond::Vacuum)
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

/// Emulates zone-fastest coalesced `cram16_batched_ipf_f64` across multiple closed decay chains
/// (including stiff rates exercising Smith's overflow-safe complex division) against exact
/// matrix-exponential solutions and verifies atom conservation + singular pivot NaN detection.
#[test]
fn emulated_cram16_batched_matches_exact_decay_and_stiff_chains() {
    let Some(emu) = emulator() else {
        return;
    };
    // 3-nuclide closed Bateman chain: A -> B -> C (stable):
    //   dA/dt = -l1 A, dB/dt = l1 A - l2 B, dC/dt = l2 B
    let n_rows = 3_usize;
    let row_ptr = [0_i32, 1, 3, 4];
    let col_idx = [0_i32, 0, 1, 1];
    let nnz = col_idx.len();
    // Zone 0: moderate rates; Zone 1: faster rates; Zone 2: very stiff short-lived decay.
    let specs: [(f64, f64, f64); 3] = [
        (1.0e-3, 3.0e-4, 500.0),
        (5.0e-3, 1.5e-3, 250.0),
        (1.0e155, 2.0e-3, 100.0), // l1 * dt = 1e157 would overflow naive dr^2 + di^2!
    ];
    let n_zones = specs.len();
    let mut vals_flat = Vec::with_capacity(n_zones * nnz);
    let mut dts = Vec::with_capacity(n_zones);
    let mut inits_flat = Vec::with_capacity(n_zones * n_rows);
    for &(l1, l2, dt) in &specs {
        vals_flat.extend_from_slice(&[-l1, l1, -l2, l2]);
        dts.push(dt);
        inits_flat.extend_from_slice(&[1.0, 0.25, 0.10]);
    }

    let mut sc = Script::new("cram16_batched_coalesced");
    let b_rp = sc.i32s(emu, &row_ptr);
    let b_ci = sc.i32s(emu, &col_idx);
    let b_vals = sc.f64s(emu, &vals_flat);
    let b_dt = sc.f64s(emu, &dts);
    let b_init = sc.f64s(emu, &inits_flat);
    let b_out = sc.zeros(n_zones * n_rows);
    let b_wre = sc.zeros(n_zones * n_rows * n_rows);
    let b_wim = sc.zeros(n_zones * n_rows * n_rows);
    let b_rre = sc.zeros(n_zones * n_rows);
    let b_rim = sc.zeros(n_zones * n_rows);
    sc.launch(
        "cram16_batched_ipf_f64",
        1,
        128,
        &[
            Arg::I(i32_of(n_zones)),
            Arg::I(i32_of(n_rows)),
            Arg::I(i32_of(nnz)),
            Arg::B(b_rp),
            Arg::B(b_ci),
            Arg::B(b_vals),
            Arg::B(b_dt),
            Arg::I(1),
            Arg::I(1),
            Arg::B(b_init),
            Arg::B(b_out),
            Arg::B(b_wre),
            Arg::B(b_wim),
            Arg::B(b_rre),
            Arg::B(b_rim),
        ],
    );
    sc.dump(emu, "out", b_out);
    let out = sc.run(emu);
    let got = &out["out"];

    for (z, &(l1, l2, dt)) in specs.iter().enumerate() {
        let s = &got[z * n_rows..(z + 1) * n_rows];
        assert!(
            s.iter().all(|v| v.is_finite()),
            "zone {z} produced non-finite output: {s:?}"
        );
        // Exact analytical Bateman solution:
        let (a0, b0, c0) = (1.0_f64, 0.25_f64, 0.10_f64);
        let e1 = (-l1 * dt).exp();
        let e2 = (-l2 * dt).exp();
        let a_ref = a0 * e1;
        let b_ref = b0 * e2 + a0 * (l1 / (l2 - l1)) * (e1 - e2);
        let c_ref = (a0 + b0 + c0) - a_ref - b_ref;
        let ref_vec = [a_ref, b_ref, c_ref];
        let max_err = s
            .iter()
            .zip(&ref_vec)
            .map(|(g, r)| (g - r).abs())
            .fold(0.0_f64, f64::max);
        let atom_err = ((s[0] + s[1] + s[2]) - (a0 + b0 + c0)).abs() / (a0 + b0 + c0);
        assert!(
            max_err < 1.0e-11,
            "zone {z} CRAM-16 mismatch: got={s:?} ref={ref_vec:?} max_err={max_err:e}"
        );
        assert!(
            atom_err < 1.0e-13,
            "zone {z} atom conservation error {atom_err:e}"
        );
        eprintln!(
            "[emu] cram16_batched zone {z} (l1={l1:.1e}): max_err={max_err:.2e}, atom_err={atom_err:.2e}"
        );
    }
}

/// Emulates the coalesced `[sa][iz][sc|pin]` dynamic-shmem `subchannel_axial_march_block_f64`,
/// `subchannel_pin_tdma_f64`, and `subchannel_reduce_sa_feedback_f64` kernels against CPU
/// `atome_th::solve_subchannel_assembly_steady`.
#[test]
fn emulated_subchannel_th_and_pin_tdma_match_cpu() {
    use atome_cuda::subchannel_gpu::{
        transpose_sa_device_to_item_axial, transpose_sa_item_axial_to_device,
    };
    use atome_data::{Kelvin, Pascal};
    use atome_kernel::subchannel::ct_wire_mixing_f64;
    use atome_th::{
        Clad316TiSpec, CoolantEos, GapModel, MoxFuelSpec, NusseltModel, PinGeometry,
        RadialMesh, SodiumFinkLeibowitz, SubchannelAssemblySpec, SubchannelConfig,
        SubchannelGraph, compute_subchannel_flow_split, solve_subchannel_assembly_steady,
    };
    let Some(emu) = emulator() else {
        return;
    };

    let nz = 2_usize;
    let graph = SubchannelGraph::superphenix_mox_271().unwrap();
    let spec = SubchannelAssemblySpec {
        graph,
        dz_m: vec![0.15_f64; nz],
        k_orif_inlet: 16.5,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(16, 6)).unwrap(),
        fuel: MoxFuelSpec::superphenix_ic(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::SchadModified,
    };
    let g = &spec.graph;
    let cfg = SubchannelConfig::default();
    let mdot_sa = 95.0_f64;
    let t_in = 668.15_f64;
    let p_out = 2.0e5_f64;
    let mut pin_power = vec![0.0_f64; g.n_pins * nz];
    for p in 0..g.n_pins {
        let tilt = 1.0 + 0.15 * (usize_to_f64(p) / usize_to_f64(g.n_pins) - 0.5);
        for iz in 0..nz {
            pin_power[p * nz + iz] = 2_500.0 * tilt * (0.8 + 0.1 * usize_to_f64(iz));
        }
    }
    let cpu =
        solve_subchannel_assembly_steady(&spec, &pin_power, mdot_sa, t_in, p_out, &cfg)
            .unwrap();

    // Prepare host inputs matching GpuSubchannelEngine.
    let adj_gap_over_dist: Vec<f64> = g
        .adj_gap_width_m
        .iter()
        .zip(&g.adj_centroid_dist_m)
        .map(|(&gw, &d)| gw / d)
        .collect();
    let eos = SodiumFinkLeibowitz;
    let rho_in = eos.density(Kelvin::new(t_in), Pascal::new(p_out)).unwrap();
    let mu_in = eos
        .viscosity(Kelvin::new(t_in), Pascal::new(p_out))
        .unwrap();
    let (x_split, m_sub) =
        compute_subchannel_flow_split(g, mdot_sa, rho_in, mu_in).unwrap();
    let u_b = mdot_sa / (rho_in * g.bundle.a_flow_m2);
    let re_b = rho_in * u_b * g.bundle.d_h_m / mu_in;
    let (eps1, c1l, kap) = ct_wire_mixing_f64(
        re_b,
        g.bundle.p_over_d,
        g.bundle.hw_over_d,
        g.bundle.d_wire_m / g.bundle.d_pin_m,
        g.pin_wall_dist_m / g.bundle.d_pin_m,
    )
    .unwrap();
    let mix = [eps1, c1l, kap, u_b * x_split[0], u_b * x_split[1]];
    let delta_gap_m = match spec.gap {
        GapModel::RossStoute(rp) => rp.delta_gap_m,
        GapModel::Constant(_) => panic!("expected RossStoute"),
    };
    let pwr_dev = transpose_sa_item_axial_to_device(1, g.n_pins, nz, &pin_power);

    let mut sc = Script::new("subchannel_mox271");
    let b_adj_rp = sc.i32s(emu, &g.adj_row_ptr);
    let b_adj_ci = sc.i32s(emu, &g.adj_col_idx);
    let b_gap_d = sc.f64s(emu, &adj_gap_over_dist);
    let b_gw = sc.f64s(emu, &g.adj_gap_width_m);
    let b_sw = sc.i8s(emu, &g.adj_swirl_dir);
    let b_sp_rp = sc.i32s(emu, &g.sub_pin_row_ptr);
    let b_sp_ci = sc.i32s(emu, &g.sub_pin_col_idx);
    let b_sp_w = sc.f64s(emu, &g.sub_pin_weight);
    let b_dz = sc.f64s(emu, &spec.dz_m);
    let b_pwr = sc.f64s(emu, &pwr_dev);
    let b_msub = sc.f64s(emu, &m_sub);
    let b_mix = sc.f64s(emu, &mix);
    let b_tin = sc.f64s(emu, &[t_in]);
    let b_h_sub = sc.zeros(g.n_sub * nz);
    let b_t_sub = sc.zeros(g.n_sub * nz);
    let b_hconv = sc.zeros(nz);

    sc.launch(
        "subchannel_axial_march_block_f64",
        1,
        256,
        &[
            Arg::I(1),
            Arg::I(i32_of(g.n_sub)),
            Arg::I(i32_of(nz)),
            Arg::D(g.d_h_m[0]),
            Arg::D(g.bundle.a_flow_m2),
            Arg::D(g.bundle.d_h_m),
            Arg::D(g.bundle.p_over_d),
            Arg::I(0),
            Arg::D(0.0),
            Arg::B(b_adj_rp),
            Arg::B(b_adj_ci),
            Arg::B(b_gap_d),
            Arg::B(b_gw),
            Arg::B(b_sw),
            Arg::B(b_sp_rp),
            Arg::B(b_sp_ci),
            Arg::B(b_sp_w),
            Arg::I(i32_of(g.n_pins)),
            Arg::B(b_dz),
            Arg::B(b_pwr),
            Arg::B(b_msub),
            Arg::B(b_mix),
            Arg::B(b_tin),
            Arg::I(i32::from(cfg.enable_wire_mixing)),
            Arg::I(i32::from(cfg.enable_edge_swirl)),
            Arg::I(i32::from(cfg.enable_conduction)),
            Arg::D(cfg.layer_tol_rel),
            Arg::B(b_h_sub),
            Arg::B(b_t_sub),
            Arg::B(b_hconv),
        ],
    );

    let b_ps_rp = sc.i32s(emu, &g.pin_sub_row_ptr);
    let b_ps_ci = sc.i32s(emu, &g.pin_sub_col_idx);
    let b_ps_w = sc.f64s(emu, &g.pin_sub_weight);
    let b_s_area = sc.f64s(emu, &spec.pin_mesh.area);
    let b_s_dr = sc.f64s(emu, &spec.pin_mesh.dr);
    let b_f_r = sc.f64s(emu, &spec.pin_mesh.r_hi);
    let b_favg = sc.zeros(g.n_pins * nz);
    let b_fmax = sc.zeros(g.n_pins * nz);
    let b_ci = sc.zeros(g.n_pins * nz);
    let b_co = sc.zeros(g.n_pins * nz);
    let nr = spec.pin_mesh.geom.n_radial();
    let nf = spec.pin_mesh.geom.n_fuel;
    let x_stoich = 2.0 - spec.fuel.om_ratio;
    sc.launch(
        "subchannel_pin_tdma_f64",
        g.n_pins.div_ceil(128),
        128,
        &[
            Arg::I(1),
            Arg::I(i32_of(g.n_pins)),
            Arg::I(i32_of(g.n_sub)),
            Arg::I(i32_of(nz)),
            Arg::I(i32_of(nr)),
            Arg::I(i32_of(nf)),
            Arg::D(spec.pin_mesh.geom.r_fo_m),
            Arg::D(spec.pin_mesh.geom.r_ci_m),
            Arg::D(spec.pin_mesh.geom.r_co_m),
            Arg::D(spec.pin_mesh.area_fuel),
            Arg::D(delta_gap_m),
            Arg::D(x_stoich),
            Arg::D(spec.fuel.porosity),
            Arg::D(spec.fuel.burnup_gwd_thm),
            Arg::D(cfg.pin_cfg.picard_tol_k),
            Arg::I(i32_of(cfg.pin_cfg.max_picard_iters)),
            Arg::B(b_ps_rp),
            Arg::B(b_ps_ci),
            Arg::B(b_ps_w),
            Arg::B(b_s_area),
            Arg::B(b_s_dr),
            Arg::B(b_f_r),
            Arg::B(b_dz),
            Arg::B(b_pwr),
            Arg::B(b_t_sub),
            Arg::B(b_hconv),
            Arg::B(b_favg),
            Arg::B(b_fmax),
            Arg::B(b_ci),
            Arg::B(b_co),
        ],
    );

    let b_sub_area = sc.f64s(emu, &g.area_m2);
    let b_tna_avg = sc.zeros(nz);
    let b_tna_max = sc.zeros(nz);
    let b_tf_avg = sc.zeros(nz);
    let b_tf_max = sc.zeros(nz);
    let b_tci_max = sc.zeros(nz);
    let area_tot: f64 = g.area_m2.iter().sum();
    sc.launch(
        "subchannel_reduce_sa_feedback_f64",
        1,
        256,
        &[
            Arg::I(1),
            Arg::I(i32_of(g.n_sub)),
            Arg::I(i32_of(g.n_pins)),
            Arg::I(i32_of(nz)),
            Arg::D(1.0 / area_tot),
            Arg::D(1.0 / usize_to_f64(g.n_pins)),
            Arg::B(b_sub_area),
            Arg::B(b_t_sub),
            Arg::B(b_favg),
            Arg::B(b_fmax),
            Arg::B(b_ci),
            Arg::B(b_tna_avg),
            Arg::B(b_tna_max),
            Arg::B(b_tf_avg),
            Arg::B(b_tf_max),
            Arg::B(b_tci_max),
        ],
    );

    sc.dump(emu, "t_sub", b_t_sub);
    sc.dump(emu, "favg", b_favg);
    sc.dump(emu, "fmax", b_fmax);
    sc.dump(emu, "ci", b_ci);
    sc.dump(emu, "co", b_co);
    sc.dump(emu, "tna_avg", b_tna_avg);
    sc.dump(emu, "tf_max", b_tf_max);
    let out = sc.run(emu);

    let t_sub_host = transpose_sa_device_to_item_axial(1, g.n_sub, nz, &out["t_sub"]);
    let fmax_host = transpose_sa_device_to_item_axial(1, g.n_pins, nz, &out["fmax"]);
    let ci_host = transpose_sa_device_to_item_axial(1, g.n_pins, nz, &out["ci"]);
    let co_host = transpose_sa_device_to_item_axial(1, g.n_pins, nz, &out["co"]);
    let dt_na = t_sub_host
        .iter()
        .zip(&cpu.t_na_sub_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let dt_fmax = fmax_host
        .iter()
        .zip(&cpu.t_fuel_max_pin_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let dt_ci = ci_host
        .iter()
        .zip(&cpu.t_clad_in_pin_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let dt_co = co_host
        .iter()
        .zip(&cpu.t_clad_out_pin_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(dt_na <= 1.0e-8, "subchannel dt_na={dt_na:e} > 1e-8 K");
    assert!(dt_fmax <= 1.0e-8, "pin TDMA dt_fmax={dt_fmax:e} > 1e-8 K");
    assert!(dt_ci <= 1.0e-8, "pin TDMA dt_ci={dt_ci:e} > 1e-8 K");
    assert!(dt_co <= 1.0e-8, "pin TDMA dt_co={dt_co:e} > 1e-8 K");
    // Verify reduced summary matches host reduction of the same fields.
    for iz in 0..nz {
        let ref_tna_avg: f64 = (0..g.n_sub)
            .map(|sc_i| g.area_m2[sc_i] * t_sub_host[sc_i * nz + iz])
            .sum::<f64>()
            / area_tot;
        let ref_tf_max: f64 = (0..g.n_pins)
            .map(|p| fmax_host[p * nz + iz])
            .fold(0.0_f64, f64::max);
        assert!((out["tna_avg"][iz] - ref_tna_avg).abs() <= 1.0e-11);
        assert!((out["tf_max"][iz] - ref_tf_max).abs() <= 1.0e-12);
    }
    eprintln!(
        "[emu] subchannel_th MOX-271 (coalesced + dynamic shmem + parallel reductions): dt_na={dt_na:.2e} K, dt_fmax={dt_fmax:.2e} K"
    );
}

/// Emulates `sp3_reconstruct_pins_f64` (including zero-pin reflector SA) and
/// `sp3_extract_diag_inv_f32` (including singular diagonal block identity fallback).
#[test]
fn emulated_sp3_pin_recon_and_extract_diag_inv_singular_fallback() {
    let Some(emu) = emulator() else {
        return;
    };
    let mut sc = Script::new("sp3_recon_and_diag_inv");
    // 3 SAs: 4 pins, 0 pins (reflector), 2 pins.
    let b_off = sc.i32s(emu, &[0, 4, 4, 6]);
    let b_sa = sc.f64s(emu, &[400.0, 0.0, 100.0]);
    let b_ff = sc.f64s(emu, &[0.9, 1.1, 1.0, 1.0, 0.8, 1.2]);
    let b_pins = sc.zeros(6);
    sc.launch(
        "sp3_reconstruct_pins_f64",
        3,
        256,
        &[
            Arg::I(3),
            Arg::B(b_off),
            Arg::B(b_sa),
            Arg::B(b_ff),
            Arg::B(b_pins),
        ],
    );

    // 2 cells: cell 0 has invertible diag [[4, 1], [1, 2]] (det=7), cell 1 has singular [[0,0],[0,0]].
    let b_rp = sc.i32s(emu, &[0, 1, 2]);
    let b_ci = sc.i32s(emu, &[0, 1]);
    let b_vals = sc.f64s(emu, &[4.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0]);
    let b_inv = sc.zeros_f32(8);
    sc.launch(
        "sp3_extract_diag_inv_f32",
        1,
        256,
        &[
            Arg::I(2),
            Arg::B(b_rp),
            Arg::B(b_ci),
            Arg::B(b_vals),
            Arg::B(b_inv),
        ],
    );
    sc.dump(emu, "pins", b_pins);
    sc.dump(emu, "inv", b_inv);
    let out = sc.run(emu);

    let expect_pins = [90.0, 110.0, 100.0, 100.0, 40.0, 60.0];
    for (g, e) in out["pins"].iter().zip(&expect_pins) {
        assert!((g - e).abs() <= 1.0e-13, "pin recon got={g} expect={e}");
    }
    let inv = &out["inv"];
    assert!((inv[0] - 2.0 / 7.0).abs() < 1.0e-6);
    assert!((inv[1] + 1.0 / 7.0).abs() < 1.0e-6);
    assert!((inv[2] + 1.0 / 7.0).abs() < 1.0e-6);
    assert!((inv[3] - 4.0 / 7.0).abs() < 1.0e-6);
    // Singular block falls back cleanly to 2x2 identity.
    assert!((inv[4] - 1.0).abs() < 1.0e-7);
    assert!(inv[5].abs() < 1.0e-7);
    assert!(inv[6].abs() < 1.0e-7);
    assert!((inv[7] - 1.0).abs() < 1.0e-7);
}

/// Emulates `sp3_extract_diag_inv_f64` (exact FP64 inverse + singular identity fallback) and
/// the fused FP64-preconditioned PCG kernels against a pure-Rust FP64 block-Jacobi PCG oracle.
#[test]
fn emulated_extract_diag_inv_f64_and_fused_pcg_match_cpu_fp64() {
    let Some(emu) = emulator() else {
        return;
    };
    let mut sc = Script::new("sp3_extract_diag_inv_f64");
    let b_rp = sc.i32s(emu, &[0, 1, 2]);
    let b_ci = sc.i32s(emu, &[0, 1]);
    let b_vals = sc.f64s(emu, &[4.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0]);
    let b_inv = sc.zeros(8);
    sc.launch(
        "sp3_extract_diag_inv_f64",
        1,
        256,
        &[
            Arg::I(2),
            Arg::B(b_rp),
            Arg::B(b_ci),
            Arg::B(b_vals),
            Arg::B(b_inv),
        ],
    );
    sc.dump(emu, "inv", b_inv);
    let out = sc.run(emu);
    let inv = &out["inv"];
    assert!((inv[0] - 2.0 / 7.0).abs() <= 1.0e-15);
    assert!((inv[1] + 1.0 / 7.0).abs() <= 1.0e-15);
    assert!((inv[2] + 1.0 / 7.0).abs() <= 1.0e-15);
    assert!((inv[3] - 4.0 / 7.0).abs() <= 1.0e-15);
    assert!((inv[4] - 1.0).abs() <= 1.0e-15);
    assert!(inv[5].abs() <= 1.0e-15);
    assert!(inv[6].abs() <= 1.0e-15);
    assert!((inv[7] - 1.0).abs() <= 1.0e-15);

    // Run fused FP64-preconditioned PCG on a small 3D hexagonal core and compare vs CPU FP64.
    let (_, _, op, _) = core(false, 4, 1, 6, 2);
    let bsr = op.within_group_sp3_bsr(1).unwrap();
    let n = usize::try_from(bsr.n_cells).unwrap();
    let ndof = 2 * n;
    let b: Vec<f64> = (0..ndof).map(|i| 1.0 + 0.1 * usize_to_f64(i % 7)).collect();
    let x0 = vec![0.0_f64; ndof];
    let to_i32 = |v: &[u32]| -> Vec<i32> {
        v.iter().map(|&u| i32::try_from(u).unwrap()).collect()
    };
    let vals: Vec<f64> = bsr.blocks.iter().flatten().copied().collect();
    let rg = pcg_grid(n);
    let nc = Arg::I(i32_of(n));
    let nd = Arg::I(i32_of(ndof));
    let nb = Arg::I(i32_of(rg));
    let tol = 1.0e-10;
    let iters = 80_usize;

    let mut sp = Script::new("pcg_f64_precond");
    let rp = sp.i32s(emu, &to_i32(&bsr.indptr));
    let ci = sp.i32s(emu, &to_i32(&bsr.indices));
    let bv = sp.f64s(emu, &vals);
    let dinv = sp.zeros(4 * n);
    let bb = sp.f64s(emu, &b);
    let x = sp.f64s(emu, &x0);
    let r = sp.zeros(ndof);
    let z = sp.zeros(ndof);
    let p = sp.zeros(ndof);
    let ap = sp.zeros(ndof);
    let part = sp.zeros(3 * 512);
    let scalars = sp.zeros(8);
    let ticket = sp.i32s(emu, &[0]);

    sp.launch(
        "sp3_extract_diag_inv_f64",
        grid(n),
        256,
        &[nc, Arg::B(rp), Arg::B(ci), Arg::B(bv), Arg::B(dinv)],
    );
    sp.launch(
        "sp3_pcg_init_res_precond_f64_f64",
        rg,
        256,
        &[
            nc,
            Arg::I(1),
            Arg::B(rp),
            Arg::B(ci),
            Arg::B(bv),
            Arg::B(dinv),
            Arg::B(bb),
            Arg::B(x),
            Arg::B(r),
            Arg::B(z),
            Arg::B(p),
            Arg::B(part),
        ],
    );
    sp.launch(
        "sp3_pcg_init_scalars_tol_f64",
        1,
        256,
        &[nb, Arg::D(tol), Arg::B(part), Arg::B(scalars)],
    );
    for _ in 0..iters {
        sp.launch(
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
        sp.launch(
            "sp3_pcg_xr_precond_dots_beta_f64_f64",
            rg,
            256,
            &[
                nc,
                Arg::I(1),
                Arg::D(0.0),
                Arg::B(dinv),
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
        sp.launch(
            "sp3_pcg_update_p_dev_f64",
            grid(ndof),
            256,
            &[nd, Arg::B(scalars), Arg::B(z), Arg::B(p)],
        );
    }
    sp.dump(emu, "x", x);
    sp.dump(emu, "scalars", scalars);
    let emu_out = sp.run(emu);

    // Pure-Rust FP64 block-Jacobi PCG oracle.
    let mut d_inv_cpu = vec![[0.0_f64; 4]; n];
    for (i, d_slot) in d_inv_cpu.iter_mut().enumerate() {
        let d = bsr.diag_block(i).unwrap();
        let det = d[0] * d[3] - d[1] * d[2];
        *d_slot = [d[3] / det, -d[1] / det, -d[2] / det, d[0] / det];
    }
    let apply_inv = |rv: &[f64]| -> Vec<f64> {
        let mut zv = vec![0.0_f64; ndof];
        for (i, d) in d_inv_cpu.iter().enumerate() {
            let (r0, r1) = (rv[2 * i], rv[2 * i + 1]);
            zv[2 * i] = d[0] * r0 + d[1] * r1;
            zv[2 * i + 1] = d[2] * r0 + d[3] * r1;
        }
        zv
    };
    let mut xc = vec![0.0_f64; ndof];
    let mut rc = b.clone();
    let mut zc = apply_inv(&rc);
    let mut pc = zc.clone();
    let mut rz: f64 = rc.iter().zip(&zc).map(|(a, c)| a * c).sum();
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let tsq = (tol * b_norm).max(1.0e-30).powi(2);
    for _ in 0..iters {
        let mut apc = vec![0.0_f64; ndof];
        bsr.matvec(&pc, &mut apc);
        let pap: f64 = pc.iter().zip(&apc).map(|(a, c)| a * c).sum();
        let alpha = rz / pap;
        for i in 0..ndof {
            xc[i] += alpha * pc[i];
            rc[i] -= alpha * apc[i];
        }
        let rr: f64 = rc.iter().map(|v| v * v).sum();
        zc = apply_inv(&rc);
        if rr <= tsq {
            break;
        }
        let rz_new: f64 = rc.iter().zip(&zc).map(|(a, c)| a * c).sum();
        let beta = rz_new / rz;
        for i in 0..ndof {
            pc[i] = zc[i] + beta * pc[i];
        }
        rz = rz_new;
    }
    let max_rel = emu_out["x"]
        .iter()
        .zip(&xc)
        .map(|(a, c)| (a - c).abs() / c.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_rel <= 1.0e-13,
        "f64 precond PCG max rel diff={max_rel:.3e}"
    );
    assert!(
        emu_out["scalars"][7] > 0.0,
        "f64 precond PCG did not converge in {iters} iters"
    );
    eprintln!(
        "[emu] sp3_pcg f64 precond vs CPU FP64 oracle: max_rel={max_rel:.3e}, iters={}",
        emu_out["scalars"][6]
    );
}

/// Verifies the group-major `[g * n_cells + i]` device scalar-flux cache across
/// `sp3_init_phi0_cell_all_f64`, `sp3_group_scatter_rhs_f64`, and `sp3_update_phi0_group_f64`
/// bit-for-bit against CPU `MultiGroupOperator::accumulate_offdiag_scatter_cached`.
#[test]
fn emulated_group_major_phi0_scatter_matches_cpu_bitwise() {
    use atome_cuda::sp3_gpu::{MAX_DEDUP_SCATTER_BYTES, deduplicate_flat_scatter};
    use atome_data::CsrMatrixF64;
    use atome_mesh::RzMesh;
    let Some(emu) = emulator() else {
        return;
    };
    let mesh = RzMesh::new(
        vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        vec![0.0, 5.0, 10.0],
        vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let ng = 3_usize;
    let nc = 10_usize;
    let mat_a = std::sync::Arc::new(CsrMatrixF64 {
        n_rows: 3_u32,
        n_cols: 3_u32,
        indptr: vec![0, 1, 3, 5],
        indices: vec![0, 0, 1, 1, 2],
        values: vec![0.20, 0.04, 0.25, 0.06, 0.30],
    });
    let mat_b = std::sync::Arc::new(CsrMatrixF64 {
        n_rows: 3_u32,
        n_cols: 3_u32,
        indptr: vec![0, 1, 3, 6],
        indices: vec![0, 0, 1, 0, 1, 2],
        values: vec![0.18, 0.05, 0.22, 0.01, 0.07, 0.28],
    });
    let sig_s0 = (0..nc)
        .map(|i| {
            if i % 2 == 0 {
                mat_a.clone()
            } else {
                mat_b.clone()
            }
        })
        .collect();
    let xs = MacroXsField::from_cell_arrays(
        nc,
        ng,
        1,
        atome_data::MacroXsArrays {
            sig_t: vec![0.35; nc * ng],
            sig_tr: vec![0.30; nc * ng],
            sig_t2: vec![0.45; nc * ng],
            d0: vec![1.1; nc * ng],
            d2: vec![0.5; nc * ng],
            sig_a: vec![0.05; nc * ng],
            nu_sig_f: vec![0.08; nc * ng],
            kappa_prompt_sig_f: vec![1.2e-12; nc * ng],
            kappa_decay_sig_f: vec![0.5e-13; nc * ng],
            chi: [0.7, 0.2, 0.1].repeat(nc),
            chi_p: [0.7, 0.2, 0.1].repeat(nc),
            chi_d: [0.7, 0.2, 0.1].repeat(nc),
            beta_i: vec![0.0035; nc],
            inv_vel: vec![1.0e-7; nc * ng],
            sig_s0,
        },
    )
    .unwrap();
    let op = MultiGroupOperator::assemble(
        TransportMode::TransportSp3,
        &mesh,
        &xs,
        PrecondKind::Ic0,
    )
    .unwrap();
    let mut rng = Lcg(0x5ca7_7e21);
    let x_init: Vec<f64> = (0..op.total_dof()).map(|_| rng.next()).collect();
    let rhs_all: Vec<f64> = (0..op.total_dof()).map(|_| rng.next()).collect();
    let x_new: Vec<Vec<f64>> = (0..ng)
        .map(|_| (0..2 * nc).map(|_| rng.next()).collect())
        .collect();

    for adjoint in [false, true] {
        let view = op.flat_scatter_parts(adjoint).unwrap();
        let table = deduplicate_flat_scatter(
            nc,
            ng,
            view.indptr,
            view.other,
            view.values,
            MAX_DEDUP_SCATTER_BYTES,
        )
        .unwrap()
        .unwrap();
        let mut sc = Script::new(&format!("phi0_group_major_adj_{adjoint}"));
        let b_x = sc.f64s(emu, &x_init);
        let b_rhs = sc.f64s(emu, &rhs_all);
        let b_phi0 = sc.zeros(nc * ng);
        let b_vol = sc.f64s(emu, op.cell_volumes());
        let b_mid = sc.i32s(emu, &table.cell_mat_id);
        let b_ip = sc.i32s(emu, &table.mat_indptr);
        let b_ot = sc.i32s(emu, &table.mat_other);
        let b_mv = sc.f64s(emu, &table.mat_vals);
        sc.launch(
            "sp3_init_phi0_cell_all_f64",
            (nc * ng).div_ceil(256),
            256,
            &[
                Arg::I(i32_of(nc)),
                Arg::I(i32_of(ng)),
                Arg::B(b_x),
                Arg::B(b_phi0),
            ],
        );
        let mut cpu_phi0 = vec![0.0_f64; nc * ng];
        op.init_phi0_cell_cache(&x_init, &mut cpu_phi0).unwrap();
        let mut cpu_b = Vec::new();
        for step in 0..ng {
            let g = if adjoint { ng - 1 - step } else { step };
            let b_g = sc.zeros(2 * nc);
            let b_xg = sc.f64s(emu, &x_new[g]);
            sc.launch(
                "sp3_group_scatter_rhs_f64",
                nc.div_ceil(256),
                256,
                &[
                    Arg::I(i32_of(nc)),
                    Arg::I(i32_of(ng)),
                    Arg::I(i32_of(g)),
                    Arg::B(b_rhs),
                    Arg::B(b_vol),
                    Arg::B(b_mid),
                    Arg::B(b_ip),
                    Arg::B(b_ot),
                    Arg::B(b_mv),
                    Arg::B(b_phi0),
                    Arg::B(b_g),
                ],
            );
            sc.dump(emu, &format!("b_{g}"), b_g);
            sc.launch(
                "sp3_update_phi0_group_f64",
                nc.div_ceil(256),
                256,
                &[
                    Arg::I(i32_of(nc)),
                    Arg::I(i32_of(ng)),
                    Arg::I(i32_of(g)),
                    Arg::B(b_xg),
                    Arg::B(b_phi0),
                    Arg::B(b_x),
                ],
            );
            let mut host_b = rhs_all[g * 2 * nc..(g + 1) * 2 * nc].to_vec();
            op.accumulate_offdiag_scatter_cached(adjoint, g, &cpu_phi0, &mut host_b)
                .unwrap();
            op.update_phi0_cell_cache_group(&x_new[g], g, &mut cpu_phi0)
                .unwrap();
            cpu_b.push((g, host_b));
        }
        let out = sc.run(emu);
        for (g, want) in cpu_b {
            let got = &out[&format!("b_{g}")];
            assert_eq!(got.len(), want.len());
            for (k, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "group-major phi0 scatter drift adj={adjoint} g={g} k={k}: got={a} want={b}"
                );
            }
        }
    }
    eprintln!(
        "[emu] group-major [g][c] phi0_cell init/scatter/update (fwd + adj): bit-identical to CPU"
    );
}

/// Builds the host-side `C18` compact `SP3` buffers `(off_ptr, lower_end, off_cols, compact_vals)`
/// from a validated symmetric `Bsr2x2MatrixF64`.
fn build_compact_sp3_host(
    bsr: &atome_data::Bsr2x2MatrixF64,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<f64>) {
    let nc = usize::try_from(bsr.n_cells).unwrap();
    let mut off_ptr = Vec::with_capacity(nc + 1);
    let mut lower_end = Vec::with_capacity(nc);
    let mut off_cols = Vec::new();
    let mut diag = vec![0.0_f64; 4 * nc];
    let mut off_vals = Vec::new();
    off_ptr.push(0_i32);
    for row in 0..nc {
        let s = usize::try_from(bsr.indptr[row]).unwrap();
        let e = usize::try_from(bsr.indptr[row + 1]).unwrap();
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        for p in s..e {
            let col = usize::try_from(bsr.indices[p]).unwrap();
            let blk = bsr.blocks[p];
            if col == row {
                diag[4 * row..4 * row + 4].copy_from_slice(&blk);
            } else {
                assert_eq!(blk[1].to_bits(), 0.0_f64.to_bits());
                assert_eq!(blk[2].to_bits(), 0.0_f64.to_bits());
                if col < row {
                    lower.push((col, [blk[0], blk[3]]));
                } else {
                    upper.push((col, [blk[0], blk[3]]));
                }
            }
        }
        let le = off_cols.len() + lower.len();
        lower_end.push(i32::try_from(le).unwrap());
        for (col, v) in lower.into_iter().chain(upper) {
            off_cols.push(i32::try_from(col).unwrap());
            off_vals.extend_from_slice(&v);
        }
        off_ptr.push(i32::try_from(off_cols.len()).unwrap());
    }
    diag.extend_from_slice(&off_vals);
    (off_ptr, lower_end, off_cols, diag)
}

/// Verifies all 8 GPU `CompactSp3` (`L6`/`C18`) kernels match their full `Bsr2x2`
/// counterparts bit for bit in both single-lane (`f32` & `f64` precond) and 2-lane batched modes.
#[test]
fn emulated_compact_sp3_matches_bsr_bitwise() {
    let Some(emu) = emulator() else {
        return;
    };
    let (_, _, op, _) = core(false, 4, 1, 6, 2);
    let bsr = op.within_group_sp3_bsr(1).unwrap();
    let nc = usize::try_from(bsr.n_cells).unwrap();
    let ndof = 2 * nc;
    let rg = pcg_grid(nc);
    let rp_i: Vec<i32> = bsr
        .indptr
        .iter()
        .map(|&v| i32::try_from(v).unwrap())
        .collect();
    let ci_i: Vec<i32> = bsr
        .indices
        .iter()
        .map(|&v| i32::try_from(v).unwrap())
        .collect();
    let vals: Vec<f64> = bsr.blocks.as_flattened().to_vec();
    let (off_ptr, lower_end, off_cols, c_vals) = build_compact_sp3_host(bsr);

    let mut rng = Lcg(0xc01d_5931);
    let x0: Vec<f64> = (0..ndof).map(|_| rng.next()).collect();
    let b0: Vec<f64> = (0..ndof).map(|_| rng.next()).collect();
    let x1: Vec<f64> = (0..ndof).map(|_| rng.next()).collect();
    let b1: Vec<f64> = (0..ndof).map(|_| rng.next()).collect();

    // 1. Single-lane SpMV, diag inv (f32 + f64), init_res_precond (f32 + f64), spmv_dot_alpha.
    let run_single = |compact: bool, f64_inv: bool| -> HashMap<String, Vec<f64>> {
        let mut sc = Script::new(&format!("compact_single_{compact}_{f64_inv}"));
        let rp = sc.i32s(emu, &rp_i);
        let ci = sc.i32s(emu, &ci_i);
        let bv = sc.f64s(emu, &vals);
        let op_buf = sc.i32s(emu, &off_ptr);
        let le_buf = sc.i32s(emu, &lower_end);
        let oc_buf = sc.i32s(emu, &off_cols);
        let cv = sc.f64s(emu, &c_vals);
        let inv32 = sc.f32s(emu, &vec![0.0_f32; 4 * nc]);
        let inv64 = sc.zeros(4 * nc);
        let x_spmv = sc.f64s(emu, &x0);
        let y_spmv = sc.zeros(ndof);
        let bb = sc.f64s(emu, &b0);
        let x = sc.f64s(emu, &x0);
        let r = sc.zeros(ndof);
        let z = sc.zeros(ndof);
        let p = sc.zeros(ndof);
        let ap = sc.zeros(ndof);
        let part = sc.zeros(3 * rg);
        let scalars = sc.zeros(8);
        let ticket = sc.i32s(emu, &[0]);
        let (nc_a, nb_a) = (Arg::I(i32_of(nc)), Arg::I(i32_of(rg)));
        if compact {
            sc.launch(
                "sp3_compact_spmv_f64",
                grid(nc),
                256,
                &[
                    nc_a,
                    Arg::B(op_buf),
                    Arg::B(le_buf),
                    Arg::B(oc_buf),
                    Arg::B(cv),
                    Arg::B(x_spmv),
                    Arg::B(y_spmv),
                ],
            );
            if f64_inv {
                sc.launch(
                    "sp3_compact_extract_diag_inv_f64",
                    grid(nc),
                    256,
                    &[nc_a, Arg::B(cv), Arg::B(inv64)],
                );
                sc.launch(
                    "sp3_compact_pcg_init_res_precond_f64_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::I(0),
                        Arg::B(op_buf),
                        Arg::B(le_buf),
                        Arg::B(oc_buf),
                        Arg::B(cv),
                        Arg::B(inv64),
                        Arg::B(bb),
                        Arg::B(x),
                        Arg::B(r),
                        Arg::B(z),
                        Arg::B(p),
                        Arg::B(part),
                    ],
                );
            } else {
                sc.launch(
                    "sp3_compact_extract_diag_inv_f32",
                    grid(nc),
                    256,
                    &[nc_a, Arg::B(cv), Arg::B(inv32)],
                );
                sc.launch(
                    "sp3_compact_pcg_init_res_precond_f32_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::I(0),
                        Arg::B(op_buf),
                        Arg::B(le_buf),
                        Arg::B(oc_buf),
                        Arg::B(cv),
                        Arg::B(inv32),
                        Arg::B(bb),
                        Arg::B(x),
                        Arg::B(r),
                        Arg::B(z),
                        Arg::B(p),
                        Arg::B(part),
                    ],
                );
            }
        } else {
            sc.launch(
                "sp3_bsr2x2_spmv_f64",
                grid(nc),
                256,
                &[
                    nc_a,
                    Arg::B(rp),
                    Arg::B(ci),
                    Arg::B(bv),
                    Arg::B(x_spmv),
                    Arg::B(y_spmv),
                ],
            );
            if f64_inv {
                sc.launch(
                    "sp3_extract_diag_inv_f64",
                    grid(nc),
                    256,
                    &[nc_a, Arg::B(rp), Arg::B(ci), Arg::B(bv), Arg::B(inv64)],
                );
                sc.launch(
                    "sp3_pcg_init_res_precond_f64_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::I(0),
                        Arg::B(rp),
                        Arg::B(ci),
                        Arg::B(bv),
                        Arg::B(inv64),
                        Arg::B(bb),
                        Arg::B(x),
                        Arg::B(r),
                        Arg::B(z),
                        Arg::B(p),
                        Arg::B(part),
                    ],
                );
            } else {
                sc.launch(
                    "sp3_extract_diag_inv_f32",
                    grid(nc),
                    256,
                    &[nc_a, Arg::B(rp), Arg::B(ci), Arg::B(bv), Arg::B(inv32)],
                );
                sc.launch(
                    "sp3_pcg_init_res_precond_f32_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::I(0),
                        Arg::B(rp),
                        Arg::B(ci),
                        Arg::B(bv),
                        Arg::B(inv32),
                        Arg::B(bb),
                        Arg::B(x),
                        Arg::B(r),
                        Arg::B(z),
                        Arg::B(p),
                        Arg::B(part),
                    ],
                );
            }
        }
        sc.launch(
            "sp3_pcg_init_scalars_tol_f64",
            1,
            256,
            &[nb_a, Arg::D(1.0e-6), Arg::B(part), Arg::B(scalars)],
        );
        if compact {
            sc.launch(
                "sp3_compact_spmv_dot_alpha_f64",
                rg,
                256,
                &[
                    nc_a,
                    Arg::B(op_buf),
                    Arg::B(le_buf),
                    Arg::B(oc_buf),
                    Arg::B(cv),
                    Arg::B(p),
                    Arg::B(scalars),
                    Arg::B(ap),
                    Arg::B(part),
                    Arg::B(ticket),
                ],
            );
        } else {
            sc.launch(
                "sp3_bsr2x2_spmv_dot_alpha_f64",
                rg,
                256,
                &[
                    nc_a,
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
        }
        for (k, id) in [
            ("y", y_spmv),
            ("r", r),
            ("z", z),
            ("p", p),
            ("ap", ap),
            ("scalars", scalars),
        ] {
            sc.dump(emu, k, id);
        }
        sc.run(emu)
    };

    for f64_inv in [false, true] {
        let want = run_single(false, f64_inv);
        let got = run_single(true, f64_inv);
        for key in ["y", "r", "z", "p", "ap", "scalars"] {
            assert_bits(
                &format!("compact_single(f64_inv={f64_inv}) {key}"),
                &got[key],
                &want[key],
            );
        }
    }

    // 2. Lane-batched compact kernels vs full-BSR lane-batched kernels (2 lanes).
    let run_lanes = |compact: bool| -> HashMap<String, Vec<f64>> {
        let mut sc = Script::new(&format!("compact_lanes_{compact}"));
        let rp = sc.i32s(emu, &rp_i);
        let ci = sc.i32s(emu, &ci_i);
        let op_buf = sc.i32s(emu, &off_ptr);
        let le_buf = sc.i32s(emu, &lower_end);
        let oc_buf = sc.i32s(emu, &off_cols);
        let v0 = sc.f64s(emu, if compact { &c_vals } else { &vals });
        let v1 = sc.f64s(emu, if compact { &c_vals } else { &vals });
        let inv0 = sc.f32s(emu, &vec![0.0_f32; 4 * nc]);
        let inv1 = sc.f32s(emu, &vec![0.0_f32; 4 * nc]);
        let bb0 = sc.f64s(emu, &b0);
        let bb1 = sc.f64s(emu, &b1);
        let xx0 = sc.f64s(emu, &x0);
        let xx1 = sc.f64s(emu, &x1);
        let (r0, r1) = (sc.zeros(ndof), sc.zeros(ndof));
        let (z0, z1) = (sc.zeros(ndof), sc.zeros(ndof));
        let (p0, p1) = (sc.zeros(ndof), sc.zeros(ndof));
        let (ap0, ap1) = (sc.zeros(ndof), sc.zeros(ndof));
        let tv = sc.ptrs(&[v0, v1]);
        let tinv = sc.ptrs(&[inv0, inv1]);
        let tb = sc.ptrs(&[bb0, bb1]);
        let tx = sc.ptrs(&[xx0, xx1]);
        let tr = sc.ptrs(&[r0, r1]);
        let tz = sc.ptrs(&[z0, z1]);
        let tp = sc.ptrs(&[p0, p1]);
        let tap = sc.ptrs(&[ap0, ap1]);
        let stride = 3 * rg;
        let part = sc.zeros(2 * stride);
        let scalars = sc.zeros(16);
        let tickets = sc.i32s(emu, &[0, 0]);
        let lane_on = sc.i32s(emu, &[1, 1]);
        let tols = sc.f64s(emu, &[1.0e-6, 1.0e-5]);
        let nc_a = Arg::I(i32_of(nc));
        let st_a = Arg::I(i32_of(stride));
        if compact {
            sc.launch(
                "sp3_compact_extract_diag_inv_f32",
                grid(nc),
                256,
                &[nc_a, Arg::B(v0), Arg::B(inv0)],
            );
            sc.launch(
                "sp3_compact_extract_diag_inv_f32",
                grid(nc),
                256,
                &[nc_a, Arg::B(v1), Arg::B(inv1)],
            );
            sc.launch_2d(
                "sp3_compact_pcg_init_res_precond_lanes_f32_f64",
                (rg, 2),
                256,
                &[
                    nc_a,
                    st_a,
                    Arg::B(op_buf),
                    Arg::B(le_buf),
                    Arg::B(oc_buf),
                    Arg::B(tv),
                    Arg::B(tinv),
                    Arg::B(tb),
                    Arg::B(tx),
                    Arg::B(tr),
                    Arg::B(tz),
                    Arg::B(tp),
                    Arg::B(lane_on),
                    Arg::B(part),
                ],
            );
        } else {
            sc.launch(
                "sp3_extract_diag_inv_f32",
                grid(nc),
                256,
                &[nc_a, Arg::B(rp), Arg::B(ci), Arg::B(v0), Arg::B(inv0)],
            );
            sc.launch(
                "sp3_extract_diag_inv_f32",
                grid(nc),
                256,
                &[nc_a, Arg::B(rp), Arg::B(ci), Arg::B(v1), Arg::B(inv1)],
            );
            sc.launch_2d(
                "sp3_pcg_init_res_precond_lanes_f32_f64",
                (rg, 2),
                256,
                &[
                    nc_a,
                    st_a,
                    Arg::B(rp),
                    Arg::B(ci),
                    Arg::B(tv),
                    Arg::B(tinv),
                    Arg::B(tb),
                    Arg::B(tx),
                    Arg::B(tr),
                    Arg::B(tz),
                    Arg::B(tp),
                    Arg::B(lane_on),
                    Arg::B(part),
                ],
            );
        }
        sc.launch_2d(
            "sp3_pcg_init_scalars_tol_lanes_f64",
            (1, 2),
            256,
            &[
                Arg::I(i32_of(rg)),
                st_a,
                Arg::B(tols),
                Arg::B(lane_on),
                Arg::B(part),
                Arg::B(scalars),
            ],
        );
        if compact {
            sc.launch_2d(
                "sp3_compact_spmv_dot_alpha_lanes_f64",
                (rg, 2),
                256,
                &[
                    nc_a,
                    st_a,
                    Arg::B(op_buf),
                    Arg::B(le_buf),
                    Arg::B(oc_buf),
                    Arg::B(tv),
                    Arg::B(tp),
                    Arg::B(tap),
                    Arg::B(lane_on),
                    Arg::B(scalars),
                    Arg::B(part),
                    Arg::B(tickets),
                ],
            );
        } else {
            sc.launch_2d(
                "sp3_bsr2x2_spmv_dot_alpha_lanes_f64",
                (rg, 2),
                256,
                &[
                    nc_a,
                    st_a,
                    Arg::B(rp),
                    Arg::B(ci),
                    Arg::B(tv),
                    Arg::B(tp),
                    Arg::B(tap),
                    Arg::B(lane_on),
                    Arg::B(scalars),
                    Arg::B(part),
                    Arg::B(tickets),
                ],
            );
        }
        for (k, id) in [
            ("r0", r0),
            ("r1", r1),
            ("ap0", ap0),
            ("ap1", ap1),
            ("scalars", scalars),
        ] {
            sc.dump(emu, k, id);
        }
        sc.run(emu)
    };
    let want_l = run_lanes(false);
    let got_l = run_lanes(true);
    for key in ["r0", "r1", "ap0", "ap1", "scalars"] {
        assert_bits(&format!("compact_lanes {key}"), &got_l[key], &want_l[key]);
    }
    eprintln!(
        "[emu] compact SP3 (all 8 kernels, f32/f64 single + 2-lane): BIT-EXACT vs full BSR"
    );
}

/// Verifies all 6 fused multi-block coarse `BiCGSTAB` kernels (Track G2) match
/// `coarse_bicgstab_1block_f64` bit for bit across normal multi-block convergence,
/// `||s|| <= abs_tol` early stop, `b == 0`, and breakdown.
#[test]
fn emulated_coarse_bicgstab_multiblock_matches_host_bitwise() {
    let Some(emu) = emulator() else {
        return;
    };
    let build_tridiag = |n: usize, diag_val: f64, off_val: f64| {
        let mut ptr = Vec::with_capacity(n + 1);
        let mut idx = Vec::new();
        let mut val = Vec::new();
        let mut diag = vec![diag_val; n];
        let mut df = vec![0.1; n];
        ptr.push(0_i32);
        for i in 0..n {
            if i > 0 {
                idx.push(i32_of(i - 1));
                val.push(off_val);
            }
            idx.push(i32_of(i));
            val.push(diag_val);
            if i + 1 < n {
                idx.push(i32_of(i + 1));
                val.push(off_val);
            }
            ptr.push(i32_of(idx.len()));
            diag[i] = diag_val;
            df[i] = 0.05 + 0.01 * f64::from(u8::try_from(i % 5).unwrap_or(0));
        }
        (ptr, idx, val, diag, df)
    };
    let cases = [
        ("normal_n600", 600_usize, 1.0e-10, 40_usize, false, false),
        ("s_early_stop", 512_usize, 0.25, 20_usize, false, false),
        ("zero_b", 300_usize, 1.0e-10, 10_usize, true, false),
        ("breakdown", 300_usize, 1.0e-12, 10_usize, false, true),
    ];
    for (label, n, tol_lin, max_iter, zero_b, force_breakdown) in cases {
        let (ptr, idx, mut val, mut diag, df) = build_tridiag(n, 4.0, -0.8);
        if force_breakdown {
            val.fill(0.0);
            diag.fill(1.0);
        }
        let inv_ks = if force_breakdown { 0.0 } else { 0.9 };
        let b_vec: Vec<f64> = if zero_b {
            vec![0.0; n]
        } else {
            (0..n)
                .map(|i| 1.0 + 0.3 * f64::from(u8::try_from(i % 7).unwrap_or(0)))
                .collect()
        };
        let x0_vec: Vec<f64> = (0..n)
            .map(|i| {
                if zero_b {
                    2.0
                } else {
                    0.05 * f64::from(u8::try_from(i % 3).unwrap_or(0))
                }
            })
            .collect();
        let rg = coarse_reduce_grid(n);
        let run_1block = || -> HashMap<String, Vec<f64>> {
            let mut sc = Script::new(&format!("coarse_mb_ref_{label}"));
            let b_ptr = sc.i32s(emu, &ptr);
            let b_idx = sc.i32s(emu, &idx);
            let b_val = sc.f64s(emu, &val);
            let b_diag = sc.f64s(emu, &diag);
            let b_df = sc.f64s(emu, &df);
            let bb = sc.f64s(emu, &b_vec);
            let bx0 = sc.f64s(emu, &x0_vec);
            let (phit, r, r0, p, y, v, s, z, t) = (
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
            );
            let status = sc.i32s(emu, &[0, 0]);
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
                    Arg::B(bb),
                    Arg::B(bx0),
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
            sc.run(emu)
        };
        let run_multiblock = || -> HashMap<String, Vec<f64>> {
            let mut sc = Script::new(&format!("coarse_mb_got_{label}"));
            let b_ptr = sc.i32s(emu, &ptr);
            let b_idx = sc.i32s(emu, &idx);
            let b_val = sc.f64s(emu, &val);
            let b_diag = sc.f64s(emu, &diag);
            let b_df = sc.f64s(emu, &df);
            let bb = sc.f64s(emu, &b_vec);
            let bx0 = sc.f64s(emu, &x0_vec);
            let (phit, r, r0, p, y, v, s, z, t) = (
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
                sc.zeros(n),
            );
            let scalars = sc.zeros(10);
            let part = sc.zeros(3 * rg);
            let ticket = sc.i32s(emu, &[0]);
            let nc_a = Arg::I(i32_of(n));
            sc.launch(
                "cmfd_scale_copy_f64",
                grid(n),
                256,
                &[
                    Arg::L(i64::try_from(n).unwrap()),
                    Arg::D(1.0),
                    Arg::B(bx0),
                    Arg::B(phit),
                ],
            );
            sc.launch(
                "coarse_spmv_f64",
                grid(n),
                256,
                &[
                    nc_a,
                    Arg::B(b_ptr),
                    Arg::B(b_idx),
                    Arg::B(b_val),
                    Arg::B(b_df),
                    Arg::D(inv_ks),
                    Arg::B(phit),
                    Arg::B(v),
                ],
            );
            sc.launch(
                "coarse_bicg_init_r_f64",
                rg,
                256,
                &[
                    nc_a,
                    Arg::D(tol_lin),
                    Arg::B(bb),
                    Arg::B(v),
                    Arg::B(phit),
                    Arg::B(r),
                    Arg::B(r0),
                    Arg::B(p),
                    Arg::B(scalars),
                    Arg::B(part),
                    Arg::B(ticket),
                ],
            );
            for _ in 0..max_iter {
                sc.launch(
                    "coarse_bicg_p_y_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::D(inv_ks),
                        Arg::B(b_diag),
                        Arg::B(b_df),
                        Arg::B(r),
                        Arg::B(v),
                        Arg::B(scalars),
                        Arg::B(p),
                        Arg::B(y),
                    ],
                );
                sc.launch(
                    "coarse_bicg_spmv_rv_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::D(inv_ks),
                        Arg::B(b_ptr),
                        Arg::B(b_idx),
                        Arg::B(b_val),
                        Arg::B(b_df),
                        Arg::B(y),
                        Arg::B(r0),
                        Arg::B(v),
                        Arg::B(scalars),
                        Arg::B(part),
                        Arg::B(ticket),
                    ],
                );
                sc.launch(
                    "coarse_bicg_s_z_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::D(inv_ks),
                        Arg::B(b_diag),
                        Arg::B(b_df),
                        Arg::B(r),
                        Arg::B(v),
                        Arg::B(scalars),
                        Arg::B(s),
                        Arg::B(z),
                    ],
                );
                sc.launch(
                    "coarse_bicg_spmv_ts_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::D(inv_ks),
                        Arg::B(b_ptr),
                        Arg::B(b_idx),
                        Arg::B(b_val),
                        Arg::B(b_df),
                        Arg::B(z),
                        Arg::B(s),
                        Arg::B(t),
                        Arg::B(scalars),
                        Arg::B(part),
                        Arg::B(ticket),
                    ],
                );
                sc.launch(
                    "coarse_bicg_xr_rho_f64",
                    rg,
                    256,
                    &[
                        nc_a,
                        Arg::B(y),
                        Arg::B(z),
                        Arg::B(s),
                        Arg::B(t),
                        Arg::B(r0),
                        Arg::B(phit),
                        Arg::B(r),
                        Arg::B(scalars),
                        Arg::B(part),
                        Arg::B(ticket),
                    ],
                );
            }
            sc.dump(emu, "phit", phit);
            sc.dump(emu, "r", r);
            sc.dump(emu, "scalars", scalars);
            sc.run(emu)
        };
        let want = run_1block();
        let got = run_multiblock();
        assert_bits(
            &format!("coarse_mb({label}) phi_t"),
            &got["phit"][..n],
            &want["phit"][..n],
        );
        if !zero_b {
            assert_bits(
                &format!("coarse_mb({label}) r"),
                &got["r"][..n],
                &want["r"][..n],
            );
        }
        eprintln!(
            "[emu] coarse_bicgstab_multiblock({label}) n={n} (blocks={rg}, state={}, iters={}): BIT-EXACT vs 1block",
            got["scalars"][5], got["scalars"][6]
        );
    }
}

#[test]
fn emulated_atg_ozaki_int8_gemm_matches_fp64_and_host_bitwise() {
    use atome_cuda::build_deterministic_gemm_inputs;
    use atome_neutronics::atg::{
        PackedOzakiMatrix, ozaki_gemm_packed_cpu_ref, rel_l2_err,
    };

    let Some(emu) = emulator() else { return };
    let (batch, m, n, k) = (2_usize, 11_usize, 9_usize, 33_usize);
    let k_words = k.div_ceil(4);
    let total = batch * m * n;
    let (a_host, b_t_host) = build_deterministic_gemm_inputs(batch, m, n, k);
    let grid = total.div_ceil(64);

    let mut sc_ref = Script::new("atg_ozaki_ref");
    let ba_f = sc_ref.f64s(emu, &a_host);
    let bb_f = sc_ref.f64s(emu, &b_t_host);
    let bc_ref = sc_ref.zeros(total);
    sc_ref.launch(
        "atg_fp64_gemm_batched_ref",
        grid,
        64,
        &[
            Arg::I(i32::try_from(batch).unwrap()),
            Arg::I(i32::try_from(m).unwrap()),
            Arg::I(i32::try_from(n).unwrap()),
            Arg::I(i32::try_from(k).unwrap()),
            Arg::B(ba_f),
            Arg::B(bb_f),
            Arg::B(bc_ref),
        ],
    );
    sc_ref.dump(emu, "c_ref", bc_ref);
    let ref_out = &sc_ref.run(emu)["c_ref"];

    for (n_slices, tol) in [(4_usize, 1.0e-7), (6, 1.0e-11), (8, 1.0e-14)] {
        let mut a_packed = Vec::new();
        let mut b_packed = Vec::new();
        let mut exp_a = Vec::new();
        let mut exp_b = Vec::new();
        let mut host_c = Vec::with_capacity(total);
        let mut host_max_acc = 0_i64;
        for b in 0..batch {
            let pa = PackedOzakiMatrix::from_row_major_f64(
                &a_host[b * m * k..(b + 1) * m * k],
                m,
                k,
                n_slices,
            )
            .unwrap();
            let pb = PackedOzakiMatrix::from_row_major_f64(
                &b_t_host[b * n * k..(b + 1) * n * k],
                n,
                k,
                n_slices,
            )
            .unwrap();
            let (hc, hacc) = ozaki_gemm_packed_cpu_ref(&pa, &pb, n_slices).unwrap();
            host_c.extend_from_slice(&hc);
            host_max_acc = host_max_acc.max(hacc);
            a_packed.extend_from_slice(&pa.packed_s8x4);
            b_packed.extend_from_slice(&pb.packed_s8x4);
            exp_a.extend_from_slice(&pa.row_exps);
            exp_b.extend_from_slice(&pb.row_exps);
        }

        let mut sc = Script::new(&format!("atg_ozaki_s{n_slices}"));
        let ba_p = sc.i32s(emu, &a_packed);
        let bb_p = sc.i32s(emu, &b_packed);
        let bea = sc.i32s(emu, &exp_a);
        let beb = sc.i32s(emu, &exp_b);
        let bc = sc.zeros(total);
        let bacc = sc.zeros_i64(total);
        sc.launch(
            "atg_ozaki_gemm_batched_s8_f64",
            grid,
            64,
            &[
                Arg::I(i32::try_from(batch).unwrap()),
                Arg::I(i32::try_from(m).unwrap()),
                Arg::I(i32::try_from(n).unwrap()),
                Arg::I(i32::try_from(k_words).unwrap()),
                Arg::I(i32::try_from(n_slices).unwrap()),
                Arg::B(ba_p),
                Arg::B(bb_p),
                Arg::B(bea),
                Arg::B(beb),
                Arg::B(bc),
                Arg::B(bacc),
            ],
        );
        sc.dump(emu, "c", bc);
        sc.dump(emu, "acc", bacc);
        let got = sc.run(emu);
        assert_bits(&format!("atg_ozaki_s{n_slices}"), &got["c"], &host_c);
        let err = rel_l2_err(ref_out, &got["c"]);
        assert!(
            err < tol,
            "atg_ozaki S={n_slices} err={err:.3e} >= {tol:.1e}"
        );
        let max_acc: i64 = got["acc"]
            .iter()
            .map(|&v| i64::from_ne_bytes(v.to_ne_bytes()))
            .fold(0_i64, i64::max);
        assert_eq!(max_acc, host_max_acc, "max_abs_i64_acc mismatch");
        eprintln!(
            "[emu] atg_ozaki_gemm_batched_s8_f64 S={n_slices}: BIT-EXACT vs host | rel_err vs fp64 = {err:.3e} | max|i64_acc| = {max_acc}"
        );
    }
}

#[test]
fn emulated_atg_ozaki_tiled_gemm_matches_fp64_and_host_bitwise() {
    use atome_cuda::build_deterministic_gemm_inputs;
    use atome_neutronics::atg::{
        PackedOzakiMatrix, ozaki_gemm_packed_cpu_ref, rel_l2_err,
    };

    let Some(emu) = emulator() else { return };
    // Non-multiple-of-32 multi-tile shape covering k_tile > 1 and partial boundary warps.
    let (batch, m, n, k) = (2_usize, 37_usize, 35_usize, 41_usize);
    let k_words = k.div_ceil(4);
    let total = batch * m * n;
    let (a_host, b_t_host) = build_deterministic_gemm_inputs(batch, m, n, k);
    let grid_tiles = batch * m.div_ceil(32) * n.div_ceil(32);

    let mut sc_ref = Script::new("atg_ozaki_tiled_ref");
    let ba_f = sc_ref.f64s(emu, &a_host);
    let bb_f = sc_ref.f64s(emu, &b_t_host);
    let bc_ref = sc_ref.zeros(total);
    sc_ref.launch(
        "atg_fp64_gemm_batched_ref",
        total.div_ceil(64),
        64,
        &[
            Arg::I(i32::try_from(batch).unwrap()),
            Arg::I(i32::try_from(m).unwrap()),
            Arg::I(i32::try_from(n).unwrap()),
            Arg::I(i32::try_from(k).unwrap()),
            Arg::B(ba_f),
            Arg::B(bb_f),
            Arg::B(bc_ref),
        ],
    );
    sc_ref.dump(emu, "c_ref", bc_ref);
    let ref_out = &sc_ref.run(emu)["c_ref"];

    for (n_slices, tol) in [(4_usize, 1.0e-7), (6, 1.0e-11), (8, 1.0e-14)] {
        let mut a_packed = Vec::new();
        let mut b_packed = Vec::new();
        let mut exp_a = Vec::new();
        let mut exp_b = Vec::new();
        let mut host_c = Vec::with_capacity(total);
        let mut host_max_acc = 0_i64;
        for b in 0..batch {
            let pa = PackedOzakiMatrix::from_row_major_f64(
                &a_host[b * m * k..(b + 1) * m * k],
                m,
                k,
                n_slices,
            )
            .unwrap();
            let pb = PackedOzakiMatrix::from_row_major_f64(
                &b_t_host[b * n * k..(b + 1) * n * k],
                n,
                k,
                n_slices,
            )
            .unwrap();
            let (hc, hacc) = ozaki_gemm_packed_cpu_ref(&pa, &pb, n_slices).unwrap();
            host_c.extend_from_slice(&hc);
            host_max_acc = host_max_acc.max(hacc);
            a_packed.extend_from_slice(&pa.packed_s8x4);
            b_packed.extend_from_slice(&pb.packed_s8x4);
            exp_a.extend_from_slice(&pa.row_exps);
            exp_b.extend_from_slice(&pb.row_exps);
        }

        let mut sc = Script::new(&format!("atg_ozaki_tiled_s{n_slices}"));
        let ba_p = sc.i32s(emu, &a_packed);
        let bb_p = sc.i32s(emu, &b_packed);
        let bea = sc.i32s(emu, &exp_a);
        let beb = sc.i32s(emu, &exp_b);
        let bc = sc.zeros(total);
        let bacc = sc.zeros_i64(total);
        sc.launch(
            "atg_ozaki_gemm_tiled_s8_f64",
            grid_tiles,
            256,
            &[
                Arg::I(i32::try_from(batch).unwrap()),
                Arg::I(i32::try_from(m).unwrap()),
                Arg::I(i32::try_from(n).unwrap()),
                Arg::I(i32::try_from(k_words).unwrap()),
                Arg::I(i32::try_from(n_slices).unwrap()),
                Arg::B(ba_p),
                Arg::B(bb_p),
                Arg::B(bea),
                Arg::B(beb),
                Arg::B(bc),
                Arg::B(bacc),
            ],
        );
        sc.dump(emu, "c", bc);
        sc.dump(emu, "acc", bacc);
        let got = sc.run(emu);
        assert_bits(&format!("atg_ozaki_tiled_s{n_slices}"), &got["c"], &host_c);
        let err = rel_l2_err(ref_out, &got["c"]);
        assert!(
            err < tol,
            "atg_ozaki_tiled S={n_slices} err={err:.3e} >= {tol:.1e}"
        );
        let max_acc: i64 = got["acc"]
            .iter()
            .map(|&v| i64::from_ne_bytes(v.to_ne_bytes()))
            .fold(0_i64, i64::max);
        assert_eq!(max_acc, host_max_acc, "tiled max_abs_i64_acc mismatch");
        eprintln!(
            "[emu] atg_ozaki_gemm_tiled_s8_f64 S={n_slices}: BIT-EXACT vs host | rel_err vs fp64 = {err:.3e} | max|i64_acc| = {max_acc}"
        );
    }
}

#[test]
fn emulated_shared_base_compact_kernels_match_lane_kernels_bit_exact() {
    let Some(emu) = emulator() else { return };
    let nc = 313_usize;
    let ndof = 2 * nc;
    let rg = nc.div_ceil(256).max(1);
    let stride = 3 * rg;

    // Build a deterministic symmetric tridiagonal+ring CompactSp3 pattern.
    let mut off_ptr = vec![0_i32; nc + 1];
    let mut lower_end = vec![0_i32; nc];
    let mut off_cols = Vec::<i32>::new();
    for i in 0..nc {
        if i > 0 {
            off_cols.push(i32_of(i - 1));
        }
        if i >= 7 {
            off_cols.push(i32_of(i - 7));
        }
        off_cols.sort_unstable();
        lower_end[i] = i32_of(off_cols.len());
        if i + 1 < nc {
            off_cols.push(i32_of(i + 1));
        }
        if i + 7 < nc {
            off_cols.push(i32_of(i + 7));
        }
        off_ptr[i + 1] = i32_of(off_cols.len());
    }
    let n_off = off_cols.len();
    let mut base_vals = vec![0.0_f64; 4 * nc + 2 * n_off];
    for i in 0..nc {
        let f = atome_kernel::cast::usize_to_f64(i);
        base_vals[4 * i] = 8.0 + 0.01 * (f % 17.0);
        base_vals[4 * i + 1] = -0.35 - 0.002 * (f % 11.0);
        base_vals[4 * i + 2] = -0.35 - 0.002 * (f % 11.0);
        base_vals[4 * i + 3] = 5.5 + 0.01 * (f % 13.0);
    }
    for k in 0..n_off {
        let f = atome_kernel::cast::usize_to_f64(k);
        base_vals[4 * nc + 2 * k] = -0.15 - 0.001 * (f % 9.0);
        base_vals[4 * nc + 2 * k + 1] = -0.12 - 0.001 * (f % 7.0);
    }

    // Mark ~10% of cells as perturbed (including cell 0, interior, and last cell).
    let mut pert_slot = vec![-1_i32; nc];
    let mut pert_cells = Vec::<usize>::new();
    let mut pert_off_ptr = vec![0_i32];
    for i in 0..nc {
        if i == 0 || i == nc - 1 || i % 11 == 3 {
            pert_slot[i] = i32_of(pert_cells.len());
            pert_cells.push(i);
            let n_row_off = usize::try_from(off_ptr[i + 1] - off_ptr[i]).unwrap();
            let last_off = usize::try_from(*pert_off_ptr.last().unwrap()).unwrap();
            pert_off_ptr.push(i32_of(last_off + n_row_off));
        }
    }
    let n_pert = pert_cells.len();
    let total_pert_off = usize::try_from(*pert_off_ptr.last().unwrap()).unwrap();

    let inv_2x2 = |d: &[f64]| -> [f32; 4] {
        let det = d[0] * d[3] - d[1] * d[2];
        let inv_det = 1.0 / det;
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "test helper narrows finite f64 diag inverse to f32"
        )]
        [
            (d[3] * inv_det) as f32,
            (-d[1] * inv_det) as f32,
            (-d[2] * inv_det) as f32,
            (d[0] * inv_det) as f32,
        ]
    };

    for (n_lanes, disabled) in [
        (1_usize, vec![]),
        (4, vec![2_usize]),
        (5, vec![1_usize, 4]),
        (11, vec![0_usize, 3, 4, 7, 10]),
    ] {
        let mut lane_on_h = vec![1_i32; n_lanes];
        for &d in &disabled {
            lane_on_h[d] = 0;
        }
        let mut full_vals_h = Vec::<Vec<f64>>::with_capacity(n_lanes);
        let mut pert_diag_h = Vec::<Vec<f64>>::with_capacity(n_lanes);
        let mut pert_off_h = Vec::<Vec<f64>>::with_capacity(n_lanes);
        let mut pert_inv_h = Vec::<Vec<f32>>::with_capacity(n_lanes);
        let mut b_h = Vec::<Vec<f64>>::with_capacity(n_lanes);
        let mut x_h = Vec::<Vec<f64>>::with_capacity(n_lanes);
        let mut tols_h = vec![0.0_f64; n_lanes];

        for (l, tol_slot) in tols_h.iter_mut().enumerate() {
            let l_f = atome_kernel::cast::usize_to_f64(l);
            let mut v = base_vals.clone();
            let mut pd = vec![0.0_f64; 4 * n_pert];
            let mut po = vec![0.0_f64; 2 * total_pert_off];
            let mut pi = vec![0.0_f32; 4 * n_pert];
            let scale = 1.0 + 0.05 * l_f;
            for (slot_idx, &cell) in pert_cells.iter().enumerate() {
                for j in 0..4 {
                    let val = base_vals[4 * cell + j]
                        * if j == 0 || j == 3 {
                            scale
                        } else {
                            1.0 + 0.02 * l_f
                        };
                    v[4 * cell + j] = val;
                    pd[4 * slot_idx + j] = val;
                }
                let inv = inv_2x2(&pd[4 * slot_idx..4 * slot_idx + 4]);
                pi[4 * slot_idx..4 * slot_idx + 4].copy_from_slice(&inv);
                let s = usize::try_from(off_ptr[cell]).unwrap();
                let e = usize::try_from(off_ptr[cell + 1]).unwrap();
                let ps = usize::try_from(pert_off_ptr[slot_idx]).unwrap();
                for j in 0..(e - s) {
                    let o0 = base_vals[4 * nc + 2 * (s + j)] * (1.0 + 0.03 * l_f);
                    let o1 = base_vals[4 * nc + 2 * (s + j) + 1] * (1.0 + 0.02 * l_f);
                    v[4 * nc + 2 * (s + j)] = o0;
                    v[4 * nc + 2 * (s + j) + 1] = o1;
                    po[2 * (ps + j)] = o0;
                    po[2 * (ps + j) + 1] = o1;
                }
            }
            full_vals_h.push(v);
            pert_diag_h.push(pd);
            pert_off_h.push(po);
            pert_inv_h.push(pi);
            b_h.push(
                (0..ndof)
                    .map(|j| {
                        0.5 + 0.01 * atome_kernel::cast::usize_to_f64((j + 3 * l) % 29)
                    })
                    .collect(),
            );
            x_h.push(
                (0..ndof)
                    .map(|j| 0.03 * atome_kernel::cast::usize_to_f64((j + 5 * l) % 19))
                    .collect(),
            );
            *tol_slot = 1.0e-12;
        }

        let run_case = |shared_base: bool| -> HashMap<String, Vec<f64>> {
            let mut sc = Script::new(&format!("sb_{n_lanes}_{shared_base}"));
            let op_buf = sc.i32s(emu, &off_ptr);
            let le_buf = sc.i32s(emu, &lower_end);
            let oc_buf = sc.i32s(emu, &off_cols);
            let ps_buf = sc.i32s(emu, &pert_slot);
            let pop_buf = sc.i32s(emu, &pert_off_ptr);
            let bv_buf = sc.f64s(emu, &base_vals);
            let binv_buf = sc.f32s(emu, &vec![0.0_f32; 4 * nc]);
            let lane_on = sc.i32s(emu, &lane_on_h);
            let tols = sc.f64s(emu, &tols_h);
            let part = sc.zeros(n_lanes * stride);
            let scalars = sc.zeros(n_lanes * 8);
            let tickets = sc.i32s(emu, &vec![0_i32; n_lanes]);

            let (mut bv_l, mut bi_l, mut pd_l, mut po_l, mut pi_l) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut bb_l, mut bx_l, mut br_l, mut bz_l, mut bp_l, mut bap_l) = (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            for l in 0..n_lanes {
                bv_l.push(sc.f64s(emu, &full_vals_h[l]));
                bi_l.push(sc.f32s(emu, &vec![0.0_f32; 4 * nc]));
                pd_l.push(sc.f64s(emu, &pert_diag_h[l]));
                po_l.push(sc.f64s(emu, &pert_off_h[l]));
                pi_l.push(sc.f32s(emu, &pert_inv_h[l]));
                bb_l.push(sc.f64s(emu, &b_h[l]));
                bx_l.push(sc.f64s(emu, &x_h[l]));
                br_l.push(sc.zeros(ndof));
                bz_l.push(sc.zeros(ndof));
                bp_l.push(sc.zeros(ndof));
                bap_l.push(sc.zeros(ndof));
            }
            let tv = sc.ptrs(&bv_l);
            let tinv = sc.ptrs(&bi_l);
            let tpd = sc.ptrs(&pd_l);
            let tpo = sc.ptrs(&po_l);
            let tpi = sc.ptrs(&pi_l);
            let tb = sc.ptrs(&bb_l);
            let tx = sc.ptrs(&bx_l);
            let tr = sc.ptrs(&br_l);
            let tz = sc.ptrs(&bz_l);
            let tp = sc.ptrs(&bp_l);
            let tap = sc.ptrs(&bap_l);

            let nc_a = Arg::I(i32_of(nc));
            let nl_a = Arg::I(i32_of(n_lanes));
            let st_a = Arg::I(i32_of(stride));
            let n_tiles = n_lanes.div_ceil(4);

            if shared_base {
                sc.launch(
                    "sp3_compact_extract_diag_inv_f32",
                    grid(nc),
                    256,
                    &[nc_a, Arg::B(bv_buf), Arg::B(binv_buf)],
                );
                sc.launch_2d(
                    "sp3_compact_shared_base_pcg_init_res_precond_lanes_f32_f64",
                    (rg, n_tiles),
                    256,
                    &[
                        nc_a,
                        nl_a,
                        st_a,
                        Arg::B(op_buf),
                        Arg::B(le_buf),
                        Arg::B(oc_buf),
                        Arg::B(ps_buf),
                        Arg::B(pop_buf),
                        Arg::B(bv_buf),
                        Arg::B(binv_buf),
                        Arg::B(tpd),
                        Arg::B(tpo),
                        Arg::B(tpi),
                        Arg::B(tb),
                        Arg::B(tx),
                        Arg::B(tr),
                        Arg::B(tz),
                        Arg::B(tp),
                        Arg::B(lane_on),
                        Arg::B(part),
                    ],
                );
            } else {
                for l in 0..n_lanes {
                    sc.launch(
                        "sp3_compact_extract_diag_inv_f32",
                        grid(nc),
                        256,
                        &[nc_a, Arg::B(bv_l[l]), Arg::B(bi_l[l])],
                    );
                }
                sc.launch_2d(
                    "sp3_compact_pcg_init_res_precond_lanes_f32_f64",
                    (rg, n_lanes),
                    256,
                    &[
                        nc_a,
                        st_a,
                        Arg::B(op_buf),
                        Arg::B(le_buf),
                        Arg::B(oc_buf),
                        Arg::B(tv),
                        Arg::B(tinv),
                        Arg::B(tb),
                        Arg::B(tx),
                        Arg::B(tr),
                        Arg::B(tz),
                        Arg::B(tp),
                        Arg::B(lane_on),
                        Arg::B(part),
                    ],
                );
            }
            sc.launch_2d(
                "sp3_pcg_init_scalars_tol_lanes_f64",
                (1, n_lanes),
                256,
                &[
                    Arg::I(i32_of(rg)),
                    st_a,
                    Arg::B(tols),
                    Arg::B(lane_on),
                    Arg::B(part),
                    Arg::B(scalars),
                ],
            );
            for _iter in 0..2 {
                if shared_base {
                    sc.launch_2d(
                        "sp3_compact_shared_base_spmv_dot_alpha_lanes_f64",
                        (rg, n_tiles),
                        256,
                        &[
                            nc_a,
                            nl_a,
                            st_a,
                            Arg::B(op_buf),
                            Arg::B(le_buf),
                            Arg::B(oc_buf),
                            Arg::B(ps_buf),
                            Arg::B(pop_buf),
                            Arg::B(bv_buf),
                            Arg::B(tpd),
                            Arg::B(tpo),
                            Arg::B(tp),
                            Arg::B(tap),
                            Arg::B(lane_on),
                            Arg::B(scalars),
                            Arg::B(part),
                            Arg::B(tickets),
                        ],
                    );
                    sc.launch_2d(
                        "sp3_shared_base_pcg_xr_precond_dots_beta_lanes_f32_f64",
                        (rg, n_tiles),
                        256,
                        &[
                            nc_a,
                            nl_a,
                            st_a,
                            Arg::B(ps_buf),
                            Arg::B(binv_buf),
                            Arg::B(tpi),
                            Arg::B(tp),
                            Arg::B(tap),
                            Arg::B(tx),
                            Arg::B(tr),
                            Arg::B(tz),
                            Arg::B(lane_on),
                            Arg::B(scalars),
                            Arg::B(part),
                            Arg::B(tickets),
                        ],
                    );
                } else {
                    sc.launch_2d(
                        "sp3_compact_spmv_dot_alpha_lanes_f64",
                        (rg, n_lanes),
                        256,
                        &[
                            nc_a,
                            st_a,
                            Arg::B(op_buf),
                            Arg::B(le_buf),
                            Arg::B(oc_buf),
                            Arg::B(tv),
                            Arg::B(tp),
                            Arg::B(tap),
                            Arg::B(lane_on),
                            Arg::B(scalars),
                            Arg::B(part),
                            Arg::B(tickets),
                        ],
                    );
                    sc.launch_2d(
                        "sp3_pcg_xr_precond_dots_beta_lanes_f32_f64",
                        (rg, n_lanes),
                        256,
                        &[
                            nc_a,
                            st_a,
                            Arg::B(tinv),
                            Arg::B(tp),
                            Arg::B(tap),
                            Arg::B(tx),
                            Arg::B(tr),
                            Arg::B(tz),
                            Arg::B(lane_on),
                            Arg::B(scalars),
                            Arg::B(part),
                            Arg::B(tickets),
                        ],
                    );
                }
                sc.launch_2d(
                    "sp3_pcg_update_p_lanes_f64",
                    (ndof.div_ceil(256), n_lanes),
                    256,
                    &[
                        Arg::I(i32_of(ndof)),
                        Arg::B(tz),
                        Arg::B(tp),
                        Arg::B(lane_on),
                        Arg::B(scalars),
                    ],
                );
            }
            sc.dump(emu, "scalars", scalars);
            sc.dump(emu, "partials", part);
            for l in 0..n_lanes {
                sc.dump(emu, &format!("x_{l}"), bx_l[l]);
                sc.dump(emu, &format!("r_{l}"), br_l[l]);
                sc.dump(emu, &format!("z_{l}"), bz_l[l]);
                sc.dump(emu, &format!("p_{l}"), bp_l[l]);
                sc.dump(emu, &format!("ap_{l}"), bap_l[l]);
            }
            sc.run(emu)
        };

        let want = run_case(false);
        let got = run_case(true);
        assert_bits(
            &format!("shared_base(lanes={n_lanes}) scalars"),
            &got["scalars"],
            &want["scalars"],
        );
        for (l, &on) in lane_on_h.iter().enumerate() {
            if on == 0 {
                continue;
            }
            for tag in ["x", "r", "z", "p", "ap"] {
                let k = format!("{tag}_{l}");
                assert_bits(
                    &format!("shared_base(lanes={n_lanes}) {k}"),
                    &got[&k],
                    &want[&k],
                );
            }
        }
        eprintln!(
            "[emu] shared_base K=4 compact kernels (n_lanes={n_lanes}, disabled={disabled:?}): BIT-EXACT"
        );
    }
}
