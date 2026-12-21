# Rust Code Cleaning Rules
> **Base:** [Microsoft Rust Training](https://microsoft.github.io/RustTraining/) (*Type-Driven Correctness*, *Rust Patterns*, *Engineering Practices*)  
> **Specializations:** Formal Verification (**Creusot**) & **Physics Simulations**

---

## 1. Core Hygiene & Idioms (Microsoft Rust Training Base)

### Type-Driven Correctness
- **Make invalid states unrepresentable:** Use enums and newtypes instead of primitive types (`f64`, `usize`, `bool`) or sentinel values.
- **Type-state pattern:** Encode lifecycle states (e.g., `Uninitialized` $\rightarrow$ `Initialized` $\rightarrow$ `Stepped`) in the type system using `PhantomData` to catch logic errors at compile time.
- **Eliminate boolean blindness:** Replace `fn step(dt: f64, clamp: bool)` with explicit enums (`enum Boundary { Clamp, Periodic }`).

### Ownership, Safety & APIs
- **Borrow over clone:** Accept slices (`&[T]`), `&str`, or `&T` unless ownership is genuinely required.
- **Explicit error handling:** No `.unwrap()` or `.expect()` in library or simulation loops. Use `Result<T, E>` with domain-specific errors, or prove absence of failure with Creusot.
- **Isolate `unsafe`:** Minimize `unsafe` blocks, document every safety invariant with a `// SAFETY:` comment, and wrap them in safe abstractions.
- **Tooling baseline:** Every commit must pass:
  - `cargo fmt --check`
  - `cargo clippy --all-targets -- -D warnings`
  - `cargo test`

---

## 2. Formal Verification Rules (Creusot)

Creusot translates safe Rust into WhyML for SMT verification. Writing "provable Rust" requires keeping code modular, pure, and free of verification-hostile patterns.

### Contracts & Specifications
- **Total functions & explicit preconditions:** Write `#[requires(...)]` for every assumption (e.g., non-empty slices, bounds, non-zero divisors) so no runtime panics remain possible.
- **Strong postconditions:** Specify *what* the function guarantees with `#[ensures(...)]` (e.g., conservation laws, bounds, sortedness, length preservation).
- **Loop invariants are mandatory:** Every `for`/`while` loop that mutates state or indexes slices must declare `#[invariant(...)]` capturing:
  - Index bounds ($0 \le i \le \text{len}$).
  - Relationship between accumulated state and processed elements.
  - Termination variant (`#[variant(...)]`) for `while` loops or recursion.
- **Use `@` (View / ShallowModel) cleanly:** Express specifications in terms of mathematical models (`Seq`, `Int`, `FSet`) rather than low-level implementation details.

### Verification-Friendly Code Structure
- **Prefer pure helpers:** Separate pure computation from mutation/I/O. Mark pure specification helpers with `#[logic]` and `#[predicate]`.
- **Keep functions small and modular:** SMT solvers struggle with monolithic functions. Break complex update steps into small lemmas/functions with crisp contracts.
- **Avoid unsupported / opaque constructs:**
  - Prefer explicit loops or simple slice indexing over complex iterator combinator chains if they obscure invariants.
  - Avoid interior mutability (`RefCell`, `Mutex`) and trait objects (`dyn Trait`) inside verified cores.
  - Use `#[trusted]` **only** at FFI or unmodeled std boundaries, and keep those shims as tiny as possible.
- **Integer overflow discipline:** Rust wraps or panics on overflow; Creusot treats integer ops as mathematical bounds checks. Prove bounds with `#[requires]` or use checked/saturating arithmetic explicitly.

---

## 3. Physics Simulation Rules

### Dimensional Safety & Units
- **Never mix raw scalars:** Use zero-cost newtypes or unit libraries (e.g., `uom`) to distinguish length ($L$), time ($T$), mass ($M$), velocity ($L T^{-1}$), and force ($M L T^{-2}$).
- **Explicit coordinate frames:** Separate `LocalPos`, `WorldPos`, and `BodyFrame` vectors at the type level.

### Numerical Stability & Floating-Point Discipline
- **No exact float equality:** Never write `x == y` for `f32`/`f64`. Use absolute/relative tolerances:
  $$|a - b| \le \max(\varepsilon_{\text{abs}}, \varepsilon_{\text{rel}} \cdot \max(|a|, |b|))$$
- **Guard against `NaN` and `Inf`:** Validate inputs and state transitions (e.g., assert or prove `is_finite()`, guard divisions against zero denominators, clamp `acos` inputs to $[-1, 1]$).
- **Prefer `f64` for state accumulation:** Use `f64` for integration, time tracking, and energy calculations to minimize catastrophic cancellation and drift. Downcast to `f32` only for rendering/GPU upload.
- **Deterministic fixed timestep:** Decouple simulation stepping (`dt` constant) from wall-clock rendering. Never pass variable frame deltas directly into integrators.
- **Symplectic / structure-preserving integrators:** Prefer Velocity Verlet or semi-implicit Euler over explicit Euler for conservative mechanical systems to keep energy drift bounded.

### Memory Layout & Performance
- **SoA over AoS for hot loops:** Store hot particle/body arrays in Structure-of-Arrays (SoA) layout for cache locality and auto-vectorization.
- **Zero allocations in the step loop:** Pre-allocate scratch buffers and spatial acceleration grids (BVH, uniform grids) during initialization.
- **Determinism for reproducibility:** Avoid `HashMap` iteration order in physics updates (use `BTreeMap` or dense indexed `Vec`s) and seed all PRNGs explicitly.

---

## 4. Quick Pre-Merge Checklist

- [ ] No raw primitives where a newtype/unit or enum applies.
- [ ] Zero `.unwrap()` / `.expect()` in simulation core.
- [ ] Every loop in verified modules has `#[invariant(...)]`.
- [ ] No exact floating-point equality (`==` / `!=`).
- [ ] No heap allocations inside `step(&mut self, dt)`.
- [ ] `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test`, and `cargo creusot prove` pass.

-> comes from a preanalysis of https://microsoft.github.io/RustTraining/

This is the complete, unified 90-character layout specification for Rust and TOML (matching `service_b/rustfmt.toml`, `service_b/taplo.toml`, and `scripts/check_rust_style.sh`), integrating the MIT SPDX header, unbannered top-of-file metadata, statics section, impl Drop placement, // unsafe functions, and the symmetric UNSAFE isolation banner.

1. Rules Summary

⚬ File Header (unbannered, line 1): Start every file (including `build.rs` and `tests/*.rs`) with // SPDX-License-Identifier: MIT (or # SPDX-License-Identifier: MIT in TOML), followed by module docs (//!), crate attributes (#![...]), mod declarations, and use imports—no section banner above imports.
⚬ Top-Level Sections (90 chars, preceded by 2 blank lines): Lowercase name ending in section, padded to column 90 (// - <name> section ... - //). Omit unused sections. Canonical order:
  constants → statics → types → traits → structures → enumerations → functions → macros (move macros above callers when local items invoke them).
⚬ Major Boundaries (3-line, 90 chars, preceded by 2 blank lines): Reserve // ---...--- // triple banners for main section and tests section in Rust, and profiles section (or workspace section) in TOML.
⚬ Inner Block Labels (preceded by 1 blank line):
  ⚬ trait: // constants, // types, // required functions, // provided functions (or // empty trait).
  ⚬ Inherent impl T: // constants, // types, // constructors, // destructors (explicit consuming teardown such as into_* or close), // functions, // unsafe functions (with mandatory /// # Safety doc comments).
  ⚬ impl Drop for T: Placed immediately after the inherent impl T block, before all other trait impls.
  ⚬ impl Trait for T: // constants, // types, // required functions, // overridden functions (or // empty impl).
⚬ UNSAFE Block Banner (90 chars): Wrap every unsafe { ... } block in symmetric ASCII-hyphen UNSAFE banners padded to column 90 (adjusting hyphen counts for indentation—since Rust indents by 4 spaces, both sides always stay strictly equal). Place // SAFETY: <invariant> directly beneath the opening banner so it satisfies clippy::undocumented_unsafe_blocks automatically:
  // -------------------------------------- UNSAFE -------------------------------------- //
  // SAFETY: <concrete invariant justifying soundness>
  unsafe { ... }
  // -------------------------------------- UNSAFE -------------------------------------- //
  
⚬ CI Enforcement: Validate banner widths (exactly 90 characters), lowercase naming, SPDX presence, and symmetric UNSAFE banners via `scripts/check_rust_style.sh` rather than counting spaces by hand.

2. Complete 90-Character Rust Example

// SPDX-License-Identifier: MIT

//! Lock-free ring slot primitives.

#![deny(unsafe_op_in_unsafe_fn)]

use core::sync::atomic::{AtomicU64, Ordering};


// - constants section                                                      - //

pub const CACHE_LINE_BYTES: usize = 64;
pub const RING_CAPACITY: usize = 1024;
pub const RING_MASK: usize = RING_CAPACITY - 1;

const _: () = assert!(
    (RING_CAPACITY & RING_MASK) == 0,
    "RING_CAPACITY must be a power of two",
);


// - statics section                                                        - //

static RELEASED_LEASES: AtomicU64 = AtomicU64::new(0);


// - types section                                                          - //

pub type TimestampNs = u64;
pub type Payload = u32;


// - traits section                                                         - //

pub trait RingMarker {
    // empty trait
}

pub trait RingEntry: RingMarker {
    // constants
    const MAX_PAYLOAD: Payload = Payload::MAX;

    // types
    type Raw;

    // required functions
    fn timestamp_ns(&self) -> TimestampNs;
    fn to_raw(&self) -> Self::Raw;

    // provided functions
    #[inline(always)]
    fn is_newer_than(&self, other: &Self) -> bool {
        self.timestamp_ns() > other.timestamp_ns()
    }
}


// - structures section                                                     - //

#[repr(align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Slot {
    pub timestamp_ns: TimestampNs,
    pub payload: Payload,
}

impl Slot {
    // constants
    pub const EMPTY: Self = Self {
        timestamp_ns: 0,
        payload: 0,
    };

    // constructors
    #[inline(always)]
    #[must_use]
    pub const fn new(timestamp_ns: TimestampNs, payload: Payload) -> Self {
        Self {
            timestamp_ns,
            payload,
        }
    }

    // destructors
    #[inline(always)]
    #[must_use]
    pub const fn into_payload(self) -> Payload {
        self.payload
    }

    // functions
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.timestamp_ns == 0 && self.payload == 0
    }

    // unsafe functions
    /// # Safety
    ///
    /// `ptr` must be non-null, aligned to 64 bytes, and valid for reads of
    /// `Slot` for the duration of this call.
    #[inline(always)]
    #[must_use]
    pub unsafe fn read_raw(ptr: *const Self) -> Self {
        // ----------------------------- UNSAFE ----------------------------- //
        // SAFETY: Caller guarantees `ptr` is non-null, properly aligned, and
        // points to an initialised `Slot`.
        unsafe { ptr.read() }
        // ----------------------------- UNSAFE ----------------------------- //
    }
}

impl RingMarker for Slot {
    // empty impl
}

impl RingEntry for Slot {
    // constants
    const MAX_PAYLOAD: Payload = u32::MAX;

    // types
    type Raw = (TimestampNs, Payload);

    // required functions
    #[inline(always)]
    fn timestamp_ns(&self) -> TimestampNs {
        self.timestamp_ns
    }

    #[inline(always)]
    fn to_raw(&self) -> Self::Raw {
        (self.timestamp_ns, self.payload)
    }

    // overridden functions
    #[inline(always)]
    fn is_newer_than(&self, other: &Self) -> bool {
        self.timestamp_ns > other.timestamp_ns
    }
}

#[derive(Debug)]
pub struct SlotLease {
    slot_index: usize,
}

impl SlotLease {
    // constructors
    #[inline(always)]
    #[must_use]
    pub const fn acquire(slot_index: usize) -> Self {
        Self { slot_index }
    }

    // functions
    #[inline(always)]
    #[must_use]
    pub const fn slot_index(&self) -> usize {
        self.slot_index
    }
}

impl Drop for SlotLease {
    // required functions
    fn drop(&mut self) {
        RELEASED_LEASES.fetch_add(1, Ordering::Relaxed);
    }
}


// - enumerations section                                                   - //

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushStatus {
    Written = 0,
    Full = 1,
}

impl PushStatus {
    // functions
    #[inline(always)]
    #[must_use]
    pub const fn is_written(self) -> bool {
        matches!(self, Self::Written)
    }
}


// - functions section                                                      - //

#[inline(always)]
#[must_use]
pub const fn wrap_index(idx: usize) -> usize {
    idx & RING_MASK
}


// - macros section                                                         - //

macro_rules! ring_unreachable {
    () => {
        core::hint::unreachable_unchecked()
    };
}


// -------------------------------------------------------------------------- //
// - main section                                                           - //
// -------------------------------------------------------------------------- //

fn main() {
    let slot = Slot::new(10, wrap_index(RING_CAPACITY + 1) as Payload);
    let lease = SlotLease::acquire(0);
    let status = PushStatus::Written;
    let _ = (
        slot.to_raw(),
        slot.into_payload(),
        lease.slot_index(),
        status.is_written(),
    );
}


// -------------------------------------------------------------------------- //
// - tests section                                                          - //
// -------------------------------------------------------------------------- //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_at_capacity() {
        assert_eq!(wrap_index(0), 0);
        assert_eq!(wrap_index(RING_CAPACITY), 0);
        assert_eq!(wrap_index(RING_CAPACITY + 5), 5);
    }

    #[test]
    fn reads_slot_via_raw_pointer() {
        let slot = Slot::new(42, 7);
        let ptr: *const Slot = &slot;
        // ----------------------------- UNSAFE ----------------------------- //
        // SAFETY: `ptr` comes from a live stack reference `&slot`, so it is
        // non-null, 64-byte aligned, and valid for reads.
        let copy = unsafe { Slot::read_raw(ptr) };
        // ----------------------------- UNSAFE ----------------------------- //
        assert_eq!(copy.timestamp_ns(), 42);
        assert_eq!(copy.into_payload(), 7);
    }

    #[test]
    fn tracks_dropped_leases() {
        let before = RELEASED_LEASES.load(Ordering::Relaxed);
        {
            let lease = SlotLease::acquire(3);
            assert_eq!(lease.slot_index(), 3);
        }
        assert_eq!(RELEASED_LEASES.load(Ordering::Relaxed), before + 1);
    }
}


(Optimisation notes: #![deny(unsafe_op_in_unsafe_fn)] forces narrow, auditable unsafe scopes without adding runtime cost; Ordering::Relaxed on RELEASED_LEASES emits a single lock-free fetch_add instruction without unnecessary memory fences for a telemetry counter; #[repr(align(64))] isolates each Slot onto its own 64-byte cache line to eliminate cross-core false sharing; #[repr(u8)] guarantees a 1-byte discriminant for PushStatus; wrap_index folds modulo wrapping into a single-cycle bitwise AND verified power-of-two at compile time via const _: () = assert!(...); and #[inline(always)] allows static monomorphisation to collapse RingEntry calls into direct field reads.)

3. Complete 90-Character .toml Example (Cargo.toml)

# SPDX-License-Identifier: MIT


# - package section                                                          - #

[package]
name = "ring_buffer"
version = "0.1.0"
edition = "2024"
rust-version = "1.85"
license = "MIT"


# - features section                                                         - #

[features]
default = []
std = []


# - dependencies section                                                     - #

# runtime
[dependencies]

# dev
[dev-dependencies]
criterion = { version = "0.5", default-features = false }

# build
[build-dependencies]


# - lints section                                                            - #

[lints.rust]
unsafe_op_in_unsafe_fn = "deny"
missing_debug_implementations = "warn"

[lints.clippy]
pedantic = { level = "warn", priority = -1 }
undocumented_unsafe_blocks = "deny"
unwrap_used = "deny"


# ---------------------------------------------------------------------------- #
# - profiles section                                                         - #
# ---------------------------------------------------------------------------- #

# dev
[profile.dev]
opt-level = 1

# release
[profile.release]
opt-level = 3
lto = "fat"
codegen-units = 1
panic = "abort"
strip = "symbols"

# bench
[profile.bench]
inherits = "release"
debug = true
strip = "none"


(Optimisation notes: undocumented_unsafe_blocks = "deny" enforces the // SAFETY: justification inside every UNSAFE banner at compile time; lto = "fat" with codegen-units = 1 maximises cross-crate inlining and dead-code elimination; panic = "abort" strips unwinding landing pads; and profile.bench keeps full release optimisations whilst preserving debug symbols for profiling.)

Formatter Config Recap

Keep the 90-column width and two-blank-line spacing intact across both ecosystems (matching `service_b/rustfmt.toml` and `service_b/taplo.toml`):

⚬ rustfmt.toml:
  # SPDX-License-Identifier: MIT
  
  max_width = 90
  
⚬ taplo.toml:
  # SPDX-License-Identifier: MIT
  
  [formatting]
  column_width = 90
  allowed_blank_lines = 2




When you add an allow on a clippy check that is not permitted : keep the allow the most narrow possible. 