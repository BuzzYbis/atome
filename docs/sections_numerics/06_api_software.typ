#import "../common/template.typ": *
#import "../common/notation.typ": *

= Nuclear Data Pipeline & Formal Data--Solver API <sec:num-api>

This chapter locks down the decoupled two-service software architecture separating *Service A --- Nuclear Data Pipeline (OxCaml)* from *Service B --- Core Physics Solver (Rust)* via a versioned, schema-validated binary/HDF5 contract (`NuclearDataBundle`).

== Decoupled Two-Service Pipeline Architecture <sec:num-arch-split>

Separating nuclear data processing from numerical PDE solving isolates ENDF-6 parsing complexity, unit verification, and resonance condensation from high-performance sparse linear algebra (@fig:api-pipeline).

#figure(
  table(
    columns: (1.2fr, 1.3fr, 1.3fr),
    [*Service A: Nuclear Data Pipeline (OxCaml)*], [*Formal Data--Solver API (`NuclearDataBundle` v1.0)*], [*Service B: Core Physics Solver (Rust)*],
    [
      - Ingests pre-processed *JEFF-3.3* @plompen2020 (v1 baseline) / *ENDF/B-VIII.1* @nobre2026_endf81 (NJOY GENDF default; *JEFF-4.0* @jeff40_2025 & ACE/OpenMC integration post-v1) @macfarlane2017
      - Parses raw ENDF-6 MF=8 (MT=454/457/459) & MF=1/MT=458 @trkov2018
      - Unboxed phantom-typed units (`barn`, `cm_inv`, `kelvin`, `ev`, `s_inv`) & distinct group-index types
      - Bondarenko $f$-factors, group collapsing, external SPH import & Bateman graph
    ],
    [
      - Immutable versioned artifact (`manifest.json` + `bundle.h5`)
      - SHA-256 provenance hash & schema version lock
      - Canonical ZAI nuclide encoding ($10000 Z + 10 A + M$)
      - CSR Legendre scattering, Bondarenko $(T, sigZero)$ tensors, per-family delayed data, isomeric branching
      - Optional pre-homogenized `macro_tables` + SPH factors
    ],
    [
      - Startup deserialization from `bundle.h5` into aligned SoA & CSR/BSR buffers (`Vec<f64>`, `Vec<u32>`; future M4--M7a `faer`, SIMD, `rayon`)
      - Unit-safe boundary newtypes (`#[repr(transparent)]` wrappers)
      - Runtime-selectable `GeometryEngine` (`RZ`, `Hex2D`, `HexZ`, future `Cartesian3D`)
      - Implemented M3--M4 `FvmNeutronicsSolver` / `MultiGroupOperator` (`TransportSP3` $arrow.l.r$ `DiffusionP1`) & `CramDepletionEngine` / `BurnupStepper` (`CRAM-14/16` `IPF`/`PFD`, `CE/LI`--`LE/QI`)
      - Planned M5--M6 multi-channel TH & PCQM / Direct BDF-2 transients
    ],
  ),
  caption: [Decoupled OxCaml $arrow.r$ Data--Solver API $arrow.r$ Rust system architecture.],
) <fig:api-pipeline>

== Service A: OxCaml Nuclear Data Pipeline <sec:num-oxcaml>

Service A exploits OCaml/OxCaml algebraic data types, exhaustive pattern matching over ENDF-6 MF/MT records, and *zero-overhead phantom-typed physical dimensions* (`type 'u qty = private float` with Flambda2 unboxing at call sites and optional unboxed `float#` [`float64` layout] arrays inside hot inner loops) plus distinct `src_group`/`dst_group` index types so that unit mismatches or transposed energy-group indices fail at compile time rather than silently corrupting cross-sections.

```ocaml
(* Service A - OxCaml Phantom-Typed Units & Pipeline Signatures *)
module Units : sig
  type barn and cm_inv and atom_per_b_cm and kelvin and ev and s_inv
  (* Exposed as private float for Flambda2 unboxing; hot loops use explicit float# kernels *)
  type 'u qty = private float

  val barn : float -> barn qty
  val cm_inv : float -> cm_inv qty
  val atom_per_b_cm : float -> atom_per_b_cm qty
  val kelvin : float -> kelvin qty
  val ev : float -> ev qty
  val s_inv : float -> s_inv qty
  val to_float : 'u qty -> float
  val add : 'u qty -> 'u qty -> 'u qty
  val mul_density_xs : atom_per_b_cm qty -> barn qty -> cm_inv qty
  val sqrt_kelvin : kelvin qty -> float
end

module Group_idx : sig
  type src = private int
  type dst = private int
  val of_int_src : int -> src
  val of_int_dst : int -> dst
end

module Nuclide_id : sig
  (* Canonical ZAI integer encoding: z * 10000 + a * 10 + isomer (isomer in 0..9) *)
  type t = private int
  val make : z:int -> a:int -> isomer:int -> (t, string) result
  val z_a_m : t -> int * int * int
  val to_hdf5_group : t -> string (* e.g. "92_235_0" *)
end

module Pipeline : sig
  type raw_endf_sources = {
    decay_mf8_mt457 : string list;
    indep_yield_mf8_mt454 : string list;
    cum_yield_mf8_mt459 : string list;
    fission_energy_mf1_mt458 : string list;
  }

  type processed_xs_source =
    | Njoy_gendf of string
    | Openmc_hdf5 of { path : string; fine_groups_ev : Units.ev Units.qty array;
                       weighting_spectrum : float array }
    | Ace_directory of { dir : string; fine_groups_ev : Units.ev Units.qty array;
                         weighting_spectrum : float array }

  type external_sph_source = {
    region_ids : string array;
    sph_factors_by_state : float array array; (* imported from reference lattice code *)
  }

  val build_bundle :
    library_id:string ->
    target_groups_ev:Units.ev Units.qty array ->
    temp_grid_k:Units.kelvin Units.qty array ->
    sigma0_grid_b:Units.barn Units.qty array ->
    delayed_families:int ->
    region_spectra:(string * float array) list ->
    depletion_chain_zaids:Nuclide_id.t array ->
    xs_source:processed_xs_source ->
    endf_sublibs:raw_endf_sources ->
    sph_inputs:external_sph_source option ->
    out_dir:string ->
    (unit, string) result
end
```

Service A validates five invariants before emitting `NuclearDataBundle`: (i) strict monotonicity of energy bounds $E_0 > E_1 > dots > E_G > 0$, (ii) normalized fission spectra $sum_(g=1)^G chiPg(g) = 1$ and $sum_(g=1)^G chiDg(i, g) = 1$, (iii) non-negativity of all total/capture/fission cross-sections and Bondarenko factors $f_(x,k,g) > 0$, (iv) per-decay-mode branching sum $sum_k b_(j -> k)^"mode" = 1$ for every active decay channel of unstable nuclides (accounting separately for $alpha$-emitted $attach("He", tl: 4)$, $beta^- n$ neutrons, and spontaneous-fission fragments), and (v) SHA-256 cryptographic checksum of all input evaluated files.

== Formal Interface Contract (`NuclearDataBundle` Schema v1.0) <sec:num-bundle-schema>

The canonical on-disk exchange format consists of a self-describing JSON manifest (`manifest.json`) paired with an HDF5 binary archive (`bundle.h5`) using IEEE-754 little-endian `f64` arrays. Every physical nuclide record uses the single canonical $"ZAI" = 10000 Z + 10 A + M$ integer key (`u32`, $M in 0..9$), while lumped pseudo-fission products (`LFP_U235`, `LFP_U238`, `LFP_Pu239`, `LFP_Pu241`) occupy the reserved synthetic key block $9900000..9909999$, mapped deterministically to HDF5 group paths `{Z}_{A}_{M}` (or `lfp/{zai}`) via `Nuclide_id.to_hdf5_group`.

```json
{
  "schema_version": "1.0.0",
  "library_id": "JEFF-3.3",
  "sha256_provenance": "<example_sha256_of_evaluated_input_files>",
  "bundle_sha256": "<example_sha256_of_bundle_h5>",
  "njoy_version": "2016.78",
  "openmc_version": "0.15.0",
  "hdf5_version": "1.14.5",
  "energy_bounds_ev": [1.964e7, 1.0e7, 6.0653e6, 8.3153, 4.0, 0.54, 0.1, 1.0e-5],
  "num_groups": 7,
  "delayed_group_count": 8,
  "delayed_lambda_s_inv": [0.01246, 0.02829, 0.04252, 0.13304, 0.29247, 0.66649, 1.63478, 3.55460],
  "legendre_order_max": 3,
  "allow_upscatter": false,
  "temperature_grid_k": [293.6, 600.0, 900.0, 1200.0, 1500.0, 1800.0, 2500.0],
  "sigma0_grid_b": [1.0e10, 1.0e4, 1.0e3, 3.0e2, 1.0e2, 3.0e1, 1.0e1, 1.0],
  "region_ids": ["ic_mox", "oc_mox", "rad_blanket", "ax_blanket", "csd_rod"],
  "rx_names": ["total", "absorption", "capture", "fission", "n2n", "np", "nalpha", "nu_fission", "dest", "n3n"],
  "rx_ss_names": ["total", "capture", "fission", "elastic", "p1_transport"],
  "nuclide_zais": [922350, 922380, 942390, 942400, 110230]
}
```

#contract-box([HDF5 Dataset Layout Inside `bundle.h5`])[
  All datasets follow the locked unit conventions (cm, b, eV, K, s):
  - `/metadata/inv_velocity_s_per_cm`: `f64[N_reg, G]` (region-spectrum-weighted $1 / vg$ indexed by `region_ids`);
  - `/metadata/escape_xs`: `bell_factor: f64`, `mean_chord_cm: f64[N_reg]`, `dancoff: f64[N_reg, G]`, `sigma_e_cm_inv: f64[N_reg, G]` (for runtime Bondarenko $sigZero$ updates per Document 1, Eq. (3.6));
  - `/metadata/decay_heat_ans51`: `alpha_h: f64[J]`, `lambda_h_s_inv: f64[J]` ($J = 23$ ANSI/ANS-5.1 decay-heat groups);
  - `/nuclides/{Z}_{A}_{M}/scalars`: `zai: u32`, `atomic_mass_amu: f64`, `decay_lambda_s_inv: f64`, `lambda_sf_s_inv: f64`, `kappa_prompt_ev: f64`, `kappa_decay_ev: f64`, `kappa_capture_ev: f64` (aligned with Document 1, Eqs. (2.14)--(2.15) & (3.2); converted to J on load via exact $1.602176634 times 10^(-19) thin "J/eV"$; `kappa_capture_j` is stored in `NuclideData` for future capture-gamma heating);
  - `/nuclides/{Z}_{A}_{M}/decay_branching`: `mode_id: u8[K_d]` (`0:beta-`, `1:EC/beta+`, `2:alpha`, `3:IT`, `4:beta-n`, `5:SF`, `6:n`, `7:p`), `target_zais: u32[K_d]`, `branching_ratios: f64[K_d]`;
  - `/nuclides/{Z}_{A}_{M}/transmutation_branching`: `rx_id: u8[K_t]` (`0:(n,g)`, `1:(n,2n)`, `2:(n,p)`, `3:(n,alpha)`, `4:(n,n')`, `5:(n,3n)`), `target_zais: u32[K_t]`, `isomeric_ratios: f64[K_t, G]` (resolving e.g. $attach("Am", tl: 241)(n,gamma)attach("Am", tl: 242) / attach("Am", tl: "242m")$);
  - `/nuclides/{Z}_{A}_{M}/fission_yields`: `incident_energies_ev: f64[N_E]`, `product_zais: u32[K_y]`, `indep_yields: f64[N_E, K_y]`, `cum_yields: f64[N_E, K_y]`, `sf_product_zais: u32[K_sf]`, `sf_yields: f64[K_sf]` (interpolated piecewise-linearly in $ln E$ / $E$ using the local spectrum mean fission energy);
  - `/nuclides/{Z}_{A}_{M}/sigma_inf`: `f64[N_rx, G]` in barn ordered by `rx_names`;
  - `/nuclides/{Z}_{A}_{M}/f_factors`: `f64[N_rx_ss, N_T, N_s0, G]` dimensionless Bondarenko self-shielding tensors ordered by `rx_ss_names` (`p1_transport` scales the full infinite-dilution transport XS $(sigma_t^infinity - sigma_(s 1,"out")^infinity)$, while $P_2$/$P_3$ within-group scattering diagonals are self-shielded by `elastic`);
  - `/nuclides/{Z}_{A}_{M}/scatter_l{0..3}`: sparse CSR matrices with *row = destination group $g$* and *column = source group $g'$* (`indptr: u32[G+1]`, `indices: u32[nnz]`, `values: f64[nnz]` in barn, following the standard NJOY `GROUPR` neutron-production convention where $2 times "MT=16"$ $(n,2n)$ and $3 times "MT=17"$ $(n,3n)$ emissions are folded into `scatter_l0` and $sigma_a$ excludes $(n,2n)$/$(n,3n)$), with within-group diagonal closure over outgoing groups $g'$ (column sum for fixed source group $g$) enforced via $sigma_(s 0, g -> g) = sigma_(t,g) - sigma_(a,g) + sigma_((n,2n),g) + 2 thin sigma_((n,3n),g) - sum_(g' != g) sigma_(s 0, g -> g')$;
  - `/nuclides/{Z}_{A}_{M}/fission_spectra`: `chi_prompt: f64[G]`, `chi_delayed: f64[I, G]`, `nu_prompt: f64[G]`, `nu_delayed: f64[I, G]` (per-family delayed yields enabling $beta_i$ and $Fmat_(d,i)$);
  - `/macro_tables/{region_id}/` *(optional SPH/pre-homogenized mode; `manifest.json <= 64 KiB`)*: currently emits 1D `sph_factors: f64[G]` ($mu_(m,g)$ per Document 1, Eq. (3.8)), with full multi-state tables (`state_axes`, `macro_sigma[N_state, N_rx, G]`, `sig_t2[N_state, G]`, `diff_coeff[N_state, 2, G]`, `macro_scatter_l0_csr[N_state, nnz]`, `chi_p`, `chi_d`, `beta_i`, `inv_vel`, `sph_factors[N_state, G]`) reserved for future pre-homogenized lookup tables.
]

== Service B: Rust Core Physics Solver Architecture <sec:num-rust>

Service B deserializes `NuclearDataBundle` once at startup into cache-aligned, contiguous Structure-of-Arrays (SoA) and CSR/BSR buffers (`Vec<f64>`, `Vec<u32>`; with `BondarenkoXsProvider`, `MultiGroupOperator`, `FvmNeutronicsSolver`, `CramDepletionEngine`/`BurnupStepper`, and `rayon` parallel zone depletion implemented for M1--M4, and the generic `CrossSectionProvider` SoA refactor, `ThermalHydraulicsModel`/`TransientSolver` implementations, and `faer` sparse/dense BLAS planned across M5--M7a). Boundary interfaces wrap physical quantities in `#[repr(transparent)]` zero-cost Rust newtypes (`CmInv(f64)`, `Kelvin(f64)`, `Pascal(f64)`) to preserve type-safe units across the API boundary.

```rust
#[derive(Clone, Copy, Debug, PartialEq)] pub struct CmInv(f64);
#[derive(Clone, Copy, Debug, PartialEq)] pub struct Kelvin(f64);
#[derive(Clone, Copy, Debug, PartialEq)] pub struct Pascal(f64);
#[derive(Clone, Copy, Debug, PartialEq)] pub struct JPerKg(f64);
#[derive(Clone, Copy, Debug, PartialEq)] pub struct KgPerS(f64);
impl CmInv  { pub fn new(v: f64) -> Self { Self(v) } pub fn get(self) -> f64 { self.0 } }
impl Kelvin { pub fn new(v: f64) -> Self { Self(v) } pub fn get(self) -> f64 { self.0 } }
impl Pascal { pub fn new(v: f64) -> Self { Self(v) } pub fn get(self) -> f64 { self.0 } }
impl JPerKg { pub fn new(v: f64) -> Self { Self(v) } pub fn get(self) -> f64 { self.0 } }
impl KgPerS { pub fn new(v: f64) -> Self { Self(v) } pub fn get(self) -> f64 { self.0 } }

pub enum SolverErr { NonConverged(String), InvalidInput(String), BoilingAlarm(Kelvin), MeltAlarm(Kelvin) }
pub enum TransportMode { DiffusionP1, TransportSP3 }
pub enum BoundaryCond { Albedo(Vec<f64>), DirichletZero, MmsFlux(Vec<f64>) }
pub enum FaceKind { Interior { neighbor: usize, d_neighbor_cm: f64 }, Boundary(BoundaryCond) }
pub struct FaceDescriptor { pub owner: usize, pub kind: FaceKind, pub area_cm2: f64, pub d_owner_cm: f64 }
pub struct MacroXsField { /* SoA: sig_t, sig_tr, sig_t2, d0, d2, nu_sig_f, sig_s0_csr, chi, chi_p, chi_d, beta_i, inv_vel, kappa_prompt_sig_f, kappa_decay_sig_f */ }
pub struct BlockLinearOp { /* BSR 2x2 (SP3) or CSR 1x1 (P1) loss+scatter and fission operators */ }
pub struct EigenTol { pub k_tol: f64, pub flux_tol: f64, pub fiss_tol: f64, pub inner_floor: f64 }
pub struct FluxVec(pub Vec<f64>);
pub struct FluxSnapshot { pub t_s: f64, pub zone_flux: Vec<f64> }
pub struct TransientState { /* flux, shape, p_amp, precursors_c, decay_heat_h, th_field */ }
pub struct StepStats { pub dt_shape: f64, pub shape_err: f64, pub picard_iters: usize }
pub struct ThField { /* t_eff, t_clad, t_na, rho_na, p_na, mdot_ch, boiling_margin */ }
pub struct CoreBoundaryInputs { pub t_in: Vec<Kelvin>, pub mdot_core: KgPerS, pub p_out: Pascal, pub z_cr: Vec<f64> }

pub trait GeometryEngine: Send + Sync {
    fn num_cells(&self) -> usize;
    fn cell_volumes(&self) -> &[f64];
    fn faces(&self) -> &[FaceDescriptor];
    fn axial_buckling_sq(&self) -> Option<f64>; // active only in Hex2D
    /// Idempotent update relative to immutable cold reference geometry (never compounds across Picard steps).
    fn apply_expansion(&mut self, eps_r: f64, eps_z: &[f64]);
}

pub trait CrossSectionProvider: Send + Sync {
    fn evaluate_macro_xs(
        &self, mesh: &dyn GeometryEngine, th: &ThField, n_dens: &[f64], z_cr_eff: &[f64],
    ) -> Result<MacroXsField, SolverErr>;
}

pub trait NeutronicsOperator: Send + Sync {
    fn mode(&self) -> TransportMode;
    fn assemble_system(&self, mesh: &dyn GeometryEngine, xs: &MacroXsField) -> BlockLinearOp;
    fn solve_eigenvalue(&self, op: &BlockLinearOp, tol: &EigenTol) -> Result<(f64, FluxVec), SolverErr>;
    fn solve_adjoint(&self, op: &BlockLinearOp, keff: f64, tol: &EigenTol) -> Result<(f64, FluxVec), SolverErr>;
}

pub trait TransientSolver: Send + Sync {
    fn step_pcqm(
        &self, neut: &dyn NeutronicsOperator, mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider, th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs, state: &mut TransientState, dt_shape: f64,
    ) -> Result<StepStats, SolverErr>;
    fn step_direct_bdf(
        &self, neut: &dyn NeutronicsOperator, mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider, th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs, state: &mut TransientState, dt: f64, order: u8,
    ) -> Result<StepStats, SolverErr>;
}

/// Keyed on (enthalpy, pressure) to support both single-phase liquid Na and future two-phase BWR
pub trait CoolantEos: Send + Sync {
    fn temp_from_hp(&self, h: JPerKg, press: Pascal) -> Result<Kelvin, SolverErr>;
    fn enthalpy_from_tp(&self, temp: Kelvin, press: Pascal) -> Result<JPerKg, SolverErr>;
    fn density(&self, h: JPerKg, press: Pascal) -> Result<f64, SolverErr>;
    fn thermal_conductivity(&self, h: JPerKg, press: Pascal) -> Result<f64, SolverErr>;
    fn viscosity(&self, h: JPerKg, press: Pascal) -> Result<f64, SolverErr>;
    fn saturation_temp(&self, press: Pascal) -> Result<Option<Kelvin>, SolverErr>;
}

/// Pure/rollback-safe TH stepper: consumes `prev: &ThField` cleanly so PCQM retries never corrupt t_n state.
pub trait ThermalHydraulicsModel: Send + Sync {
    fn solve_steady(&self, power: &[f64], bc: &CoreBoundaryInputs) -> Result<ThField, SolverErr>;
    fn step_implicit(&self, prev: &ThField, power: &[f64], bc: &CoreBoundaryInputs, dt: f64) -> Result<ThField, SolverErr>;
}

pub trait BatemanBuilder: Send + Sync {
    fn assemble_csr(
        &self, zone_id: usize, th: &ThField, zone_densities: &[f64], zone_flux: &[f64],
    ) -> Result<(Vec<u32>, Vec<u32>, Vec<f64>), SolverErr>;
}

pub trait DepletionEngine: Send + Sync {
    fn deplete_zone(&self, bateman: &dyn BatemanBuilder, fluxes: &[FluxSnapshot], dt_s: f64, n_init: &[f64])
        -> Result<Vec<f64>, SolverErr>;
}
```

=== Runtime Self-Shielding & State Interpolation Loop <sec:num-xs-eval>

Inside `BondarenkoXsProvider` (future M4--M6 `CrossSectionProvider::evaluate_macro_xs`), each spatial cell evaluates Bondarenko background cross-sections via Document 1, Eq. (3.5) and Eq. (3.6) using `/metadata/escape_xs` and a fixed-point loop ($3$--$6$ iterations to $abs(Delta sigZero) / abs(sigZero) < 10^(-5)$), interpolating tabulated `f_factors` linearly in $sqrt(T)$ (clamped at grid bounds) and by PCHIP ($C^1$ monotonicity-preserving cubic Hermite) in $ln sigZero$, scaling off-diagonal `scatter_l0` and $P_2$/$P_3$ diagonals by `elastic` while shielding $(sigma_t^infinity - sigma_(s 1,"out")^infinity)$ by `p1_transport` before isotopic summation (Eqs. (3.1)--(3.2)) and applying optional SPH equivalence factors $mu_(m,g)$.
