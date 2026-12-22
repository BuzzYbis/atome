#import "../common/template.typ": *
#import "../common/notation.typ": *

= Nuclear Data Pipeline & Data--Solver API <sec:num-api>

This chapter specifies the two-service architecture as built. *Service A* (OCaml on the OxCaml `5.4.0+ox` toolchain) turns evaluated nuclear data into a versioned, SHA-256-sealed `NuclearDataBundle` (`manifest.json` + `bundle.h5`, schema `2.0.0`). *Service B* (the Rust workspace `service_b/crates/*`) verifies, re-validates and solves on it. The bundle is the only nuclear-data channel between the two services; Service B's other main input is the core-map JSON of the Superphénix lattice (@sec:num-bundle-schema).

== Two-Service Architecture <sec:num-arch-split>

Separating nuclear-data processing from the solver isolates ENDF-6/GENDF parsing, unit checking and covariance processing from the sparse linear algebra (@fig:api-pipeline). Service B re-runs Service A's structural and physical checks when it loads a bundle, with the same tolerances for invariants (i)--(v) of @sec:num-oxcaml, so a bundle that violates them is rejected even if Service A did not write it.

#figure(
  table(
    columns: (1.2fr, 1.25fr, 1.35fr),
    [*Service A: data pipeline (OxCaml)*], [*`NuclearDataBundle` (schema `2.0.0`)*], [*Service B: core solver (Rust)*],
    [
      - Reads NJOY2016 @macfarlane2017 GROUPR (GENDF) and ERRORR tapes of *JEFF-3.3* @plompen2020, raw ENDF-6 @trkov2018 MF1/MT458 and MF8/MT454/457/459 records, and OpenMC statepoints
      - Phantom-typed units, `src`/`dst` group indices, canonical ZAI keys
      - Bondarenko $f$-factors, optional nested group collapse, covariance PSD clip and factor, validation, SHA-256 sealing
      - Emits the NJOY2016 GROUPR/ERRORR decks and the OpenMC Tier 1 XML decks
    ],
    [
      - `manifest.json` ($<= 64$ KiB) + `bundle.h5` (little-endian `f64`, `u32`, `u8`)
      - `sha256_provenance` of the inputs, `bundle_sha256` of `bundle.h5`
      - ZAI $= 10000 Z + 10 A + M$; lumped fission products in $9900000..9909999$
      - $sigma^infinity$, $f(T, sigZero)$ tensors, CSR $P_L$ scattering, prompt and per-family delayed spectra, decay and transmutation branching, fission yields
      - Optional SPH factors, pin form factors (`1.5.0`) and covariances (`2.0.0`)
    ],
    [
      - `atome-io`: hash and file-identity checks, `libhdf5` reads, axis normalization $arrow.r$ immutable `atome-data::NuclearDataBundle`
      - Flat SoA and CSR/BSR buffers (`Vec<f64>`, `Vec<u32>`), `rayon` parallelism, `#[repr(transparent)]` unit newtypes
      - `RZ` / `Hex2D` / `HexZ` meshes; FVM-#SP3/#P1, Trigonal-$Z$ NEM, `odCMFD`; CRAM-14/16; multi-channel and subchannel TH; PCQM / BDF-2
      - `atome-uq` ensembles (@sec:num-uq); optional CUDA backend `atome-cuda`
    ],
  ),
  caption: [Service A $arrow.r$ `NuclearDataBundle` $arrow.r$ Service B, as implemented (Schema `2.0.0`; full multiphysics, Tier 3 cutouts, and `JEFF-3.3` validation).],
) <fig:api-pipeline>

== Service A: OxCaml Nuclear Data Pipeline <sec:num-oxcaml>

Service A encodes physical dimensions as phantom types: a quantity is a `'u qty = private float` built by one constructor per unit, with no public `of_float`, and energy-group indices come in distinct `src` and `dst` types. Adding barns to $"cm"^(-1)$, or passing a destination group where a source group is expected, therefore fails to compile; a compile-fail test checks both cases. The interfaces of the units, the ENDF-6/GENDF/ERRORR parsers, the structured logger, and the parallel map are declared `portable`: the OxCaml mode checker proves that none of their values captures shared mutable state. This is what lets `Par.map_with_main` parse the GENDF and ENDF-6 tapes on parallel domains while the main domain computes the provenance digest; results are placed by index, so the bundle does not depend on scheduling. Across `service_a/lib/`, 190 OxCaml zero-allocation, unboxed and mode-annotated sites (`[@zero_alloc]`, `float#`, `or_null`, `iarray`, `Capsule`, unboxed tuples `#(...)`) eliminate intermediate GC churn (reducing minor-heap allocations by $28 %$--$94 %$ across parsing, validation, multi-region collapse and covariance factoring). Errors follow a three-layer hierarchy (`atome_error`: `immediate` status enums returned in unboxed pairs `#(status * float#)` at Layer 1, `immutable_data` closed variants with inline `float#` mixed blocks at Layer 2, and CLI `App.t` at Layer 3), and diagnostics route through a zero-global, `Capsule`-guarded logger (`atome_log`, `ppx_log`, `[@zero_alloc strict]` level guard). The native `libhdf5` bindings (`hdf5_stubs.c`) are written in strict C23 (`-std=c23` / `-std=c2x`, `-Wall -Wextra -Wpedantic`, fixed-width types, `constexpr`/`nullptr`/`[[noreturn]]`) and release the OCaml runtime lock (`caml_release_runtime_system`) before acquiring the process-wide HDF5 mutex.

```ocaml
(* atome_units.mli and par.mli (excerpts) *)
module Units : sig @@ portable
  type barn and cm_inv and atom_per_b_cm and kelvin and ev and s_inv
  type 'u qty = private float                (* constructors only, no of_float *)
  val barn : float -> barn qty               (* likewise cm_inv, ..., s_inv *)
  val to_float : 'u qty -> float
  val add : 'u qty -> 'u qty -> 'u qty       (* also sub, scale *)
  val mul_density_xs : atom_per_b_cm qty -> barn qty -> cm_inv qty
  val sqrt_kelvin : kelvin qty -> float
end
module Group_idx : sig @@ portable
  type src = private int
  type dst = private int
end
module Nuclide_id : sig @@ portable
  type t = private int              (* 10000 Z + 10 A + M, or LFP 9900000..9909999 *)
  val make : z:int -> a:int -> isomer:int -> (t, string) result
  val to_hdf5_group : t -> string   (* "92_235_0", or "lfp/<zai>" *)
end

val map_with_main : ('a : value mod contended portable) 'b 'c.
  ?domains:int -> ('a -> 'b) @ portable -> 'a iarray -> main:(unit -> 'c)
  -> ('b, exn) result array * 'c
```

=== Commands and the JEFF-3.3 Processing Chain

The executable `atome_service_a` exposes the commands of @tab:service-a-cmds.

#figure(
  table(
    columns: (1.45fr, 2fr),
    [*Command*], [*Function*],
    [`build-from-endf <cfg.json> <dir>`], [Builds a bundle from the GENDF, ERRORR and ENDF-6 files listed in a JSON configuration (regions, escape data, SPH and pin-factor sources; optional coupled 1968G $arrow.r$ 33G collapse)],
    [`collapse-bundle <in_dir> <out_dir> [flags]`], [Reads a fine-group bundle (e.g. raw ECCO-1968 with `chi_matrix`) via `Reader.read_bundle`, runs coupled multi-region slowing-down collapse onto ECCO-33 with default Fritsch--Carlson PCHIP in $ln sigZero$ (`subgroup.ml`), and writes the 33G bundle locally. Flags: `[--branches] [--core-map <json>] [--linear-s0] [--rr-preserve] [--subgroup-mutual <0|2|3>]`],
    [`attach-covariances <base_dir> <cov_dir> <out_dir>`], [Attaches 33G `ERRORR` covariance groups from `<cov_dir>` onto a collapsed 33G bundle `<base_dir>` and seals the output as Schema `2.0.0`],
    [`emit-njoy-deck <za> <mat> <file>`], [NJOY2016 `MODER`--`RECONR`--`BROADR`--`UNRESR`--`GROUPR` deck on the ECCO-33 bounds],
    [`emit-njoy-ecco1968-deck <za> <mat> <file>`], [NJOY2016 `MODER`--`RECONR`--`BROADR`--`PURR`--`GROUPR` deck on the ultra-fine ECCO-1968 grid (`ign=20`, single-nuclide flux calculator `iwt=-4`) for slowing-down condensation],
    [`emit-njoy-errorr-deck <za> <mat> <file> [33,31,35]`], [The ECCO-33 deck followed by one `ERRORR` run per requested covariance file],
    [`inspect-errorr <tape>`], [Summary of one `ERRORR` output tape (groups, reactions, largest relative standard deviation)],
    [`emit-openmc-supercell <dir>`, `emit-openmc-tier1-decks <dir>`], [OpenMC XML inputs: a MOX + B#sub[4]C supercell; the five Tier 1 decks],
    [`sph-from-openmc ...`, `sph-vw-from-openmc ...`, `pin-recon-from-openmc ...`], [Flux-ratio and driver-normalized volume-weighted SPH factors from reference/homogenized statepoints; pin power form factors from statepoint tallies],
    [`emit-synthetic-{2g,ecco33,b10,spx-v15} <dir>`], [Synthetic test bundles (analytic 2-group, ECCO-33 smoke, B-10 absorber, 33-group Superphénix schema `1.5.0`)],
  ),
  caption: [Service A commands (`service_a/lib/atome_bundle/cli.ml`).],
) <tab:service-a-cmds>

`scripts/colab_jeff33_pipeline.sh` chains these commands for the full 22-nuclide Superphénix core, steel and B#sub[4]C inventory (8 actinides $attach("U", tl: 235)$, $attach("U", tl: 238)$, $attach("Pu", tl: 238..242)$, $attach("Am", tl: 241)$; $attach("O", tl: 16)$, $attach("Na", tl: 23)$; 9 316Ti steel isotopes $attach("Fe", tl: "54,56,57")$, $attach("Cr", tl: "52,53")$, $attach("Ni", tl: "58,60")$, $attach("Mn", tl: 55)$, $attach("Mo", tl: 95)$; and $attach("B", tl: "10,11")$, $attach("C", tl: "nat")$):

1. *Data.* The JEFF-3.3 incident-neutron archive is downloaded from the OECD/NEA data repository and checked against its MD5 digest; the 22 tapes are extracted.
2. *GROUPR (ECCO-1968 & ECCO-33).* Each tape goes through `RECONR`, `BROADR` at seven temperatures ($293.6$ to $2500 thin "K"$), `PURR` unresolved-resonance probability tables at eight background cross sections ($10^(10)$ to $1 thin "b"$) and `GROUPR` with Legendre order 3, all MF3/MF6 reactions, MT259 ($1 slash v$), MT452/455/456 ($macron(nu)$), MF5/MT455 (delayed spectra) and MF6/MT18 (incident-energy `chi_matrix`). Under `--fine-1968` (or `--raw-1968`), NJOY emits ultra-fine ECCO-1968 (`ign=20`, single-nuclide flux calculator `iwt=-4`) GENDF tapes alongside the explicit-bound ECCO-33 (`ign=1`) tapes.
3. *ERRORR* (`--with-covariances`). Relative covariances (`irelco=1`) on the explicit ECCO-33 bounds, at the first GROUPR temperature: `mfcov=33` (cross sections, tape 31), `31` ($macron(nu)$, tape 32) and `35` (prompt fission spectrum, tape 33), requested per nuclide only where the ENDF evaluation carries those sections (20 of the 22 nuclides; $attach("Pu", tl: 242)$ and $attach("Am", tl: 241)$ have no MF31/33/35 in JEFF-3.3).
4. *OpenMC.* OpenMC 0.15 with the official JEFF-3.3 HDF5 library runs the Tier 1 decks (271-pin MOX, 91-pin radial blanket, 31-pin SCP absorber, transversal column, and heterogeneous + homogenized SCP + DIMEP color sets) to generate `pin_recon_*.json` and driver-normalized volume-weighted SPH factors (`sph-vw-from-openmc --norm-region ic_mox`).
5. *Coupled multi-region 1968G $arrow.r$ 33G collapse & bundle sealing.* From the same deck-keyed NJOY/OpenMC cache, Service A produces: (a) the lossless raw uncollapsed 1968G bundle (`JEFF-3.3-ECCO1968-SPX-V15`, with `chi_matrix`), enabling rapid local re-collapse via `collapse-bundle`; (b) the coupled 24-region branched 1968G $arrow.r$ 33G bundle (10 nominal regions plus 14 `@void` / `@600k` / `@1500k` / `@2500k` state branches) using per-region Bondarenko self-shielding with default Fritsch--Carlson PCHIP in $ln sigZero$ (`subgroup.ml`), `chi_matrix` fission sources, the whole-core 18-layer `Core_spectrum` solver (`--core-map`) with non-cancelling 3D face-resolved RMS channel current weighting, and `current-s1` transport condensation, storing per-region nuclides under `/region_nuclides/{reg}/{Z}_{A}_{M}`; and (c) the Schema `2.0.0` covariance-bearing 33G bundle produced by `attach-covariances`.

GENDF ingestion keeps $sigma^infinity$ at the lowest temperature and the largest $sigZero$ of the tape, so $f(T > T_0, infinity) != 1$ carries the infinite-dilution Doppler change. `capture` is MT102 alone, and absorption is MT101 + MT18 (or MT102 + MT103 + MT107 + MT18 without MT101). Service A ingests NJOY GENDF tapes directly; ENDF/B-VIII.1 @nobre2026_endf81 cross-checks and direct OpenMC HDF5 / JEFF-4.0 @jeff40_2025 ingestion remain scheduled for post-v1 milestones.

=== Whole-Core Fine-Group Spectrum & Face-Resolved Channel Current <sec:num-core-spectrum>

When a core-map JSON is supplied (`collapse-bundle --core-map`), `Collapse_spectrum.solve_core_map_spectra` replaces the 11-region point coupling network with a fine-group hexagonal-$Z$ multigroup diffusion solve on the actual core loading (`Core_spectrum.solve`). `Core_spectrum.spx_layout` defaults to the canonical 18-layer Superphénix axial grid (`n_plenum = 2` layers at `10 cm`, `n_blanket = 3` at `10 cm`, `n_active = 8` at `12.5 cm`, totaling `200 cm`, matching Service B's axial discretization and resolving steep core--blanket interface gradients); invalid counts return `Invalid_n_active`, `Invalid_n_blanket`, or `Invalid_n_plenum`. Each solve warm-starts optionally from `init_phi`, runs a 12-group broad-start prolongation to converge $keff$ and the global spatial tilt in $< 1 thin "s"$, and executes downward Gauss--Seidel / Jacobi-PCG fine-group outer iterations.

During the zero-alloc streaming current pass (`[@zero_alloc]`, $O(N)$ peak memory), extended regions (`ic_mox`, `oc_mox`, `rad_blanket`, `ax_blanket`, `steel_refl`, `na_plenum`) retain the direction-projected vector current `region_current`. Single-assembly channels (`scp_foll`, `dimep_dil`, `scp_abs`, `sac_abs`, `neutron_guide`), however, suffer opposing-face radial vector cancellation at cell center when surrounded symmetrically by fuel (e.g. an isolated follower or diluent hex) and sign reversals in epithermal/resonance counter-flow groups, which would otherwise trigger homogeneous 0D `B1` fallback weights. For these channels, `Core_spectrum` computes the non-cancelling 3D face-resolved RMS current density (`region_current_face`, via `accum_region_face_current_pass2`), reusing `st.coef` inside Pass 2 with zero extra coupling builds:
$ J_("face",i)(g) = sqrt(1 / 3 sum_(d=0)^5 J_(i,d)(g)^2 + 1 / 2 (J_(i,6)(g)^2 + J_(i,7)(g)^2)), quad J_(i,d)(g) = (C_(i,d)(g) (phi_i(g) - phi_(j_d)(g))) / A_(i,d), $ <eq:face-rms-current>
where $d in {0, dots, 5}$ indexes the six lateral faces and $d in {6, 7}$ the lower and upper axial faces. @eq:face-rms-current satisfies three properties:
1. *$O(2)$-invariant vector recovery:* because $sum_(k=0)^2 cos^2(alpha + k pi slash 3) = 3 slash 2$, $J_("face",i)(g)$ equals $norm(Jvec_i(g))_2$ identically for any uniform gradient at any azimuthal orientation;
2. *No symmetric-channel cancellation:* for symmetric 6-face radial in- or out-streaming of magnitude $abs(J_"in")$, the radial component gives $J_("rad,rms") = sqrt(2) abs(J_"in") > 0$ rather than zero;
3. *Positive counter-flow weighting:* $J_("face",i)(g) > 0$ across every active slowing-down and counter-flow group (reducing `counterflow_groups` to `0` across `scp_abs`, `scp_foll`, `sac_abs`, and `dimep_dil` on the 919-assembly `C1D` core map, eliminating homogeneous `B1` counter-flow fallbacks), while leaving `region_current`, `region_current_axial`, and `region_current_radial` unchanged for backward compatibility and exact bare-slab / rotation invariants.

=== Covariance Processing (Schema `2.0.0`)

For every bundle nuclide with `ERRORR` data, Service A assembles, clips and factors one relative covariance matrix (@alg:cov-psd).

#algorithm-box([Service A covariance assembly, PSD clip and factor (per nuclide)])[
  + Keep the reactions whose diagonal block is on a tape, in the order MT 2, 4, 16, 18, 102, then $macron(nu)$ (MT452, else MT456), then $chi_p$ (code 1018, from MF35/MT18); report every other block as dropped.
  + Assemble $C in RR^(N times N)$, $N = R G$, index $r G + g$ ($g = 0$ the highest-energy group), from the diagonal blocks and the cross blocks between kept reactions (a block with $"MT"_1 > "MT"$ also fills its mirror).
  + $C <- (C + C^T) slash 2$ (NJOY omits all-zero rows, so the raw matrix can be asymmetric); *fail* if some $C_(k k) < -10^(-9) max_j abs(C_(j j))$.
  + Cyclic Jacobi eigendecomposition $C = V Lambda V^T$, stopped when the off-diagonal Frobenius norm falls below $10^(-15) norm(C)_F$ (at most 100 sweeps).
  + *if* some $lambda_k < -N epsilon max_j abs(lambda_j)$ or some $C_(k k) < 0$ *then* $C_"clip" <- V max(Lambda, 0) V^T$ *else* $C_"clip" <- C$; store $delta = norm(C - C_"clip")_F slash norm(C)_F$ as `clip_frobenius_rel`.
  + $L <-$ semi-definite Cholesky of $C_"clip"$ (a pivot below $10^(-12) max_k C_(k k)$ gives a zero column).
  + *if* $max abs(L L^T - C_"clip") > 10^(-12) max_k C_(k k)$ *then* $L <- R^T$ from a Householder QR of $(V max(Lambda, 0)^(1 slash 2))^T$, kept when its error is smaller.
  + *fail* if $max abs(L L^T - C_"clip") > 10^(-10) max_k (C_"clip")_(k k)$; otherwise write `rel_cov` $= C_"clip"$ and `factor` $= L$.
]  <alg:cov-psd>

The QR fallback matters on the rank-deficient clipped matrices: on NJOY's $attach("U", tl: 238)$ test tapes the semi-definite Cholesky reproduces variances near $10^(-3)$ only to $2.2 times 10^(-5)$, the QR factor to $5 times 10^(-16)$. Service B samples these matrices in the M8c ensembles (@sec:num-uq).

=== Validation and Sealing

`Validate.validate_bundle` runs before any byte is written and enforces:
(i) strictly decreasing, positive energy bounds $E_0 > E_1 > dots > E_G > 0$;
(ii) for fissile nuclides, $abs(sum_g chiPg(g) - 1) <= 10^(-10)$ and $abs(sum_g chiDg(i, g) - 1) <= 10^(-10)$ for every family $i$;
(iii) finite non-negative $sigma^infinity$, $chi$ and $nu$, and finite, strictly positive $f$-factors;
(iv) decay mode ids in $0..7$, branching ratios in $[0, 1]$ summing to $1$ within $10^(-10)$ for every unstable nuclide with branching data, valid target ZAIs, isomeric ratios in $[0, 1]$;
(v) the GROUPR closure of the within-group $P_0$ term (@eq:groupr-closure) within $10^(-9) max(1, abs(sigma_(t,g)))$.
It also checks array shapes, unique path-safe region ids, strictly monotonic temperature and $sigZero$ grids, $abs(sum_j alpha_(H,j) - 1) <= 10^(-5)$ for the ANS-5.1 decay-heat groups, positive SPH factors on known regions, pin form factors with mean $1$ within $10^(-9)$, and the covariances (one per bundle nuclide at most, $G$ groups, distinct reaction codes, symmetric within $10^(-12)$ of the largest entry, non-negative variances, lower-triangular factor).

Sealing then records two digests. `sha256_provenance` hashes the configuration and every input file, each preceded by its role and base name and sorted, so the digest does not depend on the directory layout. `bundle_sha256` hashes the bytes of `bundle.h5`, which `libhdf5` writes with object time tracking disabled so that identical inputs give byte-identical files. Both files are written to a staging directory and renamed into place, and a manifest above 64 KiB is refused. The writer stamps the lowest schema version that holds the content.

*Implementation:* `service_a/lib/atome_bundle/` (`pipeline.ml`, `collapse.ml`, `collapse_escape.ml`, `collapse_shielding.ml`, `collapse_spectrum.ml`, `collapse_condense.ml`, `collapse_freeze.ml`, `core_spectrum.ml`, `subgroup.ml`, `covariance.ml`, `validate.ml`, `writer.ml`, `external_decks.ml`, `sph.ml`) and `service_a/lib/atome_endf/` (`gendf.ml`, `errorr.ml`, `mf1_mt458.ml`, `mf8_*.ml`).

== Interface Contract (`NuclearDataBundle` Schema `2.0.0`) <sec:num-bundle-schema>

A bundle is a directory holding a JSON manifest and an HDF5 archive of uncompressed little-endian datasets (`f64`, `u32`, `u8`), in cm, b, eV, K and s. Groups are indexed from $0$ (highest energy). Each physical nuclide has the single `u32` key $"ZAI" = 10000 Z + 10 A + M$ ($M in 0..9$), stored under `/nuclides/{Z}_{A}_{M}`; lumped pseudo-fission products use the reserved block $9900000..9909999$ under `/nuclides/lfp/{zai}`. @tab:schema-history gives the version history.

#figure(
  table(
    columns: (0.55fr, 2.2fr, 1.25fr),
    [*Version*], [*Content added*], [*Written when*],
    [`1.0.0` (M1)], [`/metadata`, `/nuclides`, optional `/macro_tables/{region_id}/sph_factors`], [no pin factors, no covariances],
    [`1.5.0` (M7a)], [`/pin_recon/{region_id}/form_factors`], [pin factors, no covariances],
    [`2.0.0` (M8c)], [`/uq/covariances/{Z}_{A}_{M}/`, manifest key `uq_covariance_zais`], [covariances present],
  ),
  caption: [Schema versions. Service B accepts all three; it rejects `uq_covariance_zais` under any version but `2.0.0` and reads `/pin_recon` whenever it is present.],
) <tab:schema-history>

The manifest of the JEFF-3.3 bundle that the pipeline configures reads as follows (digests and tool versions elided; the 33 ECCO-33 bounds shortened):

```json
{
  "schema_version": "2.0.0",
  "library_id": "JEFF-3.3-ECCO1968-SPX-V15+LOCAL33-PCHIP+CM-superphenix_919+COV",
  "sha256_provenance": "<64 hex digits>",
  "bundle_sha256": "<64 hex digits>",
  "njoy_version": "NJOY2016.80", "openmc_version": "OpenMC-0.15+",
  "hdf5_version": "<runtime libhdf5>",
  "energy_bounds_ev": [1.964e7, 1.0e7, 6.0653e6, "...", 0.54, 0.1, 1.0e-5],
  "num_groups": 33,
  "delayed_group_count": 8,
  "delayed_lambda_s_inv": [0.0124667, 0.0282917, 0.0425244, 0.133042, 0.2924672, 0.6664877, 1.634781, 3.5546],
  "legendre_order_max": 3,
  "allow_upscatter": false,
  "temperature_grid_k": [293.6, 600.0, 900.0, 1200.0, 1500.0, 1800.0, 2500.0],
  "sigma0_grid_b": [1.0e10, 1.0e4, 1.0e3, 3.0e2, 1.0e2, 3.0e1, 1.0e1, 1.0],
  "region_ids": ["ic_mox", "oc_mox", "rad_blanket", "ax_blanket", "scp_abs",
                 "scp_foll", "sac_abs", "dimep_dil", "steel_refl", "na_plenum",
                 "ic_mox@void", "oc_mox@void", "ic_mox@600k", "oc_mox@600k",
                 "rad_blanket@600k", "ax_blanket@600k", "ic_mox@1500k", "oc_mox@1500k",
                 "rad_blanket@1500k", "ax_blanket@1500k", "ic_mox@2500k", "oc_mox@2500k",
                 "rad_blanket@2500k", "ax_blanket@2500k"],
  "rx_names": ["total", "absorption", "capture", "fission", "n2n", "np", "nalpha",
               "nu_fission", "dest", "n3n", "inelastic"],
  "rx_ss_names": ["total", "capture", "fission", "elastic", "p1_transport"],
  "nuclide_zais": [922350, 922380, 942380, 942390, 942400, 942410, 942420, 952410,
                   80160, 110230, 260540, 260560, 260570, 240520, 240530, 280580,
                   280600, 250550, 420950, 50100, 50110, 60000],
  "uq_covariance_zais": [50100, 50110, 60000, 80160, 110230, 240520, 240530, 250550,
                         260540, 260560, 260570, 280580, 280600, 420950, 922350,
                         922380, 942380, 942390, 942400, 942410]
}
```

#contract-box([HDF5 dataset layout of `bundle.h5`])[
  Scalars are one-element datasets; groups of an absent feature are omitted.
  - `/metadata/inv_velocity_s_per_cm`: `f64[N_reg, G]` (GENDF MT259, converted from s/m; region-spectrum-weighted when the configuration gives region spectra);
  - `/metadata/escape_xs`: `bell_factor`, `mean_chord_cm: f64[N_reg]`, `dancoff: f64[N_reg, G]`, `sigma_e_cm_inv: f64[N_reg, G]`, the Wigner--Bell--Dancoff escape term $Sigma_e = a (1 - C) slash (macron(ell) (1 + (a - 1) C))$ of Document 1, Eq. (3.6), computed once by Service A;
  - `/metadata/decay_heat_ans51`: `alpha_h: f64[J]`, `lambda_h_s_inv: f64[J]` ($J = 23$; by default the ANS-5.1 $attach("U", tl: 235)$ constants, normalized to $sum_j alpha_(H,j) = 1$);
  - `/nuclides/{Z}_{A}_{M}/scalars/`: `zai: u32`, `atomic_mass_amu`, `decay_lambda_s_inv`, `lambda_sf_s_inv`, `kappa_prompt_ev`, `kappa_decay_ev`, `kappa_capture_ev` (`f64`; Document 1, Eqs. (2.14)--(2.15) and (3.2)). Service B converts the $kappa$ values to J with $1.602176634 times 10^(-19) thin "J/eV"$; `kappa_capture` is stored and validated but not yet used in any power balance;
  - `/nuclides/{Z}_{A}_{M}/decay_branching/`: `mode_id: u8[K_d]` (`0` $beta^-$, `1` EC/$beta^+$, `2` $alpha$, `3` IT, `4` $beta^- n$, `5` SF, `6` n, `7` p), `target_zais: u32[K_d]`, `branching_ratios: f64[K_d]`;
  - `/nuclides/{Z}_{A}_{M}/transmutation_branching/`: `rx_id: u8[K_t]` (`0` $(n,gamma)$, `1` $(n,2n)$, `2` $(n,p)$, `3` $(n,alpha)$, `4` $(n,n')$, `5` $(n,3n)$), `target_zais: u32[K_t]`, `isomeric_ratios: f64[K_t, G]` (e.g. $attach("Am", tl: 241)(n,gamma)$ to $attach("Am", tl: 242)$ and $attach("Am", tl: "242m")$);
  - `/nuclides/{Z}_{A}_{M}/fission_yields/`: `incident_energies_ev: f64[N_E]`, `product_zais: u32[K_y]`, `indep_yields`, `cum_yields: f64[N_E, K_y]`, `sf_product_zais: u32[K_sf]`, `sf_yields: f64[K_sf]`. Depletion splits each group's fission rate between the two tabulated energies that bracket the group's geometric mid-energy, linearly in $ln E$;
  - `/nuclides/{Z}_{A}_{M}/sigma_inf`: `f64[N_rx, G]` in barn, ordered by `rx_names`;
  - `/nuclides/{Z}_{A}_{M}/f_factors`: `f64[N_rx_ss, N_T, N_s0, G]`, ordered by `rx_ss_names`, with the $sigZero$ axis in manifest order. `p1_transport` shields $sigma_t^infinity - sigma_(s 1,"out")^infinity$; `elastic` shields the off-diagonal $P_0$ terms and the $P_2$ / $P_3$ within-group terms;
  - `/nuclides/{Z}_{A}_{M}/scatter_l{0..L}` ($L$ = `legendre_order_max`): CSR with *row = destination group* and *column = source group* (`indptr: u32[G+1]`, `indices: u32[nnz]`, `values: f64[nnz]`, barn), in the GROUPR neutron-production convention: $2 times$MT16 and $3 times$MT17 emissions are folded into `scatter_l0`, and $sigma_a$ excludes $(n,2n)$ / $(n,3n)$. The within-group term closes each source-group column:
    $ sigma_(s 0, g -> g) = sigma_(t,g) - sigma_(a,g) + sigma_((n,2n),g) + 2 sigma_((n,3n),g) - sum_(g' != g) sigma_(s 0, g -> g') >= 0 ; $ <eq:groupr-closure>
  - `/nuclides/{Z}_{A}_{M}/fission_spectra/`: `chi_prompt: f64[G]`, `chi_delayed: f64[I, G]`, `nu_prompt: f64[G]`, `nu_delayed: f64[I, G]` (per-family yields for $beta_i$ and $Fmat_(d,i)$), and optional `chi_matrix/{indptr, indices, values}` (CSR incident-energy prompt fission spectrum, row = destination group, col = source group, round-tripped by `Writer` and `Reader` so written fine-group bundles reproduce the in-memory pipeline collapse);
  - `/region_nuclides/{region_id}/{Z}_{A}_{M}/` (optional): per-region collapsed microscopic nuclide datasets produced by the coupled multi-region 1968G $arrow.r$ 33G slowing-down collapse, sharing the exact dataset schema of `/nuclides/{Z}_{A}_{M}/` and read preferentially by `BondarenkoXsProvider` for each region;
  - `/macro_tables/{region_id}/sph_factors`: `f64[G]`, the factors $mu_(m,g)$ of Document 1, Eq. (3.8). The multi-state pre-homogenized tables that schema `1.0.0` reserved under `/macro_tables` were never implemented, and no milestone schedules them;
  - `/pin_recon/{region_id}/form_factors` (`1.5.0`): `f64[N_pin]`, positive with mean $1$ (271 for the MOX regions, 91 for the radial blanket);
  - `/uq/covariances/{Z}_{A}_{M}/` (`2.0.0`): `zai: u32`, `reactions: u32[R]` (ENDF MT codes, 1018 = prompt fission spectrum), `rel_cov: f64[N, N]` and `factor: f64[N, N]` with $N = R G$ (@alg:cov-psd), `clip_frobenius_rel: f64`.
]

*Reader contract.* `atome_io::load_bundle` reads at most 64 KiB of manifest and normalizes it: schema `1.0.0`, `1.5.0` or `2.0.0`; `legendre_order_max` $<= 16$; positive temperatures; at least two strictly monotonic positive $sigZero$ values, a descending axis being reversed together with the `f_factors` axis; non-empty, path-safe region ids. It then streams the SHA-256 of `bundle.h5` and refuses a mismatch with `bundle_sha256` (`IntegrityError`). It opens the file with `libhdf5` and compares the device, inode and size of the opened handle with those of the hashed file, so the file cannot be swapped between hashing and reading. Every dataset is read with its expected shape and at most $64 times 2^20$ elements, and every `libhdf5` call runs under one process-wide mutex. `NuclearDataBundle::try_new_with_pin_recon` then re-runs invariants (i)--(v), and `with_covariances` checks each covariance (a bundle nuclide, once; $G$ groups; finite entries; symmetry within $10^(-9)$ of the largest entry; non-negative variances). The result is immutable: its fields are private, and its $sqrt(T)$ and $ln sigZero$ axes carry order-preserving `u64` keys for the proved bracket search (C2). Service B reads `factor` but does not use it: the M8c driver re-factors `rel_cov` itself (@sec:num-uq).

*Core map.* `data/core_maps/superphenix_919.json` (and its `nominal` and `c1d` variants) list the 919 assemblies with their axial coordinates $(q, r)$, ring, zone, `region_id`, orifice zone, control bank and pin count, together with the cold pitch ($17.9 thin "cm"$) and a 120° sector flag. `CoreMap::validate` checks the C17 lattice count, the ring of every assembly, the uniqueness of the coordinates and each assembly's pin count against its zone; the full map holds 117,493 fuel and blanket pins.

*Implementation:* `service_b/crates/atome-io/src/lib.rs` (`load_bundle`, `load_core_map`), `hdf5.rs` (FFI to the C shim `c/hdf5_shim.c`, the only `unsafe` code outside `atome-cuda`), `atome-data/src/lib.rs` (`NuclearDataBundle::validate`, `NuclideCovariance::validate`).

== Service B: Rust Core Solver Architecture <sec:num-rust>

Service B is the Cargo workspace `service_b/crates/*` (edition 2024, toolchain `nightly-2026-08-03`); @tab:crates lists its crates. The physics crates (`atome-kernel`, `atome-data`, `atome-mesh`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-uq`) perform no I/O and do not print: inputs are read by `atome-io`, outputs written by `atome-viz` and `atome-cli`. Each crate exposes a dedicated `src/error.rs` using `thiserror` v2 (keeping `atome-kernel` zero-dependency), mapped into unified `CliError` exit codes; `atome-cli/src/logging.rs` configures structured diagnostics via `tracing` / `tracing-subscriber` (`ATOME_LOG`, mirroring Service A's `ppx_log`). `unsafe` code is confined to the `libhdf5` shim of `atome-io` and to `atome-cuda`. Every profile, release included, keeps integer overflow checks, and Clippy runs with the `all`, `pedantic` and `cargo` groups plus restriction lints such as `unwrap_used` and `as_conversions`, all as errors. The external dependencies are `rayon`, `serde`/`serde_json`, `sha2`, `thiserror`, `tracing`/`tracing-subscriber`, `plotters`/`png` and `creusot-std`, plus `cudarc` behind the `cuda` feature; every sparse and dense linear-algebra routine is written in the workspace.

#figure(
  table(
    columns: (0.95fr, 2.6fr),
    [*Crate*], [*Role (main modules or types)*],
    [`atome-kernel`], [Pure zero-dependency kernels proved with Creusot or bounded with Kani (C1--C47, 330 proof files, @sec:num-creusot), exact-rational closure constants, unit newtypes and `SolverErr`],
    [`atome-data`], [Zero-IO domain types: `NuclearDataBundle`, `Manifest`, `MacroXsField`, `ThField`, `EigenTol`, CSR/BSR matrices with `i32` exports, `GpuBufferLayout`, `CoreMap` and pin reconstruction],
    [`atome-io`], [Bundle and core-map loading, `libhdf5` shim, scorecard JSON, SHA-256-sealed CPU-oracle fixtures (`oracle.rs`)],
    [`atome-mesh`], [`GeometryEngine` for `RzMesh`, `Hex2dMesh`, `HexZMesh` (`Hex1` / `Tri(k)` subdivisions; there is no Cartesian mesh), thermal expansion],
    [`atome-neutronics`], [FVM #SP3/#P1 assembly (`sp3`), Krylov solvers, Wielandt and Krylov--Schur eigensolvers with the discrete adjoint (`eigen`, `wielandt_iter`), `odCMFD` (`cmfd`, CPU and device-resident drivers), Trigonal-$Z$ NEM (`nem`), 3D extruded `DGFEM-P1` discrete ordinates $S_N$ $P_0$--$P_3$ (`sn`), Bondarenko cross sections (`xs`), PCQM / BDF transients (`transient`)],
    [`atome-depletion`], [Bateman assembly from the bundle, CRAM-14/16 (IPF/PFD) with sparse LU, CE/LI and LE/QI coupling, breeding metrics],
    [`atome-th`], [Sodium EOS, MOX and cladding properties, radial pin TDMA, multi-channel and subchannel TH, Anderson--Picard coupling and feedback],
    [`atome-uq`], [BEPU ensemble engine: seeded sampling, covariance factors, one-sided and two-sided Wilks and Spearman statistics, Brent searches (@sec:num-uq)],
    [`atome-viz`], [SVG/PNG charts and heat maps, VTU/PVD export, CSV telemetry],
    [`atome-cli`], [Domain-aligned command-line drivers (`verify/`, `demos/`, `benchmarks/`, `bepu/`, `validation/`, `gpu/`, `profiling/`), `error.rs` / `logging.rs`, compute backend and precision tiers],
    [`atome-cuda`], [CUDA backend, outside the workspace, built with `--no-default-features --features cuda` (@sec:num-backends)],
  ),
  caption: [Service B crates.],
) <tab:crates>

The solver contracts are the traits below; `atome-kernel::units` supplies the `#[repr(transparent)]` newtypes `CmInv`, `Kelvin`, `Pascal`, `JPerKg`, `KgPerS`, `JPerMolK` and `JPerKgK` (`new` / `get`).

```rust
pub enum SolverErr { NonConverged(String), InvalidInput(String), BoilingAlarm(Kelvin),
                     MeltAlarm(Kelvin), MinStepExceeded(f64), IntegrityError(String) }
pub enum TransportMode { TransportSp3, DiffusionP1 }
pub enum BoundaryCond { Albedo(Vec<f64>), DirichletZero, MmsFlux(Vec<f64>) }
pub enum FaceKind { Interior { neighbor: usize, d_neighbor_cm: f64 }, Boundary(BoundaryCond) }
pub struct FaceDescriptor { pub owner: usize, pub kind: FaceKind, pub area_cm2: f64,
                            pub d_owner_cm: f64, pub center_cm: [f64; 3] }
pub struct EigenTol { pub k_tol: f64, pub flux_tol: f64, pub fiss_tol: f64, pub inner_floor: f64 }
pub struct StepStats { pub dt_used: f64, pub dt_next: f64, pub shape_err: f64,
                       pub picard_iters: usize, pub rejections: usize, pub krylov_iters: usize }

pub trait GeometryEngine: Send + Sync {                    // RzMesh, Hex2dMesh, HexZMesh
    fn num_cells(&self) -> usize;
    fn cell_volumes(&self) -> &[f64];
    fn cell_centroids(&self) -> &[[f64; 3]];
    fn cell_regions(&self) -> &[usize];                     // indices into region_ids
    fn faces(&self) -> &[FaceDescriptor];
    fn faces_mut(&mut self) -> &mut [FaceDescriptor];
    fn axial_buckling_sq(&self) -> Option<f64>;             // Hex2D only
    /// Idempotent: relative to the immutable cold geometry.
    fn apply_expansion(&mut self, eps_r: f64, eps_z: &[f64]) -> Result<(), SolverErr>;
    fn export_vtk_geometry(&self) -> VtkGeometryData;
    fn validate_topology(&self) -> Result<(), SolverErr> { /* C4 graph checks */ }
}
pub trait CrossSectionProvider: Send + Sync {
    fn evaluate_macro_xs(&self, mesh: &dyn GeometryEngine, th: &ThField, n_dens: &[f64],
                         z_cr_eff: &[f64]) -> Result<MacroXsField, SolverErr>;
    fn evaluate_macro_xs_with_strains(&self, mesh: &dyn GeometryEngine, th: &ThField,
        n_dens: &[f64], z_cr_eff: &[f64], eps_r: f64, eps_z: f64) -> Result<MacroXsField, SolverErr>;
}
pub trait NeutronicsOperator: Send + Sync {   // FvmNeutronicsSolver, CudaNeutronicsOperator
    fn mode(&self) -> TransportMode;
    fn assemble_system(&self, mesh: &dyn GeometryEngine, xs: &MacroXsField)
        -> Result<MultiGroupOperator, SolverErr>;
    fn solve_eigenvalue(&self, op: &MultiGroupOperator, tol: &EigenTol)
        -> Result<EigenSolution, SolverErr>;
    fn solve_adjoint(&self, op: &MultiGroupOperator, keff_fwd: Option<f64>, tol: &EigenTol)
        -> Result<EigenSolution, SolverErr>;  // fails if |k_adj - k_fwd| > min(10 k_tol, 1e-7)
}
pub trait TransientSolver: Send + Sync {      // FvmTransientSolver
    fn step_pcqm(&self, neut: &dyn NeutronicsOperator, mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider, th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs, state: &mut TransientState, dt_shape: f64)
        -> Result<StepStats, SolverErr>;
    fn step_direct_bdf(&self, neut: &dyn NeutronicsOperator, mesh: &mut dyn GeometryEngine,
        xs: &dyn CrossSectionProvider, th: &dyn ThermalHydraulicsModel,
        bc: &CoreBoundaryInputs, state: &mut TransientState, dt: f64, order: u8)
        -> Result<StepStats, SolverErr>;
}
/// MultiChannelThModel, SubchannelThModel, CudaSubchannelTh. Pure: `prev` is never
/// modified, so a rejected PCQM step restarts from it.
pub trait ThermalHydraulicsModel: Send + Sync {
    fn solve_steady(&self, power: &[f64], bc: &CoreBoundaryInputs)
        -> Result<ThField, SolverErr>;
    fn step_implicit(&self, prev: &ThField, power: &[f64], bc: &CoreBoundaryInputs, dt: f64)
        -> Result<ThField, SolverErr>;
}
pub trait CoolantEos: Send + Sync {           // SodiumFinkLeibowitz
    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, SolverErr>;
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, SolverErr>;
    // density, thermal_conductivity and viscosity share this signature
    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, SolverErr>;
    fn saturation_temp(&self, p: Pascal) -> Result<Kelvin, SolverErr>;
}
pub trait BatemanBuilder: Send + Sync {       // BundleBatemanBuilder
    fn assemble_csr(&self, zone_id: usize, th: &ThField, zone_densities: &[f64],
                    zone_flux: &[f64]) -> Result<(Vec<u32>, Vec<u32>, Vec<f64>), SolverErr>;
}
pub trait DepletionEngine: Send + Sync {      // CramDepletionEngine, CudaDepletionEngine
    fn deplete_zone(&self, bateman: &dyn BatemanBuilder, fluxes: &[FluxSnapshot], dt_s: f64,
                    n_init: &[f64]) -> Result<Vec<f64>, SolverErr>;
}
```

The steady-state drivers call `BondarenkoXsProvider` directly (@sec:num-xs-eval); outside the tests, the only `CrossSectionProvider` implementation is the transient drivers' adapter `TransientXsProv` in `atome-cli`. The CMFD and nodal solvers are exposed as functions and structs (`solve_eigenvalue_cmfd`, `TrigonalNemSolver`) rather than through `NeutronicsOperator`.

=== Compute Backends and Precision Tiers <sec:num-backends>

`atome-cli` dispatches through `ComputeBackend`: `Cpu` (multi-threaded Rust, `rayon`) or, in builds with `--no-default-features --features cuda`, `Cuda`, which holds the CUDA runtime, the compiled kernel library and an #SP3 session cache, and records per-stage telemetry in `run_meta.csv`. On CUDA builds the `odCMFD` eigensolves run on the device; the Wielandt and fixed-source #SP3 solves do so from 65,536 unknowns (smaller ones keep the CPU `IC(0)` solvers), device coarse solves start at 2,048 coarse nodes, and NEM's cell-level 1G CMFD offload at 32,768 cells. `ATOME_GPU_RESIDENT=0`, `ATOME_GPU_COARSE=0`, `ATOME_GPU_WIELANDT=0` and `ATOME_GPU_RZ=0` select the CPU paths for A/B runs. The crate `atome-cuda` (`cudarc` 0.19.10, loading the CUDA driver and NVRTC at run time) is organized as follows:
- `context` (device, compute capability, ECC state) and `nvrtc_cache` (PTX cached on disk under the SHA-256 of architecture, options and source; compiled for the device's `compute_{major}{minor}`, `compute_120` on Blackwell);
- `kernels`: five embedded CUDA C++20 sources (`std::uint32_t` / `std::int32_t` fixed-width types, `.clang-format` and `check_cuda_style.sh` structural style), `sp3_bsr_kernels`, `cmfd_resident` (compiled with `--fmad=false` so that the host mirror of the coarse solve agrees bit for bit), `cram16_batched`, `subchannel_th`, and `atg_int8_kernels`, with zero external `cuSPARSE` or `cuBLAS` calls. `launch` (`CheckedLaunch`) checks argument kinds, slice extents, counts and block-size rules against a signature table that a unit test keeps equal to the `.cu` sources (`C30`/`C36`); all `111/111` CUDA kernel launch sites in `atome-cuda` (`80` registered `KernelSig` entries) route through `CheckedLaunch` (zero raw `launch_builder` calls outside `launch.rs`);
- `operators`: `CudaNeutronicsOperator`, `CudaDepletionEngine` and `CudaSubchannelTh` implement the traits above;
- `sp3_gpu`: #SP3 BSR and `CompactSp3` (`C18`) PCG with an `f32` diagonal-block preconditioner, the device-resident `odCMFD` loop (`d_x_all` work-buffer aliasing, `phi_w` removed) and its lane-batched variant, the multi-block/persistent device coarse eigensolve and the device Wielandt reference; `cram_gpu`: CRAM-16 in chunks of at most 2,048 zones and 300 MiB; `subchannel_gpu`: Tier 2b TH;
- `oracle_verify` (the CPU-oracle parity suites, @sec:num-gpu-parity), `gpu_tests`, `telemetry`, `gpu_bench`, and `tests/kernel_emulation.rs`, which runs `19` C++20 emulation tests compiling the kernel sources on any host.
`gpu-kernels-bench` and `profile-gpu` both accept `--bundle <dir>` for real 33-group cross-section profiling (capping `Tri(>= 2)` at `n_groups >= 16` to `Tri(1)` $times$ 40 layers so all 33 BSR groups remain resident inside `6 GiB`, clearing `sp3_cache` between forward and adjoint solves). `gpu-kernels-bench` fails when its peak VRAM exceeds the 6 GiB single-core budget (`DEFAULT_GPU_VRAM_CAP_BYTES`).

The precision tiers `fast`, `standard`, `fine`, `ultra` and `extreme` (`precision.rs`) set the meshes, solver tolerances and problem sizes of every driver on both backends. The M8c drivers solve replica states through the `PointProblem` trait (shared mesh, `assemble(mult, insertion)`, power peaking) and four `PointBackend`s: `CpuPoints` (independent CPU solves in parallel), `CpuBatchedPoints` (the lockstep batched driver over host lanes, the reference of the device engine), `GpuPoints` (one device session solving the replicas in turn) and `GpuBatchedPoints` (device lanes with a batched within-group PCG). @sec:num-uq specifies them.

=== Runtime Self-Shielding & State Interpolation <sec:num-xs-eval>

`BondarenkoXsProvider::new` caches reaction-slot lookups (`macro_rx_indices`), precomputes nuclide and region tables in parallel via `rayon`, and builds the Fritsch--Carlson PCHIP slopes in $ln sigZero$ of every tabulated $f$-factor of the bundle. For one material state (region $m$, nuclide densities $N_k$ and temperatures $T_k$), it then evaluates each group $g$ as follows:
1. *Background cross sections* (Document 1, Eqs. (3.5)--(3.6)): fixed point $sigma_(0,k) = (Sigma_(e,m,g) + sum_(j != k) N_j f_(t,j) sigma_(t,j)^infinity) slash N_k$, started at the largest tabulated $sigZero$, floored at $10^(-3) thin "b"$, converged to $max_k abs(Delta sigma_(0,k)) slash sigma_(0,k) < 10^(-5)$ in at most 32 iterations (else `NonConverged`). $Sigma_(e,m,g)$ is read from `/metadata/escape_xs`; Dancoff factors are not recomputed at run time.
2. *Interpolation:* linear in $sqrt(T)$ between the bracketing temperatures and monotone cubic Hermite in $ln sigZero$, both clamped at the grid ends; the brackets come from the C2 search.
3. *Isotopic summation* (Document 1, Eqs. (3.1)--(3.2)): $Sigma_t = sum_k N_k f_t sigma_t^infinity$; absorption $f_c sigma_c^infinity + f_f sigma_f^infinity + sigma_(n p)^infinity + sigma_(n alpha)^infinity$ plus any other tabulated absorption, each counted once; $(n,2n)$, $(n,3n)$, $(n,p)$ and $(n,alpha)$ are not shielded; off-diagonal $P_0$ scattering is scaled by $f_"el"$ and the within-group term follows from @eq:groupr-closure with shielded values (a negative result is an error); $Sigma_"tr" = sum_k N_k f_"p1" (sigma_t^infinity - sigma_(s 1,"out")^infinity)$; $Sigma_(t 2)$ and $Sigma_(t 3)$ subtract the $f_"el"$-scaled $P_2$ and $P_3$ diagonals; $chi_p$, $chi_(d,i)$ and $beta_i$ are condensed with the fission rates, weighted by a group flux when one is given and uniformly otherwise.
4. *SPH* (Document 1, Eq. (3.8)): $mu_(m,g)$, given explicitly or read from the bundle's `/macro_tables`, multiplies $Sigma_t$, $Sigma_a$, $nu Sigma_f$, $kappa Sigma_f$, the source-group column of $Sigma_(s 0)$ and $1 slash v_g$; $D_0 = mu slash (3 Sigma_"tr")$ and $D_2 = 9 mu slash (35 Sigma_(t 3))$.
In the full-core drivers the material state is that of an (assembly, layer) column: region, fuel and sodium temperatures and sodium density. States whose `f64` bit patterns coincide are evaluated once, through a column-to-state map checked against the proved total index map (C15), in parallel with `rayon`, and copied to the prism cells of the column. Per-region SPH and escape precomputations (`RegionEvalPrecomp`, `eval_spx_region_state`, `pack_spx_macro_xs_with_provider`) are reused across Anderson--Picard iterations, and `cmfd/mesh_cache.rs` deduplicates scatter and $chi$ precomputation by unique XS state (`precompute_scatter_and_chi`). The number densities come from each driver's region compositions and the sodium equation of state; the bundle carries microscopic data only. Passing `--bundle` routes full-core CPU and GPU drivers (`accuracy-pass`, `gpu-kernels-bench`, `bepu-bench`, `bepu-hero`) through `BondarenkoXsProvider` with `/region_nuclides/` lookup; synthetic macroscopic tables (`build_ecco33_region_data`) are used only as the fallback when `--bundle` is omitted.

*Implementation:* `atome-neutronics::xs` (`BondarenkoXsProvider`); column packing in `atome-cli/src/benchmarks/spx_core.rs` (`pack_spx_macro_xs`); depletion reads shielded microscopic data through `evaluate_cell_shielded_micro_xs`.
