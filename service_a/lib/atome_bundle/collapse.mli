@@ (* SPDX-License-Identifier: MIT *) portable

(** Fine-to-coarse energy-group condensation and coupled slowing-down spectrum solvers.

    Supports both single-spectrum collapse ([collapse_bundle]) and coupled multi-region
    Superphenix-style slowing-down condensation ([collapse_bundle_multiregion]) with
    per-region Bondarenko self-shielding and NJOY GROUPR [l = 0] diagonal closure. *)

open Atome_units
open Types

(* - constants section - *)

(** Default Superphenix 1 homogenized inner-core MOX atom densities [atom/b-cm]. *)
val default_spx_ic_mox_mixture : (int * float) list

(** Default Superphenix 1 region specs: [(region_id, temp_k, (zai, density) list)]. *)
val default_spx_region_mixtures : (string * float * (int * float) list) list

(** MOX regions (["ic_mox"], ["oc_mox"]): the sodium the void branch removes. *)
val spx_mox_regions : string list

(** Fuel-zone regions (MOX and blankets): the mixtures the temperature branches heat. *)
val spx_fuel_zone_regions : string list

(** Fuel temperatures [K] of the temperature branches (the nominal 900 K data is the
    fourth point). *)
val spx_branch_temperatures_k : float list

(* - types section - *)

(** Current spectrum of the single-assembly channels (DIMEP diluent, SCP / SAC absorbers
    and followers, neutron guide) in the multi-region solve, when the channel streaming
    limit is on. *)
type channel_current =
  | Rational_chord
  (** [J = phi / (3 (Sigma_tr + 1/l))], [l] the mean chord: the Wigner escape probability
      and no in-streaming from the neighbours. *)
  | Colorset_first_flight
  (** [J = (1 - P) phi / (3 Sigma_tr) + P J_n] ([colorset_channel_current]): the escape
      probability of the hexagonal prism and the neighbours' B1 current streaming in. *)

(** Escape geometry of an infinite hexagonal prism (binned in-plane distances). *)
type prism_escape

(** Resolved indices into [bundle.meta.rx_names] and [rx_ss_names]. *)
type rx_indices

(** Self-shielding [(sqrt(T), ln(sigma0))] interpolation grid. *)
type ss_grid

(** Macroscopic Bondarenko-shielded state for one homogenized region. *)
type region_macro_state =
  { active : (nuclide_data * float) array
  ; active_idx : int array
  ; s0_by_k : float array
  ; ft_table : float array
  ; fc_table : float array
  ; fel_table : float array
  ; ff_table : float array
  ; fp1_table : float array
  ; mac_t : float array
  ; mac_tr : float array
  ; mac_nuf : float array
  ; mac_s0_diag : float array
  ; mac_chi : float array
  ; has_fiss : bool
  ; ss_unconverged_groups : int
  (** groups whose [sigma0] fixed point hit the 16-pass cap before [1e-5] *)
  ; ss_worst_rel_change : float (** largest last relative [sigma0] change among them *)
  }

type region_spectrum_data =
  { reg_id : string
  ; temp_k : float
  ; phi : float array
  ; cur : float array
  ; macro : region_macro_state
  }

(** One perturbed core state: the [regions] of a collapse with [region_mixtures] are
    stored as [<region>@<suffix>]. *)
type state_branch =
  { suffix : string
  ; regions : string list
  ; region_mixtures : (string * float * (int * float) list) list
  }

(* - functions section - *)

(** Escape geometry of the prism of flat-to-flat [pitch_cm]. *)
val hex_prism_escape : pitch_cm:float -> prism_escape

(** [(P, (1 - P) / sigma)]: 3D-isotropic first-flight escape probability of a uniform
    interior source at total cross section [sigma] [1/cm], and the mean track length per
    unit [sigma] it leaves inside ([pi/2 <s>] when transparent). *)
val prism_escape_terms : prism_escape -> float -> float * float

(** Channel current [J(g) = (1 - P) phi(g) / (3 Sigma_tr(g)) + P J_n(g)] on the flux scale
    of [phi]; [neighbours] are [(weight, phi_n, Sigma_tr_n)] on the same scale. *)
val colorset_channel_current
  :  prism_escape
  -> mac_tr:float array
  -> phi:float array
  -> neighbours:(float * float array * float array) list
  -> float array

val resolve_rx_indices
  :  fn_name:string
  -> bundle
  -> (rx_indices, Atome_error.Collapse.t) result

val build_ss_grid : bundle -> ss_grid

(** Solves per-nuclide Bondarenko background cross sections [sigma0_{k,g}] and
    self-shielded macroscopic cross sections for [active] at [temp_k]. *)
val solve_bondarenko_mixture
  :  energy_bounds_ev:Units.ev Units.qty array
  -> i_del:int
  -> grid:ss_grid
  -> rx:rx_indices
  -> ng:int
  -> temp_k:float
  -> all_nuclides:nuclide_data array
  -> active:(nuclide_data * float) array
  -> region_macro_state

(** Variant of [solve_bondarenko_mixture] enabling PCHIP [ln(sigma0)] and/or multi-nuclide
    subgroup mutual resonance shielding ([subgroup_mutual = 0 | 2 | 3]; subgroup mutual
    shielding activates only on fine grids with [ng >= 100] and is a no-op on coarse
    grids). *)
val solve_bondarenko_mixture_opt
  :  pchip_s0:bool
  -> subgroup_mutual:int
  -> energy_bounds_ev:Units.ev Units.qty array
  -> i_del:int
  -> grid:ss_grid
  -> rx:rx_indices
  -> ng:int
  -> temp_k:float
  -> all_nuclides:nuclide_data array
  -> active:(nuclide_data * float) array
  -> region_macro_state

(** Converts a row-major [g_coarse x g_coarse] dense matrix to CSR format. *)
val dense_to_csr : g_coarse:int -> keep_diag:bool -> float array -> csr_matrix

(** Solves the 0D critical-buckling slowing-down balance on a fine-group bundle, returning
    normalized [(phi, J)] where [J(g) = phi(g) / (3 * Sigma_tr(g))]. *)
val solve_slowing_down_spectrum
  :  ?log:Atome_log.t
  -> ?temp_k:float
  -> ?mixture:(int * float) list
  -> bundle
  -> (float array * float array, Atome_error.Collapse.t) result

(** Coupled multi-region slowing-down solver with nodal diffusion coupling and
    incident-energy [chi_matrix] fission source. *)
val solve_multiregion_slowing_down_spectra
  :  ?log:Atome_log.t
  -> ?channel_streaming:bool
  -> ?channel_current:channel_current
  -> ?pchip_s0:bool
  -> ?subgroup_mutual:int
  -> ?default_temp_k:float
  -> ?region_mixtures:(string * float * (int * float) list) list
  -> bundle
  -> (region_spectrum_data array, Atome_error.Collapse.t) result

(** Collapses a fine-group bundle onto strictly nested [target_bounds_ev] using a single
    flux/current weighting spectrum. Rejects bundles carrying schema 2.0 covariances. *)
val collapse_bundle
  :  ?log:Atome_log.t
  -> ?validate:bool
  -> target_bounds_ev:Units.ev Units.qty array
  -> flux_spectrum:float array
  -> ?current_spectrum:float array
  -> bundle
  -> (bundle, Atome_error.Collapse.t) result

(** Coupled multi-region condensation producing per-region [/region_nuclides/] plus the
    driver [/nuclides/] library on [target_bounds_ev]. With [core_map] (assemblies and
    pitch [cm] of an [atome-cli emit-core-map] file) the region spectra come from the
    fine-group whole-core model of that loading ([Core_spectrum]), started from the
    network's. *)
val collapse_bundle_multiregion
  :  ?log:Atome_log.t
  -> ?validate:bool
  -> ?channel_streaming:bool
  -> ?channel_current:channel_current
  -> ?pchip_s0:bool
  -> ?rr_preserve:bool
  -> ?subgroup_mutual:int
  -> ?core_map:Core_spectrum.assembly array * float
  -> target_bounds_ev:Units.ev Units.qty array
  -> ?default_temp_k:float
  -> ?region_mixtures:(string * float * (int * float) list) list
  -> bundle
  -> (bundle, Atome_error.Collapse.t) result

(** [base] with the MOX sodium emptied ([void_mox]; kept at [1e-6] of nominal, so sodium
    keeps its slot in the Bondarenko background) and the fuel-zone regions at
    [fuel_temp_k] (whole homogenized mixture, as the OpenMC Doppler decks heat them). *)
val spx_state_region_mixtures
  :  ?base:(string * float * (int * float) list) list
  -> void_mox:bool
  -> fuel_temp_k:float option
  -> unit
  -> (string * float * (int * float) list) list

(** The Superphénix branches: ["void"] (MOX regions) and ["600k"], ["1500k"], ["2500k"]
    (fuel-zone regions). *)
val default_spx_state_branches
  :  ?base:(string * float * (int * float) list) list
  -> unit
  -> state_branch list

(** [collapse_bundle_multiregion] in the nominal state, plus one collapse per branch whose
    regions are appended as [<region>@<suffix>] (region ids, per-region arrays, SPH
    factors and region nuclides). The nominal regions are identical to the unbranched
    collapse. *)
val collapse_bundle_multiregion_branched
  :  ?log:Atome_log.t
  -> ?validate:bool
  -> ?channel_streaming:bool
  -> ?channel_current:channel_current
  -> ?pchip_s0:bool
  -> ?rr_preserve:bool
  -> ?subgroup_mutual:int
  -> ?core_map:Core_spectrum.assembly array * float
  -> target_bounds_ev:Units.ev Units.qty array
  -> ?default_temp_k:float
  -> ?region_mixtures:(string * float * (int * float) list) list
  -> branches:state_branch list
  -> bundle
  -> (bundle, Atome_error.Collapse.t) result
