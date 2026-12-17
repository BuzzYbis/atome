@@ portable

(** Fine-to-coarse energy-group condensation and coupled slowing-down spectrum solvers.

    Supports both single-spectrum collapse ([collapse_bundle]) and coupled multi-region
    Superphenix-style slowing-down condensation ([collapse_bundle_multiregion]) with
    per-region Bondarenko self-shielding and NJOY GROUPR [l = 0] diagonal closure. *)

open Atome_units
open Types

(** {1 Superphenix Reference Mixtures} *)

(** Default Superphenix 1 homogenized inner-core MOX atom densities [atom/b-cm]. *)
val default_spx_ic_mox_mixture : (int * float) list

(** Default Superphenix 1 region specs: [(region_id, temp_k, (zai, density) list)]. *)
val default_spx_region_mixtures : (string * float * (int * float) list) list

(** {1 Bondarenko Self-Shielding & Grid Helpers} *)

(** Resolved indices into [bundle.meta.rx_names] and [rx_ss_names]. *)
type rx_indices

(** Self-shielding [(sqrt(T), ln(sigma0))] interpolation grid. *)
type ss_grid

val resolve_rx_indices
  :  fn_name:string
  -> bundle
  -> (rx_indices, Atome_error.Collapse.t) result

val build_ss_grid : bundle -> ss_grid

(** Macroscopic Bondarenko-shielded state for one homogenized region. *)
type region_macro_state =
  { active : (nuclide_data * float) array
  ; active_idx : int array
  ; s0_by_k : float array
  ; fel_table : float array
  ; ff_table : float array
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

(** Converts a row-major [g_coarse x g_coarse] dense matrix to CSR format. *)
val dense_to_csr : g_coarse:int -> keep_diag:bool -> float array -> csr_matrix

(** {1 Slowing-Down Solvers & Bundle Collapse} *)

(** Solves the 0D critical-buckling slowing-down balance on a fine-group bundle, returning
    normalized [(phi, J)] where [J(g) = phi(g) / (3 * Sigma_tr(g))]. *)
val solve_slowing_down_spectrum
  :  ?log:Atome_log.t
  -> ?temp_k:float
  -> ?mixture:(int * float) list
  -> bundle
  -> (float array * float array, Atome_error.Collapse.t) result

type region_spectrum_data =
  { reg_id : string
  ; temp_k : float
  ; phi : float array
  ; cur : float array
  ; macro : region_macro_state
  }

(** Coupled multi-region slowing-down solver with nodal diffusion coupling and
    incident-energy [chi_matrix] fission source. *)
val solve_multiregion_slowing_down_spectra
  :  ?log:Atome_log.t
  -> ?channel_streaming:bool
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
    driver [/nuclides/] library on [target_bounds_ev]. *)
val collapse_bundle_multiregion
  :  ?log:Atome_log.t
  -> ?validate:bool
  -> ?channel_streaming:bool
  -> target_bounds_ev:Units.ev Units.qty array
  -> ?default_temp_k:float
  -> ?region_mixtures:(string * float * (int * float) list) list
  -> bundle
  -> (bundle, Atome_error.Collapse.t) result
