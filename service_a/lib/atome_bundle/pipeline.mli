(* SPDX-License-Identifier: MIT *)

(** End-to-end ENDF/GENDF/ERRORR ingestion, optional collapse, and HDF5 bundle build. *)

open Atome_units
open Types

(* - types section - *)

type transmutation_entry_cfg =
  { parent_zai : int
  ; rx_id : int
  ; target_zai : int
  ; ratios : float array
  }

type openmc_sph_config =
  { ref_statepoint_h5 : string
  ; tally_id : int
  ; score_name : string
  ; hom_statepoint_h5 : string option
  ; hom_flux : float array option
  ; region_vols : float array
  }

type build_config =
  { library_id : string
  ; njoy_version : string
  ; openmc_version : string
  ; hdf5_version : string
  ; allow_upscatter : bool
  ; delayed_lambda_s_inv : Units.s_inv Units.qty array option
  ; region_ids : string array
  ; region_spectra : (string * float array) list
  ; config_json_path : string option
  ; gendf_files : string list
  ; mf1_mt458_files : string list
  ; mf8_mt457_files : string list
  ; mf8_mt454_files : string list
  ; mf8_mt459_files : string list
  ; sf_yield_files : string list
  ; errorr_files : string list
  ; sph_json : string option
  ; sph_openmc : openmc_sph_config option
  ; pin_recon_json : string option
  ; target_bounds_ev : Units.ev Units.qty array option
  ; flux_spectrum : float array option
  ; current_spectrum : float array option
  ; auto_slowing_down : bool
  ; channel_streaming_limit : bool
  (** cap the current spectrum of single-assembly channels by their chord (default true) *)
  ; state_branches : bool
  (** also collapse the core-state branch regions ([Collapse.default_spx_state_branches]:
      voided MOX, fuel at 600 / 1500 / 2500 K) in the auto slowing-down path (default
      true) *)
  ; slowing_down_temp_k : float
  ; bell_factor : float
  ; mean_chord_cm : float array
  ; dancoff : float array
  ; decay_heat : decay_heat_metadata
  ; kappa_capture_ev_by_zai : (int * float) list
  ; transmutation_entries : transmutation_entry_cfg list
  }

(* - functions section - *)

(** Parses ENDF/GENDF tapes in parallel across domains while hashing input provenance,
    merges fission energy/decay/yield/transmutation data, optionally collapses groups,
    attaches schema 2.0 ERRORR covariances, and atomically writes [out_dir]. *)
val build_bundle
  :  ?log:Atome_log.t
  -> out_dir:string
  -> build_config
  -> (string, Atome_error.App.t) result

(** Loads a JSON build configuration, resolving relative paths against its directory. *)
val load_build_config_json
  :  ?log:Atome_log.t
  -> string
  -> (build_config, Atome_error.App.t) result
