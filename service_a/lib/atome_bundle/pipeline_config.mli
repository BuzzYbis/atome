(* SPDX-License-Identifier: MIT *)

(** Internal pipeline build-configuration types, ANSI/ANS-5.1 decay-heat defaults, and
    JSON configuration loader. *)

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
  ; state_branches : bool
  ; slowing_down_temp_k : float
  ; bell_factor : float
  ; mean_chord_cm : float array
  ; dancoff : float array
  ; decay_heat : decay_heat_metadata
  ; kappa_capture_ev_by_zai : (int * float) list
  ; transmutation_entries : transmutation_entry_cfg list
  }

(* - constants section - *)

val default_ans51_decay_heat : decay_heat_metadata

(* - functions section - *)

val load_build_config_json
  :  ?log:Atome_log.t
  -> string
  -> (build_config, Atome_error.App.t) result
