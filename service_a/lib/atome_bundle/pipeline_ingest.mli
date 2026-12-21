(* SPDX-License-Identifier: MIT *)

(** Internal parallel ENDF/GENDF/ERRORR ingestion, provenance hashing, and nuclide
    assembly helpers for [Pipeline]. *)

open Atome_units
open Atome_endf
open Types

(* - types section - *)

type ingest_task =
  | Gendf_tape of string
  | Fission_energy of string
  | Decay of string
  | Indep_yield of string
  | Cum_yield of string
  | Sf_yield of string

type ingest_outcome =
  | Gendf_parsed of (Gendf.gendf_nuclide list, Atome_error.App.t) result
  | Fission_energy_parsed of (Mf1_mt458.fission_energy list, Atome_error.App.t) result
  | Decay_parsed of (Mf8_mt457.decay_data list, Atome_error.App.t) result
  | Yield_parsed of (Mf8_mt454_459.yield_table list, Atome_error.App.t) result

(* - constants section - *)

val jeff_default_delayed_lambda : Units.s_inv Units.qty array

(* - functions section - *)

val elapsed_ms : float -> float
val default_kappa_capture_ev : int -> float option
val hash_input_provenance : (string * string) list -> string
val gendf_csr_to_bundle : Gendf.csr_scatter -> csr_matrix
val empty_diag_csr : int -> csr_matrix
val has_positive_xs : Gendf.gendf_nuclide -> int -> string -> bool

(** Portable worker entrypoint invoked from [Par.map_with_main]. *)
val run_ingest_task
  :  mat_liso:(int * int) list
  -> log:Atome_log.t
  -> ingest_task
  -> ingest_outcome * Atome_log.Entry.t list
  @@ portable

val replay_category
  :  log:Atome_log.t
  -> (ingest_outcome * Atome_log.Entry.t list, exn) result array
  -> offset:int
  -> string list
  -> (ingest_outcome -> ('a list, Atome_error.App.t) result)
  -> ('a list, Atome_error.App.t) result

val gendf_of : ingest_outcome -> (Gendf.gendf_nuclide list, Atome_error.App.t) result

val fission_energy_of
  :  ingest_outcome
  -> (Mf1_mt458.fission_energy list, Atome_error.App.t) result

val decay_of : ingest_outcome -> (Mf8_mt457.decay_data list, Atome_error.App.t) result

val yields_of
  :  ingest_outcome
  -> (Mf8_mt454_459.yield_table list, Atome_error.App.t) result

val build_transmutation_for_nuclide
  :  zai:int
  -> gn:Gendf.gendf_nuclide
  -> g:int
  -> Pipeline_config.transmutation_entry_cfg list
  -> (transmutation_branching, Atome_error.Pipeline.t) result

val compute_region_coarse_inv_vel
  :  fine_bounds:Units.ev Units.qty array
  -> target_bounds:Units.ev Units.qty array
  -> region_ids:string array
  -> region_spectra:(string * float array) list
  -> default_flux:float array
  -> base_inv_vel:float array
  -> (float array, Atome_error.Pipeline.t) result

val collect_mat_liso_from_endf_files
  :  string list
  -> ((int * int) list, Atome_error.App.t) result

val check_gnuc_grid_compatibility
  :  Gendf.gendf_nuclide
  -> Gendf.gendf_nuclide list
  -> (unit, Atome_error.Pipeline.t) result

val build_covariances
  :  log:Atome_log.t
  -> Pipeline_config.build_config
  -> mat_liso:(int * int) list
  -> energy_bounds_ev:Units.ev Units.qty array
  -> nuclides:nuclide_data array
  -> (nuclide_covariance array, Atome_error.App.t) result
