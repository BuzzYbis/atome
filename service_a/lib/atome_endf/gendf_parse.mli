@@ (* SPDX-License-Identifier: MIT *) portable

(** Internal NJOY2016 GROUPR per-temperature block parser. *)

open Atome_units

(* - types section - *)

type gendf_temp_block =
  { mat : int
  ; za : int
  ; zai : Nuclide_id.t
  ; awr : float
  ; temp_k : Units.kelvin Units.qty
  ; sigma0_b : Units.barn Units.qty array
  ; energy_bounds_ev : Units.ev Units.qty array
  ; rx_by_mt : (int, float array) Hashtbl.t
  ; rx_p1_by_mt : (int, float array) Hashtbl.t
  ; flux_by_mt : (int, float array) Hashtbl.t
  ; p1_out_scatter : float array
  ; scatter_inf_csr : Gendf_csr.csr_scatter array
  ; fission_mat_dst : float array
  ; fission_chi_buckets : (int * float) list array
  ; fission_chi_ig0 : (int, float array) Hashtbl.t
  ; delayed_lambda_s_inv : float array option
  ; nu_delayed_by_family : (int, float array) Hashtbl.t
  ; chi_delayed_by_family : float array option
  ; chi_delayed_abundances : float array option
  ; legendre_max : int
  }

(* - functions section - *)

val is_fission_mt : int -> bool [@@zero_alloc]
val njoy_to_atome_group : ng:int -> ig_njoy:int -> int [@@zero_alloc]
val index_of_max_sigma0 : 'a Units.qty array -> int [@@zero_alloc]

val collect_blocks_from_string
  :  string
  -> ((int, gendf_temp_block list) Hashtbl.t, Atome_error.Gendf.t) result
