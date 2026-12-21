@@ (* SPDX-License-Identifier: MIT *) portable

(** NJOY2016 GROUPR GENDF tape parser: per-temperature blocks merged into one
    self-shielded multigroup nuclide (infinite-dilution cross sections, Bondarenko
    f-factors, scattering matrices, fission spectra, delayed-neutron data).

    Every value is [portable]: the OxCaml mode checker verifies that none captures shared
    mutable state, so independent tapes can be parsed on parallel domains
    ([Domain.Safe.spawn]). *)

open Atome_units

(* - constants section - *)

(** Canonical immutable reaction names of [sigma_inf] rows (safe across domains). *)
val rx_names_i : string iarray

(** Canonical immutable self-shielded reaction names of [f_factors] rows. *)
val rx_ss_names_i : string iarray

(** Canonical reaction names of [sigma_inf] rows. *)
val rx_names : string array

(** Canonical self-shielded reaction names of [f_factors] rows. *)
val rx_ss_names : string array

(* - types section - *)

type sparse_entry =
  { dst : Group_idx.dst
  ; src : Group_idx.src
  ; value : float
  }

type csr_scatter =
  { n_rows : int
  ; n_cols : int
  ; indptr : int array
  ; indices : int array
  ; values : float array
  }

type gendf_temp_block =
  { mat : int
  ; za : int
  ; zai : Nuclide_id.t
  ; awr : float
  ; temp_k : Units.kelvin Units.qty
  ; sigma0_b : Units.barn Units.qty array
  ; energy_bounds_ev : Units.ev Units.qty array (** Descending E_0 > ... > E_G *)
  ; rx_by_mt : (int, float array) Hashtbl.t
  (** [N_s0 * G] P0 cross section indexed by atome group *)
  ; rx_p1_by_mt : (int, float array) Hashtbl.t
  (** [N_s0 * G] P1 cross section when NL >= 2 *)
  ; flux_by_mt : (int, float array) Hashtbl.t (** [N_s0 * G] scalar flux per MT *)
  ; p1_out_scatter : float array
  (** [N_s0 * G] non-fission P1 out-scatter sum across all MF=6 MTs *)
  ; scatter_inf_csr : csr_scatter array
  (** Infinite-dilution non-fission MF=6 scattering CSR per Legendre order (populated on
      the lowest-temperature block; empty on higher-temperature blocks). *)
  ; fission_mat_dst : float array
  (** [G] flux-weighted MF=6/MT=18 secondary emission spectrum (fallback if IG=0 absent) *)
  ; fission_chi_buckets : (int * float) list array
  (** [G] per-dst sparse MF=6/MT=18 secondary emission buckets (empty if absent) *)
  ; fission_chi_ig0 : (int, float array) Hashtbl.t
  (** iz -> [G] from MF=6/MT=18 IG=0 record *)
  ; delayed_lambda_s_inv : float array option
  (** [I_del] from MF=3/MT=455 or MF=5/MT=455 *)
  ; nu_delayed_by_family : (int, float array) Hashtbl.t
  (** iz -> [I_del * G] when MF=3/MT=455 has per-family data *)
  ; chi_delayed_by_family : float array option
  (** [I_del * G] normalized per family from MF=5/MT=455 *)
  ; chi_delayed_abundances : float array option
  (** [I_del] family weights if MF=5/MT=455 spectra were weighted *)
  ; legendre_max : int
  }

type gendf_nuclide =
  { zai : Nuclide_id.t
  ; atomic_mass_amu : float
  ; energy_bounds_ev : Units.ev Units.qty array
  ; temp_grid_k : Units.kelvin Units.qty array
  ; sigma0_grid_b : Units.barn Units.qty array
  ; sigma_inf : float array (** [N_rx * G], canonical rx_names order *)
  ; f_factors : float array (** [N_rx_ss * N_T * N_s0 * G], canonical rx_ss_names order *)
  ; scatter_l : csr_scatter array
  (** len = legendre_max + 1; direct CSR, row=dst col=src *)
  ; inv_vel_s_per_cm : float array option
  (** [G] from MT=259, converted from NJOY s/m to s/cm *)
  ; chi_prompt : float array (** [G] *)
  ; fission_chi_mat : csr_scatter option
  (** Optional column-normalized MF=6/MT=18 prompt chi matrix [dst * G + src] *)
  ; nu_prompt : float array (** [G] *)
  ; nu_delayed : float array (** [G] total delayed nu from MT=455 *)
  ; chi_delayed : float array
  (** [I_del * G] per-family delayed spectra from MF=5/MT=455 (empty if absent) *)
  ; delayed_lambda_s_inv : float array option
  (** [I_del] decay constants in s^-1 from MF=3 or MF=5 MT=455 *)
  ; nu_delayed_per_family : float array option
  (** [I_del * G] per-family delayed nu if available *)
  }

(* - functions section - *)

(** [true] for ENDF fission reaction codes MT=18, 19, 20, 21, 38. *)
val is_fission_mt : int -> bool
[@@zero_alloc]

(** Converts 1-based NJOY ascending group [ig_njoy] to 0-based Atome descending index. *)
val njoy_to_atome_group : ng:int -> ig_njoy:int -> int
[@@zero_alloc]

(** Index of the largest background cross section [sigma0] (infinite dilution). *)
val index_of_max_sigma0 : 'a Units.qty array -> int
[@@zero_alloc]

(** Merges the temperature blocks of one material. Warnings (zero threshold or tiny
    f-factors) go to [log] (silent by default). *)
val merge_temp_blocks
  :  ?mat_liso:(int * int) list
  -> ?log:Atome_log.t
  -> gendf_temp_block list
  -> (gendf_nuclide, Atome_error.Gendf.t) result

(** Parses every material of a GENDF tape (sorted by MAT). *)
val parse_string
  :  ?mat_liso:(int * int) list
  -> ?log:Atome_log.t
  -> string
  -> (gendf_nuclide list, Atome_error.Gendf.t) result

(** [parse_string] of a file's contents. *)
val parse_file
  :  ?mat_liso:(int * int) list
  -> ?log:Atome_log.t
  -> string
  -> (gendf_nuclide list, Atome_error.Gendf.t) result
