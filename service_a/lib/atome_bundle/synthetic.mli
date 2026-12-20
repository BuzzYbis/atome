(* SPDX-License-Identifier: MIT *)

(** Synthetic nuclear-data bundle fixtures for smoke tests, analytic verification, and
    benchmark energy grids. *)

open Atome_units
open Types

(* - constants section - *)

(** Canonical synthetic reaction rows aligned with [Gendf.rx_names]. *)
val default_rx_names : string array

(** Canonical self-shielded reactions stored along axis 0 of [f_factors]. *)
val default_rx_ss_names : string array

(** Standard 8-group JEFF-3.3 delayed-neutron precursor decay constants [s^-1]. *)
val jeff_delayed_lambda : Units.s_inv Units.qty array

(** Synthetic self-shielding temperatures [K] and background dilution grid [barn]. *)
val default_temp_grid : Units.kelvin Units.qty array

val default_s0_grid : Units.barn Units.qty array

(** Standard ECCO 33-group descending energy boundaries [eV] (19.64 MeV down to 1e-5 eV). *)
val ecco33_bounds_ev : float array

(* - functions section - *)

(** Constructs a [Nuclide_id.t] or raises [Failure] on invalid [(z, a, isomer)]. *)
val must_zai : int -> int -> int -> Nuclide_id.t

(** Converts off-diagonal [G x G] matrix to CSR, setting diagonal [g -> g] via NJOY GROUPR
    neutron-production closure. *)
val build_s0_csr_with_groupr_closure
  :  g:int
  -> sig_t:float array
  -> sig_a:float array
  -> sig_n2n:float array
  -> off_diag_dense:float array
  -> csr_matrix

(** Empty [g x g] CSR matrix with zero nonzeros. *)
val zero_csr : int -> csr_matrix

(** Analytic 2-group fixture (U-235 + Na-23) matching ATOME-SPEC-01 Eq. (7.2). *)
val make_two_group_analytic : unit -> bundle

(** 33-group Superphenix smoke fixture (actinides + Na + 316Ti steel). *)
val make_ecco33_smoke : unit -> bundle

(** 2-group B-10 absorber fixture verifying MT107 (n,alpha) vs MT102 absorption split. *)
val make_b10_absorber_test : unit -> bundle

(** Schema v1.5 ECCO-33 Superphenix fixture with 10 regions, SPH, and pin form factors. *)
val make_spx_v15_ecco33 : unit -> bundle
