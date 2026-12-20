@@ (* SPDX-License-Identifier: MIT *) portable

(** ENDF-6 MF=1/MT=458 fission energy release (prompt and decay kappa components).

    Every value is [portable]: parsing may run on any domain. *)

open Atome_units

(* - types section - *)

type fission_energy =
  { zai : Nuclide_id.t
  ; awr : float
  ; e_fr : Units.ev Units.qty (** fission fragment kinetic energy *)
  ; e_np : Units.ev Units.qty (** prompt neutron kinetic energy *)
  ; e_nd : Units.ev Units.qty (** delayed neutron kinetic energy *)
  ; e_gp : Units.ev Units.qty (** prompt gamma energy *)
  ; e_gd : Units.ev Units.qty (** delayed gamma energy *)
  ; e_b : Units.ev Units.qty (** delayed beta energy *)
  ; e_nu : Units.ev Units.qty (** antineutrino energy (not deposited) *)
  ; e_r : Units.ev Units.qty (** total energy minus neutrino energy *)
  ; e_t : Units.ev Units.qty (** total fission energy release *)
  ; kappa_prompt : Units.ev Units.qty (** [e_fr + e_np + e_gp] *)
  ; kappa_decay : Units.ev Units.qty (** [e_b + e_gd + e_nd] *)
  }

(* - functions section - *)

val parse_cards
  :  Endf_record.card array
  -> (fission_energy list, Atome_error.Mf1_mt458.t) result

val parse_string : string -> (fission_energy list, Atome_error.Mf1_mt458.t) result
val parse_file : string -> (fission_energy list, Atome_error.Mf1_mt458.t) result
