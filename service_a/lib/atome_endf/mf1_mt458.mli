@@ portable

(** ENDF-6 MF=1/MT=458 fission energy release (prompt and decay kappa components).

    Every value is [portable]: parsing may run on any domain. *)

open Atome_units

type fission_energy =
  { zai : Nuclide_id.t
  ; awr : float
  ; e_fr : Units.ev Units.qty
  ; e_np : Units.ev Units.qty
  ; e_nd : Units.ev Units.qty
  ; e_gp : Units.ev Units.qty
  ; e_gd : Units.ev Units.qty
  ; e_b : Units.ev Units.qty
  ; e_nu : Units.ev Units.qty
  ; e_r : Units.ev Units.qty
  ; e_t : Units.ev Units.qty
  ; kappa_prompt : Units.ev Units.qty
  ; kappa_decay : Units.ev Units.qty
  }

val parse_cards : Endf_record.card array -> (fission_energy list, string) result
val parse_string : string -> (fission_energy list, string) result
val parse_file : string -> (fission_energy list, string) result
