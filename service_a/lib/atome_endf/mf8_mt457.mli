@@ portable

(** ENDF-6 MF=8/MT=457 radioactive decay data (half-lives, decay modes, branching).

    Every value is [portable]: parsing may run on any domain. Warnings (non-positive
    half-lives, unsupported modes, renormalized branchings) go to [warn], which by default
    prints them to stderr. *)

open Atome_units

type decay_mode_entry =
  { mode_id : int (** 0:beta-, 1:EC/beta+, 2:alpha, 3:IT, 4:beta-xn, 5:SF, 6:n, 7:p *)
  ; target_zai : int
  ; branching_ratio : float
  ; q_ev : float
  }

type decay_data =
  { zai : Nuclide_id.t
  ; awr : float
  ; half_life_s : float option
  ; decay_lambda : Units.s_inv Units.qty
  ; lambda_sf : Units.s_inv Units.qty
  ; modes : decay_mode_entry array
  }

(** Parse ENDF-6 RTYP decimal digit chains (e.g. 1.0=beta-, 1.5=beta-n, 1.55=beta-2n,
    1.4=beta-alpha, 2.7=EC/beta+p, 5.0=n, 6.0=SF, 7.0=p) into (mode_id, target_zai). *)

(** Decay mode [(mode_id, target_zai)] of an ENDF RTYP for nuclide [(z, a)]. *)
val classify_rtyp : z:int -> a:int -> rtyp:float -> rfs:int -> (int * int, string) result

val parse_cards
  :  ?warn:(string -> unit)
  -> Endf_record.card array
  -> (decay_data list, string) result

val parse_string : ?warn:(string -> unit) -> string -> (decay_data list, string) result
val parse_file : ?warn:(string -> unit) -> string -> (decay_data list, string) result
