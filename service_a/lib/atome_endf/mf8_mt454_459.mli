@@ (* SPDX-License-Identifier: MIT *) portable

(** ENDF-6 MF=8/MT=454 (independent), MT=459 (cumulative) fission product yields.

    Every value is [portable]: parsing may run on any domain. *)

open Atome_units

(* - types section - *)

type yield_table =
  { zai : Nuclide_id.t
  ; mt : int
  ; incident_energies_ev : float array
  ; product_zais : int array
  ; yields : float array (** flat [N_E * K_y] *)
  }

(* - functions section - *)

val parse_cards
  :  target_mt:int
  -> Endf_record.card array
  -> (yield_table list, Atome_error.Mf8_mt454_459.t) result

val parse_string
  :  target_mt:int
  -> string
  -> (yield_table list, Atome_error.Mf8_mt454_459.t) result

val parse_file
  :  target_mt:int
  -> string
  -> (yield_table list, Atome_error.Mf8_mt454_459.t) result

(** Independent, cumulative and spontaneous-fission yields merged onto common product
    grids. *)
val merge_indep_cum
  :  indep:yield_table option
  -> cum:yield_table option
  -> sf:yield_table option
  -> ( float array * int array * float array * float array * int array * float array
       , 'a )
       result
