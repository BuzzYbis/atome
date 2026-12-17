@@ portable

(** ENDF-6 / GENDF fixed-format record layer (80-column cards, CONT and LIST records).

    Every value is [portable]: parsers may run safely on parallel domains, and hot parsing
    predicates satisfy the compiler's [@zero_alloc] contract. *)

open Atome_units

(** {1 Record Types} *)

type card =
  { f1 : string
  ; f2 : string
  ; f3 : string
  ; f4 : string
  ; f5 : string
  ; f6 : string
  ; mat : int
  ; mf : int
  ; mt : int
  }

type cont =
  { c1 : float
  ; c2 : float
  ; l1 : int
  ; l2 : int
  ; n1 : int
  ; n2 : int
  ; mat : int
  ; mf : int
  ; mt : int
  }

type list_rec =
  { head : cont
  ; values : float array
  }

(** Indexed ENDF tape representation exposing line bounds and MAT/MF/MT identifiers. *)
type tape =
  { text : string
  ; line_start : int array
  ; line_end : int array
  ; mat : int array
  ; mf : int array
  ; mt : int array
  }

(** {1 Fields} *)

(** Reference ENDF/Fortran float parser (exponent-marker normalization, then
    [float_of_string]): the fallback of the fast paths and the oracle of their property
    tests. *)
val parse_endf_float_reference : string -> (float, Atome_error.Endf_record.t) result

(** ENDF float field (blank reads as [0.0]): fast path, reference parser otherwise. *)
val parse_endf_float : string -> (float, Atome_error.Endf_record.t) result

(** [parse_endf_float] written to [dst.(k)]: [None] on success, [Some err] otherwise. *)
val parse_endf_float_into
  :  string
  -> float array
  -> int
  -> Atome_error.Endf_record.t option

(** ENDF integer field (blank reads as [0]). *)
val parse_endf_int : string -> (int, Atome_error.Endf_record.t) result

(** {1 Cards and records} *)

(** Parses one card line (blank-padded to 80 columns, trailing CR stripped). *)
val parse_card : string -> (card, Atome_error.Endf_record.t) result

(** Splits a tape into cards, skipping blank lines. *)
val read_cards : string -> (card array, Atome_error.Endf_record.t) result

val read_file_string : string -> string
val parse_cont : card -> (cont, Atome_error.Endf_record.t) result

val za_liso_to_nuclide_id
  :  za:int
  -> liso:int
  -> (Nuclide_id.t, Atome_error.Endf_record.t) result

(** {1 Indexed Tape Parsing} *)

(** Number of cards in [tape]. *)
val tape_length : tape -> int

(** Parses card text into a [tape], skipping blank lines and matching [read_cards] tags
    and first-error behavior. *)
val read_tape : string -> (tape, Atome_error.Endf_record.t) result

(** Converts a legacy [card array] into a [tape] (for card-array entry points and tests). *)
val tape_of_cards : card array -> tape

(** Parses card [idx] of [tape] as an ENDF CONT record. *)
val parse_cont_tape : tape -> int -> (cont, Atome_error.Endf_record.t) result

(** Reads the LIST record whose header is card [idx] of [tape], optionally skipping the
    first [skip_first] words (e.g. Hollerith title words in GENDF MF=1/MT=451). *)
val read_list_tape
  :  ?skip_first:int
  -> tape
  -> int
  -> (list_rec * int, Atome_error.Endf_record.t) result

(** Reads the LIST record whose header is card [idx] of [tape] into a caller-owned
    reusable buffer [buf] (grown on demand). Returns [(head, buf_out, n1, next_idx)]. *)
val read_list_tape_reuse
  :  ?skip_first:int
  -> buf:float array
  -> tape
  -> int
  -> (cont * float array * int * int, Atome_error.Endf_record.t) result

(** MAT -> LISO map from MF=1/MT=451 or MF=8/MT=457 records directly on a [tape]. *)
val collect_mat_liso_tape : tape -> (int, int) Hashtbl.t
