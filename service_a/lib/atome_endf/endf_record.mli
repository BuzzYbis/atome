@@ portable

(** ENDF-6 / GENDF fixed-format record layer (80-column cards, CONT and LIST records).

    Every value is [portable]: the OxCaml mode checker verifies that none captures shared
    mutable state, so parsing can run on parallel domains. The hot kernels are checked
    [@zero_alloc] by the compiler and work on unboxed values ([float#], unboxed pairs). *)

open Atome_units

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

(** Struct-of-arrays ENDF tape: the original text plus flat immediate arrays of per-card
    line bounds and MAT/MF/MT identifiers. Eliminates per-card heap records and
    [String.sub] allocations during tape ingestion. *)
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
val parse_endf_float_reference : string -> (float, string) result

(** Inclusive bounds [#(a, b)] of the span between leading and trailing blanks; [a > b]
    for a blank field. *)
val blank_trimmed_bounds : string -> #(int * int)
[@@zero_alloc]

(** Clinger fast-path value of the trimmed ENDF float [s.[a .. b]], or an unboxed [nan]
    when the input needs [parse_endf_float_reference]. Bit-identical to [float_of_string]
    whenever it returns a number. *)
val fast_endf_float : string -> int -> int -> float#
[@@zero_alloc]

(** ENDF float field (blank reads as [0.0]): fast path, reference parser otherwise. *)
val parse_endf_float : string -> (float, string) result

(** Stores the fast-path value of a field into [dst.(k)] and returns [true], or returns
    [false] (leaving [dst] untouched) when the reference parser is needed. *)
val store_endf_float_fast : string -> float array -> int -> bool
[@@zero_alloc]

(** [parse_endf_float] written to [dst.(k)]: [None] on success, [Some msg] otherwise. *)
val parse_endf_float_into : string -> float array -> int -> string option

(** ENDF integer field (blank reads as [0]). *)
val parse_endf_int : string -> (int, string) result

(** Sentinel of [fast_int_field] for fields left to [parse_endf_int]. *)
val int_field_defer : int

(** Fast [parse_endf_int] of [text.[pos .. pos + w - 1]], or [int_field_defer]. *)
val fast_int_field : string -> int -> int -> int
[@@zero_alloc]

(** {1 Cards and records} *)

(** Parses one card line (blank-padded to 80 columns, trailing CR stripped). *)
val parse_card : string -> (card, string) result

(** [parse_card] of the line [text.[a .. b - 1]] without copying the line. *)
val parse_card_in : string -> int -> int -> (card, string) result

(** Splits a tape into cards, skipping blank lines. *)
val read_cards : string -> (card array, string) result

val read_file_string : string -> string
val parse_cont : card -> (cont, string) result

(** The six float fields of a card. *)
val card_floats : card -> string array

(** Float field [col] ([0 .. 5]) of a card, without allocating. *)
val card_field : card -> int -> string

(** Reads the LIST record whose header is card [idx]; returns it with the next index. *)
val read_list : card array -> int -> (list_rec * int, string) result

val za_liso_to_nuclide_id : za:int -> liso:int -> (Nuclide_id.t, string) result

(** MAT -> LISO map from MF=1/MT=451 or MF=8/MT=457 records on the same tape. *)
val collect_mat_liso : card array -> (int, int) Hashtbl.t

(** {1 Zero-copy Struct-of-Arrays Tape} *)

(** Number of cards in [tape]. *)
val tape_length : tape -> int

(** Scans [text] into a struct-of-arrays [tape], skipping blank lines. Returns the exact
    same MAT/MF/MT tags and first error as [read_cards]. *)
val read_tape : string -> (tape, string) result

(** Converts a legacy [card array] into a [tape] (for card-array entry points and tests). *)
val tape_of_cards : card array -> tape

(** Allocation-free fast parse of ENDF float field [col] ([0 .. 5]) on line
    [text.[a .. b - 1]]; returns unboxed [nan] when [parse_endf_float_reference] is
    needed. *)
val parse_float_field_fast : string -> int -> int -> int -> float#
[@@zero_alloc]

(** Allocation-free fast parse of ENDF integer field [col] ([0 .. 5]) on line
    [text.[a .. b - 1]]; returns [int_field_defer] when [parse_endf_int] is needed. *)
val parse_int_field_fast : string -> int -> int -> int -> int
[@@zero_alloc]

(** Parses card [idx] of [tape] as an ENDF CONT record without allocating field strings. *)
val parse_cont_tape : tape -> int -> (cont, string) result

(** Reads the LIST record whose header is card [idx] of [tape], optionally skipping the
    first [skip_first] words (e.g. Hollerith title words in GENDF MF=1/MT=451). *)
val read_list_tape : ?skip_first:int -> tape -> int -> (list_rec * int, string) result

(** Reads the LIST record whose header is card [idx] of [tape] into a caller-owned
    reusable buffer [buf] (grown on demand). Returns [(head, buf_out, n1, next_idx)]. *)
val read_list_tape_reuse
  :  ?skip_first:int
  -> buf:float array
  -> tape
  -> int
  -> (cont * float array * int * int, string) result

(** MAT -> LISO map from MF=1/MT=451 or MF=8/MT=457 records directly on a [tape]. *)
val collect_mat_liso_tape : tape -> (int, int) Hashtbl.t
