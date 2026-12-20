(* SPDX-License-Identifier: MIT *)

(** ENDF-6 fixed-format (80-column) record layer.

    Two representations coexist: legacy heap-allocated [card array] and the zero-copy
    struct-of-arrays [tape] (raw source string plus primitive offset and MAT/MF/MT
    arrays), paired with an allocation-free Clinger fast-path float parser ([float#]). *)

open Atome_units
module E = Atome_error.Endf_record

(* - types section - *)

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

type tape =
  { text : string
  ; line_start : int array
  ; line_end : int array
  ; mat : int array
  ; mf : int array
  ; mt : int array
  }

(* - internal helpers section - *)

let[@cold] err_invalid_float ~raw ~normalized : ('a, E.t) result =
  Error (E.Invalid_float { raw; normalized })
;;

let[@cold] err_invalid_int raw : ('a, E.t) result = Error (E.Invalid_int raw)

let[@cold] err_malformed_mat_mf_mt ~line cause : ('a, E.t) result =
  Error (E.Malformed_mat_mf_mt { line; cause })
;;

let[@cold] err_malformed_mat_mf_mt_sub text start stop cause : ('a, E.t) result =
  Error (E.Malformed_mat_mf_mt { line = String.sub text start (stop - start); cause })
;;

let[@cold] err_negative_list_npl n1 : ('a, E.t) result = Error (E.Negative_list_npl n1)

let[@cold] err_truncated_list ~need ~left : ('a, E.t) result =
  Error (E.Truncated_list { need; left })
;;

let[@cold] err_non_positive_za za : ('a, E.t) result = Error (E.Non_positive_za za)
let[@cold] err_invalid_nuclide err : ('a, E.t) result = Error (E.Invalid_nuclide err)

(* - functions section - *)

(** Reference ENDF/Fortran float parser: normalizes the exponent marker ([D] and the
    implicit [+]/[-] exponent of [1.234567+5]) and defers to [float_of_string]. It is the
    fallback of [parse_endf_float] and the oracle of its property test. *)
let parse_endf_float_reference (raw : string) : (float, E.t) result =
  let s = String.trim raw in
  if s = ""
  then Ok 0.0
  else (
    let len = String.length s in
    let buf = Buffer.create (len + 2) in
    let mutable exp_inserted = false in
    for i = 0 to len - 1 do
      let c = s.[i] in
      if c = 'd' || c = 'D'
      then (
        Buffer.add_char buf 'e';
        exp_inserted <- true)
      else if (c = '+' || c = '-') && i > 0 && not exp_inserted
      then (
        let prev = s.[i - 1] in
        if prev <> 'e' && prev <> 'E' && prev <> 'd' && prev <> 'D'
        then (
          Buffer.add_char buf 'e';
          exp_inserted <- true);
        Buffer.add_char buf c)
      else Buffer.add_char buf c
    done;
    let normalized = Buffer.contents buf in
    match float_of_string_opt normalized with
    | Some v when v > Float.neg_infinity && v < Float.infinity -> Ok v
    | _ -> err_invalid_float ~raw ~normalized)
;;

module F = Stdlib_upstream_compatible.Float_u

(** Exact powers of ten [1e0 .. 1e22], every one representable in binary64. An immutable
    array, so the portable kernels below may read it from any domain. *)
let pow10_exact : float iarray =
  [: 1e0
   ; 1e1
   ; 1e2
   ; 1e3
   ; 1e4
   ; 1e5
   ; 1e6
   ; 1e7
   ; 1e8
   ; 1e9
   ; 1e10
   ; 1e11
   ; 1e12
   ; 1e13
   ; 1e14
   ; 1e15
   ; 1e16
   ; 1e17
   ; 1e18
   ; 1e19
   ; 1e20
   ; 1e21
   ; 1e22
  :]
;;

let[@inline] is_digit c = c >= '0' && c <= '9'

(** Inclusive bounds [#(a, b)] of the span of [s] between leading and trailing blanks
    (spaces); [a > b] when [s] is blank. Returned as an unboxed pair. *)
let[@zero_alloc] blank_trimmed_bounds (s : string) : #(int * int) =
  let n = String.length s in
  let mutable a = 0 in
  while a < n && s.[a] = ' ' do
    a <- a + 1
  done;
  let mutable b = n - 1 in
  while b >= a && s.[b] = ' ' do
    b <- b - 1
  done;
  #(a, b)
;;

(** Allocation-free parse of the well-formed ENDF float [s.[a .. b]] (inclusive bounds,
    surrounding blanks already removed): optional sign, digits with at most one ['.'], and
    an optional exponent written [e]/[E]/[d]/[D] or as a bare sign ([1.234567+5]). Returns
    an unboxed [nan] unless the mantissa has at most 15 significant digits and the decimal
    exponent lies in [[-22, 22]]: then [m * 10^e] (or [m / 10^-e]) is one correctly
    rounded IEEE operation on exact operands (Clinger's fast path), so the value equals
    [float_of_string]'s. Any other input returns [nan] and is left to
    [parse_endf_float_reference]. Checked [@zero_alloc] by the OxCaml compiler. *)
let[@zero_alloc] fast_endf_float (s : string) (a : int) (b : int) : float# =
  let mutable k = a in
  let neg = s.[a] = '-' in
  if s.[a] = '-' || s.[a] = '+' then k <- k + 1;
  let mutable m = 0 in
  let mutable nd = 0 in
  let mutable dexp = 0 in
  let mutable any = false in
  while k <= b && is_digit s.[k] do
    let d = Char.code s.[k] - 48 in
    if m > 0 || d > 0 then nd <- nd + 1;
    if nd <= 15 then m <- (m * 10) + d;
    any <- true;
    k <- k + 1
  done;
  if k <= b && s.[k] = '.'
  then (
    k <- k + 1;
    while k <= b && is_digit s.[k] do
      let d = Char.code s.[k] - 48 in
      if m > 0 || d > 0 then nd <- nd + 1;
      if nd <= 15 then m <- (m * 10) + d;
      any <- true;
      dexp <- dexp - 1;
      k <- k + 1
    done);
  let mutable ok = any in
  let mutable e = 0 in
  if ok && k <= b
  then (
    let c = s.[k] in
    let explicit = c = 'e' || c = 'E' || c = 'd' || c = 'D' in
    if explicit then k <- k + 1;
    if (not explicit) && c <> '+' && c <> '-' then ok <- false;
    let eneg = k <= b && s.[k] = '-' in
    if k <= b && (s.[k] = '+' || s.[k] = '-') then k <- k + 1;
    let mutable ed = 0 in
    while k <= b && is_digit s.[k] do
      if e < 10_000 then e <- (e * 10) + (Char.code s.[k] - 48);
      ed <- ed + 1;
      k <- k + 1
    done;
    if ed = 0 then ok <- false;
    if eneg then e <- -e);
  if (not ok) || k <> b + 1 || nd > 15
  then F.of_float Float.nan
  else if m = 0
  then if neg then F.of_float (-0.0) else F.of_float 0.0
  else (
    let ex = dexp + e in
    if ex < -22 || ex > 22
    then F.of_float Float.nan
    else (
      let v =
        if ex >= 0
        then F.mul (F.of_int m) (F.of_float (Iarray.get pow10_exact ex))
        else F.div (F.of_int m) (F.of_float (Iarray.get pow10_exact (-ex)))
      in
      if neg then F.neg v else v))
;;

(** Parses one ENDF float field (blank fields read as [0.0]). Well-formed fields take the
    allocation-free [fast_endf_float] path; everything else, including every error, is
    handled by [parse_endf_float_reference], so results and messages are unchanged. *)
let parse_endf_float (raw : string) : (float, E.t) result =
  let #(a, b) = blank_trimmed_bounds raw in
  if a > b
  then Ok 0.0
  else (
    let v = fast_endf_float raw a b in
    if F.is_nan v then parse_endf_float_reference raw else Ok (F.to_float v))
;;

(** Stores the value of the ENDF float field [raw] into [dst.(k)] when it takes the fast
    path (blank, or accepted by [fast_endf_float]) and returns [true]; returns [false],
    leaving [dst] untouched, for the inputs [parse_endf_float_reference] must handle.
    Checked [@zero_alloc]: the unboxed value goes straight into the flat float array. *)
let[@zero_alloc] store_endf_float_fast (raw : string) (dst : float array) (k : int) : bool
  =
  let #(a, b) = blank_trimmed_bounds raw in
  if a > b
  then (
    dst.(k) <- 0.0;
    true)
  else (
    let v = fast_endf_float raw a b in
    if F.is_nan v
    then false
    else (
      dst.(k) <- F.to_float v;
      true))
;;

(** [parse_endf_float raw] written to [dst.(k)]: [None] on success, [Some err] with the
    reference parser's error otherwise. Allocation-free on the fast path. *)
let parse_endf_float_into (raw : string) (dst : float array) (k : int) : E.t option =
  if store_endf_float_fast raw dst k
  then None
  else (
    match parse_endf_float_reference raw with
    | Ok v ->
      dst.(k) <- v;
      None
    | Error err -> Some err)
;;

let parse_endf_int (raw : string) : (int, E.t) result =
  let s = String.trim raw in
  if s = ""
  then Ok 0
  else (
    match int_of_string_opt s with
    | Some v -> Ok v
    | None -> err_invalid_int raw)
;;

let pad_card_line line =
  let len = String.length line in
  let clean =
    if len > 0 && line.[len - 1] = '\r' then String.sub line 0 (len - 1) else line
  in
  let clen = String.length clean in
  if clen >= 80 then clean else clean ^ String.make (80 - clen) ' '
;;

let parse_card line : (card, E.t) result =
  let p = pad_card_line line in
  let f1 = String.sub p 0 11 in
  let f2 = String.sub p 11 11 in
  let f3 = String.sub p 22 11 in
  let f4 = String.sub p 33 11 in
  let f5 = String.sub p 44 11 in
  let f6 = String.sub p 55 11 in
  match
    ( parse_endf_int (String.sub p 66 4)
    , parse_endf_int (String.sub p 70 2)
    , parse_endf_int (String.sub p 72 3) )
  with
  | Ok mat, Ok mf, Ok mt -> Ok { f1; f2; f3; f4; f5; f6; mat; mf; mt }
  | Error e, _, _ | _, Error e, _ | _, _, Error e -> err_malformed_mat_mf_mt ~line e
;;

let is_trim_space c = c = ' ' || c = '\012' || c = '\n' || c = '\r' || c = '\t'

(** Sentinel returned by [fast_int_field] for fields it leaves to [parse_endf_int] (no
    accepted field reaches it: at most 9 digits). *)
let int_field_defer = min_int

(** Allocation-free [parse_endf_int] for a field [text.[pos .. pos + w - 1]] made of
    blanks around an optional sign and decimal digits; [int_field_defer] defers to
    [parse_endf_int]. Checked [@zero_alloc]. *)
let[@zero_alloc] fast_int_field (text : string) (pos : int) (w : int) : int =
  let stop = pos + w in
  let mutable k = pos in
  while k < stop && text.[k] = ' ' do
    k <- k + 1
  done;
  if k = stop
  then 0
  else (
    let neg = text.[k] = '-' in
    if text.[k] = '-' || text.[k] = '+' then k <- k + 1;
    let mutable v = 0 in
    let mutable nd = 0 in
    while k < stop && is_digit text.[k] do
      v <- (v * 10) + (Char.code text.[k] - 48);
      nd <- nd + 1;
      k <- k + 1
    done;
    while k < stop && text.[k] = ' ' do
      k <- k + 1
    done;
    if nd = 0 || nd > 9 || k <> stop then int_field_defer else if neg then -v else v)
;;

(** [parse_card] of the line [text.[a .. b - 1]] without copying the line: fields are
    sliced straight from [text] (blank-padded past the line end, like [pad_card_line]). *)
let parse_card_in (text : string) (a : int) (b : int) : (card, E.t) result =
  let b' = if b > a && text.[b - 1] = '\r' then b - 1 else b in
  let len = b' - a in
  if len < 80
  then parse_card (String.sub text a (b - a))
  else (
    let field off = String.sub text (a + off) 11 in
    let card mat mf mt =
      { f1 = field 0
      ; f2 = field 11
      ; f3 = field 22
      ; f4 = field 33
      ; f5 = field 44
      ; f6 = field 55
      ; mat
      ; mf
      ; mt
      }
    in
    let mat = fast_int_field text (a + 66) 4 in
    let mf = fast_int_field text (a + 70) 2 in
    let mt = fast_int_field text (a + 72) 3 in
    if mat <> int_field_defer && mf <> int_field_defer && mt <> int_field_defer
    then Ok (card mat mf mt)
    else (
      let int_field off w v =
        if v <> int_field_defer
        then Ok v
        else parse_endf_int (String.sub text (a + off) w)
      in
      match int_field 66 4 mat, int_field 70 2 mf, int_field 72 3 mt with
      | Ok mat, Ok mf, Ok mt -> Ok (card mat mf mt)
      | Error e, _, _ | _, Error e, _ | _, _, Error e ->
        err_malformed_mat_mf_mt_sub text a b e))
;;

(** Splits [text] into ENDF cards, skipping blank lines. Lines are scanned in place (no
    intermediate line list), with the same cards and first error as parsing each line of
    [String.split_on_char '\n' text] through [parse_card]. Cards accumulate in a young
    list, which is cheaper than storing young cards into a preallocated (major-heap) array
    behind the write barrier. *)
let read_cards (text : string) : (card array, E.t) result =
  let n = String.length text in
  let mutable acc = [] in
  let mutable err = None in
  let mutable start = 0 in
  while Option.is_none err && start <= n do
    let mutable stop = start in
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= stop < n = String.length text] is checked by the loop guard. *)
    while stop < n && String.unsafe_get text stop <> '\n' do
      stop <- stop + 1
    done;
    (* ------------------------------- UNSAFE ------------------------------- *)
    let mutable blank = true in
    let mutable k = start in
    while blank && k < stop do
      if not (is_trim_space text.[k]) then blank <- false;
      k <- k + 1
    done;
    if not blank
    then (
      match parse_card_in text start stop with
      | Ok c -> acc <- c :: acc
      | Error e -> err <- Some e);
    start <- stop + 1
  done;
  match err with
  | Some e -> Error e
  | None -> Ok (Array.of_list (List.rev acc))
;;

let read_file_string path =
  let ic = open_in_bin path in
  Fun.protect
    ~finally:(fun () -> close_in ic)
    (fun () ->
      let len = in_channel_length ic in
      really_input_string ic len)
;;

let parse_cont (c : card) : (cont, E.t) result =
  match
    ( parse_endf_float c.f1
    , parse_endf_float c.f2
    , parse_endf_int c.f3
    , parse_endf_int c.f4
    , parse_endf_int c.f5
    , parse_endf_int c.f6 )
  with
  | Ok c1, Ok c2, Ok l1, Ok l2, Ok n1, Ok n2 ->
    Ok { c1; c2; l1; l2; n1; n2; mat = c.mat; mf = c.mf; mt = c.mt }
  | Error e, _, _, _, _, _
  | _, Error e, _, _, _, _
  | _, _, Error e, _, _, _
  | _, _, _, Error e, _, _
  | _, _, _, _, Error e, _
  | _, _, _, _, _, Error e -> Error e
;;

let za_liso_to_nuclide_id ~za ~liso =
  if za <= 0
  then err_non_positive_za za
  else (
    let z = za / 1000 in
    let a = za mod 1000 in
    match Nuclide_id.make ~z ~a ~isomer:liso with
    | Ok id -> Ok id
    | Error e -> err_invalid_nuclide e)
;;

let tape_length (t : tape) = Array.length t.line_start

(** Allocation-free count of non-blank lines in [text]. Checked [@zero_alloc]. *)
let[@zero_alloc] count_non_blank_lines (text : string) : int =
  let n = String.length text in
  let mutable count = 0 in
  let mutable start = 0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: [0 <= stop < n = String.length text] and [start <= k < stop <= n] are
     enforced by the inner [while] guards. *)
  while start <= n do
    let mutable stop = start in
    while stop < n && String.unsafe_get text stop <> '\n' do
      stop <- stop + 1
    done;
    let mutable blank = true in
    let mutable k = start in
    while blank && k < stop do
      if not (is_trim_space (String.unsafe_get text k)) then blank <- false;
      k <- k + 1
    done;
    if not blank then count <- count + 1;
    start <- stop + 1
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  count
;;

(** Allocation-free fast parse of ENDF float field [col] ([0 .. 5]) on line
    [text.[a .. b - 1]]; returns unboxed [nan] when the reference parser is needed. *)
let[@zero_alloc] parse_float_field_fast (text : string) (a : int) (b : int) (col : int)
  : float#
  =
  let f_start = a + (col * 11) in
  if f_start >= b
  then F.of_float 0.0
  else (
    let f_stop = if f_start + 11 <= b then f_start + 11 else b in
    let mutable lo = f_start in
    let mutable hi = f_stop - 1 in
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Caller guarantees [0 <= a <= b <= String.length text], so
       [f_start <= lo < f_stop <= b] and [lo <= hi < f_stop <= b]. *)
    while lo < f_stop && String.unsafe_get text lo = ' ' do
      lo <- lo + 1
    done;
    while hi >= lo && String.unsafe_get text hi = ' ' do
      hi <- hi - 1
    done;
    (* ------------------------------- UNSAFE ------------------------------- *)
    if lo > hi then F.of_float 0.0 else fast_endf_float text lo hi)
;;

(** Allocation-free fast parse of ENDF integer field [col] ([0 .. 5]) on line
    [text.[a .. b - 1]]; returns [int_field_defer] when [parse_endf_int] is needed. *)
let[@zero_alloc] parse_int_field_fast (text : string) (a : int) (b : int) (col : int)
  : int
  =
  let f_start = a + (col * 11) in
  if f_start >= b
  then 0
  else (
    let w = if f_start + 11 <= b then 11 else b - f_start in
    fast_int_field text f_start w)
;;

let[@zero_alloc] store_float_field_fast
  (text : string)
  (a : int)
  (b : int)
  (col : int)
  (dst : float array)
  (k : int)
  : bool
  =
  let v = parse_float_field_fast text a b col in
  if F.is_nan v
  then false
  else (
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Caller guarantees [0 <= k < Array.length dst]. *)
    Array.unsafe_set dst k (F.to_float v);
    (* ------------------------------- UNSAFE ------------------------------- *)
    true)
;;

let field_slice (text : string) (a : int) (b : int) (col : int) : string =
  let f_start = a + (col * 11) in
  if f_start >= b
  then "           "
  else (
    let f_stop = if f_start + 11 <= b then f_start + 11 else b in
    let len = f_stop - f_start in
    let s = String.sub text f_start len in
    if len = 11 then s else s ^ String.make (11 - len) ' ')
;;

let parse_float_field_slow (text : string) (a : int) (b : int) (col : int)
  : (float, E.t) result
  =
  parse_endf_float_reference (field_slice text a b col)
;;

let parse_int_field_slow (text : string) (a : int) (b : int) (col : int)
  : (int, E.t) result
  =
  parse_endf_int (field_slice text a b col)
;;

(** Parses an entire ENDF tape into the struct-of-arrays [tape] without slicing cards or
    allocating field strings. Two-pass: counts non-blank lines via [@zero_alloc] scan,
    then populates flat byte offsets and MAT/MF/MT tags in place. *)
let read_tape (text : string) : (tape, E.t) result =
  let n = String.length text in
  let n_cards = count_non_blank_lines text in
  let line_start = Array.make n_cards 0 in
  let line_end = Array.make n_cards 0 in
  let mat_arr = Array.make n_cards 0 in
  let mf_arr = Array.make n_cards 0 in
  let mt_arr = Array.make n_cards 0 in
  let mutable ci = 0 in
  let mutable err = None in
  let mutable start = 0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: [n_cards = count_non_blank_lines text] sizes all five output arrays to exact
     non-blank line count, so [0 <= ci < n_cards] on every write; inner loops guard
     [0 <= stop < n] and [start <= k < stop <= n]. *)
  while Option.is_none err && start <= n do
    let mutable stop = start in
    while stop < n && String.unsafe_get text stop <> '\n' do
      stop <- stop + 1
    done;
    let mutable blank = true in
    let mutable k = start in
    while blank && k < stop do
      if not (is_trim_space (String.unsafe_get text k)) then blank <- false;
      k <- k + 1
    done;
    if not blank
    then (
      let b' =
        if stop > start && String.unsafe_get text (stop - 1) = '\r'
        then stop - 1
        else stop
      in
      let len = b' - start in
      Array.unsafe_set line_start ci start;
      Array.unsafe_set line_end ci b';
      if len >= 75
      then (
        let mat = fast_int_field text (start + 66) 4 in
        let mf = fast_int_field text (start + 70) 2 in
        let mt = fast_int_field text (start + 72) 3 in
        if mat <> int_field_defer && mf <> int_field_defer && mt <> int_field_defer
        then (
          Array.unsafe_set mat_arr ci mat;
          Array.unsafe_set mf_arr ci mf;
          Array.unsafe_set mt_arr ci mt)
        else (
          let line_a = start in
          let int_field off w v =
            if v <> int_field_defer
            then Ok v
            else parse_endf_int (String.sub text (line_a + off) w)
          in
          match int_field 66 4 mat, int_field 70 2 mf, int_field 72 3 mt with
          | Ok mat, Ok mf, Ok mt ->
            Array.unsafe_set mat_arr ci mat;
            Array.unsafe_set mf_arr ci mf;
            Array.unsafe_set mt_arr ci mt
          | Error e, _, _ | _, Error e, _ | _, _, Error e ->
            err
            <- Some
                 (E.Malformed_mat_mf_mt
                    { line = String.sub text start (stop - start); cause = e })))
      else (
        let p = pad_card_line (String.sub text start (stop - start)) in
        match
          ( parse_endf_int (String.sub p 66 4)
          , parse_endf_int (String.sub p 70 2)
          , parse_endf_int (String.sub p 72 3) )
        with
        | Ok mat, Ok mf, Ok mt ->
          Array.unsafe_set mat_arr ci mat;
          Array.unsafe_set mf_arr ci mf;
          Array.unsafe_set mt_arr ci mt
        | Error e, _, _ | _, Error e, _ | _, _, Error e ->
          err
          <- Some
               (E.Malformed_mat_mf_mt
                  { line = String.sub text start (stop - start); cause = e }));
      ci <- ci + 1);
    start <- stop + 1
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  match err with
  | Some e -> Error e
  | None -> Ok { text; line_start; line_end; mat = mat_arr; mf = mf_arr; mt = mt_arr }
;;

let pad_field11 (s : string) =
  let len = String.length s in
  if len = 11
  then s
  else if len > 11
  then String.sub s 0 11
  else s ^ String.make (11 - len) ' '
;;

let tape_of_cards (cards : card array) : tape =
  let n = Array.length cards in
  let buf = Buffer.create (n * 66) in
  let line_start = Array.make n 0 in
  let line_end = Array.make n 0 in
  let mat = Array.make n 0 in
  let mf = Array.make n 0 in
  let mt = Array.make n 0 in
  for i = 0 to n - 1 do
    let c = cards.(i) in
    let pos = Buffer.length buf in
    line_start.(i) <- pos;
    Buffer.add_string buf (pad_field11 c.f1);
    Buffer.add_string buf (pad_field11 c.f2);
    Buffer.add_string buf (pad_field11 c.f3);
    Buffer.add_string buf (pad_field11 c.f4);
    Buffer.add_string buf (pad_field11 c.f5);
    Buffer.add_string buf (pad_field11 c.f6);
    line_end.(i) <- Buffer.length buf;
    mat.(i) <- c.mat;
    mf.(i) <- c.mf;
    mt.(i) <- c.mt
  done;
  { text = Buffer.contents buf; line_start; line_end; mat; mf; mt }
;;

(** Parses one ENDF CONT header directly from [tape] line [idx]. Uses zero-alloc fast
    paths for standard 11-column float/int fields and falls back per-field only on rare
    Fortran/edge formatting. *)
let parse_cont_tape (t : tape) (idx : int) : (cont, E.t) result =
  let text = t.text in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller guarantees [0 <= idx < tape_length t], and all five [tape] arrays
     share identical length [tape_length t]. *)
  let a = Array.unsafe_get t.line_start idx in
  let b = Array.unsafe_get t.line_end idx in
  let c1_u = parse_float_field_fast text a b 0 in
  let c2_u = parse_float_field_fast text a b 1 in
  let l1 = parse_int_field_fast text a b 2 in
  let l2 = parse_int_field_fast text a b 3 in
  let n1 = parse_int_field_fast text a b 4 in
  let n2 = parse_int_field_fast text a b 5 in
  if (not (F.is_nan c1_u))
     && (not (F.is_nan c2_u))
     && l1 <> int_field_defer
     && l2 <> int_field_defer
     && n1 <> int_field_defer
     && n2 <> int_field_defer
  then
    Ok
      { c1 = F.to_float c1_u
      ; c2 = F.to_float c2_u
      ; l1
      ; l2
      ; n1
      ; n2
      ; mat = Array.unsafe_get t.mat idx
      ; mf = Array.unsafe_get t.mf idx
      ; mt = Array.unsafe_get t.mt idx
      }
    (* ------------------------------- UNSAFE ------------------------------- *)
  else (
    let c1_r =
      if F.is_nan c1_u then parse_float_field_slow text a b 0 else Ok (F.to_float c1_u)
    in
    let c2_r =
      if F.is_nan c2_u then parse_float_field_slow text a b 1 else Ok (F.to_float c2_u)
    in
    let int_r col v =
      if v <> int_field_defer then Ok v else parse_int_field_slow text a b col
    in
    match c1_r, c2_r, int_r 2 l1, int_r 3 l2, int_r 4 n1, int_r 5 n2 with
    | Ok c1, Ok c2, Ok l1, Ok l2, Ok n1, Ok n2 ->
      Ok { c1; c2; l1; l2; n1; n2; mat = t.mat.(idx); mf = t.mf.(idx); mt = t.mt.(idx) }
    | Error e, _, _, _, _, _
    | _, Error e, _, _, _, _
    | _, _, Error e, _, _, _
    | _, _, _, Error e, _, _
    | _, _, _, _, Error e, _
    | _, _, _, _, _, Error e -> Error e)
;;

(** Shared LIST body parser: reads [n1] floats from [n_cards] cards starting at [idx + 1]
    into [dst.(0 .. n1 - 1)], zeroing [k < skip_first] (e.g. Hollerith title words). *)
let read_list_tape_into
  ~skip_first
  ~dst
  (t : tape)
  (idx : int)
  ~(n_cards : int)
  ~(n1 : int)
  : E.t option
  =
  let text = t.text in
  let ls = t.line_start in
  let le = t.line_end in
  let mutable err = None in
  let mutable k = 0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller checks [idx + 1 + n_cards <= tape_length t] and
     [Array.length dst >= n1], so [card_idx] and [k < n1] are in bounds. *)
  for row = 0 to n_cards - 1 do
    if Option.is_none err
    then (
      let card_idx = idx + 1 + row in
      let a = Array.unsafe_get ls card_idx in
      let b = Array.unsafe_get le card_idx in
      for col = 0 to 5 do
        if k < n1 && Option.is_none err
        then
          if k < skip_first
          then (
            Array.unsafe_set dst k 0.0;
            k <- k + 1)
          else if store_float_field_fast text a b col dst k
          then k <- k + 1
          else (
            match parse_float_field_slow text a b col with
            | Ok v ->
              Array.unsafe_set dst k v;
              k <- k + 1
            | Error e -> err <- Some e)
      done)
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  err
;;

(** Reads an ENDF LIST record directly into reusable caller scratch array [buf], growing
    geometrically if [n1 > Array.length buf]. Avoids allocating per-card [float] arrays on
    large GENDF tapes; returns [(head, dst, len, next_idx)]. *)
let read_list_tape_reuse ?(skip_first = 0) ~(buf : float array) (t : tape) (idx : int)
  : (cont * float array * int * int, E.t) result
  =
  let n_cards_total = Array.length t.line_start in
  if idx < 0 || idx >= n_cards_total
  then Error E.Unexpected_eof_list_header
  else (
    match parse_cont_tape t idx with
    | Error _ as e -> e
    | Ok head ->
      let n1 = head.n1 in
      if n1 < 0
      then err_negative_list_npl n1
      else (
        let n_cards = (n1 + 5) / 6 in
        if idx + 1 + n_cards > n_cards_total
        then err_truncated_list ~need:n_cards ~left:(n_cards_total - idx - 1)
        else (
          let dst =
            if Array.length buf >= n1
            then buf
            else Array.make (max n1 (Array.length buf * 2)) 0.0
          in
          match read_list_tape_into ~skip_first ~dst t idx ~n_cards ~n1 with
          | Some e -> Error e
          | None -> Ok (head, dst, n1, idx + 1 + n_cards))))
;;

(** Allocates a fresh [list_rec] from [tape] starting at [idx]. Prefer
    [read_list_tape_reuse] inside inner loops over large tapes. *)
let read_list_tape ?(skip_first = 0) (t : tape) (idx : int) : (list_rec * int, E.t) result
  =
  let n_cards_total = Array.length t.line_start in
  if idx < 0 || idx >= n_cards_total
  then Error E.Unexpected_eof_list_header
  else (
    match parse_cont_tape t idx with
    | Error _ as e -> e
    | Ok head ->
      let n1 = head.n1 in
      if n1 < 0
      then err_negative_list_npl n1
      else (
        let n_cards = (n1 + 5) / 6 in
        if idx + 1 + n_cards > n_cards_total
        then err_truncated_list ~need:n_cards ~left:(n_cards_total - idx - 1)
        else (
          let values = Array.make n1 0.0 in
          match read_list_tape_into ~skip_first ~dst:values t idx ~n_cards ~n1 with
          | Some e -> Error e
          | None -> Ok ({ head; values }, idx + 1 + n_cards))))
;;

let collect_mat_liso_tape (t : tape) : (int, int) Hashtbl.t =
  let n = tape_length t in
  let tbl = Hashtbl.create 16 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: [0 <= i < n = tape_length t] and the inner check guards [i + 1 < n]; all tag
     arrays share length [n]. *)
  for i = 0 to n - 1 do
    let mat = Array.unsafe_get t.mat i in
    let mf = Array.unsafe_get t.mf i in
    let mt = Array.unsafe_get t.mt i in
    if mat > 0 && mf = 1 && mt = 451 && not (Hashtbl.mem tbl mat)
    then (
      if i + 1 < n
         && Array.unsafe_get t.mat (i + 1) = mat
         && Array.unsafe_get t.mf (i + 1) = 1
         && Array.unsafe_get t.mt (i + 1) = 451
      then (
        match parse_cont_tape t (i + 1) with
        | Ok h2 when h2.l2 >= 0 && h2.l2 <= 9 -> Hashtbl.replace tbl mat h2.l2
        | _ -> ()))
    else if mat > 0 && mf = 8 && mt = 457 && not (Hashtbl.mem tbl mat)
    then (
      match parse_cont_tape t i with
      | Ok h when h.l2 >= 0 && h.l2 <= 9 -> Hashtbl.replace tbl mat h.l2
      | _ -> ())
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  tbl
;;
