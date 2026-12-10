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

(** Reference ENDF/Fortran float parser: normalizes the exponent marker ([D] and the
    implicit [+]/[-] exponent of [1.234567+5]) and defers to [float_of_string]. It is the
    fallback of [parse_endf_float] and the oracle of its property test. *)
let parse_endf_float_reference (raw : string) : (float, string) result =
  let s = String.trim raw in
  if s = ""
  then Ok 0.0
  else (
    let len = String.length s in
    let buf = Buffer.create (len + 2) in
    let exp_inserted = ref false in
    for i = 0 to len - 1 do
      let c = s.[i] in
      if c = 'd' || c = 'D'
      then (
        Buffer.add_char buf 'e';
        exp_inserted := true)
      else if (c = '+' || c = '-') && i > 0 && not !exp_inserted
      then (
        let prev = s.[i - 1] in
        if prev <> 'e' && prev <> 'E' && prev <> 'd' && prev <> 'D'
        then (
          Buffer.add_char buf 'e';
          exp_inserted := true);
        Buffer.add_char buf c)
      else Buffer.add_char buf c
    done;
    let normalized = Buffer.contents buf in
    match float_of_string_opt normalized with
    | Some v when Float.is_finite v -> Ok v
    | _ -> Error (Printf.sprintf "invalid ENDF float %S (normalized %S)" raw normalized))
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
let parse_endf_float (raw : string) : (float, string) result =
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

(** [parse_endf_float raw] written to [dst.(k)]: [None] on success, [Some msg] with the
    reference parser's error otherwise. Allocation-free on the fast path. *)
let parse_endf_float_into (raw : string) (dst : float array) (k : int) : string option =
  if store_endf_float_fast raw dst k
  then None
  else (
    match parse_endf_float_reference raw with
    | Ok v ->
      dst.(k) <- v;
      None
    | Error msg -> Some msg)
;;

let parse_endf_int (raw : string) : (int, string) result =
  let s = String.trim raw in
  if s = ""
  then Ok 0
  else (
    match int_of_string_opt s with
    | Some v -> Ok v
    | None -> Error (Printf.sprintf "invalid ENDF integer %S" raw))
;;

let pad_card_line line =
  let len = String.length line in
  let clean =
    if len > 0 && line.[len - 1] = '\r' then String.sub line 0 (len - 1) else line
  in
  let clen = String.length clean in
  if clen >= 80 then clean else clean ^ String.make (80 - clen) ' '
;;

let parse_card line : (card, string) result =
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
  | Error e, _, _ | _, Error e, _ | _, _, Error e ->
    Error (Printf.sprintf "malformed MAT/MF/MT on line %S: %s" line e)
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
let parse_card_in (text : string) (a : int) (b : int) : (card, string) result =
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
        Error
          (Printf.sprintf
             "malformed MAT/MF/MT on line %S: %s"
             (String.sub text a (b - a))
             e)))
;;

(** Splits [text] into ENDF cards, skipping blank lines. Lines are scanned in place (no
    intermediate line list), with the same cards and first error as parsing each line of
    [String.split_on_char '\n' text] through [parse_card]. Cards accumulate in a young
    list, which is cheaper than storing young cards into a preallocated (major-heap) array
    behind the write barrier. *)
let read_cards (text : string) : (card array, string) result =
  let n = String.length text in
  let mutable acc = [] in
  let mutable err = None in
  let mutable start = 0 in
  while Option.is_none err && start <= n do
    let stop =
      match String.index_from_opt text start '\n' with
      | Some k -> k
      | None -> n
    in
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

let parse_cont (c : card) : (cont, string) result =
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

let card_floats (c : card) = [| c.f1; c.f2; c.f3; c.f4; c.f5; c.f6 |]

(** Float field [col] ([0 .. 5]) of card [c] (no allocation). *)
let[@inline] card_field (c : card) (col : int) : string =
  match col with
  | 0 -> c.f1
  | 1 -> c.f2
  | 2 -> c.f3
  | 3 -> c.f4
  | 4 -> c.f5
  | _ -> c.f6
;;

let read_list (cards : card array) (idx : int) : (list_rec * int, string) result =
  if idx < 0 || idx >= Array.length cards
  then Error "unexpected EOF reading ENDF LIST header"
  else (
    match parse_cont cards.(idx) with
    | Error _ as e -> e
    | Ok head ->
      let n1 = head.n1 in
      if n1 < 0
      then Error (Printf.sprintf "negative LIST NPL=%d" n1)
      else (
        let n_cards = (n1 + 5) / 6 in
        if idx + 1 + n_cards > Array.length cards
        then
          Error
            (Printf.sprintf
               "truncated ENDF LIST (need %d data cards, only %d left)"
               n_cards
               (Array.length cards - idx - 1))
        else (
          let values = Array.make n1 0.0 in
          let mutable err = None in
          let mutable k = 0 in
          for row = 0 to n_cards - 1 do
            if Option.is_none err
            then (
              let c = cards.(idx + 1 + row) in
              for col = 0 to 5 do
                if k < n1 && Option.is_none err
                then (
                  match parse_endf_float_into (card_field c col) values k with
                  | None -> k <- k + 1
                  | Some msg -> err <- Some msg)
              done)
          done;
          match err with
          | Some msg -> Error msg
          | None -> Ok ({ head; values }, idx + 1 + n_cards))))
;;

let za_liso_to_nuclide_id ~za ~liso =
  if za <= 0
  then Error (Printf.sprintf "invalid non-positive ZA=%d" za)
  else (
    let z = za / 1000 in
    let a = za mod 1000 in
    Nuclide_id.make ~z ~a ~isomer:liso)
;;

(** Build MAT -> LISO map from MF=1/MT=451 (Card 2 L2) or MF=8/MT=457 (HEAD L2) present on
    the same ENDF tape so metastable actinides (e.g. Am-242m) retain their isomer state. *)
let collect_mat_liso (cards : card array) : (int, int) Hashtbl.t =
  let n = Array.length cards in
  let tbl = Hashtbl.create 16 in
  for i = 0 to n - 1 do
    let c = cards.(i) in
    if c.mat > 0 && c.mf = 1 && c.mt = 451 && not (Hashtbl.mem tbl c.mat)
    then (
      if i + 1 < n
         && cards.(i + 1).mat = c.mat
         && cards.(i + 1).mf = 1
         && cards.(i + 1).mt = 451
      then (
        match parse_cont cards.(i + 1) with
        | Ok h2 when h2.l2 >= 0 && h2.l2 <= 9 -> Hashtbl.replace tbl c.mat h2.l2
        | _ -> ()))
    else if c.mat > 0 && c.mf = 8 && c.mt = 457 && not (Hashtbl.mem tbl c.mat)
    then (
      match parse_cont c with
      | Ok h when h.l2 >= 0 && h.l2 <= 9 -> Hashtbl.replace tbl c.mat h.l2
      | _ -> ())
  done;
  tbl
;;
