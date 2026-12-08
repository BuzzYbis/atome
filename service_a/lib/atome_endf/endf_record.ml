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

let parse_endf_float (raw : string) : (float, string) result =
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

let read_cards (text : string) : (card array, string) result =
  let lines = String.split_on_char '\n' text in
  let rec loop acc = function
    | [] -> Ok (Array.of_list (List.rev acc))
    | line :: rest ->
      if String.trim line = ""
      then loop acc rest
      else (
        match parse_card line with
        | Ok c -> loop (c :: acc) rest
        | Error _ as e -> e)
  in
  loop [] lines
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
          let err = ref None in
          let k = ref 0 in
          for row = 0 to n_cards - 1 do
            if !err = None
            then (
              let fields = card_floats cards.(idx + 1 + row) in
              for col = 0 to 5 do
                if !k < n1 && !err = None
                then (
                  match parse_endf_float fields.(col) with
                  | Ok v ->
                    values.(!k) <- v;
                    incr k
                  | Error msg -> err := Some msg)
              done)
          done;
          match !err with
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
