let chi_mt = 1018

type cov_block =
  { mt : int
  ; mt1 : int
  ; mat1 : int
  ; matrix : float array
  }

type tape =
  { mat : int
  ; za : int
  ; awr : float
  ; temp_k : float
  ; num_groups : int
  ; energy_bounds_ev : float array
  ; xs_by_mt : (int * float array) list
  ; chi : float array option
  ; blocks : cov_block list
  ; other_material_blocks : int
  ; warnings : string list
  }

let ( let* ) r f =
  match r with
  | Ok x -> f x
  | Error _ as e -> e
;;

let same_section (a : Endf_record.card) (b : Endf_record.card) =
  a.mat = b.mat && a.mf = b.mf && a.mt = b.mt
;;

(** Index of the first card after the section that card [i] belongs to. *)
let section_end (cards : Endf_record.card array) i =
  let n = Array.length cards in
  let rec go j = if j < n && same_section cards.(j) cards.(i) then go (j + 1) else j in
  go i
;;

let label (c : Endf_record.card) = Printf.sprintf "MAT %d MF%d/MT%d" c.mat c.mf c.mt

(** The LIST record whose header is card [i], every card of which must belong to the
    section of card [i] (a short count would otherwise read the next section). *)
let read_section_list (cards : Endf_record.card array) i =
  let* lr, next = Endf_record.read_list cards i in
  let rec check j =
    if j >= next
    then Ok (lr, next)
    else if same_section cards.(j) cards.(i)
    then check (j + 1)
    else
      Error
        (Printf.sprintf
           "%s: LIST of %d values runs into %s"
           (label cards.(i))
           lr.head.n1
           (label cards.(j)))
  in
  check i
;;

(** A group vector LIST (MF3 or MF5) of exactly [ngn] values, reversed to Atome order. *)
let read_group_vector (cards : Endf_record.card array) i ~ngn =
  let* lr, next = read_section_list cards i in
  if lr.head.n1 <> ngn || Array.length lr.values <> ngn
  then
    Error
      (Printf.sprintf
         "%s: %d group values, expected NGN=%d"
         (label cards.(i))
         lr.head.n1
         ngn)
  else Ok (Array.init ngn (fun g -> lr.values.(ngn - 1 - g)), next)
;;

type header =
  { h_mat : int
  ; h_za : int
  ; h_awr : float
  ; h_temp : float
  ; h_ngn : int
  ; h_bounds : float array
  }

(** MF1/MT451: HEAD then LIST [TEMPIN, 0, NGN, 0, NGN+1, 0] + ascending bounds. *)
let read_mf1 (cards : Endf_record.card array) i =
  let n = Array.length cards in
  let* head = Endf_record.parse_cont cards.(i) in
  if i + 1 >= n || not (same_section cards.(i + 1) cards.(i))
  then Error (Printf.sprintf "%s: truncated group-structure record" (label cards.(i)))
  else
    let* lr, next = read_section_list cards (i + 1) in
    let ngn = lr.head.l1 in
    let za = int_of_float (Float.round head.c1) in
    if ngn <= 0
    then Error (Printf.sprintf "%s: invalid NGN=%d" (label cards.(i)) ngn)
    else if lr.head.n1 <> ngn + 1 || Array.length lr.values <> ngn + 1
    then
      Error
        (Printf.sprintf
           "%s: %d group bounds, expected NGN+1=%d"
           (label cards.(i))
           lr.head.n1
           (ngn + 1))
    else if za <= 0 || not (Float.is_finite head.c2 && head.c2 > 0.0)
    then Error (Printf.sprintf "%s: invalid ZA=%d / AWR=%g" (label cards.(i)) za head.c2)
    else (
      let asc = lr.values in
      let ascending = ref (asc.(0) >= 0.0) in
      for k = 0 to ngn - 1 do
        if not (asc.(k) < asc.(k + 1)) then ascending := false
      done;
      if not !ascending
      then
        Error
          (Printf.sprintf
             "%s: group bounds are not strictly ascending and non-negative"
             (label cards.(i)))
      else
        Ok
          ( { h_mat = cards.(i).mat
            ; h_za = za
            ; h_awr = head.c2
            ; h_temp = lr.head.c1
            ; h_ngn = ngn
            ; h_bounds = Array.init (ngn + 1) (fun k -> asc.(ngn - k))
            }
          , next ))
;;

(** Row LIST records of one partner matrix, starting at card [j0], until row IG = NGN.
    Returns the dense matrix in Atome group order and the index after the last row. *)
let read_rows (cards : Endf_record.card array) j0 ~(sec : Endf_record.card) ~ngn ~what =
  let n = Array.length cards in
  let matrix = Array.make (ngn * ngn) 0.0 in
  let rec row j last_ig =
    if j >= n || not (same_section cards.(j) sec)
    then
      Error
        (Printf.sprintf
           "%s %s: covariance matrix not closed by row IG=NGN=%d"
           (label sec)
           what
           ngn)
    else
      let* lr, next = read_section_list cards j in
      let ng2 = lr.head.l1 in
      let ig2lo = lr.head.l2 in
      let npl = lr.head.n1 in
      let ig = lr.head.n2 in
      if npl < 1 || ng2 <> npl
      then
        Error
          (Printf.sprintf
             "%s %s: row IG=%d has NG2=%d but NPL=%d"
             (label sec)
             what
             ig
             ng2
             npl)
      else if ig <= last_ig || ig > ngn
      then
        Error
          (Printf.sprintf
             "%s %s: row IG=%d out of order (previous %d, NGN=%d)"
             (label sec)
             what
             ig
             last_ig
             ngn)
      else if ig2lo < 1 || ig2lo + npl - 1 > ngn
      then
        Error
          (Printf.sprintf
             "%s %s: row IG=%d columns %d..%d outside 1..%d"
             (label sec)
             what
             ig
             ig2lo
             (ig2lo + npl - 1)
             ngn)
      else (
        let r = ngn - ig in
        for k = 0 to npl - 1 do
          let ig2 = ig2lo + k in
          matrix.((r * ngn) + (ngn - ig2)) <- lr.values.(k)
        done;
        if ig = ngn then Ok (matrix, next) else row next ig)
  in
  row j0 0
;;

(** One MF33 or MF35 section (card [i] is its HEAD): the kept partner blocks, the number
    of skipped other-material partners, warnings, and the index after the section. *)
let read_cov_section (cards : Endf_record.card array) i ~ngn ~mat =
  let n = Array.length cards in
  let sec = cards.(i) in
  let* head = Endf_record.parse_cont sec in
  let nk = head.n2 in
  let code mt_raw = if sec.mf = 35 && mt_raw = 18 then chi_mt else mt_raw in
  let mt = code sec.mt in
  if nk < 0
  then Error (Printf.sprintf "%s: negative NK=%d" (label sec) nk)
  else (
    let rec partners k j blocks n_other warnings =
      if k = nk
      then
        if j < n && same_section cards.(j) sec
        then
          Error
            (Printf.sprintf
               "%s: records follow the NK=%d partner subsections"
               (label sec)
               nk)
        else Ok (List.rev blocks, n_other, List.rev warnings, j)
      else if j >= n || not (same_section cards.(j) sec)
      then
        Error
          (Printf.sprintf
             "%s: partner subsection %d of NK=%d missing"
             (label sec)
             (k + 1)
             nk)
      else
        let* sub = Endf_record.parse_cont cards.(j) in
        let mat1 = sub.l1 in
        let mt1_raw = sub.l2 in
        if sub.n2 <> ngn
        then
          Error
            (Printf.sprintf
               "%s: partner MAT1=%d MT1=%d has NGN=%d, expected %d"
               (label sec)
               mat1
               mt1_raw
               sub.n2
               ngn)
        else (
          let what = Printf.sprintf "partner MAT1=%d MT1=%d" mat1 mt1_raw in
          let* matrix, next = read_rows cards (j + 1) ~sec ~ngn ~what in
          if mat1 <> 0 && mat1 <> mat
          then
            partners
              (k + 1)
              next
              blocks
              (n_other + 1)
              (Printf.sprintf "%s: skipped %s (other material)" (label sec) what
               :: warnings)
          else if sec.mf = 35 && mt1_raw <> 18
          then
            partners
              (k + 1)
              next
              blocks
              n_other
              (Printf.sprintf "%s: skipped %s (not a fission spectrum)" (label sec) what
               :: warnings)
          else
            partners
              (k + 1)
              next
              ({ mt; mt1 = code mt1_raw; mat1 = 0; matrix } :: blocks)
              n_other
              warnings)
    in
    partners 0 (i + 1) [] 0 [])
;;

let parse_cards (cards : Endf_record.card array) : (tape, string) result =
  let n = Array.length cards in
  let hdr = ref None in
  let xs = ref [] in
  let chi = ref None in
  let blocks = ref [] in
  let seen_blocks : (int * int, unit) Hashtbl.t = Hashtbl.create 64 in
  let n_other = ref 0 in
  let warnings = ref [] in
  let err = ref None in
  let i = ref 0 in
  let fail msg = err := Some msg in
  while Option.is_none !err && !i < n do
    let c = cards.(!i) in
    if c.mat <= 0 || c.mf = 0 || c.mt = 0
    then (* TPID, SEND, FEND, MEND or TEND *)
      incr i
    else (
      match !hdr with
      | Some h when c.mat <> h.h_mat ->
        fail
          (Printf.sprintf
             "ERRORR tape holds a second material (MAT %d after MAT %d); one material \
              per tape is supported"
             c.mat
             h.h_mat)
      | None when not (c.mf = 1 && c.mt = 451) ->
        fail (Printf.sprintf "%s precedes the MF1/MT451 group structure" (label c))
      | None ->
        (match read_mf1 cards !i with
         | Error msg -> fail msg
         | Ok (h, next) ->
           hdr := Some h;
           i := next)
      | Some h ->
        let ngn = h.h_ngn in
        (match c.mf, c.mt with
         | 1, 451 -> fail (Printf.sprintf "%s: duplicate group structure" (label c))
         | 3, mt ->
           if List.mem_assoc mt !xs
           then fail (Printf.sprintf "%s: duplicate section" (label c))
           else (
             match read_group_vector cards !i ~ngn with
             | Error msg -> fail msg
             | Ok (v, next) ->
               xs := (mt, v) :: !xs;
               i := next)
         | 5, 18 ->
           if Option.is_some !chi
           then fail (Printf.sprintf "%s: duplicate section" (label c))
           else (
             match read_group_vector cards !i ~ngn with
             | Error msg -> fail msg
             | Ok (v, next) ->
               chi := Some v;
               i := next)
         | 33, _ | 35, 18 ->
           (match read_cov_section cards !i ~ngn ~mat:h.h_mat with
            | Error msg -> fail msg
            | Ok (bl, other, ws, next) ->
              List.iter
                (fun (b : cov_block) ->
                  if Hashtbl.mem seen_blocks (b.mt, b.mt1)
                  then
                    fail
                      (Printf.sprintf
                         "%s: duplicate covariance block (MT %d, MT1 %d)"
                         (label c)
                         b.mt
                         b.mt1)
                  else Hashtbl.replace seen_blocks (b.mt, b.mt1) ())
                bl;
              blocks := List.rev_append bl !blocks;
              n_other := !n_other + other;
              warnings := List.rev_append ws !warnings;
              i := next)
         | _ ->
           warnings
           := Printf.sprintf "%s: section skipped (not used by Atome)" (label c)
              :: !warnings;
           i := section_end cards !i))
  done;
  match !err, !hdr with
  | Some msg, _ -> Error msg
  | None, None ->
    Error "no MF1/MT451 record: empty tape or not an NJOY ERRORR output tape"
  | None, Some h ->
    Ok
      { mat = h.h_mat
      ; za = h.h_za
      ; awr = h.h_awr
      ; temp_k = h.h_temp
      ; num_groups = h.h_ngn
      ; energy_bounds_ev = h.h_bounds
      ; xs_by_mt = List.rev !xs
      ; chi = !chi
      ; blocks = List.rev !blocks
      ; other_material_blocks = !n_other
      ; warnings = List.rev !warnings
      }
;;

let parse_string s =
  match Endf_record.read_cards s with
  | Error _ as e -> e
  | Ok cards -> parse_cards cards
;;

let parse_file path = parse_string (Endf_record.read_file_string path)
