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

let same_section (t : Endf_record.tape) a b =
  t.mat.(a) = t.mat.(b) && t.mf.(a) = t.mf.(b) && t.mt.(a) = t.mt.(b)
;;

(** Index of the first card after the section that card [i] belongs to. *)
let section_end (t : Endf_record.tape) i =
  let n = Endf_record.tape_length t in
  let rec go j = if j < n && same_section t j i then go (j + 1) else j in
  go i
;;

let label (t : Endf_record.tape) i =
  Printf.sprintf "MAT %d MF%d/MT%d" t.mat.(i) t.mf.(i) t.mt.(i)
;;

(** The LIST record whose header is card [i], every card of which must belong to the
    section of card [i] (a short count would otherwise read the next section). *)
let read_section_list (t : Endf_record.tape) i =
  let* lr, next = Endf_record.read_list_tape t i in
  let rec check j =
    if j >= next
    then Ok (lr, next)
    else if same_section t j i
    then check (j + 1)
    else
      Error
        (Printf.sprintf
           "%s: LIST of %d values runs into %s"
           (label t i)
           lr.head.n1
           (label t j))
  in
  check i
;;

let read_section_list_reuse ~(buf : float array) (t : Endf_record.tape) i =
  let* head, vals, n1, next = Endf_record.read_list_tape_reuse ~buf t i in
  let rec check j =
    if j >= next
    then Ok (head, vals, n1, next)
    else if same_section t j i
    then check (j + 1)
    else
      Error
        (Printf.sprintf
           "%s: LIST of %d values runs into %s"
           (label t i)
           head.n1
           (label t j))
  in
  check i
;;

(** A group vector LIST (MF3 or MF5) of exactly [ngn] values, reversed to Atome order. *)
let read_group_vector (t : Endf_record.tape) i ~ngn =
  let* lr, next = read_section_list t i in
  if lr.head.n1 <> ngn || Array.length lr.values <> ngn
  then
    Error
      (Printf.sprintf "%s: %d group values, expected NGN=%d" (label t i) lr.head.n1 ngn)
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
let read_mf1 (t : Endf_record.tape) i =
  let n = Endf_record.tape_length t in
  let* head = Endf_record.parse_cont_tape t i in
  if i + 1 >= n || not (same_section t (i + 1) i)
  then Error (Printf.sprintf "%s: truncated group-structure record" (label t i))
  else
    let* lr, next = read_section_list t (i + 1) in
    let ngn = lr.head.l1 in
    let za = int_of_float (Float.round head.c1) in
    if ngn <= 0
    then Error (Printf.sprintf "%s: invalid NGN=%d" (label t i) ngn)
    else if lr.head.n1 <> ngn + 1 || Array.length lr.values <> ngn + 1
    then
      Error
        (Printf.sprintf
           "%s: %d group bounds, expected NGN+1=%d"
           (label t i)
           lr.head.n1
           (ngn + 1))
    else if za <= 0 || not (Float.is_finite head.c2 && head.c2 > 0.0)
    then Error (Printf.sprintf "%s: invalid ZA=%d / AWR=%g" (label t i) za head.c2)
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
             (label t i))
      else
        Ok
          ( { h_mat = t.mat.(i)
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
let read_rows (t : Endf_record.tape) j0 ~(sec_idx : int) ~ngn ~what =
  let n = Endf_record.tape_length t in
  let matrix = Array.make (ngn * ngn) 0.0 in
  let row_buf = ref (Array.make ngn 0.0) in
  let rec row j last_ig =
    if j >= n || not (same_section t j sec_idx)
    then
      Error
        (Printf.sprintf
           "%s %s: covariance matrix not closed by row IG=NGN=%d"
           (label t sec_idx)
           what
           ngn)
    else
      let* head, vals, _n1, next = read_section_list_reuse ~buf:!row_buf t j in
      row_buf := vals;
      let ng2 = head.l1 in
      let ig2lo = head.l2 in
      let npl = head.n1 in
      let ig = head.n2 in
      if npl < 1 || ng2 <> npl
      then
        Error
          (Printf.sprintf
             "%s %s: row IG=%d has NG2=%d but NPL=%d"
             (label t sec_idx)
             what
             ig
             ng2
             npl)
      else if ig <= last_ig || ig > ngn
      then
        Error
          (Printf.sprintf
             "%s %s: row IG=%d out of order (previous %d, NGN=%d)"
             (label t sec_idx)
             what
             ig
             last_ig
             ngn)
      else if ig2lo < 1 || ig2lo + npl - 1 > ngn
      then
        Error
          (Printf.sprintf
             "%s %s: row IG=%d columns %d..%d outside 1..%d"
             (label t sec_idx)
             what
             ig
             ig2lo
             (ig2lo + npl - 1)
             ngn)
      else (
        let r = ngn - ig in
        let row_off = r * ngn in
        for k = 0 to npl - 1 do
          let ig2 = ig2lo + k in
          Array.unsafe_set matrix (row_off + (ngn - ig2)) (Array.unsafe_get vals k)
        done;
        if ig = ngn then Ok (matrix, next) else row next ig)
  in
  row j0 0
;;

(** One MF33 or MF35 section (card [i] is its HEAD): the kept partner blocks, the number
    of skipped other-material partners, warnings, and the index after the section. *)
let read_cov_section (t : Endf_record.tape) i ~ngn ~mat =
  let n = Endf_record.tape_length t in
  let sec_mf = t.mf.(i) in
  let sec_mt = t.mt.(i) in
  let* head = Endf_record.parse_cont_tape t i in
  let nk = head.n2 in
  let code mt_raw = if sec_mf = 35 && mt_raw = 18 then chi_mt else mt_raw in
  let mt = code sec_mt in
  if nk < 0
  then Error (Printf.sprintf "%s: negative NK=%d" (label t i) nk)
  else (
    let rec partners k j blocks n_other warnings =
      if k = nk
      then
        if j < n && same_section t j i
        then
          Error
            (Printf.sprintf
               "%s: records follow the NK=%d partner subsections"
               (label t i)
               nk)
        else Ok (List.rev blocks, n_other, List.rev warnings, j)
      else if j >= n || not (same_section t j i)
      then
        Error
          (Printf.sprintf
             "%s: partner subsection %d of NK=%d missing"
             (label t i)
             (k + 1)
             nk)
      else
        let* sub = Endf_record.parse_cont_tape t j in
        let mat1 = sub.l1 in
        let mt1_raw = sub.l2 in
        if sub.n2 <> ngn
        then
          Error
            (Printf.sprintf
               "%s: partner MAT1=%d MT1=%d has NGN=%d, expected %d"
               (label t i)
               mat1
               mt1_raw
               sub.n2
               ngn)
        else (
          let what = Printf.sprintf "partner MAT1=%d MT1=%d" mat1 mt1_raw in
          let* matrix, next = read_rows t (j + 1) ~sec_idx:i ~ngn ~what in
          if mat1 <> 0 && mat1 <> mat
          then
            partners
              (k + 1)
              next
              blocks
              (n_other + 1)
              (Printf.sprintf "%s: skipped %s (other material)" (label t i) what
               :: warnings)
          else if sec_mf = 35 && mt1_raw <> 18
          then
            partners
              (k + 1)
              next
              blocks
              n_other
              (Printf.sprintf "%s: skipped %s (not a fission spectrum)" (label t i) what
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

let parse_tape (t : Endf_record.tape) : (tape, string) result =
  let n = Endf_record.tape_length t in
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
    let ci = !i in
    let c_mat = t.mat.(ci) in
    let c_mf = t.mf.(ci) in
    let c_mt = t.mt.(ci) in
    if c_mat <= 0 || c_mf = 0 || c_mt = 0
    then (* TPID, SEND, FEND, MEND or TEND *)
      incr i
    else (
      match !hdr with
      | Some h when c_mat <> h.h_mat ->
        fail
          (Printf.sprintf
             "ERRORR tape holds a second material (MAT %d after MAT %d); one material \
              per tape is supported"
             c_mat
             h.h_mat)
      | None when not (c_mf = 1 && c_mt = 451) ->
        fail (Printf.sprintf "%s precedes the MF1/MT451 group structure" (label t ci))
      | None ->
        (match read_mf1 t ci with
         | Error msg -> fail msg
         | Ok (h, next) ->
           hdr := Some h;
           i := next)
      | Some h ->
        let ngn = h.h_ngn in
        (match c_mf, c_mt with
         | 1, 451 -> fail (Printf.sprintf "%s: duplicate group structure" (label t ci))
         | 3, mt ->
           if List.mem_assoc mt !xs
           then fail (Printf.sprintf "%s: duplicate section" (label t ci))
           else (
             match read_group_vector t ci ~ngn with
             | Error msg -> fail msg
             | Ok (v, next) ->
               xs := (mt, v) :: !xs;
               i := next)
         | 5, 18 ->
           if Option.is_some !chi
           then fail (Printf.sprintf "%s: duplicate section" (label t ci))
           else (
             match read_group_vector t ci ~ngn with
             | Error msg -> fail msg
             | Ok (v, next) ->
               chi := Some v;
               i := next)
         | 33, _ | 35, 18 ->
           (match read_cov_section t ci ~ngn ~mat:h.h_mat with
            | Error msg -> fail msg
            | Ok (bl, other, ws, next) ->
              List.iter
                (fun (b : cov_block) ->
                  if Hashtbl.mem seen_blocks (b.mt, b.mt1)
                  then
                    fail
                      (Printf.sprintf
                         "%s: duplicate covariance block (MT %d, MT1 %d)"
                         (label t ci)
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
           := Printf.sprintf "%s: section skipped (not used by Atome)" (label t ci)
              :: !warnings;
           i := section_end t ci))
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

let parse_cards (cards : Endf_record.card array) : (tape, string) result =
  parse_tape (Endf_record.tape_of_cards cards)
;;

let parse_string s =
  match Endf_record.read_tape s with
  | Error _ as e -> e
  | Ok tape -> parse_tape tape
;;

let parse_file path = parse_string (Endf_record.read_file_string path)
