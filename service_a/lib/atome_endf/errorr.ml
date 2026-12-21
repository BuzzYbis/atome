(* SPDX-License-Identifier: MIT *)

module F = Stdlib_upstream_compatible.Float_u
module E = Atome_error.Errorr

(* - constants section - *)

(** Synthetic reaction code identifying the MF35/MT18 prompt fission spectrum covariance
    block (distinct from standard MF33 MT codes). *)
let chi_mt = 1018

(* - types section - *)

type cov_block =
  { mt : int
  ; mt1 : int
  ; mat1 : int
  ; matrix : float array
  }

(** Why a covariance partner block was skipped. *)
type skip_reason =
  | Other_material
  | Not_fission_spectrum

(** One skipped ERRORR block or section, located by the MAT / MF / MT of its section. *)
type warning =
  | Skipped_partner of
      { mat : int
      ; mf : int
      ; mt : int
      ; mat1 : int
      ; mt1 : int
      ; reason : skip_reason
      }
  | Section_skipped of
      { mat : int
      ; mf : int
      ; mt : int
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
  ; warnings : warning list
  }

(* - internal helpers section - *)

let section_of (t : Endf_record.tape) i : E.section =
  { mat = t.mat.(i); mf = t.mf.(i); mt = t.mt.(i) }
;;

let[@cold] err_endf e : ('a, E.t) result = Error (E.Endf_error e)

let ( let* ) r f =
  match r with
  | Ok x -> f x
  | Error _ as e -> e
;;

let ( let*? ) r f =
  match r with
  | Ok x -> f x
  | Error e -> err_endf e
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

(** The LIST record whose header is card [i], every card of which must belong to the
    section of card [i] (a short count would otherwise read the next section). *)
let read_section_list (t : Endf_record.tape) i =
  let*? lr, next = Endf_record.read_list_tape t i in
  let rec check j =
    if j >= next
    then Ok (lr, next)
    else if same_section t j i
    then check (j + 1)
    else
      Error
        (E.List_runs_into_next_section
           { section = section_of t i; npl = lr.head.n1; next = section_of t j })
  in
  check i
;;

let read_section_list_reuse ~(buf : float array) (t : Endf_record.tape) i =
  let*? head, vals, n1, next = Endf_record.read_list_tape_reuse ~buf t i in
  let rec check j =
    if j >= next
    then Ok (head, vals, n1, next)
    else if same_section t j i
    then check (j + 1)
    else
      Error
        (E.List_runs_into_next_section
           { section = section_of t i; npl = head.n1; next = section_of t j })
  in
  check i
;;

(** A group vector LIST (MF3 or MF5) of exactly [ngn] values, reversed to Atome order. *)
let read_group_vector (t : Endf_record.tape) i ~ngn =
  let* lr, next = read_section_list t i in
  if lr.head.n1 <> ngn || Array.length lr.values <> ngn
  then
    Error
      (E.Group_count_mismatch
         { section = section_of t i; got = lr.head.n1; expected = ngn })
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
  let*? head = Endf_record.parse_cont_tape t i in
  if i + 1 >= n || not (same_section t (i + 1) i)
  then Error (E.Truncated_group_structure (section_of t i))
  else
    let* lr, next = read_section_list t (i + 1) in
    let ngn = lr.head.l1 in
    let za = int_of_float (Float.round head.c1) in
    if ngn <= 0
    then Error (E.Invalid_ngn { section = section_of t i; ngn })
    else if lr.head.n1 <> ngn + 1 || Array.length lr.values <> ngn + 1
    then
      Error
        (E.Bounds_count_mismatch
           { section = section_of t i; got = lr.head.n1; expected = ngn + 1 })
    else if za <= 0 || not (head.c2 > 0.0 && head.c2 < Float.infinity)
    then
      Error (E.Invalid_za_awr { section = section_of t i; za; awr = F.of_float head.c2 })
    else (
      let asc = lr.values in
      let mutable ascending = asc.(0) >= 0.0 && asc.(ngn) < Float.infinity in
      for k = 0 to ngn - 1 do
        if not (asc.(k) < asc.(k + 1)) then ascending <- false
      done;
      if not ascending
      then Error (E.Non_ascending_group_bounds (section_of t i))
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
    When [keep = false], validates rows without allocating a dense [ngn * ngn] matrix.
    Threads [row_buf] through so callers reuse one scratch buffer across partners. *)
let read_rows (t : Endf_record.tape) j0 ~(sec_idx : int) ~ngn ~mat1 ~mt1 ~keep ~row_buf =
  let n = Endf_record.tape_length t in
  let matrix = if keep then Array.make (ngn * ngn) 0.0 else [||] in
  let rec row j last_ig row_buf =
    if j >= n || not (same_section t j sec_idx)
    then
      Error
        (E.Unclosed_covariance_matrix { section = section_of t sec_idx; mat1; mt1; ngn })
    else
      let* head, vals, _n1, next = read_section_list_reuse ~buf:row_buf t j in
      let ng2 = head.l1 in
      let ig2lo = head.l2 in
      let npl = head.n1 in
      let ig = head.n2 in
      if npl < 1 || ng2 <> npl
      then
        Error
          (E.Row_ng2_mismatch { section = section_of t sec_idx; mat1; mt1; ig; ng2; npl })
      else if ig <= last_ig || ig > ngn
      then
        Error
          (E.Row_out_of_order
             { section = section_of t sec_idx; mat1; mt1; ig; prev_ig = last_ig; ngn })
      else if ig2lo < 1 || ig2lo + npl - 1 > ngn
      then
        Error
          (E.Row_columns_out_of_range
             { section = section_of t sec_idx
             ; mat1
             ; mt1
             ; ig
             ; col_lo = ig2lo
             ; col_hi = ig2lo + npl - 1
             ; ngn
             })
      else (
        if keep
        then (
          (* Reverses both row [ig] and column [ig2] from NJOY ascending to Atome
             descending energy order while threading [vals] back as scratch. *)
          let r = ngn - ig in
          let row_off = r * ngn in
          (* ---------------------------- UNSAFE ---------------------------- *)
          (* SAFETY: [1 <= ig <= ngn], [1 <= ig2lo], and [ig2lo + npl - 1 <= ngn] are
             verified above, [Array.length matrix = ngn * ngn], and [vals] holds at least
             [npl] elements from [read_list_tape_reuse]. *)
          for k = 0 to npl - 1 do
            let ig2 = ig2lo + k in
            Array.unsafe_set matrix (row_off + (ngn - ig2)) (Array.unsafe_get vals k)
          done
          (* ---------------------------- UNSAFE ---------------------------- *));
        if ig = ngn then Ok (matrix, next, vals) else row next ig vals)
  in
  row j0 0 row_buf
;;

(** One MF33 or MF35 section (card [i] is its HEAD): the kept partner blocks, the number
    of skipped other-material partners, warnings, and the index after the section. *)
let read_cov_section (t : Endf_record.tape) i ~ngn ~mat =
  let n = Endf_record.tape_length t in
  let sec_mf = t.mf.(i) in
  let sec_mt = t.mt.(i) in
  let*? head = Endf_record.parse_cont_tape t i in
  let nk = head.n2 in
  let code mt_raw = if sec_mf = 35 && mt_raw = 18 then chi_mt else mt_raw in
  let mt = code sec_mt in
  if nk < 0
  then Error (E.Negative_nk { section = section_of t i; nk })
  else (
    let rec partners k j blocks n_other warnings row_buf =
      if k = nk
      then
        if j < n && same_section t j i
        then Error (E.Trailing_records_after_partners { section = section_of t i; nk })
        else Ok (List.rev blocks, n_other, List.rev warnings, j)
      else if j >= n || not (same_section t j i)
      then
        Error
          (E.Missing_partner_subsection { section = section_of t i; index = k + 1; nk })
      else
        let*? sub = Endf_record.parse_cont_tape t j in
        let mat1 = sub.l1 in
        let mt1_raw = sub.l2 in
        if sub.n2 <> ngn
        then
          Error
            (E.Partner_ngn_mismatch
               { section = section_of t i
               ; mat1
               ; mt1 = mt1_raw
               ; got = sub.n2
               ; expected = ngn
               })
        else (
          let skip_other = mat1 <> 0 && mat1 <> mat in
          let skip_mf35 = (not skip_other) && sec_mf = 35 && mt1_raw <> 18 in
          let keep = (not skip_other) && not skip_mf35 in
          let* matrix, next, row_buf =
            read_rows t (j + 1) ~sec_idx:i ~ngn ~mat1 ~mt1:mt1_raw ~keep ~row_buf
          in
          if skip_other
          then
            partners
              (k + 1)
              next
              blocks
              (n_other + 1)
              (Skipped_partner
                 { mat = t.mat.(i)
                 ; mf = t.mf.(i)
                 ; mt = t.mt.(i)
                 ; mat1
                 ; mt1 = mt1_raw
                 ; reason = Other_material
                 }
               :: warnings)
              row_buf
          else if skip_mf35
          then
            partners
              (k + 1)
              next
              blocks
              n_other
              (Skipped_partner
                 { mat = t.mat.(i)
                 ; mf = t.mf.(i)
                 ; mt = t.mt.(i)
                 ; mat1
                 ; mt1 = mt1_raw
                 ; reason = Not_fission_spectrum
                 }
               :: warnings)
              row_buf
          else
            partners
              (k + 1)
              next
              ({ mt; mt1 = code mt1_raw; mat1 = 0; matrix } :: blocks)
              n_other
              warnings
              row_buf)
    in
    partners 0 (i + 1) [] 0 [] (Array.make ngn 0.0))
;;

(* - functions section - *)

let warning_to_string = function
  | Skipped_partner { mat; mf; mt; mat1; mt1; reason } ->
    Printf.sprintf
      "MAT %d MF%d/MT%d: skipped partner MAT1=%d MT1=%d (%s)"
      mat
      mf
      mt
      mat1
      mt1
      (match reason with
       | Other_material -> "other material"
       | Not_fission_spectrum -> "not a fission spectrum")
  | Section_skipped { mat; mf; mt } ->
    Printf.sprintf "MAT %d MF%d/MT%d: section skipped (not used by Atome)" mat mf mt
;;

(** Parses one NJOY ERRORR output [tape] into group grids, MF3/MF5 spectra, and kept
    same-material MF31/33/35 relative covariance blocks in Atome group order. *)
let parse_tape (t : Endf_record.tape) : (tape, E.t) result =
  let n = Endf_record.tape_length t in
  let mutable hdr = None in
  let mutable xs = [] in
  let mutable chi = None in
  let mutable blocks = [] in
  let seen_blocks : (int * int, unit) Hashtbl.t = Hashtbl.create 64 in
  let mutable n_other = 0 in
  let mutable warnings = [] in
  let mutable err = None in
  let mutable i = 0 in
  while Option.is_none err && i < n do
    let ci = i in
    let c_mat = t.mat.(ci) in
    let c_mf = t.mf.(ci) in
    let c_mt = t.mt.(ci) in
    if c_mat <= 0 || c_mf = 0 || c_mt = 0
    then (* TPID, SEND, FEND, MEND or TEND *)
      i <- i + 1
    else (
      match hdr with
      | Some h when c_mat <> h.h_mat ->
        err <- Some (E.Multiple_materials { mat = c_mat; prev_mat = h.h_mat })
      | None when not (c_mf = 1 && c_mt = 451) ->
        err <- Some (E.Section_before_mf1_mt451 (section_of t ci))
      | None ->
        (match read_mf1 t ci with
         | Error e -> err <- Some e
         | Ok (h, next) ->
           hdr <- Some h;
           i <- next)
      | Some h ->
        let ngn = h.h_ngn in
        (match c_mf, c_mt with
         | 1, 451 -> err <- Some (E.Duplicate_group_structure (section_of t ci))
         | 3, mt ->
           if List.mem_assoc mt xs
           then err <- Some (E.Duplicate_section (section_of t ci))
           else (
             match read_group_vector t ci ~ngn with
             | Error e -> err <- Some e
             | Ok (v, next) ->
               xs <- (mt, v) :: xs;
               i <- next)
         | 5, 18 ->
           if Option.is_some chi
           then err <- Some (E.Duplicate_section (section_of t ci))
           else (
             match read_group_vector t ci ~ngn with
             | Error e -> err <- Some e
             | Ok (v, next) ->
               chi <- Some v;
               i <- next)
         | 33, _ | 35, 18 ->
           (match read_cov_section t ci ~ngn ~mat:h.h_mat with
            | Error e -> err <- Some e
            | Ok (bl, other, ws, next) ->
              let dup_err =
                List.find_map
                  (fun (b : cov_block) ->
                    if Hashtbl.mem seen_blocks (b.mt, b.mt1)
                    then
                      Some
                        (E.Duplicate_cov_block
                           { section = section_of t ci; mt = b.mt; mt1 = b.mt1 })
                    else (
                      Hashtbl.replace seen_blocks (b.mt, b.mt1) ();
                      None))
                  bl
              in
              if Option.is_some dup_err
              then err <- dup_err
              else (
                blocks <- List.rev_append bl blocks;
                n_other <- n_other + other;
                warnings <- List.rev_append ws warnings;
                i <- next))
         | _ ->
           warnings
           <- Section_skipped { mat = t.mat.(ci); mf = t.mf.(ci); mt = t.mt.(ci) }
              :: warnings;
           i <- section_end t ci))
  done;
  match err, hdr with
  | Some e, _ -> Error e
  | None, None -> Error E.Missing_mf1_mt451
  | None, Some h ->
    Ok
      { mat = h.h_mat
      ; za = h.h_za
      ; awr = h.h_awr
      ; temp_k = h.h_temp
      ; num_groups = h.h_ngn
      ; energy_bounds_ev = h.h_bounds
      ; xs_by_mt = List.rev xs
      ; chi
      ; blocks = List.rev blocks
      ; other_material_blocks = n_other
      ; warnings = List.rev warnings
      }
;;

let parse_cards (cards : Endf_record.card array) : (tape, E.t) result =
  parse_tape (Endf_record.tape_of_cards cards)
;;

let parse_string s =
  match Endf_record.read_tape s with
  | Error e -> err_endf e
  | Ok tape -> parse_tape tape
;;

let parse_file path = parse_string (Endf_record.read_file_string path)
