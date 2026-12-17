open Atome_units
module E = Atome_error.Mf1_mt458

(* - Cold Error Builders ---------------------------------------------------- *)

let[@cold] err_insufficient_list_entries got : ('a, E.t) result =
  Error (E.Insufficient_list_entries got)
;;

let[@cold] err_endf e : ('a, E.t) result = Error (E.Endf_error e)

(* - Types ------------------------------------------------------------------ *)

type fission_energy =
  { zai : Nuclide_id.t
  ; awr : float
  ; e_fr : Units.ev Units.qty
  ; e_np : Units.ev Units.qty
  ; e_nd : Units.ev Units.qty
  ; e_gp : Units.ev Units.qty
  ; e_gd : Units.ev Units.qty
  ; e_b : Units.ev Units.qty
  ; e_nu : Units.ev Units.qty
  ; e_r : Units.ev Units.qty
  ; e_t : Units.ev Units.qty
  ; kappa_prompt : Units.ev Units.qty
  ; kappa_decay : Units.ev Units.qty
  }

let parse_tape (tape : Endf_record.tape) : (fission_energy list, E.t) result =
  let n = Endf_record.tape_length tape in
  let mat_liso = Endf_record.collect_mat_liso_tape tape in
  let rec loop i acc =
    if i >= n
    then Ok (List.rev acc)
    else (
      let mf = tape.mf.(i) in
      let mt = tape.mt.(i) in
      if mf = 1 && mt = 458
      then
        if i + 1 >= n
        then Error E.Truncated_section
        else (
          let mat = tape.mat.(i) in
          match Endf_record.parse_cont_tape tape i with
          | Error e -> err_endf e
          | Ok head ->
            let za = int_of_float (Float.round head.c1) in
            let liso =
              match Hashtbl.find_opt mat_liso mat with
              | Some m -> m
              | None -> 0
            in
            (match Endf_record.za_liso_to_nuclide_id ~za ~liso with
             | Error e -> err_endf e
             | Ok zai ->
               (match Endf_record.read_list_tape tape (i + 1) with
                | Error e -> err_endf e
                | Ok (lr, next_i) ->
                  if Array.length lr.values < 18
                  then err_insufficient_list_entries (Array.length lr.values)
                  else (
                    let v = lr.values in
                    let e_fr = v.(0) in
                    let e_np = v.(2) in
                    let e_nd = v.(4) in
                    let e_gp = v.(6) in
                    let e_gd = v.(8) in
                    let e_b = v.(10) in
                    let e_nu = v.(12) in
                    let e_r = v.(14) in
                    let e_t = v.(16) in
                    (* Recoverable energy splits into instantaneous prompt + delayed decay
                       (beta, delayed gammas, and delayed neutrons E_nd), excluding
                       escaping antineutrinos E_nu (ATOME-SPEC-01 Sec. 3.1).
                       Approximation: evaluates thermal/reference point constants only,
                       ignoring incident-energy polynomial dependence (NPLY > 0) and
                       tabulated LFC = 1 components when present in ENDF-6 MF=1/MT=458. *)
                    let kappa_prompt = Units.ev (e_fr +. e_np +. e_gp) in
                    let kappa_decay = Units.ev (e_b +. e_gd +. e_nd) in
                    let rec_item =
                      { zai
                      ; awr = head.c2
                      ; e_fr = Units.ev e_fr
                      ; e_np = Units.ev e_np
                      ; e_nd = Units.ev e_nd
                      ; e_gp = Units.ev e_gp
                      ; e_gd = Units.ev e_gd
                      ; e_b = Units.ev e_b
                      ; e_nu = Units.ev e_nu
                      ; e_r = Units.ev e_r
                      ; e_t = Units.ev e_t
                      ; kappa_prompt
                      ; kappa_decay
                      }
                    in
                    let rec skip_section j =
                      if j >= n
                      then j
                      else if tape.mat.(j) = mat && tape.mf.(j) = 1 && tape.mt.(j) = 458
                      then skip_section (j + 1)
                      else j
                    in
                    loop (skip_section next_i) (rec_item :: acc)))))
      else loop (i + 1) acc)
  in
  loop 0 []
;;

let parse_cards (cards : Endf_record.card array) : (fission_energy list, E.t) result =
  parse_tape (Endf_record.tape_of_cards cards)
;;

let parse_string s =
  match Endf_record.read_tape s with
  | Error e -> err_endf e
  | Ok tape -> parse_tape tape
;;

let parse_file path = parse_string (Endf_record.read_file_string path)
