(** ENDF-6 MF=8/MT=454 (independent) and MT=459 (cumulative) fission product yields. *)

open Atome_units
module F = Stdlib_upstream_compatible.Float_u
module E = Atome_error.Mf8_mt454_459

(* - Cold Error Builders ---------------------------------------------------- *)

let[@cold] err_endf e : ('a, E.t) result = Error (E.Endf_error e)

let[@cold] err_invalid_le_plus_1 ~le_plus_1 ~mt : ('a, E.t) result =
  Error (E.Invalid_le_plus_1 { le_plus_1; mt })
;;

(* - Yield Parsing ---------------------------------------------------------- *)

type yield_table =
  { zai : Nuclide_id.t
  ; mt : int
  ; incident_energies_ev : float array
  ; product_zais : int array
  ; yields : float array (** flat [N_E * K_y] *)
  }

(** Scans an ENDF [tape] for all MF=8/[target_mt] fission product yield sections, building
    one dense [(N_E * K_y)] yield table per nuclide on the union product grid. *)
let parse_tape ~target_mt (tape : Endf_record.tape) : (yield_table list, E.t) result =
  let n = Endf_record.tape_length tape in
  let mat_liso = Endf_record.collect_mat_liso_tape tape in
  let rec loop i acc =
    if i >= n
    then Ok (List.rev acc)
    else (
      let mf = tape.mf.(i) in
      let mt = tape.mt.(i) in
      if mf = 8 && mt = target_mt
      then (
        let mat = tape.mat.(i) in
        match Endf_record.parse_cont_tape tape i with
        | Error e -> err_endf e
        | Ok head ->
          let za = int_of_float (Float.round head.c1) in
          let le_plus_1 = head.l1 in
          let liso =
            match Hashtbl.find_opt mat_liso mat with
            | Some m -> m
            | None -> 0
          in
          if le_plus_1 <= 0
          then err_invalid_le_plus_1 ~le_plus_1 ~mt:target_mt
          else (
            match Endf_record.za_liso_to_nuclide_id ~za ~liso with
            | Error e -> err_endf e
            | Ok zai ->
              let rec read_energies e_idx cursor lists_acc =
                if e_idx >= le_plus_1
                then Ok (List.rev lists_acc, cursor)
                else (
                  match Endf_record.read_list_tape tape cursor with
                  | Error e -> err_endf e
                  | Ok (lr, next_c) -> read_energies (e_idx + 1) next_c (lr :: lists_acc))
              in
              (match read_energies 0 (i + 1) [] with
               | Error _ as e -> e
               | Ok (energy_lists, after_cursor) ->
                 let e_arr = Array.of_list energy_lists in
                 let ne = Array.length e_arr in
                 let incident_energies_ev =
                   Array.map (fun (lr : Endf_record.list_rec) -> lr.head.c1) e_arr
                 in
                 let zai_set : (int, unit) Hashtbl.t = Hashtbl.create 64 in
                 let mutable err = None in
                 for ie = 0 to ne - 1 do
                   if Option.is_none err
                   then (
                     let e = incident_energies_ev.(ie) in
                     if not (e >= 0.0 && e < Float.infinity)
                     then
                       err
                       <- Some
                            (E.Invalid_incident_energy
                               { energy_ev = F.of_float e; mt = target_mt })
                     else if ie > 0 && e <= incident_energies_ev.(ie - 1)
                     then
                       err
                       <- Some
                            (E.Non_ascending_incident_energy { idx = ie; mt = target_mt }))
                 done;
                 let per_e_maps = Array.make ne (Hashtbl.create 0) in
                 for ie = 0 to ne - 1 do
                   let lr = e_arr.(ie) in
                   let nfp = lr.head.n2 in
                   let tbl = Hashtbl.create (max 8 nfp) in
                   if nfp < 0 || Array.length lr.values < 4 * nfp
                   then
                     err
                     <- Some
                          (E.Invalid_nfp
                             { nfp; mt = target_mt; zai = Nuclide_id.to_int zai })
                   else
                     for p = 0 to nfp - 1 do
                       if Option.is_none err
                       then (
                         let base = 4 * p in
                         let zafp = int_of_float (Float.round lr.values.(base)) in
                         let fps = int_of_float (Float.round lr.values.(base + 1)) in
                         let y = lr.values.(base + 2) in
                         if not (y >= 0.0 && y < Float.infinity)
                         then
                           err
                           <- Some
                                (E.Negative_or_non_finite_yield
                                   { yield = F.of_float y; mt = target_mt })
                         else (
                           match Endf_record.za_liso_to_nuclide_id ~za:zafp ~liso:fps with
                           | Error e -> err <- Some (E.Endf_error e)
                           | Ok pid ->
                             let prod_zai = Nuclide_id.to_int pid in
                             Hashtbl.replace zai_set prod_zai ();
                             let prev =
                               match Hashtbl.find_opt tbl prod_zai with
                               | Some v -> v
                               | None -> 0.0
                             in
                             Hashtbl.replace tbl prod_zai (prev +. y)))
                     done;
                   per_e_maps.(ie) <- tbl
                 done;
                 (match err with
                  | Some e -> Error e
                  | None ->
                    let product_zais = Hashtbl.to_seq_keys zai_set |> Array.of_seq in
                    Array.sort compare product_zais;
                    let ky = Array.length product_zais in
                    let yields = Array.make (ne * ky) 0.0 in
                    for ie = 0 to ne - 1 do
                      let tbl = per_e_maps.(ie) in
                      for ip = 0 to ky - 1 do
                        let v =
                          match Hashtbl.find_opt tbl product_zais.(ip) with
                          | Some x -> x
                          | None -> 0.0
                        in
                        yields.((ie * ky) + ip) <- v
                      done
                    done;
                    let item =
                      { zai; mt = target_mt; incident_energies_ev; product_zais; yields }
                    in
                    let rec skip_section j =
                      if j >= n
                      then j
                      else if tape.mat.(j) = mat
                              && tape.mf.(j) = 8
                              && tape.mt.(j) = target_mt
                      then skip_section (j + 1)
                      else j
                    in
                    loop (skip_section after_cursor) (item :: acc)))))
      else loop (i + 1) acc)
  in
  loop 0 []
;;

let parse_cards ~target_mt (cards : Endf_record.card array)
  : (yield_table list, E.t) result
  =
  parse_tape ~target_mt (Endf_record.tape_of_cards cards)
;;

let parse_string ~target_mt s =
  match Endf_record.read_tape s with
  | Error e -> err_endf e
  | Ok tape -> parse_tape ~target_mt tape
;;

let parse_file ~target_mt path =
  parse_string ~target_mt (Endf_record.read_file_string path)
;;

(** Merges optional independent ([MT=454]), cumulative ([MT=459]), and spontaneous fission
    yield tables onto a common sorted product-ZAI grid. Optimization: builds per-table
    [product_zais -> column] hash tables and hoists the incident-energy match out of the
    inner [ip] loop so merging runs in [O(N_E * K_y)]. *)
let merge_indep_cum
  ~(indep : yield_table option)
  ~(cum : yield_table option)
  ~(sf : yield_table option)
  =
  let energies =
    match indep, cum with
    | Some t, _ -> t.incident_energies_ev
    | None, Some t -> t.incident_energies_ev
    | None, None -> [||]
  in
  let ne = Array.length energies in
  let zai_set : (int, unit) Hashtbl.t = Hashtbl.create 64 in
  Option.iter
    (fun t -> Array.iter (fun z -> Hashtbl.replace zai_set z ()) t.product_zais)
    indep;
  Option.iter
    (fun t -> Array.iter (fun z -> Hashtbl.replace zai_set z ()) t.product_zais)
    cum;
  let product_zais = Hashtbl.to_seq_keys zai_set |> Array.of_seq in
  Array.sort compare product_zais;
  let ky = Array.length product_zais in
  (* Pre-index product_zais -> column so merging stays O(N_E * K_y) instead of O(N_E *
     K_y^2). *)
  let prod_index tbl_opt =
    match tbl_opt with
    | None -> None
    | Some t ->
      let m = Hashtbl.create (max 16 (Array.length t.product_zais)) in
      Array.iteri (fun idx pz -> Hashtbl.replace m pz idx) t.product_zais;
      Some m
  in
  let find_e t e_target =
    let n_e = Array.length t.incident_energies_ev in
    let rec go k =
      if k >= n_e
      then None
      else if Float.abs (t.incident_energies_ev.(k) -. e_target)
              <= 1e-6 *. Float.max 1.0 e_target
      then Some k
      else go (k + 1)
    in
    go 0
  in
  let indep_pidx = prod_index indep in
  let cum_pidx = prod_index cum in
  let indep_yields = Array.make (ne * ky) 0.0 in
  let cum_yields = Array.make (ne * ky) 0.0 in
  for ie = 0 to ne - 1 do
    let e_target = energies.(ie) in
    let ei_indep = Option.bind indep (fun t -> find_e t e_target) in
    let ei_cum = Option.bind cum (fun t -> find_e t e_target) in
    let row_off = ie * ky in
    for ip = 0 to ky - 1 do
      let pz = product_zais.(ip) in
      (match indep, indep_pidx, ei_indep with
       | Some t, Some idx_tbl, Some ei ->
         (match Hashtbl.find_opt idx_tbl pz with
          | Some pi ->
            indep_yields.(row_off + ip)
            <- t.yields.((ei * Array.length t.product_zais) + pi)
          | None -> ())
       | _ -> ());
      match cum, cum_pidx, ei_cum with
      | Some t, Some idx_tbl, Some ei ->
        (match Hashtbl.find_opt idx_tbl pz with
         | Some pi ->
           cum_yields.(row_off + ip) <- t.yields.((ei * Array.length t.product_zais) + pi)
         | None -> ())
      | _ -> ()
    done
  done;
  let sf_product_zais, sf_yields =
    match sf with
    | None -> [||], [||]
    | Some t ->
      let nsf = Array.length t.product_zais in
      let vals =
        Array.init nsf (fun ip ->
          if Array.length t.yields > ip then t.yields.(ip) else 0.0)
      in
      t.product_zais, vals
  in
  Ok (energies, product_zais, indep_yields, cum_yields, sf_product_zais, sf_yields)
;;
