open Atome_units

type yield_table =
  { zai : Nuclide_id.t
  ; mt : int
  ; incident_energies_ev : float array
  ; product_zais : int array
  ; yields : float array (** flat [N_E * K_y] *)
  }

let parse_tape ~target_mt (tape : Endf_record.tape) : (yield_table list, string) result =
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
        | Error _ as e -> e
        | Ok head ->
          let za = int_of_float (Float.round head.c1) in
          let le_plus_1 = head.l1 in
          let liso =
            match Hashtbl.find_opt mat_liso mat with
            | Some m -> m
            | None -> 0
          in
          if le_plus_1 <= 0
          then Error (Printf.sprintf "invalid LE+1=%d in MF=8/MT=%d" le_plus_1 target_mt)
          else (
            match Endf_record.za_liso_to_nuclide_id ~za ~liso with
            | Error _ as e -> e
            | Ok zai ->
              let rec read_energies e_idx cursor lists_acc =
                if e_idx >= le_plus_1
                then Ok (List.rev lists_acc, cursor)
                else (
                  match Endf_record.read_list_tape tape cursor with
                  | Error _ as e -> e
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
                 let err = ref None in
                 for ie = 0 to ne - 1 do
                   if !err = None
                   then (
                     let e = incident_energies_ev.(ie) in
                     if (not (Float.is_finite e)) || e < 0.0
                     then
                       err
                       := Some
                            (Printf.sprintf
                               "invalid incident energy %g in MF=8/MT=%d"
                               e
                               target_mt)
                     else if ie > 0 && e <= incident_energies_ev.(ie - 1)
                     then
                       err
                       := Some
                            (Printf.sprintf
                               "non-ascending incident_energies_ev at idx %d in \
                                MF=8/MT=%d"
                               ie
                               target_mt))
                 done;
                 let per_e_maps =
                   Array.init ne (fun ie ->
                     let lr = e_arr.(ie) in
                     let nfp = lr.head.n2 in
                     let tbl = Hashtbl.create (max 8 nfp) in
                     if nfp < 0 || Array.length lr.values < 4 * nfp
                     then
                       err
                       := Some
                            (Printf.sprintf
                               "invalid NFP=%d in MF=8/MT=%d for ZAI %d"
                               nfp
                               target_mt
                               (Nuclide_id.to_int zai))
                     else
                       for p = 0 to nfp - 1 do
                         if !err = None
                         then (
                           let base = 4 * p in
                           let zafp = int_of_float (Float.round lr.values.(base)) in
                           let fps = int_of_float (Float.round lr.values.(base + 1)) in
                           let y = lr.values.(base + 2) in
                           if (not (Float.is_finite y)) || y < 0.0
                           then
                             err
                             := Some
                                  (Printf.sprintf
                                     "negative or non-finite yield %g in MF=8/MT=%d"
                                     y
                                     target_mt)
                           else (
                             match
                               Endf_record.za_liso_to_nuclide_id ~za:zafp ~liso:fps
                             with
                             | Error msg -> err := Some msg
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
                     tbl)
                 in
                 (match !err with
                  | Some msg -> Error msg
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
  : (yield_table list, string) result
  =
  parse_tape ~target_mt (Endf_record.tape_of_cards cards)
;;

let parse_string ~target_mt s =
  match Endf_record.read_tape s with
  | Error _ as e -> e
  | Ok tape -> parse_tape ~target_mt tape
;;

let parse_file ~target_mt path =
  parse_string ~target_mt (Endf_record.read_file_string path)
;;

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
  let lookup_dense tbl_opt ie pz =
    match tbl_opt with
    | None -> 0.0
    | Some t ->
      let e_target = energies.(ie) in
      let rec find_e k =
        if k >= Array.length t.incident_energies_ev
        then None
        else if Float.abs (t.incident_energies_ev.(k) -. e_target)
                <= 1e-6 *. Float.max 1.0 e_target
        then Some k
        else find_e (k + 1)
      in
      let rec find_p k =
        if k >= Array.length t.product_zais
        then None
        else if t.product_zais.(k) = pz
        then Some k
        else find_p (k + 1)
      in
      (match find_e 0, find_p 0 with
       | Some ei, Some pi -> t.yields.((ei * Array.length t.product_zais) + pi)
       | _ -> 0.0)
  in
  let indep_yields = Array.make (ne * ky) 0.0 in
  let cum_yields = Array.make (ne * ky) 0.0 in
  for ie = 0 to ne - 1 do
    for ip = 0 to ky - 1 do
      let pz = product_zais.(ip) in
      indep_yields.((ie * ky) + ip) <- lookup_dense indep ie pz;
      cum_yields.((ie * ky) + ip) <- lookup_dense cum ie pz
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
