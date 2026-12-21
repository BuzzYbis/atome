(* SPDX-License-Identifier: MIT *)

(** Internal parallel ENDF/GENDF/ERRORR ingestion, provenance hashing, and nuclide
    assembly helpers for [Pipeline]. *)

open Atome_units
open Atome_endf
open Types
open Import
open Pipeline_config
module F = Stdlib_upstream_compatible.Float_u

(* - types section - *)

(** One ENDF ingestion task. Immutable (a constructor over a path), so worker domains may
    read the task array concurrently. *)
type ingest_task =
  | Gendf_tape of string
  | Fission_energy of string
  | Decay of string
  | Indep_yield of string
  | Cum_yield of string
  | Sf_yield of string

type ingest_outcome =
  | Gendf_parsed of (Gendf.gendf_nuclide list, Atome_error.App.t) result
  | Fission_energy_parsed of (Mf1_mt458.fission_energy list, Atome_error.App.t) result
  | Decay_parsed of (Mf8_mt457.decay_data list, Atome_error.App.t) result
  | Yield_parsed of (Mf8_mt454_459.yield_table list, Atome_error.App.t) result

(* - internal helpers section - *)

(* - functions section - *)

let elapsed_ms t0 = (Unix.gettimeofday () -. t0) *. 1000.0

let jeff_default_delayed_lambda =
  Array.map
    Units.s_inv
    [| 0.01246; 0.02829; 0.04252; 0.13304; 0.29247; 0.66649; 1.63478; 3.55460 |]
;;

(** Default radiative-capture Q-values [eV] for common SFR/LWR nuclides when not
    overridden in config. *)
let default_kappa_capture_ev zai =
  match zai with
  | 50100 -> Some 1.1454e7 (* B-10(n,g)B-11 *)
  | 50110 -> Some 3.3700e6 (* B-11(n,g)B-12 *)
  | 60000 -> Some 4.9463e6 (* C-nat(n,g) *)
  | 60120 -> Some 4.9463e6 (* C-12(n,g)C-13 *)
  | 80160 -> Some 4.1431e6 (* O-16(n,g)O-17 *)
  | 110230 -> Some 6.9594e6 (* Na-23(n,g)Na-24 *)
  | 240520 -> Some 7.9392e6 (* Cr-52(n,g)Cr-53 *)
  | 240530 -> Some 9.7190e6 (* Cr-53(n,g)Cr-54 *)
  | 250550 -> Some 7.2706e6 (* Mn-55(n,g)Mn-56 *)
  | 260540 -> Some 9.2979e6 (* Fe-54(n,g)Fe-55 *)
  | 260560 -> Some 7.6460e6 (* Fe-56(n,g)Fe-57 *)
  | 260570 -> Some 1.0044e7 (* Fe-57(n,g)Fe-58 *)
  | 280580 -> Some 8.9993e6 (* Ni-58(n,g)Ni-59 *)
  | 280600 -> Some 7.8200e6 (* Ni-60(n,g)Ni-61 *)
  | 420950 -> Some 9.1543e6 (* Mo-95(n,g)Mo-96 *)
  | 420980 -> Some 5.9254e6 (* Mo-98(n,g)Mo-99 *)
  | 922350 -> Some 6.5455e6 (* U-235(n,g)U-236 *)
  | 922380 -> Some 4.8064e6 (* U-238(n,g)U-239 *)
  | 942380 -> Some 5.6465e6 (* Pu-238(n,g)Pu-239 *)
  | 942390 -> Some 6.5342e6 (* Pu-239(n,g)Pu-240 *)
  | 942400 -> Some 5.2415e6 (* Pu-240(n,g)Pu-241 *)
  | 942410 -> Some 6.3095e6 (* Pu-241(n,g)Pu-242 *)
  | 942420 -> Some 5.0340e6 (* Pu-242(n,g)Pu-243 *)
  | 952410 -> Some 5.5375e6 (* Am-241(n,g)Am-242 *)
  | _ -> None
;;

(** Hashes file contents ONLY (keyed by role + basename, never directory/absolute paths)
    via streaming 64 KiB Digestif chunks so provenance hashes are machine-independent and
    O(1) RAM. *)
let hash_input_provenance (role_paths : (string * string) list) =
  let keyed =
    List.map (fun (role, p) -> role, Filename.basename p, p) role_paths
    |> List.sort (fun (r1, b1, _) (r2, b2, _) ->
      let c = String.compare r1 r2 in
      if c <> 0 then c else String.compare b1 b2)
  in
  let ctx =
    List.fold_left
      (fun acc (role, base, p) ->
        let hdr = Printf.sprintf "%s:%s\n" role base in
        let acc = Digestif.SHA256.feed_string acc hdr in
        let acc = Writer.sha256_feed_file acc p in
        Digestif.SHA256.feed_string acc "\n")
      (Digestif.SHA256.init ())
      keyed
  in
  Digestif.SHA256.(get ctx |> to_hex)
;;

let gendf_csr_to_bundle (m : Gendf.csr_scatter) : csr_matrix =
  { n_rows = m.n_rows
  ; n_cols = m.n_cols
  ; indptr = m.indptr
  ; indices = m.indices
  ; values = m.values
  }
;;

let empty_diag_csr g : csr_matrix =
  { n_rows = g
  ; n_cols = g
  ; indptr = Array.init (g + 1) (fun i -> i)
  ; indices = Array.init g (fun i -> i)
  ; values = Array.make g 0.0
  }
;;

let parse_sf_yield_file path =
  match Mf8_mt454_459.parse_file ~target_mt:454 path with
  | Error _ as e -> e
  | Ok (_ :: _ as items) -> Ok items
  | Ok [] -> Mf8_mt454_459.parse_file ~target_mt:459 path
;;

(** Runs one task (on any domain), buffering structured log entries (stamped when they are
    emitted) for deterministic file-order replay through [log] on the main domain. *)
let run_ingest_task ~mat_liso ~log task =
  let buf, task_log = Atome_log.buffered_child log in
  let outcome =
    match task with
    | Gendf_tape p ->
      Gendf_parsed
        (Gendf.parse_file ~mat_liso ~log:task_log p
         |> Result.map_error (fun e -> Atome_error.App.Gendf e))
    | Fission_energy p ->
      Fission_energy_parsed
        (Mf1_mt458.parse_file p |> Result.map_error (fun e -> Atome_error.App.Mf1_mt458 e))
    | Decay p ->
      Decay_parsed
        (Mf8_mt457.parse_file ~log:task_log p
         |> Result.map_error (fun e -> Atome_error.App.Mf8_mt457 e))
    | Indep_yield p ->
      Yield_parsed
        (Mf8_mt454_459.parse_file ~target_mt:454 p
         |> Result.map_error (fun e -> Atome_error.App.Mf8_mt454_459 e))
    | Cum_yield p ->
      Yield_parsed
        (Mf8_mt454_459.parse_file ~target_mt:459 p
         |> Result.map_error (fun e -> Atome_error.App.Mf8_mt454_459 e))
    | Sf_yield p ->
      Yield_parsed
        (parse_sf_yield_file p
         |> Result.map_error (fun e -> Atome_error.App.Mf8_mt454_459 e))
  in
  outcome, Atome_log.Sink.buffer_entries buf
;;

(** Results of one task category, files in order, as a sequential parse of those files
    would produce them: buffered entries are replayed through [log] in file order and
    parsing "stops" at the first error (later files of the category stay silent, the error
    is wrapped in [File_context]), and an exception a parse raised is re-raised. *)
let replay_category ~log outcomes ~offset paths project =
  let rec loop i acc = function
    | [] -> Ok (List.rev acc |> List.concat)
    | p :: rest ->
      (match outcomes.(offset + i) with
       | Error exn -> raise exn
       | Ok (outcome, entries) ->
         Atome_log.replay (Atome_log.with_tags log [ "file", p ]) entries;
         (match project outcome with
          | Error e -> Error (Atome_error.App.File_context { path = p; cause = e })
          | Ok items -> loop (i + 1) (items :: acc) rest))
  in
  loop 0 [] paths
;;

let gendf_of = function
  | Gendf_parsed r -> r
  | _ -> Error (Atome_error.App.Pipeline Internal_outcome_mismatch)
;;

let fission_energy_of = function
  | Fission_energy_parsed r -> r
  | _ -> Error (Atome_error.App.Pipeline Internal_outcome_mismatch)
;;

let decay_of = function
  | Decay_parsed r -> r
  | _ -> Error (Atome_error.App.Pipeline Internal_outcome_mismatch)
;;

let yields_of = function
  | Yield_parsed r -> r
  | _ -> Error (Atome_error.App.Pipeline Internal_outcome_mismatch)
;;

let find_rx_idx name =
  let n = Array.length Gendf.rx_names in
  let rec loop i =
    if i >= n then None else if Gendf.rx_names.(i) = name then Some i else loop (i + 1)
  in
  loop 0
;;

let has_positive_xs (gn : Gendf.gendf_nuclide) g rx_name =
  match find_rx_idx rx_name with
  | None -> false
  | Some idx ->
    let mutable found = false in
    let mutable grp = 0 in
    while (not found) && grp < g do
      if gn.sigma_inf.((idx * g) + grp) > 0.0 then found <- true else grp <- grp + 1
    done;
    found
;;

let build_transmutation_for_nuclide
  ~zai
  ~(gn : Gendf.gendf_nuclide)
  ~g
  (cfg_entries : transmutation_entry_cfg list)
  : (transmutation_branching, Atome_error.Pipeline.t) result
  =
  let entries_for_nuc = List.filter (fun e -> e.parent_zai = zai) cfg_entries in
  let has_cfg_rx rx_id = List.exists (fun e -> e.rx_id = rx_id) entries_for_nuc in
  let auto_entries =
    match Nuclide_id.z_a_m gn.zai with
    | None -> []
    | Some (z, a, _m) ->
      let try_add acc rx_id rx_name ~tz ~ta ~tm =
        if (not (has_cfg_rx rx_id)) && has_positive_xs gn g rx_name
        then (
          match Nuclide_id.make ~z:tz ~a:ta ~isomer:tm with
          | Ok tid ->
            { parent_zai = zai
            ; rx_id
            ; target_zai = Nuclide_id.to_int tid
            ; ratios = Array.make g 1.0
            }
            :: acc
          | Error _ -> acc)
        else acc
      in
      let acc = try_add [] 0 "capture" ~tz:z ~ta:(a + 1) ~tm:0 in
      let acc = if a >= 2 then try_add acc 1 "n2n" ~tz:z ~ta:(a - 1) ~tm:0 else acc in
      let acc = if z >= 2 then try_add acc 2 "np" ~tz:(z - 1) ~ta:a ~tm:0 else acc in
      let acc =
        if z >= 3 && a >= 4
        then try_add acc 3 "nalpha" ~tz:(z - 2) ~ta:(a - 3) ~tm:0
        else acc
      in
      List.rev acc
  in
  let all_entries = entries_for_nuc @ auto_entries in
  let kt = List.length all_entries in
  if kt = 0
  then Ok { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
  else (
    let rx_id = Array.make kt 0 in
    let target_zais = Array.make kt 0 in
    let isomeric_ratios = Array.make (kt * g) 0.0 in
    let rec fill idx = function
      | [] -> Ok { rx_id; target_zais; isomeric_ratios }
      | e :: rest ->
        rx_id.(idx) <- e.rx_id;
        target_zais.(idx) <- e.target_zai;
        if Array.length e.ratios = g
        then (
          Array.blit e.ratios 0 isomeric_ratios (idx * g) g;
          fill (idx + 1) rest)
        else if Array.length e.ratios = 1
        then (
          for grp = 0 to g - 1 do
            isomeric_ratios.((idx * g) + grp) <- e.ratios.(0)
          done;
          fill (idx + 1) rest)
        else
          Error
            (Atome_error.Pipeline.Transmutation_ratio_length_mismatch
               { zai; rx_id = e.rx_id; got = Array.length e.ratios; expected = g })
    in
    fill 0 all_entries)
;;

let compute_region_coarse_inv_vel
  ~(fine_bounds : Units.ev Units.qty array)
  ~(target_bounds : Units.ev Units.qty array)
  ~(region_ids : string array)
  ~(region_spectra : (string * float array) list)
  ~(default_flux : float array)
  ~(base_inv_vel : float array)
  : (float array, Atome_error.Pipeline.t) result
  =
  let g_fine = Array.length fine_bounds - 1 in
  let g_coarse = Array.length target_bounds - 1 in
  let approx_eq a b = Float.abs (a -. b) <= 1e-9 *. Float.max 1.0 (Float.abs a) in
  let cut_idx = Array.make (g_coarse + 1) (-1) in
  let mutable search_start = 0 in
  let mutable err = None in
  for gc = 0 to g_coarse do
    if Option.is_none err
    then (
      let tgt = Units.to_float target_bounds.(gc) in
      let mutable found = -1 in
      for hf = search_start to g_fine do
        if found < 0 && approx_eq (Units.to_float fine_bounds.(hf)) tgt
        then (
          found <- hf;
          search_start <- hf + 1)
      done;
      if found < 0
      then err <- Some (Atome_error.Pipeline.Unaligned_coarse_bound (F.of_float tgt))
      else cut_idx.(gc) <- found)
  done;
  match err with
  | Some e -> Error e
  | None ->
    let n_reg = Array.length region_ids in
    let out = Array.make (n_reg * g_coarse) 0.0 in
    let mutable spec_err = None in
    for r = 0 to n_reg - 1 do
      if Option.is_none spec_err
      then (
        let reg = region_ids.(r) in
        let phi =
          match List.assoc_opt reg region_spectra with
          | Some s -> s
          | None -> default_flux
        in
        if Array.length phi <> g_fine
        then
          spec_err
          <- Some
               (Atome_error.Pipeline.Region_spectrum_length_mismatch
                  { region = reg; got = Array.length phi; expected = g_fine })
        else if Array.exists (fun v -> (not (Float.is_finite v)) || v <= 0.0) phi
        then spec_err <- Some (Atome_error.Pipeline.Invalid_region_spectrum_weights reg)
        else
          for gc = 0 to g_coarse - 1 do
            let mutable num = 0.0 in
            let mutable den = 0.0 in
            for hf = cut_idx.(gc) to cut_idx.(gc + 1) - 1 do
              num <- num +. (base_inv_vel.(hf) *. phi.(hf));
              den <- den +. phi.(hf)
            done;
            out.((r * g_coarse) + gc) <- num /. den
          done)
    done;
    (match spec_err with
     | Some e -> Error e
     | None -> Ok out)
;;

let collect_mat_liso_from_endf_files (paths : string list)
  : ((int * int) list, Atome_error.App.t) result
  =
  let tbl = Hashtbl.create 16 in
  let seen_paths = Hashtbl.create 16 in
  let rec loop = function
    | [] -> Ok (Hashtbl.to_seq tbl |> List.of_seq)
    | p :: rest ->
      if Hashtbl.mem seen_paths p
      then loop rest
      else (
        Hashtbl.replace seen_paths p ();
        match Endf_record.read_tape (Endf_record.read_file_string p) with
        | Error e -> Error (Atome_error.App.Endf e)
        | Ok tape ->
          Hashtbl.iter
            (fun mat liso ->
              if not (Hashtbl.mem tbl mat) then Hashtbl.replace tbl mat liso)
            (Endf_record.collect_mat_liso_tape tape);
          loop rest)
  in
  loop paths
;;

let check_gnuc_grid_compatibility
  (g0 : Gendf.gendf_nuclide)
  (gnucs : Gendf.gendf_nuclide list)
  : (unit, Atome_error.Pipeline.t) result
  =
  let g = Array.length g0.energy_bounds_ev - 1 in
  let nt = Array.length g0.temp_grid_k in
  let ns0 = Array.length g0.sigma0_grid_b in
  let rec loop = function
    | [] -> Ok ()
    | (gn : Gendf.gendf_nuclide) :: rest ->
      let zai = Nuclide_id.to_int gn.zai in
      if Array.length gn.energy_bounds_ev <> g + 1
      then Error (Atome_error.Pipeline.Gendf_group_count_mismatch { zai; expected = g })
      else if Array.length gn.temp_grid_k <> nt
      then
        Error
          (Atome_error.Pipeline.Gendf_temp_grid_length_mismatch { zai; expected = nt })
      else if Array.length gn.sigma0_grid_b <> ns0
      then
        Error
          (Atome_error.Pipeline.Gendf_sigma0_grid_length_mismatch { zai; expected = ns0 })
      else (
        let mutable err = None in
        for k = 0 to g do
          if Option.is_none err
          then (
            let e0 = Units.to_float g0.energy_bounds_ev.(k) in
            let ek = Units.to_float gn.energy_bounds_ev.(k) in
            if Float.abs (ek -. e0) > 1e-9 *. Float.max 1.0 (Float.abs e0)
            then
              err
              <- Some (Atome_error.Pipeline.Gendf_energy_bounds_mismatch { zai; idx = k }))
        done;
        for it = 0 to nt - 1 do
          if Option.is_none err
          then (
            let t0 = Units.to_float g0.temp_grid_k.(it) in
            let ti = Units.to_float gn.temp_grid_k.(it) in
            if Float.abs (ti -. t0) > 1e-9 *. Float.max 1.0 (Float.abs t0)
            then
              err
              <- Some (Atome_error.Pipeline.Gendf_temp_grid_mismatch { zai; idx = it }))
        done;
        for is = 0 to ns0 - 1 do
          if Option.is_none err
          then (
            let s0 = Units.to_float g0.sigma0_grid_b.(is) in
            let si = Units.to_float gn.sigma0_grid_b.(is) in
            if Float.abs (si -. s0) > 1e-9 *. Float.max 1.0 (Float.abs s0)
            then
              err
              <- Some (Atome_error.Pipeline.Gendf_sigma0_grid_mismatch { zai; idx = is }))
        done;
        match err with
        | Some e -> Error e
        | None -> loop rest)
  in
  loop gnucs
;;

(** Schema 2.0.0 covariances of the bundle [nuclides] from the configured ERRORR tapes
    (none without [errorr_files]); their log lines go to stderr. ERRORR covariances live
    on the GENDF group structure, so a collapsing configuration is rejected. *)
let build_covariances
  ~log
  (cfg : build_config)
  ~(mat_liso : (int * int) list)
  ~(energy_bounds_ev : Units.ev Units.qty array)
  ~(nuclides : nuclide_data array)
  : (nuclide_covariance array, Atome_error.App.t) result
  =
  match cfg.errorr_files with
  | [] -> Ok [||]
  | paths ->
    let cov_log = Atome_log.with_tags log [ "stage", "covariance" ] in
    let t0 = Unix.gettimeofday () in
    (match
       Covariance.covariances_of_files
         ~log:cov_log
         ~energy_bounds_ev:(Array.map Units.to_float energy_bounds_ev)
         ~nuclide_zais:
           (Array.to_list
              (Array.map (fun (n : nuclide_data) -> Nuclide_id.to_int n.zai) nuclides))
         ~mat_liso
         paths
     with
     | Error e -> Error (Atome_error.App.Covariance e)
     | Ok covariances ->
       [%log.t.info
         cov_log
           "covariance stage completed"
           ~files:(List.length paths : int)
           ~nuclides:(Array.length covariances : int)
           ~elapsed_ms:(elapsed_ms t0 : float)];
       Ok covariances)
;;
