open Atome_units
open Atome_endf
open Types
open Import
module F = Stdlib_upstream_compatible.Float_u

let elapsed_ms t0 = (Unix.gettimeofday () -. t0) *. 1000.0

exception Pipeline_config_error of Atome_error.Pipeline.t

type transmutation_entry_cfg =
  { parent_zai : int
  ; rx_id : int
  ; target_zai : int
  ; ratios : float array
  }

type openmc_sph_config =
  { ref_statepoint_h5 : string
  ; tally_id : int
  ; score_name : string
  ; hom_statepoint_h5 : string option
  ; hom_flux : float array option
  ; region_vols : float array
  }

type build_config =
  { library_id : string
  ; njoy_version : string
  ; openmc_version : string
  ; hdf5_version : string
  ; allow_upscatter : bool
  ; delayed_lambda_s_inv : Units.s_inv Units.qty array option
  ; region_ids : string array
  ; region_spectra : (string * float array) list
  ; config_json_path : string option
  ; gendf_files : string list
  ; mf1_mt458_files : string list
  ; mf8_mt457_files : string list
  ; mf8_mt454_files : string list
  ; mf8_mt459_files : string list
  ; sf_yield_files : string list
  ; errorr_files : string list
  (** NJOY ERRORR output tapes (schema 2.0.0 covariances), any order *)
  ; sph_json : string option
  ; sph_openmc : openmc_sph_config option
  ; pin_recon_json : string option
  ; target_bounds_ev : Units.ev Units.qty array option
  ; flux_spectrum : float array option
  ; current_spectrum : float array option
  ; auto_slowing_down : bool
  ; channel_streaming_limit : bool
  ; state_branches : bool
  ; slowing_down_temp_k : float
  ; bell_factor : float
  ; mean_chord_cm : float array
  ; dancoff : float array
  ; decay_heat : decay_heat_metadata
  ; kappa_capture_ev_by_zai : (int * float) list
  ; transmutation_entries : transmutation_entry_cfg list
  }

(* - Physics Constants & Default Nuclear Data ------------------------------- *)

(** Standard 23-group ANSI/ANS-5.1 U-235 decay heat constants (NUREG/CR-4356 /
    ANS-5.1-1979): lambda_h [s^-1] and normalized energy-yield fractions alpha_[{H,j}] =
    (alpha_j^ANS / lambda_[{H,j}]) / sum_m (alpha_m^ANS / lambda_[{H,m}]), satisfying
    sum_j alpha_[{H,j}] = 1.0 (ATOME-SPEC-01 Sec. 2.5). *)
let ans51_lambda_h_s_inv =
  [| 2.2138e+1
   ; 5.1587e-1
   ; 1.9594e-1
   ; 1.0314e-1
   ; 3.3656e-2
   ; 1.1681e-2
   ; 3.5870e-3
   ; 1.3930e-3
   ; 6.2630e-4
   ; 1.8906e-4
   ; 5.4988e-5
   ; 2.0958e-5
   ; 1.0010e-5
   ; 2.5438e-6
   ; 6.6361e-7
   ; 1.2290e-7
   ; 2.7213e-8
   ; 4.3714e-9
   ; 7.5780e-10
   ; 2.4786e-10
   ; 2.2384e-13
   ; 2.4600e-14
   ; 1.5699e-14
  |]
;;

let ans51_alpha_h =
  let alpha_ans =
    [| 6.5057e-1
     ; 5.1264e-1
     ; 2.4384e-1
     ; 1.3850e-1
     ; 5.5440e-2
     ; 2.2225e-2
     ; 3.3088e-3
     ; 9.3015e-4
     ; 8.0943e-4
     ; 1.9567e-4
     ; 3.2535e-5
     ; 7.5595e-6
     ; 2.5232e-6
     ; 4.9948e-7
     ; 1.8531e-7
     ; 2.6608e-8
     ; 2.2398e-9
     ; 8.1641e-12
     ; 8.7797e-11
     ; 2.5131e-14
     ; 3.2176e-16
     ; 4.5038e-17
     ; 7.4791e-17
    |]
  in
  let raw_e = Array.mapi (fun i a -> a /. ans51_lambda_h_s_inv.(i)) alpha_ans in
  let total_e = Array.fold_left ( +. ) 0.0 raw_e in
  Array.map (fun e -> e /. total_e) raw_e
;;

let default_ans51_decay_heat =
  { alpha_h = ans51_alpha_h; lambda_h_s_inv = ans51_lambda_h_s_inv }
;;

(** JEFF-3.3 8-group delayed neutron decay constants [s^-1] used when GENDF tapes omit
    per-family MT=455 lambdas. *)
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

(* - End-to-End Bundle Builder ---------------------------------------------- *)

(** Builds and writes a validated [bundle.h5] + [manifest.json] in [out_dir]. Runs
    parallel ENDF/GENDF parsing across domains concurrently with input SHA-256 hashing,
    replays results in deterministic config order, optionally collapses fine groups, and
    attaches schema 2.0 ERRORR covariances on the final grid. *)
let build_bundle ?(log = Atome_log.noop) ~(out_dir : string) (cfg : build_config)
  : (string, Atome_error.App.t) result
  =
  let t_pipeline = Unix.gettimeofday () in
  let ingest_log = Atome_log.with_tags log [ "stage", "ingest" ] in
  let assemble_log = Atome_log.with_tags log [ "stage", "assemble" ] in
  let collapse_log = Atome_log.with_tags log [ "stage", "collapse" ] in
  let write_log = Atome_log.with_tags log [ "stage", "write" ] in
  try
    let role_inputs =
      (match cfg.config_json_path with
       | Some p -> [ "config", p ]
       | None -> [])
      @ List.map (fun p -> "gendf", p) cfg.gendf_files
      @ List.map (fun p -> "mf1_mt458", p) cfg.mf1_mt458_files
      @ List.map (fun p -> "mf8_mt457", p) cfg.mf8_mt457_files
      @ List.map (fun p -> "mf8_mt454", p) cfg.mf8_mt454_files
      @ List.map (fun p -> "mf8_mt459", p) cfg.mf8_mt459_files
      @ List.map (fun p -> "sf_yield", p) cfg.sf_yield_files
      @ List.map (fun p -> "errorr", p) cfg.errorr_files
      @ (match cfg.sph_json with
         | Some p -> [ "sph_json", p ]
         | None -> [])
      @ (match cfg.pin_recon_json with
         | Some p -> [ "pin_recon_json", p ]
         | None -> [])
      @
      match cfg.sph_openmc with
      | None -> []
      | Some s ->
        ("sph_openmc_ref", s.ref_statepoint_h5)
        ::
        (match s.hom_statepoint_h5 with
         | Some hp -> [ "sph_openmc_hom", hp ]
         | None -> [])
    in
    let provenance () = hash_input_provenance role_inputs in
    (* The digest used to be computed first: on any failure of this small pre-scan, hash
       first so that an unreadable input reports exactly the same error. *)
    let endf_mat_liso_res =
      match
        collect_mat_liso_from_endf_files
          (cfg.mf1_mt458_files
           @ cfg.mf8_mt457_files
           @ cfg.mf8_mt454_files
           @ cfg.mf8_mt459_files)
      with
      | Ok _ as ok -> ok
      | Error _ as e ->
        ignore (provenance ());
        e
      | exception ((Sys_error _ | Failure _) as exn) ->
        ignore (provenance ());
        raise exn
    in
    match endf_mat_liso_res with
    | Error _ as e -> e
    | Ok mat_liso ->
      (* Every ENDF tape is parsed on parallel domains (mode-checked: the task function is
         portable) while this domain computes the input provenance digest. The outcomes
         are then replayed in the order the sequential code evaluated its six per-category
         parses (right to left, files in order), so warnings, errors and exceptions are
         unchanged. *)
      let groups =
        [ List.map (fun p -> Gendf_tape p) cfg.gendf_files
        ; List.map (fun p -> Fission_energy p) cfg.mf1_mt458_files
        ; List.map (fun p -> Decay p) cfg.mf8_mt457_files
        ; List.map (fun p -> Indep_yield p) cfg.mf8_mt454_files
        ; List.map (fun p -> Cum_yield p) cfg.mf8_mt459_files
        ; List.map (fun p -> Sf_yield p) cfg.sf_yield_files
        ]
      in
      let ingest_domains =
        if Option.is_some cfg.target_bounds_ev
        then Some (min 4 (Par.default_domains ()))
        else None
      in
      let t_ingest = Unix.gettimeofday () in
      let all_tasks = List.concat groups in
      let outcomes, sha256_provenance =
        Par.map_with_main
          ?domains:ingest_domains
          (run_ingest_task ~mat_liso ~log)
          (Iarray.of_list all_tasks)
          ~main:provenance
      in
      let off_gendf = 0 in
      let off_mf1 = off_gendf + List.length cfg.gendf_files in
      let off_457 = off_mf1 + List.length cfg.mf1_mt458_files in
      let off_454 = off_457 + List.length cfg.mf8_mt457_files in
      let off_459 = off_454 + List.length cfg.mf8_mt454_files in
      let off_sf = off_459 + List.length cfg.mf8_mt459_files in
      let replay ~offset paths project =
        replay_category ~log:ingest_log outcomes ~offset paths project
      in
      let sf_res = replay ~offset:off_sf cfg.sf_yield_files yields_of in
      let cum_res = replay ~offset:off_459 cfg.mf8_mt459_files yields_of in
      let indep_res = replay ~offset:off_454 cfg.mf8_mt454_files yields_of in
      let decay_res = replay ~offset:off_457 cfg.mf8_mt457_files decay_of in
      let fe_res = replay ~offset:off_mf1 cfg.mf1_mt458_files fission_energy_of in
      let gendf_res = replay ~offset:off_gendf cfg.gendf_files gendf_of in
      (match gendf_res, fe_res, decay_res, indep_res, cum_res, sf_res with
       | Error e, _, _, _, _, _
       | _, Error e, _, _, _, _
       | _, _, Error e, _, _, _
       | _, _, _, Error e, _, _
       | _, _, _, _, Error e, _
       | _, _, _, _, _, Error e -> Error e
       | Ok gnucs, Ok f_energies, Ok decays, Ok indep_ylds, Ok cum_ylds, Ok sf_ylds ->
         [%log.t.info
           ingest_log
             "parallel ingestion completed"
             ~tasks:(List.length all_tasks : int)
             ~nuclides:(List.length gnucs : int)
             ~elapsed_ms:(elapsed_ms t_ingest : float)];
         let t_assemble = Unix.gettimeofday () in
         (match gnucs with
          | [] -> Error (Atome_error.App.Pipeline No_gendf_nuclides)
          | g0 :: _ ->
            (match check_gnuc_grid_compatibility g0 gnucs with
             | Error e -> Error (Atome_error.App.Pipeline e)
             | Ok () ->
               let g = Array.length g0.energy_bounds_ev - 1 in
               let n_reg = Array.length cfg.region_ids in
               let delayed_lambda_s_inv =
                 match cfg.delayed_lambda_s_inv with
                 | Some arr -> arr
                 | None ->
                   (match
                      List.find_map
                        (fun (gn : Gendf.gendf_nuclide) -> gn.delayed_lambda_s_inv)
                        gnucs
                    with
                    | Some arr when Array.length arr > 0 -> Array.map Units.s_inv arr
                    | _ ->
                      [%log.t.warn
                        assemble_log
                          "delayed_lambda_s_inv missing from config and GENDF; using \
                           JEFF-3.3 8-group default"];
                      jeff_default_delayed_lambda)
               in
               let i_del = Array.length delayed_lambda_s_inv in
               let l_max =
                 List.fold_left
                   (fun acc (n : Gendf.gendf_nuclide) ->
                     max acc (Array.length n.scatter_l - 1))
                   0
                   gnucs
               in
               let e_tbl = Hashtbl.create 16 in
               List.iter
                 (fun (fe : Mf1_mt458.fission_energy) ->
                   Hashtbl.replace e_tbl (Nuclide_id.to_int fe.zai) fe)
                 f_energies;
               let d_tbl = Hashtbl.create 32 in
               List.iter
                 (fun (dd : Mf8_mt457.decay_data) ->
                   Hashtbl.replace d_tbl (Nuclide_id.to_int dd.zai) dd)
                 decays;
               let iy_tbl = Hashtbl.create 16 in
               List.iter
                 (fun (y : Mf8_mt454_459.yield_table) ->
                   Hashtbl.replace iy_tbl (Nuclide_id.to_int y.zai) y)
                 indep_ylds;
               let cy_tbl = Hashtbl.create 16 in
               List.iter
                 (fun (y : Mf8_mt454_459.yield_table) ->
                   Hashtbl.replace cy_tbl (Nuclide_id.to_int y.zai) y)
                 cum_ylds;
               let sf_tbl = Hashtbl.create 16 in
               List.iter
                 (fun (y : Mf8_mt454_459.yield_table) ->
                   Hashtbl.replace sf_tbl (Nuclide_id.to_int y.zai) y)
                 sf_ylds;
               (* Inv velocity from MT=259 (converted to s/cm in Gendf), else E_mid
                  fallback *)
               let base_inv_vel =
                 match
                   List.find_map
                     (fun (gn : Gendf.gendf_nuclide) -> gn.inv_vel_s_per_cm)
                     gnucs
                 with
                 | Some iv when Array.length iv = g -> iv
                 | _ ->
                   [%log.t.warn
                     assemble_log "MT=259 1/v missing in GENDF; using E_mid fallback"];
                   Array.init g (fun grp ->
                     let e_hi = Units.to_float g0.energy_bounds_ev.(grp) in
                     let e_lo = Units.to_float g0.energy_bounds_ev.(grp + 1) in
                     let e_mid = Float.sqrt (e_hi *. e_lo) in
                     let v_cm_s = 1.38316e6 *. Float.sqrt e_mid in
                     1.0 /. v_cm_s)
               in
               let inv_velocity_s_per_cm =
                 Array.init (n_reg * g) (fun k -> base_inv_vel.(k mod g))
               in
               let dancoff_arr =
                 if Array.length cfg.dancoff = n_reg * g
                 then cfg.dancoff
                 else if Array.length cfg.dancoff = n_reg
                 then Array.init (n_reg * g) (fun k -> cfg.dancoff.(k / g))
                 else (
                   [%log.t.warn
                     assemble_log
                       "dancoff array length mismatch; using unverified 0.30 fallback"
                       ~got:(Array.length cfg.dancoff : int)
                       ~expected:(n_reg * g : int)];
                   Array.make (n_reg * g) 0.30)
               in
               (match
                  Escape_xs.compute_escape_xs
                    ~bell_factor:cfg.bell_factor
                    ~mean_chord_cm:cfg.mean_chord_cm
                    ~dancoff:dancoff_arr
                    ~n_groups:g
                with
                | Error e -> Error (Atome_error.App.Escape_xs e)
                | Ok escape_xs ->
                  let g_sph =
                    match cfg.target_bounds_ev with
                    | Some tgt -> Array.length tgt - 1
                    | None -> g
                  in
                  let sph_res =
                    match cfg.sph_json, cfg.sph_openmc with
                    | Some _, Some _ ->
                      Error (Atome_error.App.Pipeline Conflicting_sph_sources)
                    | Some p, None ->
                      Sph.load_sph_json p
                      |> Result.map_error (fun e -> Atome_error.App.Sph e)
                    | None, Some s ->
                      Sph.sph_from_openmc_statepoint
                        ~ref_h5_path:s.ref_statepoint_h5
                        ~tally_id:s.tally_id
                        ~score:(Sph.Score_name s.score_name)
                        ?hom_h5_path:s.hom_statepoint_h5
                        ?hom_flux:s.hom_flux
                        ~region_ids:cfg.region_ids
                        ~region_vols:s.region_vols
                        ~n_groups:g_sph
                        ()
                      |> Result.map_error (fun e -> Atome_error.App.Sph e)
                    | None, None -> Ok [||]
                  in
                  (match sph_res with
                   | Error _ as e -> e
                   | Ok sph_factors ->
                     let pin_recon_res =
                       match cfg.pin_recon_json with
                       | Some p ->
                         Sph.load_pin_recon_json p
                         |> Result.map_error (fun e -> Atome_error.App.Sph e)
                       | None -> Ok [||]
                     in
                     (match pin_recon_res with
                      | Error _ as e -> e
                      | Ok pin_form_factors ->
                        let nuclides_res =
                          List.map
                            (fun (gn : Gendf.gendf_nuclide) ->
                              let z = Nuclide_id.to_int gn.zai in
                              let is_fiss =
                                Array.exists (fun v -> v > 0.0) gn.chi_prompt
                                || has_positive_xs gn g "fission"
                                || Array.exists (fun v -> v > 0.0) gn.nu_prompt
                              in
                              let kappa_res =
                                match Hashtbl.find_opt e_tbl z with
                                | Some fe -> Ok (fe.kappa_prompt, fe.kappa_decay)
                                | None ->
                                  if is_fiss
                                  then
                                    Error
                                      (Atome_error.App.Pipeline
                                         (Missing_mt458_for_fissile z))
                                  else Ok (Units.ev 0.0, Units.ev 0.0)
                              in
                              match kappa_res with
                              | Error _ as e -> e
                              | Ok (kappa_prompt_ev, kappa_decay_ev) ->
                                let kappa_capture_ev =
                                  match List.assoc_opt z cfg.kappa_capture_ev_by_zai with
                                  | Some ev -> Units.ev ev
                                  | None ->
                                    (match default_kappa_capture_ev z with
                                     | Some ev -> Units.ev ev
                                     | None ->
                                       if has_positive_xs gn g "capture"
                                       then
                                         [%log.t.warn
                                           assemble_log
                                             "nuclide has capture xs but no \
                                              kappa_capture_ev entry; using 0.0 eV"
                                             ~zai:(z : int)];
                                       Units.ev 0.0)
                                in
                                let decay_lambda_s_inv, lambda_sf_s_inv, decay_branching =
                                  match Hashtbl.find_opt d_tbl z with
                                  | Some dd ->
                                    ( dd.decay_lambda
                                    , dd.lambda_sf
                                    , { mode_id =
                                          Array.map
                                            (fun m -> m.Mf8_mt457.mode_id)
                                            dd.modes
                                      ; target_zais =
                                          Array.map
                                            (fun m -> m.Mf8_mt457.target_zai)
                                            dd.modes
                                      ; branching_ratios =
                                          Array.map
                                            (fun m -> m.Mf8_mt457.branching_ratio)
                                            dd.modes
                                      } )
                                  | None ->
                                    [%log.t.warn
                                      assemble_log
                                        "nuclide lacks MF8/MT457 decay data; treating as \
                                         stable"
                                        ~zai:(z : int)];
                                    ( Units.s_inv 0.0
                                    , Units.s_inv 0.0
                                    , { mode_id = [||]
                                      ; target_zais = [||]
                                      ; branching_ratios = [||]
                                      } )
                                in
                                (match
                                   Mf8_mt454_459.merge_indep_cum
                                     ~indep:(Hashtbl.find_opt iy_tbl z)
                                     ~cum:(Hashtbl.find_opt cy_tbl z)
                                     ~sf:(Hashtbl.find_opt sf_tbl z)
                                 with
                                 | Error e -> Error (Atome_error.App.Mf8_mt454_459 e)
                                 | Ok
                                     ( incident_energies_ev
                                     , product_zais
                                     , indep_yields
                                     , cum_yields
                                     , sf_product_zais
                                     , sf_yields ) ->
                                   let chi_delayed =
                                     if not is_fiss
                                     then Array.make (i_del * g) 0.0
                                     else if Array.length gn.chi_delayed = i_del * g
                                     then gn.chi_delayed
                                     else (
                                       [%log.t.warn
                                         assemble_log
                                           "fissile nuclide lacks MF5/MT455 chi_delayed; \
                                            copying chi_prompt"
                                           ~zai:(z : int)
                                           ~got:(Array.length gn.chi_delayed : int)
                                           ~expected:(i_del * g : int)];
                                       let arr = Array.make (i_del * g) 0.0 in
                                       for d = 0 to i_del - 1 do
                                         Array.blit gn.chi_prompt 0 arr (d * g) g
                                       done;
                                       arr)
                                   in
                                   let nu_delayed =
                                     if not is_fiss
                                     then Array.make (i_del * g) 0.0
                                     else (
                                       match gn.nu_delayed_per_family with
                                       | Some nd_fam when Array.length nd_fam = i_del * g
                                         -> nd_fam
                                       | _ ->
                                         if Array.exists (fun v -> v > 0.0) gn.nu_delayed
                                         then
                                           [%log.t.warn
                                             assemble_log
                                               "fissile nuclide lacks per-family \
                                                nu_delayed; splitting total uniformly"
                                               ~zai:(z : int)];
                                         let arr = Array.make (i_del * g) 0.0 in
                                         for d = 0 to i_del - 1 do
                                           for grp = 0 to g - 1 do
                                             arr.((d * g) + grp)
                                             <- gn.nu_delayed.(grp) /. float_of_int i_del
                                           done
                                         done;
                                         arr)
                                   in
                                   (match
                                      build_transmutation_for_nuclide
                                        ~zai:z
                                        ~gn
                                        ~g
                                        cfg.transmutation_entries
                                    with
                                    | Error e -> Error (Atome_error.App.Pipeline e)
                                    | Ok transmutation_branching ->
                                      let scatter_l =
                                        Array.init (l_max + 1) (fun l ->
                                          if l < Array.length gn.scatter_l
                                          then gendf_csr_to_bundle gn.scatter_l.(l)
                                          else empty_diag_csr g)
                                      in
                                      Ok
                                        { zai = gn.zai
                                        ; atomic_mass_amu = gn.atomic_mass_amu
                                        ; decay_lambda_s_inv
                                        ; lambda_sf_s_inv
                                        ; kappa_prompt_ev
                                        ; kappa_decay_ev
                                        ; kappa_capture_ev
                                        ; sigma_inf = gn.sigma_inf
                                        ; f_factors = gn.f_factors
                                        ; scatter_l
                                        ; chi_prompt = gn.chi_prompt
                                        ; chi_matrix =
                                            Option.map
                                              gendf_csr_to_bundle
                                              gn.fission_chi_mat
                                        ; chi_delayed
                                        ; nu_prompt = gn.nu_prompt
                                        ; nu_delayed
                                        ; decay_branching
                                        ; transmutation_branching
                                        ; fission_yields =
                                            { incident_energies_ev
                                            ; product_zais
                                            ; indep_yields
                                            ; cum_yields
                                            ; sf_product_zais
                                            ; sf_yields
                                            }
                                        })))
                            gnucs
                        in
                        let rec seq_results acc = function
                          | [] -> Ok (Array.of_list (List.rev acc))
                          | Ok x :: rest -> seq_results (x :: acc) rest
                          | Error e :: _ -> Error e
                        in
                        (match seq_results [] nuclides_res with
                         | Error _ as e -> e
                         | Ok nuclides ->
                           let raw_bundle =
                             { meta =
                                 { library_id = cfg.library_id
                                 ; sha256_provenance
                                 ; njoy_version = cfg.njoy_version
                                 ; openmc_version = cfg.openmc_version
                                 ; hdf5_version = cfg.hdf5_version
                                 ; energy_bounds_ev = g0.energy_bounds_ev
                                 ; delayed_lambda_s_inv
                                 ; legendre_order_max = l_max
                                 ; allow_upscatter = cfg.allow_upscatter
                                 ; temperature_grid_k = g0.temp_grid_k
                                 ; sigma0_grid_b = g0.sigma0_grid_b
                                 ; region_ids = cfg.region_ids
                                 ; rx_names = Gendf.rx_names
                                 ; rx_ss_names = Gendf.rx_ss_names
                                 }
                             ; inv_velocity_s_per_cm
                             ; escape_xs
                             ; decay_heat = cfg.decay_heat
                             ; sph_factors
                             ; pin_form_factors
                             ; nuclides
                             ; region_nuclides = [||]
                             ; covariances = [||]
                             }
                           in
                           (* Validation is performed once inside Writer.write_bundle. *)
                           [%log.t.debug
                             assemble_log
                               "assembled raw bundle"
                               ~nuclides:(Array.length nuclides : int)
                               ~groups:(g : int)
                               ~elapsed_ms:(elapsed_ms t_assemble : float)];
                           let collapse_with ~tgt ~fl ~cur =
                             let t_col = Unix.gettimeofday () in
                             match
                               Collapse.collapse_bundle
                                 ~log
                                 ~validate:false
                                 ~target_bounds_ev:tgt
                                 ~flux_spectrum:fl
                                 ?current_spectrum:cur
                                 raw_bundle
                             with
                             | Error e -> Error (Atome_error.App.Collapse e)
                             | Ok collapsed ->
                               [%log.t.info
                                 collapse_log
                                   "group collapse completed"
                                   ~g_fine:(g : int)
                                   ~g_coarse:(Array.length tgt - 1 : int)
                                   ~elapsed_ms:(elapsed_ms t_col : float)];
                               if cfg.region_spectra = []
                               then Ok collapsed
                               else (
                                 match
                                   compute_region_coarse_inv_vel
                                     ~fine_bounds:g0.energy_bounds_ev
                                     ~target_bounds:tgt
                                     ~region_ids:cfg.region_ids
                                     ~region_spectra:cfg.region_spectra
                                     ~default_flux:fl
                                     ~base_inv_vel
                                 with
                                 | Error e -> Error (Atome_error.App.Pipeline e)
                                 | Ok reg_iv ->
                                   Ok { collapsed with inv_velocity_s_per_cm = reg_iv })
                           in
                           let collapsed_res =
                             match cfg.target_bounds_ev, cfg.flux_spectrum with
                             | Some tgt, Some fl ->
                               collapse_with ~tgt ~fl ~cur:cfg.current_spectrum
                             | Some tgt, None when cfg.auto_slowing_down ->
                               let t_col = Unix.gettimeofday () in
                               let branches =
                                 if cfg.state_branches
                                 then Collapse.default_spx_state_branches ()
                                 else []
                               in
                               (match
                                  Collapse.collapse_bundle_multiregion_branched
                                    ~log
                                    ~validate:false
                                    ~channel_streaming:cfg.channel_streaming_limit
                                    ~target_bounds_ev:tgt
                                    ~default_temp_k:cfg.slowing_down_temp_k
                                    ~branches
                                    raw_bundle
                                with
                                | Error e -> Error (Atome_error.App.Collapse e)
                                | Ok collapsed ->
                                  [%log.t.info
                                    collapse_log
                                      "coupled multi-region collapse completed"
                                      ~g_fine:(g : int)
                                      ~g_coarse:(Array.length tgt - 1 : int)
                                      ~regions:
                                        (Array.length collapsed.region_nuclides : int)
                                      ~elapsed_ms:(elapsed_ms t_col : float)];
                                  if cfg.region_spectra = []
                                  then Ok collapsed
                                  else (
                                    match
                                      compute_region_coarse_inv_vel
                                        ~fine_bounds:g0.energy_bounds_ev
                                        ~target_bounds:tgt
                                        ~region_ids:cfg.region_ids
                                        ~region_spectra:cfg.region_spectra
                                        ~default_flux:(Array.make g 1.0)
                                        ~base_inv_vel
                                    with
                                    | Error e -> Error (Atome_error.App.Pipeline e)
                                    | Ok reg_iv ->
                                      (* The state-branch regions follow the configured
                                         regions: keep their collapsed [1/v] rows. *)
                                      let iv = collapsed.inv_velocity_s_per_cm in
                                      let n_base = Array.length reg_iv in
                                      let branch_iv =
                                        if Array.length iv > n_base
                                        then Array.sub iv n_base (Array.length iv - n_base)
                                        else [||]
                                      in
                                      Ok
                                        { collapsed with
                                          inv_velocity_s_per_cm =
                                            Array.append reg_iv branch_iv
                                        }))
                             | None, None ->
                               if cfg.region_spectra = []
                               then Ok raw_bundle
                               else (
                                 match
                                   compute_region_coarse_inv_vel
                                     ~fine_bounds:g0.energy_bounds_ev
                                     ~target_bounds:g0.energy_bounds_ev
                                     ~region_ids:cfg.region_ids
                                     ~region_spectra:cfg.region_spectra
                                     ~default_flux:(Array.make g 1.0)
                                     ~base_inv_vel
                                 with
                                 | Error e -> Error (Atome_error.App.Pipeline e)
                                 | Ok _ -> Ok raw_bundle)
                             | _ ->
                               Error (Atome_error.App.Pipeline Missing_collapse_spectrum)
                           in
                           (* Attach ERRORR covariances on the FINAL bundle energy grid so
                              1968G->33G collapsed bundles combine cleanly with 33G ERRORR
                              tapes while still rejecting any mismatched ERRORR grid. *)
                           let final_res =
                             Result.bind collapsed_res (fun b ->
                               Result.map
                                 (fun covariances -> { b with covariances })
                                 (build_covariances
                                    ~log
                                    cfg
                                    ~mat_liso
                                    ~energy_bounds_ev:b.meta.energy_bounds_ev
                                    ~nuclides:b.nuclides))
                           in
                           (match final_res with
                            | Error _ as e -> e
                            | Ok b ->
                              let t_write = Unix.gettimeofday () in
                              (match Writer.write_bundle ~out_dir b with
                               | Error e -> Error (Atome_error.App.Writer e)
                               | Ok sha ->
                                 [%log.t.info
                                   write_log
                                     "bundle written"
                                     (out_dir : string)
                                     ~elapsed_ms:(elapsed_ms t_write : float)];
                                 [%log.t.info
                                   log
                                     "pipeline build completed"
                                     ~library_id:(cfg.library_id : string)
                                     ~total_elapsed_ms:(elapsed_ms t_pipeline : float)];
                                 Ok sha)))))))))
  with
  | Sys_error msg | Failure msg -> Error (Atome_error.App.Pipeline (Build_io_error msg))
;;

(* - JSON Configuration Loader ---------------------------------------------- *)

let resolve_rel_path ~base_dir p =
  if Filename.is_relative p then Filename.concat base_dir p else p
;;

let parse_rx_id = function
  | `Int i -> Ok i
  | `String s ->
    (match String.lowercase_ascii (String.trim s) with
     | "capture" | "ng" | "(n,g)" -> Ok 0
     | "n2n" | "(n,2n)" -> Ok 1
     | "np" | "(n,p)" -> Ok 2
     | "nalpha" | "na" | "(n,alpha)" -> Ok 3
     | "nn_prime" | "inel" | "(n,n')" -> Ok 4
     | other -> Error (Atome_error.Pipeline.Unknown_transmutation_rx other))
  | _ -> Error Atome_error.Pipeline.Invalid_transmutation_rx_type
;;

(** Parses a JSON build configuration, resolving relative paths against the JSON
    directory. *)
let load_build_config_json ?(log = Atome_log.noop) path
  : (build_config, Atome_error.App.t) result
  =
  let log = Atome_log.with_tags log [ "stage", "config"; "path", path ] in
  try
    let base_dir = Filename.dirname path in
    let j = Yojson.Safe.from_file path in
    let module U = Yojson.Safe.Util in
    let runtime_h5_ver = Hdf5.libversion () in
    let str_list key =
      match U.member key j with
      | `Null -> []
      | v -> U.to_list v |> List.map U.to_string |> List.map (resolve_rel_path ~base_dir)
    in
    let float_arr_opt key =
      match U.member key j with
      | `Null -> None
      | v -> Some (U.to_list v |> List.map U.to_float |> Array.of_list)
    in
    let opt_str key =
      match U.member key j with
      | `Null -> None
      | v -> Some (resolve_rel_path ~base_dir (U.to_string v))
    in
    let version_or_warn key =
      match U.member key j with
      | `Null ->
        [%log.t.warn
          log "config field missing; marking unverified-default" ~field:(key : string)];
        "unverified-default"
      | v -> U.to_string v
    in
    let hdf5_version =
      match U.member "hdf5_version" j with
      | `Null -> runtime_h5_ver
      | v ->
        let cfg_v = U.to_string v in
        if cfg_v <> runtime_h5_ver
        then
          [%log.t.warn
            log
              "config hdf5_version differs from runtime libhdf5; recording runtime \
               version"
              ~config_version:(cfg_v : string)
              ~runtime_version:(runtime_h5_ver : string)];
        runtime_h5_ver
    in
    let region_ids =
      U.member "region_ids" j |> U.to_list |> List.map U.to_string |> Array.of_list
    in
    let bell_factor =
      match U.member "bell_factor" j with
      | `Null ->
        [%log.t.warn log "bell_factor missing; using default" ~default:(1.20 : float)];
        1.20
      | v -> U.to_float v
    in
    let mean_chord_cm =
      match float_arr_opt "mean_chord_cm" with
      | Some a -> a
      | None ->
        [%log.t.warn
          log "mean_chord_cm missing; using default" ~default_cm:(0.60 : float)];
        Array.make (max 1 (Array.length region_ids)) 0.60
    in
    let dancoff =
      match float_arr_opt "dancoff" with
      | Some a -> a
      | None ->
        [%log.t.warn log "dancoff missing; using default" ~default:(0.30 : float)];
        Array.make (max 1 (Array.length region_ids)) 0.30
    in
    let decay_heat =
      match float_arr_opt "decay_heat_alpha", float_arr_opt "decay_heat_lambda_s_inv" with
      | Some alpha_h, Some lambda_h_s_inv -> { alpha_h; lambda_h_s_inv }
      | None, None -> default_ans51_decay_heat
      | _ ->
        failwith
          "decay_heat_alpha and decay_heat_lambda_s_inv must both be present or both \
           omitted"
    in
    let region_spectra =
      match U.member "region_spectra" j with
      | `Null -> []
      | `Assoc pairs ->
        List.map
          (fun (reg, v) -> reg, U.to_list v |> List.map U.to_float |> Array.of_list)
          pairs
      | _ -> failwith "region_spectra must be a JSON object"
    in
    let kappa_capture_ev_by_zai =
      match U.member "kappa_capture_ev" j with
      | `Null -> []
      | `Assoc pairs -> List.map (fun (zs, v) -> int_of_string zs, U.to_float v) pairs
      | _ -> failwith "kappa_capture_ev must be a JSON object keyed by ZAI string"
    in
    let transmutation_entries =
      match U.member "transmutation_branching" j with
      | `Null -> []
      | v ->
        U.to_list v
        |> List.map (fun item ->
          let parent_zai = U.member "parent_zai" item |> U.to_int in
          let rx_id =
            match parse_rx_id (U.member "rx" item) with
            | Ok id -> id
            | Error err -> raise (Pipeline_config_error err)
          in
          let target_zai = U.member "target_zai" item |> U.to_int in
          let ratios =
            match U.member "isomeric_ratios" item with
            | `List xs -> List.map U.to_float xs |> Array.of_list
            | `Float f -> [| f |]
            | `Int i -> [| float_of_int i |]
            | _ -> failwith "isomeric_ratios must be float or float list"
          in
          { parent_zai; rx_id; target_zai; ratios })
    in
    let sph_openmc =
      match U.member "sph_openmc" j with
      | `Null -> None
      | obj ->
        let ref_statepoint_h5 =
          U.member "ref_statepoint_h5" obj |> U.to_string |> resolve_rel_path ~base_dir
        in
        let tally_id =
          match U.member "tally_id" obj with
          | `Null -> 1
          | v -> U.to_int v
        in
        let score_name =
          match U.member "score_name" obj with
          | `Null -> "flux"
          | v -> U.to_string v
        in
        let hom_statepoint_h5 =
          match U.member "hom_statepoint_h5" obj with
          | `Null -> None
          | v -> Some (U.to_string v |> resolve_rel_path ~base_dir)
        in
        let hom_flux =
          match U.member "hom_flux" obj with
          | `Null -> None
          | v -> Some (U.to_list v |> List.map U.to_float |> Array.of_list)
        in
        let region_vols =
          U.member "region_vols" obj |> U.to_list |> List.map U.to_float |> Array.of_list
        in
        Some
          { ref_statepoint_h5
          ; tally_id
          ; score_name
          ; hom_statepoint_h5
          ; hom_flux
          ; region_vols
          }
    in
    let target_bounds_ev =
      match U.member "target_bounds_ev" j with
      | `Null -> None
      | v ->
        Some (U.to_list v |> List.map U.to_float |> Array.of_list |> Array.map Units.ev)
    in
    let flux_spectrum = float_arr_opt "flux_spectrum" in
    let current_spectrum = float_arr_opt "current_spectrum" in
    let auto_slowing_down =
      match U.member "auto_slowing_down" j with
      | `Null -> false
      | v -> U.to_bool v
    in
    (* Rational streaming limit on the current spectrum of single-assembly channels
       (Collapse.spx_channel_chord_cm); [false] restores the plain B1 [J = D phi]. *)
    let channel_streaming_limit =
      match U.member "channel_streaming_limit" j with
      | `Null -> true
      | v -> U.to_bool v
    in
    (* Core-state branch regions (voided MOX, fuel at 600 / 1500 / 2500 K) next to the
       nominal ones (Collapse.default_spx_state_branches); [false] writes nominal data
       only. *)
    let state_branches =
      match U.member "state_branches" j with
      | `Null -> true
      | v -> U.to_bool v
    in
    let slowing_down_temp_k =
      match U.member "slowing_down_temp_k" j with
      | `Null -> 900.0
      | v -> U.to_float v
    in
    let delayed_lambda_s_inv =
      Option.map (Array.map Units.s_inv) (float_arr_opt "delayed_lambda_s_inv")
    in
    Ok
      { library_id = U.member "library_id" j |> U.to_string
      ; njoy_version = version_or_warn "njoy_version"
      ; openmc_version = version_or_warn "openmc_version"
      ; hdf5_version
      ; allow_upscatter =
          (match U.member "allow_upscatter" j with
           | `Null -> false
           | v -> U.to_bool v)
      ; delayed_lambda_s_inv
      ; region_ids
      ; region_spectra
      ; config_json_path = Some path
      ; gendf_files = str_list "gendf_files"
      ; mf1_mt458_files = str_list "mf1_mt458_files"
      ; mf8_mt457_files = str_list "mf8_mt457_files"
      ; mf8_mt454_files = str_list "mf8_mt454_files"
      ; mf8_mt459_files = str_list "mf8_mt459_files"
      ; sf_yield_files = str_list "sf_yield_files"
      ; errorr_files = str_list "errorr_files"
      ; sph_json = opt_str "sph_json"
      ; sph_openmc
      ; pin_recon_json = opt_str "pin_recon_json"
      ; target_bounds_ev
      ; flux_spectrum
      ; current_spectrum
      ; auto_slowing_down
      ; channel_streaming_limit
      ; state_branches
      ; slowing_down_temp_k
      ; bell_factor
      ; mean_chord_cm
      ; dancoff
      ; decay_heat
      ; kappa_capture_ev_by_zai
      ; transmutation_entries
      }
  with
  | Pipeline_config_error err ->
    (* Keep the config path in the message, as for every other JSON error. *)
    Error
      (Atome_error.App.Pipeline
         (Config_json_error { path; detail = Atome_error.Pipeline.to_string err }))
  | exn ->
    Error
      (Atome_error.App.Pipeline
         (Config_json_error { path; detail = Printexc.to_string exn }))
;;
