(* SPDX-License-Identifier: MIT *)

open Import

(* - constants section - *)

(** Default 7 temperatures [K] used by [njoy-errorr-deck]. *)
let jeff33_temp_grid_k = [| 293.6; 600.0; 900.0; 1200.0; 1500.0; 1800.0; 2500.0 |]

(** Default 8 background dilutions [barn] used by [njoy-errorr-deck]. *)
let jeff33_sigma0_grid_b = [| 1.0e10; 1.0e4; 1.0e3; 3.0e2; 1.0e2; 3.0e1; 1.0e1; 1.0 |]

(* - types section - *)

type collapse_flags =
  { stream : bool
  ; colorset : bool
  ; void_mox : bool
  ; fuel_temp_k : float option
  ; branches : bool
  ; core_map : string option
  ; pchip_s0 : bool
  ; rr_preserve : bool
  ; subgroup_mutual : int
  }

(* - internal helpers section - *)

let apply_env_spec ~level ~format spec =
  let tokens =
    spec
    |> String.split_on_char ','
    |> List.concat_map (String.split_on_char ':')
    |> List.map String.trim
    |> List.filter (fun s -> String.length s > 0)
  in
  let rec loop lvl fmt = function
    | [] -> Ok (lvl, fmt)
    | tok :: rest ->
      (match String.index_opt tok '=' with
       | Some eq ->
         let k = String.lowercase_ascii (String.trim (String.sub tok 0 eq)) in
         let v = String.trim (String.sub tok (eq + 1) (String.length tok - eq - 1)) in
         (match k with
          | "level" ->
            (match Atome_log.level_of_string v with
             | Some l -> loop l fmt rest
             | None -> Error ("invalid ATOME_LOG level: " ^ v))
          | "format" ->
            (match Atome_log.format_of_string v with
             | Some f -> loop lvl f rest
             | None -> Error ("invalid ATOME_LOG format: " ^ v))
          | _ -> Error ("unknown ATOME_LOG key: " ^ k))
       | None ->
         (match Atome_log.level_of_string tok with
          | Some l -> loop l fmt rest
          | None ->
            (match Atome_log.format_of_string tok with
             | Some f -> loop lvl f rest
             | None -> Error ("invalid ATOME_LOG token: " ^ tok))))
  in
  loop level format tokens
;;

let parse_log_options ?(env = Sys.getenv_opt "ATOME_LOG") (argv : string list)
  : (Atome_log.level * Atome_log.format * string list, string) result
  =
  let init =
    match env with
    | None -> Ok (Atome_log.Info, Atome_log.Text)
    | Some s -> apply_env_spec ~level:Atome_log.Info ~format:Atome_log.Text s
  in
  match init with
  | Error _ as e -> e
  | Ok (init_lvl, init_fmt) ->
    let starts_with ~prefix s =
      let lp = String.length prefix in
      String.length s >= lp && String.sub s 0 lp = prefix
    in
    let rec loop lvl fmt acc = function
      | [] -> Ok (lvl, fmt, List.rev acc)
      | "--log-level" :: v :: rest ->
        (match Atome_log.level_of_string v with
         | Some l -> loop l fmt acc rest
         | None -> Error ("invalid --log-level: " ^ v))
      | [ "--log-level" ] -> Error "missing value for --log-level"
      | "--log-format" :: v :: rest ->
        (match Atome_log.format_of_string v with
         | Some f -> loop lvl f acc rest
         | None -> Error ("invalid --log-format: " ^ v))
      | [ "--log-format" ] -> Error "missing value for --log-format"
      | arg :: rest when starts_with ~prefix:"--log-level=" arg ->
        let v = String.sub arg 12 (String.length arg - 12) in
        (match Atome_log.level_of_string v with
         | Some l -> loop l fmt acc rest
         | None -> Error ("invalid --log-level: " ^ v))
      | arg :: rest when starts_with ~prefix:"--log-format=" arg ->
        let v = String.sub arg 13 (String.length arg - 13) in
        (match Atome_log.format_of_string v with
         | Some f -> loop lvl f acc rest
         | None -> Error ("invalid --log-format: " ^ v))
      | arg :: rest -> loop lvl fmt (arg :: acc) rest
    in
    (match argv with
     | [] -> Ok (init_lvl, init_fmt, [])
     | prog :: rest ->
       (match loop init_lvl init_fmt [] rest with
        | Error _ as e -> e
        | Ok (lvl, fmt, args) -> Ok (lvl, fmt, prog :: args)))
;;

let emit_and_report ~log out_dir label bundle =
  match Writer.write_bundle ~out_dir bundle with
  | Ok sha -> Printf.printf "wrote %s bundle to %s (bundle_sha256=%s)\n" label out_dir sha
  | Error err ->
    [%log.t.error
      log
        "bundle emission failed"
        (label : string)
        (out_dir : string)
        ~error:(Atome_error.Writer.to_string err : string)];
    exit 1
;;

let parse_csv_strings s =
  String.split_on_char ',' s |> List.map String.trim |> Array.of_list
;;

let parse_csv_floats_opt s =
  let parts = String.split_on_char ',' s in
  let rec go acc = function
    | [] -> Some (Array.of_list (List.rev acc))
    | x :: rest ->
      (match Float.of_string_opt (String.trim x) with
       | Some v when Float.is_finite v -> go (v :: acc) rest
       | _ -> None)
  in
  go [] parts
;;

let emit_errorr_deck ~log za_s mat_s out_file mfcovs_s =
  let mfcovs =
    String.split_on_char ',' mfcovs_s
    |> List.map (fun s -> int_of_string_opt (String.trim s))
  in
  match int_of_string_opt za_s, int_of_string_opt mat_s with
  | Some za, Some mat when List.for_all Option.is_some mfcovs ->
    (match
       External_decks.emit_njoy2016_errorr_deck
         ~za
         ~mat
         ~library_name:"JEFF-3.3"
         ~temp_grid_k:jeff33_temp_grid_k
         ~sigma0_grid_b:jeff33_sigma0_grid_b
         ~energy_bounds_ev:Synthetic.ecco33_bounds_ev
         ~mfcovs:(List.filter_map Fun.id mfcovs)
     with
     | Error err ->
       [%log.t.error
         log
           "ERRORR deck generation failed"
           (za : int)
           (mat : int)
           ~error:(Atome_error.External_decks.to_string err : string)];
       exit 2
     | Ok deck ->
       Writer.write_file_string out_file deck;
       Printf.printf
         "wrote NJOY2016 GROUPR+ERRORR (mfcov %s) deck to %s\n"
         mfcovs_s
         out_file)
  | _ ->
    Printf.eprintf
      "usage: atome_service_a emit-njoy-errorr-deck <za> <mat> <out_file> [33,31,35]\n";
    exit 2
;;

(** Assemblies and pitch [cm] of an [atome-cli emit-core-map] JSON file, for
    [collapse-bundle --core-map]. *)
let load_core_map path =
  match Yojson.Safe.from_file path with
  | exception Sys_error e -> Error e
  | exception Yojson.Json_error e -> Error ("core map JSON: " ^ e)
  | j ->
    let module U = Yojson.Safe.Util in
    (match
       ( U.to_number (U.member "pitch_cold_cm" j)
       , List.map
           (fun a ->
             let z = U.to_string (U.member "zone" a) in
             match Core_spectrum.zone_of_string z with
             | Some zone ->
               Ok
                 { Core_spectrum.q = U.to_int (U.member "q" a)
                 ; r = U.to_int (U.member "r" a)
                 ; zone
                 }
             | None -> Error ("unknown assembly zone " ^ z))
           (U.to_list (U.member "assemblies" j)) )
     with
     | exception U.Type_error (e, _) -> Error ("core map JSON: " ^ e)
     | pitch, entries ->
       (match
          List.find_map
            (function
              | Error e -> Some e
              | Ok _ -> None)
            entries
        with
        | Some e -> Error e
        | None ->
          let cols = Array.of_list (List.filter_map Result.to_option entries) in
          if Array.length cols = 0
          then Error "core map has no assemblies"
          else Ok (cols, pitch)))
;;

(** [collapse-bundle]: reads a fine-group bundle (e.g. the raw ECCO-1968 one), collapses
    it onto ECCO-33 with the coupled multi-region slowing-down spectra (the
    [build-from-endf] path with [auto_slowing_down]) and writes the 33-group bundle. The
    incident-energy [chi_matrix] is used when the input bundle stores it (older bundles
    fall back to [chi_prompt]); fine-group covariances are dropped (they cannot be
    collapsed). [branches] also stores the core-state branch regions
    ([Collapse.default_spx_state_branches]). *)
let collapse_bundle_dir
  ~log
  ~channel_streaming
  ?(channel_current = Collapse.Rational_chord)
  ?(pchip_s0 = true)
  ?(rr_preserve = false)
  ?(subgroup_mutual = 0)
  ?core_map
  ?(region_mixtures = Collapse.default_spx_region_mixtures)
  ?(state_tag = "")
  ~branches
  in_dir
  out_dir
  =
  match Reader.read_bundle in_dir with
  | Error err ->
    [%log.t.error
      log
        "bundle read failed"
        (in_dir : string)
        ~error:(Atome_error.Reader.to_string err : string)];
    exit 1
  | Ok b ->
    (* Fine-group ERRORR covariances cannot be collapsed (they belong to the fine grid)
       and the 33-group result would not carry them: drop them with a warning. *)
    let b =
      if Array.length b.covariances = 0
      then b
      else (
        let dropped = Array.length b.covariances in
        [%log.t.warn
          log
            "dropping fine-group covariances before the collapse"
            ~nuclides:(dropped : int)];
        { b with covariances = [||] })
    in
    let branches =
      if branches
      then Collapse.default_spx_state_branches ~base:region_mixtures ()
      else []
    in
    let core_map_data =
      Option.map
        (fun path ->
          match load_core_map path with
          | Ok m -> m
          | Error e ->
            [%log.t.error log "core map load failed" (path : string) ~error:(e : string)];
            exit 1)
        core_map
    in
    (match
       Collapse.collapse_bundle_multiregion_branched
         ~log
         ~validate:false
         ~channel_streaming
         ~channel_current
         ~pchip_s0
         ~rr_preserve
         ~subgroup_mutual
         ?core_map:core_map_data
         ~target_bounds_ev:(Array.map Atome_units.Units.ev Synthetic.ecco33_bounds_ev)
         ~region_mixtures
         ~branches
         b
     with
     | Error err ->
       [%log.t.error
         log "bundle collapse failed" ~error:(Atome_error.Collapse.to_string err : string)];
       exit 1
     | Ok c ->
       let tag =
         (if channel_streaming then "+LOCAL33" else "+LOCAL33-NOSTREAM")
         ^ (match channel_current with
            | Collapse.Colorset_first_flight when channel_streaming -> "-CS"
            | _ -> "")
         ^ (if not pchip_s0 then "-LINEAR-S0" else "")
         ^ (if rr_preserve then "-RR" else "")
         ^ (if subgroup_mutual >= 2 then Printf.sprintf "-SG%d" subgroup_mutual else "")
         ^ (match core_map with
            | Some path -> "+CM-" ^ Filename.remove_extension (Filename.basename path)
            | None -> "")
         ^ state_tag
       in
       let c = { c with meta = { c.meta with library_id = c.meta.library_id ^ tag } } in
       (match Writer.write_bundle ~out_dir c with
        | Error err ->
          [%log.t.error
            log "bundle write failed" ~error:(Atome_error.Writer.to_string err : string)];
          exit 1
        | Ok sha ->
          Printf.printf "wrote collapsed bundle to %s (bundle_sha256=%s)\n" out_dir sha))
;;

(** Region mixtures and library-id tag of one perturbed core state for [collapse-bundle]
    (see [Collapse.spx_state_region_mixtures]). *)
let state_region_mixtures ~void_mox ~fuel_temp_k =
  let tag =
    (if void_mox then "+VOIDMOX" else "")
    ^
    match fuel_temp_k with
    | Some t -> Printf.sprintf "+FUEL%.0fK" t
    | None -> ""
  in
  Collapse.spx_state_region_mixtures ~void_mox ~fuel_temp_k (), tag
;;

(** [collapse-bundle] flags: [--no-channel-streaming], [--channel-colorset], [--void-mox],
    [--fuel-temp <K>], [--branches], [--core-map <emit-core-map JSON>]. [None] on an
    unknown flag or a non-positive temperature. *)
let parse_collapse_flags flags =
  let rec go acc = function
    | [] -> Some acc
    | "--no-channel-streaming" :: rest -> go { acc with stream = false } rest
    | "--channel-colorset" :: rest -> go { acc with colorset = true } rest
    | "--void-mox" :: rest -> go { acc with void_mox = true } rest
    | "--branches" :: rest -> go { acc with branches = true } rest
    | "--pchip-s0" :: rest -> go { acc with pchip_s0 = true } rest
    | "--linear-s0" :: rest -> go { acc with pchip_s0 = false } rest
    | "--rr-preserve" :: rest -> go { acc with rr_preserve = true } rest
    | "--subgroup-mutual" :: n :: rest ->
      (match int_of_string_opt n with
       | Some ((0 | 2 | 3) as nb) -> go { acc with subgroup_mutual = nb } rest
       | _ -> None)
    | "--core-map" :: path :: rest -> go { acc with core_map = Some path } rest
    | "--fuel-temp" :: t :: rest ->
      (match Float.of_string_opt t with
       | Some tk when Float.is_finite tk && tk > 0.0 ->
         go { acc with fuel_temp_k = Some tk } rest
       | _ -> None)
    | _ -> None
  in
  go
    { stream = true
    ; colorset = false
    ; void_mox = false
    ; fuel_temp_k = None
    ; branches = false
    ; core_map = None
    ; pchip_s0 = true
    ; rr_preserve = false
    ; subgroup_mutual = 0
    }
    flags
;;

(** Summary of one NJOY ERRORR output tape (what [build-from-endf] will read from it). *)
let inspect_errorr ~log path =
  match Atome_endf.Errorr.parse_file path with
  | Error err ->
    [%log.t.error
      log
        "ERRORR tape parse failed"
        (path : string)
        ~error:(Atome_error.Errorr.to_string err : string)];
    exit 1
  | Ok t ->
    let g = t.num_groups in
    Printf.printf
      "%s: MAT %d ZA %d AWR %.6g TEMPIN %.6g K NGN %d (%.6g .. %.6g eV)\n"
      path
      t.mat
      t.za
      t.awr
      t.temp_k
      g
      t.energy_bounds_ev.(g)
      t.energy_bounds_ev.(0);
    Printf.printf
      "  MF3 MTs: %s%s\n"
      (String.concat " " (List.map (fun (mt, _) -> string_of_int mt) t.xs_by_mt))
      (if Option.is_some t.chi then "; MF5/MT18 chi" else "");
    List.iter
      (fun (b : Atome_endf.Errorr.cov_block) ->
        let mutable diag_max = 0.0 in
        let mutable abs_max = 0.0 in
        for k = 0 to Array.length b.matrix - 1 do
          let v = b.matrix.(k) in
          abs_max <- Float.max abs_max (Float.abs v);
          if b.mt = b.mt1 && k / g = k mod g then diag_max <- Float.max diag_max v
        done;
        if b.mt = b.mt1
        then
          Printf.printf
            "  block MT %d x MT %d: max |cov| %.4g, max rel. std. dev. %.4g\n"
            b.mt
            b.mt1
            abs_max
            (Float.sqrt diag_max)
        else Printf.printf "  block MT %d x MT %d: max |cov| %.4g\n" b.mt b.mt1 abs_max)
      t.blocks;
    if t.other_material_blocks > 0
    then
      Printf.printf
        "  %d other-material partner block(s) ignored\n"
        t.other_material_blocks;
    List.iter
      (fun w -> Printf.printf "  warning: %s\n" (Atome_endf.Errorr.warning_to_string w))
      t.warnings
;;

let run_sph_vw ~log ?norm_region ref_h5 tally_id_s hom_h5 regs_csv n_groups_s out_json =
  match int_of_string_opt tally_id_s, int_of_string_opt n_groups_s with
  | Some tally_id, Some n_groups ->
    let region_ids = parse_csv_strings regs_csv in
    (match
       Sph.sph_vw_from_openmc_statepoint
         ~ref_h5_path:ref_h5
         ~tally_id
         ?norm_region
         ~hom_h5_path:hom_h5
         ~region_ids
         ~n_groups
         ()
     with
     | Error err ->
       [%log.t.error
         log "sph-vw computation failed" ~error:(Atome_error.Sph.to_string err : string)];
       exit 1
     | Ok tbl ->
       (match Sph.write_sph_json ~path:out_json tbl with
        | Error err ->
          [%log.t.error
            log
              "sph-vw write failed"
              (out_json : string)
              ~error:(Atome_error.Sph.to_string err : string)];
          exit 1
        | Ok () ->
          (match norm_region with
           | Some reg ->
             Printf.printf
               "wrote driver-normalized (%s) volume-weighted SPH factors to %s\n"
               reg
               out_json
           | None -> Printf.printf "wrote volume-weighted SPH factors to %s\n" out_json)))
  | _ ->
    Printf.eprintf
      "usage: atome_service_a sph-vw-from-openmc <ref.h5> <tally_id> <hom.h5> \
       <reg1,reg2> <G> <out.json> [--norm-region <reg>]\n";
    exit 2
;;

(* - functions section - *)

let run () =
  let min_level, format, args =
    match parse_log_options (Array.to_list Sys.argv) with
    | Ok v -> v
    | Error msg ->
      Printf.eprintf "log option error: %s\n" msg;
      exit 2
  in
  let sink =
    match min_level with
    | Atome_log.Off -> Atome_log.Sink.null
    | _ -> Atome_log.Sink.stderr ~format ()
  in
  let log = Atome_log.create ~min_level ~sink () in
  match args with
  | [ _; "version" ] -> Printf.printf "atome_service_a %s\n" Atome_endf.version
  | [ _; "emit-synthetic-2g"; out_dir ] ->
    emit_and_report ~log out_dir "synthetic-2g" (Synthetic.make_two_group_analytic ())
  | [ _; "emit-synthetic-ecco33"; out_dir ] ->
    emit_and_report ~log out_dir "synthetic-ecco33" (Synthetic.make_ecco33_smoke ())
  | [ _; "emit-synthetic-b10"; out_dir ] ->
    emit_and_report ~log out_dir "synthetic-b10" (Synthetic.make_b10_absorber_test ())
  | [ _; "emit-synthetic-spx-v15"; out_dir ] ->
    emit_and_report ~log out_dir "synthetic-spx-v15" (Synthetic.make_spx_v15_ecco33 ())
  | _ :: "collapse-bundle" :: in_dir :: out_dir :: flags ->
    (match parse_collapse_flags flags with
     | None ->
       Printf.eprintf
         "usage: atome_service_a collapse-bundle <in_dir> <out_dir> \
          [--no-channel-streaming] [--channel-colorset] [--void-mox] [--fuel-temp <K>] \
          [--branches] [--pchip-s0] [--linear-s0] [--rr-preserve] [--subgroup-mutual \
          <0|2|3>] [--core-map <json>]\n";
       exit 2
     | Some f ->
       let region_mixtures, state_tag =
         state_region_mixtures ~void_mox:f.void_mox ~fuel_temp_k:f.fuel_temp_k
       in
       collapse_bundle_dir
         ~log
         ~channel_streaming:f.stream
         ~channel_current:
           (if f.colorset then Collapse.Colorset_first_flight else Collapse.Rational_chord)
         ~pchip_s0:f.pchip_s0
         ~rr_preserve:f.rr_preserve
         ~subgroup_mutual:f.subgroup_mutual
         ?core_map:f.core_map
         ~region_mixtures
         ~state_tag
         ~branches:f.branches
         in_dir
         out_dir)
  | [ _; "build-from-endf"; config_json; out_dir ] ->
    (match Pipeline.load_build_config_json ~log config_json with
     | Error err ->
       [%log.t.error
         log
           "config load failed"
           (config_json : string)
           ~error:(Atome_error.App.to_string err : string)];
       exit 1
     | Ok cfg ->
       (match Pipeline.build_bundle ~log ~out_dir cfg with
        | Ok sha ->
          Printf.printf "built NuclearDataBundle at %s (bundle_sha256=%s)\n" out_dir sha
        | Error err ->
          [%log.t.error
            log
              "pipeline build failed"
              (out_dir : string)
              ~error:(Atome_error.App.to_string err : string)];
          exit 1))
  | [ _
    ; "sph-from-openmc"
    ; ref_h5
    ; tally_id_s
    ; hom_h5
    ; regs_csv
    ; vols_csv
    ; n_groups_s
    ; out_json
    ] ->
    (match
       ( int_of_string_opt tally_id_s
       , int_of_string_opt n_groups_s
       , parse_csv_floats_opt vols_csv )
     with
     | Some tally_id, Some n_groups, Some region_vols ->
       let region_ids = parse_csv_strings regs_csv in
       (match
          Sph.sph_from_openmc_statepoint
            ~ref_h5_path:ref_h5
            ~tally_id
            ~score:(Sph.Score_name "flux")
            ~hom_h5_path:hom_h5
            ~region_ids
            ~region_vols
            ~n_groups
            ()
        with
        | Error err ->
          [%log.t.error
            log "sph computation failed" ~error:(Atome_error.Sph.to_string err : string)];
          exit 1
        | Ok tbl ->
          (match Sph.write_sph_json ~path:out_json tbl with
           | Error err ->
             [%log.t.error
               log
                 "sph write failed"
                 (out_json : string)
                 ~error:(Atome_error.Sph.to_string err : string)];
             exit 1
           | Ok () -> Printf.printf "wrote SPH factors to %s\n" out_json))
     | _ ->
       Printf.eprintf
         "usage: atome_service_a sph-from-openmc <ref.h5> <tally_id> <hom.h5> \
          <reg1,reg2> <v1,v2> <G> <out.json>\n";
       exit 2)
  | [ _
    ; "sph-vw-from-openmc"
    ; ref_h5
    ; tally_id_s
    ; hom_h5
    ; regs_csv
    ; n_groups_s
    ; out_json
    ] -> run_sph_vw ~log ref_h5 tally_id_s hom_h5 regs_csv n_groups_s out_json
  | [ _
    ; "sph-vw-from-openmc"
    ; ref_h5
    ; tally_id_s
    ; hom_h5
    ; regs_csv
    ; n_groups_s
    ; out_json
    ; "--norm-region"
    ; norm_region
    ] ->
    run_sph_vw ~log ~norm_region ref_h5 tally_id_s hom_h5 regs_csv n_groups_s out_json
  | [ _; "emit-njoy-deck"; za_s; mat_s; out_file ] ->
    (match int_of_string_opt za_s, int_of_string_opt mat_s with
     | Some za, Some mat ->
       let deck =
         External_decks.emit_njoy2016_deck
           ~za
           ~mat
           ~library_name:"JEFF-3.3"
           ~temp_grid_k:jeff33_temp_grid_k
           ~sigma0_grid_b:jeff33_sigma0_grid_b
           ~energy_bounds_ev:Synthetic.ecco33_bounds_ev
       in
       Writer.write_file_string out_file deck;
       Printf.printf "wrote NJOY2016 deck to %s\n" out_file
     | _ ->
       Printf.eprintf "usage: atome_service_a emit-njoy-deck <za> <mat> <out_file>\n";
       exit 2)
  | [ _; "emit-njoy-ecco1968-deck"; za_s; mat_s; out_file ] ->
    (match int_of_string_opt za_s, int_of_string_opt mat_s with
     | Some za, Some mat ->
       let deck =
         External_decks.emit_njoy2016_ecco1968_deck
           ~za
           ~mat
           ~library_name:"JEFF-3.3"
           ~temp_grid_k:jeff33_temp_grid_k
           ~sigma0_grid_b:jeff33_sigma0_grid_b
       in
       Writer.write_file_string out_file deck;
       Printf.printf "wrote NJOY2016 ECCO-1968 deck to %s\n" out_file
     | _ ->
       Printf.eprintf
         "usage: atome_service_a emit-njoy-ecco1968-deck <za> <mat> <out_file>\n";
       exit 2)
  | [ _; "emit-njoy-errorr-deck"; za_s; mat_s; out_file ] ->
    emit_errorr_deck ~log za_s mat_s out_file "33,31,35"
  | [ _; "emit-njoy-errorr-deck"; za_s; mat_s; out_file; mfcovs_s ] ->
    emit_errorr_deck ~log za_s mat_s out_file mfcovs_s
  | [ _; "inspect-errorr"; path ] -> inspect_errorr ~log path
  | [ _; "attach-covariances"; base_dir; cov_dir; out_dir ] ->
    (match Reader.read_bundle base_dir, Reader.read_bundle cov_dir with
     | Error err, _ ->
       [%log.t.error
         log
           "base bundle read failed"
           (base_dir : string)
           ~error:(Atome_error.Reader.to_string err : string)];
       exit 1
     | _, Error err ->
       [%log.t.error
         log
           "covariance source bundle read failed"
           (cov_dir : string)
           ~error:(Atome_error.Reader.to_string err : string)];
       exit 1
     | Ok base, Ok cov_source ->
       (match Covariance.attach_covariances ~base ~cov_source with
        | Error err ->
          [%log.t.error
            log
              "attach-covariances failed"
              ~error:(Atome_error.Covariance.to_string err : string)];
          exit 1
        | Ok merged ->
          let n_cov = Array.length merged.covariances in
          let n_pins_added =
            Array.length merged.pin_form_factors - Array.length base.pin_form_factors
          in
          [%log.t.info
            log
              "attached covariances"
              ~covariances:(n_cov : int)
              ~pin_regions_copied:(n_pins_added : int)
              ~library_id:(merged.meta.library_id : string)];
          emit_and_report ~log out_dir "Schema 2.0 merged" merged))
  | [ _; "emit-openmc-supercell"; out_dir ] ->
    (match
       External_decks.emit_openmc_supercell_xml
         ~out_dir
         ~energy_bounds_ev:Synthetic.ecco33_bounds_ev
     with
     | Ok () -> Printf.printf "wrote OpenMC supercell XMLs to %s\n" out_dir
     | Error err ->
       [%log.t.error
         log
           "openmc xml emission failed"
           (out_dir : string)
           ~error:(Atome_error.External_decks.to_string err : string)];
       exit 1)
  | [ _; "emit-openmc-tier1-decks"; out_dir ] ->
    (match
       External_decks.emit_openmc_tier1_decks
         ~out_dir
         ~energy_bounds_ev:Synthetic.ecco33_bounds_ev
     with
     | Ok () -> Printf.printf "wrote OpenMC Tier 1 decks to %s\n" out_dir
     | Error err ->
       [%log.t.error
         log
           "openmc tier1 emission failed"
           (out_dir : string)
           ~error:(Atome_error.External_decks.to_string err : string)];
       exit 1)
  | [ _
    ; "pin-recon-from-openmc"
    ; statepoint_h5
    ; tally_id_s
    ; region_id
    ; n_pins_s
    ; out_json
    ] ->
    (match int_of_string_opt tally_id_s, int_of_string_opt n_pins_s with
     | Some tally_id, Some n_pins ->
       (match
          Sph.extract_pin_form_factors_from_openmc
            ~h5_path:statepoint_h5
            ~tally_id
            ~n_pins
            ()
        with
        | Error err ->
          [%log.t.error
            log
              "pin-recon extraction failed"
              (statepoint_h5 : string)
              ~error:(Atome_error.Sph.to_string err : string)];
          exit 1
        | Ok ff ->
          (match Sph.write_pin_recon_json ~path:out_json [| region_id, ff |] with
           | Error err ->
             [%log.t.error
               log
                 "pin-recon write failed"
                 (out_json : string)
                 ~error:(Atome_error.Sph.to_string err : string)];
             exit 1
           | Ok () ->
             Printf.printf "wrote pin form factors (%d pins) to %s\n" n_pins out_json))
     | _ ->
       Printf.eprintf
         "usage: atome_service_a pin-recon-from-openmc <statepoint.h5> <tally_id> \
          <region_id> <n_pins> <out.json>\n";
       exit 2)
  | [ _; "atg-analyze-bundle"; bundle_dir ] ->
    (match Reader.read_bundle bundle_dir with
     | Error err ->
       [%log.t.error
         log
           "atg-analyze-bundle read failed"
           (bundle_dir : string)
           ~error:(Atome_error.Reader.to_string err : string)];
       exit 1
     | Ok b ->
       let rep = Atg_compress.analyze_bundle ~tolerances:[| 1.0e-3; 1.0e-6; 1.0e-9 |] b in
       print_string (Atg_compress.format_csv rep))
  | [ _; "atg-analyze-bundle"; bundle_dir; out_csv ] ->
    (match Reader.read_bundle bundle_dir with
     | Error err ->
       [%log.t.error
         log
           "atg-analyze-bundle read failed"
           (bundle_dir : string)
           ~error:(Atome_error.Reader.to_string err : string)];
       exit 1
     | Ok b ->
       let rep = Atg_compress.analyze_bundle ~tolerances:[| 1.0e-3; 1.0e-6; 1.0e-9 |] b in
       Atg_compress.write_csv ~path:out_csv rep;
       Printf.printf
         "wrote ATG bundle analysis (%d bondarenko, %d scatter) to %s\n"
         (List.length rep.bondarenko)
         (List.length rep.scatter)
         out_csv)
  | _ ->
    Printf.eprintf
      "usage: atome_service_a [--log-level <debug|info|warn|error|off>] [--log-format \
       <text|sexp>] (or ATOME_LOG=warn,sexp / ATOME_LOG=level=warn,format=sexp; flags \
       win; default info,text on stderr) <version | emit-synthetic-2g <dir> | \
       emit-synthetic-ecco33 <dir> | emit-synthetic-b10 <dir> | emit-synthetic-spx-v15 \
       <dir> | build-from-endf <cfg.json> <dir> | collapse-bundle <in_dir> <out_dir> \
       [--no-channel-streaming] [--channel-colorset] [--pchip-s0] [--linear-s0] \
       [--rr-preserve] [--subgroup-mutual <0|2|3>] [--void-mox] [--fuel-temp <K>] \
       [--branches] [--core-map <json>] | attach-covariances <base_dir> <cov_dir> \
       <out_dir> | atg-analyze-bundle <bundle_dir> [out_csv] | sph-from-openmc <ref.h5> \
       <tid> <hom.h5> <regs> <vols> <G> <out.json> | sph-vw-from-openmc <ref.h5> <tid> \
       <hom.h5> <regs> <G> <out.json> | pin-recon-from-openmc <sp.h5> <tid> <reg> \
       <n_pins> <out.json> | emit-njoy-deck <za> <mat> <file> | emit-njoy-ecco1968-deck \
       <za> <mat> <file> | emit-njoy-errorr-deck <za> <mat> <file> [33,31,35] | \
       inspect-errorr <tape> | emit-openmc-supercell <dir> | emit-openmc-tier1-decks \
       <dir>>\n";
    exit 2
;;
