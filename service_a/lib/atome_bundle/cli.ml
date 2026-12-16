let emit_and_report out_dir label bundle =
  match Writer.write_bundle ~out_dir bundle with
  | Ok sha -> Printf.printf "wrote %s bundle to %s (bundle_sha256=%s)\n" label out_dir sha
  | Error msg ->
    Printf.eprintf "bundle error (%s): %s\n" label msg;
    exit 1
;;

let parse_csv_strings s =
  String.split_on_char ',' s |> List.map String.trim |> Array.of_list
;;

let parse_csv_floats s =
  String.split_on_char ',' s
  |> List.map (fun x -> float_of_string (String.trim x))
  |> Array.of_list
;;

let jeff33_temp_grid_k = [| 293.6; 600.0; 900.0; 1200.0; 1500.0; 1800.0; 2500.0 |]
let jeff33_sigma0_grid_b = [| 1.0e10; 1.0e4; 1.0e3; 3.0e2; 1.0e2; 3.0e1; 1.0e1; 1.0 |]

let emit_errorr_deck za_s mat_s out_file mfcovs_s =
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
     | Error msg ->
       Printf.eprintf "errorr deck error: %s\n" msg;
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

(** Summary of one NJOY ERRORR output tape (what [build-from-endf] will read from it). *)
let inspect_errorr path =
  match Atome_endf.Errorr.parse_file path with
  | Error msg ->
    Printf.eprintf "errorr tape error (%s): %s\n" path msg;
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
        let diag_max = ref 0.0 in
        let abs_max = ref 0.0 in
        Array.iteri
          (fun k v ->
            abs_max := Float.max !abs_max (Float.abs v);
            if b.mt = b.mt1 && k / g = k mod g then diag_max := Float.max !diag_max v)
          b.matrix;
        if b.mt = b.mt1
        then
          Printf.printf
            "  block MT %d x MT %d: max |cov| %.4g, max rel. std. dev. %.4g\n"
            b.mt
            b.mt1
            !abs_max
            (Float.sqrt !diag_max)
        else Printf.printf "  block MT %d x MT %d: max |cov| %.4g\n" b.mt b.mt1 !abs_max)
      t.blocks;
    if t.other_material_blocks > 0
    then
      Printf.printf
        "  %d other-material partner block(s) ignored\n"
        t.other_material_blocks;
    List.iter (fun w -> Printf.printf "  warning: %s\n" w) t.warnings
;;

let run () =
  match Array.to_list Sys.argv with
  | [ _; "version" ] -> Printf.printf "atome_service_a %s\n" Atome_endf.version
  | [ _; "emit-synthetic-2g"; out_dir ] ->
    emit_and_report out_dir "synthetic-2g" (Synthetic.make_two_group_analytic ())
  | [ _; "emit-synthetic-ecco33"; out_dir ] ->
    emit_and_report out_dir "synthetic-ecco33" (Synthetic.make_ecco33_smoke ())
  | [ _; "emit-synthetic-b10"; out_dir ] ->
    emit_and_report out_dir "synthetic-b10" (Synthetic.make_b10_absorber_test ())
  | [ _; "emit-synthetic-spx-v15"; out_dir ] ->
    emit_and_report out_dir "synthetic-spx-v15" (Synthetic.make_spx_v15_ecco33 ())
  | [ _; "build-from-endf"; config_json; out_dir ] ->
    (match Pipeline.load_build_config_json config_json with
     | Error msg ->
       Printf.eprintf "config error: %s\n" msg;
       exit 1
     | Ok cfg ->
       (match Pipeline.build_bundle ~out_dir cfg with
        | Ok sha ->
          Printf.printf "built NuclearDataBundle at %s (bundle_sha256=%s)\n" out_dir sha
        | Error msg ->
          Printf.eprintf "pipeline error: %s\n" msg;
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
    (match int_of_string_opt tally_id_s, int_of_string_opt n_groups_s with
     | Some tally_id, Some n_groups ->
       let region_ids = parse_csv_strings regs_csv in
       let region_vols = parse_csv_floats vols_csv in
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
        | Error msg ->
          Printf.eprintf "sph error: %s\n" msg;
          exit 1
        | Ok tbl ->
          (match Sph.write_sph_json ~path:out_json tbl with
           | Error msg ->
             Printf.eprintf "sph write error: %s\n" msg;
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
    ] ->
    (match int_of_string_opt tally_id_s, int_of_string_opt n_groups_s with
     | Some tally_id, Some n_groups ->
       let region_ids = parse_csv_strings regs_csv in
       (match
          Sph.sph_vw_from_openmc_statepoint
            ~ref_h5_path:ref_h5
            ~tally_id
            ~hom_h5_path:hom_h5
            ~region_ids
            ~n_groups
            ()
        with
        | Error msg ->
          Printf.eprintf "sph-vw error: %s\n" msg;
          exit 1
        | Ok tbl ->
          (match Sph.write_sph_json ~path:out_json tbl with
           | Error msg ->
             Printf.eprintf "sph-vw write error: %s\n" msg;
             exit 1
           | Ok () -> Printf.printf "wrote volume-weighted SPH factors to %s\n" out_json))
     | _ ->
       Printf.eprintf
         "usage: atome_service_a sph-vw-from-openmc <ref.h5> <tally_id> <hom.h5> \
          <reg1,reg2> <G> <out.json> [--norm-region <reg>]\n";
       exit 2)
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
    (match int_of_string_opt tally_id_s, int_of_string_opt n_groups_s with
     | Some tally_id, Some n_groups ->
       let region_ids = parse_csv_strings regs_csv in
       (match
          Sph.sph_vw_from_openmc_statepoint
            ~ref_h5_path:ref_h5
            ~tally_id
            ~norm_region
            ~hom_h5_path:hom_h5
            ~region_ids
            ~n_groups
            ()
        with
        | Error msg ->
          Printf.eprintf "sph-vw error: %s\n" msg;
          exit 1
        | Ok tbl ->
          (match Sph.write_sph_json ~path:out_json tbl with
           | Error msg ->
             Printf.eprintf "sph-vw write error: %s\n" msg;
             exit 1
           | Ok () ->
             Printf.printf
               "wrote driver-normalized (%s) volume-weighted SPH factors to %s\n"
               norm_region
               out_json))
     | _ ->
       Printf.eprintf
         "usage: atome_service_a sph-vw-from-openmc <ref.h5> <tally_id> <hom.h5> \
          <reg1,reg2> <G> <out.json> [--norm-region <reg>]\n";
       exit 2)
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
    emit_errorr_deck za_s mat_s out_file "33,31,35"
  | [ _; "emit-njoy-errorr-deck"; za_s; mat_s; out_file; mfcovs_s ] ->
    emit_errorr_deck za_s mat_s out_file mfcovs_s
  | [ _; "inspect-errorr"; path ] -> inspect_errorr path
  | [ _; "emit-openmc-supercell"; out_dir ] ->
    (match
       External_decks.emit_openmc_supercell_xml
         ~out_dir
         ~energy_bounds_ev:Synthetic.ecco33_bounds_ev
     with
     | Ok () -> Printf.printf "wrote OpenMC supercell XMLs to %s\n" out_dir
     | Error msg ->
       Printf.eprintf "openmc xml error: %s\n" msg;
       exit 1)
  | [ _; "emit-openmc-tier1-decks"; out_dir ] ->
    (match
       External_decks.emit_openmc_tier1_decks
         ~out_dir
         ~energy_bounds_ev:Synthetic.ecco33_bounds_ev
     with
     | Ok () -> Printf.printf "wrote OpenMC Tier 1 decks to %s\n" out_dir
     | Error msg ->
       Printf.eprintf "openmc tier1 error: %s\n" msg;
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
        | Error msg ->
          Printf.eprintf "pin-recon error: %s\n" msg;
          exit 1
        | Ok ff ->
          (match Sph.write_pin_recon_json ~path:out_json [| region_id, ff |] with
           | Error msg ->
             Printf.eprintf "pin-recon write error: %s\n" msg;
             exit 1
           | Ok () ->
             Printf.printf "wrote pin form factors (%d pins) to %s\n" n_pins out_json))
     | _ ->
       Printf.eprintf
         "usage: atome_service_a pin-recon-from-openmc <statepoint.h5> <tally_id> \
          <region_id> <n_pins> <out.json>\n";
       exit 2)
  | _ ->
    Printf.eprintf
      "usage: atome_service_a <version | emit-synthetic-2g <dir> | emit-synthetic-ecco33 \
       <dir> | emit-synthetic-b10 <dir> | emit-synthetic-spx-v15 <dir> | build-from-endf \
       <cfg.json> <dir> | sph-from-openmc <ref.h5> <tid> <hom.h5> <regs> <vols> <G> \
       <out.json> | sph-vw-from-openmc <ref.h5> <tid> <hom.h5> <regs> <G> <out.json> | \
       pin-recon-from-openmc <sp.h5> <tid> <reg> <n_pins> <out.json> | emit-njoy-deck \
       <za> <mat> <file> | emit-njoy-errorr-deck <za> <mat> <file> [33,31,35] | \
       inspect-errorr <tape> | emit-openmc-supercell <dir> | emit-openmc-tier1-decks \
       <dir>>\n";
    exit 2
;;
