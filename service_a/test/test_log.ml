(* SPDX-License-Identifier: MIT *)

(** Unit and integration tests bounded to [Atome_log], CLI logging options, structured
    diagnostics in [Collapse]/[Sph]/[Pipeline], deterministic parallel replay, and bundle
    SHA-256 invariance under logging. *)

open Atome_units
open Atome_bundle
open Atome_log.Syntax

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(* Level filtering, laziness, and formats *)

(** Verifies level filtering, [set_level], and strict laziness (arguments of disabled log
    statements are never evaluated). *)
let test_level_filtering_and_laziness () =
  let buf, sink = Atome_log.Sink.create_buffer () in
  let log = Atome_log.create ~min_level:Warn ~sink () in
  let evals = ref 0 in
  let expensive () =
    incr evals;
    42
  in
  [%log.t.debug log "debug suppressed" ~v:(expensive () : int)];
  [%log.t.info log "info suppressed" ~v:(expensive () : int)];
  Alcotest.(check int) "disabled levels evaluate zero arguments" 0 !evals;
  Alcotest.(check int)
    "no entries emitted below Warn"
    0
    (List.length (Atome_log.Sink.buffer_entries buf));
  [%log.t.warn log "warn emitted" ~v:(expensive () : int)];
  [%log.t.error log "error emitted" ~code:(7 : int)];
  Alcotest.(check int) "enabled warn evaluated once" 1 !evals;
  Alcotest.(check int)
    "two entries emitted"
    2
    (List.length (Atome_log.Sink.buffer_entries buf));
  Atome_log.set_level log Debug;
  [%log.t.debug log "debug now enabled" ~v:(expensive () : int)];
  Alcotest.(check int) "debug evaluated after set_level" 2 !evals;
  Atome_log.set_level log Off;
  [%log.t.error log "error suppressed when Off" ~v:(expensive () : int)];
  Alcotest.(check int) "Off suppresses even Error lazily" 2 !evals
;;

(** Verifies [with_tags], human-readable [Text] rendering, and [Sexp] line rendering. *)
let test_tags_and_formats () =
  let tbuf, tsink = Atome_log.Sink.create_text_buffer ~format:Text () in
  let sbuf, ssink = Atome_log.Sink.create_text_buffer ~format:Sexp () in
  let tlog =
    Atome_log.create ~min_level:Info ~sink:tsink ()
    |> fun l -> Atome_log.with_tags l [ "stage", "collapse"; "zai", "26056" ]
  in
  let slog =
    Atome_log.create ~min_level:Info ~sink:ssink ()
    |> fun l -> Atome_log.with_tags l [ "stage", "collapse"; "zai", "26056" ]
  in
  [%log.t.warn tlog "scatter rescale" ~groups:(3 : int) ~min_scale:(0.95 : float)];
  [%log.t.warn slog "scatter rescale" ~groups:(3 : int) ~min_scale:(0.95 : float)];
  let text_out = Atome_log.Sink.text_buffer_contents tbuf in
  let sexp_out = Atome_log.Sink.text_buffer_contents sbuf in
  Alcotest.(check bool)
    "text contains level, tags, label, and fields"
    true
    (Test_support.contains_substring ~needle:"WARN [stage=collapse zai=26056]" text_out
     && Test_support.contains_substring ~needle:"scatter rescale" text_out
     && Test_support.contains_substring ~needle:"groups=3" text_out
     && Test_support.contains_substring ~needle:"min_scale=0.95" text_out);
  Alcotest.(check bool)
    "sexp line has canonical level/tags/msg s-expression"
    true
    (Test_support.contains_substring ~needle:"(level warn)" sexp_out
     && Test_support.contains_substring
          ~needle:"(tags(stage collapse)(zai 26056))"
          sexp_out
     && Test_support.contains_substring ~needle:"(msg(\"scatter rescale\"" sexp_out
     && String.ends_with ~suffix:")\n" sexp_out)
;;

(* Domain diagnostics: collapse and SPH *)

(** Verifies [Collapse.collapse_bundle] logs the structured scatter-matrix rescale summary
    and [Sph.solve_sph_fixed_point] logs convergence iterations and residual. *)
let test_collapse_and_sph_diagnostics () =
  let b = Synthetic.make_two_group_analytic () in
  (* Inflate off-diagonal l=0 scattering on nuclide 0 so closure triggers rescaling. *)
  let nuc0 = b.nuclides.(0) in
  let inflated_s0 : Types.csr_matrix =
    { n_rows = 2
    ; n_cols = 2
    ; indptr = [| 0; 2; 4 |]
    ; indices = [| 0; 1; 0; 1 |]
    ; values = [| 1.0; 100.0; 100.0; 1.0 |]
    }
  in
  let nuc0_bad = { nuc0 with scatter_l = [| inflated_s0; nuc0.scatter_l.(1) |] } in
  let b_rescale = { b with nuclides = [| nuc0_bad; b.nuclides.(1) |] } in
  let cbuf, csink = Atome_log.Sink.create_buffer () in
  let clog = Atome_log.create ~min_level:Warn ~sink:csink () in
  (match
     Collapse.collapse_bundle
       ~log:clog
       ~validate:false
       ~target_bounds_ev:b.meta.energy_bounds_ev
       ~flux_spectrum:[| 1.0; 1.0 |]
       b_rescale
   with
   | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
   | Ok _ ->
     let entries = Atome_log.Sink.buffer_entries cbuf in
     let rescale_entry =
       List.find_opt
         (fun (e : Atome_log.Entry.t) -> e.label = Some "scatter matrix closure rescale")
         entries
     in
     (match rescale_entry with
      | None -> Alcotest.fail "expected scatter matrix closure rescale warning"
      | Some e ->
        Alcotest.(check bool) "level is Warn" true (e.level = `Warn);
        Alcotest.(check (option string))
          "stage tag is collapse"
          (Some "collapse")
          (List.assoc_opt "stage" e.tags);
        Alcotest.(check (option string))
          "zai matches nuclide 0"
          (Some (Int.to_string (Nuclide_id.to_int nuc0.zai)))
          (List.assoc_opt "zai" e.fields);
        Alcotest.(check (option string))
          "2 groups rescaled"
          (Some "2")
          (List.assoc_opt "groups_rescaled" e.fields);
        Alcotest.(check bool)
          "min_scale field present"
          true
          (Option.is_some (List.assoc_opt "min_scale" e.fields));
        Alcotest.(check (option string))
          "negative_diags field present"
          (Some "0")
          (List.assoc_opt "negative_diags" e.fields)));
  let sbuf, ssink = Atome_log.Sink.create_buffer () in
  let slog = Atome_log.create ~min_level:Info ~sink:ssink () in
  let ref_flux = [| 4.0; 2.0; 1.0; 0.5 |] in
  let region_vols = [| 10.0; 2.0 |] in
  match
    Sph.solve_sph_fixed_point
      ~log:slog
      ~ref_flux
      ~region_vols
      ~n_groups:2
      ~tol:1e-9
      ~eval_hom_flux:(fun mu -> Ok (Array.mapi (fun i f -> f *. mu.(i)) ref_flux))
      ()
  with
  | Error err -> Alcotest.fail (Atome_error.Sph.to_string err)
  | Ok _ ->
    let entries = Atome_log.Sink.buffer_entries sbuf in
    let conv_entry =
      List.find_opt
        (fun (e : Atome_log.Entry.t) -> e.label = Some "sph fixed-point converged")
        entries
    in
    (match conv_entry with
     | None -> Alcotest.fail "expected sph fixed-point converged info log"
     | Some e ->
       Alcotest.(check (option string))
         "stage tag is sph"
         (Some "sph")
         (List.assoc_opt "stage" e.tags);
       Alcotest.(check bool)
         "iterations and final_residual fields present"
         true
         (Option.is_some (List.assoc_opt "iterations" e.fields)
          && Option.is_some (List.assoc_opt "final_residual" e.fields)))
;;

(* Deterministic parallel replay and bundle SHA invariance *)

(** [buffered_child] stamps worker entries with the parent sink's clock when they are
    emitted (not when replayed), stays timestamp-free under a clockless parent, and
    inherits the parent's level. *)
let test_buffered_child_stamps_at_emission () =
  let clocked =
    Atome_log.create
      ~min_level:Info
      ~sink:(Atome_log.Sink.stderr ~clock:(Some (fun () -> "T-emit")) ~format:Text ())
      ()
  in
  let buf, child = Atome_log.buffered_child clocked in
  [%log.t.info child "worker step"];
  (match Atome_log.Sink.buffer_entries buf with
   | [ e ] ->
     Alcotest.(check (option string)) "stamped at emission" (Some "T-emit") e.time
   | l -> Alcotest.failf "expected one entry, got %d" (List.length l));
  let clockless =
    Atome_log.create
      ~min_level:Info
      ~sink:(Atome_log.Sink.stderr ~clock:None ~format:Text ())
      ()
  in
  let buf2, child2 = Atome_log.buffered_child clockless in
  [%log.t.info child2 "worker step"];
  (match Atome_log.Sink.buffer_entries buf2 with
   | [ e ] -> Alcotest.(check (option string)) "no clock, no stamp" None e.time
   | l -> Alcotest.failf "expected one entry, got %d" (List.length l));
  Atome_log.set_level clocked Warn;
  let buf3, child3 = Atome_log.buffered_child clocked in
  [%log.t.info child3 "filtered by the inherited level"];
  Alcotest.(check int)
    "child inherits the parent's level"
    0
    (List.length (Atome_log.Sink.buffer_entries buf3))
;;

(** Verifies parallel domain workers writing into per-task buffer loggers replay in exact
    deterministic task order regardless of domain scheduling. *)
let test_parallel_deterministic_replay () =
  let worker_task idx =
    let buf, sink = Atome_log.Sink.create_buffer () in
    let log = Atome_log.create ~min_level:Info ~sink () in
    [%log.t.info log "worker step" ~task:(idx : int)];
    idx, Atome_log.Sink.buffer_entries buf
  in
  let inputs = Iarray.init 32 Fun.id in
  let run_once () =
    let results = Par.map ~domains:4 worker_task inputs in
    let main_buf, main_sink = Atome_log.Sink.create_buffer () in
    let main_log = Atome_log.create ~min_level:Info ~sink:main_sink () in
    Array.iter
      (function
        | Error exn -> raise exn
        | Ok (_, entries) -> Atome_log.replay main_log entries)
      results;
    List.filter_map
      (fun (e : Atome_log.Entry.t) -> List.assoc_opt "task" e.fields)
      (Atome_log.Sink.buffer_entries main_buf)
  in
  let expected = List.init 32 Int.to_string in
  Alcotest.(check (list string)) "replay run 1 deterministic" expected (run_once ());
  Alcotest.(check (list string)) "replay run 2 deterministic" expected (run_once ())
;;

(** Verifies [bundle.h5] SHA-256 and [manifest.json] are byte-identical whether logging
    runs at [Debug] or [Off], and confirms pipeline stage timings are emitted at [Debug]. *)
let test_bundle_sha_invariant_under_logging () =
  let cfg_path = Test_support.find_fixture "build_config.json" in
  let dbg_buf, dbg_sink = Atome_log.Sink.create_buffer () in
  let dbg_log = Atome_log.create ~min_level:Debug ~sink:dbg_sink () in
  let off_log = Atome_log.create ~min_level:Off ~sink:Atome_log.Sink.null () in
  let cfg_dbg =
    match Pipeline.load_build_config_json ~log:dbg_log cfg_path with
    | Ok c -> c
    | Error err -> Alcotest.fail (Atome_error.App.to_string err)
  in
  let cfg_off =
    match Pipeline.load_build_config_json ~log:off_log cfg_path with
    | Ok c -> c
    | Error err -> Alcotest.fail (Atome_error.App.to_string err)
  in
  let tmp_dbg = Filename.concat (Filename.get_temp_dir_name ()) "atome_log_sha_dbg" in
  let tmp_off = Filename.concat (Filename.get_temp_dir_name ()) "atome_log_sha_off" in
  Test_support.cleanup_bundle_dir tmp_dbg;
  Test_support.cleanup_bundle_dir tmp_off;
  Fun.protect
    ~finally:(fun () ->
      Test_support.cleanup_bundle_dir tmp_dbg;
      Test_support.cleanup_bundle_dir tmp_off)
    (fun () ->
      match
        ( Pipeline.build_bundle ~log:dbg_log ~out_dir:tmp_dbg cfg_dbg
        , Pipeline.build_bundle ~log:off_log ~out_dir:tmp_off cfg_off )
      with
      | Error err, _ | _, Error err -> Alcotest.fail (Atome_error.App.to_string err)
      | Ok sha_dbg, Ok sha_off ->
        Alcotest.(check string) "bundle SHA-256 identical (Debug vs Off)" sha_off sha_dbg;
        let m_dbg =
          Test_support.read_all_file (Filename.concat tmp_dbg "manifest.json")
        in
        let m_off =
          Test_support.read_all_file (Filename.concat tmp_off "manifest.json")
        in
        Alcotest.(check string) "manifest.json identical (Debug vs Off)" m_off m_dbg;
        let entries = Atome_log.Sink.buffer_entries dbg_buf in
        let has_label lbl =
          List.exists (fun (e : Atome_log.Entry.t) -> e.label = Some lbl) entries
        in
        Alcotest.(check bool)
          "ingest timing logged"
          true
          (has_label "parallel ingestion completed");
        Alcotest.(check bool) "write timing logged" true (has_label "bundle written");
        Alcotest.(check bool)
          "pipeline completion logged"
          true
          (has_label "pipeline build completed"))
;;

(* CLI flag parsing, stdout, and exit codes *)

let find_cli_exe () =
  let exe_dir = Filename.dirname Sys.executable_name in
  let cands =
    [ Filename.concat exe_dir "../bin/main.exe"; "../bin/main.exe"; "bin/main.exe" ]
  in
  List.find_opt Sys.file_exists cands
;;

let run_cli ~exe args =
  let tmp_out = Filename.temp_file "atome_cli_out_" ".txt" in
  let tmp_err = Filename.temp_file "atome_cli_err_" ".txt" in
  Fun.protect
    ~finally:(fun () ->
      (try Sys.remove tmp_out with
       | _ -> ());
      try Sys.remove tmp_err with
      | _ -> ())
    (fun () ->
      let quoted_args = String.concat " " (List.map Filename.quote args) in
      let cmd =
        Printf.sprintf
          "%s %s >%s 2>%s"
          (Filename.quote exe)
          quoted_args
          (Filename.quote tmp_out)
          (Filename.quote tmp_err)
      in
      let rc = Sys.command cmd in
      rc, Test_support.read_all_file tmp_out, Test_support.read_all_file tmp_err)
;;

(** Verifies [--log-level], [--log-format], [ATOME_LOG] precedence, stdout preservation,
    sexp stderr emission, and CLI exit codes. *)
let test_cli_flags_stdout_and_exit_codes () =
  (match Cli.parse_log_options ~env:(Some "warn,sexp") [ "prog"; "version" ] with
   | Ok (Atome_log.Warn, Atome_log.Sexp, [ "prog"; "version" ]) -> ()
   | _ -> Alcotest.fail "expected ATOME_LOG=warn,sexp parsed");
  (match
     Cli.parse_log_options
       ~env:(Some "warn,sexp")
       [ "prog"; "--log-level"; "debug"; "--log-format=text"; "version" ]
   with
   | Ok (Atome_log.Debug, Atome_log.Text, [ "prog"; "version" ]) -> ()
   | _ -> Alcotest.fail "expected CLI flags to override ATOME_LOG");
  Alcotest.(check bool)
    "invalid log level rejected"
    true
    (Result.is_error (Cli.parse_log_options ~env:None [ "prog"; "--log-level"; "bogus" ]));
  match find_cli_exe () with
  | None -> Alcotest.fail "bin/main.exe not found in test sandbox"
  | Some exe ->
    let rc_off, out_off, err_off = run_cli ~exe [ "--log-level"; "off"; "version" ] in
    let rc_dbg, out_dbg, _ =
      run_cli ~exe [ "--log-level"; "debug"; "--log-format"; "sexp"; "version" ]
    in
    Alcotest.(check int) "version exit 0 (off)" 0 rc_off;
    Alcotest.(check int) "version exit 0 (debug)" 0 rc_dbg;
    Alcotest.(check string) "version stdout unchanged" out_off out_dbg;
    Alcotest.(check string) "version stderr empty when off" "" err_off;
    let rc_err, out_err, err_sexp =
      run_cli
        ~exe
        [ "--log-format"
        ; "sexp"
        ; "build-from-endf"
        ; "/nonexistent_atome_cfg.json"
        ; "/tmp/x"
        ]
    in
    Alcotest.(check int) "missing config exits 1" 1 rc_err;
    Alcotest.(check string) "missing config stdout empty" "" out_err;
    Alcotest.(check bool)
      "error logged once as sexp on stderr"
      true
      (Test_support.contains_substring ~needle:"(level error)" err_sexp
       && Test_support.contains_substring ~needle:"config load failed" err_sexp);
    let rc_bad, _, _ = run_cli ~exe [ "--log-level"; "nope"; "version" ] in
    Alcotest.(check int) "invalid --log-level exits 2" 2 rc_bad
;;

let suite =
  [ Alcotest.test_case
      "level_filtering_and_laziness"
      `Quick
      test_level_filtering_and_laziness
  ; Alcotest.test_case "tags_and_formats" `Quick test_tags_and_formats
  ; Alcotest.test_case
      "collapse_and_sph_diagnostics"
      `Quick
      test_collapse_and_sph_diagnostics
  ; Alcotest.test_case
      "parallel_deterministic_replay"
      `Quick
      test_parallel_deterministic_replay
  ; Alcotest.test_case
      "buffered_child_stamps_at_emission"
      `Quick
      test_buffered_child_stamps_at_emission
  ; Alcotest.test_case
      "bundle_sha_invariant_under_logging"
      `Quick
      test_bundle_sha_invariant_under_logging
  ; Alcotest.test_case
      "cli_flags_stdout_and_exit_codes"
      `Quick
      test_cli_flags_stdout_and_exit_codes
  ]
;;
