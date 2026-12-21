(* SPDX-License-Identifier: MIT *)

(** Unit and property tests bounded to [Atome_endf.Errorr], [Atome_bundle.Covariance], and
    [External_decks.emit_njoy2016_errorr_deck]. *)

open Atome_units
open Atome_endf

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(** Stress-tests [Covariance.sym_eigen], [psd_clip], and [lower_factor_of_square_root] on
    a dense 150x150 symmetric indefinite matrix and checks 1e-12 reconstruction residuals. *)
let test_sym_eigen_large_150 () =
  let n = 150 in
  let a = Array.make (n * n) 0.0 in
  for i = 0 to n - 1 do
    for j = i to n - 1 do
      let v =
        if i = j
        then (0.04 *. Float.sin (float_of_int (i + 1))) +. 0.02
        else
          0.015
          *. Float.cos (float_of_int ((i * 7) + (j * 13)))
          /. float_of_int (1 + abs (i - j))
      in
      a.((i * n) + j) <- v;
      a.((j * n) + i) <- v
    done
  done;
  let w, v = Atome_bundle.Covariance.sym_eigen a n in
  let mutable max_recon = 0.0 in
  for i = 0 to n - 1 do
    for j = i to n - 1 do
      let mutable s = 0.0 in
      for k = 0 to n - 1 do
        s <- s +. (v.((i * n) + k) *. w.(k) *. v.((j * n) + k))
      done;
      max_recon <- Float.max max_recon (Float.abs (s -. a.((i * n) + j)))
    done
  done;
  Alcotest.(check bool)
    (Printf.sprintf "sym_eigen 150x150 reconstruction err=%.3e < 1e-12" max_recon)
    true
    (max_recon < 1e-12);
  let cl = Atome_bundle.Covariance.psd_clip a n in
  let l = Atome_bundle.Covariance.lower_factor_of_square_root cl.sqrt_factor n in
  let llt_err = Atome_bundle.Covariance.max_abs_llt_error l cl.clipped n in
  Alcotest.(check bool)
    (Printf.sprintf "LQ 150x150 max |L L^T - C_clip|=%.3e < 1e-12" llt_err)
    true
    (llt_err < 1e-12)
;;

(** Verifies NJOY2016 ERRORR deck generation (MF31/33/35 runs, actinide vs structural
    nuclide reaction lists, and rejection of unsupported MF=34 or duplicate entries). *)
let test_errorr_deck () =
  let open Atome_bundle in
  let bounds = [| 1.0e7; 1.0e5; 1.0e3; 1.0; 1.0e-5 |] in
  let temps = [| 600.0; 1200.0 |] in
  let s0 = [| 1.0e10; 1.0e2; 10.0 |] in
  let plain =
    External_decks.emit_njoy2016_deck
      ~za:92235
      ~mat:9228
      ~library_name:"JEFF-3.3"
      ~temp_grid_k:temps
      ~sigma0_grid_b:s0
      ~energy_bounds_ev:bounds
  in
  (* G+1 = 5 bounds fill a line: closing '/' stays on that line so the next read works. *)
  Alcotest.(check int)
    "no lone '/' line in the GROUPR deck"
    0
    (Test_support.count_lines_equal plain "/");
  let errorr mfcovs =
    External_decks.emit_njoy2016_errorr_deck
      ~za:92235
      ~mat:9228
      ~library_name:"JEFF-3.3"
      ~temp_grid_k:temps
      ~sigma0_grid_b:s0
      ~energy_bounds_ev:bounds
      ~mfcovs
  in
  match errorr [ 33; 31; 35 ] with
  | Error err -> Alcotest.fail (Atome_error.External_decks.to_string err)
  | Ok deck ->
    let groupr_part = String.sub plain 0 (String.length plain - String.length "stop\n") in
    Alcotest.(check bool)
      "ERRORR deck starts with the unchanged GROUPR deck"
      true
      (String.length deck > String.length groupr_part
       && String.sub deck 0 (String.length groupr_part) = groupr_part);
    Alcotest.(check int)
      "three errorr runs"
      3
      (Test_support.count_lines_equal deck "errorr");
    Alcotest.(check int) "one stop" 1 (Test_support.count_lines_equal deck "stop");
    Alcotest.(check bool)
      "deck ends with stop"
      true
      (String.ends_with ~suffix:"\nstop\n" deck);
    List.iter
      (fun card ->
        Alcotest.(check int) ("card " ^ card) 1 (Test_support.count_lines_equal deck card))
      [ "-21 0 25 31 0 0 /"
      ; "-21 0 25 32 0 0 /"
      ; "-21 0 25 33 0 0 /"
      ; "0 33 /"
      ; "0 31 /"
      ; "0 35 1 1 -1 2.0e6 /"
      ];
    Alcotest.(check int)
      "matd ign=1 iwt=4 relative"
      3
      (Test_support.count_lines_equal deck "9228 1 4 1 1 /");
    Alcotest.(check int)
      "tempin = first GROUPR temperature"
      3
      (Test_support.count_lines_equal deck "0 600 /");
    Alcotest.(check int)
      "ngn card per run (+ GROUPR)"
      4
      (Test_support.count_lines_equal deck "4 /");
    Alcotest.(check int)
      "iwt=4 weight card per run (+ GROUPR)"
      4
      (Test_support.count_lines_equal deck "0.10 0.0253 8.2085e5 1.40e6 /");
    Alcotest.(check int)
      "no lone '/' line in the ERRORR deck"
      0
      (Test_support.count_lines_equal deck "/");
    (match errorr [ 33 ] with
     | Ok d ->
       Alcotest.(check int) "mfcov subset" 1 (Test_support.count_lines_equal d "errorr")
     | Error err -> Alcotest.fail (Atome_error.External_decks.to_string err));
    (match errorr [] with
     | Error Atome_error.External_decks.Empty_mfcovs -> ()
     | _ -> Alcotest.fail "expected Empty_mfcovs");
    (match errorr [ 34 ] with
     | Error (Atome_error.External_decks.Unsupported_mfcovs [ 34 ]) -> ()
     | _ -> Alcotest.fail "expected Unsupported_mfcovs [34]");
    (match errorr [ 33; 33 ] with
     | Error Atome_error.External_decks.Duplicate_mfcov -> ()
     | _ -> Alcotest.fail "expected Duplicate_mfcov");
    (* Non-actinides have no MF3/MT18 on tape 24: omit 452/455/456 nubar/chi cards. *)
    (match
       External_decks.emit_njoy2016_errorr_deck
         ~za:11023
         ~mat:1125
         ~library_name:"JEFF-3.3"
         ~temp_grid_k:temps
         ~sigma0_grid_b:s0
         ~energy_bounds_ev:bounds
         ~mfcovs:[ 33 ]
     with
     | Error err -> Alcotest.fail (Atome_error.External_decks.to_string err)
     | Ok na_deck ->
       Alcotest.(check bool)
         "Na-23 keeps 3/, 6/, 3 259"
         true
         (Test_support.contains_substring ~needle:" 3/\n" na_deck
          && Test_support.contains_substring ~needle:" 6/\n" na_deck
          && Test_support.contains_substring ~needle:" 3 259 '1/v'/\n" na_deck);
       List.iter
         (fun forbidden ->
           Alcotest.(check bool)
             ("Na-23 omits " ^ forbidden)
             false
             (Test_support.contains_substring ~needle:forbidden na_deck))
         [ "3 452"; "3 455"; "3 456"; "5 455" ])
;;

(** Parses [errorr_mini_4g.tape] and verifies energy/group reversal from NJOY ascending to
    Atome descending order, sparse zero rows, MF35/MT18 -> 1018 mapping, and malformed
    ERRORR tape rejections. *)
let test_errorr_parser_fixture () =
  match Errorr.parse_file (Test_support.find_fixture "errorr_mini_4g.tape") with
  | Error err -> Alcotest.fail (Atome_error.Errorr.to_string err)
  | Ok (t : Errorr.tape) ->
    Alcotest.(check int) "ZA" 92235 t.za;
    Alcotest.(check int) "MAT" 9228 t.mat;
    Alcotest.(check (float 1e-9)) "AWR" 233.025 t.awr;
    Alcotest.(check (float 1e-9)) "TEMPIN" 600.0 t.temp_k;
    Alcotest.(check int) "NGN" 4 t.num_groups;
    Alcotest.(check (array (float 1e-12)))
      "bounds reversed to descending"
      [| 1.0e7; 1.0e5; 1.0e3; 1.0; 1.0e-5 |]
      t.energy_bounds_ev;
    Alcotest.(check (list int)) "MF3 MTs" [ 2; 18; 102; 456 ] (List.map fst t.xs_by_mt);
    Alcotest.(check (array (float 1e-12)))
      "MF3/MT2 reversed (group 0 = highest energy)"
      [| 4.0; 11.0; 11.8; 15.0 |]
      (List.assoc 2 t.xs_by_mt);
    Alcotest.(check (option (array (float 1e-12))))
      "MF5/MT18 chi reversed"
      (Some [| 0.75; 0.25; 1.0e-3; 1.0e-6 |])
      t.chi;
    Alcotest.(check (list (pair int int)))
      "blocks (MF35/MT18 -> 1018), other-material partner dropped"
      [ 2, 2; 2, 18; 2, 102; 18, 18; 18, 102; 102, 102; 456, 456; 1018, 1018 ]
      (List.map (fun (b : Errorr.cov_block) -> b.mt, b.mt1) t.blocks);
    Alcotest.(check int) "other-material partners counted" 1 t.other_material_blocks;
    Alcotest.(check int) "one warning" 1 (List.length t.warnings);
    let block mt mt1 =
      (List.find (fun (b : Errorr.cov_block) -> b.mt = mt && b.mt1 = mt1) t.blocks).matrix
    in
    let at m g g' = m.((g * 4) + g') in
    let b2 = block 2 2 in
    Alcotest.(check (float 1e-15)) "NJOY (4,4) -> Atome (0,0)" 1.6e-3 (at b2 0 0);
    Alcotest.(check (float 1e-15)) "NJOY (2,4) -> Atome (2,0)" 5.0e-5 (at b2 2 0);
    Alcotest.(check (float 1e-15)) "NJOY (4,2) -> Atome (0,2)" 5.0e-5 (at b2 0 2);
    Alcotest.(check (array (float 0.0)))
      "omitted row IG=1 (Atome group 3) is zero"
      (Array.make 4 0.0)
      (Array.sub b2 12 4);
    let b18_102 = block 18 102 in
    Alcotest.(check (float 1e-15)) "cross (18 g0, 102 g1)" 5.0e-5 (at b18_102 0 1);
    Alcotest.(check (float 1e-15)) "cross (18 g1, 102 g1)" 1.5e-4 (at b18_102 1 1);
    Alcotest.(check (float 0.0)) "cross (18 g1, 102 g0) absent" 0.0 (at b18_102 1 0);
    let chi = block 1018 1018 in
    Alcotest.(check (float 1e-15)) "chi row IG=2, column IG2=1" 2.0e-3 (at chi 2 3);
    Alcotest.(check (float 0.0)) "chi row IG=1 omitted (asymmetric)" 0.0 (at chi 3 2);
    (* Negative tape format cases *)
    (match Errorr.parse_string "" with
     | Error Atome_error.Errorr.Missing_mf1_mt451 -> ()
     | _ -> Alcotest.fail "expected Missing_mf1_mt451 on empty tape");
    Alcotest.(check bool)
      "GENDF tape rejected (MF1/MT451 layout differs)"
      true
      (Result.is_error (Errorr.parse_file (Test_support.find_fixture "mini_4g.gendf")));
    let text =
      Test_support.read_all_file (Test_support.find_fixture "errorr_mini_4g.tape")
    in
    let lines = String.split_on_char '\n' text in
    let keep n = String.concat "\n" (List.filteri (fun i _ -> i < n) lines) in
    (match Errorr.parse_string (keep 29) with
     | Error (Atome_error.Errorr.Unclosed_covariance_matrix _) -> ()
     | _ -> Alcotest.fail "expected Unclosed_covariance_matrix");
    let swap_ngn =
      String.concat
        "\n"
        (List.map
           (fun l ->
             if String.length l = 80
                && String.sub l 66 9 = "922833  2"
                && String.sub l 33 11 = "          2"
             then String.sub l 0 55 ^ "          5" ^ String.sub l 66 14
             else l)
           lines)
    in
    (match Errorr.parse_string swap_ngn with
     | Error (Atome_error.Errorr.Partner_ngn_mismatch { got = 5; expected = 4; _ }) -> ()
     | _ -> Alcotest.fail "expected Partner_ngn_mismatch")
;;

let parse_fixture_tape () =
  match Errorr.parse_file (Test_support.find_fixture "errorr_mini_4g.tape") with
  | Ok t -> t
  | Error err -> Alcotest.fail (Atome_error.Errorr.to_string err)
;;

(** Verifies cross-reaction assembly, mirror symmetry, PSD clipping of an indefinite MF35
    chi block, lower-triangular factoring, and rejection of mismatched ZAI/bounds. *)
let test_covariance_assembly () =
  let open Atome_bundle in
  let t = parse_fixture_tape () in
  let bounds = [| 1.0e7; 1.0e5; 1.0e3; 1.0; 1.0e-5 |] in
  let log_buf, log_sink = Atome_log.Sink.create_buffer () in
  let log = Atome_log.create ~min_level:Atome_log.Debug ~sink:log_sink () in
  (match
     Covariance.covariances_of_tapes
       ~log
       ~energy_bounds_ev:bounds
       ~nuclide_zais:[ 110230; 922350 ]
       [ "fixture", t ]
   with
   | Error err -> Alcotest.fail (Atome_error.Covariance.to_string err)
   | Ok covs ->
     Alcotest.(check int) "one nuclide" 1 (Array.length covs);
     let entries = Atome_log.Sink.buffer_entries log_buf in
     let labelled l =
       List.filter (fun (e : Atome_log.Entry.t) -> e.label = Some l) entries
     in
     Alcotest.(check int)
       "skipped partner at debug"
       1
       (List.length (labelled "ERRORR partner skipped (other material)"));
     Alcotest.(check int)
       "other-material count at info"
       1
       (List.length (labelled "ERRORR other-material partner blocks ignored"));
     (match labelled "covariance assembled with PSD clip" with
      | [ e ] ->
        Alcotest.(check bool) "clip summary is a warning" true (e.level = `Warn);
        Alcotest.(check (option string))
          "clip summary carries the ZAI"
          (Some "922350")
          (List.assoc_opt "zai" e.fields);
        Alcotest.(check (option string))
          "clip summary carries n_negative"
          (Some "1")
          (List.assoc_opt "n_negative" e.fields)
      | l -> Alcotest.failf "expected one PSD-clip summary, got %d" (List.length l));
     let c = covs.(0) in
     Alcotest.(check int) "ZAI 922350" 922350 (Nuclide_id.to_int c.zai);
     Alcotest.(check (array int))
       "reaction order 2, 18, 102, nubar 456 (no 452), chi"
       [| 2; 18; 102; 456; 1018 |]
       c.reactions;
     let g = 4 in
     let n = 20 in
     Alcotest.(check int) "N*N rel_cov" (n * n) (Array.length c.rel_cov);
     let cov r g1 r' g2 = c.rel_cov.((((r * g) + g1) * n) + (r' * g) + g2) in
     Alcotest.(check (float 1e-15)) "MT2 g0 variance" 1.6e-3 (cov 0 0 0 0);
     Alcotest.(check (float 1e-15)) "cross MT18 g0 x MT102 g1" 5.0e-5 (cov 1 0 2 1);
     Alcotest.(check (float 1e-15)) "mirror MT102 g1 x MT18 g0" 5.0e-5 (cov 2 1 1 0);
     Alcotest.(check (float 1e-15)) "cross MT2 g0 x MT102 g0" (-2.0e-5) (cov 0 0 2 0);
     Alcotest.(check (float 1e-15)) "rank-1 nubar block" 1.0e-4 (cov 3 0 3 3);
     Alcotest.(check (float 0.0)) "no MT2 x chi correlation" 0.0 (cov 0 0 4 1);
     Alcotest.(check bool)
       "non-PSD chi block was clipped"
       true
       (c.clip_frobenius_rel > 1e-4 && c.clip_frobenius_rel < 1.0);
     let mutable max_diag = 0.0 in
     for i = 0 to n - 1 do
       max_diag <- Float.max max_diag c.rel_cov.((i * n) + i);
       Alcotest.(check bool) "diag >= 0" true (c.rel_cov.((i * n) + i) >= 0.0);
       for j = 0 to n - 1 do
         Alcotest.(check (float 0.0))
           "exactly symmetric"
           c.rel_cov.((i * n) + j)
           c.rel_cov.((j * n) + i);
         if j > i
         then
           Alcotest.(check (float 0.0))
             "factor lower-triangular"
             0.0
             c.factor.((i * n) + j)
       done
     done;
     Alcotest.(check bool)
       "L L^T = rel_cov"
       true
       (Covariance.max_abs_llt_error c.factor c.rel_cov n <= 1e-12 *. max_diag);
     let w, _ = Covariance.sym_eigen c.rel_cov n in
     Alcotest.(check bool)
       "clipped matrix PSD"
       true
       (Array.for_all (fun x -> x >= -1e-15) w));
  Alcotest.(check bool)
    "ZAI outside the bundle rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:bounds
          ~nuclide_zais:[ 110230 ]
          [ "fixture", t ]));
  Alcotest.(check bool)
    "bound mismatch rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:[| 1.0e7; 1.0e5; 2.0e3; 1.0; 1.0e-5 |]
          ~nuclide_zais:[ 922350 ]
          [ "fixture", t ]));
  Alcotest.(check bool)
    "group count mismatch rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:[| 1.0e7; 1.0e3; 1.0e-5 |]
          ~nuclide_zais:[ 922350 ]
          [ "fixture", t ]));
  Alcotest.(check bool)
    "duplicate block across tapes rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:bounds
          ~nuclide_zais:[ 922350 ]
          [ "a", t; "b", t ]));
  let neg_var =
    { t with
      blocks =
        List.map
          (fun (b : Errorr.cov_block) ->
            if b.mt = 2 && b.mt1 = 2
            then
              { b with
                matrix = Array.mapi (fun k v -> if k = 0 then -1.0e-3 else v) b.matrix
              }
            else b)
          t.blocks
    }
  in
  Alcotest.(check bool)
    "negative variance rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:bounds
          ~nuclide_zais:[ 922350 ]
          [ "neg", neg_var ]))
;;

(** End-to-end schema 2.0.0 pipeline test: ERRORR ingestion -> `/uq/covariances` HDF5 +
    manifest bump -> provenance inclusion -> refusal to collapse covariances. *)
let test_covariance_bundle_v20_round_trip () =
  let open Atome_bundle in
  let cfg_path = Test_support.find_fixture "build_config_cov.json" in
  match Pipeline.load_build_config_json cfg_path with
  | Error err -> Alcotest.fail (Atome_error.App.to_string err)
  | Ok cfg ->
    Alcotest.(check int) "errorr_files loaded" 1 (List.length cfg.errorr_files);
    let tmp_dir = Filename.concat (Filename.get_temp_dir_name ()) "atome_cov_v20_test" in
    Test_support.cleanup_bundle_dir tmp_dir;
    (match Pipeline.build_bundle ~out_dir:tmp_dir cfg with
     | Error err -> Alcotest.fail (Atome_error.App.to_string err)
     | Ok _ ->
       let mj = Yojson.Safe.from_file (Filename.concat tmp_dir "manifest.json") in
       Alcotest.(check string)
         "schema_version 2.0.0"
         "2.0.0"
         Yojson.Safe.Util.(member "schema_version" mj |> to_string);
       Alcotest.(check (list int))
         "manifest uq_covariance_zais"
         [ 922350 ]
         Yojson.Safe.Util.(member "uq_covariance_zais" mj |> to_list |> List.map to_int);
       let prov = Yojson.Safe.Util.(member "sha256_provenance" mj |> to_string) in
       Hdf5.with_readonly_file (Filename.concat tmp_dir "bundle.h5") (fun fid ->
         let p = "/uq/covariances/92_235_0" in
         List.iter
           (fun d ->
             Alcotest.(check bool) (p ^ d ^ " exists") true (Hdf5.exists fid (p ^ d)))
           [ "/zai"; "/reactions"; "/rel_cov"; "/factor"; "/clip_frobenius_rel" ];
         Alcotest.(check (array int64))
           "zai"
           [| 922350L |]
           (Hdf5.read_i64_flat fid (p ^ "/zai"));
         Alcotest.(check (array int64))
           "reactions"
           [| 2L; 18L; 102L; 456L; 1018L |]
           (Hdf5.read_i64_flat fid (p ^ "/reactions"));
         let dims, rel_cov = Hdf5.read_f64_shaped fid (p ^ "/rel_cov") in
         Alcotest.(check (array int)) "rel_cov dims N x N" [| 20; 20 |] dims;
         let fdims, factor = Hdf5.read_f64_shaped fid (p ^ "/factor") in
         Alcotest.(check (array int)) "factor dims N x N" [| 20; 20 |] fdims;
         let cdims, clip = Hdf5.read_f64_shaped fid (p ^ "/clip_frobenius_rel") in
         Alcotest.(check (array int)) "clip dims [1]" [| 1 |] cdims;
         Alcotest.(check (float 1e-15)) "rel_cov MT2 g0 variance" 1.6e-3 rel_cov.(0);
         Alcotest.(check bool) "clip > 0" true (clip.(0) > 0.0);
         Alcotest.(check bool)
           "stored L L^T = stored rel_cov"
           true
           (Covariance.max_abs_llt_error factor rel_cov 20 <= 1e-15));
       let tmp_dir2 = tmp_dir ^ "_noerrorr" in
       Test_support.cleanup_bundle_dir tmp_dir2;
       (match Pipeline.build_bundle ~out_dir:tmp_dir2 { cfg with errorr_files = [] } with
        | Error err -> Alcotest.fail (Atome_error.App.to_string err)
        | Ok _ ->
          let mj2 = Yojson.Safe.from_file (Filename.concat tmp_dir2 "manifest.json") in
          Alcotest.(check string)
            "without covariances the schema stays 1.0.0"
            "1.0.0"
            Yojson.Safe.Util.(member "schema_version" mj2 |> to_string);
          Alcotest.(check bool)
            "no uq_covariance_zais without covariances"
            true
            (Yojson.Safe.Util.member "uq_covariance_zais" mj2 = `Null);
          Alcotest.(check bool)
            "provenance includes the ERRORR tapes"
            true
            (prov <> Yojson.Safe.Util.(member "sha256_provenance" mj2 |> to_string));
          Test_support.cleanup_bundle_dir tmp_dir2);
       Test_support.cleanup_bundle_dir tmp_dir);
    let tmp_bad =
      Filename.concat (Filename.get_temp_dir_name ()) "atome_cov_collapse_test"
    in
    Test_support.cleanup_bundle_dir tmp_bad;
    Alcotest.(check bool)
      "errorr_files + collapse rejected"
      true
      (Result.is_error
         (Pipeline.build_bundle
            ~out_dir:tmp_bad
            { cfg with
              target_bounds_ev = Some (Array.map Units.ev [| 1.0e7; 1.0e5; 1.0e-5 |])
            ; flux_spectrum = Some [| 0.45; 0.30; 0.15; 0.10 |]
            }));
    Alcotest.(check bool) "no bundle left behind" false (Sys.file_exists tmp_bad)
;;

(** Verifies [Validate] rejections on malformed covariance matrices and [Collapse] guard. *)
let test_covariance_validation_and_collapse () =
  let open Atome_bundle in
  let b = Synthetic.make_two_group_analytic () in
  let g = 2 in
  let u235 = b.nuclides.(0).zai in
  let rel_cov = [| 4.0e-4; 1.0e-4; 1.0e-4; 9.0e-4 |] in
  let l11 = Float.sqrt 4.0e-4 in
  let l21 = 1.0e-4 /. l11 in
  let factor = [| l11; 0.0; l21; Float.sqrt (9.0e-4 -. (l21 *. l21)) |] in
  let cov : Types.nuclide_covariance =
    { zai = u235
    ; reactions = [| 18 |]
    ; n_groups = g
    ; rel_cov
    ; factor
    ; clip_frobenius_rel = 0.0
    }
  in
  let with_cov c = { b with covariances = [| c |] } in
  Alcotest.(check bool)
    "valid covariance bundle"
    true
    (Result.is_ok (Validate.validate_bundle (with_cov cov)));
  let rejected label c =
    Alcotest.(check bool)
      label
      true
      (Result.is_error (Validate.validate_bundle (with_cov c)))
  in
  rejected
    "asymmetric rel_cov"
    { cov with rel_cov = [| 4.0e-4; 1.0e-4; 2.0e-4; 9.0e-4 |] };
  rejected
    "negative variance"
    { cov with rel_cov = [| -4.0e-4; 1.0e-4; 1.0e-4; 9.0e-4 |] };
  rejected
    "upper-triangular entry in factor"
    { cov with factor = [| l11; 1.0e-6; l21; 0.03 |] };
  rejected "non-finite factor" { cov with factor = [| l11; 0.0; Float.nan; 0.03 |] };
  rejected "wrong group count" { cov with n_groups = 3 };
  rejected "shape mismatch" { cov with reactions = [| 18; 102 |] };
  rejected "duplicate reactions" { cov with reactions = [| 18; 18 |]; n_groups = 1 };
  rejected "negative clip" { cov with clip_frobenius_rel = -1.0 };
  rejected "ZAI not in the bundle" { cov with zai = Synthetic.must_zai 94 239 0 };
  Alcotest.(check bool)
    "duplicate ZAI rejected"
    true
    (Result.is_error (Validate.validate_bundle { b with covariances = [| cov; cov |] }));
  (match
     Collapse.collapse_bundle
       ~target_bounds_ev:(Array.map Units.ev [| 1.964e7; 1.0e-5 |])
       ~flux_spectrum:[| 1.0; 1.0 |]
       (with_cov cov)
   with
   | Error Atome_error.Collapse.Bundle_contains_covariances -> ()
   | _ -> Alcotest.fail "expected Bundle_contains_covariances");
  let tmp = Filename.concat (Filename.get_temp_dir_name ()) "atome_cov_writer_test" in
  Test_support.cleanup_bundle_dir tmp;
  (match Writer.write_bundle ~out_dir:tmp (with_cov cov) with
   | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
   | Ok _ ->
     let mj = Yojson.Safe.from_file (Filename.concat tmp "manifest.json") in
     Alcotest.(check string)
       "schema 2.0.0"
       "2.0.0"
       Yojson.Safe.Util.(member "schema_version" mj |> to_string);
     Hdf5.with_readonly_file (Filename.concat tmp "bundle.h5") (fun fid ->
       let dims, f = Hdf5.read_f64_shaped fid "/uq/covariances/92_235_0/factor" in
       Alcotest.(check (array int)) "factor dims" [| 2; 2 |] dims;
       Alcotest.(check (array (float 0.0))) "factor values" factor f));
  Test_support.cleanup_bundle_dir tmp;
  match Writer.write_bundle ~out_dir:tmp b with
  | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
  | Ok _ ->
    let mj = Yojson.Safe.from_file (Filename.concat tmp "manifest.json") in
    Alcotest.(check string)
      "plain bundle stays 1.0.0"
      "1.0.0"
      Yojson.Safe.Util.(member "schema_version" mj |> to_string);
    Test_support.cleanup_bundle_dir tmp
;;

(* Random symmetric matrices of order 1..12 with entries in [-1, 1]. *)
let gen_sym_matrix =
  let open QCheck.Gen in
  let* n = int_range 1 12 in
  let* a = array_size (return (n * n)) (float_range (-1.0) 1.0) in
  return
    ( n
    , Array.init (n * n) (fun k ->
        let i = k / n in
        let j = k mod n in
        if i <= j then a.(k) else a.((j * n) + i)) )
;;

(* Rank-k PSD matrices B B^T (k in 1..n) exercising rank-deficient cases. *)
let gen_psd_matrix =
  let open QCheck.Gen in
  let* n = int_range 1 12 in
  let* k = int_range 1 n in
  let* b = array_size (return (n * k)) (float_range (-1.0) 1.0) in
  return
    ( n
    , Array.init (n * n) (fun idx ->
        let i = idx / n in
        let j = idx mod n in
        let mutable s = 0.0 in
        for m = 0 to k - 1 do
          s <- s +. (b.((i * k) + m) *. b.((j * k) + m))
        done;
        s) )
;;

let print_matrix (n, a) =
  Printf.sprintf
    "n=%d [%s]"
    n
    (String.concat "; " (Array.to_list (Array.map (Printf.sprintf "%.17g") a)))
;;

let max_abs a = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0.0 a

(** Property: [V diag(w) V^T = A] and [V^T V = I] for random symmetric matrices. *)
let qcheck_sym_eigen_reconstructs =
  QCheck.Test.make
    ~count:300
    ~name:"sym_eigen: V diag(w) V^T = A, V^T V = I"
    (QCheck.make ~print:print_matrix gen_sym_matrix)
    (fun (n, a) ->
       let w, v = Atome_bundle.Covariance.sym_eigen a n in
       let mutable ok = true in
       for i = 0 to n - 1 do
         for j = 0 to n - 1 do
           let mutable r = 0.0 in
           let mutable o = 0.0 in
           for k = 0 to n - 1 do
             r <- r +. (v.((i * n) + k) *. w.(k) *. v.((j * n) + k));
             o <- o +. (v.((k * n) + i) *. v.((k * n) + j))
           done;
           if Float.abs (r -. a.((i * n) + j)) > 1e-12 *. Float.max 1.0 (max_abs a)
              || Float.abs (o -. if i = j then 1.0 else 0.0) > 1e-12
           then ok <- false
         done
       done;
       ok)
;;

(** Property: [psd_clip] yields an exactly symmetric matrix with PSD eigenvalues and
    non-negative diagonal. *)
let qcheck_psd_clip_is_psd =
  QCheck.Test.make
    ~count:300
    ~name:"PSD clip: symmetric PSD result, non-negative diagonal, Frobenius delta >= 0"
    (QCheck.make ~print:print_matrix gen_sym_matrix)
    (fun (n, a) ->
       let module C = Atome_bundle.Covariance in
       let cl = C.psd_clip a n in
       let w, _ = C.sym_eigen cl.clipped n in
       let scale = Float.max 1.0 (C.frobenius a) in
       let mutable sym = true in
       for i = 0 to n - 1 do
         if cl.clipped.((i * n) + i) < 0.0 then sym <- false;
         for j = 0 to n - 1 do
           if cl.clipped.((i * n) + j) <> cl.clipped.((j * n) + i) then sym <- false
         done
       done;
       sym
       && Array.for_all (fun x -> x >= -1e-12 *. scale) w
       && Float.is_finite cl.frobenius_rel
       && cl.frobenius_rel >= 0.0
       && (cl.n_negative > 0 || cl.frobenius_rel < 1e-12))
;;

(** Property: already-PSD inputs pass through [psd_clip] unmodified within 1e-12. *)
let qcheck_psd_clip_keeps_psd =
  QCheck.Test.make
    ~count:300
    ~name:"PSD clip leaves PSD inputs unchanged within 1e-12"
    (QCheck.make ~print:print_matrix gen_psd_matrix)
    (fun (n, a) ->
       let cl = Atome_bundle.Covariance.psd_clip a n in
       let mutable d = 0.0 in
       for k = 0 to Array.length cl.clipped - 1 do
         d <- Float.max d (Float.abs (cl.clipped.(k) -. a.(k)))
       done;
       d <= 1e-12 *. Float.max 1.0 (max_abs a) && cl.frobenius_rel <= 1e-12)
;;

(** Property: both [factor_of_clip] and [lower_factor_of_square_root] yield lower
    triangular [L] satisfying [L L^T = C_clip] across full-rank and rank-deficient inputs. *)
let qcheck_factor_reproduces_clip =
  QCheck.Test.make
    ~count:300
    ~name:"lower-triangular factor: L L^T = C_clip (clipped random and PSD inputs)"
    (QCheck.make
       ~print:print_matrix
       (QCheck.Gen.oneof [ gen_sym_matrix; gen_psd_matrix ]))
    (fun (n, a) ->
      let module C = Atome_bundle.Covariance in
      let cl = C.psd_clip a n in
      let f = C.factor_of_clip cl n in
      let mutable lower = true in
      for i = 0 to n - 1 do
        for j = i + 1 to n - 1 do
          if f.l.((i * n) + j) <> 0.0 then lower <- false
        done
      done;
      let err = C.max_abs_llt_error f.l cl.clipped n in
      let qr = C.lower_factor_of_square_root cl.sqrt_factor n in
      let tol = 1e-12 *. Float.max 1.0 (C.max_diagonal cl.clipped n) in
      lower
      && err = f.llt_max_abs_err
      && err <= tol
      && C.max_abs_llt_error qr cl.clipped n <= tol)
;;

(** Verifies [Covariance.attach_covariances] round-trips Schema 2.0.0 covariances,
    preserves [region_nuclides], copies compatible [pin_form_factors], and rejects
    incompatible inputs. *)
let test_attach_covariances () =
  let open Atome_bundle in
  let open Atome_units in
  let base_raw = Synthetic.make_two_group_analytic () in
  let reg0 = base_raw.meta.region_ids.(0) in
  let base =
    { base_raw with
      region_nuclides = [| reg0, base_raw.nuclides |]
    ; pin_form_factors = [||]
    }
  in
  let u235 = base.nuclides.(0).zai in
  let g = 2 in
  let rel_cov = [| 4.0e-4; 1.0e-4; 1.0e-4; 9.0e-4 |] in
  let l11 = Float.sqrt 4.0e-4 in
  let l21 = 1.0e-4 /. l11 in
  let factor = [| l11; 0.0; l21; Float.sqrt (9.0e-4 -. (l21 *. l21)) |] in
  let cov : Types.nuclide_covariance =
    { zai = u235
    ; reactions = [| 18 |]
    ; n_groups = g
    ; rel_cov
    ; factor
    ; clip_frobenius_rel = 0.0
    }
  in
  let cov_source =
    { base_raw with
      meta = { base_raw.meta with openmc_version = "OpenMC version 0.15.3" }
    ; covariances = [| cov |]
    ; pin_form_factors = [| reg0, [| 0.9; 1.1 |] |]
    }
  in
  let tmp_dir = Filename.concat (Filename.get_temp_dir_name ()) "atome_attach_cov_test" in
  Test_support.cleanup_bundle_dir tmp_dir;
  (match Covariance.attach_covariances ~base ~cov_source with
   | Error err ->
     Alcotest.fail ("attach_covariances failed: " ^ Atome_error.Covariance.to_string err)
   | Ok merged ->
     Alcotest.(check int)
       "region_nuclides preserved"
       1
       (Array.length merged.region_nuclides);
     Alcotest.(check int)
       "pin_form_factors copied"
       1
       (Array.length merged.pin_form_factors);
     Alcotest.(check int) "covariances attached" 1 (Array.length merged.covariances);
     Alcotest.(check bool)
       "library_id gets +COV"
       true
       (String.ends_with ~suffix:"+COV" merged.meta.library_id);
     (match Writer.write_bundle ~out_dir:tmp_dir merged with
      | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
      | Ok _ ->
        let mj = Yojson.Safe.from_file (Filename.concat tmp_dir "manifest.json") in
        Alcotest.(check string)
          "schema_version 2.0.0"
          "2.0.0"
          Yojson.Safe.Util.(member "schema_version" mj |> to_string);
        (match Reader.read_bundle tmp_dir with
         | Error err -> Alcotest.fail (Atome_error.Reader.to_string err)
         | Ok back ->
           Alcotest.(check int) "read-back covariances" 1 (Array.length back.covariances);
           Alcotest.(check int)
             "read-back region_nuclides"
             1
             (Array.length back.region_nuclides);
           Alcotest.(check int)
             "read-back pin_form_factors"
             1
             (Array.length back.pin_form_factors)));
     Test_support.cleanup_bundle_dir tmp_dir);
  (* Reject empty source covariances. *)
  Alcotest.(check bool)
    "empty cov_source rejected"
    true
    (Result.is_error (Covariance.attach_covariances ~base ~cov_source:base_raw));
  (* Reject mismatched energy grid. *)
  let bad_grid =
    { cov_source with
      meta =
        { cov_source.meta with
          energy_bounds_ev = Array.map Units.ev [| 1.0e7; 1.0e4; 1.0e-5 |]
        }
    }
  in
  Alcotest.(check bool)
    "energy grid mismatch rejected"
    true
    (Result.is_error (Covariance.attach_covariances ~base ~cov_source:bad_grid));
  (* Reject unknown ZAI not in base.nuclides. *)
  let foreign_zai =
    match Nuclide_id.make ~z:95 ~a:241 ~isomer:0 with
    | Ok z -> z
    | Error _ -> Alcotest.fail "bad zai"
  in
  let bad_zai = { cov_source with covariances = [| { cov with zai = foreign_zai } |] } in
  Alcotest.(check bool)
    "missing ZAI rejected"
    true
    (Result.is_error (Covariance.attach_covariances ~base ~cov_source:bad_zai))
;;

let suite =
  [ Alcotest.test_case "errorr_deck" `Quick test_errorr_deck
  ; Alcotest.test_case "errorr_parser_fixture" `Quick test_errorr_parser_fixture
  ; Alcotest.test_case "covariance_assembly" `Quick test_covariance_assembly
  ; Alcotest.test_case
      "covariance_bundle_v20_round_trip"
      `Quick
      test_covariance_bundle_v20_round_trip
  ; Alcotest.test_case
      "covariance_validation_and_collapse"
      `Quick
      test_covariance_validation_and_collapse
  ; Alcotest.test_case "attach_covariances" `Quick test_attach_covariances
  ; Alcotest.test_case "sym_eigen_large_150" `Quick test_sym_eigen_large_150
  ; QCheck_alcotest.to_alcotest qcheck_sym_eigen_reconstructs
  ; QCheck_alcotest.to_alcotest qcheck_psd_clip_is_psd
  ; QCheck_alcotest.to_alcotest qcheck_psd_clip_keeps_psd
  ; QCheck_alcotest.to_alcotest qcheck_factor_reproduces_clip
  ]
;;
