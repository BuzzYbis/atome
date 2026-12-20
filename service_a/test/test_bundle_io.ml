(* SPDX-License-Identifier: MIT *)

(** Unit and property tests bounded to [Atome_bundle] bundle construction, invariant
    checking, atomic HDF5 emission, escape XS, and external deck emitters ([Synthetic],
    [Validate], [Writer], [Escape_xs], [External_decks], [Pipeline]). *)

open Atome_units
open Atome_bundle

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(** Verifies synthetic fixtures pass [Validate.validate_bundle], B-10 capture vs nalpha,
    and atomic [Writer.write_bundle] HDF5 + manifest emission. *)
let test_synthetic_bundles_and_hdf5_emit () =
  let b2g = Synthetic.make_two_group_analytic () in
  let becco = Synthetic.make_ecco33_smoke () in
  let bb10 = Synthetic.make_b10_absorber_test () in
  Alcotest.(check bool) "2g valid" true (Result.is_ok (Validate.validate_bundle b2g));
  Alcotest.(check bool)
    "ecco33 valid"
    true
    (Result.is_ok (Validate.validate_bundle becco));
  Alcotest.(check bool) "b10 valid" true (Result.is_ok (Validate.validate_bundle bb10));
  let b10 = bb10.nuclides.(0) in
  Alcotest.(check int) "B-10 ZAI" 50100 (Nuclide_id.to_int b10.zai);
  Alcotest.(check bool)
    "B-10 capture << nalpha"
    true
    (b10.sigma_inf.(4) < 1e-3 && b10.sigma_inf.(12) > 1.0);
  Alcotest.(check (float 1e-12))
    "B-10 absorption = capture + np + nalpha (g=0)"
    (b10.sigma_inf.(4) +. b10.sigma_inf.(10) +. b10.sigma_inf.(12))
    b10.sigma_inf.(2);
  let tmp_dir =
    Filename.concat (Filename.get_temp_dir_name ()) "atome_service_a_unit_bundle"
  in
  Test_support.cleanup_bundle_dir tmp_dir;
  match Writer.write_bundle ~out_dir:tmp_dir b2g with
  | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
  | Ok sha ->
    Alcotest.(check int) "bundle sha256 len" 64 (String.length sha);
    let manifest_path = Filename.concat tmp_dir "manifest.json" in
    let st = Unix.stat manifest_path in
    Alcotest.(check bool) "manifest < 10 KB" true (st.st_size < 10_240);
    let h5_path = Filename.concat tmp_dir "bundle.h5" in
    Alcotest.(check bool) "bundle.h5 non-empty" true ((Unix.stat h5_path).st_size > 0);
    Test_support.cleanup_bundle_dir tmp_dir
;;

(** Verifies [Pipeline.build_bundle] rejects fissile configs without MF1/MT458 and leaves
    no partial output directory when [Writer.write_bundle] rejects an oversized manifest. *)
let test_pipeline_reject_missing_mt458_and_atomic_writer () =
  let cfg_path = Test_support.find_fixture "build_config.json" in
  match Pipeline.load_build_config_json cfg_path with
  | Error err -> Alcotest.fail (Atome_error.App.to_string err)
  | Ok cfg ->
    let bad_cfg = { cfg with mf1_mt458_files = [] } in
    let tmp_bad =
      Filename.concat (Filename.get_temp_dir_name ()) "atome_missing_mt458_test"
    in
    Test_support.cleanup_bundle_dir tmp_bad;
    (match Pipeline.build_bundle ~out_dir:tmp_bad bad_cfg with
     | Error (Atome_error.App.Pipeline (Atome_error.Pipeline.Missing_mt458_for_fissile _))
       -> ()
     | Ok _ -> Alcotest.fail "expected Missing_mt458_for_fissile"
     | Error err ->
       Alcotest.fail
         ("expected Missing_mt458_for_fissile, got: " ^ Atome_error.App.to_string err));
    Alcotest.(check bool)
      "no output dir left on pipeline error"
      false
      (Sys.file_exists tmp_bad);
    let b = Synthetic.make_two_group_analytic () in
    let huge_id = String.make 70_000 'x' in
    let b_huge = { b with meta = { b.meta with library_id = huge_id } } in
    let tmp_atomic =
      Filename.concat (Filename.get_temp_dir_name ()) "atome_atomic_writer_test"
    in
    Test_support.cleanup_bundle_dir tmp_atomic;
    (match Writer.write_bundle ~out_dir:tmp_atomic b_huge with
     | Error (Atome_error.Writer.Manifest_too_large bytes) ->
       Alcotest.(check bool) "manifest exceeds 64 KiB" true (bytes > 65_536)
     | _ -> Alcotest.fail "expected Manifest_too_large for > 64 KiB manifest");
    Alcotest.(check bool)
      "no half-written bundle.h5 left behind"
      false
      (Sys.file_exists (Filename.concat tmp_atomic "bundle.h5"))
;;

(** Verifies Wigner-Bell-Dancoff escape XS calculation, NJOY GROUPR Card 8c/9 emission,
    OpenMC JEFF-3.3 C0 XML emission, and hexagonal lattice scanline corner indexing. *)
let test_escape_xs_and_external_decks () =
  let module F = Stdlib_upstream_compatible.Float_u in
  (match Escape_xs.mean_chord_annular_cm ~r_in_cm:0.2 ~r_fo_cm:0.1 with
   | Error (Atome_error.Escape_xs.Invalid_annular_radii { r_in_cm; r_fo_cm }) ->
     Alcotest.(check (float 1e-12)) "unboxed r_in_cm in error" 0.2 (F.to_float r_in_cm);
     Alcotest.(check (float 1e-12)) "unboxed r_fo_cm in error" 0.1 (F.to_float r_fo_cm)
   | _ -> Alcotest.fail "expected Invalid_annular_radii");
  (let #(st_ok, chord_u) =
     Escape_xs.mean_chord_annular_u ~r_in_cm:(F.of_float 0.10) ~r_fo_cm:(F.of_float 0.357)
   in
   Alcotest.(check bool)
     "mean_chord_annular_u Ok"
     true
     (st_ok = Atome_error.Annulus_status.Ok);
   Alcotest.(check bool)
     "mean_chord_annular_u value"
     true
     (F.to_float chord_u > 0.6 && F.to_float chord_u < 0.72);
   let #(st_bad, zero_u) =
     Escape_xs.mean_chord_annular_u ~r_in_cm:(F.of_float 0.2) ~r_fo_cm:(F.of_float 0.1)
   in
   Alcotest.(check bool)
     "mean_chord_annular_u Invalid_radii"
     true
     (st_bad = Atome_error.Annulus_status.Invalid_radii && F.to_float zero_u = 0.0));
  (let valid_csr : Types.csr_matrix =
     { n_rows = 2
     ; n_cols = 2
     ; indptr = [| 0; 1; 2 |]
     ; indices = [| 0; 1 |]
     ; values = [| 1.0; 2.0 |]
     }
   in
   let #(st_csr, arg_csr) = Validate.validate_csr_u 2 valid_csr in
   Alcotest.(check bool)
     "validate_csr_u valid Ok"
     true
     (st_csr = Atome_error.Csr_status.Ok && arg_csr = 0);
   let bad_csr = { valid_csr with values = [| 1.0; Float.nan |] } in
   let #(st_nan, idx_nan) = Validate.validate_csr_u 2 bad_csr in
   Alcotest.(check bool)
     "validate_csr_u Non_finite_value at index 1"
     true
     (st_nan = Atome_error.Csr_status.Non_finite_value && idx_nan = 1));
  match Escape_xs.mean_chord_annular_cm ~r_in_cm:0.10 ~r_fo_cm:0.357 with
  | Error err -> Alcotest.fail (Atome_error.Escape_xs.to_string err)
  | Ok lbar ->
    Alcotest.(check bool) "mean chord > 0" true (lbar > 0.6 && lbar < 0.72);
    (match
       Escape_xs.compute_escape_xs
         ~bell_factor:1.20
         ~mean_chord_cm:[| lbar |]
         ~dancoff:[| 0.35; 0.40 |]
         ~n_groups:2
     with
     | Error err -> Alcotest.fail (Atome_error.Escape_xs.to_string err)
     | Ok exs ->
       Alcotest.(check bool)
         "sigma_e[0] > sigma_e[1]"
         true
         (exs.sigma_e_cm_inv.(0) > exs.sigma_e_cm_inv.(1));
       let deck =
         External_decks.emit_njoy2016_deck
           ~za:92235
           ~mat:9228
           ~library_name:"JEFF-3.3"
           ~temp_grid_k:[| 600.0; 1200.0; 1800.0 |]
           ~sigma0_grid_b:[| 1.0e10; 1.0e2; 10.0 |]
           ~energy_bounds_ev:[| 1.0e7; 1.0e5; 1.0e-5 |]
       in
       Alcotest.(check bool)
         "NJOY deck has Card 8c and 5 455 delayed chi"
         true
         (Test_support.contains_substring ~needle:"0.10 0.0253 8.2085e5 1.40e6 /" deck
          && Test_support.contains_substring ~needle:"5 455 'delayed chi'/" deck);
       Alcotest.(check int)
         "3 temperature blocks request 5 455"
         3
         (Test_support.count_lines_equal deck "5 455 'delayed chi'/");
       Alcotest.(check int)
         "3 temp 0/ + 1 mat 0/ inside groupr"
         4
         (Test_support.count_lines_equal deck "0/");
       let card8a_c = " 4000.0 11.20 200000 0 1 /\n 0.10 0.0253 8.2085e5 1.40e6 /" in
       let u238_33 =
         External_decks.emit_njoy2016_deck
           ~za:92238
           ~mat:9237
           ~library_name:"JEFF-3.3"
           ~temp_grid_k:[| 600.0; 1200.0; 1800.0 |]
           ~sigma0_grid_b:[| 1.0e10; 1.0e2; 10.0 |]
           ~energy_bounds_ev:[| 1.0e7; 1.0e5; 1.0e-5 |]
       in
       Alcotest.(check bool)
         "U-238 33G deck uses iwt=-4 and Card 8a before Card 8c"
         true
         (Test_support.contains_substring ~needle:" 9237 1 0 -4 3 3 3 1 /" u238_33
          && Test_support.contains_substring ~needle:card8a_c u238_33);
       let u238_1968 =
         External_decks.emit_njoy2016_ecco1968_deck
           ~za:92238
           ~mat:9237
           ~library_name:"JEFF-3.3"
           ~temp_grid_k:[| 600.0; 1200.0; 1800.0 |]
           ~sigma0_grid_b:[| 1.0e10; 1.0e2; 10.0 |]
       in
       Alcotest.(check bool)
         "U-238 1968G deck uses iwt=-4 and Card 8a before Card 8c"
         true
         (Test_support.contains_substring ~needle:" 9237 20 0 -4 3 3 3 1 /" u238_1968
          && Test_support.contains_substring ~needle:card8a_c u238_1968);
       let na_1968 =
         External_decks.emit_njoy2016_ecco1968_deck
           ~za:11023
           ~mat:1125
           ~library_name:"JEFF-3.3"
           ~temp_grid_k:[| 600.0; 1200.0; 1800.0 |]
           ~sigma0_grid_b:[| 1.0e10; 1.0e2; 10.0 |]
       in
       Alcotest.(check bool)
         "Na-23 1968G deck keeps iwt=4 without Card 8a"
         true
         (Test_support.contains_substring ~needle:" 1125 20 0 4 3 3 3 1 /" na_1968
          && not (Test_support.contains_substring ~needle:"200000" na_1968));
       let am_1968 =
         External_decks.emit_njoy2016_ecco1968_deck
           ~za:95241
           ~mat:9543
           ~library_name:"JEFF-3.3"
           ~temp_grid_k:[| 600.0; 1200.0; 1800.0 |]
           ~sigma0_grid_b:[| 1.0e10; 1.0e2; 10.0 |]
       in
       Alcotest.(check bool)
         "Am-241 1968G deck keeps iwt=4 without Card 8a"
         true
         (Test_support.contains_substring ~needle:" 9543 20 0 4 3 3 3 1 /" am_1968
          && not (Test_support.contains_substring ~needle:"200000" am_1968));
       let tmp_xml =
         Filename.concat (Filename.get_temp_dir_name ()) "atome_openmc_xml_test"
       in
       (match
          External_decks.emit_openmc_supercell_xml
            ~out_dir:tmp_xml
            ~energy_bounds_ev:[| 1.0e7; 1.0e5; 1.0e-5 |]
        with
        | Error err -> Alcotest.fail (Atome_error.External_decks.to_string err)
        | Ok () ->
          let mat_xml =
            Test_support.read_all_file (Filename.concat tmp_xml "materials.xml")
          in
          Alcotest.(check bool)
            "materials.xml uses JEFF-3.3 C0 (no C12/C13)"
            true
            (Test_support.contains_substring ~needle:"\"C0\"" mat_xml
             && (not (Test_support.contains_substring ~needle:"\"C12\"" mat_xml))
             && not (Test_support.contains_substring ~needle:"\"C13\"" mat_xml));
          List.iter
            (fun f ->
              try Sys.remove (Filename.concat tmp_xml f) with
              | _ -> ())
            [ "materials.xml"; "geometry.xml"; "settings.xml"; "tallies.xml" ];
          (try Unix.rmdir tmp_xml with
           | _ -> ());
          let ulist =
            External_decks.hex_lattice_universes
              ~n_rings:3
              ~univ_id:10
              ~corner_na_uid:(Some 11)
              ()
          in
          let toks =
            ulist
            |> String.split_on_char '\n'
            |> List.concat_map (String.split_on_char ' ')
            |> List.filter (fun s -> String.trim s <> "")
            |> Array.of_list
          in
          Alcotest.(check int) "R=3 hex_lattice has 37 tokens" 37 (Array.length toks);
          Alcotest.(check string) "center (0,0) at index 18" "10" toks.(18);
          let expected_corners = [ 0; 6; 9; 27; 30; 36 ] in
          let actual_corners =
            List.init (Array.length toks) Fun.id |> List.filter (fun i -> toks.(i) = "11")
          in
          Alcotest.(check (list int))
            "6 corners match OpenMC fill_lattice_y scanline indices"
            expected_corners
            actual_corners))
;;

(** Positive invariant property: arbitrary valid cross sections + GROUPR closure +
    normalized decay branching always pass [Validate.validate_bundle]. *)
let qcheck_five_service_a_invariants =
  QCheck.Test.make
    ~count:100
    ~name:"Service A 5 validation invariants & NJOY GROUPR closure"
    QCheck.(
      quad
        (float_range 6.5 20.0)
        (float_range 0.5 3.0)
        (float_range 0.1 1.5)
        (float_range 0.01 0.5))
    (fun (sig_t_g0, sig_c_g0, off_scatter, br1) ->
      let b = Synthetic.make_two_group_analytic () in
      let u = b.nuclides.(0) in
      let g = 2 in
      let sig_f_g0 = 2.0 in
      let sig_n2n_g0 = 0.2 in
      let sig_a_g0 = sig_c_g0 +. sig_f_g0 in
      let sig_t = [| sig_t_g0; u.Types.sigma_inf.(1) |] in
      let sig_a = [| sig_a_g0; u.Types.sigma_inf.(3) |] in
      let sig_n2n = [| sig_n2n_g0; 0.0 |] in
      let off = [| 0.0; 0.0; off_scatter; 0.0 |] in
      let s0 =
        Synthetic.build_s0_csr_with_groupr_closure
          ~g
          ~sig_t
          ~sig_a
          ~sig_n2n
          ~off_diag_dense:off
      in
      let sigma_inf = Array.copy u.Types.sigma_inf in
      sigma_inf.(0) <- sig_t_g0;
      sigma_inf.(2) <- sig_a_g0;
      sigma_inf.(4) <- sig_c_g0;
      sigma_inf.(6) <- sig_f_g0;
      sigma_inf.(8) <- sig_n2n_g0;
      sigma_inf.(14) <- 2.5 *. sig_f_g0;
      sigma_inf.(16) <- sig_a_g0 +. sig_n2n_g0;
      let br_norm = br1 /. (br1 +. 1.0) in
      let u' =
        { u with
          Types.sigma_inf
        ; scatter_l = [| s0; u.scatter_l.(1); u.scatter_l.(2); u.scatter_l.(3) |]
        ; decay_lambda_s_inv = Units.s_inv 1e-6
        ; decay_branching =
            { mode_id = [| 0; 2 |]
            ; target_zais = [| 932350; 902310 |]
            ; branching_ratios = [| br_norm; 1.0 -. br_norm |]
            }
        }
      in
      let b' = { b with nuclides = [| u'; b.nuclides.(1) |] } in
      Result.is_ok (Validate.validate_bundle b'))
;;

(** Negative invariant property: unordered bounds, unnormalized chi, non-positive
    f-factors, duplicate ZAIs, violated GROUPR diagonal closure, out-of-range Dancoff, and
    unsafe region IDs must all fail [Validate.validate_bundle]. *)
let qcheck_negative_validation_cases =
  QCheck.Test.make
    ~count:100
    ~name:
      "Negative invariants rejected (bounds, chi!=1, f<=0, dup ZAI, neg diag, unsafe \
       region)"
    QCheck.(
      quad
        (float_range 0.1 5.0)
        (float_range 0.05 0.5)
        (float_range (-2.0) 0.0)
        (float_range 1.01 2.0))
    (fun (e_delta, chi_err, bad_f, bad_dancoff) ->
      let b = Synthetic.make_two_group_analytic () in
      let u = b.nuclides.(0) in
      let bad_eb = Array.copy b.meta.energy_bounds_ev in
      bad_eb.(1) <- Units.ev (Units.to_float bad_eb.(0) +. e_delta);
      let r1 =
        Result.is_error
          (Validate.validate_bundle
             { b with meta = { b.meta with energy_bounds_ev = bad_eb } })
      in
      let bad_chi = Array.copy u.chi_prompt in
      bad_chi.(0) <- bad_chi.(0) +. chi_err;
      let r2 =
        Result.is_error
          (Validate.validate_bundle
             { b with nuclides = [| { u with chi_prompt = bad_chi }; b.nuclides.(1) |] })
      in
      let bad_ff = Array.copy u.f_factors in
      bad_ff.(0) <- bad_f;
      let r3 =
        Result.is_error
          (Validate.validate_bundle
             { b with nuclides = [| { u with f_factors = bad_ff }; b.nuclides.(1) |] })
      in
      let r4 =
        Result.is_error (Validate.validate_bundle { b with nuclides = [| u; u |] })
      in
      let big_off = Array.copy u.scatter_l.(0).values in
      let huge_s0 =
        { (u.scatter_l.(0)) with values = Array.map (fun v -> v +. 100.0) big_off }
      in
      let r5 =
        Result.is_error
          (Validate.validate_bundle
             { b with
               nuclides =
                 [| { u with
                      scatter_l =
                        [| huge_s0; u.scatter_l.(1); u.scatter_l.(2); u.scatter_l.(3) |]
                    }
                  ; b.nuclides.(1)
                 |]
             })
      in
      let bad_dc = Array.make 2 bad_dancoff in
      let r6 =
        Result.is_error
          (Validate.validate_bundle
             { b with escape_xs = { b.escape_xs with dancoff = bad_dc } })
      in
      let r7 =
        Result.is_error
          (Validate.validate_bundle
             { b with meta = { b.meta with region_ids = [| "../bad" |] } })
      in
      r1 && r2 && r3 && r4 && r5 && r6 && r7)
;;

(** The ECCO-33 smoke bundle with an incident-energy [chi_matrix] (every column the prompt
    spectrum) on each fissile nuclide. *)
let ecco33_with_chi_matrix () =
  let b = Synthetic.make_ecco33_smoke () in
  let g = Array.length b.meta.energy_bounds_ev - 1 in
  let with_chi (n : Types.nuclide_data) =
    if Array.exists (fun v -> v > 0.0) n.chi_prompt
    then (
      let indptr = Array.init (g + 1) (fun r -> r * g) in
      let indices = Array.init (g * g) (fun k -> k mod g) in
      let values = Array.init (g * g) (fun k -> n.chi_prompt.(k / g)) in
      { n with chi_matrix = Some { n_rows = g; n_cols = g; indptr; indices; values } })
    else n
  in
  { b with nuclides = Array.map with_chi b.nuclides }
;;

(** [Reader.read_bundle] inverts [Writer.write_bundle]: writing back what was read gives
    the same bundle bytes, and an incident-energy [chi_matrix] reads back unchanged. *)
let test_reader_round_trip () =
  List.iteri
    (fun i b ->
      let dir k =
        Filename.concat
          (Filename.get_temp_dir_name ())
          (Printf.sprintf "atome_reader_round_trip_%d_%s" i k)
      in
      Test_support.cleanup_bundle_dir (dir "a");
      Test_support.cleanup_bundle_dir (dir "b");
      match Writer.write_bundle ~out_dir:(dir "a") b with
      | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
      | Ok sha_a ->
        (match Reader.read_bundle (dir "a") with
         | Error err -> Alcotest.fail (Atome_error.Reader.to_string err)
         | Ok back ->
           Alcotest.(check int)
             "nuclide count"
             (Array.length b.Types.nuclides)
             (Array.length back.nuclides);
           Alcotest.(check int)
             "region_nuclides count"
             (Array.length b.region_nuclides)
             (Array.length back.region_nuclides);
           (match Writer.write_bundle ~out_dir:(dir "b") back with
            | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
            | Ok sha_b ->
              Alcotest.(check string) "re-written bundle is byte-identical" sha_a sha_b));
        Test_support.cleanup_bundle_dir (dir "a");
        Test_support.cleanup_bundle_dir (dir "b"))
    [ Synthetic.make_two_group_analytic ()
    ; Synthetic.make_ecco33_smoke ()
    ; Synthetic.make_b10_absorber_test ()
    ; Synthetic.make_spx_v15_ecco33 ()
    ; ecco33_with_chi_matrix ()
    ];
  let b = ecco33_with_chi_matrix () in
  let dir = Filename.concat (Filename.get_temp_dir_name ()) "atome_reader_chi_matrix" in
  Test_support.cleanup_bundle_dir dir;
  (match Writer.write_bundle ~out_dir:dir b with
   | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
   | Ok _ ->
     (match Reader.read_bundle dir with
      | Error err -> Alcotest.fail (Atome_error.Reader.to_string err)
      | Ok back ->
        Alcotest.(check bool)
          "a chi_matrix is present in the fixture"
          true
          (Array.exists
             (fun (n : Types.nuclide_data) -> Option.is_some n.chi_matrix)
             b.nuclides);
        Array.iteri
          (fun i (n : Types.nuclide_data) ->
            Alcotest.(check bool)
              (Printf.sprintf "nuclide %d chi_matrix round-trips" i)
              true
              (n.chi_matrix = back.nuclides.(i).chi_matrix))
          b.nuclides));
  Test_support.cleanup_bundle_dir dir;
  Alcotest.(check bool)
    "missing directory is a typed error"
    true
    (Result.is_error (Reader.read_bundle "/nonexistent/atome_bundle_dir"))
;;

let suite =
  [ Alcotest.test_case
      "synthetic_bundles_and_hdf5_emit"
      `Quick
      test_synthetic_bundles_and_hdf5_emit
  ; Alcotest.test_case
      "pipeline_reject_missing_mt458_and_atomic_writer"
      `Quick
      test_pipeline_reject_missing_mt458_and_atomic_writer
  ; Alcotest.test_case
      "escape_xs_and_external_decks"
      `Quick
      test_escape_xs_and_external_decks
  ; Alcotest.test_case "reader_round_trip" `Quick test_reader_round_trip
  ; QCheck_alcotest.to_alcotest qcheck_five_service_a_invariants
  ; QCheck_alcotest.to_alcotest qcheck_negative_validation_cases
  ]
;;
