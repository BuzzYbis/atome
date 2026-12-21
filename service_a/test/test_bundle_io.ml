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

(** Exercises C23 HDF5 FFI boundary checks: handle double-close / use-after-close,
    embedded NUL rejection, integer range checks, rank cap, shape mismatch, 0-length
    datasets, and scalar round-trips. *)
let test_hdf5_c23_boundaries () =
  let expect_exn name pred f =
    match f () with
    | _ -> Alcotest.failf "%s: expected exception" name
    | exception e ->
      if not (pred e)
      then Alcotest.failf "%s: unexpected exception %s" name (Printexc.to_string e)
  in
  let is_failure = function
    | Failure _ -> true
    | _ -> false
  in
  let is_invalid_arg = function
    | Invalid_argument _ -> true
    | _ -> false
  in
  let path = Filename.concat (Filename.get_temp_dir_name ()) "atome_h5_c23_boundary.h5" in
  (try Sys.remove path with
   | _ -> ());
  let f = Hdf5.create path in
  (* Valid scalar & 0-length dataset writes. *)
  Hdf5.write_f64_scalar f "/scalars/f64" 3.14159;
  Hdf5.write_u32_scalar f "/scalars/u32" 42;
  Hdf5.write_i32_scalar f "/scalars/i32" (-7);
  Hdf5.write_f64 f "/empty/f64" [| 0 |] [||];
  Hdf5.write_u32 f "/empty/u32" [| 0 |] [||];
  Hdf5.write_strings f "/strings/vals" [| 2 |] [| "alpha"; "beta" |];
  (* Embedded NUL rejected in paths & string payloads. *)
  expect_exn "NUL in path" is_invalid_arg (fun () ->
    Hdf5.write_f64 f "/bad\000path" [| 1 |] [| 1.0 |]);
  expect_exn "NUL in exists" is_invalid_arg (fun () -> ignore (Hdf5.exists f "/a\000b"));
  expect_exn "NUL in string payload" is_invalid_arg (fun () ->
    Hdf5.write_strings f "/strings/bad" [| 2 |] [| "ok"; "bad\000str" |]);
  (* Integer range checks. *)
  expect_exn "u32 negative" is_invalid_arg (fun () ->
    Hdf5.write_u32 f "/bad/u32_neg" [| 1 |] [| -1 |]);
  expect_exn "u32 overflow" is_invalid_arg (fun () ->
    Hdf5.write_u32 f "/bad/u32_hi" [| 1 |] [| 0x1_0000_0000 |]);
  expect_exn "i32 overflow" is_invalid_arg (fun () ->
    Hdf5.write_i32 f "/bad/i32_hi" [| 1 |] [| 0x8000_0000 |]);
  expect_exn "u8 negative" is_invalid_arg (fun () ->
    Hdf5.write_u8 f "/bad/u8_neg" [| 1 |] [| -1 |]);
  expect_exn "u8 overflow" is_invalid_arg (fun () ->
    Hdf5.write_u8 f "/bad/u8_hi" [| 1 |] [| 256 |]);
  (* Rank > 16 and dims/data length mismatch. *)
  expect_exn "rank > 16" is_failure (fun () ->
    Hdf5.write_f64 f "/bad/rank17" (Array.make 17 1) [| 1.0 |]);
  expect_exn "dims mismatch" is_failure (fun () ->
    Hdf5.write_f64 f "/bad/mismatch" [| 2; 3 |] [| 1.0; 2.0; 3.0; 4.0; 5.0 |]);
  (* Close once, then verify double-close and use-after-close raise Failure. *)
  Hdf5.close f;
  expect_exn "double close" is_failure (fun () -> Hdf5.close f);
  expect_exn "exists after close" is_failure (fun () ->
    ignore (Hdf5.exists f "/scalars/f64"));
  expect_exn "write after close" is_failure (fun () ->
    Hdf5.write_f64 f "/after_close" [| 1 |] [| 1.0 |]);
  (* Read back scalars, empty arrays, and strings. *)
  Hdf5.with_readonly_file path (fun rf ->
    let dims_e, vals_e = Hdf5.read_f64_shaped rf "/empty/f64" in
    Alcotest.(check (array int)) "empty f64 dims" [| 0 |] dims_e;
    Alcotest.(check int) "empty f64 len" 0 (Array.length vals_e);
    Alcotest.(check (array (float 1e-12)))
      "scalar f64"
      [| 3.14159 |]
      (Hdf5.read_f64_flat rf "/scalars/f64");
    Alcotest.(check (array int))
      "scalar u32"
      [| 42 |]
      (Hdf5.read_int_flat rf "/scalars/u32");
    Alcotest.(check (array int))
      "scalar i32"
      [| -7 |]
      (Hdf5.read_int_flat rf "/scalars/i32");
    Alcotest.(check (array string))
      "strings round-trip"
      [| "alpha"; "beta" |]
      (Hdf5.read_strings rf "/strings/vals"));
  try Sys.remove path with
  | _ -> ()
;;

(** Verifies [Reader.read_bundle] negative paths: SHA-256 mismatch, manifest dimension
    errors, unsafe region IDs, and validation failure. *)
let test_reader_negative_cases () =
  let b = Synthetic.make_two_group_analytic () in
  let dir = Filename.concat (Filename.get_temp_dir_name ()) "atome_reader_neg_test" in
  Test_support.cleanup_bundle_dir dir;
  (match Writer.write_bundle ~out_dir:dir b with
   | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
   | Ok _ -> ());
  let manifest_path = Filename.concat dir "manifest.json" in
  let orig_manifest = In_channel.with_open_bin manifest_path In_channel.input_all in
  let write_manifest json =
    Writer.write_file_string manifest_path (Yojson.Safe.pretty_to_string json ^ "\n")
  in
  let mutate_field key value =
    match Yojson.Safe.from_string orig_manifest with
    | `Assoc fields ->
      let updated =
        List.map (fun (k, v) -> if String.equal k key then k, value else k, v) fields
      in
      write_manifest (`Assoc updated)
    | _ -> Alcotest.fail "manifest is not JSON object"
  in
  (* 1. Corrupted bundle_sha256 rejected by default, allowed with ~verify_sha256:false. *)
  mutate_field "bundle_sha256" (`String (String.make 64 '0'));
  (match Reader.read_bundle dir with
   | Error (Atome_error.Reader.Checksum_mismatch _) -> ()
   | Error e ->
     Alcotest.failf "expected Checksum_mismatch, got %s" (Atome_error.Reader.to_string e)
   | Ok _ -> Alcotest.fail "corrupted checksum unexpectedly accepted");
  Alcotest.(check bool)
    "verify_sha256:false bypasses checksum"
    true
    (Result.is_ok (Reader.read_bundle ~verify_sha256:false dir));
  (* 2. Unsafe region_id rejected with Unsafe_region_id. *)
  mutate_field "region_ids" (`List [ `String "../escape" ]);
  (match Reader.read_bundle ~verify_sha256:false dir with
   | Error (Atome_error.Reader.Unsafe_region_id _) -> ()
   | Error e ->
     Alcotest.failf "expected Unsafe_region_id, got %s" (Atome_error.Reader.to_string e)
   | Ok _ -> Alcotest.fail "unsafe region_id unexpectedly accepted");
  (* 3. Empty energy_bounds_ev (g <= 0) rejected with Manifest_error. *)
  mutate_field "energy_bounds_ev" (`List [ `Float 10.0 ]);
  (match Reader.read_bundle ~verify_sha256:false dir with
   | Error (Atome_error.Reader.Manifest_error _) -> ()
   | Error e ->
     Alcotest.failf "expected Manifest_error, got %s" (Atome_error.Reader.to_string e)
   | Ok _ -> Alcotest.fail "g=0 bounds unexpectedly accepted");
  (* 4. Negative legendre_order_max rejected with Manifest_error. *)
  mutate_field "legendre_order_max" (`Int (-1));
  (match Reader.read_bundle ~verify_sha256:false dir with
   | Error (Atome_error.Reader.Manifest_error _) -> ()
   | Error e ->
     Alcotest.failf "expected Manifest_error, got %s" (Atome_error.Reader.to_string e)
   | Ok _ -> Alcotest.fail "negative legendre_order_max unexpectedly accepted");
  (* 5. Mismatched num_groups rejected with Manifest_error. *)
  mutate_field "num_groups" (`Int 99);
  (match Reader.read_bundle ~verify_sha256:false dir with
   | Error (Atome_error.Reader.Manifest_error _) -> ()
   | Error e ->
     Alcotest.failf "expected Manifest_error, got %s" (Atome_error.Reader.to_string e)
   | Ok _ -> Alcotest.fail "num_groups mismatch unexpectedly accepted");
  Test_support.cleanup_bundle_dir dir
;;

(** Verifies newly hardened [Validate.validate_bundle] invariants and mixed-block
    [Atome_error.*.equal] functions on [float#]-carrying variants. *)
let test_validate_new_invariants_and_error_equal () =
  let b = Synthetic.make_two_group_analytic () in
  let u = b.nuclides.(0) in
  (* 1. Negative legendre_order_max *)
  (match
     Validate.validate_bundle { b with meta = { b.meta with legendre_order_max = -1 } }
   with
   | Error (Atome_error.Validate.Negative_legendre_order -1) -> ()
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Negative_legendre_order");
  (* 2. Duplicate rx_names & rx_ss_names *)
  let dup_rx = Array.copy b.meta.rx_names in
  dup_rx.(Array.length dup_rx - 1) <- dup_rx.(0);
  (match Validate.validate_bundle { b with meta = { b.meta with rx_names = dup_rx } } with
   | Error (Atome_error.Validate.Duplicate_rx_name _) -> ()
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Duplicate_rx_name");
  let dup_ss = Array.copy b.meta.rx_ss_names in
  dup_ss.(Array.length dup_ss - 1) <- dup_ss.(0);
  (match
     Validate.validate_bundle { b with meta = { b.meta with rx_ss_names = dup_ss } }
   with
   | Error (Atome_error.Validate.Duplicate_rx_ss_name _) -> ()
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Duplicate_rx_ss_name");
  (* 3. Unsorted / duplicate CSR column index *)
  let bad_csr : Types.csr_matrix =
    { n_rows = 2
    ; n_cols = 2
    ; indptr = [| 0; 2; 2 |]
    ; indices = [| 1; 0 |]
    ; values = [| 1.0; 1.0 |]
    }
  in
  let u_bad_csr =
    { u with
      scatter_l = [| bad_csr; u.scatter_l.(1); u.scatter_l.(2); u.scatter_l.(3) |]
    }
  in
  (match
     Validate.validate_bundle { b with nuclides = [| u_bad_csr; b.nuclides.(1) |] }
   with
   | Error (Atome_error.Validate.Csr_error { reason = Unsorted_column_index _; _ }) -> ()
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Unsorted_column_index");
  (* 4. chi_matrix negative entry and unnormalized column *)
  let neg_chi : Types.csr_matrix =
    { n_rows = 2
    ; n_cols = 2
    ; indptr = [| 0; 1; 2 |]
    ; indices = [| 0; 0 |]
    ; values = [| -0.1; 1.1 |]
    }
  in
  (match
     Validate.validate_bundle
       { b with nuclides = [| { u with chi_matrix = Some neg_chi }; b.nuclides.(1) |] }
   with
   | Error (Atome_error.Validate.Chi_matrix_negative_entry _) -> ()
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Chi_matrix_negative_entry");
  let unnorm_chi : Types.csr_matrix =
    { n_rows = 2
    ; n_cols = 2
    ; indptr = [| 0; 1; 2 |]
    ; indices = [| 0; 0 |]
    ; values = [| 0.3; 0.3 |]
    }
  in
  let err_chi_a =
    Validate.validate_bundle
      { b with nuclides = [| { u with chi_matrix = Some unnorm_chi }; b.nuclides.(1) |] }
  in
  let err_chi_b =
    Validate.validate_bundle
      { b with
        nuclides =
          [| { u with chi_matrix = Some { unnorm_chi with values = [| 0.4; 0.4 |] } }
           ; b.nuclides.(1)
          |]
      }
  in
  (match err_chi_a, err_chi_b with
   | ( Error (Atome_error.Validate.Chi_matrix_column_not_normalized _ as ea)
     , Error (Atome_error.Validate.Chi_matrix_column_not_normalized _ as eb) ) ->
     (* Mixed-block float# equality must not raise Invalid_argument. *)
     Alcotest.(check bool) "Validate.equal self" true (Atome_error.Validate.equal ea ea);
     Alcotest.(check bool) "Validate.equal diff" false (Atome_error.Validate.equal ea eb)
   | _ -> Alcotest.fail "expected Chi_matrix_column_not_normalized");
  (* 5. Unsorted fission_yields.product_zais *)
  let bad_fy : Types.fission_yields =
    { incident_energies_ev = [| 1.0e6 |]
    ; product_zais = [| 541350; 380900 |]
    ; indep_yields = [| 0.05; 0.04 |]
    ; cum_yields = [| 0.06; 0.05 |]
    ; sf_product_zais = [||]
    ; sf_yields = [||]
    }
  in
  (match
     Validate.validate_bundle
       { b with nuclides = [| { u with fission_yields = bad_fy }; b.nuclides.(1) |] }
   with
   | Error (Atome_error.Validate.Unsorted_fission_product_zais _) -> ()
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Unsorted_fission_product_zais");
  (* 6. Covariance: ascending ZAIs, factor non-negative diagonal, L L^T = rel_cov. *)
  let mk_cov zai factor_vals : Types.nuclide_covariance =
    { zai
    ; n_groups = 2
    ; reactions = [| 102 |]
    ; rel_cov = [| 0.04; 0.0; 0.0; 0.09 |]
    ; factor = factor_vals
    ; clip_frobenius_rel = 0.0
    }
  in
  let c_hi = mk_cov b.nuclides.(0).zai [| 0.2; 0.0; 0.0; 0.3 |] in
  let c_lo = mk_cov b.nuclides.(1).zai [| 0.2; 0.0; 0.0; 0.3 |] in
  (* b.nuclides.(0) is U-235 (922350) > b.nuclides.(1) Na-23 (110230), so [| c_hi; c_lo |]
     is descending. *)
  (match Validate.validate_bundle { b with covariances = [| c_hi; c_lo |] } with
   | Error (Atome_error.Validate.Cov_zais_not_ascending _) -> ()
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Cov_zais_not_ascending");
  let c_neg_diag = mk_cov b.nuclides.(0).zai [| -0.2; 0.0; 0.0; 0.3 |] in
  (match Validate.validate_bundle { b with covariances = [| c_neg_diag |] } with
   | Error (Atome_error.Validate.Cov_factor_negative_diagonal _) -> ()
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Cov_factor_negative_diagonal");
  let c_bad_llt = mk_cov b.nuclides.(0).zai [| 0.5; 0.0; 0.0; 0.3 |] in
  (match Validate.validate_bundle { b with covariances = [| c_bad_llt |] } with
   | Error (Atome_error.Validate.Cov_factor_llt_mismatch _ as e_llt) ->
     Alcotest.(check bool)
       "Cov_factor_llt_mismatch equal self"
       true
       (Atome_error.Validate.equal e_llt e_llt)
   | Error e -> Alcotest.fail (Atome_error.Validate.to_string e)
   | Ok () -> Alcotest.fail "expected Cov_factor_llt_mismatch");
  (* 7. Escape_xs mixed-block equality. *)
  match
    ( Escape_xs.compute_escape_xs
        ~bell_factor:(-1.0)
        ~mean_chord_cm:[| 1.0 |]
        ~dancoff:[| 0.5 |]
        ~n_groups:1
    , Escape_xs.compute_escape_xs
        ~bell_factor:(-2.0)
        ~mean_chord_cm:[| 1.0 |]
        ~dancoff:[| 0.5 |]
        ~n_groups:1 )
  with
  | Error e1, Error e2 ->
    Alcotest.(check bool) "Escape_xs.equal self" true (Atome_error.Escape_xs.equal e1 e1);
    Alcotest.(check bool) "Escape_xs.equal diff" false (Atome_error.Escape_xs.equal e1 e2)
  | _ -> Alcotest.fail "expected Escape_xs errors"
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
  ; Alcotest.test_case "hdf5_c23_boundaries" `Quick test_hdf5_c23_boundaries
  ; Alcotest.test_case "reader_negative_cases" `Quick test_reader_negative_cases
  ; Alcotest.test_case
      "validate_new_invariants_and_error_equal"
      `Quick
      test_validate_new_invariants_and_error_equal
  ; QCheck_alcotest.to_alcotest qcheck_five_service_a_invariants
  ; QCheck_alcotest.to_alcotest qcheck_negative_validation_cases
  ]
;;
