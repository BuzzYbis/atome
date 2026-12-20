(* SPDX-License-Identifier: MIT *)

(** Unit tests bounded to [Atome_endf.Gendf] and GENDF-to-bundle ingestion ([AWR * m_n],
    subthreshold nubar extraction, B-10 capture vs nalpha split, delayed neutron data,
    SF-only yields, and transmutation collapse). *)

open Atome_units
open Atome_endf

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(** NJOY GROUPR outputs MF3/MT452,455,456 as nu-bar directly (already weighted by phi)
    when MF3/MT18 is tiny (sub-threshold); ensures we do not divide by sig_f. *)
let test_gendf_subthreshold_nubar_no_sigf_division () =
  let card f1 f2 f3 f4 f5 f6 mat mf mt seq =
    Printf.sprintf "%11s%11s%11s%11s%11s%11s%4d%2d%3d%5d" f1 f2 f3 f4 f5 f6 mat mf mt seq
  in
  let i11 n = Printf.sprintf "%11d" n in
  let z = " 0.000000+0" in
  let lines =
    [ Printf.sprintf "%-66s%4d%2d%3d%5d" "Sub-threshold nubar GENDF fixture" 1 0 0 1
    ; card " 9.223800+4" " 2.360000+2" (i11 0) (i11 1) (i11 (-1)) (i11 0) 9237 1 451 1
    ; card " 3.000000+2" z (i11 1) (i11 0) (i11 3) (i11 0) 9237 1 451 2
    ; card " 1.00000+10" " 1.000000+5" " 1.000000+7" z z z 9237 1 451 3
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 1 0 4
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 1 5
    ; card z z (i11 2) (i11 0) (i11 2) (i11 1) 9237 3 1 6
    ; card " 1.000000+0" " 1.000000+1" z z z z 9237 3 1 7
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 8
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 18 9
    ; card z z (i11 2) (i11 0) (i11 2) (i11 1) 9237 3 18 10
    ; card " 1.000000+0" " 1.000000-8" z z z z 9237 3 18 11
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 12
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 102 13
    ; card z z (i11 2) (i11 0) (i11 2) (i11 1) 9237 3 102 14
    ; card " 1.000000+0" " 1.000000+0" z z z z 9237 3 102 15
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 16
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 452 17
    ; card z z (i11 3) (i11 0) (i11 3) (i11 1) 9237 3 452 18
    ; card " 1.000000+0" " 2.390000+0" " 1.000000-8" z z z 9237 3 452 19
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 20
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 455 21
    ; card z z (i11 3) (i11 0) (i11 3) (i11 1) 9237 3 455 22
    ; card " 8.000000-2" " 4.000000-2" " 1.000000-8" z z z 9237 3 455 23
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 24
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 456 25
    ; card z z (i11 3) (i11 0) (i11 3) (i11 1) 9237 3 456 26
    ; card " 1.000000+0" " 2.350000+0" " 1.000000-8" z z z 9237 3 456 27
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 28
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 0 0 29
    ]
  in
  let s = String.concat "\n" lines ^ "\n" in
  match Gendf.parse_string ~log:Atome_log.noop s with
  | Error err -> Alcotest.fail (Atome_error.Gendf.to_string err)
  | Ok [ nuc ] ->
    Alcotest.(check (float 1e-12)) "nu_prompt not divided by sig_f" 2.35 nuc.nu_prompt.(0);
    Alcotest.(check (float 1e-12))
      "nu_delayed not divided by sig_f"
      0.04
      nuc.nu_delayed.(0);
    Alcotest.(check (float 1e-15))
      "sigma_inf[nu_fission] = nu_tot * sig_f"
      2.39e-8
      nuc.sigma_inf.(7)
  | Ok _ -> Alcotest.fail "expected single U-238 nuclide"
;;

(** Verifies atomic mass conversion ([AWR * m_n]) and canonical 11-reaction layout. *)
let test_gendf_awr_and_n3n () =
  match Gendf.parse_file (Test_support.find_fixture "mini_4g.gendf") with
  | Error err -> Alcotest.fail (Atome_error.Gendf.to_string err)
  | Ok nucs ->
    let u235 =
      List.find (fun (n : Gendf.gendf_nuclide) -> Nuclide_id.to_int n.zai = 922350) nucs
    in
    let expected_amu = 233.0250 *. 1.00866491595 in
    Alcotest.(check (float 1e-9))
      "U235 mass uses AWR*mn [amu]"
      expected_amu
      u235.atomic_mass_amu;
    Alcotest.(check int)
      "rx_names includes n3n and inelastic (11 slots)"
      11
      (Array.length Gendf.rx_names);
    Alcotest.(check string) "slot 10 is inelastic" "inelastic" Gendf.rx_names.(10)
;;

(** Parses [mini_4g.gendf], verifies B-10 reaction channels and U-235 delayed data, and
    runs an end-to-end 4G->2G [Pipeline.build_bundle] + HDF5 read-back check. *)
let test_gendf_parse_collapse_and_pipeline () =
  let gendf_path = Test_support.find_fixture "mini_4g.gendf" in
  match Gendf.parse_file gendf_path with
  | Error err -> Alcotest.fail (Atome_error.Gendf.to_string err)
  | Ok nucs ->
    Alcotest.(check int) "3 GENDF nuclides (B10, Na23, U235)" 3 (List.length nucs);
    let b10 =
      List.find (fun (n : Gendf.gendf_nuclide) -> Nuclide_id.to_int n.zai = 50100) nucs
    in
    (* B-10 capture = MT102 only (tiny), nalpha = MT107 (large), absorption = sum *)
    Alcotest.(check bool)
      "B-10 MT102 capture << MT107 nalpha"
      true
      (b10.sigma_inf.((2 * 4) + 3) < 1.0 && b10.sigma_inf.((6 * 4) + 3) > 100.0);
    Alcotest.(check (float 1e-6))
      "B-10 absorption = capture + np + nalpha (g=3)"
      (b10.sigma_inf.((2 * 4) + 3)
       +. b10.sigma_inf.((5 * 4) + 3)
       +. b10.sigma_inf.((6 * 4) + 3))
      b10.sigma_inf.((1 * 4) + 3);
    let u235 =
      List.find (fun (n : Gendf.gendf_nuclide) -> Nuclide_id.to_int n.zai = 922350) nucs
    in
    Alcotest.(check int) "2 temps sorted" 2 (Array.length u235.temp_grid_k);
    Alcotest.(check (float 1e-6))
      "E_0 = 1e7 eV descending"
      1.0e7
      (Units.to_float u235.energy_bounds_ev.(0));
    Alcotest.(check (float 1e-12))
      "E_4 = 1e-5 eV"
      1.0e-5
      (Units.to_float u235.energy_bounds_ev.(4));
    let sum_chi = Array.fold_left ( +. ) 0.0 u235.chi_prompt in
    Alcotest.(check (float 1e-12)) "chi_prompt sums to 1" 1.0 sum_chi;
    (* MF6/MT18 IG=0 chi_prompt and MF5/MT455 8-family chi_delayed *)
    Alcotest.(check (float 1e-6)) "U235 chi_prompt[0] from IG=0" 0.35 u235.chi_prompt.(0);
    Alcotest.(check int) "U235 chi_delayed length 8*4" 32 (Array.length u235.chi_delayed);
    Alcotest.(check bool)
      "U235 chi_delayed differs from chi_prompt"
      true
      (Float.abs (u235.chi_delayed.(0) -. u235.chi_prompt.(0)) > 0.05);
    Alcotest.(check bool)
      "U235 delayed_lambda_s_inv parsed"
      true
      (Option.is_some u235.delayed_lambda_s_inv);
    Alcotest.(check bool)
      "U235 nu_delayed_per_family parsed"
      true
      (Option.is_some u235.nu_delayed_per_family);
    Alcotest.(check bool)
      "U235 inv_vel_s_per_cm converted (0.01 * s/m)"
      true
      (Option.is_some u235.inv_vel_s_per_cm);
    let expected_nu_p = [| 2.52; 2.46; 2.43; 2.414 |] in
    let expected_nu_d = [| 0.0165; 0.0162; 0.0160; 0.0158 |] in
    let expected_nuf = [| 2.5365 *. 1.3; 2.4762 *. 1.8; 2.4460 *. 3.5; 2.4298 *. 8.0 |] in
    for grp = 0 to 3 do
      Alcotest.(check (float 1e-9))
        (Printf.sprintf "U235 nu_prompt[%d]" grp)
        expected_nu_p.(grp)
        u235.nu_prompt.(grp);
      Alcotest.(check (float 1e-9))
        (Printf.sprintf "U235 nu_delayed[%d]" grp)
        expected_nu_d.(grp)
        u235.nu_delayed.(grp);
      Alcotest.(check (float 1e-6))
        (Printf.sprintf "U235 sigma_inf nu_fission[%d]" grp)
        expected_nuf.(grp)
        u235.sigma_inf.((7 * 4) + grp)
    done;
    let cfg_path = Test_support.find_fixture "build_config.json" in
    (match Atome_bundle.Pipeline.load_build_config_json cfg_path with
     | Error err -> Alcotest.fail (Atome_error.App.to_string err)
     | Ok cfg ->
       let tmp_dir =
         Filename.concat (Filename.get_temp_dir_name ()) "atome_service_a_pipeline_e2e"
       in
       Test_support.cleanup_bundle_dir tmp_dir;
       (match Atome_bundle.Pipeline.build_bundle ~out_dir:tmp_dir cfg with
        | Error err -> Alcotest.fail (Atome_error.App.to_string err)
        | Ok sha ->
          Alcotest.(check int) "pipeline sha256 len" 64 (String.length sha);
          let h5_path = Filename.concat tmp_dir "bundle.h5" in
          let manifest_path = Filename.concat tmp_dir "manifest.json" in
          let mj = Yojson.Safe.from_file manifest_path in
          let runtime_h5_ver = Atome_bundle.Hdf5.libversion () in
          Alcotest.(check string)
            "manifest hdf5_version matches runtime H5get_libversion"
            runtime_h5_ver
            Yojson.Safe.Util.(member "hdf5_version" mj |> to_string);
          let prov_hash_1 =
            Yojson.Safe.Util.(member "sha256_provenance" mj |> to_string)
          in
          (* Provenance hash is path-independent and includes sph_json + config *)
          let cfg_copy = { cfg with sph_json = None } in
          let tmp_dir2 =
            Filename.concat
              (Filename.get_temp_dir_name ())
              "atome_service_a_pipeline_e2e_2"
          in
          Test_support.cleanup_bundle_dir tmp_dir2;
          (match Atome_bundle.Pipeline.build_bundle ~out_dir:tmp_dir2 cfg_copy with
           | Error err -> Alcotest.fail (Atome_error.App.to_string err)
           | Ok _ ->
             let mj2 = Yojson.Safe.from_file (Filename.concat tmp_dir2 "manifest.json") in
             let prov_hash_2 =
               Yojson.Safe.Util.(member "sha256_provenance" mj2 |> to_string)
             in
             Alcotest.(check bool)
               "sha256_provenance changes when sph_json omitted"
               true
               (prov_hash_1 <> prov_hash_2);
             Test_support.cleanup_bundle_dir tmp_dir2);
          Atome_bundle.Hdf5.with_readonly_file h5_path (fun fid ->
            Alcotest.(check bool)
              "SPH dataset exists"
              true
              (Atome_bundle.Hdf5.exists fid "/macro_tables/csd_rod/sph_factors");
            let sph_csd =
              Atome_bundle.Hdf5.read_f64_flat fid "/macro_tables/csd_rod/sph_factors"
            in
            Alcotest.(check (float 1e-12)) "csd_rod mu[0]" 0.94 sph_csd.(0);
            Alcotest.(check (float 1e-12)) "csd_rod mu[1]" 0.88 sph_csd.(1);
            (* Region-spectrum-weighted inv_velocity_s_per_cm differs by region in
               collapsed group 1 *)
            let iv =
              Atome_bundle.Hdf5.read_f64_flat fid "/metadata/inv_velocity_s_per_cm"
            in
            Alcotest.(check int) "inv_vel len = 2*2" 4 (Array.length iv);
            Alcotest.(check bool)
              "inv_vel[ic_mox, g=1] != inv_vel[csd_rod, g=1]"
              true
              (Float.abs (iv.(1) -. iv.(3)) > 1e-12);
            let alpha_h =
              Atome_bundle.Hdf5.read_f64_flat fid "/metadata/decay_heat_ans51/alpha_h"
            in
            let lambda_h =
              Atome_bundle.Hdf5.read_f64_flat
                fid
                "/metadata/decay_heat_ans51/lambda_h_s_inv"
            in
            Alcotest.(check int) "23 ANS-5.1 decay heat groups" 23 (Array.length alpha_h);
            Alcotest.(check int) "23 ANS-5.1 lambda groups" 23 (Array.length lambda_h);
            Alcotest.(check (float 1e-10))
              "sum(alpha_h) = 1.0"
              1.0
              (Array.fold_left ( +. ) 0.0 alpha_h);
            let kc_u235 =
              Atome_bundle.Hdf5.read_f64_flat
                fid
                "/nuclides/92_235_0/scalars/kappa_capture_ev"
            in
            Alcotest.(check bool) "U235 kappa_capture_ev > 0" true (kc_u235.(0) > 1.0e6);
            Alcotest.(check bool)
              "U235 transmutation_branching populated"
              true
              (Atome_bundle.Hdf5.exists
                 fid
                 "/nuclides/92_235_0/transmutation_branching/rx_id");
            let cd =
              Atome_bundle.Hdf5.read_f64_flat
                fid
                "/nuclides/92_235_0/fission_spectra/chi_delayed"
            in
            let cp =
              Atome_bundle.Hdf5.read_f64_flat
                fid
                "/nuclides/92_235_0/fission_spectra/chi_prompt"
            in
            Alcotest.(check bool)
              "bundle chi_delayed != chi_prompt"
              true
              (Float.abs (cd.(0) -. cp.(0)) > 1e-3));
          Test_support.cleanup_bundle_dir tmp_dir))
;;

(** Verifies SF-only fission yield serialization ([ky=0, ne=0, ksf>0]) and
    capture-rate-weighted isomeric ratio condensation during [Collapse.collapse_bundle]. *)
let test_sf_only_and_transmutation_collapse () =
  let open Atome_bundle in
  let b = Synthetic.make_two_group_analytic () in
  let u = b.Types.nuclides.(0) in
  let na = b.Types.nuclides.(1) in
  let sf_only =
    { na with
      zai = Synthetic.must_zai 96 244 0
    ; lambda_sf_s_inv = Units.s_inv 1.0e-11
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [| 531350; 541350 |]
        ; sf_yields = [| 0.03; 0.06 |]
        }
    }
  in
  let b_sf = { b with nuclides = [| u; sf_only |] } in
  let tmp_sf = Filename.concat (Filename.get_temp_dir_name ()) "atome_sf_only_test" in
  Test_support.cleanup_bundle_dir tmp_sf;
  (match Writer.write_bundle ~out_dir:tmp_sf b_sf with
   | Error err -> Alcotest.fail (Atome_error.Writer.to_string err)
   | Ok _ ->
     Hdf5.with_readonly_file (Filename.concat tmp_sf "bundle.h5") (fun fid ->
       Alcotest.(check bool)
         "SF-only sf_product_zais written when ky=0, ne=0"
         true
         (Hdf5.exists fid "/nuclides/96_244_0/fission_yields/sf_product_zais");
       let sf_y = Hdf5.read_f64_flat fid "/nuclides/96_244_0/fission_yields/sf_yields" in
       Alcotest.(check (float 1e-12)) "sf_yields[1]" 0.06 sf_y.(1));
     Test_support.cleanup_bundle_dir tmp_sf);
  let u_tb =
    { u with
      transmutation_branching =
        { rx_id = [| 0 |]; target_zais = [| 922360 |]; isomeric_ratios = [| 0.2; 0.8 |] }
    }
  in
  let b_tb = { b with nuclides = [| u_tb; na |] } in
  let flux = [| 1.0; 1.0 |] in
  (match
     Collapse.collapse_bundle
       ~target_bounds_ev:(Array.map Units.ev [| 1.964e7; 1.0e-5 |])
       ~flux_spectrum:flux
       b_tb
   with
   | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
   | Ok c ->
     (* u.sigma_inf capture = [0.5; 2.0], flux = [1.0; 1.0] -> (0.2*0.5 +
        0.8*2.0)/(0.5+2.0) = 0.68 *)
     let iso = c.nuclides.(0).transmutation_branching.isomeric_ratios.(0) in
     Alcotest.(check (float 1e-12)) "capture-rate-weighted isomeric ratio = 0.68" 0.68 iso);
  let b_bad_sph = { b with sph_factors = [| "core", [| 1.0; 1.0; 1.0 |] |] } in
  match
    Collapse.collapse_bundle
      ~target_bounds_ev:(Array.map Units.ev [| 1.964e7; 1.0e-5 |])
      ~flux_spectrum:flux
      b_bad_sph
  with
  | Error (Atome_error.Collapse.Sph_length_mismatch { region = "core"; got = 3; _ }) -> ()
  | _ -> Alcotest.fail "expected Collapse.Sph_length_mismatch for SPH length 3"
;;

let suite =
  [ Alcotest.test_case
      "gendf_parse_collapse_and_pipeline"
      `Quick
      test_gendf_parse_collapse_and_pipeline
  ; Alcotest.test_case
      "sf_only_and_transmutation_collapse"
      `Quick
      test_sf_only_and_transmutation_collapse
  ; Alcotest.test_case "gendf_awr_and_n3n" `Quick test_gendf_awr_and_n3n
  ; Alcotest.test_case
      "gendf_subthreshold_nubar_no_sigf_division"
      `Quick
      test_gendf_subthreshold_nubar_no_sigf_division
  ]
;;
