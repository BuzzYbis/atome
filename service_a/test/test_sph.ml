(* SPDX-License-Identifier: MIT *)

(** Unit tests bounded to [Atome_bundle.Sph]: Selengut flux/rate SPH equivalence factors,
    OpenMC v18.2 statepoint parsing, fixed-point SPH iteration, driver normalization, and
    Schema v1.5 pin power reconstruction + Tier-1 XML decks. *)

open Atome_bundle

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(** Synthetic absorbing supercell where naive multiplicative SPH diverges while damped
    Selengut fixed-point iteration converges cleanly. *)
let test_sph_fixed_point_absorbing_supercell () =
  let ref_flux = [| 2.0; 1.0 |] in
  let vols = [| 10.0; 2.0 |] in
  let eval_hom_flux mu = Ok [| 4.0 /. Float.sqrt mu.(0); 0.5 /. Float.sqrt mu.(1) |] in
  match
    Sph.solve_sph_fixed_point
      ~ref_flux
      ~region_vols:vols
      ~n_groups:1
      ~max_iter:80
      ~tol:1e-10
      ~relax:0.8
      ~eval_hom_flux
      ()
  with
  | Error err -> Alcotest.fail (Atome_error.Sph.to_string err)
  | Ok mu ->
    let hf = [| 4.0 /. Float.sqrt mu.(0); 0.5 /. Float.sqrt mu.(1) |] in
    let phi_v_ref = (vols.(0) *. ref_flux.(0)) +. (vols.(1) *. ref_flux.(1)) in
    let phi_v_hom = (vols.(0) *. hf.(0)) +. (vols.(1) *. hf.(1)) in
    let norm = phi_v_hom /. phi_v_ref in
    Alcotest.(check (float 1e-8))
      "fixed-point mu0 satisfies Eq 3.9"
      (ref_flux.(0) /. hf.(0) *. norm)
      mu.(0);
    Alcotest.(check (float 1e-8))
      "fixed-point mu1 satisfies Eq 3.9"
      (ref_flux.(1) /. hf.(1) *. norm)
      mu.(1)
;;

(* Emits a minimal OpenMC v18.2 HDF5 tally fixture in [cell, energy] or [energy, cell]
   filter order to verify axis permutation and ascending->descending group reversal. *)
let write_synthetic_openmc_v182
  ~h5_path
  ~n_realizations
  ~flux_cell0_asc
  ~flux_cell1_asc
  ?(energy_first = false)
  ()
  =
  Hdf5.with_new_file h5_path (fun fid ->
    Hdf5.write_i32_scalar fid "/tallies/tally 1/n_realizations" n_realizations;
    Hdf5.write_strings
      fid
      "/tallies/tally 1/score_bins"
      [| 3 |]
      [| "total"; "flux"; "fission" |];
    if energy_first
    then (
      Hdf5.write_i32 fid "/tallies/tally 1/filters" [| 2 |] [| 2; 1 |];
      Hdf5.write_strings fid "/tallies/filters/filter 2/type" [||] [| "energy" |];
      Hdf5.write_f64
        fid
        "/tallies/filters/filter 2/bins"
        [| 3 |]
        [| 1.0e-5; 1.0e5; 1.0e7 |];
      Hdf5.write_strings fid "/tallies/filters/filter 1/type" [||] [| "cell" |];
      Hdf5.write_i32 fid "/tallies/filters/filter 1/bins" [| 2 |] [| 10; 20 |])
    else (
      Hdf5.write_i32 fid "/tallies/tally 1/filters" [| 2 |] [| 1; 2 |];
      Hdf5.write_strings fid "/tallies/filters/filter 1/type" [||] [| "cell" |];
      Hdf5.write_i32 fid "/tallies/filters/filter 1/bins" [| 2 |] [| 10; 20 |];
      Hdf5.write_strings fid "/tallies/filters/filter 2/type" [||] [| "energy" |];
      Hdf5.write_f64
        fid
        "/tallies/filters/filter 2/bins"
        [| 3 |]
        [| 1.0e-5; 1.0e5; 1.0e7 |]);
    let results = Array.make (4 * 3 * 2) 0.0 in
    let nr = float_of_int n_realizations in
    let set_bin b total_v flux_v fiss_v =
      results.(((b * 3) + 0) * 2) <- total_v *. nr;
      results.((((b * 3) + 0) * 2) + 1) <- (total_v *. nr) ** 2.0;
      results.(((b * 3) + 1) * 2) <- flux_v *. nr;
      results.((((b * 3) + 1) * 2) + 1) <- (flux_v *. nr) ** 2.0;
      results.(((b * 3) + 2) * 2) <- fiss_v *. nr;
      results.((((b * 3) + 2) * 2) + 1) <- (fiss_v *. nr) ** 2.0
    in
    if energy_first
    then (
      set_bin 0 9.0 flux_cell0_asc.(0) 1.0;
      set_bin 1 7.0 flux_cell1_asc.(0) 0.0;
      set_bin 2 8.0 flux_cell0_asc.(1) 2.0;
      set_bin 3 6.0 flux_cell1_asc.(1) 0.0)
    else (
      set_bin 0 9.0 flux_cell0_asc.(0) 1.0;
      set_bin 1 8.0 flux_cell0_asc.(1) 2.0;
      set_bin 2 7.0 flux_cell1_asc.(0) 0.0;
      set_bin 3 6.0 flux_cell1_asc.(1) 0.0);
    Hdf5.write_f64 fid "/tallies/tally 1/results" [| 4; 3; 2 |] results)
;;

(** Verifies OpenMC v18.2 tally reading, transposed-filter equivalence, Selengut flux and
    volume-weighted reaction-rate SPH calculations, empty-group fallback, and error
    guards. *)
let test_openmc_v18_2_sph () =
  let tmp_ref = Filename.temp_file "openmc_ref_v182_" ".h5" in
  let tmp_hom = Filename.temp_file "openmc_hom_v182_" ".h5" in
  let tmp_ref_t = Filename.temp_file "openmc_ref_efirst_" ".h5" in
  Fun.protect
    ~finally:(fun () ->
      (try Sys.remove tmp_ref with
       | _ -> ());
      (try Sys.remove tmp_hom with
       | _ -> ());
      try Sys.remove tmp_ref_t with
      | _ -> ())
    (fun () ->
      write_synthetic_openmc_v182
        ~h5_path:tmp_ref
        ~n_realizations:100
        ~flux_cell0_asc:[| 20.0; 40.0 |]
        ~flux_cell1_asc:[| 2.0; 6.0 |]
        ();
      write_synthetic_openmc_v182
        ~h5_path:tmp_ref_t
        ~n_realizations:100
        ~flux_cell0_asc:[| 20.0; 40.0 |]
        ~flux_cell1_asc:[| 2.0; 6.0 |]
        ~energy_first:true
        ();
      write_synthetic_openmc_v182
        ~h5_path:tmp_hom
        ~n_realizations:50
        ~flux_cell0_asc:[| 20.0; 40.0 |]
        ~flux_cell1_asc:[| 4.0; 6.0 |]
        ();
      match
        ( Sph.read_openmc_tally_mean
            ~h5_path:tmp_ref
            ~tally_id:1
            ~score:(Sph.Score_name "flux")
            ()
        , Sph.read_openmc_tally_mean
            ~h5_path:tmp_ref_t
            ~tally_id:1
            ~score:(Sph.Score_name "flux")
            () )
      with
      | Error err, _ | _, Error err -> Alcotest.fail (Atome_error.Sph.to_string err)
      | Ok ref_raw, Ok ref_raw_t ->
        Alcotest.(check (float 1e-12)) "cell0 fast V*phi" 40.0 ref_raw.(0);
        Alcotest.(check (float 1e-12)) "cell0 slow V*phi" 20.0 ref_raw.(1);
        Alcotest.(check (float 1e-12)) "cell1 fast V*phi" 6.0 ref_raw.(2);
        Alcotest.(check (float 1e-12)) "cell1 slow V*phi" 2.0 ref_raw.(3);
        for i = 0 to 3 do
          Alcotest.(check (float 1e-12))
            "transposed tally matches"
            ref_raw.(i)
            ref_raw_t.(i)
        done;
        let region_vols = [| 10.0; 2.0 |] in
        let region_ids = [| "ic_mox"; "csd_rod" |] in
        (match
           Sph.sph_from_openmc_statepoint
             ~ref_h5_path:tmp_ref_t
             ~tally_id:1
             ~score:(Sph.Score_name "flux")
             ~hom_h5_path:tmp_hom
             ~region_ids
             ~region_vols
             ~n_groups:2
             ()
         with
         | Error err -> Alcotest.fail (Atome_error.Sph.to_string err)
         | Ok tbl ->
           let _, mu0 = tbl.(0) in
           let _, mu1 = tbl.(1) in
           Alcotest.(check (float 1e-12)) "fast group mu0 = 1" 1.0 mu0.(0);
           Alcotest.(check (float 1e-12)) "fast group mu1 = 1" 1.0 mu1.(0);
           Alcotest.(check (float 1e-12)) "slow group Selengut mu0" (12.0 /. 11.0) mu0.(1);
           Alcotest.(check (float 1e-12)) "slow group Selengut mu1" (6.0 /. 11.0) mu1.(1));
        (match
           Sph.sph_from_openmc_statepoint
             ~ref_h5_path:tmp_ref
             ~tally_id:1
             ~score:(Sph.Score_name "flux")
             ~hom_flux:[| 4.0; 2.0; 3.0; 2.0 |]
             ~region_ids
             ~region_vols
             ~n_groups:2
             ()
         with
         | Error err -> Alcotest.fail (Atome_error.Sph.to_string err)
         | Ok tbl2 ->
           let _, mu0 = tbl2.(0) in
           let _, mu1 = tbl2.(1) in
           Alcotest.(check (float 1e-12)) "mixed slow mu0" (12.0 /. 11.0) mu0.(1);
           Alcotest.(check (float 1e-12)) "mixed slow mu1" (6.0 /. 11.0) mu1.(1)));
  (match
     Sph.compute_sph_from_flux_ratios
       ~ref_flux:[| 2.0; 0.0; 1.0; 0.0 |]
       ~hom_flux:[| 4.0; 1.0; 3.0; 0.0 |]
       ~region_vols:[| 10.0; 2.0 |]
       ~n_groups:2
   with
   | Error err ->
     Alcotest.fail ("empty group SPH failed: " ^ Atome_error.Sph.to_string err)
   | Ok mu ->
     let expected_norm = 46.0 /. 22.0 in
     Alcotest.(check (float 1e-12)) "populated g0 reg0" (0.5 *. expected_norm) mu.(0);
     Alcotest.(check (float 1e-12)) "empty g1 reg0 = 1.0" 1.0 mu.(1);
     Alcotest.(check (float 1e-12))
       "populated g0 reg1"
       (1.0 /. 3.0 *. expected_norm)
       mu.(2);
     Alcotest.(check (float 1e-12)) "empty g1 reg1 = 1.0" 1.0 mu.(3));
  (match
     Sph.compute_sph_from_flux_ratios
       ~ref_flux:[| -1.0; 1.0 |]
       ~hom_flux:[| 1.0; 1.0 |]
       ~region_vols:[| 1.0 |]
       ~n_groups:2
   with
   | Error (Atome_error.Sph.Negative_or_non_finite_flux { region = 0; group = 0 }) -> ()
   | _ -> Alcotest.fail "expected Negative_or_non_finite_flux");
  let ref_rate = [| 0.30; 1.0e-12; 1.98; 1.0e-11 |] in
  let hom_rate = [| 0.90; 0.50; 2.00; 0.80 |] in
  let vw_ref_flux = [| 4.0; 2.0; 6.0; 8.0 |] in
  let vw_hom_flux = [| 2.0; 1.0; 8.0; 9.0 |] in
  (match
     Sph.compute_sph_from_rate_ratios
       ~ref_rate
       ~hom_rate
       ~ref_flux:vw_ref_flux
       ~hom_flux:vw_hom_flux
       ~n_groups:2
   with
   | Error err -> Alcotest.fail ("rate-ratio SPH failed: " ^ Atome_error.Sph.to_string err)
   | Ok mu_vw ->
     let norm0 = (2.0 +. 8.0) /. (4.0 +. 6.0) in
     let exp0 = 0.30 /. 0.90 *. norm0 in
     let exp2 = 1.98 /. 2.00 *. norm0 in
     Alcotest.(check bool) "abs vw SPH in (0,1)" true (mu_vw.(0) > 0.0 && mu_vw.(0) < 1.0);
     Alcotest.(check (float 1e-12)) "abs vw SPH exact" exp0 mu_vw.(0);
     Alcotest.(check (float 1e-12)) "small thermal fallback reg0" 1.0 mu_vw.(1);
     Alcotest.(check (float 1e-12)) "fuel vw SPH near 1" exp2 mu_vw.(2);
     Alcotest.(check (float 1e-12)) "small thermal fallback reg1" 1.0 mu_vw.(3);
     (match
        Sph.compute_sph_from_rate_ratios
          ~ref_rate:(Array.map (fun v -> v *. 7.5) ref_rate)
          ~hom_rate:(Array.map (fun v -> v *. 0.3) hom_rate)
          ~ref_flux:(Array.map (fun v -> v *. 7.5) vw_ref_flux)
          ~hom_flux:(Array.map (fun v -> v *. 0.3) vw_hom_flux)
          ~n_groups:2
      with
      | Error err ->
        Alcotest.fail ("scaled rate-ratio SPH failed: " ^ Atome_error.Sph.to_string err)
      | Ok mu_scaled ->
        for i = 0 to 3 do
          Alcotest.(check (float 1e-12)) "scale invariance" mu_vw.(i) mu_scaled.(i)
        done));
  Alcotest.(check bool)
    "negative rate rejected"
    true
    (Result.is_error
       (Sph.compute_sph_from_rate_ratios
          ~ref_rate:[| -0.1; 1.0 |]
          ~hom_rate:[| 1.0; 1.0 |]
          ~ref_flux:[| 1.0; 1.0 |]
          ~hom_flux:[| 1.0; 1.0 |]
          ~n_groups:2));
  Fun.protect
    ~finally:(fun () ->
      (try Sys.remove tmp_ref with
       | _ -> ());
      try Sys.remove tmp_hom with
      | _ -> ())
    (fun () ->
      write_synthetic_openmc_v182
        ~h5_path:tmp_ref
        ~n_realizations:100
        ~flux_cell0_asc:[| 20.0; 40.0 |]
        ~flux_cell1_asc:[| 2.0; 6.0 |]
        ();
      write_synthetic_openmc_v182
        ~h5_path:tmp_hom
        ~n_realizations:50
        ~flux_cell0_asc:[| 20.0; 40.0 |]
        ~flux_cell1_asc:[| 4.0; 6.0 |]
        ();
      match
        Sph.sph_vw_from_openmc_statepoint
          ~ref_h5_path:tmp_ref
          ~tally_id:1
          ~rate_score:(Sph.Score_name "total")
          ~hom_h5_path:tmp_hom
          ~region_ids:[| "ic_mox"; "csd_rod" |]
          ~n_groups:2
          ()
      with
      | Error err ->
        Alcotest.fail
          ("sph_vw_from_openmc_statepoint failed: " ^ Atome_error.Sph.to_string err)
      | Ok tbl ->
        let _, mu0 = tbl.(0) in
        let _, mu1 = tbl.(1) in
        Alcotest.(check (float 1e-12)) "hdf5 vw g0 reg0" 1.0 mu0.(0);
        Alcotest.(check (float 1e-12)) "hdf5 vw g1 reg0" (24.0 /. 22.0) mu0.(1);
        Alcotest.(check (float 1e-12)) "hdf5 vw g0 reg1" 1.0 mu1.(0);
        Alcotest.(check (float 1e-12)) "hdf5 vw g1 reg1" (24.0 /. 22.0) mu1.(1))
;;

(** Verifies driver-fuel normalization divides every region by [norm_region] and drops it. *)
let test_sph_driver_normalization () =
  let tbl : Sph.sph_table =
    [| "scp_abs", [| 0.80; 0.70; 0.60 |]
     ; "ic_mox", [| 0.98; 0.95; 0.80 |]
     ; "dimep_dil", [| 1.02; 1.01; 0.96 |]
    |]
  in
  match Sph.normalize_sph_to_region ~norm_region:"ic_mox" tbl with
  | Error err ->
    Alcotest.fail ("normalize_sph_to_region failed: " ^ Atome_error.Sph.to_string err)
  | Ok out ->
    Alcotest.(check int) "omits driver region" 2 (Array.length out);
    Alcotest.(check string) "first region scp_abs" "scp_abs" (fst out.(0));
    Alcotest.(check string) "second region dimep_dil" "dimep_dil" (fst out.(1));
    let scp_mu = snd out.(0) in
    let dim_mu = snd out.(1) in
    Alcotest.(check (float 1e-12)) "scp_abs g0 ratio" (0.80 /. 0.98) scp_mu.(0);
    Alcotest.(check (float 1e-12)) "scp_abs g2 ratio" (0.60 /. 0.80) scp_mu.(2);
    Alcotest.(check (float 1e-12)) "dimep_dil g2 ratio" (0.96 /. 0.80) dim_mu.(2);
    (match Sph.normalize_sph_to_region ~norm_region:"oc_mox" tbl with
     | Error (Atome_error.Sph.Norm_region_not_found "oc_mox") -> ()
     | _ -> Alcotest.fail "expected Norm_region_not_found")
;;

(** Verifies Schema 1.5.0 [/pin_recon] HDF5 round-trip, OpenMC distribcell extraction, and
    Tier-1 OpenMC XML deck generation. *)
let test_schema_v15_pin_recon_and_tier1_decks () =
  let b = Synthetic.make_spx_v15_ecco33 () in
  (match Validate.validate_bundle b with
   | Ok () -> ()
   | Error err ->
     Alcotest.fail ("spx v1.5 bundle invalid: " ^ Atome_error.Validate.to_string err));
  let bad_mean = { b with pin_form_factors = [| "ic_mox", Array.make 271 1.05 |] } in
  (match Validate.validate_bundle bad_mean with
   | Error (Atome_error.Validate.Pin_recon_mean_not_unit { region = "ic_mox"; _ }) -> ()
   | _ -> Alcotest.fail "expected Pin_recon_mean_not_unit");
  let bad_reg =
    { b with pin_form_factors = [| "nonexistent_reg", Array.make 91 1.0 |] }
  in
  (match Validate.validate_bundle bad_reg with
   | Error (Atome_error.Validate.Unknown_pin_recon_region "nonexistent_reg") -> ()
   | _ -> Alcotest.fail "expected Unknown_pin_recon_region");
  let tmp_v15 = Filename.concat (Filename.get_temp_dir_name ()) "atome_spx_v15_test" in
  Test_support.cleanup_bundle_dir tmp_v15;
  (match Writer.write_bundle ~out_dir:tmp_v15 b with
   | Error err ->
     Alcotest.fail ("write spx v1.5 failed: " ^ Atome_error.Writer.to_string err)
   | Ok _ ->
     let mj = Yojson.Safe.from_file (Filename.concat tmp_v15 "manifest.json") in
     Alcotest.(check string)
       "schema_version bumped to 1.5.0"
       "1.5.0"
       Yojson.Safe.Util.(member "schema_version" mj |> to_string);
     Hdf5.with_readonly_file (Filename.concat tmp_v15 "bundle.h5") (fun fid ->
       Alcotest.(check bool)
         "/pin_recon/ic_mox/form_factors present"
         true
         (Hdf5.exists fid "/pin_recon/ic_mox/form_factors");
       let ic_ff = Hdf5.read_f64_flat fid "/pin_recon/ic_mox/form_factors" in
       Alcotest.(check int) "ic_mox has 271 pin form factors" 271 (Array.length ic_ff);
       let mean = Array.fold_left ( +. ) 0.0 ic_ff /. 271.0 in
       Alcotest.(check (float 1e-12)) "ic_mox pin form factor mean = 1.0" 1.0 mean;
       let rb_ff = Hdf5.read_f64_flat fid "/pin_recon/rad_blanket/form_factors" in
       Alcotest.(check int) "rad_blanket has 91 pin form factors" 91 (Array.length rb_ff));
     Test_support.cleanup_bundle_dir tmp_v15);
  let sp_h5 = Filename.temp_file "openmc_pin271_" ".h5" in
  Fun.protect
    ~finally:(fun () ->
      try Sys.remove sp_h5 with
      | _ -> ())
    (fun () ->
      Hdf5.with_new_file sp_h5 (fun fid ->
        Hdf5.write_i32_scalar fid "/tallies/tally 1/n_realizations" 50;
        Hdf5.write_strings fid "/tallies/tally 1/score_bins" [| 1 |] [| "fission" |];
        Hdf5.write_i32 fid "/tallies/tally 1/filters" [| 1 |] [| 1 |];
        Hdf5.write_strings fid "/tallies/filters/filter 1/type" [||] [| "distribcell" |];
        Hdf5.write_i32_scalar fid "/tallies/filters/filter 1/n_bins" 271;
        let res = Array.make (271 * 1 * 2) 0.0 in
        for p = 0 to 270 do
          let v = 10.0 +. (0.05 *. float_of_int (p mod 19)) in
          res.(p * 2) <- v *. 50.0;
          res.((p * 2) + 1) <- (v *. 50.0) ** 2.0
        done;
        Hdf5.write_f64 fid "/tallies/tally 1/results" [| 271; 1; 2 |] res);
      match
        Sph.extract_pin_form_factors_from_openmc ~h5_path:sp_h5 ~tally_id:1 ~n_pins:271 ()
      with
      | Error err ->
        Alcotest.fail ("pin form extraction failed: " ^ Atome_error.Sph.to_string err)
      | Ok ff ->
        Alcotest.(check int) "extracted 271 pin factors" 271 (Array.length ff);
        let m = Array.fold_left ( +. ) 0.0 ff /. 271.0 in
        Alcotest.(check (float 1e-12)) "extracted pin factors mean = 1.0" 1.0 m);
  let t1_dir = Filename.concat (Filename.get_temp_dir_name ()) "atome_tier1_xml_test" in
  match
    External_decks.emit_openmc_tier1_decks
      ~out_dir:t1_dir
      ~energy_bounds_ev:Synthetic.ecco33_bounds_ev
  with
  | Error err -> Alcotest.fail (Atome_error.External_decks.to_string err)
  | Ok () ->
    let mox_geom =
      Test_support.read_all_file (Filename.concat t1_dir "mox_271/geometry.xml")
    in
    let mox_mat =
      Test_support.read_all_file (Filename.concat t1_dir "mox_271/materials.xml")
    in
    let mox_tal =
      Test_support.read_all_file (Filename.concat t1_dir "mox_271/tallies.xml")
    in
    let scp_geom =
      Test_support.read_all_file (Filename.concat t1_dir "scp_31/geometry.xml")
    in
    let scp_set =
      Test_support.read_all_file (Filename.concat t1_dir "scp_31/settings.xml")
    in
    let cs_geom =
      Test_support.read_all_file
        (Filename.concat t1_dir "scp_dimep_colorset/geometry.xml")
    in
    let cs_hom_geom =
      Test_support.read_all_file
        (Filename.concat t1_dir "scp_dimep_colorset_hom/geometry.xml")
    in
    let tr_geom =
      Test_support.read_all_file
        (Filename.concat t1_dir "transversal_column/geometry.xml")
    in
    Alcotest.(check bool)
      "Tier 1 OpenMC XMLs contain hex_lattice, distribcell, 9.35 duct, C0, fixed-source \
       scp_31, het+hom DIMEP color-set, transversal column"
      true
      (Test_support.contains_substring ~needle:"<hex_lattice" mox_geom
       && Test_support.contains_substring ~needle:"coeffs=\"0.0 0.0 9.35\"" mox_geom
       && Test_support.contains_substring ~needle:"\"C0\"" mox_mat
       && (not (Test_support.contains_substring ~needle:"\"C12\"" mox_mat))
       && Test_support.contains_substring ~needle:"type=\"distribcell\"" mox_tal
       && Test_support.contains_substring ~needle:"n_rings=\"4\"" scp_geom
       && Test_support.contains_substring
            ~needle:"<run_mode>fixed source</run_mode>"
            scp_set
       && (not (Test_support.contains_substring ~needle:"<inactive>" scp_set))
       && Test_support.contains_substring ~needle:"id=\"150\"" cs_geom
       && Test_support.contains_substring ~needle:"material=\"10\"" cs_hom_geom
       && Test_support.contains_substring ~needle:"Fig. 6.20" tr_geom)
;;

let suite =
  [ Alcotest.test_case "openmc_v18_2_sph" `Quick test_openmc_v18_2_sph
  ; Alcotest.test_case
      "sph_fixed_point_absorbing_supercell"
      `Quick
      test_sph_fixed_point_absorbing_supercell
  ; Alcotest.test_case "sph_driver_normalization" `Quick test_sph_driver_normalization
  ; Alcotest.test_case
      "schema_v15_pin_recon_and_tier1_decks"
      `Quick
      test_schema_v15_pin_recon_and_tier1_decks
  ]
;;
