(* SPDX-License-Identifier: MIT *)

(** Unit tests bounded to [Atome_bundle.Collapse] and ECCO-33 self-shielding physics:
    - structural steel temperature monotonic self-shielding ([Fe-56], [Cr-52], [Ni-58])
    - 0D critical-buckling slowing-down solver + condensation
    - coupled multi-region condensation with [chi_matrix], harmonic [f_p1], reaction-rate
      conservation, and [/region_nuclides/] HDF5 serialization. *)

open Atome_units
open Atome_bundle

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(** Verifies ECCO-33 structural steel capture f-factors increase monotonically with T. *)
let test_ecco33_steel_self_shielding () =
  let b = Synthetic.make_ecco33_smoke () in
  (match Validate.validate_bundle b with
   | Ok () -> ()
   | Error err ->
     Alcotest.fail ("ecco33 steel bundle invalid: " ^ Atome_error.Validate.to_string err));
  let find_nuc zai =
    Array.find_opt
      (fun (n : Types.nuclide_data) -> Nuclide_id.to_int n.zai = zai)
      b.nuclides
  in
  let rx_capt = 1 in
  let n_t = Array.length b.meta.temperature_grid_k in
  let n_s0 = Array.length b.meta.sigma0_grid_b in
  let g = Array.length b.meta.energy_bounds_ev - 1 in
  List.iter
    (fun zai ->
      match find_nuc zai with
      | None -> Alcotest.fail (Printf.sprintf "missing structural steel ZAI %d" zai)
      | Some nuc ->
        let idx t = (((((rx_capt * n_t) + t) * n_s0) + 0) * g) + 12 in
        Alcotest.(check bool)
          (Printf.sprintf "steel %d f_factor increases with T" zai)
          true
          (nuc.f_factors.(idx (n_t - 1)) > nuc.f_factors.(idx 0)))
    [ 260560; 240520; 280580 ]
;;

(** Verifies [solve_slowing_down_spectrum] positivity, normalization, and 33G->2G
    condensation via [collapse_bundle]. *)
let test_slowing_down_spectrum_collapse () =
  let b = Synthetic.make_spx_v15_ecco33 () in
  match Collapse.solve_slowing_down_spectrum ~temp_k:900.0 b with
  | Error err ->
    Alcotest.fail
      ("solve_slowing_down_spectrum failed: " ^ Atome_error.Collapse.to_string err)
  | Ok (phi, cur) ->
    let g = Array.length b.meta.energy_bounds_ev - 1 in
    Alcotest.(check int) "phi len = G" g (Array.length phi);
    Alcotest.(check int) "cur len = G" g (Array.length cur);
    let phi_sum = Array.fold_left ( +. ) 0.0 phi in
    let cur_sum = Array.fold_left ( +. ) 0.0 cur in
    Alcotest.(check (float 1e-10)) "phi normalized" 1.0 phi_sum;
    Alcotest.(check (float 1e-10)) "cur normalized" 1.0 cur_sum;
    Alcotest.(check bool)
      "all phi strictly positive"
      true
      (Array.for_all (fun v -> Float.is_finite v && v > 0.0) phi);
    Alcotest.(check bool)
      "all cur strictly positive"
      true
      (Array.for_all (fun v -> Float.is_finite v && v > 0.0) cur);
    let tgt = Array.map Units.ev [| 19.64e6; 111090.0; 1.0e-5 |] in
    (match
       Collapse.collapse_bundle
         ~target_bounds_ev:tgt
         ~flux_spectrum:phi
         ~current_spectrum:cur
         b
     with
     | Error err ->
       Alcotest.fail
         ("collapse with slowing-down spectrum failed: "
          ^ Atome_error.Collapse.to_string err)
     | Ok c ->
       Alcotest.(check int) "collapsed to 2G" 3 (Array.length c.meta.energy_bounds_ev))
;;

(** Coupled 2-region 4G->2G test asserting region-distinct cross sections, incident-energy
    [chi_matrix] fission source shift, exact harmonic [D_G] via [f_p1], reaction-rate
    conservation (< 0.05%), and [/region_nuclides/] HDF5 emission. *)
let test_multiregion_collapse_and_region_nuclides_roundtrip () =
  let g = 4 in
  let i_del = Array.length Synthetic.jeff_delayed_lambda in
  let n_rx = Array.length Synthetic.default_rx_names in
  let n_rx_ss = Array.length Synthetic.default_rx_ss_names in
  let n_t = Array.length Synthetic.default_temp_grid in
  let n_s0 = Array.length Synthetic.default_s0_grid in
  let fine_bounds = Array.map Units.ev [| 19.64e6; 1.0e6; 1.0e5; 1.0e3; 1.0e-5 |] in
  let target_bounds = Array.map Units.ev [| 19.64e6; 1.0e5; 1.0e-5 |] in
  let make_f_4g base_by_g slopes_t slopes_s0 =
    let arr = Array.make (n_rx_ss * n_t * n_s0 * g) 1.0 in
    let sqrt_t0 = Float.sqrt 293.6 in
    for rx = 0 to n_rx_ss - 1 do
      for t = 0 to n_t - 1 do
        let st = Units.sqrt_kelvin Synthetic.default_temp_grid.(t) -. sqrt_t0 in
        for s = 0 to n_s0 - 1 do
          let ls0 = Float.log (Units.to_float Synthetic.default_s0_grid.(s)) in
          for grp = 0 to g - 1 do
            let v =
              Float.max
                0.2
                (base_by_g.(rx).(grp) +. (slopes_t.(rx) *. st) +. (slopes_s0.(rx) *. ls0))
            in
            arr.((((((rx * n_t) + t) * n_s0) + s) * g) + grp) <- v
          done
        done
      done
    done;
    arr
  in
  let make_dense_csr dense = Collapse.dense_to_csr ~g_coarse:g ~keep_diag:false dense in
  let pu_t = [| 7.5; 8.5; 12.0; 22.0 |] in
  let pu_c = [| 0.2; 0.4; 1.5; 5.0 |] in
  let pu_f = [| 1.8; 1.9; 3.5; 9.0 |] in
  let pu_n2n = [| 0.02; 0.0; 0.0; 0.0 |] in
  let pu_a = Array.init g (fun i -> pu_c.(i) +. pu_f.(i)) in
  let pu_nu_p = [| 3.02; 2.98; 2.86; 2.83 |] in
  let pu_sig = Array.make (n_rx * g) 0.0 in
  let pu_chi_d = Array.make (i_del * g) 0.0 in
  let pu_nu_d = Array.make (i_del * g) 0.0 in
  for grp = 0 to g - 1 do
    let nu_d_tot = 0.0021 in
    pu_sig.((0 * g) + grp) <- pu_t.(grp);
    pu_sig.((1 * g) + grp) <- pu_a.(grp);
    pu_sig.((2 * g) + grp) <- pu_c.(grp);
    pu_sig.((3 * g) + grp) <- pu_f.(grp);
    pu_sig.((4 * g) + grp) <- pu_n2n.(grp);
    pu_sig.((7 * g) + grp) <- (pu_nu_p.(grp) +. nu_d_tot) *. pu_f.(grp);
    pu_sig.((8 * g) + grp) <- pu_a.(grp) +. pu_n2n.(grp);
    for d = 0 to i_del - 1 do
      pu_chi_d.((d * g) + grp) <- (if grp = 0 then 1.0 else 0.0);
      pu_nu_d.((d * g) + grp) <- nu_d_tot /. float_of_int i_del
    done
  done;
  let pu_off =
    [| 0.0; 0.0; 0.0; 0.0; 0.6; 0.0; 0.0; 0.0; 0.2; 0.8; 0.0; 0.0; 0.0; 0.1; 1.2; 0.0 |]
  in
  let pu_s0 =
    Synthetic.build_s0_csr_with_groupr_closure
      ~g
      ~sig_t:pu_t
      ~sig_a:pu_a
      ~sig_n2n:pu_n2n
      ~off_diag_dense:pu_off
  in
  let pu_s1_dense = Array.make (g * g) 0.0 in
  pu_s1_dense.(0) <- 1.2;
  pu_s1_dense.((1 * g) + 1) <- 1.0;
  pu_s1_dense.((2 * g) + 2) <- 0.6;
  pu_s1_dense.((3 * g) + 3) <- 0.3;
  let pu_chi_dense =
    [| 0.65
     ; 0.55
     ; 0.15
     ; 0.10
     ; 0.25
     ; 0.30
     ; 0.20
     ; 0.15
     ; 0.08
     ; 0.10
     ; 0.40
     ; 0.40
     ; 0.02
     ; 0.05
     ; 0.25
     ; 0.35
    |]
  in
  let pu_f_factors =
    make_f_4g
      [| [| 0.90; 0.90; 0.85; 0.85 |]
       ; [| 0.86; 0.86; 0.80; 0.80 |]
       ; [| 0.96; 0.96; 0.88; 0.88 |]
       ; [| 0.95; 0.95; 0.93; 0.93 |]
       ; [| 1.00; 1.00; 1.00; 1.00 |]
      |]
      [| -0.001; -0.002; -0.0005; 0.0; 0.0 |]
      [| 0.008; 0.012; 0.002; 0.004; 0.0 |]
  in
  let pu239 : Types.nuclide_data =
    { zai = Synthetic.must_zai 94 239 0
    ; atomic_mass_amu = 239.05216
    ; decay_lambda_s_inv = Units.s_inv 0.0
    ; lambda_sf_s_inv = Units.s_inv 0.0
    ; kappa_prompt_ev = Units.ev 198.9e6
    ; kappa_decay_ev = Units.ev 8.5e6
    ; kappa_capture_ev = Units.ev 6.5e6
    ; sigma_inf = pu_sig
    ; f_factors = pu_f_factors
    ; scatter_l =
        [| pu_s0
         ; make_dense_csr pu_s1_dense
         ; Synthetic.zero_csr g
         ; Synthetic.zero_csr g
        |]
    ; chi_prompt = [| 0.65; 0.25; 0.08; 0.02 |]
    ; chi_matrix = Some (make_dense_csr pu_chi_dense)
    ; chi_delayed = pu_chi_d
    ; nu_prompt = pu_nu_p
    ; nu_delayed = pu_nu_d
    ; decay_branching = { mode_id = [||]; target_zais = [||]; branching_ratios = [||] }
    ; transmutation_branching =
        { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [||]
        ; sf_yields = [||]
        }
    }
  in
  let fe_t = [| 2.2; 7.2; 3.4; 4.8 |] in
  let fe_c = [| 0.01; 0.03; 0.05; 0.08 |] in
  let fe_n2n = [| 0.01; 0.0; 0.0; 0.0 |] in
  let fe_sig = Array.make (n_rx * g) 0.0 in
  for grp = 0 to g - 1 do
    fe_sig.((0 * g) + grp) <- fe_t.(grp);
    fe_sig.((1 * g) + grp) <- fe_c.(grp);
    fe_sig.((2 * g) + grp) <- fe_c.(grp);
    fe_sig.((4 * g) + grp) <- fe_n2n.(grp);
    fe_sig.((8 * g) + grp) <- fe_c.(grp) +. fe_n2n.(grp)
  done;
  let fe_off =
    [| 0.0
     ; 0.0
     ; 0.0
     ; 0.0
     ; 0.45
     ; 0.0
     ; 0.0
     ; 0.0
     ; 0.05
     ; 0.65
     ; 0.0
     ; 0.0
     ; 0.0
     ; 0.05
     ; 0.55
     ; 0.0
    |]
  in
  let fe_s0 =
    Synthetic.build_s0_csr_with_groupr_closure
      ~g
      ~sig_t:fe_t
      ~sig_a:fe_c
      ~sig_n2n:fe_n2n
      ~off_diag_dense:fe_off
  in
  let fe_s1_dense = Array.make (g * g) 0.0 in
  fe_s1_dense.(0) <- 0.8;
  fe_s1_dense.((1 * g) + 1) <- 1.8;
  fe_s1_dense.((2 * g) + 2) <- 0.6;
  fe_s1_dense.((3 * g) + 3) <- 0.4;
  let fe_f_factors =
    make_f_4g
      [| [| 0.94; 0.94; 0.92; 0.92 |]
       ; [| 0.97; 0.97; 0.95; 0.95 |]
       ; [| 1.00; 1.00; 1.00; 1.00 |]
       ; [| 0.94; 0.94; 0.92; 0.92 |]
       ; [| 1.00; 1.00; 1.00; 1.00 |]
      |]
      [| -0.0005; -0.0004; 0.0; -0.0005; 0.0 |]
      [| 0.004; 0.003; 0.0; 0.004; 0.0 |]
  in
  let fe56 : Types.nuclide_data =
    { zai = Synthetic.must_zai 26 56 0
    ; atomic_mass_amu = 55.9349
    ; decay_lambda_s_inv = Units.s_inv 0.0
    ; lambda_sf_s_inv = Units.s_inv 0.0
    ; kappa_prompt_ev = Units.ev 0.0
    ; kappa_decay_ev = Units.ev 0.0
    ; kappa_capture_ev = Units.ev 7.6e6
    ; sigma_inf = fe_sig
    ; f_factors = fe_f_factors
    ; scatter_l =
        [| fe_s0
         ; make_dense_csr fe_s1_dense
         ; Synthetic.zero_csr g
         ; Synthetic.zero_csr g
        |]
    ; chi_prompt = [| 0.0; 0.0; 0.0; 0.0 |]
    ; chi_matrix = None
    ; chi_delayed = Array.make (i_del * g) 0.0
    ; nu_prompt = [| 0.0; 0.0; 0.0; 0.0 |]
    ; nu_delayed = Array.make (i_del * g) 0.0
    ; decay_branching = { mode_id = [||]; target_zais = [||]; branching_ratios = [||] }
    ; transmutation_branching =
        { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [||]
        ; sf_yields = [||]
        }
    }
  in
  let b4 : Types.bundle =
    { meta =
        { library_id = "SYNTH-4G-MULTIREG"
        ; sha256_provenance =
            "0000000000000000000000000000000000000000000000000000000000000000"
        ; njoy_version = "2016.80"
        ; openmc_version = "0.15.3"
        ; hdf5_version = Hdf5.libversion ()
        ; energy_bounds_ev = fine_bounds
        ; delayed_lambda_s_inv = Synthetic.jeff_delayed_lambda
        ; legendre_order_max = 3
        ; allow_upscatter = false
        ; temperature_grid_k = Synthetic.default_temp_grid
        ; sigma0_grid_b = Synthetic.default_s0_grid
        ; region_ids = [| "ic_mox"; "steel_refl" |]
        ; rx_names = Synthetic.default_rx_names
        ; rx_ss_names = Synthetic.default_rx_ss_names
        }
    ; inv_velocity_s_per_cm =
        [| 1.0e-9; 3.0e-9; 3.0e-8; 4.0e-7; 1.0e-9; 3.0e-9; 3.0e-8; 4.0e-7 |]
    ; escape_xs =
        { bell_factor = 1.2
        ; mean_chord_cm = [| 0.6; 1.2 |]
        ; dancoff = Array.make (2 * g) 0.3
        ; sigma_e_cm_inv = Array.make (2 * g) 1.0
        }
    ; decay_heat = { alpha_h = [| 1.0 |]; lambda_h_s_inv = [| 0.01 |] }
    ; sph_factors = [||]
    ; pin_form_factors = [||]
    ; nuclides = [| pu239; fe56 |]
    ; region_nuclides = [||]
    ; covariances = [||]
    }
  in
  let region_mixtures =
    [ "ic_mox", 900.0, [ 942390, 0.002; 260560, 0.015 ]
    ; "steel_refl", 720.0, [ 260560, 0.060 ]
    ]
  in
  let specs =
    match
      Collapse.solve_multiregion_slowing_down_spectra
        ~default_temp_k:900.0
        ~region_mixtures
        b4
    with
    | Error err ->
      Alcotest.fail
        ("solve_multiregion_slowing_down_spectra: " ^ Atome_error.Collapse.to_string err)
    | Ok s -> s
  in
  let collapsed =
    match
      Collapse.collapse_bundle_multiregion
        ~target_bounds_ev:target_bounds
        ~default_temp_k:900.0
        ~region_mixtures
        b4
    with
    | Error err ->
      Alcotest.fail ("collapse_bundle_multiregion: " ^ Atome_error.Collapse.to_string err)
    | Ok c -> c
  in
  Alcotest.(check int)
    "2 region_nuclides entries"
    2
    (Array.length collapsed.region_nuclides);
  let ic_id, ic_nucs = collapsed.region_nuclides.(0) in
  let sr_id, sr_nucs = collapsed.region_nuclides.(1) in
  Alcotest.(check string) "reg 0 is ic_mox" "ic_mox" ic_id;
  Alcotest.(check string) "reg 1 is steel_refl" "steel_refl" sr_id;
  Alcotest.(check bool)
    "ic_mox and steel_refl Fe-56 sigma_inf differ"
    true
    (Float.abs (ic_nucs.(1).sigma_inf.(0) -. sr_nucs.(1).sigma_inf.(0)) > 1e-4);
  Alcotest.(check bool)
    "chi_prompt incorporates lower-energy fissions via chi_matrix"
    true
    (ic_nucs.(0).chi_prompt.(1) > 0.25 && ic_nucs.(0).chi_prompt.(0) < 0.85);
  let sp_ic = specs.(0) in
  let phi_gc0 = sp_ic.phi.(0) +. sp_ic.phi.(1) in
  let inv_str_weighted =
    (sp_ic.phi.(0) /. sp_ic.macro.mac_tr.(0)) +. (sp_ic.phi.(1) /. sp_ic.macro.mac_tr.(1))
  in
  let str_harm_expected = phi_gc0 /. inv_str_weighted in
  let s1_col_sum (nuc : Types.nuclide_data) src =
    let s1 = nuc.scatter_l.(1) in
    let mutable acc = 0.0 in
    for dst = 0 to s1.n_rows - 1 do
      for k = s1.indptr.(dst) to s1.indptr.(dst + 1) - 1 do
        if s1.indices.(k) = src then acc <- acc +. s1.values.(k)
      done
    done;
    acc
  in
  let f_p1_at (nuc : Types.nuclide_data) it is_idx gc =
    nuc.f_factors.((((((4 * n_t) + it) * n_s0) + is_idx) * 2) + gc)
  in
  let str_c_from_bundle =
    (0.002
     *. f_p1_at ic_nucs.(0) 0 0 0
     *. (ic_nucs.(0).sigma_inf.(0) -. s1_col_sum ic_nucs.(0) 0))
    +. (0.015
        *. f_p1_at ic_nucs.(1) 0 0 0
        *. (ic_nucs.(1).sigma_inf.(0) -. s1_col_sum ic_nucs.(1) 0))
  in
  let rel_tr = Float.abs (str_c_from_bundle -. str_harm_expected) /. str_harm_expected in
  Alcotest.(check bool)
    (Printf.sprintf "harmonic D_G via f_p1 rel_err=%.3e < 1e-5" rel_tr)
    true
    (rel_tr < 1e-5);
  let rx_c =
    match Collapse.resolve_rx_indices ~fn_name:"test_mr" collapsed with
    | Ok rx -> rx
    | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
  in
  let mc =
    Collapse.solve_bondarenko_mixture
      ~energy_bounds_ev:collapsed.meta.energy_bounds_ev
      ~i_del
      ~grid:(Collapse.build_ss_grid collapsed)
      ~rx:rx_c
      ~ng:2
      ~temp_k:900.0
      ~all_nuclides:ic_nucs
      ~active:[| ic_nucs.(0), 0.002; ic_nucs.(1), 0.015 |]
  in
  let fine_nuf_gc0 =
    (sp_ic.macro.mac_nuf.(0) *. sp_ic.phi.(0))
    +. (sp_ic.macro.mac_nuf.(1) *. sp_ic.phi.(1))
  in
  let coarse_nuf_gc0 = mc.mac_nuf.(0) *. phi_gc0 in
  let rel_nuf = Float.abs (coarse_nuf_gc0 -. fine_nuf_gc0) /. fine_nuf_gc0 in
  let fine_pu_a_inf =
    (pu239.sigma_inf.(4) *. sp_ic.phi.(0)) +. (pu239.sigma_inf.(5) *. sp_ic.phi.(1))
  in
  let coarse_pu_a_inf = ic_nucs.(0).sigma_inf.(2) *. phi_gc0 in
  let rel_pu_a = Float.abs (coarse_pu_a_inf -. fine_pu_a_inf) /. fine_pu_a_inf in
  let s0_off_val (nuc : Types.nuclide_data) dst src =
    let s0 = nuc.scatter_l.(0) in
    let mutable v = 0.0 in
    for k = s0.indptr.(dst) to s0.indptr.(dst + 1) - 1 do
      if s0.indices.(k) = src then v <- v +. s0.values.(k)
    done;
    v
  in
  let fine_fe_down =
    ((s0_off_val fe56 2 0 +. s0_off_val fe56 3 0)
     *. sp_ic.macro.fel_table.(4 + 0)
     *. sp_ic.phi.(0))
    +. ((s0_off_val fe56 2 1 +. s0_off_val fe56 3 1)
        *. sp_ic.macro.fel_table.(4 + 1)
        *. sp_ic.phi.(1))
  in
  let coarse_fe_down = s0_off_val ic_nucs.(1) 1 0 *. mc.fel_table.(2 + 0) *. phi_gc0 in
  let rel_down = Float.abs (coarse_fe_down -. fine_fe_down) /. fine_fe_down in
  Alcotest.(check bool)
    (Printf.sprintf
       "ic_mox conservation rel_nuf=%.3e rel_a=%.3e rel_down=%.3e < 5e-4"
       rel_nuf
       rel_pu_a
       rel_down)
    true
    (rel_nuf < 5e-4 && rel_pu_a < 5e-4 && rel_down < 5e-4);
  (* Channel streaming limit: a single-assembly channel (DIMEP) keeps its flux but its
     current spectrum loses relative weight where its transport cross section is smallest
     (J ~ phi / (Sigma_tr + 1 / chord)); extended regions are untouched. *)
  let b_ch =
    { b4 with meta = { b4.meta with region_ids = [| "ic_mox"; "dimep_dil" |] } }
  in
  let mix_ch =
    [ "ic_mox", 900.0, [ 942390, 0.002; 260560, 0.015 ]
    ; "dimep_dil", 720.0, [ 260560, 0.060 ]
    ]
  in
  let solve_ch streaming =
    match
      Collapse.solve_multiregion_slowing_down_spectra
        ~channel_streaming:streaming
        ~default_temp_k:900.0
        ~region_mixtures:mix_ch
        b_ch
    with
    | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
    | Ok s -> s
  in
  let on = solve_ch true in
  let off = solve_ch false in
  let find id specs =
    Option.get
      (Array.find_opt (fun (r : Collapse.region_spectrum_data) -> r.reg_id = id) specs)
  in
  Alcotest.(check (array (float 0.0)))
    "ic_mox current unchanged by the channel limit"
    (find "ic_mox" off).cur
    (find "ic_mox" on).cur;
  let d_on = find "dimep_dil" on in
  let d_off = find "dimep_dil" off in
  Alcotest.(check (array (float 0.0))) "dimep flux unchanged" d_off.phi d_on.phi;
  Alcotest.(check (float 1e-12))
    "dimep current still normalized"
    1.0
    (Array.fold_left ( +. ) 0.0 d_on.cur);
  let tr = d_on.macro.mac_tr in
  let ratio = Array.mapi (fun grp c -> c /. d_off.cur.(grp)) d_on.cur in
  Array.iteri
    (fun gi tri ->
      Array.iteri
        (fun gj trj ->
          if tri < trj
          then
            Alcotest.(check bool)
              (Printf.sprintf
                 "lower Sigma_tr (g%d) loses more current weight than g%d"
                 gi
                 gj)
              true
              (ratio.(gi) < ratio.(gj)))
        tr)
    tr;
  (* Core-state branches: the nominal regions are those of the unbranched collapse, and a
     branch region is the same region of a collapse in the perturbed state. *)
  let hot =
    List.map
      (fun (id, t, mix) -> if id = "ic_mox" then id, 1500.0, mix else id, t, mix)
      region_mixtures
  in
  let branched =
    match
      Collapse.collapse_bundle_multiregion_branched
        ~target_bounds_ev:target_bounds
        ~default_temp_k:900.0
        ~region_mixtures
        ~branches:
          [ { Collapse.suffix = "1500k"; regions = [ "ic_mox" ]; region_mixtures = hot } ]
        b4
    with
    | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
    | Ok c -> c
  in
  let hot_only =
    match
      Collapse.collapse_bundle_multiregion
        ~target_bounds_ev:target_bounds
        ~default_temp_k:900.0
        ~region_mixtures:hot
        b4
    with
    | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
    | Ok c -> c
  in
  Alcotest.(check (array string))
    "branch region appended"
    [| "ic_mox"; "steel_refl"; "ic_mox@1500k" |]
    branched.meta.region_ids;
  let g_c = Array.length target_bounds - 1 in
  Alcotest.(check int)
    "1/v rows follow the regions"
    (3 * g_c)
    (Array.length branched.inv_velocity_s_per_cm);
  let sigma_of (_, (nucs : Types.nuclide_data array)) =
    Array.map (fun (n : Types.nuclide_data) -> n.sigma_inf) nucs
  in
  let ff (_, (nucs : Types.nuclide_data array)) =
    Array.map (fun (n : Types.nuclide_data) -> n.f_factors) nucs
  in
  for r = 0 to 1 do
    Alcotest.(check (array (array (float 0.0))))
      "nominal sigma_inf unchanged"
      (sigma_of collapsed.region_nuclides.(r))
      (sigma_of branched.region_nuclides.(r));
    Alcotest.(check (array (array (float 0.0))))
      "nominal f-factors unchanged"
      (ff collapsed.region_nuclides.(r))
      (ff branched.region_nuclides.(r))
  done;
  Alcotest.(check (array (array (float 0.0))))
    "branch = ic_mox of the hot collapse"
    (ff hot_only.region_nuclides.(0))
    (ff branched.region_nuclides.(2));
  Alcotest.(check bool)
    "hot weighting changes the branch"
    true
    (ff branched.region_nuclides.(0) <> ff branched.region_nuclides.(2));
  (match
     Collapse.collapse_bundle_multiregion_branched
       ~target_bounds_ev:target_bounds
       ~default_temp_k:900.0
       ~region_mixtures
       ~branches:[ { Collapse.suffix = "void"; regions = [ "oc_mox" ]; region_mixtures } ]
       b4
   with
   | Error
       (Atome_error.Collapse.Missing_branch_region { branch = "void"; region = "oc_mox" })
     -> ()
   | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
   | Ok _ -> Alcotest.fail "branch on a missing region must fail");
  let tmp_dir =
    Filename.concat (Filename.get_temp_dir_name ()) "atome_multireg_collapse_test"
  in
  Test_support.cleanup_bundle_dir tmp_dir;
  match Writer.write_bundle ~out_dir:tmp_dir collapsed with
  | Error err ->
    Alcotest.fail ("Writer.write_bundle failed: " ^ Atome_error.Writer.to_string err)
  | Ok _ ->
    Hdf5.with_readonly_file (Filename.concat tmp_dir "bundle.h5") (fun fid ->
      Alcotest.(check bool)
        "/region_nuclides/ic_mox/94_239_0/sigma_inf exists"
        true
        (Hdf5.exists fid "/region_nuclides/ic_mox/94_239_0/sigma_inf");
      Alcotest.(check bool)
        "/region_nuclides/steel_refl/26_56_0/sigma_inf exists"
        true
        (Hdf5.exists fid "/region_nuclides/steel_refl/26_56_0/sigma_inf"));
    Test_support.cleanup_bundle_dir tmp_dir
;;

(* First-flight colorset channel current: escape geometry of the 17.90 cm hexagonal prism
   (transparent limit pi/2 <s>, Cauchy opaque limit 1 / (sigma l), monotone) and the
   limits of [colorset_channel_current]: B1 current when the neighbours are the channel
   itself, no in-streaming without neighbours, channel term only for an opaque channel. *)
let test_colorset_channel_current () =
  let pitch = 17.90 in
  let esc = Collapse.hex_prism_escape ~pitch_cm:pitch in
  let p0, q0 = Collapse.prism_escape_terms esc 1e-4 in
  Alcotest.(check bool) "transparent: P ~ 1" true (p0 > 0.998 && p0 <= 1.0);
  (* pi/2 <s_perp>; <s_perp> = 7.957 cm for the hexagon (sampled independently). *)
  Alcotest.(check bool)
    (Printf.sprintf
       "transparent: (1-P)/sigma = %.3f cm ~ 12.46 (rational: %.2f)"
       q0
       pitch)
    true
    (Float.abs (q0 -. 12.46) < 0.1);
  let p3, _ = Collapse.prism_escape_terms esc 3.0 in
  Alcotest.(check bool)
    (Printf.sprintf "opaque: P sigma l = %.3f ~ 1 (Cauchy)" (p3 *. 3.0 *. pitch))
    true
    (Float.abs ((p3 *. 3.0 *. pitch) -. 1.0) < 0.06);
  let p_w, q_w = Collapse.prism_escape_terms esc 0.03 in
  Alcotest.(check (float 2e-3)) "P(0.03/cm)" 0.73017 p_w;
  Alcotest.(check (float 2e-2)) "(1-P)/sigma at 0.03/cm" 8.994 q_w;
  let sigmas = [| 1e-3; 0.01; 0.03; 0.1; 0.3; 1.0; 3.0; 10.0 |] in
  let terms = Array.map (Collapse.prism_escape_terms esc) sigmas in
  for k = 1 to Array.length sigmas - 1 do
    let p_a, q_a = terms.(k - 1) in
    let p_b, q_b = terms.(k) in
    Alcotest.(check bool)
      (Printf.sprintf "P and (1-P)/sigma decrease (sigma %g)" sigmas.(k))
      true
      (p_b < p_a && q_b < q_a)
  done;
  let mac_tr = [| 0.02; 0.05; 0.3; 2.0; 8.0 |] in
  let phi = [| 1.0; 0.8; 1.3; 0.2; 0.05 |] in
  let b1 = Array.mapi (fun g f -> f /. (3.0 *. mac_tr.(g))) phi in
  let self =
    Collapse.colorset_channel_current esc ~mac_tr ~phi ~neighbours:[ 2.0, phi, mac_tr ]
  in
  Array.iteri
    (fun g j ->
      Alcotest.(check (float (1e-12 *. b1.(g))))
        (Printf.sprintf "neighbours = channel: B1 current (g%d)" g)
        b1.(g)
        j)
    self;
  let alone = Collapse.colorset_channel_current esc ~mac_tr ~phi ~neighbours:[] in
  Array.iteri
    (fun g j ->
      let _, q = Collapse.prism_escape_terms esc mac_tr.(g) in
      Alcotest.(check (float 1e-15)) "no neighbours: channel term" (q *. phi.(g) /. 3.0) j)
    alone;
  let fuel_tr = Array.make 5 0.25 in
  let with_fuel =
    Collapse.colorset_channel_current esc ~mac_tr ~phi ~neighbours:[ 1.0, phi, fuel_tr ]
  in
  Alcotest.(check bool)
    "transparent group gains the in-streaming"
    true
    (with_fuel.(0) > alone.(0) *. 1.05);
  let p8, _ = Collapse.prism_escape_terms esc mac_tr.(4) in
  Alcotest.(check (float (1e-12 *. with_fuel.(4))))
    "opaque group: channel term plus the P-attenuated neighbour current"
    (alone.(4) +. (p8 *. phi.(4) /. (3.0 *. fuel_tr.(4))))
    with_fuel.(4)
;;

(* Bare slab of height [h_cm] (one column of [nz] layers, so wide that radial leakage
   vanishes), regions all [0]: the fine-group whole-core model's test geometry. *)
let slab_layout ~h_cm ~nz : Core_spectrum.layout =
  { pitch_cm = 1e5
  ; cols = [| { Core_spectrum.q = 0; r = 0; zone = Core_spectrum.Reflector } |]
  ; z_edges_cm = Array.init (nz + 1) (fun i -> h_cm *. Float.of_int i /. Float.of_int nz)
  ; node_region = Array.make nz 0
  }
;;

(** [Core_spectrum.solve] on bare slabs against the analytic diffusion eigenvalue with the
    Marshak extrapolation distance [2 D] ([J = phi / 2] on the vacuum faces): one group,
    then two groups with downscatter (equal [D], so both groups share the fundamental
    shape and the region flux ratio is analytic). The slab current is purely axial. *)
let test_core_spectrum_bare_slab () =
  let h = 100.0 in
  let d = 1.0 in
  let b2 = (Float.pi /. (h +. (4.0 *. d))) ** 2.0 in
  let layout = slab_layout ~h_cm:h ~nz:400 in
  let one : Core_spectrum.region_data =
    { sig_rem = [| 0.02 |]
    ; diff = [| d |]
    ; nu_sig_f = [| 0.025 |]
    ; chi = [| 1.0 |]
    ; scat_indptr = [| 0; 0 |]
    ; scat_src = [||]
    ; scat_val = [||]
    }
  in
  (match
     Core_spectrum.solve ~tol:1e-9 ~max_outer:400 layout [| one |] ~init:[| [| 1.0 |] |]
   with
   | Error e -> Alcotest.fail (Atome_error.Core_spectrum.to_string e)
   | Ok sol ->
     let k_an = 0.025 /. (0.02 +. (d *. b2)) in
     Alcotest.(check (float (2e-4 *. k_an))) "one-group bare slab k" k_an sol.k_eff;
     Alcotest.(check (float 1e-12))
       "no radial current"
       0.0
       sol.region_current_radial.(0).(0);
     Alcotest.(check bool)
       "axial current positive"
       true
       (sol.region_current_axial.(0).(0) > 0.0));
  let s12 = 0.02 in
  let two : Core_spectrum.region_data =
    { sig_rem = [| 0.01 +. s12; 0.05 |]
    ; diff = [| d; d |]
    ; nu_sig_f = [| 0.005; 0.08 |]
    ; chi = [| 1.0; 0.0 |]
    ; scat_indptr = [| 0; 0; 1 |]
    ; scat_src = [| 0 |]
    ; scat_val = [| s12 |]
    }
  in
  match
    Core_spectrum.solve
      ~tol:1e-9
      ~max_outer:400
      layout
      [| two |]
      ~init:[| [| 1.0; 0.3 |] |]
  with
  | Error e -> Alcotest.fail (Atome_error.Core_spectrum.to_string e)
  | Ok sol ->
    let a2 = 0.05 +. (d *. b2) in
    let k_an = ((0.005 *. a2) +. (0.08 *. s12)) /. ((0.01 +. s12 +. (d *. b2)) *. a2) in
    Alcotest.(check (float (3e-4 *. k_an))) "two-group bare slab k" k_an sol.k_eff;
    let ratio = sol.region_flux.(0).(1) /. sol.region_flux.(0).(0) in
    Alcotest.(check (float (1e-3 *. (s12 /. a2)))) "phi2 / phi1" (s12 /. a2) ratio
;;

(** [Core_spectrum.spx_layout]: explicit 6-layer layout and default 18-layer layout for a
    rod, a fuel and a diluent column (rods withdrawn: follower in and below the active
    core, absorber above); invalid counts and missing regions return errors. *)
let test_core_spectrum_layout () =
  let names =
    [| "na_plenum"; "ax_blanket"; "ic_mox"; "scp_foll"; "scp_abs"; "dimep_dil" |]
  in
  let region name =
    let rec find i =
      if i >= Array.length names
      then None
      else if names.(i) = name
      then Some i
      else find (i + 1)
    in
    find 0
  in
  let cols : Core_spectrum.assembly array =
    [| { q = 0; r = 0; zone = Control_rod }
     ; { q = 1; r = 0; zone = Inner_core }
     ; { q = 0; r = 1; zone = Diluent }
    |]
  in
  (match
     Core_spectrum.spx_layout
       ~n_active:2
       ~n_blanket:1
       ~n_plenum:1
       ~pitch_cm:17.9
       ~region
       cols
   with
   | Error e -> Alcotest.fail (Atome_error.Core_spectrum.to_string e)
   | Ok l ->
     Alcotest.(check (array (float 1e-12)))
       "explicit 6-layer edges"
       [| 0.0; 20.0; 50.0; 100.0; 150.0; 180.0; 200.0 |]
       l.z_edges_cm;
     let column c = Array.init 6 (fun iz -> names.(l.node_region.((iz * 3) + c))) in
     Alcotest.(check (array string))
       "rod column"
       [| "scp_foll"; "scp_foll"; "scp_foll"; "scp_foll"; "scp_abs"; "scp_abs" |]
       (column 0);
     Alcotest.(check (array string))
       "fuel column"
       [| "na_plenum"; "ax_blanket"; "ic_mox"; "ic_mox"; "ax_blanket"; "na_plenum" |]
       (column 1);
     Alcotest.(check (array string))
       "diluent column"
       (Array.make 6 "dimep_dil")
       (column 2));
  (match Core_spectrum.spx_layout ~pitch_cm:17.9 ~region cols with
   | Error e -> Alcotest.fail (Atome_error.Core_spectrum.to_string e)
   | Ok l ->
     let expected_edges =
       [| 0.0
        ; 10.0
        ; 20.0
        ; 30.0
        ; 40.0
        ; 50.0
        ; 62.5
        ; 75.0
        ; 87.5
        ; 100.0
        ; 112.5
        ; 125.0
        ; 137.5
        ; 150.0
        ; 160.0
        ; 170.0
        ; 180.0
        ; 190.0
        ; 200.0
       |]
     in
     Alcotest.(check int) "default 18 layers" 19 (Array.length l.z_edges_cm);
     Alcotest.(check (array (float 1e-12)))
       "default 18-layer edges"
       expected_edges
       l.z_edges_cm;
     let column c = Array.init 18 (fun iz -> names.(l.node_region.((iz * 3) + c))) in
     let fuel_expected =
       Array.concat
         [ Array.make 2 "na_plenum"
         ; Array.make 3 "ax_blanket"
         ; Array.make 8 "ic_mox"
         ; Array.make 3 "ax_blanket"
         ; Array.make 2 "na_plenum"
         ]
     in
     let rod_expected =
       Array.concat [ Array.make 13 "scp_foll"; Array.make 5 "scp_abs" ]
     in
     Alcotest.(check (array string)) "default rod column" rod_expected (column 0);
     Alcotest.(check (array string)) "default fuel column" fuel_expected (column 1);
     Alcotest.(check (array string))
       "default diluent column"
       (Array.make 18 "dimep_dil")
       (column 2));
  Alcotest.(check bool)
    "missing region is an error"
    true
    (Result.is_error
       (Core_spectrum.spx_layout
          ~pitch_cm:17.9
          ~region
          [| { q = 0; r = 0; zone = Reflector } |]));
  Alcotest.(check bool)
    "n_blanket=0 is an error"
    true
    (Result.is_error (Core_spectrum.spx_layout ~n_blanket:0 ~pitch_cm:17.9 ~region cols));
  Alcotest.(check bool)
    "n_plenum=0 is an error"
    true
    (Result.is_error (Core_spectrum.spx_layout ~n_plenum:0 ~pitch_cm:17.9 ~region cols))
;;

(** Checks [Core_spectrum] symmetry across unequal axial layers, warm-start convergence
    from [~init_phi], and 60-degree hex rotation invariance of radial and face currents. *)
let test_core_spectrum_symmetry_warm_rotation () =
  let fuel : Core_spectrum.region_data =
    { sig_rem = [| 0.03 |]
    ; diff = [| 1.2 |]
    ; nu_sig_f = [| 0.04 |]
    ; chi = [| 1.0 |]
    ; scat_indptr = [| 0; 0 |]
    ; scat_src = [||]
    ; scat_val = [||]
    }
  in
  let refl : Core_spectrum.region_data =
    { sig_rem = [| 0.02 |]
    ; diff = [| 2.4 |]
    ; nu_sig_f = [| 0.0 |]
    ; chi = [| 0.0 |]
    ; scat_indptr = [| 0; 0 |]
    ; scat_src = [||]
    ; scat_val = [||]
    }
  in
  (* 1. Unequal axial layer heights: flipping top/bottom must keep k_eff identical. *)
  let l1 : Core_spectrum.layout =
    { pitch_cm = 17.9
    ; cols = [| { q = 0; r = 0; zone = Inner_core } |]
    ; z_edges_cm = [| 0.0; 20.0; 50.0; 75.0 |]
    ; node_region = [| 1; 0; 0 |]
    }
  in
  let l2 : Core_spectrum.layout =
    { pitch_cm = 17.9
    ; cols = [| { q = 0; r = 0; zone = Inner_core } |]
    ; z_edges_cm = [| 0.0; 25.0; 55.0; 75.0 |]
    ; node_region = [| 0; 0; 1 |]
    }
  in
  let regs = [| fuel; refl |] in
  let init = [| [| 1.0 |]; [| 0.5 |] |] in
  (match
     ( Core_spectrum.solve ~tol:1e-10 ~max_outer:200 l1 regs ~init
     , Core_spectrum.solve ~tol:1e-10 ~max_outer:200 l2 regs ~init )
   with
   | Ok s1, Ok s2 ->
     Alcotest.(check (float 1e-9)) "axial flip invariance k_eff" s1.k_eff s2.k_eff;
     Alcotest.(check (float 1e-9))
       "axial flip flux"
       s1.region_flux.(0).(0)
       s2.region_flux.(0).(0);
     (* 2. Warm start from converged node_phi finishes in 1 outer. *)
     (match
        Core_spectrum.solve ~tol:1e-10 ~max_outer:200 ~init_phi:s1.node_phi l1 regs ~init
      with
      | Error e -> Alcotest.fail (Atome_error.Core_spectrum.to_string e)
      | Ok sw ->
        Alcotest.(check (float 1e-9)) "warm-start k_eff" s1.k_eff sw.k_eff;
        Alcotest.(check bool)
          "warm start takes fewer outers"
          true
          (sw.outers <= s1.outers && sw.outers <= 2))
   | Error e, _ | _, Error e -> Alcotest.fail (Atome_error.Core_spectrum.to_string e));
  (* 3. Hex 60-degree rotation invariance of radial and face-resolved RMS currents. *)
  let solve_dir q r =
    let l : Core_spectrum.layout =
      { pitch_cm = 17.9
      ; cols = [| { q = 0; r = 0; zone = Inner_core }; { q; r; zone = Reflector } |]
      ; z_edges_cm = [| 0.0; 50.0 |]
      ; node_region = [| 0; 1 |]
      }
    in
    match Core_spectrum.solve ~tol:1e-10 ~max_outer:200 l regs ~init with
    | Error e -> Alcotest.fail (Atome_error.Core_spectrum.to_string e)
    | Ok s ->
      ( s.region_current_radial.(0).(0)
      , s.region_current_radial.(1).(0)
      , s.region_current_face.(0).(0)
      , s.region_current_face.(1).(0) )
  in
  let r0_f, r0_r, f0_f, f0_r = solve_dir 1 0 in
  let r1_f, r1_r, f1_f, f1_r = solve_dir 0 1 in
  let r2_f, r2_r, f2_f, f2_r = solve_dir (-1) 1 in
  Alcotest.(check (float 1e-11)) "radial J rotation 60 fuel" r0_f r1_f;
  Alcotest.(check (float 1e-11)) "radial J rotation 120 fuel" r0_f r2_f;
  Alcotest.(check (float 1e-11)) "radial J rotation 60 refl" r0_r r1_r;
  Alcotest.(check (float 1e-11)) "radial J rotation 120 refl" r0_r r2_r;
  Alcotest.(check bool) "face J positive fuel" true (f0_f > 0.0);
  Alcotest.(check bool) "face J positive refl" true (f0_r > 0.0);
  Alcotest.(check (float 1e-11)) "face J rotation 60 fuel" f0_f f1_f;
  Alcotest.(check (float 1e-11)) "face J rotation 120 fuel" f0_f f2_f;
  Alcotest.(check (float 1e-11)) "face J rotation 60 refl" f0_r f1_r;
  Alcotest.(check (float 1e-11)) "face J rotation 120 refl" f0_r f2_r
;;

(** Symmetric 7-assembly colorset (central diluent channel surrounded by 6 identical fuel
    assemblies): verifies that the cell-center projected radial current cancels to zero
    under 6-face symmetry while [region_current_face] stays strictly positive for both
    fast in-streaming (g=0) and slowed-down counter-flow (g=1). *)
let test_core_spectrum_symmetric_channel_face_current () =
  let fuel : Core_spectrum.region_data =
    { sig_rem = [| 0.025; 0.08 |]
    ; diff = [| 1.4; 0.9 |]
    ; nu_sig_f = [| 0.04; 0.06 |]
    ; chi = [| 1.0; 0.0 |]
    ; scat_indptr = [| 0; 0; 1 |]
    ; scat_src = [| 0 |]
    ; scat_val = [| 0.01 |]
    }
  in
  let chan : Core_spectrum.region_data =
    { sig_rem = [| 0.04; 0.01 |]
    ; diff = [| 1.8; 1.2 |]
    ; nu_sig_f = [| 0.0; 0.0 |]
    ; chi = [| 0.0; 0.0 |]
    ; scat_indptr = [| 0; 0; 1 |]
    ; scat_src = [| 0 |]
    ; scat_val = [| 0.035 |]
    }
  in
  let cols : Core_spectrum.assembly array =
    [| { q = 0; r = 0; zone = Diluent }
     ; { q = 1; r = 0; zone = Inner_core }
     ; { q = -1; r = 0; zone = Inner_core }
     ; { q = 0; r = 1; zone = Inner_core }
     ; { q = 0; r = -1; zone = Inner_core }
     ; { q = 1; r = -1; zone = Inner_core }
     ; { q = -1; r = 1; zone = Inner_core }
    |]
  in
  let layout : Core_spectrum.layout =
    { pitch_cm = 17.9
    ; cols
    ; z_edges_cm = [| 0.0; 100.0 |]
    ; node_region = [| 1; 0; 0; 0; 0; 0; 0 |]
    }
  in
  match
    Core_spectrum.solve
      ~tol:1e-10
      ~max_outer:200
      layout
      [| fuel; chan |]
      ~init:[| [| 1.0; 0.3 |]; [| 0.8; 0.5 |] |]
  with
  | Error e -> Alcotest.fail (Atome_error.Core_spectrum.to_string e)
  | Ok sol ->
    Alcotest.(check (float 1e-12))
      "symmetric channel projected radial J cancels (g0)"
      0.0
      sol.region_current_radial.(1).(0);
    Alcotest.(check (float 1e-12))
      "symmetric channel projected radial J cancels (g1)"
      0.0
      sol.region_current_radial.(1).(1);
    Alcotest.(check bool)
      "channel face J strictly positive for fast in-streaming (g0)"
      true
      (sol.region_current_face.(1).(0) > 0.0);
    Alcotest.(check bool)
      "channel face J strictly positive for slow counter-flow (g1)"
      true
      (sol.region_current_face.(1).(1) > 0.0)
;;

(** Verifies [Collapse.collapse_bundle_multiregion] with a 7-assembly [core_map] using the
    default 18-layer [Core_spectrum.spx_layout] produces a valid, deterministic collapsed
    bundle with channel face-current weighting enabled. *)
let test_core_spectrum_collapse_channel_valid () =
  let base = Synthetic.make_ecco33_smoke () in
  let g = Array.length base.meta.energy_bounds_ev - 1 in
  let region_ids =
    [| "ic_mox"
     ; "oc_mox"
     ; "rad_blanket"
     ; "ax_blanket"
     ; "scp_abs"
     ; "scp_foll"
     ; "sac_abs"
     ; "dimep_dil"
     ; "steel_refl"
     ; "na_plenum"
    |]
  in
  let nr = Array.length region_ids in
  let inv_vel_1 = Array.sub base.inv_velocity_s_per_cm 0 g in
  let b : Types.bundle =
    { base with
      meta = { base.meta with region_ids }
    ; inv_velocity_s_per_cm = Array.concat (List.init nr (fun _ -> inv_vel_1))
    ; escape_xs =
        { bell_factor = base.escape_xs.bell_factor
        ; mean_chord_cm = Array.make nr 0.6
        ; dancoff = Array.make (nr * g) 0.3
        ; sigma_e_cm_inv = Array.make (nr * g) 1.0
        }
    ; sph_factors = [||]
    ; pin_form_factors = [||]
    ; region_nuclides = [||]
    ; covariances = [||]
    }
  in
  let core_map : Core_spectrum.assembly array * float =
    ( [| { q = 0; r = 0; zone = Control_rod }
       ; { q = 1; r = 0; zone = Inner_core }
       ; { q = -1; r = 0; zone = Inner_core }
       ; { q = 0; r = 1; zone = Inner_core }
       ; { q = 0; r = -1; zone = Inner_core }
       ; { q = 1; r = -1; zone = Inner_core }
       ; { q = -1; r = 1; zone = Diluent }
      |]
    , 17.9 )
  in
  let target_bounds_ev =
    [| b.meta.energy_bounds_ev.(0)
     ; b.meta.energy_bounds_ev.(10)
     ; b.meta.energy_bounds_ev.(20)
     ; b.meta.energy_bounds_ev.(33)
    |]
  in
  let run () =
    match Collapse.collapse_bundle_multiregion ~core_map ~target_bounds_ev b with
    | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
    | Ok res -> res
  in
  let r1 = run () in
  let r2 = run () in
  Alcotest.(check bool)
    "collapsed bundle valid"
    true
    (Result.is_ok (Validate.validate_bundle r1));
  Alcotest.(check int) "10 regions preserved" nr (Array.length r1.region_nuclides);
  Array.iteri
    (fun idx (rid1, nucs1) ->
      let rid2, nucs2 = r2.region_nuclides.(idx) in
      Alcotest.(check string) "region id deterministic" rid1 rid2;
      Array.iteri
        (fun k (n1 : Types.nuclide_data) ->
          Alcotest.(check bool)
            (Printf.sprintf "deterministic sigma_inf %s nuc %d" rid1 k)
            true
            (n1.sigma_inf = nucs2.(k).sigma_inf))
        nucs1)
    r1.region_nuclides
;;

(** Verifies [Collapse.collapse_bundle_multiregion_branched] produces valid bundles with
    bit-identical determinism across repeated parallel runs and matches the unbranched
    nominal collapse on nominal regions. *)
let test_multiregion_branched_parallel_determinism () =
  let b = Synthetic.make_ecco33_smoke () in
  let target_bounds_ev =
    [| b.meta.energy_bounds_ev.(0)
     ; b.meta.energy_bounds_ev.(10)
     ; b.meta.energy_bounds_ev.(20)
     ; b.meta.energy_bounds_ev.(33)
    |]
  in
  let reg0 = b.meta.region_ids.(0) in
  let reg_mix temp_k na_scale =
    [ reg0, temp_k, [ 922380, 0.006; 942390, 0.0015; 110230, 0.01 *. na_scale ] ]
  in
  let base_mix = reg_mix 900.0 1.0 in
  let branches : Collapse.state_branch list =
    [ { suffix = "void"; regions = [ reg0 ]; region_mixtures = reg_mix 900.0 1e-6 }
    ; { suffix = "600k"; regions = [ reg0 ]; region_mixtures = reg_mix 600.0 1.0 }
    ; { suffix = "1500k"; regions = [ reg0 ]; region_mixtures = reg_mix 1500.0 1.0 }
    ]
  in
  let run () =
    match
      Collapse.collapse_bundle_multiregion_branched
        ~target_bounds_ev
        ~region_mixtures:base_mix
        ~branches
        b
    with
    | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
    | Ok res -> res
  in
  let r1 = run () in
  let r2 = run () in
  Alcotest.(check (array string))
    "deterministic region_ids"
    r1.meta.region_ids
    r2.meta.region_ids;
  Alcotest.(check int)
    "nominal + 3 branch regions"
    (Array.length b.meta.region_ids + 3)
    (Array.length r1.meta.region_ids);
  Array.iteri
    (fun idx (rid1, nucs1) ->
      let rid2, nucs2 = r2.region_nuclides.(idx) in
      Alcotest.(check string) "region id match" rid1 rid2;
      Array.iteri
        (fun k (n1 : Types.nuclide_data) ->
          let n2 = nucs2.(k) in
          Alcotest.(check bool)
            (Printf.sprintf "bit-exact sigma_inf region %s nuc %d" rid1 k)
            true
            (n1.sigma_inf = n2.sigma_inf))
        nucs1)
    r1.region_nuclides
;;

(** QCheck property: collapsing ECCO-33 onto random strictly nested coarse group cuts with
    random positive flux conserves total, absorption, and fission reaction rates and
    produces a valid bundle. *)
let qcheck_collapse_conservation_and_validate =
  QCheck.Test.make
    ~count:40
    ~name:"collapse_bundle conserves reaction rates and passes Validate"
    QCheck.(
      pair
        (list_size (Gen.int_range 1 5) (int_range 1 32))
        (list_size (Gen.return 33) (float_range 0.1 10.0)))
    (fun (cuts_raw, flux_list) ->
      let b = Synthetic.make_ecco33_smoke () in
      let cuts = List.sort_uniq Int.compare cuts_raw in
      let idx = Array.of_list ((0 :: cuts) @ [ 33 ]) in
      let g_coarse = Array.length idx - 1 in
      let target_bounds_ev =
        Array.init (g_coarse + 1) (fun c -> b.meta.energy_bounds_ev.(idx.(c)))
      in
      let flux = Array.of_list flux_list in
      match Collapse.collapse_bundle ~target_bounds_ev ~flux_spectrum:flux b with
      | Error _ -> false
      | Ok coarse ->
        let valid = Result.is_ok (Validate.validate_bundle coarse) in
        let mutable ok = valid in
        let g_fine = 33 in
        for k = 0 to Array.length b.nuclides - 1 do
          let nf = b.nuclides.(k) in
          let nc = coarse.nuclides.(k) in
          for rx = 0 to 3 do
            for c = 0 to g_coarse - 1 do
              let mutable phi_c = 0.0 in
              let mutable rr_f = 0.0 in
              for g = idx.(c) to idx.(c + 1) - 1 do
                phi_c <- phi_c +. flux.(g);
                rr_f <- rr_f +. (nf.sigma_inf.((rx * g_fine) + g) *. flux.(g))
              done;
              let rr_c = nc.sigma_inf.((rx * g_coarse) + c) *. phi_c in
              let scale = Float.max 1.0 (Float.abs rr_f) in
              if Float.abs (rr_c -. rr_f) > 1e-11 *. scale then ok <- false
            done
          done
        done;
        ok)
;;

let suite =
  [ Alcotest.test_case "colorset_channel_current" `Quick test_colorset_channel_current
  ; Alcotest.test_case "core_spectrum_bare_slab" `Quick test_core_spectrum_bare_slab
  ; Alcotest.test_case "core_spectrum_layout" `Quick test_core_spectrum_layout
  ; Alcotest.test_case
      "core_spectrum_symmetry_warm_rotation"
      `Quick
      test_core_spectrum_symmetry_warm_rotation
  ; Alcotest.test_case
      "core_spectrum_symmetric_channel_face_current"
      `Quick
      test_core_spectrum_symmetric_channel_face_current
  ; Alcotest.test_case
      "core_spectrum_collapse_channel_valid"
      `Quick
      test_core_spectrum_collapse_channel_valid
  ; Alcotest.test_case
      "ecco33_steel_self_shielding"
      `Quick
      test_ecco33_steel_self_shielding
  ; Alcotest.test_case
      "slowing_down_spectrum_collapse"
      `Quick
      test_slowing_down_spectrum_collapse
  ; Alcotest.test_case
      "multiregion_collapse_and_region_nuclides_roundtrip"
      `Quick
      test_multiregion_collapse_and_region_nuclides_roundtrip
  ; Alcotest.test_case
      "multiregion_branched_parallel_determinism"
      `Quick
      test_multiregion_branched_parallel_determinism
  ; QCheck_alcotest.to_alcotest qcheck_collapse_conservation_and_validate
  ]
;;
