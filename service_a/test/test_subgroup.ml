(* SPDX-License-Identifier: MIT *)

open Atome_bundle

(* - internal helpers section - *)

let check_close msg eps a b =
  if Float.abs (a -. b) > eps
  then Alcotest.failf "%s: got %.12g, expected %.12g (tol %.3g)" msg a b eps
;;

let jeff33_s0_grid = [| 1.0e10; 1.0e4; 1.0e3; 3.0e2; 1.0e2; 3.0e1; 1.0e1; 1.0 |]

let synthetic_ft_of_bands (bands : Subgroup.band array) s0 =
  let mutable s_inf = 0.0 in
  let mutable inv_sum = 0.0 in
  for i = 0 to Array.length bands - 1 do
    s_inf <- s_inf +. (bands.(i).prob *. bands.(i).sig_t);
    inv_sum <- inv_sum +. (bands.(i).prob /. (bands.(i).sig_t +. s0))
  done;
  ((1.0 /. inv_sum) -. s0) /. s_inf, s_inf
;;

(* - tests section - *)

let test_pchip_monotone_and_exact_linear () =
  let xs = Array.map Float.log [| 1.0; 10.0; 30.0; 100.0; 300.0; 1000.0; 10000.0 |] in
  let ys_lin = Array.map (fun x -> (0.05 *. x) +. 0.2) xs in
  let sl_lin = Subgroup.pchip_slopes ~xs ~ys:ys_lin in
  for i = 0 to Array.length xs - 2 do
    let xm = 0.5 *. (xs.(i) +. xs.(i + 1)) in
    check_close
      "pchip linear"
      1e-12
      (Subgroup.eval_pchip ~xs ~ys:ys_lin ~slopes:sl_lin xm)
      ((0.05 *. xm) +. 0.2)
  done;
  (* Step-like monotone Bondarenko curve must never overshoot endpoints. *)
  let ys = [| 0.15; 0.32; 0.55; 0.78; 0.90; 0.96; 0.995 |] in
  let sl = Subgroup.pchip_slopes ~xs ~ys in
  let mutable prev = ys.(0) in
  for i = 0 to Array.length xs - 2 do
    for s = 1 to 10 do
      let x = xs.(i) +. ((xs.(i + 1) -. xs.(i)) *. Float.of_int s /. 10.0) in
      let v = Subgroup.eval_pchip ~xs ~ys ~slopes:sl x in
      if v < prev -. 1e-12
      then Alcotest.failf "pchip monotonicity violated at x=%.3g: %.6g < %.6g" x v prev;
      prev <- v
    done
  done;
  check_close
    "pchip low clamp"
    1e-15
    (Subgroup.eval_pchip ~xs ~ys ~slopes:sl (xs.(0) -. 5.0))
    ys.(0);
  check_close
    "pchip high clamp"
    1e-15
    (Subgroup.eval_pchip ~xs ~ys ~slopes:sl (xs.(6) +. 5.0))
    ys.(6)
;;

let test_exact_2band_and_3band_recovery () =
  let b2_true : Subgroup.band array =
    [| { prob = 0.85; sig_t = 12.0 }; { prob = 0.15; sig_t = 420.0 } |]
  in
  let ft2_vals, s2_inf =
    let s0s = jeff33_s0_grid in
    let pair = Array.map (fun s0 -> synthetic_ft_of_bands b2_true s0) s0s in
    Array.map fst pair, snd pair.(0)
  in
  let b2_fit, st2 =
    Subgroup.fit_probability_table
      ~n_bands:2
      ~sig_t_inf:s2_inf
      ~s0_grid:jeff33_s0_grid
      ~ft_vals:ft2_vals
  in
  Alcotest.(check bool) "2-band no fallback" false st2.fell_back;
  Alcotest.(check int) "2-band count" 2 st2.used_bands;
  Alcotest.(check bool) "2-band exact error < 1e-10" true (st2.max_abs_err < 1e-10);
  Array.iter
    (fun (b : Subgroup.band) ->
      Alcotest.(check bool) "2-band prob > 0" true (b.prob > 0.0);
      Alcotest.(check bool) "2-band sig_t > 0" true (b.sig_t > 0.0))
    b2_fit;
  let b3_true : Subgroup.band array =
    [| { prob = 0.72; sig_t = 10.5 }
     ; { prob = 0.22; sig_t = 85.0 }
     ; { prob = 0.06; sig_t = 1200.0 }
    |]
  in
  let ft3_vals, s3_inf =
    let pair = Array.map (fun s0 -> synthetic_ft_of_bands b3_true s0) jeff33_s0_grid in
    Array.map fst pair, snd pair.(0)
  in
  let b3_fit, st3 =
    Subgroup.fit_probability_table
      ~n_bands:3
      ~sig_t_inf:s3_inf
      ~s0_grid:jeff33_s0_grid
      ~ft_vals:ft3_vals
  in
  Alcotest.(check bool) "3-band no fallback" false st3.fell_back;
  Alcotest.(check int) "3-band count" 3 st3.used_bands;
  Alcotest.(check bool) "3-band exact error < 1e-9" true (st3.max_abs_err < 1e-9);
  Array.iter
    (fun (b : Subgroup.band) ->
      Alcotest.(check bool) "3-band prob > 0" true (b.prob > 0.0);
      Alcotest.(check bool) "3-band sig_t > 0" true (b.sig_t > 0.0))
    b3_fit
;;

let test_mutual_shielding_reduction_and_jensen () =
  (* Case A: single resonant nuclide must match Bondarenko identically. *)
  let n_u = 0.008
  and n_na = 0.01 in
  let st_u = 50.0
  and st_na = 4.0 in
  let s0_u = n_na *. st_na /. n_u in
  let ft_u_fn s0 = s0 /. (s0 +. 20.0) in
  let fc_u_fn s0 = s0 /. (s0 +. 40.0) in
  let tables_single : Subgroup.band array array =
    [| [| { prob = 0.8; sig_t = 15.0 }; { prob = 0.2; sig_t = 190.0 } |]
     ; [| { prob = 1.0; sig_t = st_na } |]
    |]
  in
  let eff_single =
    Subgroup.eval_mutual_shielding
      ~densities:[| n_u; n_na |]
      ~sig_t_inf:[| st_u; st_na |]
      ~ft_bond:[| ft_u_fn s0_u; 1.0 |]
      ~tables:tables_single
      ~eval_f:(fun k rx s0 ->
        if k = 0
        then (
          match rx with
          | Subgroup.Capture -> fc_u_fn s0
          | _ -> ft_u_fn s0)
        else 1.0)
      ()
  in
  check_close "single-res ft == Bondarenko" 1e-13 eff_single.(0).ft (ft_u_fn s0_u);
  check_close "single-res fc == Bondarenko" 1e-13 eff_single.(0).fc (fc_u_fn s0_u);
  (* Case B: U-238 + Pu-239 resonant mixture: because phi(s0) * f_f(s0) is concave
     weighted against U-238's fluctuating background, uncorrelated subgroup shielding must
     strictly differ from constant-background Bondarenko (lowering Pu-239 effective f_f
     relative to Bondarenko when f_f(s0) = s0/(s0+a) is strictly concave). *)
  let n_pu = 0.0012 in
  let st_pu = 30.0 in
  let u_bands : Subgroup.band array =
    [| { prob = 0.88; sig_t = 11.0 }; { prob = 0.12; sig_t = 340.0 } |]
  in
  let pu_bands : Subgroup.band array =
    [| { prob = 0.90; sig_t = 18.0 }; { prob = 0.10; sig_t = 138.0 } |]
  in
  let s0_pu_bond = ((n_u *. st_u) +. (n_na *. st_na)) /. n_pu in
  let f_pu_fn s0 = s0 /. (s0 +. 120.0) in
  let eff_mix =
    Subgroup.eval_mutual_shielding
      ~densities:[| n_u; n_pu; n_na |]
      ~sig_t_inf:[| st_u; st_pu; st_na |]
      ~ft_bond:[| 1.0; 1.0; 1.0 |]
      ~tables:[| u_bands; pu_bands; [| { prob = 1.0; sig_t = st_na } |] |]
      ~eval_f:(fun k rx s0 ->
        if k = 1
        then (
          match rx with
          | Subgroup.Fission -> f_pu_fn s0
          | _ -> 1.0)
        else 1.0)
      ()
  in
  Alcotest.(check bool)
    "Jensen mutual shielding lowers Pu-239 f_f"
    true
    (eff_mix.(1).ff < f_pu_fn s0_pu_bond)
;;

(* - real v23 1968G diagnostic & Option 1 jsigz mixture-drift measurement - *)

let test_v23_pt_fit_and_jsigz_drift () =
  let candidates =
    [ "../export/v23/spx_jeff33_ecco1968_v23"
    ; "../../../../export/v23/spx_jeff33_ecco1968_v23"
    ; "export/v23/spx_jeff33_ecco1968_v23"
    ]
  in
  let bundle_dir_opt =
    List.find_opt
      (fun d -> Sys.file_exists (Filename.concat d "manifest.json"))
      candidates
  in
  match bundle_dir_opt with
  | None -> Printf.printf "[test_subgroup] skipping v23 diagnostic (bundle not found)\n"
  | Some bundle_dir ->
    (match Reader.read_bundle bundle_dir with
     | Error err ->
       Alcotest.failf "failed reading v23 bundle: %s" (Atome_error.Reader.to_string err)
     | Ok b ->
       let rx =
         match Collapse.resolve_rx_indices ~fn_name:"test_subgroup" b with
         | Ok r -> r
         | Error e -> Alcotest.fail (Atome_error.Collapse.to_string e)
       in
       let grid = Collapse.build_ss_grid b in
       let g_fine = Array.length b.meta.energy_bounds_ev - 1 in
       let n_t = Array.length b.meta.temperature_grid_k in
       let n_s0 = Array.length b.meta.sigma0_grid_b in
       let s0_b = Array.map Atome_units.Units.to_float b.meta.sigma0_grid_b in
       (* Find temperature index for 900 K. *)
       let it_900 =
         let mutable best = 0 in
         for i = 0 to n_t - 1 do
           if Float.abs (Atome_units.Units.to_float b.meta.temperature_grid_k.(i) -. 900.0)
              < 1.0
           then best <- i
         done;
         best
       in
       let rx_ss_t =
         Array.to_list b.meta.rx_ss_names
         |> List.mapi (fun i n -> n, i)
         |> List.assoc "total"
       in
       let rx_ss_c =
         Array.to_list b.meta.rx_ss_names
         |> List.mapi (fun i n -> n, i)
         |> List.assoc "capture"
       in
       let rx_t =
         Array.to_list b.meta.rx_names
         |> List.mapi (fun i n -> n, i)
         |> List.assoc "total"
       in
       let target_zais = [ 922380; 942390; 942400; 922350; 260560; 110230 ] in
       Printf.printf
         "\n=== v23 1968G Probability-Table Fit Accuracy (T=900K, 7 finite knots) ===\n";
       Printf.printf "%-8s | nb | max_err   | rms_err   | fallback_pct | time_ms\n" "ZAI";
       List.iter
         (fun zai ->
           match
             Array.find_opt
               (fun (n : Types.nuclide_data) -> Atome_units.Nuclide_id.to_int n.zai = zai)
               b.nuclides
           with
           | None -> ()
           | Some nuc ->
             List.iter
               (fun nb ->
                 let t0 = Unix.gettimeofday () in
                 let mutable max_e = 0.0 in
                 let mutable sum_e2 = 0.0 in
                 let mutable cnt = 0 in
                 let mutable fb = 0 in
                 let mutable res_g = 0 in
                 for g = 0 to g_fine - 1 do
                   let sig_t_inf = nuc.sigma_inf.((rx_t * g_fine) + g) in
                   let ft_vals =
                     Array.init n_s0 (fun is ->
                       nuc.f_factors.((((((rx_ss_t * n_t) + it_900) * n_s0) + is) * g_fine)
                                      + g))
                   in
                   let _, st =
                     Subgroup.fit_probability_table
                       ~n_bands:nb
                       ~sig_t_inf
                       ~s0_grid:s0_b
                       ~ft_vals
                   in
                   if st.used_bands > 1 || st.fell_back then res_g <- res_g + 1;
                   if st.fell_back then fb <- fb + 1;
                   if st.max_abs_err > max_e then max_e <- st.max_abs_err;
                   sum_e2 <- sum_e2 +. (st.max_abs_err *. st.max_abs_err);
                   cnt <- cnt + 1
                 done;
                 let dt_ms = (Unix.gettimeofday () -. t0) *. 1000.0 in
                 let rms = Float.sqrt (sum_e2 /. Float.of_int (max 1 cnt)) in
                 let fb_pct = 100.0 *. Float.of_int fb /. Float.of_int (max 1 res_g) in
                 Printf.printf
                   "%-8d | %2d | %.3e | %.3e | %11.2f%% | %7.2f\n"
                   zai
                   nb
                   max_e
                   rms
                   fb_pct
                   dt_ms)
               [ 2; 3 ])
         target_zais;
       (* Option 1 (NJOY ninwt/jsigz) mixture-drift quantification across 7 SPX states. *)
       let base = Collapse.default_spx_region_mixtures in
       let void_mix =
         Collapse.spx_state_region_mixtures ~base ~void_mox:true ~fuel_temp_k:None ()
       in
       let t600_mix =
         Collapse.spx_state_region_mixtures
           ~base
           ~void_mox:false
           ~fuel_temp_k:(Some 600.0)
           ()
       in
       let t2500_mix =
         Collapse.spx_state_region_mixtures
           ~base
           ~void_mox:false
           ~fuel_temp_k:(Some 2500.0)
           ()
       in
       let find_mix m id = List.find (fun (rid, _, _) -> rid = id) m in
       let states =
         [ "ic_mox", find_mix base "ic_mox"
         ; "oc_mox", find_mix base "oc_mox"
         ; "rad_blanket", find_mix base "rad_blanket"
         ; "ax_blanket", find_mix base "ax_blanket"
         ; "ic_mox@void", find_mix void_mix "ic_mox"
         ; "ic_mox@600k", find_mix t600_mix "ic_mox"
         ; "ic_mox@2500k", find_mix t2500_mix "ic_mox"
         ]
       in
       let u238_nuc =
         Array.find_opt
           (fun (n : Types.nuclide_data) -> Atome_units.Nuclide_id.to_int n.zai = 922380)
           b.nuclides
         |> Option.get
       in
       (* Find ECCO-33 fine-group ranges for g=17..26. *)
       let e33 = Synthetic.ecco33_bounds_ev in
       let e1968 = Array.map Atome_units.Units.to_float b.meta.energy_bounds_ev in
       let lo_idx gc =
         let tgt = e33.(gc) in
         let mutable best = 0 in
         let mutable bd = Float.infinity in
         for i = 0 to g_fine do
           let d = Float.abs (e1968.(i) -. tgt) in
           if d < bd
           then (
             bd <- d;
             best <- i)
         done;
         best
       in
       let s0_asc =
         Array.map
           Float.exp
           (Array.init n_s0 (fun i -> Float.log (Float.max 1e-12 s0_b.(n_s0 - 1 - i))))
       in
       let _ = s0_asc in
       (* Evaluate U-238 f_c at given (temp_k, s0) using linear ln(s0) for drift test. *)
       let eval_u238_fc g temp_k s0 =
         let st_q = Float.sqrt temp_k in
         let t_arr =
           Array.map
             (fun t -> Float.sqrt (Atome_units.Units.to_float t))
             b.meta.temperature_grid_k
         in
         let mutable lo_t = 0 in
         for i = 0 to n_t - 2 do
           if t_arr.(i) <= st_q then lo_t <- i
         done;
         let lo_t = lo_t in
         let hi_t = min (n_t - 1) (lo_t + 1) in
         let wt =
           if hi_t = lo_t
           then 0.0
           else
             Float.max
               0.0
               (Float.min 1.0 ((st_q -. t_arr.(lo_t)) /. (t_arr.(hi_t) -. t_arr.(lo_t))))
         in
         let pairs = Array.init n_s0 (fun i -> Float.log (Float.max 1e-12 s0_b.(i)), i) in
         Array.sort (fun (a, _) (c, _) -> Float.compare a c) pairs;
         let xs = Array.map fst pairs in
         let oi = Array.map snd pairs in
         let ls = Float.log (Float.max 1e-12 s0) in
         let ys =
           Array.init n_s0 (fun i ->
             let j = oi.(i) in
             let v0 =
               u238_nuc.f_factors.((((((rx_ss_c * n_t) + lo_t) * n_s0) + j) * g_fine) + g)
             in
             let v1 =
               u238_nuc.f_factors.((((((rx_ss_c * n_t) + hi_t) * n_s0) + j) * g_fine) + g)
             in
             ((1.0 -. wt) *. v0) +. (wt *. v1))
         in
         let sl = Subgroup.pchip_slopes ~xs ~ys in
         Subgroup.eval_pchip ~xs ~ys ~slopes:sl ls
       in
       Printf.printf
         "\n\
          === Option 1 (NJOY jsigz=50 b) U-238 sigma0 Mixture-Drift Across 7 SPX States \
          (g=17..26) ===\n";
       Printf.printf
         "%-14s | avg_s0(b) | min_s0(b) | max_s0(b) | g19_s0(b) | fc_err@g19 | max_fc_err\n"
         "state";
       List.iter
         (fun (label, (_, temp_k, mix)) ->
           let tbl = Hashtbl.create 32 in
           List.iter (fun (z, d) -> if d > 0.0 then Hashtbl.replace tbl z d) mix;
           let active =
             Array.to_list b.nuclides
             |> List.filter_map (fun (n : Types.nuclide_data) ->
               Hashtbl.find_opt tbl (Atome_units.Nuclide_id.to_int n.zai)
               |> Option.map (fun d -> n, d))
             |> Array.of_list
           in
           let mr =
             Collapse.solve_bondarenko_mixture_opt
               ~pchip_s0:true
               ~subgroup_mutual:0
               ~energy_bounds_ev:b.meta.energy_bounds_ev
               ~i_del:(Array.length b.meta.delayed_lambda_s_inv)
               ~grid
               ~rx
               ~ng:g_fine
               ~temp_k
               ~all_nuclides:b.nuclides
               ~active
           in
           let ku =
             let found = ref (-1) in
             Array.iteri
               (fun k ((n : Types.nuclide_data), _) ->
                 if Atome_units.Nuclide_id.to_int n.zai = 922380 then found := k)
               active;
             !found
           in
           if ku >= 0
           then (
             let h_lo = lo_idx 17 in
             let h_hi = lo_idx 27 - 1 in
             let g19_lo = lo_idx 19 in
             let g19_hi = lo_idx 20 - 1 in
             let mutable sum_s0 = 0.0 in
             let mutable min_s0 = Float.infinity in
             let mutable max_s0 = 0.0 in
             let mutable g19_s0 = 0.0 in
             let mutable max_fc_err = 0.0 in
             let mutable g19_fc_err = 0.0 in
             let mutable cnt = 0 in
             let mutable g19_cnt = 0 in
             for g = h_lo to h_hi do
               let s0 = mr.s0_by_k.((ku * g_fine) + g) in
               sum_s0 <- sum_s0 +. s0;
               if s0 < min_s0 then min_s0 <- s0;
               if s0 > max_s0 then max_s0 <- s0;
               let fc_act = eval_u238_fc g temp_k s0 in
               let fc_50 = eval_u238_fc g temp_k 50.0 in
               let rel = Float.abs ((fc_50 -. fc_act) /. Float.max 1e-12 fc_act) in
               if rel > max_fc_err then max_fc_err <- rel;
               if g >= g19_lo && g <= g19_hi
               then (
                 g19_s0 <- g19_s0 +. s0;
                 g19_fc_err <- g19_fc_err +. ((fc_50 -. fc_act) /. Float.max 1e-12 fc_act);
                 g19_cnt <- g19_cnt + 1);
               cnt <- cnt + 1
             done;
             Printf.printf
               "%-14s | %9.2f | %9.2f | %9.2f | %9.2f | %+9.2f%% | %9.2f%%\n"
               label
               (sum_s0 /. Float.of_int (max 1 cnt))
               min_s0
               max_s0
               (g19_s0 /. Float.of_int (max 1 g19_cnt))
               (100.0 *. g19_fc_err /. Float.of_int (max 1 g19_cnt))
               (100.0 *. max_fc_err)))
         states;
       Printf.printf "=== end v23 diagnostic ===\n%!")
;;

let suite =
  [ "pchip_monotone_and_exact_linear", `Quick, test_pchip_monotone_and_exact_linear
  ; "exact_2band_and_3band_recovery", `Quick, test_exact_2band_and_3band_recovery
  ; ( "mutual_shielding_reduction_and_jensen"
    , `Quick
    , test_mutual_shielding_reduction_and_jensen )
  ; "v23_pt_fit_and_jsigz_drift", `Quick, test_v23_pt_fit_and_jsigz_drift
  ]
;;
