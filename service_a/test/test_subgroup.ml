(* SPDX-License-Identifier: MIT *)

open Atome_bundle
module F = Stdlib_upstream_compatible.Float_u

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

(* - edge cases, parity, and QCheck properties section - *)

let expect_invalid_arg msg f =
  match f () with
  | _ -> Alcotest.failf "%s: expected Invalid_argument" msg
  | exception Invalid_argument _ -> ()
;;

let test_pchip_edge_cases_and_bracket () =
  (* n = 0 *)
  Alcotest.(check int)
    "n=0 slopes"
    0
    (Array.length (Subgroup.pchip_slopes ~xs:[||] ~ys:[||]));
  check_close
    "n=0 eval returns neutral 1.0"
    1e-15
    (Subgroup.eval_pchip ~xs:[||] ~ys:[||] ~slopes:[||] 1.0)
    1.0;
  (* n = 1 *)
  let sl1 = Subgroup.pchip_slopes ~xs:[| 2.0 |] ~ys:[| 0.42 |] in
  Alcotest.(check int) "n=1 slopes len" 1 (Array.length sl1);
  check_close
    "n=1 eval constant"
    1e-15
    (Subgroup.eval_pchip ~xs:[| 2.0 |] ~ys:[| 0.42 |] ~slopes:sl1 99.0)
    0.42;
  (* n = 2 *)
  let xs2 = [| 1.0; 5.0 |]
  and ys2 = [| 0.2; 0.8 |] in
  let sl2 = Subgroup.pchip_slopes ~xs:xs2 ~ys:ys2 in
  check_close
    "n=2 midpoint"
    1e-14
    (Subgroup.eval_pchip ~xs:xs2 ~ys:ys2 ~slopes:sl2 3.0)
    0.5;
  check_close
    "n=2 clamp lo"
    1e-15
    (Subgroup.eval_pchip ~xs:xs2 ~ys:ys2 ~slopes:sl2 (-1.0))
    0.2;
  check_close
    "n=2 clamp hi"
    1e-15
    (Subgroup.eval_pchip ~xs:xs2 ~ys:ys2 ~slopes:sl2 10.0)
    0.8;
  (* pchip_slopes_into length and h<=0 guards *)
  expect_invalid_arg "pchip_slopes_into length mismatch" (fun () ->
    Subgroup.pchip_slopes_into ~xs:[| 0.0; 1.0 |] ~ys:[| 0.0 |] ~slopes:[| 0.0; 0.0 |]);
  expect_invalid_arg "pchip_slopes_into slopes mismatch" (fun () ->
    Subgroup.pchip_slopes_into ~xs:[| 0.0; 1.0 |] ~ys:[| 0.0; 1.0 |] ~slopes:[| 0.0 |]);
  expect_invalid_arg "pchip_slopes_into duplicate knot" (fun () ->
    Subgroup.pchip_slopes_into
      ~xs:[| 1.0; 1.0; 2.0 |]
      ~ys:[| 0.1; 0.2; 0.3 |]
      ~slopes:[| 0.0; 0.0; 0.0 |]);
  expect_invalid_arg "pchip_slopes_into descending knot" (fun () ->
    Subgroup.pchip_slopes_into
      ~xs:[| 2.0; 1.0 |]
      ~ys:[| 0.1; 0.2 |]
      ~slopes:[| 0.0; 0.0 |]);
  (* pchip_bracket bounds *)
  let xs = [| 0.0; 1.0; 3.0; 10.0 |] in
  let check_bracket msg exp_lo exp_hi x =
    let #(lo, hi, _, _, _, _) = Subgroup.pchip_bracket ~xs x in
    Alcotest.(check int) (msg ^ " lo") exp_lo lo;
    Alcotest.(check int) (msg ^ " hi") exp_hi hi
  in
  check_bracket "bracket lo clamp" 0 0 (-#5.0);
  check_bracket "bracket interior 0" 0 1 #0.5;
  check_bracket "bracket interior 1" 1 2 #2.0;
  check_bracket "bracket interior 2" 2 3 #9.5;
  check_bracket "bracket hi clamp" 3 3 #99.0;
  (* eval_table_ft matches synthetic_ft_of_bands *)
  let bands : Subgroup.band array =
    [| { prob = 0.7; sig_t = 10.0 }; { prob = 0.3; sig_t = 250.0 } |]
  in
  Array.iter
    (fun s0 ->
      let expected, s_inf = synthetic_ft_of_bands bands s0 in
      let got = Subgroup.eval_table_ft ~sig_t_inf:s_inf bands s0 in
      check_close "eval_table_ft" 1e-13 got expected)
    [| 1.0; 10.0; 100.0; 1000.0 |]
;;

let test_fit_probability_table_fallbacks () =
  (* Degenerate sig_t_inf <= 0 -> 1-band non-resonant. *)
  let b0, st0 =
    Subgroup.fit_probability_table
      ~n_bands:2
      ~sig_t_inf:0.0
      ~s0_grid:jeff33_s0_grid
      ~ft_vals:(Array.make (Array.length jeff33_s0_grid) 0.5)
  in
  Alcotest.(check int) "sig_t_inf=0 used_bands=1" 1 st0.used_bands;
  Alcotest.(check int) "sig_t_inf=0 array len=1" 1 (Array.length b0);
  (* Flat ft = 1.0 -> 1-band non-resonant. *)
  let b_flat, st_flat =
    Subgroup.fit_probability_table
      ~n_bands:3
      ~sig_t_inf:15.0
      ~s0_grid:jeff33_s0_grid
      ~ft_vals:(Array.make (Array.length jeff33_s0_grid) 1.0)
  in
  Alcotest.(check int) "flat ft used_bands=1" 1 st_flat.used_bands;
  check_close "flat ft sig_t" 1e-12 b_flat.(0).sig_t 15.0;
  (* Fewer than 2 finite knots (all s0 >= 1e8). *)
  let _, st_inf =
    Subgroup.fit_probability_table
      ~n_bands:2
      ~sig_t_inf:20.0
      ~s0_grid:[| 1.0e10; 1.0e9 |]
      ~ft_vals:[| 1.0; 0.8 |]
  in
  Alcotest.(check int) "<2 finite knots used_bands=1" 1 st_inf.used_bands;
  (* n_bands = 1 -> 1-band. *)
  let _, st_one =
    Subgroup.fit_probability_table
      ~n_bands:1
      ~sig_t_inf:20.0
      ~s0_grid:jeff33_s0_grid
      ~ft_vals:[| 1.0; 0.99; 0.9; 0.8; 0.7; 0.5; 0.4; 0.3 |]
  in
  Alcotest.(check int) "n_bands=1 used_bands=1" 1 st_one.used_bands;
  (* Non-physical oscillatory ft with n_bands=3 triggers fallback ladder cleanly. *)
  let b_bad, st_bad =
    Subgroup.fit_probability_table
      ~n_bands:3
      ~sig_t_inf:40.0
      ~s0_grid:jeff33_s0_grid
      ~ft_vals:[| 1.0; 0.4; 0.95; 0.2; 0.9; 0.1; 0.85; 0.05 |]
  in
  Alcotest.(check bool)
    "bad ft falls back"
    true
    (st_bad.fell_back || st_bad.used_bands < 3);
  let p_sum = Array.fold_left (fun acc (b : Subgroup.band) -> acc +. b.prob) 0.0 b_bad in
  check_close "fallback probs sum to 1" 1e-12 p_sum 1.0;
  Array.iter
    (fun (b : Subgroup.band) ->
      Alcotest.(check bool) "fallback prob > 0" true (b.prob > 0.0);
      Alcotest.(check bool) "fallback sig_t >= 0" true (b.sig_t >= 0.0))
    b_bad
;;

let test_mutual_shielding_5_parity_and_edges () =
  let densities = [| 0.007; 0.0015; 0.0008; 0.0004; 0.01; 0.0 |] in
  let sig_t_inf = [| 45.0; 32.0; 28.0; 18.0; 4.0; 22.0 |] in
  let ft_bond = [| 0.65; 0.75; 0.80; 0.85; 1.0; 0.90 |] in
  let mk_2b a b : Subgroup.band array =
    [| { prob = 0.82; sig_t = a }; { prob = 0.18; sig_t = b } |]
  in
  let tables =
    [| mk_2b 10.0 204.4
     ; mk_2b 12.0 123.1
     ; mk_2b 11.0 105.4
     ; mk_2b 9.0 59.0
     ; [| { prob = 1.0; sig_t = 4.0 } |]
     ; mk_2b 8.0 85.8
    |]
  in
  let f_fn k rx s0 =
    let a = 10.0 +. (8.0 *. Float.of_int (k + 1)) in
    let scale =
      match rx with
      | Subgroup.Total -> 1.0
      | Subgroup.Capture -> 1.5
      | Subgroup.Fission -> 0.8
      | Subgroup.Elastic -> 0.6
      | Subgroup.P1_transport -> 0.4
    in
    s0 /. (s0 +. (a *. scale))
  in
  let ref_eff =
    Subgroup.eval_mutual_shielding
      ~max_res:6
      ~densities
      ~sig_t_inf
      ~ft_bond
      ~tables
      ~eval_f:f_fn
      ()
  in
  let fast_eff =
    Subgroup.eval_mutual_shielding_5
      ~max_res:6
      ~densities
      ~sig_t_inf
      ~ft_bond
      ~tables
      ~eval_f5:(fun k s0 ->
        #( F.of_float (f_fn k Total s0)
         , F.of_float (f_fn k Capture s0)
         , F.of_float (f_fn k Fission s0)
         , F.of_float (f_fn k Elastic s0)
         , F.of_float (f_fn k P1_transport s0) ))
      ()
  in
  for k = 0 to Array.length densities - 1 do
    check_close (Printf.sprintf "k=%d ft" k) 1e-14 fast_eff.(k).ft ref_eff.(k).ft;
    check_close (Printf.sprintf "k=%d fc" k) 1e-14 fast_eff.(k).fc ref_eff.(k).fc;
    check_close (Printf.sprintf "k=%d ff" k) 1e-14 fast_eff.(k).ff ref_eff.(k).ff;
    check_close (Printf.sprintf "k=%d fel" k) 1e-14 fast_eff.(k).fel ref_eff.(k).fel;
    check_close (Printf.sprintf "k=%d fp1" k) 1e-14 fast_eff.(k).fp1 ref_eff.(k).fp1;
    Alcotest.(check bool)
      (Printf.sprintf "k=%d finite" k)
      true
      (Float.is_finite fast_eff.(k).ft && Float.is_finite fast_eff.(k).fc)
  done;
  (* Truncation when resonant count exceeds max_res = 2 must still yield finite positive
     values. *)
  let trunc_eff =
    Subgroup.eval_mutual_shielding_5
      ~max_res:2
      ~densities
      ~sig_t_inf
      ~ft_bond
      ~tables
      ~eval_f5:(fun k s0 ->
        #( F.of_float (f_fn k Total s0)
         , F.of_float (f_fn k Capture s0)
         , F.of_float (f_fn k Fission s0)
         , F.of_float (f_fn k Elastic s0)
         , F.of_float (f_fn k P1_transport s0) ))
      ()
  in
  for k = 0 to Array.length densities - 1 do
    Alcotest.(check bool)
      (Printf.sprintf "trunc k=%d positive finite" k)
      true
      (Float.is_finite trunc_eff.(k).ft
       && trunc_eff.(k).ft > 0.0
       && Float.is_finite trunc_eff.(k).fc
       && trunc_eff.(k).fc > 0.0)
  done
;;

(** Builds a lightweight 104-group synthetic 2-nuclide bundle (above the [ng >= 100]
    subgroup cutoff) and verifies [Collapse.collapse_bundle_multiregion] with
    [~subgroup_mutual:2 ~rr_preserve:true ~pchip_s0:true]. *)
let test_collapse_subgroup_mutual_and_rr_preserve () =
  let open Atome_units in
  let ng = 104 in
  let b2 = Synthetic.make_two_group_analytic () in
  let e_hi = 1.0e7
  and e_lo = 1.0e-5 in
  let bounds =
    Array.init (ng + 1) (fun i ->
      let frac = Float.of_int i /. Float.of_int ng in
      Units.ev (e_hi *. Float.exp (frac *. Float.log (e_lo /. e_hi))))
  in
  let target_bounds_ev = [| bounds.(0); bounds.(52); bounds.(ng) |] in
  let n_rx = Array.length b2.meta.rx_names in
  let n_ss = Array.length b2.meta.rx_ss_names in
  let n_t = Array.length b2.meta.temperature_grid_k in
  let n_s0 = Array.length b2.meta.sigma0_grid_b in
  let s0_vals = Array.map Units.to_float b2.meta.sigma0_grid_b in
  let expand_nuclide ~is_res (n : Types.nuclide_data) : Types.nuclide_data =
    let sig_t = Array.make ng (if is_res then 12.0 else 4.0) in
    let sig_c = Array.make ng (if is_res then 1.5 else 0.02) in
    let sig_f = Array.make ng (if is_res then 2.0 else 0.0) in
    let sig_a = Array.init ng (fun g -> sig_c.(g) +. sig_f.(g)) in
    let sigma_inf = Array.make (n_rx * ng) 0.0 in
    for g = 0 to ng - 1 do
      sigma_inf.((0 * ng) + g) <- sig_t.(g);
      sigma_inf.((1 * ng) + g) <- sig_a.(g);
      sigma_inf.((2 * ng) + g) <- sig_c.(g);
      sigma_inf.((3 * ng) + g) <- sig_f.(g);
      sigma_inf.((5 * ng) + g) <- sig_t.(g) -. sig_a.(g);
      sigma_inf.((7 * ng) + g) <- 2.5 *. sig_f.(g);
      sigma_inf.((8 * ng) + g) <- sig_a.(g)
    done;
    let f_factors = Array.make (n_ss * n_t * n_s0 * ng) 1.0 in
    if is_res
    then
      for ir = 0 to n_ss - 1 do
        let a_rx = 15.0 +. (5.0 *. Float.of_int ir) in
        for it = 0 to n_t - 1 do
          for is = 0 to n_s0 - 1 do
            let s0 = s0_vals.(is) in
            let f = if s0 >= 1e8 then 1.0 else s0 /. (s0 +. a_rx) in
            for g = 0 to ng - 1 do
              f_factors.((((((ir * n_t) + it) * n_s0) + is) * ng) + g) <- f
            done
          done
        done
      done;
    (* Downscatter 10% to g+1, diagonal from GROUPR closure. *)
    let indptr = Array.make (ng + 1) 0 in
    let indices_l = ref [] in
    let values_l = ref [] in
    let mutable nnz = 0 in
    for row = 0 to ng - 1 do
      indptr.(row) <- nnz;
      let down_in =
        if row > 0 then 0.1 *. (sig_t.(row - 1) -. sig_a.(row - 1)) else 0.0
      in
      let down_out = if row + 1 < ng then 0.1 *. (sig_t.(row) -. sig_a.(row)) else 0.0 in
      let diag = sig_t.(row) -. sig_a.(row) -. down_out in
      if row > 0 && down_in > 0.0
      then (
        indices_l := (row - 1) :: !indices_l;
        values_l := down_in :: !values_l;
        nnz <- nnz + 1);
      indices_l := row :: !indices_l;
      values_l := diag :: !values_l;
      nnz <- nnz + 1
    done;
    indptr.(ng) <- nnz;
    let s0_csr : Types.csr_matrix =
      { n_rows = ng
      ; n_cols = ng
      ; indptr
      ; indices = Array.of_list (List.rev !indices_l)
      ; values = Array.of_list (List.rev !values_l)
      }
    in
    let z_csr = Synthetic.zero_csr ng in
    let chi_p =
      if is_res
      then Array.init ng (fun g -> if g < 20 then 1.0 /. 20.0 else 0.0)
      else Array.make ng 0.0
    in
    let i_del = Array.length b2.meta.delayed_lambda_s_inv in
    { n with
      sigma_inf
    ; f_factors
    ; chi_prompt = chi_p
    ; chi_delayed =
        Array.make (i_del * ng) (if is_res then 1.0 /. Float.of_int ng else 0.0)
    ; chi_matrix = None
    ; nu_prompt = Array.make ng (if is_res then 2.45 else 0.0)
    ; nu_delayed =
        Array.make (i_del * ng) (if is_res then 0.05 /. Float.of_int i_del else 0.0)
    ; scatter_l = [| s0_csr; z_csr; z_csr; z_csr |]
    }
  in
  let u235 = expand_nuclide ~is_res:true b2.nuclides.(0) in
  let na23 = expand_nuclide ~is_res:false b2.nuclides.(1) in
  let fine : Types.bundle =
    { b2 with
      meta = { b2.meta with energy_bounds_ev = bounds; region_ids = [| "ic_mox" |] }
    ; inv_velocity_s_per_cm = Array.make ng 1e-8
    ; escape_xs =
        { bell_factor = 1.16
        ; mean_chord_cm = [| 0.72 |]
        ; dancoff = Array.make ng 0.5
        ; sigma_e_cm_inv = Array.make ng 0.5
        }
    ; nuclides = [| u235; na23 |]
    ; region_nuclides = [||]
    ; sph_factors = [||]
    ; pin_form_factors = [||]
    }
  in
  let region_mixtures = [ "ic_mox", 900.0, [ 922350, 0.008; 110230, 0.01 ] ] in
  match
    Collapse.collapse_bundle_multiregion
      ~pchip_s0:true
      ~subgroup_mutual:2
      ~rr_preserve:true
      ~target_bounds_ev
      ~region_mixtures
      fine
  with
  | Error err -> Alcotest.fail (Atome_error.Collapse.to_string err)
  | Ok coarse ->
    Alcotest.(check int) "coarse 2 groups" 3 (Array.length coarse.meta.energy_bounds_ev);
    Alcotest.(check int)
      "region_nuclides populated"
      1
      (Array.length coarse.region_nuclides);
    (match Validate.validate_bundle coarse with
     | Ok () -> ()
     | Error err -> Alcotest.fail (Atome_error.Validate.to_string err))
;;

let qcheck_pchip_monotone_shape_preserving =
  QCheck.Test.make
    ~count:80
    ~name:"PCHIP preserves monotonicity without overshoot on random monotone knots"
    QCheck.(
      pair
        (list_size (Gen.int_range 3 8) (float_range 0.2 3.0))
        (list_size (Gen.int_range 3 8) (float_range 0.0 2.0)))
    (fun (dxs, dys) ->
      let n = min (List.length dxs) (List.length dys) in
      let xs = Array.make n 0.0 in
      let ys = Array.make n 0.0 in
      let dxs_a = Array.of_list dxs in
      let dys_a = Array.of_list dys in
      xs.(0) <- 0.0;
      ys.(0) <- 0.1;
      for i = 1 to n - 1 do
        xs.(i) <- xs.(i - 1) +. dxs_a.(i);
        ys.(i) <- ys.(i - 1) +. dys_a.(i)
      done;
      let slopes = Subgroup.pchip_slopes ~xs ~ys in
      let mutable ok = true in
      let mutable prev = ys.(0) in
      for i = 0 to n - 2 do
        for s = 1 to 16 do
          let x = xs.(i) +. ((xs.(i + 1) -. xs.(i)) *. Float.of_int s /. 16.0) in
          let v = Subgroup.eval_pchip ~xs ~ys ~slopes x in
          if (not (Float.is_finite v))
             || v < prev -. 1e-10
             || v < ys.(0) -. 1e-10
             || v > ys.(n - 1) +. 1e-10
          then ok <- false;
          prev <- v
        done
      done;
      ok)
;;

let qcheck_fit_2band_invariants =
  QCheck.Test.make
    ~count:50
    ~name:"fit_probability_table recovers exact 2-band synthetic tables"
    QCheck.(
      triple (float_range 0.15 0.85) (float_range 2.0 40.0) (float_range 120.0 1500.0))
    (fun (p1, s1, s2) ->
      let bands : Subgroup.band array =
        [| { prob = p1; sig_t = s1 }; { prob = 1.0 -. p1; sig_t = s2 } |]
      in
      let pairs = Array.map (fun s0 -> synthetic_ft_of_bands bands s0) jeff33_s0_grid in
      let ft_vals = Array.map fst pairs in
      let sig_t_inf = snd pairs.(0) in
      let fit, st =
        Subgroup.fit_probability_table
          ~n_bands:2
          ~sig_t_inf
          ~s0_grid:jeff33_s0_grid
          ~ft_vals
      in
      let p_sum =
        Array.fold_left (fun acc (b : Subgroup.band) -> acc +. b.prob) 0.0 fit
      in
      let all_pos =
        Array.for_all (fun (b : Subgroup.band) -> b.prob > 0.0 && b.sig_t > 0.0) fit
      in
      st.used_bands = 2
      && (not st.fell_back)
      && all_pos
      && Float.abs (p_sum -. 1.0) < 1e-10
      && st.max_abs_err < 1e-6)
;;

let suite =
  [ "pchip_monotone_and_exact_linear", `Quick, test_pchip_monotone_and_exact_linear
  ; "exact_2band_and_3band_recovery", `Quick, test_exact_2band_and_3band_recovery
  ; ( "mutual_shielding_reduction_and_jensen"
    , `Quick
    , test_mutual_shielding_reduction_and_jensen )
  ; "pchip_edge_cases_and_bracket", `Quick, test_pchip_edge_cases_and_bracket
  ; "fit_probability_table_fallbacks", `Quick, test_fit_probability_table_fallbacks
  ; ( "mutual_shielding_5_parity_and_edges"
    , `Quick
    , test_mutual_shielding_5_parity_and_edges )
  ; ( "collapse_subgroup_mutual_and_rr_preserve"
    , `Quick
    , test_collapse_subgroup_mutual_and_rr_preserve )
  ; QCheck_alcotest.to_alcotest qcheck_pchip_monotone_shape_preserving
  ; QCheck_alcotest.to_alcotest qcheck_fit_2band_invariants
  ]
;;
