(* SPDX-License-Identifier: MIT *)

(** Alcotest suite for [Atome_bundle.Atg_compress] (Insight 4). *)

open Atome_bundle

(* - tests section - *)

let test_orthogonal_invariance_4d () =
  let dims = [| 3; 4; 3; 4 |] in
  let total = 3 * 4 * 3 * 4 in
  let data = Array.make total 0.0 in
  let mutable idx = 0 in
  for i0 = 0 to dims.(0) - 1 do
    for i1 = 0 to dims.(1) - 1 do
      for i2 = 0 to dims.(2) - 1 do
        for i3 = 0 to dims.(3) - 1 do
          let a = Float.of_int (i0 + 1) in
          let b = Float.of_int (i1 + 1) in
          let c = Float.of_int (i2 + 1) in
          let d = Float.of_int (i3 + 1) in
          data.(idx) <- Float.sin (0.3 *. a *. b) +. (0.5 *. Float.cos (0.2 *. c *. d));
          idx <- idx + 1
        done
      done
    done
  done;
  let p0 = Atg_compress.total_crofton_price_4d data dims 1.0e-6 in
  let q = [| 0.6; -0.8; 0.0; 0.8; 0.6; 0.0; 0.0; 0.0; 1.0 |] in
  let rotated = Atg_compress.mode_mul_4d data dims ~axis:2 q in
  let p1 = Atg_compress.total_crofton_price_4d rotated dims 1.0e-6 in
  Alcotest.(check bool)
    "Crofton price invariant under orthogonal local map"
    true
    (Float.abs (p0 -. p1) < 1.0e-9)
;;

let test_bondarenko_spx_v15_and_anti_bloat () =
  let bundle = Synthetic.make_spx_v15_ecco33 () in
  let rep = Atg_compress.analyze_bundle ~tolerances:[| 1.0e-3; 1.0e-6 |] bundle in
  Alcotest.(check bool) "non-empty bondarenko reports" true (rep.bondarenko <> []);
  Alcotest.(check bool) "non-empty scatter reports" true (rep.scatter <> []);
  List.iter
    (fun (r : Atg_compress.bondarenko_atg_report) ->
      Alcotest.(check bool) "reconstruction finite" true (Float.is_finite r.max_rel_err);
      Alcotest.(check bool)
        "rel err respects tolerance margin"
        true
        (r.max_rel_err <= Float.max 1.0e-2 (10.0 *. r.rel_eps));
      Alcotest.(check bool) "sigma0 monotonicity preserved" true (r.mono_violations = 0))
    rep.bondarenko;
  let csv = Atg_compress.format_csv rep in
  Alcotest.(check bool)
    "CSV header emitted"
    true
    (String.starts_with ~prefix:"kind,zai,rel_eps," csv)
;;

let suite =
  [ "orthogonal_invariance_4d", `Quick, test_orthogonal_invariance_4d
  ; "bondarenko_spx_v15_and_anti_bloat", `Quick, test_bondarenko_spx_v15_and_anti_bloat
  ]
;;
