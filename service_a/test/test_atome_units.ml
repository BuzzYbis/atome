(* SPDX-License-Identifier: MIT *)

(** Unit, compile-fail, and property tests bounded to [Atome_units] ([Units], [Group_idx],
    [Nuclide_id]) plus [Atome_bundle.sha256_hex]. *)

open Atome_units

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(** Verifies barn addition, microscopic-to-macroscopic scaling, and SHA-256 hex length. *)
let test_unit_mul_and_sha256 () =
  let a = Units.barn 1.5 in
  let b = Units.barn 2.5 in
  let sum = Units.add a b |> Units.to_float in
  Alcotest.(check (float 1e-12)) "barn addition" 4.0 sum;
  let density = Units.atom_per_b_cm 0.02 in
  let mac = Units.mul_density_xs density a |> Units.to_float in
  Alcotest.(check (float 1e-12)) "density * xs" 0.03 mac;
  let digest = Atome_bundle.sha256_hex "atome" in
  Alcotest.(check int) "sha256 hex length" 64 (String.length digest)
;;

(** Verifies ZAI packing/HDF5 group formatting for normal nuclides and LFPs, plus bounds
    checks. *)
let test_nuclide_id_and_lfp () =
  (match Nuclide_id.make ~z:95 ~a:242 ~isomer:1 with
   | Ok id ->
     Alcotest.(check int) "Am-242m ZAI" 952421 (Nuclide_id.to_int id);
     Alcotest.(check string) "HDF5 group" "95_242_1" (Nuclide_id.to_hdf5_group id);
     Alcotest.(check bool) "not LFP" false (Nuclide_id.is_lfp id)
   | Error err -> Alcotest.fail (Atome_error.Nuclide_id.to_string err));
  (match Nuclide_id.make_lfp 9_900_001 with
   | Ok id ->
     Alcotest.(check bool) "is LFP" true (Nuclide_id.is_lfp id);
     Alcotest.(check string) "LFP HDF5 group" "lfp/9900001" (Nuclide_id.to_hdf5_group id)
   | Error err -> Alcotest.fail (Atome_error.Nuclide_id.to_string err));
  (match Nuclide_id.make ~z:119 ~a:294 ~isomer:0 with
   | Error (Atome_error.Nuclide_id.Z_out_of_bounds 119) -> ()
   | _ -> Alcotest.fail "expected Z_out_of_bounds 119");
  (match Nuclide_id.make_or_null ~z:94 ~a:239 ~isomer:0 with
   | This id ->
     Alcotest.(check int) "make_or_null valid Pu-239" 942390 (Nuclide_id.to_int id)
   | Null -> Alcotest.fail "expected This id from make_or_null");
  match Nuclide_id.make_or_null ~z:119 ~a:294 ~isomer:0 with
  | Null -> ()
  | This _ -> Alcotest.fail "expected Null from make_or_null on out-of-bounds Z"
;;

let find_ocamlc () =
  match Sys.getenv_opt "OCAMLC" with
  | Some p when Sys.file_exists p -> p
  | _ ->
    (match Sys.getenv_opt "OPAM_SWITCH_PREFIX" with
     | Some prefix ->
       let cand = Filename.concat prefix "bin/ocamlc" in
       if Sys.file_exists cand then cand else "ocamlc"
     | None -> "ocamlc")
;;

let find_units_inc () =
  let exe_dir = Filename.dirname Sys.executable_name in
  let env_cands =
    match Sys.getenv_opt "ATOME_UNITS_INC" with
    | Some d when d <> "" -> [ d ]
    | _ -> []
  in
  let opam_cands =
    match Sys.getenv_opt "OPAM_SWITCH_PREFIX" with
    | Some p -> [ Filename.concat p "lib/atome_service_a/units" ]
    | None -> []
  in
  let rel_cands =
    [ Filename.concat exe_dir "../lib/atome_units/.atome_units.objs/byte"
    ; "../lib/atome_units/.atome_units.objs/byte"
    ; "../../lib/atome_units/.atome_units.objs/byte"
    ; "lib/atome_units/.atome_units.objs/byte"
    ]
  in
  List.find_opt
    (fun d -> Sys.file_exists (Filename.concat d "atome_units.cmi"))
    (env_cands @ rel_cands @ opam_cands)
;;

let assert_compile_fails ~ocamlc ~inc ~label code =
  let tmp_ml = Filename.temp_file "atome_compile_fail_" ".ml" in
  let tmp_err = Filename.temp_file "atome_compile_err_" ".txt" in
  Fun.protect
    ~finally:(fun () ->
      (try Sys.remove tmp_ml with
       | _ -> ());
      (try Sys.remove tmp_err with
       | _ -> ());
      let base = Filename.chop_extension tmp_ml in
      (try Sys.remove (base ^ ".cmi") with
       | _ -> ());
      try Sys.remove (base ^ ".cmo") with
      | _ -> ())
    (fun () ->
      let oc = open_out tmp_ml in
      output_string oc code;
      close_out oc;
      let cmd =
        Printf.sprintf
          "%s -I %s -c %s 2>%s"
          (Filename.quote ocamlc)
          (Filename.quote inc)
          (Filename.quote tmp_ml)
          (Filename.quote tmp_err)
      in
      let rc = Sys.command cmd in
      let err_msg = Test_support.read_all_file tmp_err in
      Alcotest.(check bool) (label ^ " fails compilation") true (rc <> 0);
      Alcotest.(check bool)
        (label ^ " reports type error")
        true
        (Test_support.contains_substring ~needle:"This expression has type" err_msg))
;;

(** Negative type-safety test: confirms the compiler rejects mixing phantom units
    ([barn] + [cm_inv]) or swapping [Group_idx.src] / [Group_idx.dst]. *)
let test_compile_fail_type_safety () =
  match find_units_inc () with
  | None ->
    Alcotest.fail
      "atome_units.cmi not found via ATOME_UNITS_INC, exe-relative, or OPAM_SWITCH_PREFIX"
  | Some inc ->
    let ocamlc = find_ocamlc () in
    assert_compile_fails
      ~ocamlc
      ~inc
      ~label:"mixing barn + cm_inv"
      "let _ = Atome_units.Units.add (Atome_units.Units.barn 1.0) \
       (Atome_units.Units.cm_inv 2.0)\n";
    assert_compile_fails
      ~ocamlc
      ~inc
      ~label:"swapping Group_idx.src and dst"
      "let f (x : Atome_units.Group_idx.src) = x\n\
       let _ = f (Atome_units.Group_idx.of_int_dst 0)\n"
;;

(** Bilinearity property of [Units.mul_density_xs]. *)
let qcheck_units_scaling_bilinear =
  QCheck.Test.make
    ~count:200
    ~name:"Units.mul_density_xs scales linearly with density and xs"
    QCheck.(
      triple (float_range 0.001 10.0) (float_range 0.001 100.0) (float_range 0.1 10.0))
    (fun (n, xs, k) ->
      let d = Units.atom_per_b_cm n in
      let s = Units.barn xs in
      let lhs = Units.mul_density_xs (Units.scale k d) s |> Units.to_float in
      let rhs = Units.mul_density_xs d (Units.scale k s) |> Units.to_float in
      let expected = k *. n *. xs in
      Float.abs (lhs -. rhs) <= 1e-12 *. Float.max 1.0 (Float.abs expected)
      && Float.abs (lhs -. expected) <= 1e-12 *. Float.max 1.0 (Float.abs expected))
;;

(** Bijection between [(z, a, isomer)] and [Nuclide_id.t] across the periodic table. *)
let qcheck_zai_bijection =
  QCheck.Test.make
    ~count:500
    ~name:"Nuclide_id ZAI encode/decode bijection"
    QCheck.(triple (int_range 0 118) (int_range 0 300) (int_range 0 9))
    (fun (z, a, isomer) ->
      match Nuclide_id.make ~z ~a ~isomer with
      | Error _ -> false
      | Ok id -> Nuclide_id.z_a_m id = Some (z, a, isomer))
;;

let suite =
  [ Alcotest.test_case "unit_mul_and_sha256" `Quick test_unit_mul_and_sha256
  ; Alcotest.test_case "nuclide_id_and_lfp" `Quick test_nuclide_id_and_lfp
  ; Alcotest.test_case "compile_fail_type_safety" `Quick test_compile_fail_type_safety
  ; QCheck_alcotest.to_alcotest qcheck_units_scaling_bilinear
  ; QCheck_alcotest.to_alcotest qcheck_zai_bijection
  ]
;;
