(* SPDX-License-Identifier: MIT *)

(** Concurrency tests bounded to [Atome_bundle.Par]: verifies deterministic index-ordered
    [map_with_main] results, exception capture, and parallel [Gendf] parsing equivalence
    against sequential execution. *)

open Atome_endf

(* - internal helpers section - *)

(* Top-level portable workers (no captured mutable state). *)
let par_busy_square (x : string) =
  let n = int_of_string x in
  let mutable acc = 0 in
  for i = 1 to n mod 7 * 20_000 do
    acc <- (acc + i) land 0xffff
  done;
  ignore (Sys.opaque_identity acc);
  n * n
;;

let par_fail_on_13 (x : string) = if x = "13" then failwith "boom 13" else String.length x
let par_parse_fixture_gendf (path : string) = Gendf.parse_file ~log:Atome_log.noop path

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(** Verifies domain work-sharing matches sequential results in order, isolates per-item
    exceptions into [Error exn], and re-raises [main ()] exceptions after joining workers. *)
let test_par_map_deterministic_and_exceptions () =
  let inputs = List.init 97 string_of_int in
  let xs = Iarray.of_list inputs in
  let res, main_v =
    Atome_bundle.Par.map_with_main ~domains:4 par_busy_square xs ~main:(fun () -> 42)
  in
  Alcotest.(check int) "main result" 42 main_v;
  Array.iteri
    (fun i r ->
      match r with
      | Ok v -> Alcotest.(check int) (Printf.sprintf "item %d in order" i) (i * i) v
      | Error e -> Alcotest.fail (Printexc.to_string e))
    res;
  let seq, () =
    Atome_bundle.Par.map_with_main ~domains:1 par_busy_square xs ~main:ignore
  in
  Alcotest.(check bool) "domains=1 equals parallel" true (seq = res);
  let res2, () =
    Atome_bundle.Par.map_with_main ~domains:3 par_fail_on_13 xs ~main:ignore
  in
  (match res2.(13) with
   | Error (Failure m) -> Alcotest.(check string) "captured exception" "boom 13" m
   | _ -> Alcotest.fail "exception of item 13 not captured");
  Alcotest.(check bool)
    "other items unaffected"
    true
    (res2.(12) = Ok 2 && res2.(14) = Ok 2);
  match
    Atome_bundle.Par.map_with_main ~domains:4 par_busy_square xs ~main:(fun () ->
      failwith "main failed")
  with
  | _ -> Alcotest.fail "main exception swallowed"
  | exception Failure m ->
    Alcotest.(check string) "main exception re-raised" "main failed" m
;;

(** Verifies parallel multi-domain GENDF file parsing produces identical results to
    sequential parsing. *)
let test_par_gendf_matches_sequential () =
  let path = Test_support.find_fixture "mini_4g.gendf" in
  let xs = Iarray.of_list (List.init 6 (fun _ -> path)) in
  let par, () =
    Atome_bundle.Par.map_with_main ~domains:4 par_parse_fixture_gendf xs ~main:ignore
  in
  let seq = Gendf.parse_file ~log:Atome_log.noop path in
  Array.iter
    (fun r ->
      match r, seq with
      | Ok (Ok a), Ok b -> Alcotest.(check bool) "parallel parse = sequential" true (a = b)
      | _ -> Alcotest.fail "fixture parse failed")
    par
;;

let suite =
  [ Alcotest.test_case
      "par_map_deterministic_and_exceptions"
      `Quick
      test_par_map_deterministic_and_exceptions
  ; Alcotest.test_case
      "par_gendf_matches_sequential"
      `Quick
      test_par_gendf_matches_sequential
  ]
;;
