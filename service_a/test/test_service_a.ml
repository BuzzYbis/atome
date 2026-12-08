let test_unit_add_and_sha256 () =
  let a = Atome_units.barn 1.5 in
  let b = Atome_units.barn 2.5 in
  let sum = Atome_units.add a b |> Atome_units.to_float in
  Alcotest.(check (float 1e-12)) "barn addition" 4.0 sum;
  let digest = Atome_bundle.sha256_hex "atome" in
  Alcotest.(check int) "sha256 hex length" 64 (String.length digest)
;;

let qcheck_add_commutative =
  QCheck.Test.make
    ~count:200
    ~name:"Atome_units.add commutativity"
    QCheck.(pair (float_range 0.0 1e6) (float_range 0.0 1e6))
    (fun (x, y) ->
      let bx = Atome_units.barn x in
      let by = Atome_units.barn y in
      let lhs = Atome_units.add bx by |> Atome_units.to_float in
      let rhs = Atome_units.add by bx |> Atome_units.to_float in
      Float.abs (lhs -. rhs) <= 1e-12 *. Float.max 1.0 (Float.abs lhs))
;;

let () =
  Alcotest.run
    "atome_service_a"
    [ ( "smoke"
      , [ Alcotest.test_case "unit_add_and_sha256" `Quick test_unit_add_and_sha256 ] )
    ; "properties", [ QCheck_alcotest.to_alcotest qcheck_add_commutative ]
    ]
;;
