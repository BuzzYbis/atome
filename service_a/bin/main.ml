let () =
  let xs = Atome_units.barn 1.0 in
  Printf.printf
    "atome_service_a %s (ready, sample_xs=%.1f b)\n"
    Atome_bundle.version
    (Atome_units.to_float xs)
;;
