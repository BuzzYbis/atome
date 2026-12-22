(* SPDX-License-Identifier: MIT *)

(** Top-level Alcotest runner assembling the module-bounded Service A test suites. Each
    suite validates one clear library boundary (units, ENDF records, GENDF, ERRORR +
    covariances, SPH, collapse, bundle I/O + validation, and domain parallelism). *)

(* -------------------------------------------------------------------------- *)
(* - main section - *)
(* -------------------------------------------------------------------------- *)

let () =
  Alcotest.run
    "atome_service_a"
    [ "atome_units", Test_atome_units.suite
    ; "endf_records_and_mf", Test_endf.suite
    ; "gendf", Test_gendf.suite
    ; "errorr_and_covariance", Test_covariance.suite
    ; "sph_and_openmc", Test_sph.suite
    ; "collapse", Test_collapse.suite
    ; "subgroup", Test_subgroup.suite
    ; "bundle_io_and_validate", Test_bundle_io.suite
    ; "oxcaml_parallel", Test_par.suite
    ; "atg_compress", Test_atg_compress.suite
    ; "logging", Test_log.suite
    ]
;;
