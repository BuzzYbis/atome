open Atome_units
open Atome_endf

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

let test_nuclide_id_and_lfp () =
  (match Nuclide_id.make ~z:95 ~a:242 ~isomer:1 with
   | Ok id ->
     Alcotest.(check int) "Am-242m ZAI" 952421 (Nuclide_id.to_int id);
     Alcotest.(check string) "HDF5 group" "95_242_1" (Nuclide_id.to_hdf5_group id);
     Alcotest.(check bool) "not LFP" false (Nuclide_id.is_lfp id)
   | Error msg -> Alcotest.fail msg);
  (match Nuclide_id.make_lfp 9_900_001 with
   | Ok id ->
     Alcotest.(check bool) "is LFP" true (Nuclide_id.is_lfp id);
     Alcotest.(check string) "LFP HDF5 group" "lfp/9900001" (Nuclide_id.to_hdf5_group id)
   | Error msg -> Alcotest.fail msg);
  Alcotest.(check bool)
    "rejects Z=119"
    true
    (Result.is_error (Nuclide_id.make ~z:119 ~a:294 ~isomer:0))
;;

let cleanup_bundle_dir dir =
  let manifest_path = Filename.concat dir "manifest.json" in
  let h5_path = Filename.concat dir "bundle.h5" in
  (try Sys.remove manifest_path with
   | _ -> ());
  (try Sys.remove h5_path with
   | _ -> ());
  try Unix.rmdir dir with
  | _ -> ()
;;

let test_synthetic_bundles_and_hdf5_emit () =
  let b2g = Atome_bundle.Synthetic.make_two_group_analytic () in
  let becco = Atome_bundle.Synthetic.make_ecco33_smoke () in
  let bb10 = Atome_bundle.Synthetic.make_b10_absorber_test () in
  Alcotest.(check bool)
    "2g valid"
    true
    (Result.is_ok (Atome_bundle.Validate.validate_bundle b2g));
  Alcotest.(check bool)
    "ecco33 valid"
    true
    (Result.is_ok (Atome_bundle.Validate.validate_bundle becco));
  Alcotest.(check bool)
    "b10 valid"
    true
    (Result.is_ok (Atome_bundle.Validate.validate_bundle bb10));
  (* Verify B-10 capture (MT102) != nalpha (MT107) and absorption = capture + np + nalpha *)
  let b10 = bb10.nuclides.(0) in
  Alcotest.(check int) "B-10 ZAI" 50100 (Nuclide_id.to_int b10.zai);
  Alcotest.(check bool)
    "B-10 capture << nalpha"
    true
    (b10.sigma_inf.(4) < 1e-3 && b10.sigma_inf.(12) > 1.0);
  Alcotest.(check (float 1e-12))
    "B-10 absorption = capture + np + nalpha (g=0)"
    (b10.sigma_inf.(4) +. b10.sigma_inf.(10) +. b10.sigma_inf.(12))
    b10.sigma_inf.(2);
  let tmp_dir =
    Filename.concat (Filename.get_temp_dir_name ()) "atome_service_a_unit_bundle"
  in
  cleanup_bundle_dir tmp_dir;
  match Atome_bundle.Writer.write_bundle ~out_dir:tmp_dir b2g with
  | Error msg -> Alcotest.fail msg
  | Ok sha ->
    Alcotest.(check int) "bundle sha256 len" 64 (String.length sha);
    let manifest_path = Filename.concat tmp_dir "manifest.json" in
    let st = Unix.stat manifest_path in
    Alcotest.(check bool) "manifest < 10 KB" true (st.st_size < 10_240);
    let h5_path = Filename.concat tmp_dir "bundle.h5" in
    Alcotest.(check bool) "bundle.h5 non-empty" true ((Unix.stat h5_path).st_size > 0);
    cleanup_bundle_dir tmp_dir
;;

let read_all_file path =
  let ic = open_in_bin path in
  Fun.protect
    ~finally:(fun () -> close_in ic)
    (fun () ->
      let len = in_channel_length ic in
      really_input_string ic len)
;;

let contains_substring ~needle haystack =
  let n = String.length needle in
  let h = String.length haystack in
  let rec loop i =
    if i + n > h
    then false
    else if String.sub haystack i n = needle
    then true
    else loop (i + 1)
  in
  loop 0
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
      let err_msg = read_all_file tmp_err in
      Alcotest.(check bool) (label ^ " fails compilation") true (rc <> 0);
      Alcotest.(check bool)
        (label ^ " reports type error")
        true
        (contains_substring ~needle:"This expression has type" err_msg))
;;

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

(* ENDF/Fortran float fields: optional sign, digits with an optional '.', and an exponent
   written e/E/d/D or as a bare sign (1.234567+5), padded with blanks; about one in eight
   fields gets a junk character so the error paths are exercised too. *)
let gen_endf_float_field =
  let open QCheck.Gen in
  let digits lo hi = string_size ~gen:(char_range '0' '9') (int_range lo hi) in
  let* sign = oneof_list [ ""; "-"; "+" ] in
  let* int_part = digits 0 4 in
  let* frac = option (digits 0 16) in
  let* exp =
    oneof
      [ return ""
      ; map2 (fun s d -> s ^ d) (oneof_list [ "+"; "-" ]) (digits 1 3)
      ; map3
          (fun m s d -> m ^ s ^ d)
          (oneof_list [ "e"; "E"; "d"; "D" ])
          (oneof_list [ ""; "+"; "-" ])
          (digits 0 3)
      ]
  in
  let core =
    sign
    ^ int_part
    ^ (match frac with
       | None -> ""
       | Some f -> "." ^ f)
    ^ exp
  in
  let* core =
    oneof_weighted
      [ 7, return core
      ; ( 1
        , map2
            (fun pos c ->
              let k = if core = "" then 0 else pos mod (String.length core + 1) in
              String.sub core 0 k
              ^ String.make 1 c
              ^ String.sub core k (String.length core - k))
            nat
            (oneof_list [ ' '; '.'; 'x'; '_'; '\t'; '+'; 'e' ]) )
      ]
  in
  let* left = int_range 0 4 in
  let* right = int_range 0 2 in
  return (String.make left ' ' ^ core ^ String.make right ' ')
;;

let qcheck_endf_float_fast_path_matches_reference =
  QCheck.Test.make
    ~count:5000
    ~name:"parse_endf_float fast path = float_of_string reference (bitwise, same errors)"
    (QCheck.make ~print:(Printf.sprintf "%S") gen_endf_float_field)
    (fun raw ->
      match
        Endf_record.parse_endf_float raw, Endf_record.parse_endf_float_reference raw
      with
      | Ok a, Ok b -> Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)
      | Error a, Error b -> String.equal a b
      | _ -> false)
;;

let qcheck_endf_float_store_matches_parse =
  QCheck.Test.make
    ~count:3000
    ~name:"parse_endf_float_into stores exactly parse_endf_float's bits"
    (QCheck.make ~print:(Printf.sprintf "%S") gen_endf_float_field)
    (fun raw ->
      let dst = [| Float.nan; 7.0 |] in
      match
        Endf_record.parse_endf_float_into raw dst 1, Endf_record.parse_endf_float raw
      with
      | None, Ok v ->
        Int64.equal (Int64.bits_of_float dst.(1)) (Int64.bits_of_float v)
        && Float.is_nan dst.(0)
      | Some a, Error b -> String.equal a b && Float.equal dst.(1) 7.0
      | _ -> false)
;;

(* Tapes mixing 80-column cards (some with a CR), short cards, blank lines and cards whose
   MAT/MF/MT columns hold junk; the in-place scanner must match the per-line reference. *)
let gen_endf_tape =
  let open QCheck.Gen in
  let printable = char_range ' ' '~' in
  let num w =
    map
      (fun v -> Printf.sprintf "%*d" w v)
      (int_range 0 (int_of_float (10. ** float_of_int w) - 1))
  in
  let card =
    let* body = string_size ~gen:printable (return 66) in
    let* mat = oneof_weighted [ 9, num 4; 1, string_size ~gen:printable (return 4) ] in
    let* mf = num 2 in
    let* mt = num 3 in
    let* seq = num 5 in
    let* cr = oneof_weighted [ 4, return ""; 1, return "\r" ] in
    return (body ^ mat ^ mf ^ mt ^ seq ^ cr)
  in
  let line =
    oneof_weighted
      [ 8, card
      ; 1, string_size ~gen:printable (int_range 0 79)
      ; 1, string_size ~gen:(oneof_list [ ' '; '\t'; '\r' ]) (int_range 0 6)
      ]
  in
  let* lines = list_size (int_range 0 25) line in
  let* trailing = bool in
  return (String.concat "\n" lines ^ if trailing then "\n" else "")
;;

let reference_read_cards text =
  let rec loop acc = function
    | [] -> Ok (Array.of_list (List.rev acc))
    | line :: rest ->
      if String.trim line = ""
      then loop acc rest
      else (
        match Endf_record.parse_card line with
        | Ok c -> loop (c :: acc) rest
        | Error _ as e -> e)
  in
  loop [] (String.split_on_char '\n' text)
;;

let qcheck_read_cards_matches_line_reference =
  QCheck.Test.make
    ~count:2000
    ~name:"in-place read_cards = split-lines parse_card reference"
    (QCheck.make ~print:(Printf.sprintf "%S") gen_endf_tape)
    (fun text -> Endf_record.read_cards text = reference_read_cards text)
;;

let qcheck_read_tape_matches_read_cards =
  QCheck.Test.make
    ~count:2000
    ~name:"SoA read_tape + parse_cont_tape = read_cards + parse_cont"
    (QCheck.make ~print:(Printf.sprintf "%S") gen_endf_tape)
    (fun text ->
      match Endf_record.read_cards text, Endf_record.read_tape text with
      | Error e1, Error e2 -> e1 = e2
      | Ok cards, Ok tape ->
        let n = Array.length cards in
        n = Endf_record.tape_length tape
        &&
        let ok = ref true in
        for i = 0 to n - 1 do
          if !ok
          then
            if cards.(i).mat <> tape.mat.(i)
               || cards.(i).mf <> tape.mf.(i)
               || cards.(i).mt <> tape.mt.(i)
               || Endf_record.parse_cont cards.(i) <> Endf_record.parse_cont_tape tape i
            then ok := false
        done;
        !ok
      | _ -> false)
;;

let test_sym_eigen_large_150 () =
  let n = 150 in
  let a = Array.make (n * n) 0.0 in
  for i = 0 to n - 1 do
    for j = i to n - 1 do
      let v =
        if i = j
        then (0.04 *. Float.sin (float_of_int (i + 1))) +. 0.02
        else
          0.015
          *. Float.cos (float_of_int ((i * 7) + (j * 13)))
          /. float_of_int (1 + abs (i - j))
      in
      a.((i * n) + j) <- v;
      a.((j * n) + i) <- v
    done
  done;
  let w, v = Atome_bundle.Covariance.sym_eigen a n in
  let max_recon = ref 0.0 in
  for i = 0 to n - 1 do
    for j = i to n - 1 do
      let s = ref 0.0 in
      for k = 0 to n - 1 do
        s := !s +. (v.((i * n) + k) *. w.(k) *. v.((j * n) + k))
      done;
      max_recon := Float.max !max_recon (Float.abs (!s -. a.((i * n) + j)))
    done
  done;
  Alcotest.(check bool)
    (Printf.sprintf "sym_eigen 150x150 reconstruction err=%.3e < 1e-12" !max_recon)
    true
    (!max_recon < 1e-12);
  let cl = Atome_bundle.Covariance.psd_clip a n in
  let l = Atome_bundle.Covariance.lower_factor_of_square_root cl.sqrt_factor n in
  let llt_err = Atome_bundle.Covariance.max_abs_llt_error l cl.clipped n in
  Alcotest.(check bool)
    (Printf.sprintf "LQ 150x150 max |L L^T - C_clip|=%.3e < 1e-12" llt_err)
    true
    (llt_err < 1e-12)
;;

let find_fixture rel_path =
  let candidates =
    [ Filename.concat "fixtures" rel_path; Filename.concat "test/fixtures" rel_path ]
  in
  match List.find_opt Sys.file_exists candidates with
  | Some p -> p
  | None -> failwith ("fixture not found in sandbox: " ^ rel_path)
;;

let test_endf_float_and_mf1_458 () =
  let check_flt raw expected =
    match Endf_record.parse_endf_float raw with
    | Error msg -> Alcotest.fail msg
    | Ok v -> Alcotest.(check (float 1e-12)) raw expected v
  in
  check_flt " 1.234567+5" 1.234567e5;
  check_flt "-3.14159-10" (-3.14159e-10);
  check_flt "           " 0.0;
  match Mf1_mt458.parse_file (find_fixture "u235_mf1_458.endf") with
  | Error msg -> Alcotest.fail msg
  | Ok [ fe ] ->
    Alcotest.(check int) "U235 ZAI" 922350 (Nuclide_id.to_int fe.zai);
    (* CR-A13: E_nd (7.0e3 eV) is delayed-neutron energy, counted in kappa_decay *)
    let expected_prompt = 169.127e6 +. 4.79e6 +. 6.60e6 in
    let expected_decay = 7.0e3 +. 6.50e6 +. 6.33e6 in
    Alcotest.(check (float 1.0))
      "kappa_prompt eV (no Enu, no End)"
      expected_prompt
      (Units.to_float fe.kappa_prompt);
    Alcotest.(check (float 1.0))
      "kappa_decay eV (includes End)"
      expected_decay
      (Units.to_float fe.kappa_decay)
  | Ok _ -> Alcotest.fail "expected exactly 1 MF1/MT458 record"
;;

let test_mf8_decay_and_yields () =
  (match Mf8_mt457.parse_file (find_fixture "pu239_mf8_457.endf") with
   | Error msg -> Alcotest.fail msg
   | Ok [ pu239; am242m ] ->
     Alcotest.(check int) "Pu239 ZAI" 942390 (Nuclide_id.to_int pu239.zai);
     Alcotest.(check bool)
       "Pu239 SF lambda > 0"
       true
       (Units.to_float pu239.lambda_sf > 0.0);
     Alcotest.(check int) "Am242m ZAI" 952421 (Nuclide_id.to_int am242m.zai);
     Alcotest.(check int) "Am242m 2 modes" 2 (Array.length am242m.modes);
     let br_sum =
       Array.fold_left (fun a m -> a +. m.Mf8_mt457.branching_ratio) 0.0 am242m.modes
     in
     Alcotest.(check (float 1e-10)) "Am242m BR sum = 1" 1.0 br_sum
   | Ok _ -> Alcotest.fail "expected 2 MF8/MT457 records");
  (match
     ( Mf8_mt454_459.parse_file ~target_mt:454 (find_fixture "u235_mf8_454_459.endf")
     , Mf8_mt454_459.parse_file ~target_mt:459 (find_fixture "u235_mf8_454_459.endf") )
   with
   | Ok [ indep ], Ok [ cum ] ->
     Alcotest.(check int)
       "U235 2 yield energies"
       2
       (Array.length indep.incident_energies_ev);
     Alcotest.(check int) "U235 3 FP products" 3 (Array.length indep.product_zais);
     Alcotest.(check int) "I135 ZAI" 531350 cum.product_zais.(0);
     Alcotest.(check int) "Xe135 ZAI" 541350 cum.product_zais.(1);
     Alcotest.(check bool)
       "cum >= indep for Xe135"
       true
       (cum.yields.(1) > indep.yields.(1))
   | Error msg, _ | _, Error msg -> Alcotest.fail msg
   | Ok _, Ok _ -> Alcotest.fail "unexpected yield table count");
  (match Atome_endf.Mf8_mt457.classify_rtyp ~z:35 ~a:87 ~rtyp:10.0 ~rfs:0 with
   | Error _ -> ()
   | Ok _ -> Alcotest.fail "RTYP=10.0 must be rejected, not misclassified as beta-");
  let am242m_cards =
    [| { Atome_endf.Endf_record.f1 = " 9.524200+4"
       ; f2 = " 2.400000+2"
       ; f3 = "          0"
       ; f4 = "          0"
       ; f5 = "          0"
       ; f6 = "          0"
       ; mat = 9547
       ; mf = 1
       ; mt = 451
       }
     ; { Atome_endf.Endf_record.f1 = " 0.000000+0"
       ; f2 = " 0.000000+0"
       ; f3 = "          0"
       ; f4 = "          1"
       ; f5 = "          0"
       ; f6 = "          0"
       ; mat = 9547
       ; mf = 1
       ; mt = 451
       }
     ; { Atome_endf.Endf_record.f1 = " 9.524200+4"
       ; f2 = " 2.400000+2"
       ; f3 = "          0"
       ; f4 = "          0"
       ; f5 = "          0"
       ; f6 = "          0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
     ; { Atome_endf.Endf_record.f1 = " 0.000000+0"
       ; f2 = " 0.000000+0"
       ; f3 = "          0"
       ; f4 = "          0"
       ; f5 = "         18"
       ; f6 = "          0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
     ; { Atome_endf.Endf_record.f1 = " 1.700000+8"
       ; f2 = " 0.000000+0"
       ; f3 = " 1.000000+6"
       ; f4 = " 0.000000+0"
       ; f5 = " 5.000000+5"
       ; f6 = " 0.000000+0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
     ; { Atome_endf.Endf_record.f1 = " 7.000000+6"
       ; f2 = " 0.000000+0"
       ; f3 = " 6.000000+6"
       ; f4 = " 0.000000+0"
       ; f5 = " 6.000000+6"
       ; f6 = " 0.000000+0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
     ; { Atome_endf.Endf_record.f1 = " 8.000000+6"
       ; f2 = " 0.000000+0"
       ; f3 = " 1.970000+8"
       ; f4 = " 0.000000+0"
       ; f5 = " 2.050000+8"
       ; f6 = " 0.000000+0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
    |]
  in
  match Atome_endf.Mf1_mt458.parse_cards am242m_cards with
  | Ok [ fe ] ->
    Alcotest.(check int) "MF1/MT458 LISO=1 Am-242m ZAI" 952421 (Nuclide_id.to_int fe.zai)
  | _ -> Alcotest.fail "MF1/MT458 LISO=1 test failed"
;;

let test_gendf_subthreshold_nubar_no_sigf_division () =
  let open Atome_endf in
  let card f1 f2 f3 f4 f5 f6 mat mf mt seq =
    Printf.sprintf "%11s%11s%11s%11s%11s%11s%4d%2d%3d%5d" f1 f2 f3 f4 f5 f6 mat mf mt seq
  in
  let i11 n = Printf.sprintf "%11d" n in
  let z = " 0.000000+0" in
  let lines =
    [ Printf.sprintf "%-66s%4d%2d%3d%5d" "Sub-threshold nubar GENDF fixture" 1 0 0 1
    ; card " 9.223800+4" " 2.360000+2" (i11 0) (i11 1) (i11 (-1)) (i11 0) 9237 1 451 1
    ; card " 3.000000+2" z (i11 1) (i11 0) (i11 3) (i11 0) 9237 1 451 2
    ; card " 1.00000+10" " 1.000000+5" " 1.000000+7" z z z 9237 1 451 3
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 1 0 4
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 1 5
    ; card z z (i11 2) (i11 0) (i11 2) (i11 1) 9237 3 1 6
    ; card " 1.000000+0" " 1.000000+1" z z z z 9237 3 1 7
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 8
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 18 9
    ; card z z (i11 2) (i11 0) (i11 2) (i11 1) 9237 3 18 10
    ; card " 1.000000+0" " 1.000000-8" z z z z 9237 3 18 11
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 12
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 102 13
    ; card z z (i11 2) (i11 0) (i11 2) (i11 1) 9237 3 102 14
    ; card " 1.000000+0" " 1.000000+0" z z z z 9237 3 102 15
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 16
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 452 17
    ; card z z (i11 3) (i11 0) (i11 3) (i11 1) 9237 3 452 18
    ; card " 1.000000+0" " 2.390000+0" " 1.000000-8" z z z 9237 3 452 19
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 20
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 455 21
    ; card z z (i11 3) (i11 0) (i11 3) (i11 1) 9237 3 455 22
    ; card " 8.000000-2" " 4.000000-2" " 1.000000-8" z z z 9237 3 455 23
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 24
    ; card " 9.223800+4" " 2.360000+2" (i11 1) (i11 1) (i11 0) (i11 1) 9237 3 456 25
    ; card z z (i11 3) (i11 0) (i11 3) (i11 1) 9237 3 456 26
    ; card " 1.000000+0" " 2.350000+0" " 1.000000-8" z z z 9237 3 456 27
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 3 0 28
    ; card z z (i11 0) (i11 0) (i11 0) (i11 0) 9237 0 0 29
    ]
  in
  let s = String.concat "\n" lines ^ "\n" in
  match Gendf.parse_string ~warn:ignore s with
  | Error msg -> Alcotest.fail msg
  | Ok [ nuc ] ->
    Alcotest.(check (float 1e-12)) "nu_prompt not divided by sig_f" 2.35 nuc.nu_prompt.(0);
    Alcotest.(check (float 1e-12))
      "nu_delayed not divided by sig_f"
      0.04
      nuc.nu_delayed.(0);
    Alcotest.(check (float 1e-15))
      "sigma_inf[nu_fission] = nu_tot * sig_f"
      2.39e-8
      nuc.sigma_inf.(7)
  | Ok _ -> Alcotest.fail "expected single U-238 nuclide"
;;

let test_gendf_awr_and_n3n () =
  let open Atome_endf in
  match Gendf.parse_file (find_fixture "mini_4g.gendf") with
  | Error msg -> Alcotest.fail msg
  | Ok nucs ->
    let u235 =
      List.find (fun (n : Gendf.gendf_nuclide) -> Nuclide_id.to_int n.zai = 922350) nucs
    in
    let expected_amu = 233.0250 *. 1.00866491595 in
    Alcotest.(check (float 1e-9))
      "U235 mass uses AWR*mn [amu]"
      expected_amu
      u235.atomic_mass_amu;
    Alcotest.(check int)
      "rx_names includes n3n and inelastic (11 slots)"
      11
      (Array.length Gendf.rx_names);
    Alcotest.(check string) "slot 10 is inelastic" "inelastic" Gendf.rx_names.(10)
;;

let test_sph_fixed_point_absorbing_supercell () =
  let open Atome_bundle in
  (* 2-region absorbing model where smaller mu increases hom flux (multiplicative update
     cur_mu * ratio_mu diverges; fixed-point Selengut update converges cleanly). *)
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
  | Error msg -> Alcotest.fail msg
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

let test_gendf_parse_collapse_and_pipeline () =
  let gendf_path = find_fixture "mini_4g.gendf" in
  match Gendf.parse_file gendf_path with
  | Error msg -> Alcotest.fail msg
  | Ok nucs ->
    Alcotest.(check int) "3 GENDF nuclides (B10, Na23, U235)" 3 (List.length nucs);
    let b10 =
      List.find (fun (n : Gendf.gendf_nuclide) -> Nuclide_id.to_int n.zai = 50100) nucs
    in
    (* CR-X01: B-10 capture = MT102 only (tiny), nalpha = MT107 (large), absorption = sum *)
    Alcotest.(check bool)
      "B-10 MT102 capture << MT107 nalpha"
      true
      (b10.sigma_inf.((2 * 4) + 3) < 1.0 && b10.sigma_inf.((6 * 4) + 3) > 100.0);
    Alcotest.(check (float 1e-6))
      "B-10 absorption = capture + np + nalpha (g=3)"
      (b10.sigma_inf.((2 * 4) + 3)
       +. b10.sigma_inf.((5 * 4) + 3)
       +. b10.sigma_inf.((6 * 4) + 3))
      b10.sigma_inf.((1 * 4) + 3);
    let u235 =
      List.find (fun (n : Gendf.gendf_nuclide) -> Nuclide_id.to_int n.zai = 922350) nucs
    in
    Alcotest.(check int) "2 temps sorted" 2 (Array.length u235.temp_grid_k);
    Alcotest.(check (float 1e-6))
      "E_0 = 1e7 eV descending"
      1.0e7
      (Units.to_float u235.energy_bounds_ev.(0));
    Alcotest.(check (float 1e-12))
      "E_4 = 1e-5 eV"
      1.0e-5
      (Units.to_float u235.energy_bounds_ev.(4));
    let sum_chi = Array.fold_left ( +. ) 0.0 u235.chi_prompt in
    Alcotest.(check (float 1e-12)) "chi_prompt sums to 1" 1.0 sum_chi;
    (* CR-A01/CR-A02: MF6/MT18 IG=0 chi_prompt and MF5/MT455 8-family chi_delayed *)
    Alcotest.(check (float 1e-6)) "U235 chi_prompt[0] from IG=0" 0.35 u235.chi_prompt.(0);
    Alcotest.(check int) "U235 chi_delayed length 8*4" 32 (Array.length u235.chi_delayed);
    Alcotest.(check bool)
      "U235 chi_delayed differs from chi_prompt"
      true
      (Float.abs (u235.chi_delayed.(0) -. u235.chi_prompt.(0)) > 0.05);
    Alcotest.(check bool)
      "U235 delayed_lambda_s_inv parsed"
      true
      (Option.is_some u235.delayed_lambda_s_inv);
    Alcotest.(check bool)
      "U235 nu_delayed_per_family parsed"
      true
      (Option.is_some u235.nu_delayed_per_family);
    Alcotest.(check bool)
      "U235 inv_vel_s_per_cm converted (0.01 * s/m)"
      true
      (Option.is_some u235.inv_vel_s_per_cm);
    let expected_nu_p = [| 2.52; 2.46; 2.43; 2.414 |] in
    let expected_nu_d = [| 0.0165; 0.0162; 0.0160; 0.0158 |] in
    let expected_nuf = [| 2.5365 *. 1.3; 2.4762 *. 1.8; 2.4460 *. 3.5; 2.4298 *. 8.0 |] in
    for grp = 0 to 3 do
      Alcotest.(check (float 1e-9))
        (Printf.sprintf "U235 nu_prompt[%d]" grp)
        expected_nu_p.(grp)
        u235.nu_prompt.(grp);
      Alcotest.(check (float 1e-9))
        (Printf.sprintf "U235 nu_delayed[%d]" grp)
        expected_nu_d.(grp)
        u235.nu_delayed.(grp);
      Alcotest.(check (float 1e-6))
        (Printf.sprintf "U235 sigma_inf nu_fission[%d]" grp)
        expected_nuf.(grp)
        u235.sigma_inf.((7 * 4) + grp)
    done;
    (* Test full Pipeline.build_bundle with 4g->2g collapse + ENDF MF=1/8 + SPH + HDF5
       emit *)
    let cfg_path = find_fixture "build_config.json" in
    (match Atome_bundle.Pipeline.load_build_config_json cfg_path with
     | Error msg -> Alcotest.fail msg
     | Ok cfg ->
       let tmp_dir =
         Filename.concat (Filename.get_temp_dir_name ()) "atome_service_a_pipeline_e2e"
       in
       cleanup_bundle_dir tmp_dir;
       (match Atome_bundle.Pipeline.build_bundle ~out_dir:tmp_dir cfg with
        | Error msg -> Alcotest.fail msg
        | Ok sha ->
          Alcotest.(check int) "pipeline sha256 len" 64 (String.length sha);
          let h5_path = Filename.concat tmp_dir "bundle.h5" in
          let manifest_path = Filename.concat tmp_dir "manifest.json" in
          let mj = Yojson.Safe.from_file manifest_path in
          let runtime_h5_ver = Atome_bundle.Hdf5.libversion () in
          Alcotest.(check string)
            "manifest hdf5_version matches runtime H5get_libversion"
            runtime_h5_ver
            Yojson.Safe.Util.(member "hdf5_version" mj |> to_string);
          let prov_hash_1 =
            Yojson.Safe.Util.(member "sha256_provenance" mj |> to_string)
          in
          (* CR-A05: Provenance hash is path-independent and includes sph_json + config *)
          let cfg_copy = { cfg with sph_json = None } in
          let tmp_dir2 =
            Filename.concat
              (Filename.get_temp_dir_name ())
              "atome_service_a_pipeline_e2e_2"
          in
          cleanup_bundle_dir tmp_dir2;
          (match Atome_bundle.Pipeline.build_bundle ~out_dir:tmp_dir2 cfg_copy with
           | Error msg -> Alcotest.fail msg
           | Ok _ ->
             let mj2 = Yojson.Safe.from_file (Filename.concat tmp_dir2 "manifest.json") in
             let prov_hash_2 =
               Yojson.Safe.Util.(member "sha256_provenance" mj2 |> to_string)
             in
             Alcotest.(check bool)
               "sha256_provenance changes when sph_json omitted"
               true
               (prov_hash_1 <> prov_hash_2);
             cleanup_bundle_dir tmp_dir2);
          Atome_bundle.Hdf5.with_readonly_file h5_path (fun fid ->
            Alcotest.(check bool)
              "SPH dataset exists"
              true
              (Atome_bundle.Hdf5.exists fid "/macro_tables/csd_rod/sph_factors");
            let sph_csd =
              Atome_bundle.Hdf5.read_f64_flat fid "/macro_tables/csd_rod/sph_factors"
            in
            Alcotest.(check (float 1e-12)) "csd_rod mu[0]" 0.94 sph_csd.(0);
            Alcotest.(check (float 1e-12)) "csd_rod mu[1]" 0.88 sph_csd.(1);
            (* CR-A04: region-spectrum-weighted inv_velocity_s_per_cm differs by region in
               collapsed group 1 *)
            let iv =
              Atome_bundle.Hdf5.read_f64_flat fid "/metadata/inv_velocity_s_per_cm"
            in
            Alcotest.(check int) "inv_vel len = 2*2" 4 (Array.length iv);
            Alcotest.(check bool)
              "inv_vel[ic_mox, g=1] != inv_vel[csd_rod, g=1]"
              true
              (Float.abs (iv.(1) -. iv.(3)) > 1e-12);
            (* CR-A04: 23-group ANSI/ANS-5.1 decay heat *)
            let alpha_h =
              Atome_bundle.Hdf5.read_f64_flat fid "/metadata/decay_heat_ans51/alpha_h"
            in
            let lambda_h =
              Atome_bundle.Hdf5.read_f64_flat
                fid
                "/metadata/decay_heat_ans51/lambda_h_s_inv"
            in
            Alcotest.(check int) "23 ANS-5.1 decay heat groups" 23 (Array.length alpha_h);
            Alcotest.(check int) "23 ANS-5.1 lambda groups" 23 (Array.length lambda_h);
            Alcotest.(check (float 1e-10))
              "sum(alpha_h) = 1.0"
              1.0
              (Array.fold_left ( +. ) 0.0 alpha_h);
            (* CR-A04: kappa_capture_ev > 0 & transmutation_branching populated *)
            let kc_u235 =
              Atome_bundle.Hdf5.read_f64_flat
                fid
                "/nuclides/92_235_0/scalars/kappa_capture_ev"
            in
            Alcotest.(check bool) "U235 kappa_capture_ev > 0" true (kc_u235.(0) > 1.0e6);
            Alcotest.(check bool)
              "U235 transmutation_branching populated"
              true
              (Atome_bundle.Hdf5.exists
                 fid
                 "/nuclides/92_235_0/transmutation_branching/rx_id");
            (* CR-A02: real delayed spectra written *)
            let cd =
              Atome_bundle.Hdf5.read_f64_flat
                fid
                "/nuclides/92_235_0/fission_spectra/chi_delayed"
            in
            let cp =
              Atome_bundle.Hdf5.read_f64_flat
                fid
                "/nuclides/92_235_0/fission_spectra/chi_prompt"
            in
            Alcotest.(check bool)
              "bundle chi_delayed != chi_prompt"
              true
              (Float.abs (cd.(0) -. cp.(0)) > 1e-3));
          cleanup_bundle_dir tmp_dir))
;;

let test_pipeline_reject_missing_mt458_and_atomic_writer () =
  let open Atome_bundle in
  let cfg_path = find_fixture "build_config.json" in
  match Pipeline.load_build_config_json cfg_path with
  | Error msg -> Alcotest.fail msg
  | Ok cfg ->
    let bad_cfg = { cfg with mf1_mt458_files = [] } in
    let tmp_bad =
      Filename.concat (Filename.get_temp_dir_name ()) "atome_missing_mt458_test"
    in
    cleanup_bundle_dir tmp_bad;
    Alcotest.(check bool)
      "rejects fissile nuclide lacking MF1/MT458"
      true
      (Result.is_error (Pipeline.build_bundle ~out_dir:tmp_bad bad_cfg));
    Alcotest.(check bool)
      "no output dir left on pipeline error"
      false
      (Sys.file_exists tmp_bad);
    (* CR-A10: manifest > 64 KiB leaves NO partial bundle.h5 *)
    let b = Synthetic.make_two_group_analytic () in
    let huge_id = String.make 70_000 'x' in
    let b_huge = { b with meta = { b.meta with library_id = huge_id } } in
    let tmp_atomic =
      Filename.concat (Filename.get_temp_dir_name ()) "atome_atomic_writer_test"
    in
    cleanup_bundle_dir tmp_atomic;
    Alcotest.(check bool)
      "rejects > 64 KiB manifest"
      true
      (Result.is_error (Writer.write_bundle ~out_dir:tmp_atomic b_huge));
    Alcotest.(check bool)
      "no half-written bundle.h5 left behind"
      false
      (Sys.file_exists (Filename.concat tmp_atomic "bundle.h5"))
;;

let test_sf_only_and_transmutation_collapse () =
  let open Atome_bundle in
  (* Extra sf_yields bug: SF-only nuclide (ky=0, ne=0, ksf>0) writes sf_product_zais &
     sf_yields *)
  let b = Synthetic.make_two_group_analytic () in
  let u = b.Types.nuclides.(0) in
  let na = b.Types.nuclides.(1) in
  let sf_only =
    { na with
      zai = Synthetic.must_zai 96 244 0
    ; lambda_sf_s_inv = Units.s_inv 1.0e-11
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [| 531350; 541350 |]
        ; sf_yields = [| 0.03; 0.06 |]
        }
    }
  in
  let b_sf = { b with nuclides = [| u; sf_only |] } in
  let tmp_sf = Filename.concat (Filename.get_temp_dir_name ()) "atome_sf_only_test" in
  cleanup_bundle_dir tmp_sf;
  (match Writer.write_bundle ~out_dir:tmp_sf b_sf with
   | Error msg -> Alcotest.fail msg
   | Ok _ ->
     Hdf5.with_readonly_file (Filename.concat tmp_sf "bundle.h5") (fun fid ->
       Alcotest.(check bool)
         "SF-only sf_product_zais written when ky=0, ne=0"
         true
         (Hdf5.exists fid "/nuclides/96_244_0/fission_yields/sf_product_zais");
       let sf_y = Hdf5.read_f64_flat fid "/nuclides/96_244_0/fission_yields/sf_yields" in
       Alcotest.(check (float 1e-12)) "sf_yields[1]" 0.06 sf_y.(1));
     cleanup_bundle_dir tmp_sf);
  (* CR-A09: capture-rate-weighted isomeric ratios in Collapse & Result error on bad SPH *)
  let u_tb =
    { u with
      transmutation_branching =
        { rx_id = [| 0 |]; target_zais = [| 922360 |]; isomeric_ratios = [| 0.2; 0.8 |] }
    }
  in
  let b_tb = { b with nuclides = [| u_tb; na |] } in
  let flux = [| 1.0; 1.0 |] in
  (match
     Collapse.collapse_bundle
       ~target_bounds_ev:(Array.map Units.ev [| 1.964e7; 1.0e-5 |])
       ~flux_spectrum:flux
       b_tb
   with
   | Error msg -> Alcotest.fail msg
   | Ok c ->
     (* u.sigma_inf capture = [0.5; 2.0], flux = [1.0; 1.0] -> (0.2*0.5 +
        0.8*2.0)/(0.5+2.0) = 1.7/2.5 = 0.68 *)
     let iso = c.nuclides.(0).transmutation_branching.isomeric_ratios.(0) in
     Alcotest.(check (float 1e-12)) "capture-rate-weighted isomeric ratio = 0.68" 0.68 iso);
  let b_bad_sph = { b with sph_factors = [| "core", [| 1.0; 1.0; 1.0 |] |] } in
  Alcotest.(check bool)
    "collapse returns Error on SPH length mismatch (no failwith)"
    true
    (Result.is_error
       (Collapse.collapse_bundle
          ~target_bounds_ev:(Array.map Units.ev [| 1.964e7; 1.0e-5 |])
          ~flux_spectrum:flux
          b_bad_sph))
;;

let test_escape_xs_and_external_decks () =
  match Atome_bundle.Escape_xs.mean_chord_annular_cm ~r_in_cm:0.10 ~r_fo_cm:0.357 with
  | Error msg -> Alcotest.fail msg
  | Ok lbar ->
    Alcotest.(check bool) "mean chord > 0" true (lbar > 0.6 && lbar < 0.72);
    (match
       Atome_bundle.Escape_xs.compute_escape_xs
         ~bell_factor:1.20
         ~mean_chord_cm:[| lbar |]
         ~dancoff:[| 0.35; 0.40 |]
         ~n_groups:2
     with
     | Error msg -> Alcotest.fail msg
     | Ok exs ->
       Alcotest.(check bool)
         "sigma_e[0] > sigma_e[1]"
         true
         (exs.sigma_e_cm_inv.(0) > exs.sigma_e_cm_inv.(1));
       let deck =
         Atome_bundle.External_decks.emit_njoy2016_deck
           ~za:92235
           ~mat:9228
           ~library_name:"JEFF-3.3"
           ~temp_grid_k:[| 600.0; 1200.0; 1800.0 |]
           ~sigma0_grid_b:[| 1.0e10; 1.0e2; 10.0 |]
           ~energy_bounds_ev:[| 1.0e7; 1.0e5; 1.0e-5 |]
       in
       (* CR-A07: Card 8c for iwt=4, Card 9 per temperature (3 temps + 1 mat=0 = 4 '0/'
          lines), and 5 455 *)
       Alcotest.(check bool)
         "NJOY deck has Card 8c and 5 455 delayed chi"
         true
         (contains_substring ~needle:"0.10 0.0253 8.2085e5 1.40e6 /" deck
          && contains_substring ~needle:"5 455 'delayed chi'/" deck);
       let lines = String.split_on_char '\n' deck in
       let count_occ target =
         List.fold_left
           (fun acc l -> if String.trim l = target then acc + 1 else acc)
           0
           lines
       in
       Alcotest.(check int)
         "3 temperature blocks request 5 455"
         3
         (count_occ "5 455 'delayed chi'/");
       Alcotest.(check int) "3 temp 0/ + 1 mat 0/ inside groupr" 4 (count_occ "0/");
       let tmp_xml =
         Filename.concat (Filename.get_temp_dir_name ()) "atome_openmc_xml_test"
       in
       (match
          Atome_bundle.External_decks.emit_openmc_supercell_xml
            ~out_dir:tmp_xml
            ~energy_bounds_ev:[| 1.0e7; 1.0e5; 1.0e-5 |]
        with
        | Error msg -> Alcotest.fail msg
        | Ok () ->
          let mat_xml = read_all_file (Filename.concat tmp_xml "materials.xml") in
          Alcotest.(check bool)
            "materials.xml uses JEFF-3.3 C0 (no C12/C13)"
            true
            (contains_substring ~needle:"\"C0\"" mat_xml
             && (not (contains_substring ~needle:"\"C12\"" mat_xml))
             && not (contains_substring ~needle:"\"C13\"" mat_xml));
          List.iter
            (fun f ->
              try Sys.remove (Filename.concat tmp_xml f) with
              | _ -> ())
            [ "materials.xml"; "geometry.xml"; "settings.xml"; "tallies.xml" ];
          (try Unix.rmdir tmp_xml with
           | _ -> ());
          let ulist =
            Atome_bundle.External_decks.hex_lattice_universes
              ~n_rings:3
              ~univ_id:10
              ~corner_na_uid:(Some 11)
              ()
          in
          let toks =
            ulist
            |> String.split_on_char '\n'
            |> List.concat_map (String.split_on_char ' ')
            |> List.filter (fun s -> String.trim s <> "")
            |> Array.of_list
          in
          Alcotest.(check int) "R=3 hex_lattice has 37 tokens" 37 (Array.length toks);
          Alcotest.(check string) "center (0,0) at index 18" "10" toks.(18);
          let expected_corners = [ 0; 6; 9; 27; 30; 36 ] in
          let actual_corners =
            List.init (Array.length toks) Fun.id |> List.filter (fun i -> toks.(i) = "11")
          in
          Alcotest.(check (list int))
            "6 corners match OpenMC fill_lattice_y scanline indices"
            expected_corners
            actual_corners))
;;

let write_synthetic_openmc_v182
  ~h5_path
  ~n_realizations
  ~flux_cell0_asc
  ~flux_cell1_asc
  ?(energy_first = false)
  ()
  =
  let open Atome_bundle in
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

let test_openmc_v18_2_sph () =
  let open Atome_bundle in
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
      (* OpenMC stores volume-integrated V_m * phi_m! Volumes=[10.0; 2.0], so cell-avg
         [2.0; 4.0] & [1.0; 3.0] give OpenMC tallies [20.0; 40.0] & [2.0; 6.0]. *)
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
      | Error msg, _ | _, Error msg -> Alcotest.fail msg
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
         | Error msg -> Alcotest.fail msg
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
         | Error msg -> Alcotest.fail msg
         | Ok tbl2 ->
           let _, mu0 = tbl2.(0) in
           let _, mu1 = tbl2.(1) in
           Alcotest.(check (float 1e-12)) "mixed slow mu0" (12.0 /. 11.0) mu0.(1);
           Alcotest.(check (float 1e-12)) "mixed slow mu1" (6.0 /. 11.0) mu1.(1)));
  (* Empty thermal group leaves mu = 1.0 while fast group uses Selengut norm; negative
     flux fails. *)
  (match
     Sph.compute_sph_from_flux_ratios
       ~ref_flux:[| 2.0; 0.0; 1.0; 0.0 |]
       ~hom_flux:[| 4.0; 1.0; 3.0; 0.0 |]
       ~region_vols:[| 10.0; 2.0 |]
       ~n_groups:2
   with
   | Error msg -> Alcotest.fail ("empty group SPH failed: " ^ msg)
   | Ok mu ->
     let expected_norm = 46.0 /. 22.0 in
     Alcotest.(check (float 1e-12)) "populated g0 reg0" (0.5 *. expected_norm) mu.(0);
     Alcotest.(check (float 1e-12)) "empty g1 reg0 = 1.0" 1.0 mu.(1);
     Alcotest.(check (float 1e-12))
       "populated g0 reg1"
       (1.0 /. 3.0 *. expected_norm)
       mu.(2);
     Alcotest.(check (float 1e-12)) "empty g1 reg1 = 1.0" 1.0 mu.(3));
  Alcotest.(check bool)
    "negative flux rejected"
    true
    (Result.is_error
       (Sph.compute_sph_from_flux_ratios
          ~ref_flux:[| -1.0; 1.0 |]
          ~hom_flux:[| 1.0; 1.0 |]
          ~region_vols:[| 1.0 |]
          ~n_groups:2));
  (* Volume-weighted reaction-rate SPH: absorber flux rises via sodium gap streaming while
     absorption rate drops via spatial self-shielding -> mu_vw < 1.0, scale invariant,
     small rates < 1e-9*max fallback to 1.0, negatives rejected. *)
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
   | Error msg -> Alcotest.fail ("rate-ratio SPH failed: " ^ msg)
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
      | Error msg -> Alcotest.fail ("scaled rate-ratio SPH failed: " ^ msg)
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
  (* End-to-end HDF5 check for sph_vw_from_openmc_statepoint using synthetic tallies. *)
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
      | Error msg -> Alcotest.fail ("sph_vw_from_openmc_statepoint failed: " ^ msg)
      | Ok tbl ->
        let _, mu0 = tbl.(0) in
        let _, mu1 = tbl.(1) in
        Alcotest.(check (float 1e-12)) "hdf5 vw g0 reg0" 1.0 mu0.(0);
        Alcotest.(check (float 1e-12)) "hdf5 vw g1 reg0" (24.0 /. 22.0) mu0.(1);
        Alcotest.(check (float 1e-12)) "hdf5 vw g0 reg1" 1.0 mu1.(0);
        Alcotest.(check (float 1e-12)) "hdf5 vw g1 reg1" (24.0 /. 22.0) mu1.(1))
;;

let qcheck_five_service_a_invariants =
  QCheck.Test.make
    ~count:100
    ~name:"Service A 5 validation invariants & NJOY GROUPR closure"
    QCheck.(
      quad
        (float_range 6.5 20.0)
        (float_range 0.5 3.0)
        (float_range 0.1 1.5)
        (float_range 0.01 0.5))
    (fun (sig_t_g0, sig_c_g0, off_scatter, br1) ->
      let open Atome_bundle in
      let b = Synthetic.make_two_group_analytic () in
      let u = b.nuclides.(0) in
      let g = 2 in
      let sig_f_g0 = 2.0 in
      let sig_n2n_g0 = 0.2 in
      let sig_a_g0 = sig_c_g0 +. sig_f_g0 in
      let sig_t = [| sig_t_g0; u.Types.sigma_inf.(1) |] in
      let sig_a = [| sig_a_g0; u.Types.sigma_inf.(3) |] in
      let sig_n2n = [| sig_n2n_g0; 0.0 |] in
      let off = [| 0.0; 0.0; off_scatter; 0.0 |] in
      let s0 =
        Synthetic.build_s0_csr_with_groupr_closure
          ~g
          ~sig_t
          ~sig_a
          ~sig_n2n
          ~off_diag_dense:off
      in
      let sigma_inf = Array.copy u.Types.sigma_inf in
      sigma_inf.(0) <- sig_t_g0;
      sigma_inf.(2) <- sig_a_g0;
      sigma_inf.(4) <- sig_c_g0;
      sigma_inf.(6) <- sig_f_g0;
      sigma_inf.(8) <- sig_n2n_g0;
      sigma_inf.(14) <- 2.5 *. sig_f_g0;
      sigma_inf.(16) <- sig_a_g0 +. sig_n2n_g0;
      let br_norm = br1 /. (br1 +. 1.0) in
      let u' =
        { u with
          Types.sigma_inf
        ; scatter_l = [| s0; u.scatter_l.(1); u.scatter_l.(2); u.scatter_l.(3) |]
        ; decay_lambda_s_inv = Units.s_inv 1e-6
        ; decay_branching =
            { mode_id = [| 0; 2 |]
            ; target_zais = [| 932350; 902310 |]
            ; branching_ratios = [| br_norm; 1.0 -. br_norm |]
            }
        }
      in
      let b' = { b with nuclides = [| u'; b.nuclides.(1) |] } in
      Result.is_ok (Validate.validate_bundle b'))
;;

let qcheck_negative_validation_cases =
  QCheck.Test.make
    ~count:100
    ~name:
      "Negative invariants rejected (bounds, chi!=1, f<=0, dup ZAI, neg diag, unsafe \
       region)"
    QCheck.(
      quad
        (float_range 0.1 5.0)
        (float_range 0.05 0.5)
        (float_range (-2.0) 0.0)
        (float_range 1.01 2.0))
    (fun (e_delta, chi_err, bad_f, bad_dancoff) ->
      let open Atome_bundle in
      let b = Synthetic.make_two_group_analytic () in
      let u = b.nuclides.(0) in
      (* 1. Unordered energy bounds *)
      let bad_eb = Array.copy b.meta.energy_bounds_ev in
      bad_eb.(1) <- Units.ev (Units.to_float bad_eb.(0) +. e_delta);
      let r1 =
        Result.is_error
          (Validate.validate_bundle
             { b with meta = { b.meta with energy_bounds_ev = bad_eb } })
      in
      (* 2. sum(chi_prompt) != 1 *)
      let bad_chi = Array.copy u.chi_prompt in
      bad_chi.(0) <- bad_chi.(0) +. chi_err;
      let r2 =
        Result.is_error
          (Validate.validate_bundle
             { b with nuclides = [| { u with chi_prompt = bad_chi }; b.nuclides.(1) |] })
      in
      (* 3. f_factors <= 0 *)
      let bad_ff = Array.copy u.f_factors in
      bad_ff.(0) <- bad_f;
      let r3 =
        Result.is_error
          (Validate.validate_bundle
             { b with nuclides = [| { u with f_factors = bad_ff }; b.nuclides.(1) |] })
      in
      (* 4. Duplicate ZAIs *)
      let r4 =
        Result.is_error (Validate.validate_bundle { b with nuclides = [| u; u |] })
      in
      (* 5. Negative implied GROUPR diagonal (huge off-diagonal scatter) *)
      let big_off = Array.copy u.scatter_l.(0).values in
      let huge_s0 =
        { (u.scatter_l.(0)) with values = Array.map (fun v -> v +. 100.0) big_off }
      in
      let r5 =
        Result.is_error
          (Validate.validate_bundle
             { b with
               nuclides =
                 [| { u with
                      scatter_l =
                        [| huge_s0; u.scatter_l.(1); u.scatter_l.(2); u.scatter_l.(3) |]
                    }
                  ; b.nuclides.(1)
                 |]
             })
      in
      (* 6. Dancoff outside [0,1] & unsafe region_id *)
      let bad_dc = Array.make 2 bad_dancoff in
      let r6 =
        Result.is_error
          (Validate.validate_bundle
             { b with escape_xs = { b.escape_xs with dancoff = bad_dc } })
      in
      let r7 =
        Result.is_error
          (Validate.validate_bundle
             { b with meta = { b.meta with region_ids = [| "../bad" |] } })
      in
      r1 && r2 && r3 && r4 && r5 && r6 && r7)
;;

let test_ecco33_steel_self_shielding () =
  let open Atome_bundle in
  let b = Synthetic.make_ecco33_smoke () in
  (match Validate.validate_bundle b with
   | Ok () -> ()
   | Error msg -> Alcotest.fail ("ecco33 steel bundle invalid: " ^ msg));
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

let test_schema_v15_pin_recon_and_tier1_decks () =
  let open Atome_bundle in
  let b = Synthetic.make_spx_v15_ecco33 () in
  (match Validate.validate_bundle b with
   | Ok () -> ()
   | Error msg -> Alcotest.fail ("spx v1.5 bundle invalid: " ^ msg));
  (* Negative validation: mean != 1.0 or unknown region rejected *)
  let bad_mean = { b with pin_form_factors = [| "ic_mox", Array.make 271 1.05 |] } in
  Alcotest.(check bool)
    "non-unit mean pin_form_factors rejected"
    true
    (Result.is_error (Validate.validate_bundle bad_mean));
  let bad_reg =
    { b with pin_form_factors = [| "nonexistent_reg", Array.make 91 1.0 |] }
  in
  Alcotest.(check bool)
    "unknown region pin_form_factors rejected"
    true
    (Result.is_error (Validate.validate_bundle bad_reg));
  let tmp_v15 = Filename.concat (Filename.get_temp_dir_name ()) "atome_spx_v15_test" in
  cleanup_bundle_dir tmp_v15;
  (match Writer.write_bundle ~out_dir:tmp_v15 b with
   | Error msg -> Alcotest.fail ("write spx v1.5 failed: " ^ msg)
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
     cleanup_bundle_dir tmp_v15);
  (* Pin form factor extraction from synthetic OpenMC statepoint (271 bins) *)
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
      | Error msg -> Alcotest.fail ("pin form extraction failed: " ^ msg)
      | Ok ff ->
        Alcotest.(check int) "extracted 271 pin factors" 271 (Array.length ff);
        let m = Array.fold_left ( +. ) 0.0 ff /. 271.0 in
        Alcotest.(check (float 1e-12)) "extracted pin factors mean = 1.0" 1.0 m);
  (* Tier 1 OpenMC XML decks: exact pin lattices + transversal column + SCP+DIMEP
     color-set *)
  let t1_dir = Filename.concat (Filename.get_temp_dir_name ()) "atome_tier1_xml_test" in
  match
    External_decks.emit_openmc_tier1_decks
      ~out_dir:t1_dir
      ~energy_bounds_ev:Synthetic.ecco33_bounds_ev
  with
  | Error msg -> Alcotest.fail msg
  | Ok () ->
    let mox_geom = read_all_file (Filename.concat t1_dir "mox_271/geometry.xml") in
    let mox_mat = read_all_file (Filename.concat t1_dir "mox_271/materials.xml") in
    let mox_tal = read_all_file (Filename.concat t1_dir "mox_271/tallies.xml") in
    let scp_geom = read_all_file (Filename.concat t1_dir "scp_31/geometry.xml") in
    let scp_set = read_all_file (Filename.concat t1_dir "scp_31/settings.xml") in
    let cs_geom =
      read_all_file (Filename.concat t1_dir "scp_dimep_colorset/geometry.xml")
    in
    let cs_hom_geom =
      read_all_file (Filename.concat t1_dir "scp_dimep_colorset_hom/geometry.xml")
    in
    let tr_geom =
      read_all_file (Filename.concat t1_dir "transversal_column/geometry.xml")
    in
    Alcotest.(check bool)
      "Tier 1 OpenMC XMLs contain hex_lattice, distribcell, 9.35 duct, C0, fixed-source \
       scp_31, het+hom DIMEP color-set, transversal column"
      true
      (contains_substring ~needle:"<hex_lattice" mox_geom
       && contains_substring ~needle:"coeffs=\"0.0 0.0 9.35\"" mox_geom
       && contains_substring ~needle:"\"C0\"" mox_mat
       && (not (contains_substring ~needle:"\"C12\"" mox_mat))
       && contains_substring ~needle:"type=\"distribcell\"" mox_tal
       && contains_substring ~needle:"n_rings=\"4\"" scp_geom
       && contains_substring ~needle:"<run_mode>fixed source</run_mode>" scp_set
       && (not (contains_substring ~needle:"<inactive>" scp_set))
       && contains_substring ~needle:"id=\"150\"" cs_geom
       && contains_substring ~needle:"material=\"10\"" cs_hom_geom
       && contains_substring ~needle:"Fig. 6.20" tr_geom)
;;

(* ---- M8c: NJOY ERRORR covariances (schema 2.0.0) ---- *)

let count_lines_equal deck target =
  List.fold_left
    (fun acc l -> if String.trim l = target then acc + 1 else acc)
    0
    (String.split_on_char '\n' deck)
;;

let test_errorr_deck () =
  let open Atome_bundle in
  let bounds = [| 1.0e7; 1.0e5; 1.0e3; 1.0; 1.0e-5 |] in
  let temps = [| 600.0; 1200.0 |] in
  let s0 = [| 1.0e10; 1.0e2; 10.0 |] in
  let plain =
    External_decks.emit_njoy2016_deck
      ~za:92235
      ~mat:9228
      ~library_name:"JEFF-3.3"
      ~temp_grid_k:temps
      ~sigma0_grid_b:s0
      ~energy_bounds_ev:bounds
  in
  (* G+1 = 5 bounds fill a line: the closing '/' must stay on that line, otherwise it
     would end the next list-directed read (the iwt=4 weight card). *)
  Alcotest.(check int)
    "no lone '/' line in the GROUPR deck"
    0
    (count_lines_equal plain "/");
  let errorr mfcovs =
    External_decks.emit_njoy2016_errorr_deck
      ~za:92235
      ~mat:9228
      ~library_name:"JEFF-3.3"
      ~temp_grid_k:temps
      ~sigma0_grid_b:s0
      ~energy_bounds_ev:bounds
      ~mfcovs
  in
  match errorr [ 33; 31; 35 ] with
  | Error msg -> Alcotest.fail msg
  | Ok deck ->
    let groupr_part = String.sub plain 0 (String.length plain - String.length "stop\n") in
    Alcotest.(check bool)
      "ERRORR deck starts with the unchanged GROUPR deck"
      true
      (String.length deck > String.length groupr_part
       && String.sub deck 0 (String.length groupr_part) = groupr_part);
    Alcotest.(check int) "three errorr runs" 3 (count_lines_equal deck "errorr");
    Alcotest.(check int) "one stop" 1 (count_lines_equal deck "stop");
    Alcotest.(check bool)
      "deck ends with stop"
      true
      (String.ends_with ~suffix:"\nstop\n" deck);
    List.iter
      (fun card -> Alcotest.(check int) ("card " ^ card) 1 (count_lines_equal deck card))
      [ "-21 0 25 31 0 0 /"
      ; "-21 0 25 32 0 0 /"
      ; "-21 0 25 33 0 0 /"
      ; "0 33 /"
      ; "0 31 /"
      ; "0 35 1 1 -1 2.0e6 /"
      ];
    Alcotest.(check int)
      "matd ign=1 iwt=4 relative"
      3
      (count_lines_equal deck "9228 1 4 1 1 /");
    Alcotest.(check int)
      "tempin = first GROUPR temperature"
      3
      (count_lines_equal deck "0 600 /");
    Alcotest.(check int) "ngn card per run (+ GROUPR)" 4 (count_lines_equal deck "4 /");
    Alcotest.(check int)
      "iwt=4 weight card per run (+ GROUPR)"
      4
      (count_lines_equal deck "0.10 0.0253 8.2085e5 1.40e6 /");
    Alcotest.(check int)
      "no lone '/' line in the ERRORR deck"
      0
      (count_lines_equal deck "/");
    (match errorr [ 33 ] with
     | Ok d -> Alcotest.(check int) "mfcov subset" 1 (count_lines_equal d "errorr")
     | Error msg -> Alcotest.fail msg);
    List.iter
      (fun (label, mfcovs) ->
        Alcotest.(check bool) label true (Result.is_error (errorr mfcovs)))
      [ "no mfcov rejected", []
      ; "mfcov 34 rejected", [ 34 ]
      ; "duplicate rejected", [ 33; 33 ]
      ];
    (* Non-actinides (za < 90000) have no MF3/MT18 on tape 24: GROUPR must not request
       nubar / delayed-chi cards 452/455/456 for Na-23. *)
    (match
       External_decks.emit_njoy2016_errorr_deck
         ~za:11023
         ~mat:1125
         ~library_name:"JEFF-3.3"
         ~temp_grid_k:temps
         ~sigma0_grid_b:s0
         ~energy_bounds_ev:bounds
         ~mfcovs:[ 33 ]
     with
     | Error msg -> Alcotest.fail msg
     | Ok na_deck ->
       Alcotest.(check bool)
         "Na-23 keeps 3/, 6/, 3 259"
         true
         (contains_substring ~needle:" 3/\n" na_deck
          && contains_substring ~needle:" 6/\n" na_deck
          && contains_substring ~needle:" 3 259 '1/v'/\n" na_deck);
       List.iter
         (fun forbidden ->
           Alcotest.(check bool)
             ("Na-23 omits " ^ forbidden)
             false
             (contains_substring ~needle:forbidden na_deck))
         [ "3 452"; "3 455"; "3 456"; "5 455" ])
;;

let test_errorr_parser_fixture () =
  match Errorr.parse_file (find_fixture "errorr_mini_4g.tape") with
  | Error msg -> Alcotest.fail msg
  | Ok (t : Errorr.tape) ->
    Alcotest.(check int) "ZA" 92235 t.za;
    Alcotest.(check int) "MAT" 9228 t.mat;
    Alcotest.(check (float 1e-9)) "AWR" 233.025 t.awr;
    Alcotest.(check (float 1e-9)) "TEMPIN" 600.0 t.temp_k;
    Alcotest.(check int) "NGN" 4 t.num_groups;
    Alcotest.(check (array (float 1e-12)))
      "bounds reversed to descending"
      [| 1.0e7; 1.0e5; 1.0e3; 1.0; 1.0e-5 |]
      t.energy_bounds_ev;
    Alcotest.(check (list int)) "MF3 MTs" [ 2; 18; 102; 456 ] (List.map fst t.xs_by_mt);
    Alcotest.(check (array (float 1e-12)))
      "MF3/MT2 reversed (group 0 = highest energy)"
      [| 4.0; 11.0; 11.8; 15.0 |]
      (List.assoc 2 t.xs_by_mt);
    Alcotest.(check (option (array (float 1e-12))))
      "MF5/MT18 chi reversed"
      (Some [| 0.75; 0.25; 1.0e-3; 1.0e-6 |])
      t.chi;
    Alcotest.(check (list (pair int int)))
      "blocks (MF35/MT18 -> 1018), other-material partner dropped"
      [ 2, 2; 2, 18; 2, 102; 18, 18; 18, 102; 102, 102; 456, 456; 1018, 1018 ]
      (List.map (fun (b : Errorr.cov_block) -> b.mt, b.mt1) t.blocks);
    Alcotest.(check int) "other-material partners counted" 1 t.other_material_blocks;
    Alcotest.(check int) "one warning" 1 (List.length t.warnings);
    let block mt mt1 =
      (List.find (fun (b : Errorr.cov_block) -> b.mt = mt && b.mt1 = mt1) t.blocks).matrix
    in
    let at m g g' = m.((g * 4) + g') in
    let b2 = block 2 2 in
    Alcotest.(check (float 1e-15)) "NJOY (4,4) -> Atome (0,0)" 1.6e-3 (at b2 0 0);
    Alcotest.(check (float 1e-15)) "NJOY (2,4) -> Atome (2,0)" 5.0e-5 (at b2 2 0);
    Alcotest.(check (float 1e-15)) "NJOY (4,2) -> Atome (0,2)" 5.0e-5 (at b2 0 2);
    Alcotest.(check (array (float 0.0)))
      "omitted row IG=1 (Atome group 3) is zero"
      (Array.make 4 0.0)
      (Array.sub b2 12 4);
    let b18_102 = block 18 102 in
    Alcotest.(check (float 1e-15)) "cross (18 g0, 102 g1)" 5.0e-5 (at b18_102 0 1);
    Alcotest.(check (float 1e-15)) "cross (18 g1, 102 g1)" 1.5e-4 (at b18_102 1 1);
    Alcotest.(check (float 0.0)) "cross (18 g1, 102 g0) absent" 0.0 (at b18_102 1 0);
    let chi = block 1018 1018 in
    Alcotest.(check (float 1e-15)) "chi row IG=2, column IG2=1" 2.0e-3 (at chi 2 3);
    Alcotest.(check (float 0.0)) "chi row IG=1 omitted (asymmetric)" 0.0 (at chi 3 2);
    (* Negative cases *)
    Alcotest.(check bool)
      "empty tape rejected"
      true
      (Result.is_error (Errorr.parse_string ""));
    Alcotest.(check bool)
      "GENDF tape rejected (MF1/MT451 layout differs)"
      true
      (Result.is_error (Errorr.parse_file (find_fixture "mini_4g.gendf")));
    let text = read_all_file (find_fixture "errorr_mini_4g.tape") in
    let lines = String.split_on_char '\n' text in
    let keep n = String.concat "\n" (List.filteri (fun i _ -> i < n) lines) in
    Alcotest.(check bool)
      "matrix not closed by row IG=NGN rejected"
      true
      (Result.is_error (Errorr.parse_string (keep 29)));
    let swap_ngn =
      String.concat
        "\n"
        (List.map
           (fun l ->
             if String.length l = 80
                && String.sub l 66 9 = "922833  2"
                && String.sub l 33 11 = "          2"
             then String.sub l 0 55 ^ "          5" ^ String.sub l 66 14
             else l)
           lines)
    in
    Alcotest.(check bool)
      "partner NGN != MF1 NGN rejected"
      true
      (Result.is_error (Errorr.parse_string swap_ngn))
;;

let parse_fixture_tape () =
  match Errorr.parse_file (find_fixture "errorr_mini_4g.tape") with
  | Ok t -> t
  | Error msg -> Alcotest.fail msg
;;

let test_covariance_assembly () =
  let open Atome_bundle in
  let t = parse_fixture_tape () in
  let bounds = [| 1.0e7; 1.0e5; 1.0e3; 1.0; 1.0e-5 |] in
  (match
     Covariance.covariances_of_tapes
       ~energy_bounds_ev:bounds
       ~nuclide_zais:[ 110230; 922350 ]
       [ "fixture", t ]
   with
   | Error msg -> Alcotest.fail msg
   | Ok (covs, logs) ->
     Alcotest.(check int) "one nuclide" 1 (Array.length covs);
     Alcotest.(check bool) "logs report the clip" true (List.length logs >= 2);
     let c = covs.(0) in
     Alcotest.(check int) "ZAI 922350" 922350 (Nuclide_id.to_int c.zai);
     Alcotest.(check (array int))
       "reaction order 2, 18, 102, nubar 456 (no 452), chi"
       [| 2; 18; 102; 456; 1018 |]
       c.reactions;
     let g = 4 in
     let n = 20 in
     Alcotest.(check int) "N*N rel_cov" (n * n) (Array.length c.rel_cov);
     let cov r g1 r' g2 = c.rel_cov.((((r * g) + g1) * n) + (r' * g) + g2) in
     (* the non-chi blocks are PSD and stay unchanged by the clip *)
     Alcotest.(check (float 1e-15)) "MT2 g0 variance" 1.6e-3 (cov 0 0 0 0);
     Alcotest.(check (float 1e-15)) "cross MT18 g0 x MT102 g1" 5.0e-5 (cov 1 0 2 1);
     Alcotest.(check (float 1e-15)) "mirror MT102 g1 x MT18 g0" 5.0e-5 (cov 2 1 1 0);
     Alcotest.(check (float 1e-15)) "cross MT2 g0 x MT102 g0" (-2.0e-5) (cov 0 0 2 0);
     Alcotest.(check (float 1e-15)) "rank-1 nubar block" 1.0e-4 (cov 3 0 3 3);
     Alcotest.(check (float 0.0)) "no MT2 x chi correlation" 0.0 (cov 0 0 4 1);
     Alcotest.(check bool)
       "non-PSD chi block was clipped"
       true
       (c.clip_frobenius_rel > 1e-4 && c.clip_frobenius_rel < 1.0);
     let max_diag = ref 0.0 in
     for i = 0 to n - 1 do
       max_diag := Float.max !max_diag c.rel_cov.((i * n) + i);
       Alcotest.(check bool) "diag >= 0" true (c.rel_cov.((i * n) + i) >= 0.0);
       for j = 0 to n - 1 do
         Alcotest.(check (float 0.0))
           "exactly symmetric"
           c.rel_cov.((i * n) + j)
           c.rel_cov.((j * n) + i);
         if j > i
         then
           Alcotest.(check (float 0.0))
             "factor lower-triangular"
             0.0
             c.factor.((i * n) + j)
       done
     done;
     Alcotest.(check bool)
       "L L^T = rel_cov"
       true
       (Covariance.max_abs_llt_error c.factor c.rel_cov n <= 1e-12 *. !max_diag);
     let w, _ = Covariance.jacobi_eigen c.rel_cov n in
     Alcotest.(check bool)
       "clipped matrix PSD"
       true
       (Array.for_all (fun x -> x >= -1e-15) w));
  (* tape ZAI must be a bundle nuclide; NGN and bounds must match the bundle *)
  Alcotest.(check bool)
    "ZAI outside the bundle rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:bounds
          ~nuclide_zais:[ 110230 ]
          [ "fixture", t ]));
  Alcotest.(check bool)
    "bound mismatch rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:[| 1.0e7; 1.0e5; 2.0e3; 1.0; 1.0e-5 |]
          ~nuclide_zais:[ 922350 ]
          [ "fixture", t ]));
  Alcotest.(check bool)
    "group count mismatch rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:[| 1.0e7; 1.0e3; 1.0e-5 |]
          ~nuclide_zais:[ 922350 ]
          [ "fixture", t ]));
  Alcotest.(check bool)
    "duplicate block across tapes rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:bounds
          ~nuclide_zais:[ 922350 ]
          [ "a", t; "b", t ]));
  let neg_var =
    { t with
      blocks =
        List.map
          (fun (b : Errorr.cov_block) ->
            if b.mt = 2 && b.mt1 = 2
            then
              { b with
                matrix = Array.mapi (fun k v -> if k = 0 then -1.0e-3 else v) b.matrix
              }
            else b)
          t.blocks
    }
  in
  Alcotest.(check bool)
    "negative variance rejected"
    true
    (Result.is_error
       (Covariance.covariances_of_tapes
          ~energy_bounds_ev:bounds
          ~nuclide_zais:[ 922350 ]
          [ "neg", neg_var ]))
;;

let test_covariance_bundle_v20_round_trip () =
  let open Atome_bundle in
  let cfg_path = find_fixture "build_config_cov.json" in
  match Pipeline.load_build_config_json cfg_path with
  | Error msg -> Alcotest.fail msg
  | Ok cfg ->
    Alcotest.(check int) "errorr_files loaded" 1 (List.length cfg.errorr_files);
    let tmp_dir = Filename.concat (Filename.get_temp_dir_name ()) "atome_cov_v20_test" in
    cleanup_bundle_dir tmp_dir;
    (match Pipeline.build_bundle ~out_dir:tmp_dir cfg with
     | Error msg -> Alcotest.fail msg
     | Ok _ ->
       let mj = Yojson.Safe.from_file (Filename.concat tmp_dir "manifest.json") in
       Alcotest.(check string)
         "schema_version 2.0.0"
         "2.0.0"
         Yojson.Safe.Util.(member "schema_version" mj |> to_string);
       Alcotest.(check (list int))
         "manifest uq_covariance_zais"
         [ 922350 ]
         Yojson.Safe.Util.(member "uq_covariance_zais" mj |> to_list |> List.map to_int);
       let prov = Yojson.Safe.Util.(member "sha256_provenance" mj |> to_string) in
       Hdf5.with_readonly_file (Filename.concat tmp_dir "bundle.h5") (fun fid ->
         let p = "/uq/covariances/92_235_0" in
         List.iter
           (fun d ->
             Alcotest.(check bool) (p ^ d ^ " exists") true (Hdf5.exists fid (p ^ d)))
           [ "/zai"; "/reactions"; "/rel_cov"; "/factor"; "/clip_frobenius_rel" ];
         Alcotest.(check (array int64))
           "zai"
           [| 922350L |]
           (Hdf5.read_i64_flat fid (p ^ "/zai"));
         Alcotest.(check (array int64))
           "reactions"
           [| 2L; 18L; 102L; 456L; 1018L |]
           (Hdf5.read_i64_flat fid (p ^ "/reactions"));
         let dims, rel_cov = Hdf5.read_f64_shaped fid (p ^ "/rel_cov") in
         Alcotest.(check (array int)) "rel_cov dims N x N" [| 20; 20 |] dims;
         let fdims, factor = Hdf5.read_f64_shaped fid (p ^ "/factor") in
         Alcotest.(check (array int)) "factor dims N x N" [| 20; 20 |] fdims;
         let cdims, clip = Hdf5.read_f64_shaped fid (p ^ "/clip_frobenius_rel") in
         Alcotest.(check (array int)) "clip dims [1]" [| 1 |] cdims;
         Alcotest.(check (float 1e-15)) "rel_cov MT2 g0 variance" 1.6e-3 rel_cov.(0);
         Alcotest.(check bool) "clip > 0" true (clip.(0) > 0.0);
         Alcotest.(check bool)
           "stored L L^T = stored rel_cov"
           true
           (Covariance.max_abs_llt_error factor rel_cov 20 <= 1e-15));
       (* the ERRORR tapes are hashed into the provenance (role "errorr") *)
       let tmp_dir2 = tmp_dir ^ "_noerrorr" in
       cleanup_bundle_dir tmp_dir2;
       (match Pipeline.build_bundle ~out_dir:tmp_dir2 { cfg with errorr_files = [] } with
        | Error msg -> Alcotest.fail msg
        | Ok _ ->
          let mj2 = Yojson.Safe.from_file (Filename.concat tmp_dir2 "manifest.json") in
          Alcotest.(check string)
            "without covariances the schema stays 1.0.0"
            "1.0.0"
            Yojson.Safe.Util.(member "schema_version" mj2 |> to_string);
          Alcotest.(check bool)
            "no uq_covariance_zais without covariances"
            true
            (Yojson.Safe.Util.member "uq_covariance_zais" mj2 = `Null);
          Alcotest.(check bool)
            "provenance includes the ERRORR tapes"
            true
            (prov <> Yojson.Safe.Util.(member "sha256_provenance" mj2 |> to_string));
          cleanup_bundle_dir tmp_dir2);
       cleanup_bundle_dir tmp_dir);
    (* covariances live on the GENDF grid: a collapsing configuration is rejected *)
    let tmp_bad =
      Filename.concat (Filename.get_temp_dir_name ()) "atome_cov_collapse_test"
    in
    cleanup_bundle_dir tmp_bad;
    Alcotest.(check bool)
      "errorr_files + collapse rejected"
      true
      (Result.is_error
         (Pipeline.build_bundle
            ~out_dir:tmp_bad
            { cfg with
              target_bounds_ev = Some (Array.map Units.ev [| 1.0e7; 1.0e5; 1.0e-5 |])
            ; flux_spectrum = Some [| 0.45; 0.30; 0.15; 0.10 |]
            }));
    Alcotest.(check bool) "no bundle left behind" false (Sys.file_exists tmp_bad)
;;

let test_covariance_validation_and_collapse () =
  let open Atome_bundle in
  let b = Synthetic.make_two_group_analytic () in
  let g = 2 in
  let u235 = b.nuclides.(0).zai in
  (* 1 reaction x 2 groups: C = [[4e-4, 1e-4]; [1e-4, 9e-4]] *)
  let rel_cov = [| 4.0e-4; 1.0e-4; 1.0e-4; 9.0e-4 |] in
  let l11 = Float.sqrt 4.0e-4 in
  let l21 = 1.0e-4 /. l11 in
  let factor = [| l11; 0.0; l21; Float.sqrt (9.0e-4 -. (l21 *. l21)) |] in
  let cov : Types.nuclide_covariance =
    { zai = u235
    ; reactions = [| 18 |]
    ; n_groups = g
    ; rel_cov
    ; factor
    ; clip_frobenius_rel = 0.0
    }
  in
  let with_cov c = { b with covariances = [| c |] } in
  Alcotest.(check bool)
    "valid covariance bundle"
    true
    (Result.is_ok (Validate.validate_bundle (with_cov cov)));
  let rejected label c =
    Alcotest.(check bool)
      label
      true
      (Result.is_error (Validate.validate_bundle (with_cov c)))
  in
  rejected
    "asymmetric rel_cov"
    { cov with rel_cov = [| 4.0e-4; 1.0e-4; 2.0e-4; 9.0e-4 |] };
  rejected
    "negative variance"
    { cov with rel_cov = [| -4.0e-4; 1.0e-4; 1.0e-4; 9.0e-4 |] };
  rejected
    "upper-triangular entry in factor"
    { cov with factor = [| l11; 1.0e-6; l21; 0.03 |] };
  rejected "non-finite factor" { cov with factor = [| l11; 0.0; Float.nan; 0.03 |] };
  rejected "wrong group count" { cov with n_groups = 3 };
  rejected "shape mismatch" { cov with reactions = [| 18; 102 |] };
  rejected "duplicate reactions" { cov with reactions = [| 18; 18 |]; n_groups = 1 };
  rejected "negative clip" { cov with clip_frobenius_rel = -1.0 };
  rejected "ZAI not in the bundle" { cov with zai = Synthetic.must_zai 94 239 0 };
  Alcotest.(check bool)
    "duplicate ZAI rejected"
    true
    (Result.is_error (Validate.validate_bundle { b with covariances = [| cov; cov |] }));
  Alcotest.(check bool)
    "collapse refuses covariances"
    true
    (Result.is_error
       (Collapse.collapse_bundle
          ~target_bounds_ev:(Array.map Units.ev [| 1.964e7; 1.0e-5 |])
          ~flux_spectrum:[| 1.0; 1.0 |]
          (with_cov cov)));
  (* writer: schema 2.0.0 for this bundle, 1.0.0 for the plain one *)
  let tmp = Filename.concat (Filename.get_temp_dir_name ()) "atome_cov_writer_test" in
  cleanup_bundle_dir tmp;
  (match Writer.write_bundle ~out_dir:tmp (with_cov cov) with
   | Error msg -> Alcotest.fail msg
   | Ok _ ->
     let mj = Yojson.Safe.from_file (Filename.concat tmp "manifest.json") in
     Alcotest.(check string)
       "schema 2.0.0"
       "2.0.0"
       Yojson.Safe.Util.(member "schema_version" mj |> to_string);
     Hdf5.with_readonly_file (Filename.concat tmp "bundle.h5") (fun fid ->
       let dims, f = Hdf5.read_f64_shaped fid "/uq/covariances/92_235_0/factor" in
       Alcotest.(check (array int)) "factor dims" [| 2; 2 |] dims;
       Alcotest.(check (array (float 0.0))) "factor values" factor f));
  cleanup_bundle_dir tmp;
  match Writer.write_bundle ~out_dir:tmp b with
  | Error msg -> Alcotest.fail msg
  | Ok _ ->
    let mj = Yojson.Safe.from_file (Filename.concat tmp "manifest.json") in
    Alcotest.(check string)
      "plain bundle stays 1.0.0"
      "1.0.0"
      Yojson.Safe.Util.(member "schema_version" mj |> to_string);
    cleanup_bundle_dir tmp
;;

(* Random symmetric matrices of order 1..12 with entries in [-1, 1]. *)
let gen_sym_matrix =
  let open QCheck.Gen in
  let* n = int_range 1 12 in
  let* a = array_size (return (n * n)) (float_range (-1.0) 1.0) in
  return
    ( n
    , Array.init (n * n) (fun k ->
        let i = k / n in
        let j = k mod n in
        if i <= j then a.(k) else a.((j * n) + i)) )
;;

(* PSD matrices B B^T with B of order n x k, k in 1..n (rank-deficient when k < n). *)
let gen_psd_matrix =
  let open QCheck.Gen in
  let* n = int_range 1 12 in
  let* k = int_range 1 n in
  let* b = array_size (return (n * k)) (float_range (-1.0) 1.0) in
  return
    ( n
    , Array.init (n * n) (fun idx ->
        let i = idx / n in
        let j = idx mod n in
        let s = ref 0.0 in
        for m = 0 to k - 1 do
          s := !s +. (b.((i * k) + m) *. b.((j * k) + m))
        done;
        !s) )
;;

let print_matrix (n, a) =
  Printf.sprintf
    "n=%d [%s]"
    n
    (String.concat "; " (Array.to_list (Array.map (Printf.sprintf "%.17g") a)))
;;

let max_abs a = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0.0 a

let qcheck_jacobi_eigen_reconstructs =
  QCheck.Test.make
    ~count:300
    ~name:"Jacobi eigen-decomposition: V diag(w) V^T = A, V^T V = I"
    (QCheck.make ~print:print_matrix gen_sym_matrix)
    (fun (n, a) ->
       let w, v = Atome_bundle.Covariance.jacobi_eigen a n in
       let ok = ref true in
       for i = 0 to n - 1 do
         for j = 0 to n - 1 do
           let r = ref 0.0 in
           let o = ref 0.0 in
           for k = 0 to n - 1 do
             r := !r +. (v.((i * n) + k) *. w.(k) *. v.((j * n) + k));
             o := !o +. (v.((k * n) + i) *. v.((k * n) + j))
           done;
           if Float.abs (!r -. a.((i * n) + j)) > 1e-12 *. Float.max 1.0 (max_abs a)
              || Float.abs (!o -. if i = j then 1.0 else 0.0) > 1e-12
           then ok := false
         done
       done;
       !ok)
;;

let qcheck_psd_clip_is_psd =
  QCheck.Test.make
    ~count:300
    ~name:"PSD clip: symmetric PSD result, non-negative diagonal, Frobenius delta >= 0"
    (QCheck.make ~print:print_matrix gen_sym_matrix)
    (fun (n, a) ->
       let module C = Atome_bundle.Covariance in
       let cl = C.psd_clip a n in
       let w, _ = C.jacobi_eigen cl.clipped n in
       let scale = Float.max 1.0 (C.frobenius a) in
       let sym = ref true in
       for i = 0 to n - 1 do
         if cl.clipped.((i * n) + i) < 0.0 then sym := false;
         for j = 0 to n - 1 do
           if cl.clipped.((i * n) + j) <> cl.clipped.((j * n) + i) then sym := false
         done
       done;
       !sym
       && Array.for_all (fun x -> x >= -1e-12 *. scale) w
       && Float.is_finite cl.frobenius_rel
       && cl.frobenius_rel >= 0.0
       && (cl.n_negative > 0 || cl.frobenius_rel < 1e-12))
;;

let qcheck_psd_clip_keeps_psd =
  QCheck.Test.make
    ~count:300
    ~name:"PSD clip leaves PSD inputs unchanged within 1e-12"
    (QCheck.make ~print:print_matrix gen_psd_matrix)
    (fun (n, a) ->
       let cl = Atome_bundle.Covariance.psd_clip a n in
       let d = ref 0.0 in
       Array.iteri (fun k x -> d := Float.max !d (Float.abs (x -. a.(k)))) cl.clipped;
       !d <= 1e-12 *. Float.max 1.0 (max_abs a) && cl.frobenius_rel <= 1e-12)
;;

let qcheck_factor_reproduces_clip =
  QCheck.Test.make
    ~count:300
    ~name:"lower-triangular factor: L L^T = C_clip (clipped random and PSD inputs)"
    (QCheck.make
       ~print:print_matrix
       (QCheck.Gen.oneof [ gen_sym_matrix; gen_psd_matrix ]))
    (fun (n, a) ->
      let module C = Atome_bundle.Covariance in
      let cl = C.psd_clip a n in
      let f = C.factor_of_clip cl n in
      let lower = ref true in
      for i = 0 to n - 1 do
        for j = i + 1 to n - 1 do
          if f.l.((i * n) + j) <> 0.0 then lower := false
        done
      done;
      let err = C.max_abs_llt_error f.l cl.clipped n in
      let qr = C.lower_factor_of_square_root cl.sqrt_factor n in
      let tol = 1e-12 *. Float.max 1.0 (C.max_diagonal cl.clipped n) in
      !lower
      && err = f.llt_max_abs_err
      && err <= tol
      && C.max_abs_llt_error qr cl.clipped n <= tol)
;;

(* Portable worker functions for the [Par] tests (top level, no captured mutable state). *)
let par_busy_square (x : string) =
  let n = int_of_string x in
  let acc = ref 0 in
  for i = 1 to n mod 7 * 20_000 do
    acc := (!acc + i) land 0xffff
  done;
  ignore (Sys.opaque_identity !acc);
  n * n
;;

let par_fail_on_13 (x : string) = if x = "13" then failwith "boom 13" else String.length x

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

let par_parse_fixture_gendf (path : string) = Gendf.parse_file ~warn:ignore path

let test_par_gendf_matches_sequential () =
  let path = find_fixture "mini_4g.gendf" in
  let xs = Iarray.of_list (List.init 6 (fun _ -> path)) in
  let par, () =
    Atome_bundle.Par.map_with_main ~domains:4 par_parse_fixture_gendf xs ~main:ignore
  in
  let seq = Gendf.parse_file ~warn:ignore path in
  Array.iter
    (fun r ->
      match r, seq with
      | Ok (Ok a), Ok b -> Alcotest.(check bool) "parallel parse = sequential" true (a = b)
      | _ -> Alcotest.fail "fixture parse failed")
    par
;;

let test_sph_driver_normalization () =
  let open Atome_bundle in
  let tbl : Sph.sph_table =
    [| "scp_abs", [| 0.80; 0.70; 0.60 |]
     ; "ic_mox", [| 0.98; 0.95; 0.80 |]
     ; "dimep_dil", [| 1.02; 1.01; 0.96 |]
    |]
  in
  match Sph.normalize_sph_to_region ~norm_region:"ic_mox" tbl with
  | Error msg -> Alcotest.fail ("normalize_sph_to_region failed: " ^ msg)
  | Ok out ->
    Alcotest.(check int) "omits driver region" 2 (Array.length out);
    Alcotest.(check string) "first region scp_abs" "scp_abs" (fst out.(0));
    Alcotest.(check string) "second region dimep_dil" "dimep_dil" (fst out.(1));
    let scp_mu = snd out.(0) in
    let dim_mu = snd out.(1) in
    Alcotest.(check (float 1e-12)) "scp_abs g0 ratio" (0.80 /. 0.98) scp_mu.(0);
    Alcotest.(check (float 1e-12)) "scp_abs g2 ratio" (0.60 /. 0.80) scp_mu.(2);
    Alcotest.(check (float 1e-12)) "dimep_dil g2 ratio" (0.96 /. 0.80) dim_mu.(2);
    Alcotest.(check bool)
      "missing norm region rejected"
      true
      (Result.is_error (Sph.normalize_sph_to_region ~norm_region:"oc_mox" tbl))
;;

let test_slowing_down_spectrum_collapse () =
  let open Atome_bundle in
  let b = Synthetic.make_spx_v15_ecco33 () in
  match Collapse.solve_slowing_down_spectrum ~temp_k:900.0 b with
  | Error msg -> Alcotest.fail ("solve_slowing_down_spectrum failed: " ^ msg)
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
     | Error msg -> Alcotest.fail ("collapse with slowing-down spectrum failed: " ^ msg)
     | Ok c ->
       Alcotest.(check int) "collapsed to 2G" 3 (Array.length c.meta.energy_bounds_ev))
;;

let test_multiregion_collapse_and_region_nuclides_roundtrip () =
  let open Atome_units in
  let open Atome_bundle in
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
  (* Fissile Pu-239 with incident-energy-dependent chi_matrix *)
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
  (* Resonant Fe-56 scatterer with strong elastic dip across fine groups and P1 scatter *)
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
    | Error msg -> Alcotest.fail ("solve_multiregion_slowing_down_spectra: " ^ msg)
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
    | Error msg -> Alcotest.fail ("collapse_bundle_multiregion: " ^ msg)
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
  (* Distinct region spectra yield distinct collapsed Fe-56 total XS in coarse group 0 *)
  Alcotest.(check bool)
    "ic_mox and steel_refl Fe-56 sigma_inf differ"
    true
    (Float.abs (ic_nucs.(1).sigma_inf.(0) -. sr_nucs.(1).sigma_inf.(0)) > 1e-4);
  (* Incident-energy chi_matrix shifts Pu-239 chi_prompt away from column 0 alone (0.90 in
     gc=0) *)
  Alcotest.(check bool)
    "chi_prompt incorporates lower-energy fissions via chi_matrix"
    true
    (ic_nucs.(0).chi_prompt.(1) > 0.25 && ic_nucs.(0).chi_prompt.(0) < 0.85);
  (* Exact harmonic D_G = <D(hf)>_phi identity via f_p1 on ic_mox (gc = 0) *)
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
  (* Reaction-rate conservation (< 0.05%) for nu*Sigma_f, Sigma_a, and off-diagonal
     downscatter in ic_mox *)
  let rx_c =
    match Collapse.resolve_rx_indices ~fn_name:"test_mr" collapsed with
    | Ok rx -> rx
    | Error msg -> Alcotest.fail msg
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
  (* Write to HDF5 and verify /region_nuclides/ exists & validates *)
  let tmp_dir =
    Filename.concat (Filename.get_temp_dir_name ()) "atome_multireg_collapse_test"
  in
  cleanup_bundle_dir tmp_dir;
  match Writer.write_bundle ~out_dir:tmp_dir collapsed with
  | Error msg -> Alcotest.fail ("Writer.write_bundle failed: " ^ msg)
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
    cleanup_bundle_dir tmp_dir
;;

let () =
  Alcotest.run
    "atome_service_a"
    [ ( "unit_and_bundle"
      , [ Alcotest.test_case "unit_mul_and_sha256" `Quick test_unit_mul_and_sha256
        ; Alcotest.test_case "nuclide_id_and_lfp" `Quick test_nuclide_id_and_lfp
        ; Alcotest.test_case
            "synthetic_bundles_and_hdf5_emit"
            `Quick
            test_synthetic_bundles_and_hdf5_emit
        ; Alcotest.test_case
            "ecco33_steel_self_shielding"
            `Quick
            test_ecco33_steel_self_shielding
        ; Alcotest.test_case
            "compile_fail_type_safety"
            `Quick
            test_compile_fail_type_safety
        ; Alcotest.test_case "endf_float_and_mf1_458" `Quick test_endf_float_and_mf1_458
        ; Alcotest.test_case "mf8_decay_and_yields" `Quick test_mf8_decay_and_yields
        ; Alcotest.test_case
            "gendf_parse_collapse_and_pipeline"
            `Quick
            test_gendf_parse_collapse_and_pipeline
        ; Alcotest.test_case
            "pipeline_reject_missing_mt458_and_atomic_writer"
            `Quick
            test_pipeline_reject_missing_mt458_and_atomic_writer
        ; Alcotest.test_case
            "sf_only_and_transmutation_collapse"
            `Quick
            test_sf_only_and_transmutation_collapse
        ; Alcotest.test_case
            "escape_xs_and_external_decks"
            `Quick
            test_escape_xs_and_external_decks
        ; Alcotest.test_case "openmc_v18_2_sph" `Quick test_openmc_v18_2_sph
        ; Alcotest.test_case "gendf_awr_and_n3n" `Quick test_gendf_awr_and_n3n
        ; Alcotest.test_case
            "gendf_subthreshold_nubar_no_sigf_division"
            `Quick
            test_gendf_subthreshold_nubar_no_sigf_division
        ; Alcotest.test_case
            "sph_fixed_point_absorbing_supercell"
            `Quick
            test_sph_fixed_point_absorbing_supercell
        ; Alcotest.test_case
            "schema_v15_pin_recon_and_tier1_decks"
            `Quick
            test_schema_v15_pin_recon_and_tier1_decks
        ; Alcotest.test_case "errorr_deck" `Quick test_errorr_deck
        ; Alcotest.test_case "errorr_parser_fixture" `Quick test_errorr_parser_fixture
        ; Alcotest.test_case "covariance_assembly" `Quick test_covariance_assembly
        ; Alcotest.test_case
            "covariance_bundle_v20_round_trip"
            `Quick
            test_covariance_bundle_v20_round_trip
        ; Alcotest.test_case
            "covariance_validation_and_collapse"
            `Quick
            test_covariance_validation_and_collapse
        ; Alcotest.test_case "sym_eigen_large_150" `Quick test_sym_eigen_large_150
        ; Alcotest.test_case
            "sph_driver_normalization"
            `Quick
            test_sph_driver_normalization
        ; Alcotest.test_case
            "slowing_down_spectrum_collapse"
            `Quick
            test_slowing_down_spectrum_collapse
        ; Alcotest.test_case
            "multiregion_collapse_and_region_nuclides_roundtrip"
            `Quick
            test_multiregion_collapse_and_region_nuclides_roundtrip
        ] )
    ; ( "properties"
      , [ QCheck_alcotest.to_alcotest qcheck_units_scaling_bilinear
        ; QCheck_alcotest.to_alcotest qcheck_zai_bijection
        ; QCheck_alcotest.to_alcotest qcheck_five_service_a_invariants
        ; QCheck_alcotest.to_alcotest qcheck_negative_validation_cases
        ; QCheck_alcotest.to_alcotest qcheck_endf_float_fast_path_matches_reference
        ; QCheck_alcotest.to_alcotest qcheck_read_cards_matches_line_reference
        ; QCheck_alcotest.to_alcotest qcheck_read_tape_matches_read_cards
        ; QCheck_alcotest.to_alcotest qcheck_endf_float_store_matches_parse
        ; QCheck_alcotest.to_alcotest qcheck_jacobi_eigen_reconstructs
        ; QCheck_alcotest.to_alcotest qcheck_psd_clip_is_psd
        ; QCheck_alcotest.to_alcotest qcheck_psd_clip_keeps_psd
        ; QCheck_alcotest.to_alcotest qcheck_factor_reproduces_clip
        ] )
    ; ( "oxcaml_parallel"
      , [ Alcotest.test_case
            "par_map_deterministic_and_exceptions"
            `Quick
            test_par_map_deterministic_and_exceptions
        ; Alcotest.test_case
            "par_gendf_matches_sequential"
            `Quick
            test_par_gendf_matches_sequential
        ] )
    ]
;;
