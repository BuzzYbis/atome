(* SPDX-License-Identifier: MIT *)

(** Unit and property tests bounded to [Atome_endf]:
    - [Endf_record] (float fast path vs reference, in-place [read_cards], SoA [read_tape])
    - [Mf1_mt458] (prompt and decay fission energy release)
    - [Mf8_mt457] (radioactive decay modes, RTYP digit chains, SF decay constants)
    - [Mf8_mt454_459] (independent/cumulative fission product yields) *)

open Atome_units
open Atome_endf

(* - internal helpers section - *)

(* ENDF/Fortran float fields: optional sign, digits with an optional '.', and an exponent
   written e/E/d/D or as a bare sign (1.234567+5), padded with blanks; ~1 in 8 fields
   injects an invalid character so fallback and error paths are also covered. *)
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

(* -------------------------------------------------------------------------- *)
(* - tests section - *)
(* -------------------------------------------------------------------------- *)

(** Fast float path must match [parse_endf_float_reference] bit-for-bit on IEEE 754
    binary64 representation and produce identical error strings on malformed inputs. *)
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
      | Error a, Error b -> a = b
      | _ -> false)
;;

(** [parse_endf_float_into] writes the same bits to slot [k] without disturbing adjacent
    slots or mutating on error. *)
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
      | Some a, Error b -> a = b && Float.equal dst.(1) 7.0
      | _ -> false)
;;

(* Synthetic ENDF tapes mixing 80-column cards (some with CR), short cards, blank lines,
   and cards with junk MAT/MF/MT columns to test edge compatibility across parsers. *)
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

(** Verifies [read_cards] equals splitting lines and calling [parse_card]. *)
let qcheck_read_cards_matches_line_reference =
  QCheck.Test.make
    ~count:2000
    ~name:"in-place read_cards = split-lines parse_card reference"
    (QCheck.make ~print:(Printf.sprintf "%S") gen_endf_tape)
    (fun text -> Endf_record.read_cards text = reference_read_cards text)
;;

(** Verifies [read_tape] + [parse_cont_tape] matches [read_cards] + [parse_cont] across
    both valid cards and malformed MAT/MF/MT errors. *)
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
        let mutable ok = true in
        for i = 0 to n - 1 do
          if ok
          then
            if cards.(i).mat <> tape.mat.(i)
               || cards.(i).mf <> tape.mf.(i)
               || cards.(i).mt <> tape.mt.(i)
               || Endf_record.parse_cont cards.(i) <> Endf_record.parse_cont_tape tape i
            then ok <- false
        done;
        ok
      | _ -> false)
;;

(** Verifies ENDF float exponent shorthands and MF1/MT458 prompt/decay kappa sums
    (specifically, delayed neutron energy E_nd goes to [kappa_decay]). *)
let test_endf_float_and_mf1_458 () =
  let check_flt raw expected =
    match Endf_record.parse_endf_float raw with
    | Error err -> Alcotest.fail (Atome_error.Endf_record.to_string err)
    | Ok v -> Alcotest.(check (float 1e-12)) raw expected v
  in
  check_flt " 1.234567+5" 1.234567e5;
  check_flt "-3.14159-10" (-3.14159e-10);
  check_flt "           " 0.0;
  match Mf1_mt458.parse_file (Test_support.find_fixture "u235_mf1_458.endf") with
  | Error err -> Alcotest.fail (Atome_error.Mf1_mt458.to_string err)
  | Ok [ fe ] ->
    Alcotest.(check int) "U235 ZAI" 922350 (Nuclide_id.to_int fe.zai);
    (* E_nd (7.0e3 eV) is delayed-neutron energy, counted in kappa_decay *)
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

(** Verifies MF8/MT457 decay modes & branching normalization, MF8/MT454/459 independent vs
    cumulative fission product yields, RTYP=10 rejection, and MF1/MT451 LISO isomer
    lookup. *)
let test_mf8_decay_and_yields () =
  (match Mf8_mt457.parse_file (Test_support.find_fixture "pu239_mf8_457.endf") with
   | Error err -> Alcotest.fail (Atome_error.Mf8_mt457.to_string err)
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
     ( Mf8_mt454_459.parse_file
         ~target_mt:454
         (Test_support.find_fixture "u235_mf8_454_459.endf")
     , Mf8_mt454_459.parse_file
         ~target_mt:459
         (Test_support.find_fixture "u235_mf8_454_459.endf") )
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
   | Error err, _ | _, Error err ->
     Alcotest.fail (Atome_error.Mf8_mt454_459.to_string err)
   | Ok _, Ok _ -> Alcotest.fail "unexpected yield table count");
  (match Mf8_mt457.classify_rtyp ~z:35 ~a:87 ~rtyp:10.0 ~rfs:0 with
   | Error (Atome_error.Mf8_mt457.Unsupported_primary_code { code = 10; _ }) -> ()
   | _ -> Alcotest.fail "RTYP=10.0 must be rejected with Unsupported_primary_code");
  let am242m_cards =
    [| { Endf_record.f1 = " 9.524200+4"
       ; f2 = " 2.400000+2"
       ; f3 = "          0"
       ; f4 = "          0"
       ; f5 = "          0"
       ; f6 = "          0"
       ; mat = 9547
       ; mf = 1
       ; mt = 451
       }
     ; { Endf_record.f1 = " 0.000000+0"
       ; f2 = " 0.000000+0"
       ; f3 = "          0"
       ; f4 = "          1"
       ; f5 = "          0"
       ; f6 = "          0"
       ; mat = 9547
       ; mf = 1
       ; mt = 451
       }
     ; { Endf_record.f1 = " 9.524200+4"
       ; f2 = " 2.400000+2"
       ; f3 = "          0"
       ; f4 = "          0"
       ; f5 = "          0"
       ; f6 = "          0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
     ; { Endf_record.f1 = " 0.000000+0"
       ; f2 = " 0.000000+0"
       ; f3 = "          0"
       ; f4 = "          0"
       ; f5 = "         18"
       ; f6 = "          0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
     ; { Endf_record.f1 = " 1.700000+8"
       ; f2 = " 0.000000+0"
       ; f3 = " 1.000000+6"
       ; f4 = " 0.000000+0"
       ; f5 = " 5.000000+5"
       ; f6 = " 0.000000+0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
     ; { Endf_record.f1 = " 7.000000+6"
       ; f2 = " 0.000000+0"
       ; f3 = " 6.000000+6"
       ; f4 = " 0.000000+0"
       ; f5 = " 6.000000+6"
       ; f6 = " 0.000000+0"
       ; mat = 9547
       ; mf = 1
       ; mt = 458
       }
     ; { Endf_record.f1 = " 8.000000+6"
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
  match Mf1_mt458.parse_cards am242m_cards with
  | Ok [ fe ] ->
    Alcotest.(check int) "MF1/MT458 LISO=1 Am-242m ZAI" 952421 (Nuclide_id.to_int fe.zai)
  | _ -> Alcotest.fail "MF1/MT458 LISO=1 test failed"
;;

let suite =
  [ Alcotest.test_case "endf_float_and_mf1_458" `Quick test_endf_float_and_mf1_458
  ; Alcotest.test_case "mf8_decay_and_yields" `Quick test_mf8_decay_and_yields
  ; QCheck_alcotest.to_alcotest qcheck_endf_float_fast_path_matches_reference
  ; QCheck_alcotest.to_alcotest qcheck_read_cards_matches_line_reference
  ; QCheck_alcotest.to_alcotest qcheck_read_tape_matches_read_cards
  ; QCheck_alcotest.to_alcotest qcheck_endf_float_store_matches_parse
  ]
;;
