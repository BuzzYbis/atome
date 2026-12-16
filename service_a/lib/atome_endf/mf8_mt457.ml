open Atome_units

type decay_mode_entry =
  { mode_id : int (** 0:beta-, 1:EC/beta+, 2:alpha, 3:IT, 4:beta-xn, 5:SF, 6:n, 7:p *)
  ; target_zai : int
  ; branching_ratio : float
  ; q_ev : float
  }

type decay_data =
  { zai : Nuclide_id.t
  ; awr : float
  ; half_life_s : float option
  ; decay_lambda : Units.s_inv Units.qty
  ; lambda_sf : Units.s_inv Units.qty
  ; modes : decay_mode_entry array
  }

(** Parse ENDF-6 RTYP decimal digit chains (e.g. 1.0=beta-, 1.5=beta-n, 1.55=beta-2n,
    1.4=beta-alpha, 2.7=EC/beta+p, 5.0=n, 6.0=SF, 7.0=p) into (mode_id, target_zai). *)
let classify_rtyp ~z ~a ~rtyp ~rfs =
  if (not (Float.is_finite rtyp)) || rtyp <= 0.0
  then Error (Printf.sprintf "non-positive ENDF RTYP=%.3f" rtyp)
  else if rfs < 0 || rfs > 9
  then Error (Printf.sprintf "out-of-range daughter isomer RFS=%d" rfs)
  else (
    let s = Printf.sprintf "%.6f" rtyp in
    let int_part, frac_part =
      match String.split_on_char '.' s with
      | [ ip; fp ] -> ip, fp
      | [ ip ] -> ip, ""
      | _ -> s, ""
    in
    match int_of_string_opt int_part with
    | None -> Error (Printf.sprintf "malformed ENDF RTYP=%.3f" rtyp)
    | Some ip when ip < 1 || ip > 7 ->
      Error
        (Printf.sprintf
           "unsupported ENDF RTYP=%.3f (primary code %d outside 1..7)"
           rtyp
           ip)
    | Some ip ->
      let primary_ch = char_of_int (int_of_char '0' + ip) in
      let digits_rev = ref [] in
      let seen_nonzero = ref false in
      for idx = String.length frac_part - 1 downto 0 do
        let ch = frac_part.[idx] in
        if ch <> '0' || !seen_nonzero
        then (
          seen_nonzero := true;
          digits_rev := ch :: !digits_rev)
      done;
      let digits = primary_ch :: !digits_rev in
      let dz = ref 0 in
      let da = ref 0 in
      let has_sf = ref false in
      let has_n = ref false in
      let has_alpha = ref false in
      let invalid = ref None in
      List.iter
        (fun d ->
          match d with
          | '0' -> ()
          | '1' -> incr dz (* beta- *)
          | '2' -> decr dz (* EC / beta+ *)
          | '3' -> () (* isomeric transition *)
          | '4' ->
            dz := !dz - 2;
            da := !da - 4;
            has_alpha := true (* alpha *)
          | '5' ->
            decr da;
            has_n := true (* neutron *)
          | '6' -> has_sf := true (* spontaneous fission *)
          | '7' ->
            decr dz;
            decr da (* proton *)
          | _ -> invalid := Some d)
        digits;
      (match !invalid, digits with
       | Some bad, _ ->
         Error (Printf.sprintf "unsupported ENDF RTYP=%.3f (digit '%c')" rtyp bad)
       | None, [] -> Error (Printf.sprintf "empty ENDF RTYP=%.3f" rtyp)
       | None, primary :: _ ->
         if !has_sf
         then Ok (5, 0)
         else (
           let mode_id =
             match primary with
             | '1' -> if !has_n then 4 else 0
             | '2' -> 1
             | '3' -> if !has_alpha then 2 else 3
             | '4' -> 2
             | '5' -> 6
             | '7' -> 7
             | _ -> 0
           in
           let tz = z + !dz in
           let ta = a + !da in
           match Nuclide_id.make ~z:tz ~a:ta ~isomer:rfs with
           | Ok id -> Ok (mode_id, Nuclide_id.to_int id)
           | Error msg ->
             Error
               (Printf.sprintf
                  "RTYP=%.3f invalid target (Z=%d,A=%d,m=%d): %s"
                  rtyp
                  tz
                  ta
                  rfs
                  msg))))
;;

(** Default warning sink: the message goes to stderr at once (flushed). *)
let prerr_warning msg = Printf.eprintf "%s%!" msg

let parse_tape ?(warn = prerr_warning) (tape : Endf_record.tape)
  : (decay_data list, string) result
  =
  let n = Endf_record.tape_length tape in
  let ln2 = Float.log 2.0 in
  let rec loop i acc =
    if i >= n
    then Ok (List.rev acc)
    else (
      let mf = tape.mf.(i) in
      let mt = tape.mt.(i) in
      if mf = 8 && mt = 457
      then (
        let mat = tape.mat.(i) in
        match Endf_record.parse_cont_tape tape i with
        | Error _ as e -> e
        | Ok head ->
          let za = int_of_float (Float.round head.c1) in
          let liso = head.l2 in
          let nst = head.n1 in
          (match Endf_record.za_liso_to_nuclide_id ~za ~liso with
           | Error _ as e -> e
           | Ok zai ->
             let zai_int = Nuclide_id.to_int zai in
             let z, a, _m =
               match Nuclide_id.z_a_m zai with
               | Some zam -> zam
               | None -> za / 1000, za mod 1000, liso
             in
             let rec skip_section j =
               if j >= n
               then j
               else if tape.mat.(j) = mat && tape.mf.(j) = 8 && tape.mt.(j) = 457
               then skip_section (j + 1)
               else j
             in
             let stable_entry () =
               { zai
               ; awr = head.c2
               ; half_life_s = None
               ; decay_lambda = Units.s_inv 0.0
               ; lambda_sf = Units.s_inv 0.0
               ; modes = [||]
               }
             in
             if nst = 1
             then loop (skip_section (i + 1)) (stable_entry () :: acc)
             else (
               match Endf_record.read_list_tape tape (i + 1) with
               | Error _ as e -> e
               | Ok (l_half, idx2) ->
                 let t_half = l_half.head.c1 in
                 if (not (Float.is_finite t_half)) || t_half <= 0.0
                 then (
                   warn
                   @@ Printf.sprintf
                        "Warning: ZAI %d has non-positive half-life %.12g in \
                         MF=8/MT=457; treating as stable/no decay modes\n"
                        zai_int
                        t_half;
                   loop (skip_section idx2) (stable_entry () :: acc))
                 else (
                   let lambda = ln2 /. t_half in
                   match Endf_record.read_list_tape tape idx2 with
                   | Error _ as e -> e
                   | Ok (l_modes, idx3) ->
                     let ndk = l_modes.head.n2 in
                     if ndk < 0 || Array.length l_modes.values < 6 * ndk
                     then
                       Error
                         (Printf.sprintf
                            "invalid NDK=%d in MF=8/MT=457 for ZAI %d"
                            ndk
                            zai_int)
                     else if ndk = 0
                     then (
                       warn
                       @@ Printf.sprintf
                            "Warning: ZAI %d has NDK=0 in MF=8/MT=457; keeping \
                             decay_lambda with empty modes\n"
                            zai_int;
                       let item =
                         { zai
                         ; awr = head.c2
                         ; half_life_s = Some t_half
                         ; decay_lambda = Units.s_inv lambda
                         ; lambda_sf = Units.s_inv 0.0
                         ; modes = [||]
                         }
                       in
                       loop (skip_section idx3) (item :: acc))
                     else (
                       let kept_modes = ref [] in
                       let err = ref None in
                       let br_sum = ref 0.0 in
                       let lam_sf = ref 0.0 in
                       for k = 0 to ndk - 1 do
                         if !err = None
                         then (
                           let base = 6 * k in
                           let rtyp = l_modes.values.(base) in
                           let rfs =
                             int_of_float (Float.round l_modes.values.(base + 1))
                           in
                           let q_ev = l_modes.values.(base + 2) in
                           let br = l_modes.values.(base + 4) in
                           if (not (Float.is_finite br)) || br < 0.0
                           then
                             err
                             := Some
                                  (Printf.sprintf
                                     "negative branching ratio for ZAI %d"
                                     zai_int)
                           else (
                             match classify_rtyp ~z ~a ~rtyp ~rfs with
                             | Error msg ->
                               warn
                               @@ Printf.sprintf
                                    "Warning: ZAI %d skipping unsupported decay mode \
                                     RTYP=%.3f (%s)\n"
                                    zai_int
                                    rtyp
                                    msg
                             | Ok (mode_id, target_zai) ->
                               kept_modes
                               := { mode_id; target_zai; branching_ratio = br; q_ev }
                                  :: !kept_modes;
                               br_sum := !br_sum +. br;
                               if mode_id = 5 then lam_sf := !lam_sf +. (lambda *. br)))
                       done;
                       match !err with
                       | Some msg -> Error msg
                       | None ->
                         let modes = Array.of_list (List.rev !kept_modes) in
                         if Array.length modes = 0
                         then (
                           warn
                           @@ Printf.sprintf
                                "Warning: ZAI %d had no supported decay modes in \
                                 MF=8/MT=457; keeping decay_lambda with empty modes\n"
                                zai_int;
                           let item =
                             { zai
                             ; awr = head.c2
                             ; half_life_s = Some t_half
                             ; decay_lambda = Units.s_inv lambda
                             ; lambda_sf = Units.s_inv 0.0
                             ; modes = [||]
                             }
                           in
                           loop (skip_section idx3) (item :: acc))
                         else (
                           let dev = Float.abs (!br_sum -. 1.0) in
                           if dev > 1e-3
                           then
                             Error
                               (Printf.sprintf
                                  "ZAI %d decay branching sum %.12g != 1.0 (deviation \
                                   %.3e > 1e-3)"
                                  zai_int
                                  !br_sum
                                  dev)
                           else (
                             if dev > 1e-6
                             then
                               warn
                               @@ Printf.sprintf
                                    "Warning: ZAI %d decay branching sum %.12g differs \
                                     from 1.0 (within 1e-3); renormalizing\n"
                                    zai_int
                                    !br_sum;
                             let scale = if !br_sum > 0.0 then 1.0 /. !br_sum else 1.0 in
                             if scale <> 1.0
                             then (
                               Array.iteri
                                 (fun idx m ->
                                   modes.(idx)
                                   <- { m with
                                        branching_ratio = m.branching_ratio *. scale
                                      })
                                 modes;
                               lam_sf := !lam_sf *. scale);
                             let item =
                               { zai
                               ; awr = head.c2
                               ; half_life_s = Some t_half
                               ; decay_lambda = Units.s_inv lambda
                               ; lambda_sf = Units.s_inv !lam_sf
                               ; modes
                               }
                             in
                             loop (skip_section idx3) (item :: acc))))))))
      else loop (i + 1) acc)
  in
  loop 0 []
;;

let parse_cards ?(warn = prerr_warning) (cards : Endf_record.card array)
  : (decay_data list, string) result
  =
  parse_tape ~warn (Endf_record.tape_of_cards cards)
;;

let parse_string ?(warn = prerr_warning) s =
  match Endf_record.read_tape s with
  | Error _ as e -> e
  | Ok tape -> parse_tape ~warn tape
;;

let parse_file ?(warn = prerr_warning) path =
  parse_string ~warn (Endf_record.read_file_string path)
;;
