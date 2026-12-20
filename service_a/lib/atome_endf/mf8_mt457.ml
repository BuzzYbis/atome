(* SPDX-License-Identifier: MIT *)

(** ENDF-6 MF=8/MT=457 radioactive decay parser (half-lives, decay constants, RTYP modes). *)

open Atome_units
open Import
module F = Stdlib_upstream_compatible.Float_u
module E = Atome_error.Mf8_mt457

(* - types section - *)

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

(* - internal helpers section - *)

let[@cold] err_non_positive_rtyp rtyp : ('a, E.rtyp_error) result =
  Error (E.Non_positive_rtyp (F.of_float rtyp))
;;

let[@cold] err_out_of_range_rfs rfs : ('a, E.rtyp_error) result =
  Error (E.Out_of_range_rfs rfs)
;;

let[@cold] err_malformed_rtyp rtyp : ('a, E.rtyp_error) result =
  Error (E.Malformed_rtyp (F.of_float rtyp))
;;

let[@cold] err_unsupported_primary ~rtyp ~code : ('a, E.rtyp_error) result =
  Error (E.Unsupported_primary_code { rtyp = F.of_float rtyp; code })
;;

let[@cold] err_unsupported_digit ~rtyp ~digit : ('a, E.rtyp_error) result =
  Error (E.Unsupported_digit { rtyp = F.of_float rtyp; digit })
;;

let[@cold] err_invalid_target ~rtyp ~z ~a ~isomer cause : ('a, E.rtyp_error) result =
  Error (E.Invalid_target_nuclide { rtyp = F.of_float rtyp; z; a; isomer; cause })
;;

let[@cold] err_endf e : ('a, E.t) result = Error (E.Endf_error e)

let[@cold] err_invalid_ndk ~ndk ~zai : ('a, E.t) result =
  Error (E.Invalid_ndk { ndk; zai })
;;

let[@cold] err_branching_sum_deviation ~zai ~br_sum ~dev : ('a, E.t) result =
  Error
    (E.Branching_sum_deviation { zai; br_sum = F.of_float br_sum; dev = F.of_float dev })
;;

(* - functions section - *)

(** Parse ENDF-6 RTYP decimal digit chains (e.g. 1.0=beta-, 1.5=beta-n, 1.55=beta-2n,
    1.4=beta-alpha, 2.7=EC/beta+p, 5.0=n, 6.0=SF, 7.0=p) into (mode_id, target_zai). *)
let classify_rtyp ~z ~a ~rtyp ~rfs =
  if not (rtyp > 0.0 && rtyp < Float.infinity)
  then err_non_positive_rtyp rtyp
  else if rfs < 0 || rfs > 9
  then err_out_of_range_rfs rfs
  else (
    let s = Printf.sprintf "%.6f" rtyp in
    let int_part, frac_part =
      match String.split_on_char '.' s with
      | [ ip; fp ] -> ip, fp
      | [ ip ] -> ip, ""
      | _ -> s, ""
    in
    match int_of_string_opt int_part with
    | None -> err_malformed_rtyp rtyp
    | Some ip when ip < 1 || ip > 7 -> err_unsupported_primary ~rtyp ~code:ip
    | Some ip ->
      (* Decode integer + fractional RTYP digits inline by index to avoid allocating an
         intermediate [char list] on every decay mode card. *)
      let primary_ch = char_of_int (int_of_char '0' + ip) in
      let mutable dz = 0 in
      let mutable da = 0 in
      let mutable has_sf = false in
      let mutable has_n = false in
      let mutable has_alpha = false in
      let mutable invalid = None in
      let frac_len = String.length frac_part in
      let mutable idx = -1 in
      while Option.is_none invalid && idx < frac_len do
        (* ----------------------------- UNSAFE ----------------------------- *)
        (* SAFETY: [idx < 0] takes the safe branch; otherwise
           [0 <= idx < frac_len = String.length frac_part]. *)
        let d = if idx < 0 then primary_ch else String.unsafe_get frac_part idx in
        (* ----------------------------- UNSAFE ----------------------------- *)
        (match d with
         | '0' -> ()
         | '1' -> dz <- dz + 1 (* beta- *)
         | '2' -> dz <- dz - 1 (* EC / beta+ *)
         | '3' -> () (* isomeric transition *)
         | '4' ->
           dz <- dz - 2;
           da <- da - 4;
           has_alpha <- true (* alpha *)
         | '5' ->
           da <- da - 1;
           has_n <- true (* neutron *)
         | '6' -> has_sf <- true (* spontaneous fission *)
         | '7' ->
           dz <- dz - 1;
           da <- da - 1 (* proton *)
         | _ -> invalid <- Some d);
        idx <- idx + 1
      done;
      (match invalid with
       | Some bad -> err_unsupported_digit ~rtyp ~digit:bad
       | None ->
         if has_sf
         then Ok (5, 0)
         else (
           let mode_id =
             match primary_ch with
             | '1' -> if has_n then 4 else 0
             | '2' -> 1
             | '3' -> if has_alpha then 2 else 3
             | '4' -> 2
             | '5' -> 6
             | '7' -> 7
             | _ -> 0
           in
           let tz = z + dz in
           let ta = a + da in
           match Nuclide_id.make ~z:tz ~a:ta ~isomer:rfs with
           | Ok id -> Ok (mode_id, Nuclide_id.to_int id)
           | Error e -> err_invalid_target ~rtyp ~z:tz ~a:ta ~isomer:rfs e)))
;;

(** Scans an ENDF [tape] for all MF=8/MT=457 decay sections, deriving total and SF decay
    constants ([ln(2) / T_1/2]), Q-values, and renormalized mode branchings. *)
let parse_tape ?(log = Atome_log.noop) (tape : Endf_record.tape)
  : (decay_data list, E.t) result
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
        | Error e -> err_endf e
        | Ok head ->
          let za = int_of_float (Float.round head.c1) in
          let liso = head.l2 in
          let nst = head.n1 in
          (match Endf_record.za_liso_to_nuclide_id ~za ~liso with
           | Error e -> err_endf e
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
               | Error e -> err_endf e
               | Ok (l_half, idx2) ->
                 let t_half = l_half.head.c1 in
                 if not (t_half > 0.0 && t_half < Float.infinity)
                 then (
                   [%log.t.warn
                     log
                       "non-positive half-life in MF=8/MT=457; treating as stable"
                       ~zai:(zai_int : int)
                       (t_half : float)];
                   loop (skip_section idx2) (stable_entry () :: acc))
                 else (
                   let lambda = ln2 /. t_half in
                   match Endf_record.read_list_tape tape idx2 with
                   | Error e -> err_endf e
                   | Ok (l_modes, idx3) ->
                     let ndk = l_modes.head.n2 in
                     if ndk < 0 || Array.length l_modes.values < 6 * ndk
                     then err_invalid_ndk ~ndk ~zai:zai_int
                     else if ndk = 0
                     then (
                       [%log.t.warn
                         log
                           "NDK=0 in MF=8/MT=457; keeping decay_lambda with empty modes"
                           ~zai:(zai_int : int)];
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
                       let mutable kept_modes = [] in
                       let mutable err = None in
                       let mutable br_sum = 0.0 in
                       let mutable lam_sf = 0.0 in
                       for k = 0 to ndk - 1 do
                         if Option.is_none err
                         then (
                           let base = 6 * k in
                           let rtyp = l_modes.values.(base) in
                           let rfs =
                             int_of_float (Float.round l_modes.values.(base + 1))
                           in
                           let q_ev = l_modes.values.(base + 2) in
                           let br = l_modes.values.(base + 4) in
                           if not (br >= 0.0 && br < Float.infinity)
                           then err <- Some (E.Negative_branching_ratio zai_int)
                           else (
                             match classify_rtyp ~z ~a ~rtyp ~rfs with
                             | Error rerr ->
                               [%log.t.warn
                                 log
                                   "skipping unsupported decay mode"
                                   ~zai:(zai_int : int)
                                   (rtyp : float)
                                   ~reason:(E.rtyp_to_string rerr : string)]
                             | Ok (mode_id, target_zai) ->
                               kept_modes
                               <- { mode_id; target_zai; branching_ratio = br; q_ev }
                                  :: kept_modes;
                               br_sum <- br_sum +. br;
                               if mode_id = 5 then lam_sf <- lam_sf +. (lambda *. br)))
                       done;
                       match err with
                       | Some e -> Error e
                       | None ->
                         let modes = Array.of_list (List.rev kept_modes) in
                         if Array.length modes = 0
                         then (
                           [%log.t.warn
                             log
                               "no supported decay modes in MF=8/MT=457; keeping \
                                decay_lambda with empty modes"
                               ~zai:(zai_int : int)];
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
                           let dev = Float.abs (br_sum -. 1.0) in
                           if dev > 1e-3
                           then err_branching_sum_deviation ~zai:zai_int ~br_sum ~dev
                           else (
                             if dev > 1e-6
                             then (
                               let branching_sum = br_sum in
                               [%log.t.warn
                                 log
                                   "decay branching sum differs from 1.0; renormalizing"
                                   ~zai:(zai_int : int)
                                   ~br_sum:(branching_sum : float)
                                   (dev : float)]);
                             let scale = if br_sum > 0.0 then 1.0 /. br_sum else 1.0 in
                             if scale <> 1.0
                             then (
                               for idx = 0 to Array.length modes - 1 do
                                 let m = modes.(idx) in
                                 modes.(idx)
                                 <- { m with
                                      branching_ratio = m.branching_ratio *. scale
                                    }
                               done;
                               lam_sf <- lam_sf *. scale);
                             let item =
                               { zai
                               ; awr = head.c2
                               ; half_life_s = Some t_half
                               ; decay_lambda = Units.s_inv lambda
                               ; lambda_sf = Units.s_inv lam_sf
                               ; modes
                               }
                             in
                             loop (skip_section idx3) (item :: acc))))))))
      else loop (i + 1) acc)
  in
  loop 0 []
;;

let parse_cards ?(log = Atome_log.noop) (cards : Endf_record.card array)
  : (decay_data list, E.t) result
  =
  parse_tape ~log (Endf_record.tape_of_cards cards)
;;

let parse_string ?(log = Atome_log.noop) s =
  match Endf_record.read_tape s with
  | Error e -> err_endf e
  | Ok tape -> parse_tape ~log tape
;;

let parse_file ?(log = Atome_log.noop) path =
  parse_string ~log (Endf_record.read_file_string path)
;;
