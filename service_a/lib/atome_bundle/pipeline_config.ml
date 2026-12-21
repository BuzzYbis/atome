(* SPDX-License-Identifier: MIT *)

(** Internal pipeline build-configuration types, ANSI/ANS-5.1 decay-heat defaults, and
    JSON configuration loader for [Pipeline]. *)

open Atome_units
open Types
open Import

(* - exceptions section - *)

exception Pipeline_config_error of Atome_error.Pipeline.t

(* - types section - *)

type transmutation_entry_cfg =
  { parent_zai : int
  ; rx_id : int
  ; target_zai : int
  ; ratios : float array
  }

type openmc_sph_config =
  { ref_statepoint_h5 : string
  ; tally_id : int
  ; score_name : string
  ; hom_statepoint_h5 : string option
  ; hom_flux : float array option
  ; region_vols : float array
  }

type build_config =
  { library_id : string
  ; njoy_version : string
  ; openmc_version : string
  ; hdf5_version : string
  ; allow_upscatter : bool
  ; delayed_lambda_s_inv : Units.s_inv Units.qty array option
  ; region_ids : string array
  ; region_spectra : (string * float array) list
  ; config_json_path : string option
  ; gendf_files : string list
  ; mf1_mt458_files : string list
  ; mf8_mt457_files : string list
  ; mf8_mt454_files : string list
  ; mf8_mt459_files : string list
  ; sf_yield_files : string list
  ; errorr_files : string list
  (** NJOY ERRORR output tapes (schema 2.0.0 covariances), any order *)
  ; sph_json : string option
  ; sph_openmc : openmc_sph_config option
  ; pin_recon_json : string option
  ; target_bounds_ev : Units.ev Units.qty array option
  ; flux_spectrum : float array option
  ; current_spectrum : float array option
  ; auto_slowing_down : bool
  ; channel_streaming_limit : bool
  ; state_branches : bool
  ; slowing_down_temp_k : float
  ; bell_factor : float
  ; mean_chord_cm : float array
  ; dancoff : float array
  ; decay_heat : decay_heat_metadata
  ; kappa_capture_ev_by_zai : (int * float) list
  ; transmutation_entries : transmutation_entry_cfg list
  }

(* - constants section - *)

(** Standard 23-group ANSI/ANS-5.1 U-235 decay heat constants (NUREG/CR-4356 /
    ANS-5.1-1979): lambda_h [s^-1] and normalized energy-yield fractions alpha_[{H,j}] =
    (alpha_j^ANS / lambda_[{H,j}]) / sum_m (alpha_m^ANS / lambda_[{H,m}]), satisfying
    sum_j alpha_[{H,j}] = 1.0 (ATOME-SPEC-01 Sec. 2.5). *)
let ans51_lambda_h_s_inv =
  [| 2.2138e+1
   ; 5.1587e-1
   ; 1.9594e-1
   ; 1.0314e-1
   ; 3.3656e-2
   ; 1.1681e-2
   ; 3.5870e-3
   ; 1.3930e-3
   ; 6.2630e-4
   ; 1.8906e-4
   ; 5.4988e-5
   ; 2.0958e-5
   ; 1.0010e-5
   ; 2.5438e-6
   ; 6.6361e-7
   ; 1.2290e-7
   ; 2.7213e-8
   ; 4.3714e-9
   ; 7.5780e-10
   ; 2.4786e-10
   ; 2.2384e-13
   ; 2.4600e-14
   ; 1.5699e-14
  |]
;;

let ans51_alpha_h =
  let alpha_ans =
    [| 6.5057e-1
     ; 5.1264e-1
     ; 2.4384e-1
     ; 1.3850e-1
     ; 5.5440e-2
     ; 2.2225e-2
     ; 3.3088e-3
     ; 9.3015e-4
     ; 8.0943e-4
     ; 1.9567e-4
     ; 3.2535e-5
     ; 7.5595e-6
     ; 2.5232e-6
     ; 4.9948e-7
     ; 1.8531e-7
     ; 2.6608e-8
     ; 2.2398e-9
     ; 8.1641e-12
     ; 8.7797e-11
     ; 2.5131e-14
     ; 3.2176e-16
     ; 4.5038e-17
     ; 7.4791e-17
    |]
  in
  let raw_e = Array.mapi (fun i a -> a /. ans51_lambda_h_s_inv.(i)) alpha_ans in
  let total_e = Array.fold_left ( +. ) 0.0 raw_e in
  Array.map (fun e -> e /. total_e) raw_e
;;

let default_ans51_decay_heat =
  { alpha_h = ans51_alpha_h; lambda_h_s_inv = ans51_lambda_h_s_inv }
;;

(** JEFF-3.3 8-group delayed neutron decay constants [s^-1] used when GENDF tapes omit
    per-family MT=455 lambdas. *)

(* - functions section - *)

(* JSON configuration loader *)

let resolve_rel_path ~base_dir p =
  if Filename.is_relative p then Filename.concat base_dir p else p
;;

let parse_rx_id = function
  | `Int i -> Ok i
  | `String s ->
    (match String.lowercase_ascii (String.trim s) with
     | "capture" | "ng" | "(n,g)" -> Ok 0
     | "n2n" | "(n,2n)" -> Ok 1
     | "np" | "(n,p)" -> Ok 2
     | "nalpha" | "na" | "(n,alpha)" -> Ok 3
     | "nn_prime" | "inel" | "(n,n')" -> Ok 4
     | other -> Error (Atome_error.Pipeline.Unknown_transmutation_rx other))
  | _ -> Error Atome_error.Pipeline.Invalid_transmutation_rx_type
;;

(** Parses a JSON build configuration, resolving relative paths against the JSON
    directory. *)
let load_build_config_json ?(log = Atome_log.noop) path
  : (build_config, Atome_error.App.t) result
  =
  let log = Atome_log.with_tags log [ "stage", "config"; "path", path ] in
  try
    let base_dir = Filename.dirname path in
    let j = Yojson.Safe.from_file path in
    let module U = Yojson.Safe.Util in
    let runtime_h5_ver = Hdf5.libversion () in
    let str_list key =
      match U.member key j with
      | `Null -> []
      | v -> U.to_list v |> List.map U.to_string |> List.map (resolve_rel_path ~base_dir)
    in
    let float_arr_opt key =
      match U.member key j with
      | `Null -> None
      | v -> Some (U.to_list v |> List.map U.to_float |> Array.of_list)
    in
    let opt_str key =
      match U.member key j with
      | `Null -> None
      | v -> Some (resolve_rel_path ~base_dir (U.to_string v))
    in
    let version_or_warn key =
      match U.member key j with
      | `Null ->
        [%log.t.warn
          log "config field missing; marking unverified-default" ~field:(key : string)];
        "unverified-default"
      | v -> U.to_string v
    in
    let hdf5_version =
      match U.member "hdf5_version" j with
      | `Null -> runtime_h5_ver
      | v ->
        let cfg_v = U.to_string v in
        if cfg_v <> runtime_h5_ver
        then
          [%log.t.warn
            log
              "config hdf5_version differs from runtime libhdf5; recording runtime \
               version"
              ~config_version:(cfg_v : string)
              ~runtime_version:(runtime_h5_ver : string)];
        runtime_h5_ver
    in
    let region_ids =
      U.member "region_ids" j |> U.to_list |> List.map U.to_string |> Array.of_list
    in
    let bell_factor =
      match U.member "bell_factor" j with
      | `Null ->
        [%log.t.warn log "bell_factor missing; using default" ~default:(1.20 : float)];
        1.20
      | v -> U.to_float v
    in
    let mean_chord_cm =
      match float_arr_opt "mean_chord_cm" with
      | Some a -> a
      | None ->
        [%log.t.warn
          log "mean_chord_cm missing; using default" ~default_cm:(0.60 : float)];
        Array.make (max 1 (Array.length region_ids)) 0.60
    in
    let dancoff =
      match float_arr_opt "dancoff" with
      | Some a -> a
      | None ->
        [%log.t.warn log "dancoff missing; using default" ~default:(0.30 : float)];
        Array.make (max 1 (Array.length region_ids)) 0.30
    in
    let decay_heat =
      match float_arr_opt "decay_heat_alpha", float_arr_opt "decay_heat_lambda_s_inv" with
      | Some alpha_h, Some lambda_h_s_inv -> { alpha_h; lambda_h_s_inv }
      | None, None -> default_ans51_decay_heat
      | _ ->
        failwith
          "decay_heat_alpha and decay_heat_lambda_s_inv must both be present or both \
           omitted"
    in
    let region_spectra =
      match U.member "region_spectra" j with
      | `Null -> []
      | `Assoc pairs ->
        List.map
          (fun (reg, v) -> reg, U.to_list v |> List.map U.to_float |> Array.of_list)
          pairs
      | _ -> failwith "region_spectra must be a JSON object"
    in
    let kappa_capture_ev_by_zai =
      match U.member "kappa_capture_ev" j with
      | `Null -> []
      | `Assoc pairs -> List.map (fun (zs, v) -> int_of_string zs, U.to_float v) pairs
      | _ -> failwith "kappa_capture_ev must be a JSON object keyed by ZAI string"
    in
    let transmutation_entries =
      match U.member "transmutation_branching" j with
      | `Null -> []
      | v ->
        U.to_list v
        |> List.map (fun item ->
          let parent_zai = U.member "parent_zai" item |> U.to_int in
          let rx_id =
            match parse_rx_id (U.member "rx" item) with
            | Ok id -> id
            | Error err -> raise (Pipeline_config_error err)
          in
          let target_zai = U.member "target_zai" item |> U.to_int in
          let ratios =
            match U.member "isomeric_ratios" item with
            | `List xs -> List.map U.to_float xs |> Array.of_list
            | `Float f -> [| f |]
            | `Int i -> [| float_of_int i |]
            | _ -> failwith "isomeric_ratios must be float or float list"
          in
          { parent_zai; rx_id; target_zai; ratios })
    in
    let sph_openmc =
      match U.member "sph_openmc" j with
      | `Null -> None
      | obj ->
        let ref_statepoint_h5 =
          U.member "ref_statepoint_h5" obj |> U.to_string |> resolve_rel_path ~base_dir
        in
        let tally_id =
          match U.member "tally_id" obj with
          | `Null -> 1
          | v -> U.to_int v
        in
        let score_name =
          match U.member "score_name" obj with
          | `Null -> "flux"
          | v -> U.to_string v
        in
        let hom_statepoint_h5 =
          match U.member "hom_statepoint_h5" obj with
          | `Null -> None
          | v -> Some (U.to_string v |> resolve_rel_path ~base_dir)
        in
        let hom_flux =
          match U.member "hom_flux" obj with
          | `Null -> None
          | v -> Some (U.to_list v |> List.map U.to_float |> Array.of_list)
        in
        let region_vols =
          U.member "region_vols" obj |> U.to_list |> List.map U.to_float |> Array.of_list
        in
        Some
          { ref_statepoint_h5
          ; tally_id
          ; score_name
          ; hom_statepoint_h5
          ; hom_flux
          ; region_vols
          }
    in
    let target_bounds_ev =
      match U.member "target_bounds_ev" j with
      | `Null -> None
      | v ->
        Some (U.to_list v |> List.map U.to_float |> Array.of_list |> Array.map Units.ev)
    in
    let flux_spectrum = float_arr_opt "flux_spectrum" in
    let current_spectrum = float_arr_opt "current_spectrum" in
    let auto_slowing_down =
      match U.member "auto_slowing_down" j with
      | `Null -> false
      | v -> U.to_bool v
    in
    (* Rational streaming limit on the current spectrum of single-assembly channels
       (Collapse.spx_channel_chord_cm); [false] restores the plain B1 [J = D phi]. *)
    let channel_streaming_limit =
      match U.member "channel_streaming_limit" j with
      | `Null -> true
      | v -> U.to_bool v
    in
    (* Core-state branch regions (voided MOX, fuel at 600 / 1500 / 2500 K) next to the
       nominal ones (Collapse.default_spx_state_branches); [false] writes nominal data
       only. *)
    let state_branches =
      match U.member "state_branches" j with
      | `Null -> true
      | v -> U.to_bool v
    in
    let slowing_down_temp_k =
      match U.member "slowing_down_temp_k" j with
      | `Null -> 900.0
      | v -> U.to_float v
    in
    let delayed_lambda_s_inv =
      Option.map (Array.map Units.s_inv) (float_arr_opt "delayed_lambda_s_inv")
    in
    Ok
      { library_id = U.member "library_id" j |> U.to_string
      ; njoy_version = version_or_warn "njoy_version"
      ; openmc_version = version_or_warn "openmc_version"
      ; hdf5_version
      ; allow_upscatter =
          (match U.member "allow_upscatter" j with
           | `Null -> false
           | v -> U.to_bool v)
      ; delayed_lambda_s_inv
      ; region_ids
      ; region_spectra
      ; config_json_path = Some path
      ; gendf_files = str_list "gendf_files"
      ; mf1_mt458_files = str_list "mf1_mt458_files"
      ; mf8_mt457_files = str_list "mf8_mt457_files"
      ; mf8_mt454_files = str_list "mf8_mt454_files"
      ; mf8_mt459_files = str_list "mf8_mt459_files"
      ; sf_yield_files = str_list "sf_yield_files"
      ; errorr_files = str_list "errorr_files"
      ; sph_json = opt_str "sph_json"
      ; sph_openmc
      ; pin_recon_json = opt_str "pin_recon_json"
      ; target_bounds_ev
      ; flux_spectrum
      ; current_spectrum
      ; auto_slowing_down
      ; channel_streaming_limit
      ; state_branches
      ; slowing_down_temp_k
      ; bell_factor
      ; mean_chord_cm
      ; dancoff
      ; decay_heat
      ; kappa_capture_ev_by_zai
      ; transmutation_entries
      }
  with
  | Pipeline_config_error err ->
    (* Keep the config path in the message, as for every other JSON error. *)
    Error
      (Atome_error.App.Pipeline
         (Config_json_error { path; detail = Atome_error.Pipeline.to_string err }))
  | exn ->
    Error
      (Atome_error.App.Pipeline
         (Config_json_error { path; detail = Printexc.to_string exn }))
;;
