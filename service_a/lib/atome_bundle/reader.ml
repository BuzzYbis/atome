(** Bundle directory read-back: the inverse of [Writer.write_bundle]. *)

open Atome_units
open Types
open Atome_error.Reader

exception Read_failed of Atome_error.Reader.t

let fail e = raise_notrace (Read_failed e)

(* - JSON manifest ---------------------------------------------------------- *)

let manifest_field ~path json key =
  match json with
  | `Assoc kv ->
    (match List.assoc_opt key kv with
     | Some v -> v
     | None -> fail (Manifest_error { path; detail = "missing field " ^ key }))
  | _ -> fail (Manifest_error { path; detail = "not a JSON object" })
;;

let json_string ~path key = function
  | `String s -> s
  | _ -> fail (Manifest_error { path; detail = key ^ " is not a string" })
;;

let json_int ~path key = function
  | `Int i -> i
  | _ -> fail (Manifest_error { path; detail = key ^ " is not an integer" })
;;

let json_float ~path key = function
  | `Float f -> f
  | `Int i -> float_of_int i
  | _ -> fail (Manifest_error { path; detail = key ^ " holds a non-number" })
;;

let json_list ~path key = function
  | `List l -> l
  | _ -> fail (Manifest_error { path; detail = key ^ " is not a list" })
;;

(* - HDF5 datasets ---------------------------------------------------------- *)

let require fid path = if not (Hdf5.exists fid path) then fail (Missing_dataset path)

let f64 fid path ~len =
  require fid path;
  let v = Hdf5.read_f64_flat fid path in
  if Array.length v <> len
  then fail (Shape_mismatch { dataset = path; expected = len; got = Array.length v });
  v
;;

let f64_any fid path =
  require fid path;
  Hdf5.read_f64_flat fid path
;;

let ints fid path ~len =
  require fid path;
  let v = Array.map Int64.to_int (Hdf5.read_i64_flat fid path) in
  if Array.length v <> len
  then fail (Shape_mismatch { dataset = path; expected = len; got = Array.length v });
  v
;;

let ints_any fid path =
  require fid path;
  Array.map Int64.to_int (Hdf5.read_i64_flat fid path)
;;

let scalar_f fid path = (f64 fid path ~len:1).(0)

let nuclide_id_of_int z =
  let r =
    if z >= 9_900_000
    then Nuclide_id.make_lfp z
    else Nuclide_id.make ~z:(z / 10_000) ~a:(z mod 10_000 / 10) ~isomer:(z mod 10)
  in
  match r with
  | Ok id -> id
  | Error cause -> fail (Invalid_nuclide { zai = z; cause })
;;

(* - Bundle ----------------------------------------------------------------- *)

type dims =
  { g : int
  ; n_reg : int
  ; n_rx : int
  ; n_rx_ss : int
  ; n_t : int
  ; n_s0 : int
  ; i_del : int
  }

let read_nuclide fid d ~prefix (zai : Nuclide_id.t) : nuclide_data =
  let g = d.g in
  let p s = prefix ^ s in
  let decay_branching =
    if Hdf5.exists fid (p "/decay_branching/mode_id")
    then (
      let mode_id = ints_any fid (p "/decay_branching/mode_id") in
      let k = Array.length mode_id in
      { mode_id
      ; target_zais = ints fid (p "/decay_branching/target_zais") ~len:k
      ; branching_ratios = f64 fid (p "/decay_branching/branching_ratios") ~len:k
      })
    else { mode_id = [||]; target_zais = [||]; branching_ratios = [||] }
  in
  let transmutation_branching =
    if Hdf5.exists fid (p "/transmutation_branching/rx_id")
    then (
      let rx_id = ints_any fid (p "/transmutation_branching/rx_id") in
      let k = Array.length rx_id in
      { rx_id
      ; target_zais = ints fid (p "/transmutation_branching/target_zais") ~len:k
      ; isomeric_ratios =
          f64 fid (p "/transmutation_branching/isomeric_ratios") ~len:(k * g)
      })
    else { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
  in
  let incident_energies_ev, product_zais, indep_yields, cum_yields =
    if Hdf5.exists fid (p "/fission_yields/incident_energies_ev")
    then (
      let e = f64_any fid (p "/fission_yields/incident_energies_ev") in
      let z = ints_any fid (p "/fission_yields/product_zais") in
      let n = Array.length e * Array.length z in
      ( e
      , z
      , f64 fid (p "/fission_yields/indep_yields") ~len:n
      , f64 fid (p "/fission_yields/cum_yields") ~len:n ))
    else [||], [||], [||], [||]
  in
  let sf_product_zais, sf_yields =
    if Hdf5.exists fid (p "/fission_yields/sf_product_zais")
    then (
      let z = ints_any fid (p "/fission_yields/sf_product_zais") in
      z, f64 fid (p "/fission_yields/sf_yields") ~len:(Array.length z))
    else [||], [||]
  in
  let csr sp =
    let indptr = ints fid (sp ^ "/indptr") ~len:(g + 1) in
    let nnz = indptr.(g) in
    { n_rows = g
    ; n_cols = g
    ; indptr
    ; indices = ints fid (sp ^ "/indices") ~len:nnz
    ; values = f64 fid (sp ^ "/values") ~len:nnz
    }
  in
  let rec scatter l acc =
    let sp = Printf.sprintf "%s/scatter_l%d" prefix l in
    if not (Hdf5.exists fid (sp ^ "/indptr"))
    then Array.of_list (List.rev acc)
    else scatter (l + 1) (csr sp :: acc)
  in
  let chi_matrix =
    let sp = p "/fission_spectra/chi_matrix" in
    if Hdf5.exists fid (sp ^ "/indptr") then Some (csr sp) else None
  in
  { zai
  ; atomic_mass_amu = scalar_f fid (p "/scalars/atomic_mass_amu")
  ; decay_lambda_s_inv = Units.s_inv (scalar_f fid (p "/scalars/decay_lambda_s_inv"))
  ; lambda_sf_s_inv = Units.s_inv (scalar_f fid (p "/scalars/lambda_sf_s_inv"))
  ; kappa_prompt_ev = Units.ev (scalar_f fid (p "/scalars/kappa_prompt_ev"))
  ; kappa_decay_ev = Units.ev (scalar_f fid (p "/scalars/kappa_decay_ev"))
  ; kappa_capture_ev = Units.ev (scalar_f fid (p "/scalars/kappa_capture_ev"))
  ; sigma_inf = f64 fid (p "/sigma_inf") ~len:(d.n_rx * g)
  ; f_factors = f64 fid (p "/f_factors") ~len:(d.n_rx_ss * d.n_t * d.n_s0 * g)
  ; scatter_l = scatter 0 []
  ; chi_prompt = f64 fid (p "/fission_spectra/chi_prompt") ~len:g
  ; chi_matrix
  ; chi_delayed = f64 fid (p "/fission_spectra/chi_delayed") ~len:(d.i_del * g)
  ; nu_prompt = f64 fid (p "/fission_spectra/nu_prompt") ~len:g
  ; nu_delayed = f64 fid (p "/fission_spectra/nu_delayed") ~len:(d.i_del * g)
  ; decay_branching
  ; transmutation_branching
  ; fission_yields =
      { incident_energies_ev
      ; product_zais
      ; indep_yields
      ; cum_yields
      ; sf_product_zais
      ; sf_yields
      }
  }
;;

let read_exn dir =
  let mpath = Filename.concat dir "manifest.json" in
  let json =
    try Yojson.Safe.from_file mpath with
    | Sys_error msg | Yojson.Json_error msg ->
      fail (Manifest_error { path = mpath; detail = msg })
  in
  let field = manifest_field ~path:mpath json in
  let str k = json_string ~path:mpath k (field k) in
  let floats k =
    List.map (json_float ~path:mpath k) (json_list ~path:mpath k (field k))
  in
  let strings k =
    Array.of_list
      (List.map (json_string ~path:mpath k) (json_list ~path:mpath k (field k)))
  in
  let int_list k =
    List.map (json_int ~path:mpath k) (json_list ~path:mpath k (field k))
  in
  let energy_bounds_ev = Array.of_list (List.map Units.ev (floats "energy_bounds_ev")) in
  let meta =
    { library_id = str "library_id"
    ; sha256_provenance = str "sha256_provenance"
    ; njoy_version = str "njoy_version"
    ; openmc_version = str "openmc_version"
    ; hdf5_version = str "hdf5_version"
    ; energy_bounds_ev
    ; delayed_lambda_s_inv =
        Array.of_list (List.map Units.s_inv (floats "delayed_lambda_s_inv"))
    ; legendre_order_max =
        json_int ~path:mpath "legendre_order_max" (field "legendre_order_max")
    ; allow_upscatter =
        (match field "allow_upscatter" with
         | `Bool b -> b
         | _ ->
           fail (Manifest_error { path = mpath; detail = "allow_upscatter not a bool" }))
    ; temperature_grid_k =
        Array.of_list (List.map Units.kelvin (floats "temperature_grid_k"))
    ; sigma0_grid_b = Array.of_list (List.map Units.barn (floats "sigma0_grid_b"))
    ; region_ids = strings "region_ids"
    ; rx_names = strings "rx_names"
    ; rx_ss_names = strings "rx_ss_names"
    }
  in
  let d =
    { g = Array.length energy_bounds_ev - 1
    ; n_reg = Array.length meta.region_ids
    ; n_rx = Array.length meta.rx_names
    ; n_rx_ss = Array.length meta.rx_ss_names
    ; n_t = Array.length meta.temperature_grid_k
    ; n_s0 = Array.length meta.sigma0_grid_b
    ; i_del = Array.length meta.delayed_lambda_s_inv
    }
  in
  let zais = List.map nuclide_id_of_int (int_list "nuclide_zais") in
  let cov_zais =
    match json with
    | `Assoc kv when List.mem_assoc "uq_covariance_zais" kv ->
      List.map nuclide_id_of_int (int_list "uq_covariance_zais")
    | _ -> []
  in
  let h5 = Filename.concat dir "bundle.h5" in
  Hdf5.with_readonly_file h5 (fun fid ->
    let alpha_h = f64_any fid "/metadata/decay_heat_ans51/alpha_h" in
    let nuclides =
      Array.of_list
        (List.map
           (fun zai ->
             read_nuclide fid d ~prefix:("/nuclides/" ^ Nuclide_id.to_hdf5_group zai) zai)
           zais)
    in
    let region_nuclides =
      Array.to_list meta.region_ids
      |> List.filter_map (fun reg ->
        let base = "/region_nuclides/" ^ reg in
        if not (Hdf5.exists fid base)
        then None
        else (
          let nucs =
            List.filter_map
              (fun zai ->
                let prefix = base ^ "/" ^ Nuclide_id.to_hdf5_group zai in
                if Hdf5.exists fid (prefix ^ "/sigma_inf")
                then Some (read_nuclide fid d ~prefix zai)
                else None)
              zais
          in
          Some (reg, Array.of_list nucs)))
      |> Array.of_list
    in
    (* Optional per-region tables, in region order, for the regions that have one. *)
    let per_region path_of ~len =
      Array.to_list meta.region_ids
      |> List.filter_map (fun reg ->
        let path = path_of reg in
        if Hdf5.exists fid path
        then
          Some
            ( reg
            , match len with
              | Some n -> f64 fid path ~len:n
              | None -> f64_any fid path )
        else None)
      |> Array.of_list
    in
    { meta
    ; inv_velocity_s_per_cm =
        f64 fid "/metadata/inv_velocity_s_per_cm" ~len:(d.n_reg * d.g)
    ; escape_xs =
        { bell_factor = scalar_f fid "/metadata/escape_xs/bell_factor"
        ; mean_chord_cm = f64 fid "/metadata/escape_xs/mean_chord_cm" ~len:d.n_reg
        ; dancoff = f64 fid "/metadata/escape_xs/dancoff" ~len:(d.n_reg * d.g)
        ; sigma_e_cm_inv =
            f64 fid "/metadata/escape_xs/sigma_e_cm_inv" ~len:(d.n_reg * d.g)
        }
    ; decay_heat =
        { alpha_h
        ; lambda_h_s_inv =
            f64
              fid
              "/metadata/decay_heat_ans51/lambda_h_s_inv"
              ~len:(Array.length alpha_h)
        }
    ; sph_factors =
        per_region (Printf.sprintf "/macro_tables/%s/sph_factors") ~len:(Some d.g)
    ; pin_form_factors =
        per_region (Printf.sprintf "/pin_recon/%s/form_factors") ~len:None
    ; nuclides
    ; region_nuclides
    ; covariances =
        Array.of_list
          (List.map
             (fun zai ->
               let prefix = "/uq/covariances/" ^ Nuclide_id.to_hdf5_group zai in
               let reactions = ints_any fid (prefix ^ "/reactions") in
               let n = Array.length reactions * d.g in
               { zai
               ; reactions
               ; n_groups = d.g
               ; rel_cov = f64 fid (prefix ^ "/rel_cov") ~len:(n * n)
               ; factor = f64 fid (prefix ^ "/factor") ~len:(n * n)
               ; clip_frobenius_rel = scalar_f fid (prefix ^ "/clip_frobenius_rel")
               })
             cov_zais)
    })
;;

let read_bundle dir =
  match read_exn dir with
  | b -> Ok b
  | exception Read_failed e -> Error e
  | exception Failure msg -> Error (Hdf5_error msg)
;;
