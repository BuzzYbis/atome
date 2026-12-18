(** Deterministic HDF5 + manifest bundle writer using atomic staging directory swap. *)

open Atome_units
open Types
open Atome_error.Writer

(* - Filesystem & Streaming SHA-256 Helpers --------------------------------- *)

let rec mkdir_p dir =
  if dir = "" || dir = "." || dir = "/"
  then ()
  else if Sys.file_exists dir
  then ()
  else (
    mkdir_p (Filename.dirname dir);
    Sys.mkdir dir 0o755)
;;

let strip_trailing_slashes path =
  let len = String.length path in
  let rec loop n =
    if n > 1 && path.[n - 1] = '/' then loop (n - 1) else String.sub path 0 n
  in
  loop len
;;

let write_file_string path s =
  let oc = open_out_bin path in
  Fun.protect ~finally:(fun () -> close_out oc) (fun () -> output_string oc s)
;;

(** Computes SHA-256 hex digest of an in-memory string. *)
let sha256_hex s = Digestif.SHA256.(digest_string s |> to_hex)

(** Streams a file through [ctx] in 64 KiB chunks without loading it wholly into RAM. *)
let sha256_feed_file ctx path =
  let ic = open_in_bin path in
  let buf = Bytes.create 65_536 in
  Fun.protect
    ~finally:(fun () -> close_in ic)
    (fun () ->
      let rec loop acc =
        let n = input ic buf 0 65_536 in
        if n > 0 then loop (Digestif.SHA256.feed_bytes acc buf ~off:0 ~len:n) else acc
      in
      loop ctx)
;;

(** Returns the streaming SHA-256 hex digest of [path]. *)
let sha256_file_streaming path =
  sha256_feed_file (Digestif.SHA256.init ()) path
  |> Digestif.SHA256.get
  |> Digestif.SHA256.to_hex
;;

let make_staging_dir parent_dir base_name =
  let rec attempt n =
    let candidate =
      Filename.concat parent_dir (Printf.sprintf ".%s.atome_tmp_%d" base_name n)
    in
    try
      Sys.mkdir candidate 0o700;
      candidate
    with
    | Sys_error _ when n < 1000 -> attempt (n + 1)
  in
  attempt 0
;;

let cleanup_dir dir =
  if Sys.file_exists dir
  then (
    (try
       let entries = Sys.readdir dir in
       Array.iter
         (fun e ->
           let p = Filename.concat dir e in
           try Sys.remove p with
           | _ -> ())
         entries
     with
     | _ -> ());
    try Sys.rmdir dir with
    | _ -> ())
;;

(* - Atomic Bundle Staging & HDF5/Manifest Writer --------------------------- *)

(** Validates [b] and atomically emits [bundle.h5] and [manifest.json] via a staging
    directory; returns the [bundle.h5] SHA-256 hex digest. *)
let write_bundle ~out_dir (b : bundle) =
  try
    match Validate.validate_bundle b with
    | Error e -> Error (Validation e)
    | Ok () ->
      let out_dir = strip_trailing_slashes out_dir in
      let parent_dir = Filename.dirname out_dir in
      let base_name = Filename.basename out_dir in
      mkdir_p parent_dir;
      let stage_dir = make_staging_dir parent_dir base_name in
      Fun.protect
        ~finally:(fun () -> cleanup_dir stage_dir)
        (fun () ->
          let stage_h5 = Filename.concat stage_dir "bundle.h5" in
          let stage_manifest = Filename.concat stage_dir "manifest.json" in
          let g = Array.length b.meta.energy_bounds_ev - 1 in
          let n_reg = Array.length b.meta.region_ids in
          let n_rx = Array.length b.meta.rx_names in
          let n_rx_ss = Array.length b.meta.rx_ss_names in
          let n_t = Array.length b.meta.temperature_grid_k in
          let n_s0 = Array.length b.meta.sigma0_grid_b in
          let i_del = Array.length b.meta.delayed_lambda_s_inv in
          Hdf5.with_new_file stage_h5 (fun fid ->
            Hdf5.write_f64
              fid
              "/metadata/inv_velocity_s_per_cm"
              [| n_reg; g |]
              b.inv_velocity_s_per_cm;
            Hdf5.write_f64_scalar
              fid
              "/metadata/escape_xs/bell_factor"
              b.escape_xs.bell_factor;
            Hdf5.write_f64
              fid
              "/metadata/escape_xs/mean_chord_cm"
              [| n_reg |]
              b.escape_xs.mean_chord_cm;
            Hdf5.write_f64
              fid
              "/metadata/escape_xs/dancoff"
              [| n_reg; g |]
              b.escape_xs.dancoff;
            Hdf5.write_f64
              fid
              "/metadata/escape_xs/sigma_e_cm_inv"
              [| n_reg; g |]
              b.escape_xs.sigma_e_cm_inv;
            let j_dh = Array.length b.decay_heat.alpha_h in
            Hdf5.write_f64
              fid
              "/metadata/decay_heat_ans51/alpha_h"
              [| j_dh |]
              b.decay_heat.alpha_h;
            Hdf5.write_f64
              fid
              "/metadata/decay_heat_ans51/lambda_h_s_inv"
              [| j_dh |]
              b.decay_heat.lambda_h_s_inv;
            let write_nuclide ~prefix (nuc : nuclide_data) =
              Hdf5.write_u32_scalar
                fid
                (prefix ^ "/scalars/zai")
                (Nuclide_id.to_int nuc.zai);
              Hdf5.write_f64_scalar
                fid
                (prefix ^ "/scalars/atomic_mass_amu")
                nuc.atomic_mass_amu;
              Hdf5.write_f64_scalar
                fid
                (prefix ^ "/scalars/decay_lambda_s_inv")
                (Units.to_float nuc.decay_lambda_s_inv);
              Hdf5.write_f64_scalar
                fid
                (prefix ^ "/scalars/lambda_sf_s_inv")
                (Units.to_float nuc.lambda_sf_s_inv);
              Hdf5.write_f64_scalar
                fid
                (prefix ^ "/scalars/kappa_prompt_ev")
                (Units.to_float nuc.kappa_prompt_ev);
              Hdf5.write_f64_scalar
                fid
                (prefix ^ "/scalars/kappa_decay_ev")
                (Units.to_float nuc.kappa_decay_ev);
              Hdf5.write_f64_scalar
                fid
                (prefix ^ "/scalars/kappa_capture_ev")
                (Units.to_float nuc.kappa_capture_ev);
              let kd = Array.length nuc.decay_branching.mode_id in
              if kd > 0
              then (
                Hdf5.write_u8
                  fid
                  (prefix ^ "/decay_branching/mode_id")
                  [| kd |]
                  nuc.decay_branching.mode_id;
                Hdf5.write_u32
                  fid
                  (prefix ^ "/decay_branching/target_zais")
                  [| kd |]
                  nuc.decay_branching.target_zais;
                Hdf5.write_f64
                  fid
                  (prefix ^ "/decay_branching/branching_ratios")
                  [| kd |]
                  nuc.decay_branching.branching_ratios);
              let kt = Array.length nuc.transmutation_branching.rx_id in
              if kt > 0
              then (
                Hdf5.write_u8
                  fid
                  (prefix ^ "/transmutation_branching/rx_id")
                  [| kt |]
                  nuc.transmutation_branching.rx_id;
                Hdf5.write_u32
                  fid
                  (prefix ^ "/transmutation_branching/target_zais")
                  [| kt |]
                  nuc.transmutation_branching.target_zais;
                Hdf5.write_f64
                  fid
                  (prefix ^ "/transmutation_branching/isomeric_ratios")
                  [| kt; g |]
                  nuc.transmutation_branching.isomeric_ratios);
              let ky = Array.length nuc.fission_yields.product_zais in
              let ne = Array.length nuc.fission_yields.incident_energies_ev in
              if ky > 0 && ne > 0
              then (
                Hdf5.write_f64
                  fid
                  (prefix ^ "/fission_yields/incident_energies_ev")
                  [| ne |]
                  nuc.fission_yields.incident_energies_ev;
                Hdf5.write_u32
                  fid
                  (prefix ^ "/fission_yields/product_zais")
                  [| ky |]
                  nuc.fission_yields.product_zais;
                Hdf5.write_f64
                  fid
                  (prefix ^ "/fission_yields/indep_yields")
                  [| ne; ky |]
                  nuc.fission_yields.indep_yields;
                Hdf5.write_f64
                  fid
                  (prefix ^ "/fission_yields/cum_yields")
                  [| ne; ky |]
                  nuc.fission_yields.cum_yields);
              let ksf = Array.length nuc.fission_yields.sf_product_zais in
              if ksf > 0
              then (
                Hdf5.write_u32
                  fid
                  (prefix ^ "/fission_yields/sf_product_zais")
                  [| ksf |]
                  nuc.fission_yields.sf_product_zais;
                Hdf5.write_f64
                  fid
                  (prefix ^ "/fission_yields/sf_yields")
                  [| ksf |]
                  nuc.fission_yields.sf_yields);
              Hdf5.write_f64 fid (prefix ^ "/sigma_inf") [| n_rx; g |] nuc.sigma_inf;
              Hdf5.write_f64
                fid
                (prefix ^ "/f_factors")
                [| n_rx_ss; n_t; n_s0; g |]
                nuc.f_factors;
              Array.iteri
                (fun l (m : csr_matrix) ->
                  let sp = Printf.sprintf "%s/scatter_l%d" prefix l in
                  let nnz = Array.length m.indices in
                  Hdf5.write_u32 fid (sp ^ "/indptr") [| g + 1 |] m.indptr;
                  Hdf5.write_u32 fid (sp ^ "/indices") [| nnz |] m.indices;
                  Hdf5.write_f64 fid (sp ^ "/values") [| nnz |] m.values)
                nuc.scatter_l;
              Hdf5.write_f64
                fid
                (prefix ^ "/fission_spectra/chi_prompt")
                [| g |]
                nuc.chi_prompt;
              Hdf5.write_f64
                fid
                (prefix ^ "/fission_spectra/chi_delayed")
                [| i_del; g |]
                nuc.chi_delayed;
              Hdf5.write_f64
                fid
                (prefix ^ "/fission_spectra/nu_prompt")
                [| g |]
                nuc.nu_prompt;
              Hdf5.write_f64
                fid
                (prefix ^ "/fission_spectra/nu_delayed")
                [| i_del; g |]
                nuc.nu_delayed;
              (* Incident-energy fission spectrum (row = dst, col = src), when known: a
                 collapse from a written fine-group bundle then weights it exactly as the
                 in-memory pipeline does. *)
              match nuc.chi_matrix with
              | None -> ()
              | Some (m : csr_matrix) ->
                let sp = prefix ^ "/fission_spectra/chi_matrix" in
                let nnz = Array.length m.indices in
                Hdf5.write_u32 fid (sp ^ "/indptr") [| g + 1 |] m.indptr;
                Hdf5.write_u32 fid (sp ^ "/indices") [| nnz |] m.indices;
                Hdf5.write_f64 fid (sp ^ "/values") [| nnz |] m.values
            in
            Array.iter
              (fun (nuc : nuclide_data) ->
                write_nuclide
                  ~prefix:("/nuclides/" ^ Nuclide_id.to_hdf5_group nuc.zai)
                  nuc)
              b.nuclides;
            Array.iter
              (fun (reg_id, reg_nucs) ->
                Array.iter
                  (fun (nuc : nuclide_data) ->
                    let prefix =
                      Printf.sprintf
                        "/region_nuclides/%s/%s"
                        reg_id
                        (Nuclide_id.to_hdf5_group nuc.zai)
                    in
                    write_nuclide ~prefix nuc)
                  reg_nucs)
              b.region_nuclides;
            Array.iter
              (fun (reg_id, mu) ->
                let path = Printf.sprintf "/macro_tables/%s/sph_factors" reg_id in
                Hdf5.write_f64 fid path [| g |] mu)
              b.sph_factors;
            Array.iter
              (fun (reg_id, ff) ->
                let path = Printf.sprintf "/pin_recon/%s/form_factors" reg_id in
                Hdf5.write_f64 fid path [| Array.length ff |] ff)
              b.pin_form_factors;
            (* Schema 2.0.0: /uq/covariances/Z_A_M/ holds zai u32[1], reactions u32[R],
               rel_cov f64[N,N], factor f64[N,N] and clip_frobenius_rel f64[1] *)
            Array.iter
              (fun (c : nuclide_covariance) ->
                let prefix = "/uq/covariances/" ^ Nuclide_id.to_hdf5_group c.zai in
                let r = Array.length c.reactions in
                let n = r * c.n_groups in
                Hdf5.write_u32_scalar fid (prefix ^ "/zai") (Nuclide_id.to_int c.zai);
                Hdf5.write_u32 fid (prefix ^ "/reactions") [| r |] c.reactions;
                Hdf5.write_f64 fid (prefix ^ "/rel_cov") [| n; n |] c.rel_cov;
                Hdf5.write_f64 fid (prefix ^ "/factor") [| n; n |] c.factor;
                Hdf5.write_f64_scalar
                  fid
                  (prefix ^ "/clip_frobenius_rel")
                  c.clip_frobenius_rel)
              b.covariances);
          let h5_sha256 = sha256_file_streaming stage_h5 in
          let json_floats arr =
            `List (Array.to_list (Array.map (fun q -> `Float (Units.to_float q)) arr))
          in
          let json_strings arr =
            `List (Array.to_list (Array.map (fun s -> `String s) arr))
          in
          let json_zais arr =
            `List
              (Array.to_list (Array.map (fun n -> `Int (Nuclide_id.to_int n.zai)) arr))
          in
          let schema_ver =
            if Array.length b.covariances > 0
            then "2.0.0"
            else if Array.length b.pin_form_factors > 0
            then "1.5.0"
            else "1.0.0"
          in
          let covariance_fields =
            if Array.length b.covariances = 0
            then []
            else
              [ ( "uq_covariance_zais"
                , `List
                    (Array.to_list b.covariances
                     |> List.map (fun (c : nuclide_covariance) -> Nuclide_id.to_int c.zai)
                     |> List.sort compare
                     |> List.map (fun z -> `Int z)) )
              ]
          in
          let manifest_json =
            `Assoc
              ([ "schema_version", `String schema_ver
               ; "library_id", `String b.meta.library_id
               ; "sha256_provenance", `String b.meta.sha256_provenance
               ; "bundle_sha256", `String h5_sha256
               ; "njoy_version", `String b.meta.njoy_version
               ; "openmc_version", `String b.meta.openmc_version
               ; "hdf5_version", `String b.meta.hdf5_version
               ; "energy_bounds_ev", json_floats b.meta.energy_bounds_ev
               ; "num_groups", `Int g
               ; "delayed_group_count", `Int i_del
               ; "delayed_lambda_s_inv", json_floats b.meta.delayed_lambda_s_inv
               ; "legendre_order_max", `Int b.meta.legendre_order_max
               ; "allow_upscatter", `Bool b.meta.allow_upscatter
               ; "temperature_grid_k", json_floats b.meta.temperature_grid_k
               ; "sigma0_grid_b", json_floats b.meta.sigma0_grid_b
               ; "region_ids", json_strings b.meta.region_ids
               ; "rx_names", json_strings b.meta.rx_names
               ; "rx_ss_names", json_strings b.meta.rx_ss_names
               ; "nuclide_zais", json_zais b.nuclides
               ]
               @ covariance_fields)
          in
          let json_str = Yojson.Safe.pretty_to_string manifest_json ^ "\n" in
          if String.length json_str > 65_536
          then Error (Manifest_too_large (String.length json_str))
          else (
            write_file_string stage_manifest json_str;
            if not (Sys.file_exists out_dir)
            then Sys.rename stage_dir out_dir
            else (
              let dst_h5 = Filename.concat out_dir "bundle.h5" in
              let dst_manifest = Filename.concat out_dir "manifest.json" in
              Sys.rename stage_h5 dst_h5;
              Sys.rename stage_manifest dst_manifest);
            Ok h5_sha256))
  with
  | Sys_error msg | Failure msg -> Error (Io_error msg)
;;
