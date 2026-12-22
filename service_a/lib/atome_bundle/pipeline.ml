(* SPDX-License-Identifier: MIT *)

(** End-to-end ENDF/GENDF/ERRORR ingestion, optional collapse, and HDF5 bundle build
    orchestrator. *)

open Atome_units
open Atome_endf
open Types
open Import
open Pipeline_ingest

(* - types section - *)

type transmutation_entry_cfg = Pipeline_config.transmutation_entry_cfg =
  { parent_zai : int
  ; rx_id : int
  ; target_zai : int
  ; ratios : float array
  }

type openmc_sph_config = Pipeline_config.openmc_sph_config =
  { ref_statepoint_h5 : string
  ; tally_id : int
  ; score_name : string
  ; hom_statepoint_h5 : string option
  ; hom_flux : float array option
  ; region_vols : float array
  }

type build_config = Pipeline_config.build_config =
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

(* - functions section - *)

let ( let* ) = Result.bind
let wrap_err f r = Result.map_error f r

(** Builds and writes a validated [bundle.h5] + [manifest.json] in [out_dir]. Runs
    parallel ENDF/GENDF parsing across domains concurrently with input SHA-256 hashing,
    replays results in deterministic config order, optionally collapses fine groups, and
    attaches schema 2.0 ERRORR covariances on the final grid. *)
let build_bundle ?(log = Atome_log.noop) ~(out_dir : string) (cfg : build_config)
  : (string, Atome_error.App.t) result
  =
  let t_pipeline = Unix.gettimeofday () in
  let ingest_log = Atome_log.with_tags log [ "stage", "ingest" ] in
  let assemble_log = Atome_log.with_tags log [ "stage", "assemble" ] in
  let collapse_log = Atome_log.with_tags log [ "stage", "collapse" ] in
  let write_log = Atome_log.with_tags log [ "stage", "write" ] in
  try
    let role_inputs =
      (match cfg.config_json_path with
       | Some p -> [ "config", p ]
       | None -> [])
      @ List.map (fun p -> "gendf", p) cfg.gendf_files
      @ List.map (fun p -> "mf1_mt458", p) cfg.mf1_mt458_files
      @ List.map (fun p -> "mf8_mt457", p) cfg.mf8_mt457_files
      @ List.map (fun p -> "mf8_mt454", p) cfg.mf8_mt454_files
      @ List.map (fun p -> "mf8_mt459", p) cfg.mf8_mt459_files
      @ List.map (fun p -> "sf_yield", p) cfg.sf_yield_files
      @ List.map (fun p -> "errorr", p) cfg.errorr_files
      @ (match cfg.sph_json with
         | Some p -> [ "sph_json", p ]
         | None -> [])
      @ (match cfg.pin_recon_json with
         | Some p -> [ "pin_recon_json", p ]
         | None -> [])
      @
      match cfg.sph_openmc with
      | None -> []
      | Some s ->
        ("sph_openmc_ref", s.ref_statepoint_h5)
        ::
        (match s.hom_statepoint_h5 with
         | Some hp -> [ "sph_openmc_hom", hp ]
         | None -> [])
    in
    let provenance () = hash_input_provenance role_inputs in
    (* The digest used to be computed first: on any failure of this small pre-scan, hash
       first so that an unreadable input reports exactly the same error. *)
    let* mat_liso =
      match
        collect_mat_liso_from_endf_files
          (cfg.mf1_mt458_files
           @ cfg.mf8_mt457_files
           @ cfg.mf8_mt454_files
           @ cfg.mf8_mt459_files)
      with
      | Ok _ as ok -> ok
      | Error _ as e ->
        ignore (provenance ());
        e
      | exception ((Sys_error _ | Failure _) as exn) ->
        ignore (provenance ());
        raise exn
    in
    (* Every ENDF tape is parsed on parallel domains (mode-checked: the task function is
       portable) while this domain computes the input provenance digest. The outcomes are
       then replayed in the order the sequential code evaluated its six per-category
       parses (right to left, files in order), so warnings, errors and exceptions are
       unchanged. *)
    let groups =
      [ List.map (fun p -> Gendf_tape p) cfg.gendf_files
      ; List.map (fun p -> Fission_energy p) cfg.mf1_mt458_files
      ; List.map (fun p -> Decay p) cfg.mf8_mt457_files
      ; List.map (fun p -> Indep_yield p) cfg.mf8_mt454_files
      ; List.map (fun p -> Cum_yield p) cfg.mf8_mt459_files
      ; List.map (fun p -> Sf_yield p) cfg.sf_yield_files
      ]
    in
    let ingest_domains =
      if Option.is_some cfg.target_bounds_ev
      then Some (min 4 (Par.default_domains ()))
      else None
    in
    let t_ingest = Unix.gettimeofday () in
    let all_tasks = List.concat groups in
    let outcomes, sha256_provenance =
      Par.map_with_main
        ?domains:ingest_domains
        (fun task -> run_ingest_task ~mat_liso ~log task)
        (Iarray.of_list all_tasks)
        ~main:provenance
    in
    let off_gendf = 0 in
    let off_mf1 = off_gendf + List.length cfg.gendf_files in
    let off_457 = off_mf1 + List.length cfg.mf1_mt458_files in
    let off_454 = off_457 + List.length cfg.mf8_mt457_files in
    let off_459 = off_454 + List.length cfg.mf8_mt454_files in
    let off_sf = off_459 + List.length cfg.mf8_mt459_files in
    let replay ~offset paths project =
      replay_category ~log:ingest_log outcomes ~offset paths project
    in
    let sf_res = replay ~offset:off_sf cfg.sf_yield_files yields_of in
    let cum_res = replay ~offset:off_459 cfg.mf8_mt459_files yields_of in
    let indep_res = replay ~offset:off_454 cfg.mf8_mt454_files yields_of in
    let decay_res = replay ~offset:off_457 cfg.mf8_mt457_files decay_of in
    let fe_res = replay ~offset:off_mf1 cfg.mf1_mt458_files fission_energy_of in
    let gendf_res = replay ~offset:off_gendf cfg.gendf_files gendf_of in
    let* gnucs = gendf_res in
    let* f_energies = fe_res in
    let* decays = decay_res in
    let* indep_ylds = indep_res in
    let* cum_ylds = cum_res in
    let* sf_ylds = sf_res in
    [%log.t.info
      ingest_log
        "parallel ingestion completed"
        ~tasks:(List.length all_tasks : int)
        ~nuclides:(List.length gnucs : int)
        ~elapsed_ms:(elapsed_ms t_ingest : float)];
    let t_assemble = Unix.gettimeofday () in
    let* g0 =
      match gnucs with
      | [] -> Error (Atome_error.App.Pipeline No_gendf_nuclides)
      | hd :: _ -> Ok hd
    in
    let* () =
      wrap_err
        (fun e -> Atome_error.App.Pipeline e)
        (check_gnuc_grid_compatibility g0 gnucs)
    in
    let g = Array.length g0.energy_bounds_ev - 1 in
    let n_reg = Array.length cfg.region_ids in
    let delayed_lambda_s_inv =
      match cfg.delayed_lambda_s_inv with
      | Some arr -> arr
      | None ->
        (match
           List.find_map (fun (gn : Gendf.gendf_nuclide) -> gn.delayed_lambda_s_inv) gnucs
         with
         | Some arr when Array.length arr > 0 -> Array.map Units.s_inv arr
         | _ ->
           [%log.t.warn
             assemble_log
               "delayed_lambda_s_inv missing from config and GENDF; using JEFF-3.3 \
                8-group default"];
           jeff_default_delayed_lambda)
    in
    let i_del = Array.length delayed_lambda_s_inv in
    let l_max =
      List.fold_left
        (fun acc (n : Gendf.gendf_nuclide) -> max acc (Array.length n.scatter_l - 1))
        0
        gnucs
    in
    let e_tbl = Hashtbl.create 16 in
    List.iter
      (fun (fe : Mf1_mt458.fission_energy) ->
        Hashtbl.replace e_tbl (Nuclide_id.to_int fe.zai) fe)
      f_energies;
    let d_tbl = Hashtbl.create 32 in
    List.iter
      (fun (dd : Mf8_mt457.decay_data) ->
        Hashtbl.replace d_tbl (Nuclide_id.to_int dd.zai) dd)
      decays;
    let iy_tbl = Hashtbl.create 16 in
    List.iter
      (fun (y : Mf8_mt454_459.yield_table) ->
        Hashtbl.replace iy_tbl (Nuclide_id.to_int y.zai) y)
      indep_ylds;
    let cy_tbl = Hashtbl.create 16 in
    List.iter
      (fun (y : Mf8_mt454_459.yield_table) ->
        Hashtbl.replace cy_tbl (Nuclide_id.to_int y.zai) y)
      cum_ylds;
    let sf_tbl = Hashtbl.create 16 in
    List.iter
      (fun (y : Mf8_mt454_459.yield_table) ->
        Hashtbl.replace sf_tbl (Nuclide_id.to_int y.zai) y)
      sf_ylds;
    (* Inv velocity from MT=259 (converted to s/cm in Gendf), else E_mid fallback *)
    let base_inv_vel =
      match
        List.find_map (fun (gn : Gendf.gendf_nuclide) -> gn.inv_vel_s_per_cm) gnucs
      with
      | Some iv when Array.length iv = g -> iv
      | _ ->
        [%log.t.warn assemble_log "MT=259 1/v missing in GENDF; using E_mid fallback"];
        Array.init g (fun grp ->
          let e_hi = Units.to_float g0.energy_bounds_ev.(grp) in
          let e_lo = Units.to_float g0.energy_bounds_ev.(grp + 1) in
          let e_mid = Float.sqrt (e_hi *. e_lo) in
          let v_cm_s = 1.38316e6 *. Float.sqrt e_mid in
          1.0 /. v_cm_s)
    in
    let inv_velocity_s_per_cm =
      Array.init (n_reg * g) (fun k -> base_inv_vel.(k mod g))
    in
    let dancoff_arr =
      if Array.length cfg.dancoff = n_reg * g
      then cfg.dancoff
      else if Array.length cfg.dancoff = n_reg
      then Array.init (n_reg * g) (fun k -> cfg.dancoff.(k / g))
      else (
        [%log.t.warn
          assemble_log
            "dancoff array length mismatch; using unverified 0.30 fallback"
            ~got:(Array.length cfg.dancoff : int)
            ~expected:(n_reg * g : int)];
        Array.make (n_reg * g) 0.30)
    in
    let* escape_xs =
      wrap_err
        (fun e -> Atome_error.App.Escape_xs e)
        (Escape_xs.compute_escape_xs
           ~bell_factor:cfg.bell_factor
           ~mean_chord_cm:cfg.mean_chord_cm
           ~dancoff:dancoff_arr
           ~n_groups:g)
    in
    let g_sph =
      match cfg.target_bounds_ev with
      | Some tgt -> Array.length tgt - 1
      | None -> g
    in
    let* sph_factors =
      match cfg.sph_json, cfg.sph_openmc with
      | Some _, Some _ -> Error (Atome_error.App.Pipeline Conflicting_sph_sources)
      | Some p, None -> wrap_err (fun e -> Atome_error.App.Sph e) (Sph.load_sph_json p)
      | None, Some s ->
        wrap_err
          (fun e -> Atome_error.App.Sph e)
          (Sph.sph_from_openmc_statepoint
             ~ref_h5_path:s.ref_statepoint_h5
             ~tally_id:s.tally_id
             ~score:(Sph.Score_name s.score_name)
             ?hom_h5_path:s.hom_statepoint_h5
             ?hom_flux:s.hom_flux
             ~region_ids:cfg.region_ids
             ~region_vols:s.region_vols
             ~n_groups:g_sph
             ())
      | None, None -> Ok [||]
    in
    let* pin_form_factors =
      match cfg.pin_recon_json with
      | Some p -> wrap_err (fun e -> Atome_error.App.Sph e) (Sph.load_pin_recon_json p)
      | None -> Ok [||]
    in
    let assemble_nuclide (gn : Gendf.gendf_nuclide) =
      let z = Nuclide_id.to_int gn.zai in
      let is_fiss =
        Array.exists (fun v -> v > 0.0) gn.chi_prompt
        || has_positive_xs gn g "fission"
        || Array.exists (fun v -> v > 0.0) gn.nu_prompt
      in
      let* kappa_prompt_ev, kappa_decay_ev =
        match Hashtbl.find_opt e_tbl z with
        | Some fe -> Ok (fe.kappa_prompt, fe.kappa_decay)
        | None ->
          if is_fiss
          then Error (Atome_error.App.Pipeline (Missing_mt458_for_fissile z))
          else Ok (Units.ev 0.0, Units.ev 0.0)
      in
      let kappa_capture_ev =
        match List.assoc_opt z cfg.kappa_capture_ev_by_zai with
        | Some ev -> Units.ev ev
        | None ->
          (match default_kappa_capture_ev z with
           | Some ev -> Units.ev ev
           | None ->
             if has_positive_xs gn g "capture"
             then
               [%log.t.warn
                 assemble_log
                   "nuclide has capture xs but no kappa_capture_ev entry; using 0.0 eV"
                   ~zai:(z : int)];
             Units.ev 0.0)
      in
      let decay_lambda_s_inv, lambda_sf_s_inv, decay_branching =
        match Hashtbl.find_opt d_tbl z with
        | Some dd ->
          ( dd.decay_lambda
          , dd.lambda_sf
          , { mode_id = Array.map (fun m -> m.Mf8_mt457.mode_id) dd.modes
            ; target_zais = Array.map (fun m -> m.Mf8_mt457.target_zai) dd.modes
            ; branching_ratios = Array.map (fun m -> m.Mf8_mt457.branching_ratio) dd.modes
            } )
        | None ->
          [%log.t.warn
            assemble_log
              "nuclide lacks MF8/MT457 decay data; treating as stable"
              ~zai:(z : int)];
          ( Units.s_inv 0.0
          , Units.s_inv 0.0
          , { mode_id = [||]; target_zais = [||]; branching_ratios = [||] } )
      in
      let* ( incident_energies_ev
           , product_zais
           , indep_yields
           , cum_yields
           , sf_product_zais
           , sf_yields )
        =
        wrap_err
          (fun e -> Atome_error.App.Mf8_mt454_459 e)
          (Mf8_mt454_459.merge_indep_cum
             ~indep:(Hashtbl.find_opt iy_tbl z)
             ~cum:(Hashtbl.find_opt cy_tbl z)
             ~sf:(Hashtbl.find_opt sf_tbl z))
      in
      let chi_delayed =
        if not is_fiss
        then Array.make (i_del * g) 0.0
        else if Array.length gn.chi_delayed = i_del * g
        then gn.chi_delayed
        else (
          [%log.t.warn
            assemble_log
              "fissile nuclide lacks MF5/MT455 chi_delayed; copying chi_prompt"
              ~zai:(z : int)
              ~got:(Array.length gn.chi_delayed : int)
              ~expected:(i_del * g : int)];
          let arr = Array.make (i_del * g) 0.0 in
          for d = 0 to i_del - 1 do
            Array.blit gn.chi_prompt 0 arr (d * g) g
          done;
          arr)
      in
      let nu_delayed =
        if not is_fiss
        then Array.make (i_del * g) 0.0
        else (
          match gn.nu_delayed_per_family with
          | Some nd_fam when Array.length nd_fam = i_del * g -> nd_fam
          | _ ->
            if Array.exists (fun v -> v > 0.0) gn.nu_delayed
            then
              [%log.t.warn
                assemble_log
                  "fissile nuclide lacks per-family nu_delayed; splitting total uniformly"
                  ~zai:(z : int)];
            let arr = Array.make (i_del * g) 0.0 in
            for d = 0 to i_del - 1 do
              for grp = 0 to g - 1 do
                arr.((d * g) + grp) <- gn.nu_delayed.(grp) /. float_of_int i_del
              done
            done;
            arr)
      in
      let* transmutation_branching =
        wrap_err
          (fun e -> Atome_error.App.Pipeline e)
          (build_transmutation_for_nuclide ~zai:z ~gn ~g cfg.transmutation_entries)
      in
      let scatter_l =
        Array.init (l_max + 1) (fun l ->
          if l < Array.length gn.scatter_l
          then gendf_csr_to_bundle gn.scatter_l.(l)
          else empty_diag_csr g)
      in
      Ok
        { zai = gn.zai
        ; atomic_mass_amu = gn.atomic_mass_amu
        ; decay_lambda_s_inv
        ; lambda_sf_s_inv
        ; kappa_prompt_ev
        ; kappa_decay_ev
        ; kappa_capture_ev
        ; sigma_inf = gn.sigma_inf
        ; f_factors = gn.f_factors
        ; scatter_l
        ; chi_prompt = gn.chi_prompt
        ; chi_matrix = Option.map gendf_csr_to_bundle gn.fission_chi_mat
        ; chi_delayed
        ; nu_prompt = gn.nu_prompt
        ; nu_delayed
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
    in
    let rec assemble_all acc = function
      | [] -> Ok (Array.of_list (List.rev acc))
      | gn :: rest ->
        let* nuc = assemble_nuclide gn in
        assemble_all (nuc :: acc) rest
    in
    let* nuclides = assemble_all [] gnucs in
    let raw_bundle =
      { meta =
          { library_id = cfg.library_id
          ; sha256_provenance
          ; njoy_version = cfg.njoy_version
          ; openmc_version = cfg.openmc_version
          ; hdf5_version = cfg.hdf5_version
          ; energy_bounds_ev = g0.energy_bounds_ev
          ; delayed_lambda_s_inv
          ; legendre_order_max = l_max
          ; allow_upscatter = cfg.allow_upscatter
          ; temperature_grid_k = g0.temp_grid_k
          ; sigma0_grid_b = g0.sigma0_grid_b
          ; region_ids = cfg.region_ids
          ; rx_names = Gendf.rx_names
          ; rx_ss_names = Gendf.rx_ss_names
          }
      ; inv_velocity_s_per_cm
      ; escape_xs
      ; decay_heat = cfg.decay_heat
      ; sph_factors
      ; pin_form_factors
      ; nuclides
      ; region_nuclides = [||]
      ; covariances = [||]
      }
    in
    (* Validation is performed once inside Writer.write_bundle. *)
    [%log.t.debug
      assemble_log
        "assembled raw bundle"
        ~nuclides:(Array.length nuclides : int)
        ~groups:(g : int)
        ~elapsed_ms:(elapsed_ms t_assemble : float)];
    let collapse_with ~tgt ~fl ~cur =
      let t_col = Unix.gettimeofday () in
      let* collapsed =
        wrap_err
          (fun e -> Atome_error.App.Collapse e)
          (Collapse.collapse_bundle
             ~log
             ~validate:false
             ~target_bounds_ev:tgt
             ~flux_spectrum:fl
             ?current_spectrum:cur
             raw_bundle)
      in
      [%log.t.info
        collapse_log
          "group collapse completed"
          ~g_fine:(g : int)
          ~g_coarse:(Array.length tgt - 1 : int)
          ~elapsed_ms:(elapsed_ms t_col : float)];
      if cfg.region_spectra = []
      then Ok collapsed
      else
        let* reg_iv =
          wrap_err
            (fun e -> Atome_error.App.Pipeline e)
            (compute_region_coarse_inv_vel
               ~fine_bounds:g0.energy_bounds_ev
               ~target_bounds:tgt
               ~region_ids:cfg.region_ids
               ~region_spectra:cfg.region_spectra
               ~default_flux:fl
               ~base_inv_vel)
        in
        Ok { collapsed with inv_velocity_s_per_cm = reg_iv }
    in
    let* collapsed_bundle =
      match cfg.target_bounds_ev, cfg.flux_spectrum with
      | Some tgt, Some fl -> collapse_with ~tgt ~fl ~cur:cfg.current_spectrum
      | Some tgt, None when cfg.auto_slowing_down ->
        let t_col = Unix.gettimeofday () in
        let branches =
          if cfg.state_branches then Collapse.default_spx_state_branches () else []
        in
        let* collapsed =
          wrap_err
            (fun e -> Atome_error.App.Collapse e)
            (Collapse.collapse_bundle_multiregion_branched
               ~log
               ~validate:false
               ~channel_streaming:cfg.channel_streaming_limit
               ~target_bounds_ev:tgt
               ~default_temp_k:cfg.slowing_down_temp_k
               ~branches
               raw_bundle)
        in
        [%log.t.info
          collapse_log
            "coupled multi-region collapse completed"
            ~g_fine:(g : int)
            ~g_coarse:(Array.length tgt - 1 : int)
            ~regions:(Array.length collapsed.region_nuclides : int)
            ~elapsed_ms:(elapsed_ms t_col : float)];
        if cfg.region_spectra = []
        then Ok collapsed
        else
          let* reg_iv =
            wrap_err
              (fun e -> Atome_error.App.Pipeline e)
              (compute_region_coarse_inv_vel
                 ~fine_bounds:g0.energy_bounds_ev
                 ~target_bounds:tgt
                 ~region_ids:cfg.region_ids
                 ~region_spectra:cfg.region_spectra
                 ~default_flux:(Array.make g 1.0)
                 ~base_inv_vel)
          in
          (* The state-branch regions follow the configured regions: keep their collapsed
             [1/v] rows. *)
          let iv = collapsed.inv_velocity_s_per_cm in
          let n_base = Array.length reg_iv in
          let branch_iv =
            if Array.length iv > n_base
            then Array.sub iv n_base (Array.length iv - n_base)
            else [||]
          in
          Ok { collapsed with inv_velocity_s_per_cm = Array.append reg_iv branch_iv }
      | None, None ->
        if cfg.region_spectra = []
        then Ok raw_bundle
        else
          let* _ =
            wrap_err
              (fun e -> Atome_error.App.Pipeline e)
              (compute_region_coarse_inv_vel
                 ~fine_bounds:g0.energy_bounds_ev
                 ~target_bounds:g0.energy_bounds_ev
                 ~region_ids:cfg.region_ids
                 ~region_spectra:cfg.region_spectra
                 ~default_flux:(Array.make g 1.0)
                 ~base_inv_vel)
          in
          Ok raw_bundle
      | _ -> Error (Atome_error.App.Pipeline Missing_collapse_spectrum)
    in
    (* Attach ERRORR covariances on the FINAL bundle energy grid so 1968G->33G collapsed
       bundles combine cleanly with 33G ERRORR tapes while still rejecting any mismatched
       ERRORR grid. *)
    let* covariances =
      build_covariances
        ~log
        cfg
        ~mat_liso
        ~energy_bounds_ev:collapsed_bundle.meta.energy_bounds_ev
        ~nuclides:collapsed_bundle.nuclides
    in
    let final_bundle = { collapsed_bundle with covariances } in
    let t_write = Unix.gettimeofday () in
    let* sha =
      wrap_err
        (fun e -> Atome_error.App.Writer e)
        (Writer.write_bundle ~out_dir final_bundle)
    in
    let atg_report =
      Atg_compress.analyze_bundle ~tolerances:[| 1.0e-3; 1.0e-6 |] final_bundle
    in
    let atg_csv_path = Filename.concat out_dir "atg_bondarenko_audit.csv" in
    Atg_compress.write_csv ~path:atg_csv_path atg_report;
    let atg_accepted =
      List.fold_left
        (fun acc (r : Atg_compress.bondarenko_atg_report) ->
          if r.accepted then acc + 1 else acc)
        0
        atg_report.bondarenko
    in
    let atg_violations =
      List.fold_left
        (fun acc (r : Atg_compress.bondarenko_atg_report) -> acc + r.mono_violations)
        0
        atg_report.bondarenko
    in
    [%log.t.info
      write_log
        "ATG Bondarenko PAV audit written"
        ~accepted:(atg_accepted : int)
        ~mono_violations:(atg_violations : int)
        ~path:(atg_csv_path : string)];
    [%log.t.info
      write_log
        "bundle written"
        (out_dir : string)
        ~elapsed_ms:(elapsed_ms t_write : float)];
    [%log.t.info
      log
        "pipeline build completed"
        ~library_id:(cfg.library_id : string)
        ~total_elapsed_ms:(elapsed_ms t_pipeline : float)];
    Ok sha
  with
  | Sys_error msg | Failure msg -> Error (Atome_error.App.Pipeline (Build_io_error msg))
;;

let load_build_config_json = Pipeline_config.load_build_config_json
