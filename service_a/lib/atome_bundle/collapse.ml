(* SPDX-License-Identifier: MIT *)

(** Fine-to-coarse group condensation and coupled slowing-down spectrum orchestrator.

    Re-exports escape geometry ([Collapse_escape]), Bondarenko/subgroup shielding
    ([Collapse_shielding]), slowing-down solvers ([Collapse_spectrum]), and condensation
    ([Collapse_condense]), and orchestrates single-spectrum, multi-region, and parallel
    branched collapses. *)

open Atome_units
open Types
open Atome_error.Collapse
open Checks
open Import
open Collapse_spectrum
open Collapse_condense
open Collapse_freeze

(* - constants section - *)

let default_spx_ic_mox_mixture = Collapse_escape.default_spx_ic_mox_mixture
let default_spx_region_mixtures = Collapse_escape.default_spx_region_mixtures
let spx_mox_regions = Collapse_escape.spx_mox_regions
let spx_fuel_zone_regions = Collapse_escape.spx_fuel_zone_regions
let spx_branch_temperatures_k = Collapse_escape.spx_branch_temperatures_k

(* - types section - *)

type channel_current = Collapse_escape.channel_current =
  | Rational_chord
  | Colorset_first_flight

type prism_escape = Collapse_escape.prism_escape
type rx_indices = Collapse_shielding.rx_indices
type ss_grid = Collapse_shielding.ss_grid

type region_macro_state = Collapse_shielding.region_macro_state =
  { active : (nuclide_data * float) array
  ; active_idx : int array
  ; s0_by_k : float array
  ; ft_table : float array
  ; fc_table : float array
  ; fel_table : float array
  ; ff_table : float array
  ; fp1_table : float array
  ; mac_t : float array
  ; mac_tr : float array
  ; mac_nuf : float array
  ; mac_s0_diag : float array
  ; mac_chi : float array
  ; has_fiss : bool
  ; ss_unconverged_groups : int
  ; ss_worst_rel_change : float
  }

type region_spectrum_data = Collapse_shielding.region_spectrum_data =
  { reg_id : string
  ; temp_k : float
  ; phi : float array
  ; cur : float array
  ; macro : region_macro_state
  }

type state_branch =
  { suffix : string
  ; regions : string list
  ; region_mixtures : (string * float * (int * float) list) list
  }

(* - re-exported functions section - *)

let hex_prism_escape = Collapse_escape.hex_prism_escape
let prism_escape_terms = Collapse_escape.prism_escape_terms
let colorset_channel_current = Collapse_escape.colorset_channel_current
let resolve_rx_indices = Collapse_shielding.resolve_rx_indices
let build_ss_grid = Collapse_shielding.build_ss_grid
let solve_bondarenko_mixture_opt = Collapse_shielding.solve_bondarenko_mixture_opt
let solve_bondarenko_mixture = Collapse_shielding.solve_bondarenko_mixture
let dense_to_csr = Collapse_condense.dense_to_csr
let solve_slowing_down_spectrum = Collapse_spectrum.solve_slowing_down_spectrum

let solve_multiregion_slowing_down_spectra =
  Collapse_spectrum.solve_multiregion_slowing_down_spectra
;;

(* - functions section - *)

(** Collapses a fine-group bundle onto strictly nested coarse energy grid via flux/current
    condensation (ATOME-SPEC-01 Eq. 3.3), enforcing NJOY GROUPR diagonal closure on l=0. *)
let collapse_bundle
  ?(log = Atome_log.noop)
  ?(validate = true)
  ~(target_bounds_ev : Units.ev Units.qty array)
  ~(flux_spectrum : float array)
  ?current_spectrum
  (b : bundle)
  : (bundle, Atome_error.Collapse.t) result
  =
  let log = Atome_log.with_tags log [ "stage", "collapse" ] in
  let g_fine = Array.length b.meta.energy_bounds_ev - 1 in
  let g_coarse = Array.length target_bounds_ev - 1 in
  match validate_collapse_inputs ~target_bounds_ev ~flux_spectrum ?current_spectrum b with
  | Error _ as e -> e
  | Ok (fine_cut_indices, fine_to_coarse, w1_spectrum) ->
    (match resolve_rx_indices ~fn_name:"collapse_bundle" b with
     | Error _ as e -> e
     | Ok rx ->
       let grid = build_ss_grid b in
       let reg_spectra = Array.make (Array.length b.meta.region_ids) flux_spectrum in
       (match
          collapse_sph_factors
            ~g_fine
            ~g_coarse
            ~fine_cut_indices
            ~region_ids:b.meta.region_ids
            ~reg_spectra
            ~default_flux:flux_spectrum
            b.sph_factors
        with
        | Error _ as e -> e
        | Ok sph_factors ->
          let nuclides =
            collapse_region_nuclides
              ~log
              ~b
              ~rx
              ~grid
              ~target_bounds_ev
              ~fine_cut_indices
              ~fine_to_coarse
              ~flux_spectrum
              ~w1_spectrum
              ()
          in
          finalize_collapsed_bundle
            ~validate
            ~b
            ~g_fine
            ~g_coarse
            ~fine_cut_indices
            ~target_bounds_ev
            ~reg_spectra
            ~sph_factors
            ~nuclides
            ~region_nuclides:[||]))
;;

let collapse_bundle_multiregion_with_phi
  ?(log = Atome_log.noop)
  ?(validate = true)
  ?(parallel_regions = true)
  ?(channel_streaming = true)
  ?(channel_current = Rational_chord)
  ?(pchip_s0 = true)
  ?(rr_preserve = false)
  ?(subgroup_mutual = 0)
  ?core_map
  ?core_map_init_phi
  ?keep_regions
  ~(target_bounds_ev : Units.ev Units.qty array)
  ?(default_temp_k = 900.0)
  ?(region_mixtures = default_spx_region_mixtures)
  (b : bundle)
  : (bundle * float array array option, Atome_error.Collapse.t) result
  =
  let log = Atome_log.with_tags log [ "stage", "collapse" ] in
  let spectra =
    match
      solve_multiregion_slowing_down_spectra
        ~log
        ~channel_streaming
        ~channel_current
        ~pchip_s0
        ~subgroup_mutual
        ~default_temp_k
        ~region_mixtures
        b
    with
    | Error _ as e -> e
    | Ok net ->
      (match core_map with
       | None -> Ok (net, None)
       | Some core_map ->
         (match
            solve_core_map_spectra
              ~log
              ~channel_streaming
              ?init_phi:core_map_init_phi
              ~core_map
              b
              net
          with
          | Error _ as e -> e
          | Ok (cm_net, phi) -> Ok (cm_net, Some phi)))
  in
  match spectra with
  | Error _ as e -> e
  | Ok (reg_sols, next_phi) ->
    let driver =
      match Array.find_opt (fun r -> r.reg_id = "ic_mox") reg_sols with
      | Some d -> d
      | None -> reg_sols.(0)
    in
    let g_fine = Array.length b.meta.energy_bounds_ev - 1 in
    let g_coarse = Array.length target_bounds_ev - 1 in
    (match
       validate_collapse_inputs
         ~target_bounds_ev
         ~flux_spectrum:driver.phi
         ~current_spectrum:driver.cur
         b
     with
     | Error _ as e -> e
     | Ok (fine_cut_indices, fine_to_coarse, _) ->
       (match resolve_rx_indices ~fn_name:"collapse_bundle_multiregion" b with
        | Error _ as e -> e
        | Ok rx ->
          let grid = build_ss_grid b in
          let reg_spectra = Array.map (fun r -> r.phi) reg_sols in
          (match
             collapse_sph_factors
               ~g_fine
               ~g_coarse
               ~fine_cut_indices
               ~region_ids:b.meta.region_ids
               ~reg_spectra
               ~default_flux:driver.phi
               b.sph_factors
           with
           | Error _ as e -> e
           | Ok sph_factors ->
             let collapse_one_with ~log ~b ~rx ~grid (rs : region_spectrum_data) =
               let reg_log = Atome_log.with_tags log [ "region", rs.reg_id ] in
               collapse_region_nuclides
                 ~log:reg_log
                 ~pchip_s0
                 ~rr_preserve
                 ~b
                 ~rx
                 ~grid
                 ~target_bounds_ev
                 ~fine_cut_indices
                 ~fine_to_coarse
                 ~flux_spectrum:rs.phi
                 ~w1_spectrum:rs.cur
                 ~ss_reg:(rs.temp_k, rs.macro)
                 ()
             in
             let selected_sols =
               match keep_regions with
               | None -> reg_sols
               | Some keep ->
                 Array.of_list
                   (Array.to_list reg_sols
                    |> List.filter (fun (rs : region_spectrum_data) ->
                      List.mem rs.reg_id keep))
             in
             let selected_sols =
               if Array.length selected_sols = 0
               then [| reg_sols.(0) |]
               else selected_sols
             in
             let n_sel = Array.length selected_sols in
             let n_par = min 4 (min (Par.default_domains ()) n_sel) in
             let region_nuclides =
               if (not parallel_regions) || n_par <= 1 || g_fine < 64
               then
                 Array.map
                   (fun (rs : region_spectrum_data) ->
                     rs.reg_id, collapse_one_with ~log ~b ~rx ~grid rs)
                   selected_sols
               else (
                 (* Chunk regions across up to [n_par] domains so each domain thaws
                    [frozen_bundle] once (bounded RSS) and replays logs deterministically. *)
                 let fb = freeze_bundle b in
                 let tgt_i = Iarray.of_array target_bounds_ev in
                 let fci_i = Iarray.of_array fine_cut_indices in
                 let ftc_i = Iarray.of_array fine_to_coarse in
                 let frozen_sols = Array.map freeze_region_sol selected_sols in
                 let chunk_size = (n_sel + n_par - 1) / n_par in
                 let chunks =
                   List.init n_par (fun c ->
                     let lo = c * chunk_size in
                     let hi = min n_sel (lo + chunk_size) in
                     if lo >= hi
                     then []
                     else List.init (hi - lo) (fun j -> frozen_sols.(lo + j)))
                   |> List.filter (fun l -> l <> [])
                 in
                 let run_chunk chunk =
                   let b_loc = thaw_bundle fb in
                   let tgt_loc = Iarray.to_array tgt_i in
                   let fci_loc = Iarray.to_array fci_i in
                   let ftc_loc = Iarray.to_array ftc_i in
                   let grid_loc = build_ss_grid b_loc in
                   List.map
                     (fun fr ->
                       let buf, task_log = Atome_log.buffered_child log in
                       let rs = thaw_region_sol b_loc.nuclides fr in
                       let reg_log =
                         Atome_log.with_tags task_log [ "region", rs.reg_id ]
                       in
                       let nucs =
                         collapse_region_nuclides
                           ~log:reg_log
                           ~pchip_s0
                           ~rr_preserve
                           ~b:b_loc
                           ~rx
                           ~grid:grid_loc
                           ~target_bounds_ev:tgt_loc
                           ~fine_cut_indices:fci_loc
                           ~fine_to_coarse:ftc_loc
                           ~flux_spectrum:rs.phi
                           ~w1_spectrum:rs.cur
                           ~ss_reg:(rs.temp_k, rs.macro)
                           ()
                       in
                       rs.reg_id, nucs, Atome_log.Sink.buffer_entries buf)
                     chunk
                 in
                 let outcomes =
                   Par.map ~domains:n_par run_chunk (Iarray.of_list chunks)
                 in
                 let flat =
                   Array.to_list outcomes
                   |> List.concat_map (function
                     | Error exn -> raise exn
                     | Ok items -> items)
                 in
                 List.iter (fun (_, _, entries) -> Atome_log.replay log entries) flat;
                 Array.of_list (List.map (fun (id, nucs, _) -> id, nucs) flat))
             in
             let driver_nuclides =
               match
                 Array.find_opt (fun (id, _) -> id = driver.reg_id) region_nuclides
               with
               | Some (_, n) -> n
               | None -> snd region_nuclides.(0)
             in
             (match
                finalize_collapsed_bundle
                  ~validate
                  ~b
                  ~g_fine
                  ~g_coarse
                  ~fine_cut_indices
                  ~target_bounds_ev
                  ~reg_spectra
                  ~sph_factors
                  ~nuclides:driver_nuclides
                  ~region_nuclides
              with
              | Error _ as e -> e
              | Ok out_b -> Ok (out_b, next_phi)))))
;;

(** Coupled multi-region 1968G->33G collapse: solves coupled per-region spectra
    [(phi_r, J_r)], condenses [/region_nuclides/{reg_id}/{Z_A_M}] with self-shielded
    off-diagonal [s0], incident-energy [chi_matrix] prompt fission spectra, and
    current-weighted [f_p1], and stores the driver ([ic_mox] or region 0) collapsed
    library at [/nuclides/]. *)
let collapse_bundle_multiregion
  ?(log = Atome_log.noop)
  ?(validate = true)
  ?(channel_streaming = true)
  ?(channel_current = Rational_chord)
  ?(pchip_s0 = true)
  ?(rr_preserve = false)
  ?(subgroup_mutual = 0)
  ?core_map
  ~(target_bounds_ev : Units.ev Units.qty array)
  ?(default_temp_k = 900.0)
  ?(region_mixtures = default_spx_region_mixtures)
  (b : bundle)
  : (bundle, Atome_error.Collapse.t) result
  =
  match
    collapse_bundle_multiregion_with_phi
      ~log
      ~validate
      ~channel_streaming
      ~channel_current
      ~pchip_s0
      ~rr_preserve
      ~subgroup_mutual
      ?core_map
      ~target_bounds_ev
      ~default_temp_k
      ~region_mixtures
      b
  with
  | Error _ as e -> e
  | Ok (out_b, _) -> Ok out_b
;;

(* Core-state branches *)

let spx_state_region_mixtures
  ?(base = default_spx_region_mixtures)
  ~void_mox
  ~fuel_temp_k
  ()
  =
  List.map
    (fun (id, temp_k, mix) ->
      let mix =
        if void_mox && List.mem id spx_mox_regions
        then List.map (fun (zai, d) -> zai, if zai = 110230 then d *. 1e-6 else d) mix
        else mix
      in
      let temp_k =
        match fuel_temp_k with
        | Some t when List.mem id spx_fuel_zone_regions -> t
        | _ -> temp_k
      in
      id, temp_k, mix)
    base
;;

let default_spx_state_branches ?(base = default_spx_region_mixtures) () =
  { suffix = "void"
  ; regions = spx_mox_regions
  ; region_mixtures = spx_state_region_mixtures ~base ~void_mox:true ~fuel_temp_k:None ()
  }
  :: List.map
       (fun t ->
         { suffix = Printf.sprintf "%.0fk" t
         ; regions = spx_fuel_zone_regions
         ; region_mixtures =
             spx_state_region_mixtures ~base ~void_mox:false ~fuel_temp_k:(Some t) ()
         })
       spx_branch_temperatures_k
;;

(* Rows [i * g, (i + 1) * g) of an [N_reg * G] array. *)
let region_rows ~g (arr : float array) idx = Array.sub arr (idx * g) g

(* Appends the [regions] of the collapsed [branch] bundle to [base] as
   [<region>@<suffix>]: region ids, the [N_reg * G] per-region arrays, SPH factors and
   region nuclides. *)
let append_state_branch ~(base : bundle) ~(branch : bundle) ~suffix ~regions =
  let g = Array.length base.meta.energy_bounds_ev - 1 in
  let rec indices acc = function
    | [] -> Ok (List.rev acc)
    | r :: rest ->
      (match find_index_null branch.meta.region_ids r with
       | Null -> Error (Missing_branch_region { branch = suffix; region = r })
       | This i -> indices ((r, i) :: acc) rest)
  in
  match indices [] regions with
  | Error _ as e -> e
  | Ok picks ->
    let name r = r ^ "@" ^ suffix in
    let branch_rows arr =
      Array.concat (List.map (fun (_, i) -> region_rows ~g arr i) picks)
    in
    let esc = base.escape_xs in
    let besc = branch.escape_xs in
    let renamed_assoc assoc =
      List.filter_map
        (fun (r, _) ->
          Array.find_opt (fun (id, _) -> id = r) assoc
          |> Option.map (fun (_, v) -> name r, v))
        picks
      |> Array.of_list
    in
    Ok
      { base with
        meta =
          { base.meta with
            region_ids =
              Array.append
                base.meta.region_ids
                (Array.of_list (List.map (fun (r, _) -> name r) picks))
          }
      ; inv_velocity_s_per_cm =
          Array.append
            base.inv_velocity_s_per_cm
            (branch_rows branch.inv_velocity_s_per_cm)
      ; escape_xs =
          { esc with
            mean_chord_cm =
              Array.append
                esc.mean_chord_cm
                (Array.of_list (List.map (fun (_, i) -> besc.mean_chord_cm.(i)) picks))
          ; dancoff = Array.append esc.dancoff (branch_rows besc.dancoff)
          ; sigma_e_cm_inv =
              Array.append esc.sigma_e_cm_inv (branch_rows besc.sigma_e_cm_inv)
          }
      ; sph_factors = Array.append base.sph_factors (renamed_assoc branch.sph_factors)
      ; region_nuclides =
          Array.append base.region_nuclides (renamed_assoc branch.region_nuclides)
      }
;;

let collapse_bundle_multiregion_branched
  ?(log = Atome_log.noop)
  ?(validate = true)
  ?(channel_streaming = true)
  ?(channel_current = Rational_chord)
  ?(pchip_s0 = true)
  ?(rr_preserve = false)
  ?(subgroup_mutual = 0)
  ?core_map
  ~(target_bounds_ev : Units.ev Units.qty array)
  ?(default_temp_k = 900.0)
  ?(region_mixtures = default_spx_region_mixtures)
  ~(branches : state_branch list)
  (b : bundle)
  : (bundle, Atome_error.Collapse.t) result
  =
  match
    collapse_bundle_multiregion_with_phi
      ~log
      ~validate:false
      ~parallel_regions:true
      ~channel_streaming
      ~channel_current
      ~pchip_s0
      ~rr_preserve
      ~subgroup_mutual
      ?core_map
      ~target_bounds_ev
      ~default_temp_k
      ~region_mixtures
      b
  with
  | Error _ as e -> e
  | Ok (base, nom_phi) ->
    let merged_res =
      match branches with
      | [] -> Ok base
      | [ _ ] ->
        (* Single branch: run directly without freezing/copying [b]. *)
        let br = List.hd branches in
        let br_log = Atome_log.with_tags log [ "branch", br.suffix ] in
        [%log.t.info
          br_log "collapsing state branch" ~regions:(List.length br.regions : int)];
        (match
           collapse_bundle_multiregion_with_phi
             ~log
             ~validate:false
             ~parallel_regions:true
             ~channel_streaming
             ~channel_current
             ~pchip_s0
             ~rr_preserve
             ~subgroup_mutual
             ?core_map
             ?core_map_init_phi:nom_phi
             ~keep_regions:br.regions
             ~target_bounds_ev
             ~default_temp_k
             ~region_mixtures:br.region_mixtures
             b
         with
         | Error _ as e -> e
         | Ok (branch, _) ->
           append_state_branch ~base ~branch ~suffix:br.suffix ~regions:br.regions)
      | _ ->
        (* Multiple independent perturbed branches: fan out across domains via [Par.map]
           with immutable [frozen_bundle] and deterministic branch-order merge + log
           replay (nested region parallelism disabled inside each branch worker). *)
        let fb = freeze_bundle b in
        let tgt_i = Iarray.of_array target_bounds_ev in
        let cm_i =
          Option.map (fun (cols, pitch) -> Iarray.of_array cols, pitch) core_map
        in
        let phi_i =
          Option.map (fun p -> Iarray.of_array (Array.map Iarray.of_array p)) nom_phi
        in
        let n_dom = min 4 (min (Par.default_domains ()) (List.length branches)) in
        let run_branch (br : state_branch) =
          let buf, task_log = Atome_log.buffered_child log in
          let br_log = Atome_log.with_tags task_log [ "branch", br.suffix ] in
          [%log.t.info
            br_log "collapsing state branch" ~regions:(List.length br.regions : int)];
          let b_loc = thaw_bundle fb in
          let tgt_loc = Iarray.to_array tgt_i in
          let cm_loc = Option.map (fun (c, p) -> Iarray.to_array c, p) cm_i in
          let phi_loc =
            Option.map (fun p -> Array.map Iarray.to_array (Iarray.to_array p)) phi_i
          in
          let res =
            collapse_bundle_multiregion_with_phi
              ~log:task_log
              ~validate:false
              ~parallel_regions:false
              ~channel_streaming
              ~channel_current
              ~pchip_s0
              ~rr_preserve
              ~subgroup_mutual
              ?core_map:cm_loc
              ?core_map_init_phi:phi_loc
              ~keep_regions:br.regions
              ~target_bounds_ev:tgt_loc
              ~default_temp_k
              ~region_mixtures:br.region_mixtures
              b_loc
          in
          res, Atome_log.Sink.buffer_entries buf
        in
        let outcomes = Par.map ~domains:n_dom run_branch (Iarray.of_list branches) in
        let rec merge_all acc i = function
          | [] -> Ok acc
          | br :: rest ->
            (match outcomes.(i) with
             | Error exn -> raise exn
             | Ok (res, entries) ->
               Atome_log.replay log entries;
               (match res with
                | Error _ as e -> e
                | Ok (branch, _) ->
                  (match
                     append_state_branch
                       ~base:acc
                       ~branch
                       ~suffix:br.suffix
                       ~regions:br.regions
                   with
                   | Error _ as e -> e
                   | Ok merged -> merge_all merged (i + 1) rest)))
        in
        merge_all base 0 branches
    in
    (match merged_res with
     | Error _ as e -> e
     | Ok merged ->
       if validate
       then (
         match Validate.validate_bundle merged with
         | Error e -> Error (Validation e)
         | Ok () -> Ok merged)
       else Ok merged)
;;
