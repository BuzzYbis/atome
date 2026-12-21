(* SPDX-License-Identifier: MIT *)

(** Internal 0D, coupled multi-region, and whole-core [Core_spectrum] fine-group
    slowing-down spectrum solvers for [Collapse]. *)

open Types
open Atome_error.Collapse
open Import
open Collapse_escape
open Collapse_shielding

(* - functions section - *)

(** Solves the 0D homogeneous critical-buckling slowing-down balance
    [(Sigma_t(g) + D(g) B^2 - Sigma_s0(g,g)) phi(g) = chi(g) + sum_{s!=g} Sigma_s0(g,s) phi(s)]
    directly on a fine-group bundle (e.g. ECCO-1968), returning normalized [(phi, J)]
    where [J(g) = phi(g) / (3 * Sigma_tr(g))] is the P1 current spectrum for transport-XS
    condensation. Resolves fine-group elastic scattering dips (Na-23 2.85 keV, Fe-56 27.7
    keV, O-16 435 keV) and Bondarenko self-shielding in O(G_fine * nnz). *)
let solve_slowing_down_spectrum
  ?(log = Atome_log.noop)
  ?(temp_k = 900.0)
  ?(mixture = default_spx_ic_mox_mixture)
  (b : bundle)
  : (float array * float array, Atome_error.Collapse.t) result
  =
  let g_fine = Array.length b.meta.energy_bounds_ev - 1 in
  let i_del = Array.length b.meta.delayed_lambda_s_inv in
  if g_fine <= 0
  then Error Empty_fine_groups
  else if not (temp_k > 0.0 && temp_k < Float.infinity)
  then Error Non_positive_temperature
  else (
    match resolve_rx_indices ~fn_name:"solve_slowing_down_spectrum" b with
    | Error _ as e -> e
    | Ok rx ->
      let active = select_active_mixture b.nuclides mixture in
      let n_mix = Array.length active in
      if n_mix = 0
      then Error Empty_nuclides
      else (
        let grid = build_ss_grid b in
        let st =
          solve_bondarenko_mixture
            ~energy_bounds_ev:b.meta.energy_bounds_ev
            ~i_del
            ~grid
            ~rx
            ~ng:g_fine
            ~temp_k
            ~all_nuclides:b.nuclides
            ~active
        in
        log_bondarenko_convergence ~log ~solver:"slowing_down" ~temp_k st;
        let phi = Array.make g_fine 0.0 in
        let has_upscat = b.meta.allow_upscatter in
        let solve_for_b2 b2 =
          Array.fill phi 0 g_fine 0.0;
          let max_sweeps = if has_upscat then 32 else 1 in
          let mutable sw = 0 in
          let mutable done_sw = false in
          while sw < max_sweeps && not done_sw do
            let mutable max_diff = 0.0 in
            for dst = 0 to g_fine - 1 do
              let mutable rhs = st.mac_chi.(dst) in
              for k = 0 to n_mix - 1 do
                let nuc, nk = st.active.(k) in
                if Array.length nuc.scatter_l > 0
                then (
                  let s0 = nuc.scatter_l.(0) in
                  let k_off = k * g_fine in
                  for idx = s0.indptr.(dst) to s0.indptr.(dst + 1) - 1 do
                    let src = s0.indices.(idx) in
                    if src <> dst
                    then
                      rhs
                      <- rhs
                         +. (nk
                             *. st.fel_table.(k_off + src)
                             *. s0.values.(idx)
                             *. phi.(src))
                  done)
              done;
              let d_g = 1.0 /. (3.0 *. st.mac_tr.(dst)) in
              let rem =
                Float.max 1e-12 (st.mac_t.(dst) +. (d_g *. b2) -. st.mac_s0_diag.(dst))
              in
              let next = Float.max 0.0 (rhs /. rem) in
              let diff = Float.abs (next -. phi.(dst)) in
              if diff > max_diff then max_diff <- diff;
              phi.(dst) <- next
            done;
            if max_diff < 1e-12 then done_sw <- true;
            sw <- sw + 1
          done;
          let mutable k_val = 0.0 in
          for g = 0 to g_fine - 1 do
            k_val <- k_val +. (st.mac_nuf.(g) *. phi.(g))
          done;
          k_val
        in
        let k0 = solve_for_b2 0.0 in
        if k0 > 1.0
        then (
          let mutable b2_lo = 0.0 in
          let mutable b2_hi = 1.0e-4 in
          let mutable k_hi = solve_for_b2 b2_hi in
          let mutable grow = 0 in
          while k_hi > 1.0 && grow < 40 do
            b2_hi <- b2_hi *. 2.0;
            k_hi <- solve_for_b2 b2_hi;
            grow <- grow + 1
          done;
          if k_hi <= 1.0
          then (
            for _ = 0 to 40 do
              let mid = 0.5 *. (b2_lo +. b2_hi) in
              let km = solve_for_b2 mid in
              if km > 1.0 then b2_lo <- mid else b2_hi <- mid
            done;
            ignore (solve_for_b2 (0.5 *. (b2_lo +. b2_hi)))));
        normalize_phi_and_current ~g_fine ~mac_tr:st.mac_tr phi))
;;

(** Fills [into] with region [mr]'s fission source for the fine flux [phi]: every fissile
    nuclide's production spectrum [n nu sigma_f f phi] spread over the outgoing groups by
    its incident-energy-dependent [chi_matrix] ([chi_prompt] without one). [wf_src] is a
    [g_fine] scratch array. Returns the region's total production per unit volume. *)
let region_fission_source ~rx ~i_del ~g_fine ~wf_src mr ~(phi : float array) ~into =
  Array.fill into 0 g_fine 0.0;
  let mutable tot_p = 0.0 in
  if mr.has_fiss
  then (
    let n_mix = Array.length mr.active in
    for k = 0 to n_mix - 1 do
      let nuc, nk = mr.active.(k) in
      let mutable nuc_p = 0.0 in
      let k_off = k * g_fine in
      for src = 0 to g_fine - 1 do
        let ff = mr.ff_table.(k_off + src) in
        let sf = nuc.sigma_inf.((rx.idx_f * g_fine) + src) in
        let mutable nu_t = nuc.nu_prompt.(src) in
        for d = 0 to i_del - 1 do
          nu_t <- nu_t +. nuc.nu_delayed.((d * g_fine) + src)
        done;
        let w = nk *. nu_t *. ff *. sf *. phi.(src) in
        wf_src.(src) <- w;
        nuc_p <- nuc_p +. w
      done;
      tot_p <- tot_p +. nuc_p;
      if nuc_p > 0.0
      then (
        match nuc.chi_matrix with
        | Some cm ->
          for dst = 0 to g_fine - 1 do
            let mutable acc = 0.0 in
            for idx = cm.indptr.(dst) to cm.indptr.(dst + 1) - 1 do
              let src = cm.indices.(idx) in
              if src >= 0 && src < g_fine
              then acc <- acc +. (cm.values.(idx) *. wf_src.(src))
            done;
            into.(dst) <- into.(dst) +. acc
          done
        | None ->
          for dst = 0 to g_fine - 1 do
            into.(dst) <- into.(dst) +. (nuc_p *. nuc.chi_prompt.(dst))
          done)
    done);
  tot_p
;;

(** Coupled multi-region 1968G slowing-down solver with per-region Bondarenko
    self-shielding, incident-energy [chi_matrix] fission source, and harmonic nodal
    diffusion coupling between regions. *)
let solve_multiregion_slowing_down_spectra
  ?(log = Atome_log.noop)
  ?(channel_streaming = true)
  ?(channel_current = Rational_chord)
  ?(pchip_s0 = true)
  ?(subgroup_mutual = 0)
  ?(default_temp_k = 900.0)
  ?(region_mixtures = default_spx_region_mixtures)
  (b : bundle)
  : (region_spectrum_data array, Atome_error.Collapse.t) result
  =
  let g_fine = Array.length b.meta.energy_bounds_ev - 1 in
  let regs = b.meta.region_ids in
  let r_cnt = Array.length regs in
  let i_del = Array.length b.meta.delayed_lambda_s_inv in
  if g_fine <= 0 || r_cnt = 0
  then Error Empty_groups_or_regions
  else if Array.length b.nuclides = 0
  then Error Empty_nuclides
  else (
    match resolve_rx_indices ~fn_name:"solve_multiregion_slowing_down_spectra" b with
    | Error _ as e -> e
    | Ok rx ->
      let mix_map = Hashtbl.create 16 in
      List.iter
        (fun (id, t_k, mix) -> Hashtbl.replace mix_map id (t_k, mix))
        region_mixtures;
      if r_cnt = 1
      then (
        let reg_id = regs.(0) in
        let t_k, mix =
          match Hashtbl.find_opt mix_map reg_id with
          | Some tm -> tm
          | None -> default_temp_k, default_spx_ic_mox_mixture
        in
        match solve_slowing_down_spectrum ~log ~temp_k:t_k ~mixture:mix b with
        | Error _ as e -> e
        | Ok (phi, cur) ->
          let grid = build_ss_grid b in
          let active = select_active_mixture b.nuclides mix in
          let macro =
            solve_bondarenko_mixture_opt
              ~pchip_s0
              ~subgroup_mutual
              ~energy_bounds_ev:b.meta.energy_bounds_ev
              ~i_del
              ~grid
              ~rx
              ~ng:g_fine
              ~temp_k:t_k
              ~all_nuclides:b.nuclides
              ~active
          in
          log_bondarenko_convergence
            ~log:(Atome_log.with_tags log [ "region", reg_id ])
            ~solver:"region_macro"
            ~temp_k:t_k
            macro;
          Ok [| { reg_id; temp_k = t_k; phi; cur; macro } |])
      else (
        let grid = build_ss_grid b in
        let temps = Array.make r_cnt default_temp_k in
        let vols = Array.make r_cnt 1.0 in
        let b2_ext = Array.make r_cnt 0.0 in
        let macros =
          Array.init r_cnt (fun r ->
            let id = regs.(r) in
            let t_k, mix =
              match Hashtbl.find_opt mix_map id with
              | Some tm -> tm
              | None -> default_temp_k, default_spx_ic_mox_mixture
            in
            temps.(r) <- t_k;
            let v, b2 = spx_region_geom id in
            vols.(r) <- v;
            b2_ext.(r) <- b2;
            let active = select_active_mixture b.nuclides mix in
            let macro =
              solve_bondarenko_mixture_opt
                ~pchip_s0
                ~subgroup_mutual
                ~energy_bounds_ev:b.meta.energy_bounds_ev
                ~i_del
                ~grid
                ~rx
                ~ng:g_fine
                ~temp_k:t_k
                ~all_nuclides:b.nuclides
                ~active
            in
            log_bondarenko_convergence
              ~log:(Atome_log.with_tags log [ "region", id ])
              ~solver:"multiregion"
              ~temp_k:t_k
              macro;
            macro)
        in
        let reg_pos = Hashtbl.create (max 8 r_cnt) in
        Array.iteri (fun i id -> Hashtbl.replace reg_pos id i) regs;
        let edges_raw =
          List.filter_map
            (fun (a, c, g_ij) ->
              match Hashtbl.find_opt reg_pos a, Hashtbl.find_opt reg_pos c with
              | Some ia, Some ic when ia <> ic -> Some (ia, ic, g_ij)
              | _ -> None)
            spx_coupling_pairs
        in
        let edges =
          if edges_raw <> []
          then Array.of_list edges_raw
          else (
            b2_ext.(r_cnt - 1) <- 1.0e-4;
            Array.init (r_cnt - 1) (fun i -> i, i + 1, 2000.0))
        in
        let phi = Array.init r_cnt (fun _ -> Array.make g_fine 0.0) in
        let fiss_src =
          Array.init r_cnt (fun r ->
            if macros.(r).has_fiss
            then Array.copy macros.(r).mac_chi
            else Array.make g_fine 0.0)
        in
        let any_fiss = Array.exists (fun m -> m.has_fiss) macros in
        if not any_fiss then fiss_src.(0).(0) <- 1.0;
        let n_outer = if any_fiss then 16 else 1 in
        let n_inner = if b.meta.allow_upscatter then 16 else 1 in
        let a_mat = Array.make (r_cnt * r_cnt) 0.0 in
        let rhs_vec = Array.make r_cnt 0.0 in
        let wf_src = Array.make g_fine 0.0 in
        let mutable k_est = 1.0 in
        for outer = 0 to n_outer - 1 do
          if outer > 0
          then (
            let mutable tot_p = 0.0 in
            for r = 0 to r_cnt - 1 do
              let p_r =
                region_fission_source
                  ~rx
                  ~i_del
                  ~g_fine
                  ~wf_src
                  macros.(r)
                  ~phi:phi.(r)
                  ~into:fiss_src.(r)
              in
              tot_p <- tot_p +. (vols.(r) *. p_r)
            done;
            if tot_p > 0.0
            then (
              k_est <- tot_p;
              let inv_p = 1.0 /. tot_p in
              for r = 0 to r_cnt - 1 do
                for g = 0 to g_fine - 1 do
                  fiss_src.(r).(g) <- fiss_src.(r).(g) *. inv_p
                done
              done));
          for sw = 0 to n_inner - 1 do
            ignore sw;
            for dst = 0 to g_fine - 1 do
              Array.fill a_mat 0 (r_cnt * r_cnt) 0.0;
              for r = 0 to r_cnt - 1 do
                let mr = macros.(r) in
                let d_g = 1.0 /. (3.0 *. mr.mac_tr.(dst)) in
                a_mat.((r * r_cnt) + r)
                <- vols.(r)
                   *. Float.max
                        1e-12
                        (mr.mac_t.(dst) +. (d_g *. b2_ext.(r)) -. mr.mac_s0_diag.(dst));
                let mutable scat_off = 0.0 in
                let n_mix = Array.length mr.active in
                for k = 0 to n_mix - 1 do
                  let nuc, nk = mr.active.(k) in
                  if Array.length nuc.scatter_l > 0
                  then (
                    let s0 = nuc.scatter_l.(0) in
                    let k_off = k * g_fine in
                    for idx = s0.indptr.(dst) to s0.indptr.(dst + 1) - 1 do
                      let src = s0.indices.(idx) in
                      if src <> dst
                      then
                        scat_off
                        <- scat_off
                           +. (nk
                               *. mr.fel_table.(k_off + src)
                               *. s0.values.(idx)
                               *. phi.(r).(src))
                    done)
                done;
                rhs_vec.(r) <- vols.(r) *. (fiss_src.(r).(dst) +. scat_off)
              done;
              for e = 0 to Array.length edges - 1 do
                let ia, ic, g_ij = edges.(e) in
                let d_a = 1.0 /. (3.0 *. macros.(ia).mac_tr.(dst)) in
                let d_c = 1.0 /. (3.0 *. macros.(ic).mac_tr.(dst)) in
                let k_ac = 2.0 *. d_a *. d_c /. Float.max 1e-30 (d_a +. d_c) *. g_ij in
                a_mat.((ia * r_cnt) + ia) <- a_mat.((ia * r_cnt) + ia) +. k_ac;
                a_mat.((ic * r_cnt) + ic) <- a_mat.((ic * r_cnt) + ic) +. k_ac;
                a_mat.((ia * r_cnt) + ic) <- a_mat.((ia * r_cnt) + ic) -. k_ac;
                a_mat.((ic * r_cnt) + ia) <- a_mat.((ic * r_cnt) + ia) -. k_ac
              done;
              solve_linear_inplace r_cnt a_mat rhs_vec;
              for r = 0 to r_cnt - 1 do
                phi.(r).(dst) <- Float.max 0.0 rhs_vec.(r)
              done
            done
          done
        done;
        let _ = k_est in
        (* Unnormalized fluxes: [normalize_phi_and_current] rescales [phi.(i)] in place,
           and a colorset channel current reads its neighbours' fluxes on the common
           scale. Cache [hex_prism_escape] by pitch so all 5 single-assembly channels
           share one 96x96x96 geometry discretization instead of recomputing it 5x. *)
        let phi_raw = Array.map Array.copy phi in
        let prism_cache : (float, prism_escape) Hashtbl.t = Hashtbl.create 4 in
        let prism_of pitch_cm =
          match Hashtbl.find_opt prism_cache pitch_cm with
          | Some esc -> esc
          | None ->
            let esc = hex_prism_escape ~pitch_cm in
            Hashtbl.replace prism_cache pitch_cm esc;
            esc
        in
        let channel_current_of i =
          match spx_channel_chord_cm regs.(i), channel_current with
          | Some chord, Colorset_first_flight when channel_streaming ->
            let neighbours =
              Array.fold_left
                (fun acc (ia, ic, g_ij) ->
                  let nb = if ia = i then Some ic else if ic = i then Some ia else None in
                  match nb with
                  | Some j -> (g_ij, phi_raw.(j), macros.(j).mac_tr) :: acc
                  | None -> acc)
                []
                edges
            in
            Some
              (colorset_channel_current
                 (prism_of chord)
                 ~mac_tr:macros.(i).mac_tr
                 ~phi:phi_raw.(i)
                 ~neighbours)
          | _ -> None
        in
        let rec build_out i acc =
          if i >= r_cnt
          then Ok (Array.of_list (List.rev acc))
          else (
            let escape =
              match spx_channel_chord_cm regs.(i) with
              | Some chord when channel_streaming -> 1.0 /. chord
              | _ -> 0.0
            in
            let current = channel_current_of i in
            match
              normalize_phi_and_current
                ~escape
                ?current
                ~g_fine
                ~mac_tr:macros.(i).mac_tr
                phi.(i)
            with
            | Error _ as e -> e
            | Ok (phi_n, cur_n) ->
              build_out
                (i + 1)
                ({ reg_id = regs.(i)
                 ; temp_k = temps.(i)
                 ; phi = phi_n
                 ; cur = cur_n
                 ; macro = macros.(i)
                 }
                 :: acc))
        in
        build_out 0 []))
;;

(* Fine-group whole-core spectra of a core loading *)

(** [Core_spectrum.region_data] of region [mr] (network solution [phi]): removal
    [Sigma_t - Sigma_s(g -> g)], [D = 1 / (3 Sigma_tr)], [nu Sigma_f], the fission
    spectrum of [region_fission_source] normalized, and the off-diagonal self-shielded
    scattering rows [sum_k n_k f_el,k(src) sigma_s0,k(src -> dst)], as the network uses
    them. *)
let core_region_data ~rx ~i_del ~g_fine ~escape mr ~(phi : float array)
  : Core_spectrum.region_data
  =
  let chi = Array.make g_fine 0.0 in
  let wf_src = Array.make g_fine 0.0 in
  let p = region_fission_source ~rx ~i_del ~g_fine ~wf_src mr ~phi ~into:chi in
  let chi_sum = Array.fold_left ( +. ) 0.0 chi in
  if p > 0.0 && chi_sum > 0.0
  then
    for g = 0 to g_fine - 1 do
      chi.(g) <- chi.(g) /. chi_sum
    done
  else Array.fill chi 0 g_fine 0.0;
  let acc = Array.make g_fine 0.0 in
  let seen = Array.make g_fine false in
  let ptr = Array.make (g_fine + 1) 0 in
  let src_l = ref [] in
  let val_l = ref [] in
  let cnt = ref 0 in
  for dst = 0 to g_fine - 1 do
    let touched = ref [] in
    Array.iteri
      (fun k ((nuc : nuclide_data), nk) ->
        if Array.length nuc.scatter_l > 0
        then (
          let s0 = nuc.scatter_l.(0) in
          for idx = s0.indptr.(dst) to s0.indptr.(dst + 1) - 1 do
            let src = s0.indices.(idx) in
            if src <> dst
            then (
              acc.(src)
              <- acc.(src) +. (nk *. mr.fel_table.((k * g_fine) + src) *. s0.values.(idx));
              if not seen.(src)
              then (
                seen.(src) <- true;
                touched := src :: !touched))
          done))
      mr.active;
    List.iter
      (fun src ->
        if acc.(src) <> 0.0
        then (
          src_l := src :: !src_l;
          val_l := acc.(src) :: !val_l;
          incr cnt);
        acc.(src) <- 0.0;
        seen.(src) <- false)
      (List.rev !touched);
    ptr.(dst + 1) <- !cnt
  done;
  { sig_rem =
      Array.init g_fine (fun g -> Float.max 1e-12 (mr.mac_t.(g) -. mr.mac_s0_diag.(g)))
  ; diff =
      Array.init g_fine (fun g ->
        1.0 /. (3.0 *. Float.max 1e-12 (mr.mac_tr.(g) +. escape)))
  ; nu_sig_f = Array.copy mr.mac_nuf
  ; chi
  ; scat_indptr = ptr
  ; scat_src = Array.of_list (List.rev !src_l)
  ; scat_val = Array.of_list (List.rev !val_l)
  }
;;

(** Replaces the network spectra [net] (one per bundle region, as
    [solve_multiregion_slowing_down_spectra] returns them) by those of the fine-group
    whole-core model of the core map [core_map] (assemblies and pitch; [Core_spectrum],
    all rods withdrawn): each region's volume-integrated flux and its sign-weighted
    current (axial + radial), which [w1_spectrum] then uses for the transport terms.
    Regions with no node in the core map (e.g. the diluent of the nominal core) keep the
    network spectra. The network spectra are the starting guess. *)
let solve_core_map_spectra
  ?(log = Atome_log.noop)
  ?(channel_streaming = true)
  ?init_phi
  ~core_map
  (b : bundle)
  (net : region_spectrum_data array)
  : (region_spectrum_data array * float array array, Atome_error.Collapse.t) result
  =
  let g_fine = Array.length b.meta.energy_bounds_ev - 1 in
  let i_del = Array.length b.meta.delayed_lambda_s_inv in
  let regs = Array.map (fun (r : region_spectrum_data) -> r.reg_id) net in
  let escape_of reg_id =
    match spx_channel_chord_cm reg_id with
    | Some chord when channel_streaming -> 1.0 /. chord
    | _ -> 0.0
  in
  let region name =
    let rec find i =
      if i >= Array.length regs
      then None
      else if regs.(i) = name
      then Some i
      else find (i + 1)
    in
    find 0
  in
  match resolve_rx_indices ~fn_name:"solve_core_map_spectra" b with
  | Error _ as e -> e
  | Ok rx ->
    let cols, pitch_cm = core_map in
    (match Core_spectrum.spx_layout ~pitch_cm ~region cols with
     | Error e -> Error (Core_spectrum e)
     | Ok layout ->
       let data =
         Array.map
           (fun (r : region_spectrum_data) ->
             core_region_data
               ~rx
               ~i_del
               ~g_fine
               ~escape:(escape_of r.reg_id)
               r.macro
               ~phi:r.phi)
           net
       in
       let init = Array.map (fun (r : region_spectrum_data) -> r.phi) net in
       (match Core_spectrum.solve ~log ?init_phi layout data ~init with
        | Error e -> Error (Core_spectrum e)
        | Ok sol ->
          let k_eff = sol.k_eff in
          let outers = sol.outers in
          [%log.t.info log "core-map spectrum solved" (k_eff : float) (outers : int)];
          let is_channel_region reg_id = Option.is_some (spx_channel_chord_cm reg_id) in
          Array.iteri
            (fun i (r : region_spectrum_data) ->
              if sol.region_volume.(i) > 0.0
              then (
                let is_channel = is_channel_region r.reg_id in
                let raw_cur =
                  if is_channel
                  then sol.region_current_face.(i)
                  else sol.region_current.(i)
                in
                let sum a = Array.fold_left ( +. ) 0.0 a in
                let all = sum raw_cur in
                let radial_share =
                  if all > 0.0
                  then sum sol.region_current_radial.(i) /. all
                  else Float.nan
                in
                let counterflow_groups =
                  Array.fold_left (fun n c -> if c <= 0.0 then n + 1 else n) 0 raw_cur
                in
                let region = r.reg_id in
                [%log.t.info
                  log
                    "core-map region current"
                    (region : string)
                    (is_channel : bool)
                    (radial_share : float)
                    (counterflow_groups : int)]))
            net;
          let rec build i acc =
            if i >= Array.length net
            then Ok (Array.of_list (List.rev acc), sol.node_phi)
            else (
              let r = net.(i) in
              if not (sol.region_volume.(i) > 0.0)
              then build (i + 1) (r :: acc)
              else (
                let esc = escape_of r.reg_id in
                let raw_cur =
                  if is_channel_region r.reg_id
                  then sol.region_current_face.(i)
                  else sol.region_current.(i)
                in
                let b1_cur =
                  Array.init g_fine (fun g ->
                    sol.region_flux.(i).(g)
                    /. (3.0 *. Float.max 1e-12 (r.macro.mac_tr.(g) +. esc)))
                in
                let mutable pos_cur_sum = 0.0 in
                let mutable pos_b1_sum = 0.0 in
                for g = 0 to g_fine - 1 do
                  if raw_cur.(g) > 0.0
                  then (
                    pos_cur_sum <- pos_cur_sum +. raw_cur.(g);
                    pos_b1_sum <- pos_b1_sum +. b1_cur.(g))
                done;
                let scale = if pos_b1_sum > 0.0 then pos_cur_sum /. pos_b1_sum else 1.0 in
                let cur_clean =
                  Array.init g_fine (fun g ->
                    if raw_cur.(g) > 0.0 then raw_cur.(g) else scale *. b1_cur.(g))
                in
                match
                  normalize_phi_and_current
                    ~escape:esc
                    ~current:cur_clean
                    ~g_fine
                    ~mac_tr:r.macro.mac_tr
                    (Array.copy sol.region_flux.(i))
                with
                | Error _ as e -> e
                | Ok (phi, cur) -> build (i + 1) ({ r with phi; cur } :: acc)))
          in
          build 0 []))
;;
