(* SPDX-License-Identifier: MIT *)

(** Internal reaction-index resolution, [(sqrt(T), ln(sigma0))] self-shielding grids,
    Bondarenko/subgroup mixture solvers, and flux/current normalization for [Collapse]. *)

open Atome_units
open Types
open Atome_error.Collapse
open Checks
open Import
module F = Stdlib_upstream_compatible.Float_u

(* - types section - *)

type rx_indices =
  { idx_t : int
  ; idx_a : int
  ; idx_c : int
  ; idx_f : int
  ; idx_n2n : int
  ; idx_n3n : int or_null
  ; idx_np : int or_null
  ; idx_na : int or_null
  ; idx_inel : int or_null
  ; idx_ss_t : int or_null
  ; idx_ss_c : int or_null
  ; idx_ss_f : int or_null
  ; idx_ss_el : int or_null
  ; idx_ss_p1 : int or_null
  }

type ss_grid =
  { n_rx_ss : int
  ; n_t : int
  ; n_s0 : int
  ; sqrt_t : float array
  ; ln_s0_asc : float array
  ; s0_orig_idx : int array
  ; s0_top : float
  }

type region_macro_state =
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
  (** groups whose [sigma0] fixed point hit the 16-pass cap before [1e-5] *)
  ; ss_worst_rel_change : float (** largest last relative [sigma0] change among them *)
  }

type region_spectrum_data =
  { reg_id : string
  ; temp_k : float
  ; phi : float array
  ; cur : float array
  ; macro : region_macro_state
  }

(* - functions section - *)

(* Reaction indexing and Bondarenko self-shielding *)

(** First nuclide whose [f_factors] is not [N_rx_ss * N_T * N_s0 * G] long: the Bondarenko
    lookups index it unchecked, and the pipeline collapses the raw bundle before [Writer]
    validates it. *)
let check_f_factor_lengths ~fn_name (b : bundle) : (unit, Atome_error.Collapse.t) result =
  let expected =
    Array.length b.meta.rx_ss_names
    * Array.length b.meta.temperature_grid_k
    * Array.length b.meta.sigma0_grid_b
    * (Array.length b.meta.energy_bounds_ev - 1)
  in
  match Array.find_opt (fun nuc -> Array.length nuc.f_factors <> expected) b.nuclides with
  | None -> Ok ()
  | Some nuc ->
    Error
      (F_factors_length_mismatch
         { fn_name
         ; zai = Nuclide_id.to_int nuc.zai
         ; got = Array.length nuc.f_factors
         ; expected
         })
;;

(** Required reaction indices of [b], after checking every nuclide's f-factor table shape
    (every collapse and slowing-down entry point resolves these first). *)
let resolve_rx_indices ~fn_name (b : bundle) : (rx_indices, Atome_error.Collapse.t) result
  =
  match check_f_factor_lengths ~fn_name b with
  | Error _ as e -> e
  | Ok () ->
    (match
       ( find_index_null b.meta.rx_names "total"
       , find_index_null b.meta.rx_names "absorption"
       , find_index_null b.meta.rx_names "capture"
       , find_index_null b.meta.rx_names "fission"
       , find_index_null b.meta.rx_names "n2n" )
     with
     | This idx_t, This idx_a, This idx_c, This idx_f, This idx_n2n ->
       Ok
         { idx_t
         ; idx_a
         ; idx_c
         ; idx_f
         ; idx_n2n
         ; idx_n3n = find_index_null b.meta.rx_names "n3n"
         ; idx_np = find_index_null b.meta.rx_names "np"
         ; idx_na = find_index_null b.meta.rx_names "nalpha"
         ; idx_inel = find_index_null b.meta.rx_names "inelastic"
         ; idx_ss_t = find_index_null b.meta.rx_ss_names "total"
         ; idx_ss_c = find_index_null b.meta.rx_ss_names "capture"
         ; idx_ss_f = find_index_null b.meta.rx_ss_names "fission"
         ; idx_ss_el = find_index_null b.meta.rx_ss_names "elastic"
         ; idx_ss_p1 = find_index_null b.meta.rx_ss_names "p1_transport"
         }
     | _ -> Error (Missing_required_reaction fn_name))
;;

let build_ss_grid (b : bundle) : ss_grid =
  let n_rx_ss = Array.length b.meta.rx_ss_names in
  let n_t = Array.length b.meta.temperature_grid_k in
  let n_s0 = Array.length b.meta.sigma0_grid_b in
  let sqrt_t =
    Array.init n_t (fun i -> Float.sqrt (Units.to_float b.meta.temperature_grid_k.(i)))
  in
  let s0_pairs =
    Array.init n_s0 (fun i ->
      Float.log (Float.max 1e-12 (Units.to_float b.meta.sigma0_grid_b.(i))), i)
  in
  Array.sort (fun (a, _) (c, _) -> Float.compare a c) s0_pairs;
  let ln_s0_asc = Array.map fst s0_pairs in
  let s0_orig_idx = Array.map snd s0_pairs in
  let s0_top = if n_s0 > 0 then Float.exp ln_s0_asc.(n_s0 - 1) else 1.0e10 in
  { n_rx_ss; n_t; n_s0; sqrt_t; ln_s0_asc; s0_orig_idx; s0_top }
;;

let temp_bracket ~grid temp_k =
  let n_t = grid.n_t in
  let st_q = Float.sqrt temp_k in
  if n_t <= 1 || st_q <= grid.sqrt_t.(0)
  then 0, 0, 0.0
  else if st_q >= grid.sqrt_t.(n_t - 1)
  then n_t - 1, n_t - 1, 0.0
  else (
    let mutable lo = 0 in
    for i = 0 to n_t - 2 do
      if grid.sqrt_t.(i) <= st_q then lo <- i
    done;
    let hi = lo + 1 in
    let w = (st_q -. grid.sqrt_t.(lo)) /. (grid.sqrt_t.(hi) -. grid.sqrt_t.(lo)) in
    lo, hi, Float.max 0.0 (Float.min 1.0 w))
;;

(** Returns [#(o0, o1, ws)] where [o0, o1] are unsorted indices into [f_factors] and [ws]
    in [0, 1] is the log-space interpolation weight for [s0_val]. Checked [@zero_alloc]. *)
let[@zero_alloc] sigma0_bracket (grid : ss_grid) (s0_val : float) : #(int * int * float#) =
  let n_s0 = grid.n_s0 in
  if n_s0 <= 1
  then #(0, 0, F.of_float 0.0)
  else (
    let ls = Float.log (Float.max 1e-12 s0_val) in
    let ln_asc = grid.ln_s0_asc in
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Branch guard guarantees [n_s0 >= 2], and [build_ss_grid] allocates both
       [ln_s0_asc] and [s0_orig_idx] of length [n_s0]. Binary search keeps
       [0 <= lo < mid < hi <= n_s0 - 1]. *)
    if ls <= Array.unsafe_get ln_asc 0
    then
      #( Array.unsafe_get grid.s0_orig_idx 0
       , Array.unsafe_get grid.s0_orig_idx 0
       , F.of_float 0.0 )
    else if ls >= Array.unsafe_get ln_asc (n_s0 - 1)
    then
      #( Array.unsafe_get grid.s0_orig_idx (n_s0 - 1)
       , Array.unsafe_get grid.s0_orig_idx (n_s0 - 1)
       , F.of_float 0.0 )
    else (
      let mutable lo = 0 in
      let mutable hi = n_s0 - 1 in
      while hi - lo > 1 do
        let mid = (lo + hi) lsr 1 in
        if Array.unsafe_get ln_asc mid <= ls then lo <- mid else hi <- mid
      done;
      let lo_v = Array.unsafe_get ln_asc lo in
      let hi_v = Array.unsafe_get ln_asc hi in
      let w = Float.max 0.0 (Float.min 1.0 ((ls -. lo_v) /. (hi_v -. lo_v))) in
      #( Array.unsafe_get grid.s0_orig_idx lo
       , Array.unsafe_get grid.s0_orig_idx hi
       , F.of_float w )))
;;

(* --------------------------------- UNSAFE --------------------------------- *)

(** Bilinear [(sqrt(T), ln(sigma0))] lookup in [nuc.f_factors] using a precomputed
    [sigma0_bracket]. Checked [@zero_alloc]. *)
let[@inline] [@zero_alloc] interp_f_bracket
  ~(grid : ss_grid)
  ~it0
  ~it1
  ~wt
  ~ng
  (nuc : nuclide_data)
  ~rx_ss_opt
  ~g
  ~o0
  ~o1
  ~(ws : float#)
  : float#
  =
  match rx_ss_opt with
  | Null -> F.of_float 1.0
  | This rx_ss ->
    if grid.n_rx_ss = 0 || grid.n_t = 0 || grid.n_s0 = 0
    then F.of_float 1.0
    else (
      let n_t = grid.n_t in
      let n_s0 = grid.n_s0 in
      let ff = nuc.f_factors in
      let base0 = (((rx_ss * n_t) + it0) * n_s0 * ng) + g in
      let base1 = (((rx_ss * n_t) + it1) * n_s0 * ng) + g in
      let stride_s0 = ng in
      let ws_f = F.to_float ws in
      let one_m_ws = 1.0 -. ws_f in
      (* ------------------------------ UNSAFE ------------------------------ *)
      (* SAFETY: [check_f_factor_lengths] verified
         [Array.length ff = n_rx_ss * n_t * n_s0 * ng]; [0 <= rx_ss < n_rx_ss],
         [0 <= it0, it1 < n_t], [0 <= o0, o1 < n_s0], and [0 <= g < ng]. *)
      let v0 =
        (one_m_ws *. Array.unsafe_get ff (base0 + (o0 * stride_s0)))
        +. (ws_f *. Array.unsafe_get ff (base0 + (o1 * stride_s0)))
      in
      let v1 =
        (one_m_ws *. Array.unsafe_get ff (base1 + (o0 * stride_s0)))
        +. (ws_f *. Array.unsafe_get ff (base1 + (o1 * stride_s0)))
      in
      (* ------------------------------ UNSAFE ------------------------------ *)
      F.of_float (((1.0 -. wt) *. v0) +. (wt *. v1)))
;;

let select_active_mixture (nuclides : nuclide_data array) (mixture : (int * float) list) =
  let mix_tbl = Hashtbl.create 32 in
  List.iter (fun (z, d) -> if d > 0.0 then Hashtbl.replace mix_tbl z d) mixture;
  let matched =
    Array.to_list nuclides
    |> List.filter_map (fun nuc ->
      let z = Nuclide_id.to_int nuc.zai in
      match Hashtbl.find_opt mix_tbl z with
      | Some d -> Some (nuc, d)
      | None -> None)
  in
  if matched <> []
  then Array.of_list matched
  else Array.map (fun nuc -> nuc, 1.0) nuclides
;;

(** Solves the Bondarenko background cross section [sigma0_{k,g}] per nuclide in a
    homogeneous mixture and evaluates self-shielded macroscopic cross sections and
    f-factors. *)
let solve_bondarenko_mixture_opt
  ~pchip_s0
  ~subgroup_mutual
  ~(energy_bounds_ev : Units.ev Units.qty array)
  ~i_del
  ~grid
  ~rx
  ~ng
  ~temp_k
  ~(all_nuclides : nuclide_data array)
  ~active
  : region_macro_state
  =
  let n_mix = Array.length active in
  let it0, it1, wt = temp_bracket ~grid temp_k in
  let zai_idx = Hashtbl.create (max 8 (Array.length all_nuclides)) in
  Array.iteri
    (fun i (n : nuclide_data) -> Hashtbl.replace zai_idx (Nuclide_id.to_int n.zai) i)
    all_nuclides;
  let active_idx =
    Array.map
      (fun ((n : nuclide_data), _) -> Hashtbl.find zai_idx (Nuclide_id.to_int n.zai))
      active
  in
  let off_diag_p0 =
    Array.init n_mix (fun k ->
      let nuc, _ = active.(k) in
      let col_sum = Array.make ng 0.0 in
      if Array.length nuc.scatter_l > 0
      then (
        let s0 = nuc.scatter_l.(0) in
        for dst = 0 to ng - 1 do
          for idx = s0.indptr.(dst) to s0.indptr.(dst + 1) - 1 do
            let src = s0.indices.(idx) in
            if src >= 0 && src < ng && src <> dst
            then col_sum.(src) <- col_sum.(src) +. s0.values.(idx)
          done
        done);
      col_sum)
  in
  let p1_out_inf =
    Array.init n_mix (fun k ->
      let nuc, _ = active.(k) in
      let col_sum = Array.make ng 0.0 in
      if Array.length nuc.scatter_l > 1
      then (
        let s1 = nuc.scatter_l.(1) in
        for dst = 0 to ng - 1 do
          for idx = s1.indptr.(dst) to s1.indptr.(dst + 1) - 1 do
            let src = s1.indices.(idx) in
            if src >= 0 && src < ng then col_sum.(src) <- col_sum.(src) +. s1.values.(idx)
          done
        done);
      col_sum)
  in
  let mac_t = Array.make ng 0.0 in
  let mac_tr = Array.make ng 0.0 in
  let mac_nuf = Array.make ng 0.0 in
  let mac_s0_diag = Array.make ng 0.0 in
  let mac_chi = Array.make ng 0.0 in
  let s0_by_k = Array.make (n_mix * ng) grid.s0_top in
  let ft_table = Array.make (n_mix * ng) 1.0 in
  let fc_table = Array.make (n_mix * ng) 1.0 in
  let fel_table = Array.make (n_mix * ng) 1.0 in
  let ff_table = Array.make (n_mix * ng) 1.0 in
  let fp1_table = Array.make (n_mix * ng) 1.0 in
  let s0_cur = Array.make n_mix grid.s0_top in
  let s0_next = Array.make n_mix grid.s0_top in
  let contrib = Array.make n_mix 0.0 in
  let use_sg = subgroup_mutual >= 2 && ng >= 100 in
  let s0_asc_b = Array.map Float.exp grid.ln_s0_asc in
  let rx_ss_opts =
    [| rx.idx_ss_t; rx.idx_ss_c; rx.idx_ss_f; rx.idx_ss_el; rx.idx_ss_p1 |]
  in
  let build_t_curve_into (ys : float array) (nuc : nuclide_data) rx_ss_opt g =
    match rx_ss_opt with
    | Null -> Array.fill ys 0 grid.n_s0 1.0
    | This rx_ss ->
      let base0 = (((rx_ss * grid.n_t) + it0) * grid.n_s0 * ng) + g in
      let base1 = (((rx_ss * grid.n_t) + it1) * grid.n_s0 * ng) + g in
      for i = 0 to grid.n_s0 - 1 do
        let oi = grid.s0_orig_idx.(i) in
        let v0 = nuc.f_factors.(base0 + (oi * ng)) in
        let v1 = nuc.f_factors.(base1 + (oi * ng)) in
        ys.(i) <- ((1.0 -. wt) *. v0) +. (wt *. v1)
      done
  in
  let eval_curve_u (ys, slopes) (ls : float#) : float# =
    if pchip_s0
    then Subgroup.eval_pchip_u ~xs:grid.ln_s0_asc ~ys ~slopes ls
    else (
      let lsf = F.to_float ls in
      let n = grid.n_s0 in
      if n <= 1 || lsf <= grid.ln_s0_asc.(0)
      then F.of_float ys.(0)
      else if lsf >= grid.ln_s0_asc.(n - 1)
      then F.of_float ys.(n - 1)
      else (
        let mutable lo = 0 in
        let mutable hi = n - 1 in
        while hi - lo > 1 do
          let mid = (lo + hi) lsr 1 in
          if grid.ln_s0_asc.(mid) <= lsf then lo <- mid else hi <- mid
        done;
        let w =
          (lsf -. grid.ln_s0_asc.(lo)) /. (grid.ln_s0_asc.(hi) -. grid.ln_s0_asc.(lo))
        in
        F.of_float (((1.0 -. w) *. ys.(lo)) +. (w *. ys.(hi)))))
  in
  (* Evaluate all 5 self-shielded reaction curves for nuclide [k] at [s0] using a single
     [Float.log] and a single binary search / Hermite bracket across all 5 reactions. *)
  let eval_curves_5 cs k s0 : #(float# * float# * float# * float# * float#) =
    let ck = cs.(k) in
    let ls = F.of_float (Float.log (Float.max 1e-12 s0)) in
    if pchip_s0
    then (
      let #(lo, hi, h00, h10_h, h01, h11_h) =
        Subgroup.pchip_bracket ~xs:grid.ln_s0_asc ls
      in
      let[@inline always] ev ri =
        let ys, slopes = ck.(ri) in
        Subgroup.eval_pchip_bracket_u ~ys ~slopes ~lo ~hi ~h00 ~h10_h ~h01 ~h11_h
      in
      #(ev 0, ev 1, ev 2, ev 3, ev 4))
    else (
      let lsf = F.to_float ls in
      let n = grid.n_s0 in
      let lo, hi, w =
        if n <= 1 || lsf <= grid.ln_s0_asc.(0)
        then 0, 0, 0.0
        else if lsf >= grid.ln_s0_asc.(n - 1)
        then n - 1, n - 1, 0.0
        else (
          let mutable lo = 0 in
          let mutable hi = n - 1 in
          while hi - lo > 1 do
            let mid = (lo + hi) lsr 1 in
            if grid.ln_s0_asc.(mid) <= lsf then lo <- mid else hi <- mid
          done;
          let w =
            (lsf -. grid.ln_s0_asc.(lo)) /. (grid.ln_s0_asc.(hi) -. grid.ln_s0_asc.(lo))
          in
          lo, hi, w)
      in
      let one_m_w = 1.0 -. w in
      let[@inline always] ev ri =
        let ys, _ = ck.(ri) in
        F.of_float ((one_m_w *. ys.(lo)) +. (w *. ys.(hi)))
      in
      #(ev 0, ev 1, ev 2, ev 3, ev 4))
  in
  let densities = if use_sg then Array.map snd active else [||] in
  let curves_opt =
    if pchip_s0 || use_sg
    then
      Some
        (Array.init n_mix (fun _ ->
           Array.init 5 (fun _ ->
             Array.make grid.n_s0 1.0, if pchip_s0 then Array.make grid.n_s0 0.0 else [||])))
    else None
  in
  let sg_sig_t_inf = if use_sg then Array.make n_mix 0.0 else [||] in
  let sg_ft_bond = if use_sg then Array.make n_mix 1.0 else [||] in
  let mutable chi_weight_tot = 0.0 in
  let mutable unconverged = 0 in
  let mutable worst_rel = 0.0 in
  for g = 0 to ng - 1 do
    (match curves_opt with
     | Some cs ->
       for k = 0 to n_mix - 1 do
         let nuc, _ = active.(k) in
         let ys0, sl0 = cs.(k).(0) in
         build_t_curve_into ys0 nuc rx_ss_opts.(0) g;
         if pchip_s0
         then Subgroup.pchip_slopes_into ~xs:grid.ln_s0_asc ~ys:ys0 ~slopes:sl0
       done
     | None -> ());
    for k = 0 to n_mix - 1 do
      s0_cur.(k) <- grid.s0_top
    done;
    let mutable iter = 0 in
    let mutable converged = false in
    let mutable last_rel = 0.0 in
    while iter < 16 && not converged do
      let mutable tot_cm_inv = 0.0 in
      for k = 0 to n_mix - 1 do
        let nuc, nk = active.(k) in
        let ft =
          match curves_opt with
          | Some cs when pchip_s0 ->
            F.to_float
              (eval_curve_u
                 cs.(k).(0)
                 (F.of_float (Float.log (Float.max 1e-12 s0_cur.(k)))))
          | _ ->
            let #(o0, o1, ws) = sigma0_bracket grid s0_cur.(k) in
            F.to_float
              (interp_f_bracket
                 ~grid
                 ~it0
                 ~it1
                 ~wt
                 ~ng
                 nuc
                 ~rx_ss_opt:rx.idx_ss_t
                 ~g
                 ~o0
                 ~o1
                 ~ws)
        in
        let c = nk *. ft *. nuc.sigma_inf.((rx.idx_t * ng) + g) in
        contrib.(k) <- c;
        tot_cm_inv <- tot_cm_inv +. c
      done;
      let mutable max_rel = 0.0 in
      for k = 0 to n_mix - 1 do
        let _, nk = active.(k) in
        let v = Float.max 1e-3 ((tot_cm_inv -. contrib.(k)) /. nk) in
        let rel = Float.abs (v -. s0_cur.(k)) /. Float.max 1e-12 (Float.abs v) in
        if rel > max_rel then max_rel <- rel;
        s0_next.(k) <- v
      done;
      for k = 0 to n_mix - 1 do
        s0_cur.(k) <- s0_next.(k)
      done;
      if max_rel < 1e-5 then converged <- true;
      last_rel <- max_rel;
      iter <- iter + 1
    done;
    if not converged
    then (
      unconverged <- unconverged + 1;
      if last_rel > worst_rel then worst_rel <- last_rel);
    (* Populate reaction curves ri = 1..4 only after Bondarenko convergence. *)
    (match curves_opt with
     | Some cs ->
       for k = 0 to n_mix - 1 do
         let nuc, _ = active.(k) in
         for ri = 1 to 4 do
           let ys, sl = cs.(k).(ri) in
           build_t_curve_into ys nuc rx_ss_opts.(ri) g;
           if pchip_s0 then Subgroup.pchip_slopes_into ~xs:grid.ln_s0_asc ~ys ~slopes:sl
         done
       done
     | None -> ());
    let sg_eff_opt =
      match curves_opt with
      | Some cs when use_sg ->
        for k = 0 to n_mix - 1 do
          let nuc, _ = active.(k) in
          sg_sig_t_inf.(k) <- nuc.sigma_inf.((rx.idx_t * ng) + g);
          sg_ft_bond.(k)
          <- F.to_float
               (eval_curve_u
                  cs.(k).(0)
                  (F.of_float (Float.log (Float.max 1e-12 s0_cur.(k)))))
        done;
        let tables =
          Array.init n_mix (fun k ->
            let ys, _ = cs.(k).(0) in
            let tbl, _ =
              Subgroup.fit_probability_table
                ~n_bands:subgroup_mutual
                ~sig_t_inf:sg_sig_t_inf.(k)
                ~s0_grid:s0_asc_b
                ~ft_vals:ys
            in
            tbl)
        in
        Some
          (Subgroup.eval_mutual_shielding_5
             ~densities
             ~sig_t_inf:sg_sig_t_inf
             ~ft_bond:sg_ft_bond
             ~tables
             ~eval_f5:(eval_curves_5 cs)
             ())
      | _ -> None
    in
    let mutable st_acc = 0.0 in
    let mutable str_acc = 0.0 in
    let mutable nuf_acc = 0.0 in
    let mutable s0d_acc = 0.0 in
    for k = 0 to n_mix - 1 do
      let nuc, nk = active.(k) in
      let s0k = s0_cur.(k) in
      let k_g = (k * ng) + g in
      s0_by_k.(k_g) <- s0k;
      let ft, fc, ff, fel, fp1 =
        match sg_eff_opt with
        | Some eff ->
          let e = eff.(k) in
          e.ft, e.fc, e.ff, e.fel, e.fp1
        | None ->
          (match curves_opt with
           | Some cs when pchip_s0 ->
             let #(ft_u, fc_u, ff_u, fel_u, fp1_u) = eval_curves_5 cs k s0k in
             ( F.to_float ft_u
             , F.to_float fc_u
             , F.to_float ff_u
             , F.to_float fel_u
             , F.to_float fp1_u )
           | _ ->
             (* Compute sigma0 bracket [#(o0, o1, ws)] once per [(k, g)] and reuse across
                all 5 self-shielded reactions instead of repeating log + binary search 5x. *)
             let #(o0, o1, ws) = sigma0_bracket grid s0k in
             let f_at rx_ss_opt =
               F.to_float
                 (interp_f_bracket ~grid ~it0 ~it1 ~wt ~ng nuc ~rx_ss_opt ~g ~o0 ~o1 ~ws)
             in
             ( f_at rx.idx_ss_t
             , f_at rx.idx_ss_c
             , f_at rx.idx_ss_f
             , f_at rx.idx_ss_el
             , f_at rx.idx_ss_p1 ))
      in
      ft_table.(k_g) <- ft;
      fc_table.(k_g) <- fc;
      fel_table.(k_g) <- fel;
      ff_table.(k_g) <- ff;
      fp1_table.(k_g) <- fp1;
      let st_inf = nuc.sigma_inf.((rx.idx_t * ng) + g) in
      let sc_inf = nuc.sigma_inf.((rx.idx_c * ng) + g) in
      let sf_inf = nuc.sigma_inf.((rx.idx_f * ng) + g) in
      let snp_inf =
        match rx.idx_np with
        | This i -> nuc.sigma_inf.((i * ng) + g)
        | Null -> 0.0
      in
      let sna_inf =
        match rx.idx_na with
        | This i -> nuc.sigma_inf.((i * ng) + g)
        | Null -> 0.0
      in
      let other_abs =
        Float.max
          0.0
          (nuc.sigma_inf.((rx.idx_a * ng) + g) -. (sc_inf +. sf_inf +. snp_inf +. sna_inf))
      in
      let st_k = ft *. st_inf in
      let sa_k =
        (fc *. sc_inf) +. (ff *. sf_inf) +. (ft *. (snp_inf +. sna_inf +. other_abs))
      in
      let sn2n_k = nuc.sigma_inf.((rx.idx_n2n * ng) + g) in
      let sn3n_k =
        match rx.idx_n3n with
        | This i -> nuc.sigma_inf.((i * ng) + g)
        | Null -> 0.0
      in
      let raw_s0d_k =
        st_k -. sa_k +. sn2n_k +. (2.0 *. sn3n_k) -. (fel *. off_diag_p0.(k).(g))
      in
      let s0_diag_k = Float.max 0.0 raw_s0d_k in
      let str_inf =
        let d = st_inf -. p1_out_inf.(k).(g) in
        if d > 0.0 then d else st_inf
      in
      st_acc <- st_acc +. (nk *. st_k);
      str_acc <- str_acc +. (nk *. fp1 *. str_inf);
      s0d_acc <- s0d_acc +. (nk *. s0_diag_k);
      let sf_k = ff *. sf_inf in
      if sf_k > 0.0
      then (
        let mutable nu_tot = nuc.nu_prompt.(g) in
        for d = 0 to i_del - 1 do
          nu_tot <- nu_tot +. nuc.nu_delayed.((d * ng) + g)
        done;
        let nuf_k = nk *. nu_tot *. sf_k in
        nuf_acc <- nuf_acc +. nuf_k;
        if Units.to_float energy_bounds_ev.(g) > 1.0e4
           || Units.to_float energy_bounds_ev.(0) <= 1.0e4
        then (
          chi_weight_tot <- chi_weight_tot +. nuf_k;
          for gp = 0 to ng - 1 do
            mac_chi.(gp) <- mac_chi.(gp) +. (nuf_k *. nuc.chi_prompt.(gp))
          done))
    done;
    mac_t.(g) <- Float.max 1e-12 st_acc;
    mac_tr.(g) <- Float.max 1e-12 str_acc;
    mac_nuf.(g) <- nuf_acc;
    mac_s0_diag.(g) <- s0d_acc
  done;
  let has_fiss = Array.exists (fun v -> v > 0.0) mac_nuf in
  if chi_weight_tot > 0.0
  then
    for g = 0 to ng - 1 do
      mac_chi.(g) <- mac_chi.(g) /. chi_weight_tot
    done
  else if has_fiss
  then (
    let mutable found_chi = false in
    for k = 0 to n_mix - 1 do
      if not found_chi
      then (
        let nuc, _ = active.(k) in
        let s = Array.fold_left ( +. ) 0.0 nuc.chi_prompt in
        if s > 0.0
        then (
          found_chi <- true;
          for g = 0 to ng - 1 do
            mac_chi.(g) <- nuc.chi_prompt.(g) /. s
          done))
    done;
    if not found_chi then mac_chi.(0) <- 1.0);
  { active
  ; active_idx
  ; s0_by_k
  ; ft_table
  ; fc_table
  ; fel_table
  ; ff_table
  ; fp1_table
  ; mac_t
  ; mac_tr
  ; mac_nuf
  ; mac_s0_diag
  ; mac_chi
  ; has_fiss
  ; ss_unconverged_groups = unconverged
  ; ss_worst_rel_change = worst_rel
  }
;;

let solve_bondarenko_mixture
  ~energy_bounds_ev
  ~i_del
  ~grid
  ~rx
  ~ng
  ~temp_k
  ~all_nuclides
  ~active
  =
  solve_bondarenko_mixture_opt
    ~pchip_s0:true
    ~subgroup_mutual:0
    ~energy_bounds_ev
    ~i_del
    ~grid
    ~rx
    ~ng
    ~temp_k
    ~all_nuclides
    ~active
;;

(* Dense pivoting and slowing-down solvers *)

(** Gaussian elimination with partial pivoting on row-major [n x n] [a] and RHS [b] in
    place. Checked [@zero_alloc]. *)
let[@zero_alloc] solve_linear_inplace (n : int) (a : float array) (b : float array) =
  for k = 0 to n - 1 do
    let mutable piv = k in
    let mutable max_v = Float.abs a.((k * n) + k) in
    for i = k + 1 to n - 1 do
      let av = Float.abs a.((i * n) + k) in
      if av > max_v
      then (
        max_v <- av;
        piv <- i)
    done;
    if piv <> k
    then (
      for j = k to n - 1 do
        let tmp = a.((k * n) + j) in
        a.((k * n) + j) <- a.((piv * n) + j);
        a.((piv * n) + j) <- tmp
      done;
      let tb = b.(k) in
      b.(k) <- b.(piv);
      b.(piv) <- tb);
    let diag = a.((k * n) + k) in
    if Float.abs diag > 1e-30
    then (
      let inv_d = 1.0 /. diag in
      for i = k + 1 to n - 1 do
        let fac = a.((i * n) + k) *. inv_d in
        if fac <> 0.0
        then (
          for j = k to n - 1 do
            a.((i * n) + j) <- a.((i * n) + j) -. (fac *. a.((k * n) + j))
          done;
          b.(i) <- b.(i) -. (fac *. b.(k)))
      done)
  done;
  for i = n - 1 downto 0 do
    let mutable s = b.(i) in
    for j = i + 1 to n - 1 do
      s <- s -. (a.((i * n) + j) *. b.(j))
    done;
    let diag = a.((i * n) + i) in
    b.(i) <- (if Float.abs diag > 1e-30 then s /. diag else 0.0)
  done
;;

(** Normalizes scalar flux [phi] to sum to 1 (floored at [1e-30 * max_phi]) and derives
    normalized P1 current spectrum [J(g) = phi(g) / (3 * Sigma_tr(g))], or normalizes the
    given [current] (same flux scale, e.g. [colorset_channel_current]). *)
let normalize_phi_and_current
  ?(escape = 0.0)
  ?current
  ~g_fine
  ~(mac_tr : float array)
  (phi : float array)
  =
  let mutable max_phi = 0.0 in
  for g = 0 to g_fine - 1 do
    if phi.(g) > max_phi then max_phi <- phi.(g)
  done;
  if not (max_phi > 0.0 && max_phi < Float.infinity)
  then Error Vanishing_scalar_flux
  else (
    let phi_floor = 1e-30 *. max_phi in
    let mutable phi_sum = 0.0 in
    for g = 0 to g_fine - 1 do
      let v = Float.max phi_floor phi.(g) in
      phi.(g) <- v;
      phi_sum <- phi_sum +. v
    done;
    for g = 0 to g_fine - 1 do
      phi.(g) <- phi.(g) /. phi_sum
    done;
    let cur = Array.make g_fine 0.0 in
    let mutable cur_sum = 0.0 in
    (* A given current can be negative in some groups (a counter-flow against the
       energy-integrated current of the sign-weighted core-map currents): those groups get
       the same floor as the flux, [1e-30] of the largest weight. *)
    let mutable cur_max = 0.0 in
    (match current with
     | Some c ->
       for g = 0 to g_fine - 1 do
         if Float.is_finite c.(g) && c.(g) > cur_max then cur_max <- c.(g)
       done
     | None -> ());
    let cur_floor = 1e-30 *. cur_max in
    for g = 0 to g_fine - 1 do
      (* B1 current [J_g ~ D_g phi_g]; in a narrow channel the rational escape term
         [escape = 1 / chord] caps the streaming of resonance-window neutrons, which cross
         the channel without colliding (Wigner rational approximation). *)
      let jv =
        match current with
        | Some c when Float.is_finite c.(g) && c.(g) > cur_floor -> c.(g)
        | Some _ -> cur_floor
        | None -> phi.(g) /. (3.0 *. (mac_tr.(g) +. escape))
      in
      cur.(g) <- jv;
      cur_sum <- cur_sum +. jv
    done;
    if not (cur_sum > 0.0 && Float.is_finite cur_sum)
    then Error Invalid_current_weights
    else (
      for g = 0 to g_fine - 1 do
        cur.(g) <- cur.(g) /. cur_sum
      done;
      Ok (phi, cur)))
;;

(** Warns when some groups of a Bondarenko [sigma0] solve stopped at the iteration cap
    (the f-factors of those groups use the last, unconverged background). *)
let log_bondarenko_convergence ~log ~(solver : string) ~(temp_k : float) st =
  if st.ss_unconverged_groups > 0
  then (
    let groups = st.ss_unconverged_groups in
    let worst_rel_change = st.ss_worst_rel_change in
    [%log.t.warn
      log
        "Bondarenko sigma0 iteration not converged"
        (solver : string)
        (temp_k : float)
        (groups : int)
        (worst_rel_change : float)
        ~max_iterations:(16 : int)])
;;
