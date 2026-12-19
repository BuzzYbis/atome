(** Fine-to-coarse group condensation and coupled slowing-down spectrum solvers.

    Provides single-spectrum collapse ([collapse_bundle]), 0D/multi-region Bondarenko
    self-shielded slowing-down solvers ([solve_slowing_down_spectrum],
    [solve_multiregion_slowing_down_spectra]), and coupled SPx-style condensation
    ([collapse_bundle_multiregion]) enforcing NJOY GROUPR [l = 0] diagonal closure. *)

open Atome_units
open Types
open Atome_error.Collapse
open Checks
open Import
module F = Stdlib_upstream_compatible.Float_u

(* - Superphenix Reference Mixtures & Coupling Constants -------------------- *)

(** Natural-Na atomic density at 720 K [atom/b-cm], matching
    [service_b/crates/atome-cli/src/sfr_bench.rs]. *)
let spx_n_na_pure_720k = 0.022185634558

(** Constructs one Superphénix 1 homogenized mixture (in [atom/b-cm]) with 316Ti steel and
    natural B4C isotopic splits matching [sfr_bench.rs::density_for_spx_region_in_bundle]. *)
let make_spx_mixture
  ?(u235 = 0.0)
  ?(u238 = 0.0)
  ?(pu238 = 0.0)
  ?(pu239 = 0.0)
  ?(pu240 = 0.0)
  ?(pu241 = 0.0)
  ?(pu242 = 0.0)
  ?(am241 = 0.0)
  ?(o16 = 0.0)
  ~na_f
  ~steel_f
  ?(b10 = 0.0)
  ()
  : (int * float) list
  =
  let base =
    [ 922350, u235
    ; 922380, u238
    ; 942380, pu238
    ; 942390, pu239
    ; 942400, pu240
    ; 942410, pu241
    ; 942420, pu242
    ; 952410, am241
    ; 80160, o16
    ; 110230, na_f *. spx_n_na_pure_720k
    ; 260540, steel_f *. 0.052 *. 0.0585
    ; 260560, steel_f *. 0.052 *. 0.9175
    ; 260570, steel_f *. 0.052 *. 0.0240
    ; 240520, steel_f *. 0.015 *. 0.880
    ; 240530, steel_f *. 0.015 *. 0.120
    ; 280580, steel_f *. 0.009 *. 0.722
    ; 280600, steel_f *. 0.009 *. 0.278
    ; 250550, steel_f *. 0.0015
    ; 420950, steel_f *. 0.0012 *. 0.40
    ; 420980, steel_f *. 0.0012 *. 0.60
    ]
  in
  let with_b4c =
    if b10 > 0.0
    then
      (50100, b10)
      :: (50110, b10 /. 9.0)
      :: (60120, b10 /. 0.90 *. 0.25)
      :: (60000, b10 /. 0.90 *. 0.25)
      :: base
    else base
  in
  List.filter (fun (_, d) -> d > 0.0) with_b4c
;;

(** Default Superphénix 1 homogenized inner-core MOX atom densities [at/b-cm] matching
    [service_b/crates/atome-cli/src/sfr_bench.rs::density_for_spx_region_in_bundle] (95.5%
    TD MOX, 15.70% Pu+Am, 316Ti steel, 720 K sodium). Used by
    [solve_slowing_down_spectrum] when no custom mixture is provided. *)
let default_spx_ic_mox_mixture : (int * float) list =
  make_spx_mixture
    ~u235:0.0000177
    ~u238:0.0070635
    ~pu238:0.0000026
    ~pu239:0.0009258
    ~pu240:0.0002967
    ~pu241:0.0000633
    ~pu242:0.0000198
    ~am241:0.0000106
    ~o16:0.0166320
    ~na_f:0.3384
    ~steel_f:0.2450
    ()
;;

(** All 11 Superphénix 1 region specs: [(region_id, temp_k, vol_cm3, b2_ext, mixture)].
    Fuel/blankets run at 900 K; sodium, steel diluent, reflector, and B4C absorber at
    720 K. *)
let default_spx_region_mixtures : (string * float * (int * float) list) list =
  let oc_mox =
    make_spx_mixture
      ~u235:0.0000169
      ~u238:0.0067283
      ~pu238:0.0000033
      ~pu239:0.0011617
      ~pu240:0.0003723
      ~pu241:0.0000794
      ~pu242:0.0000248
      ~am241:0.0000133
      ~o16:0.0166320
      ~na_f:0.3384
      ~steel_f:0.2450
      ()
  in
  let blanket =
    make_spx_mixture
      ~u235:0.0000270
      ~u238:0.0107730
      ~o16:0.0216000
      ~na_f:0.34
      ~steel_f:0.20
      ()
  in
  let abs_b4c = make_spx_mixture ~na_f:0.38 ~steel_f:0.26 ~b10:0.0200 () in
  let foll = make_spx_mixture ~na_f:0.82 ~steel_f:0.18 () in
  let dimep = make_spx_mixture ~na_f:0.28 ~steel_f:0.72 () in
  let guide = make_spx_mixture ~na_f:0.55 ~steel_f:0.45 () in
  let refl = make_spx_mixture ~na_f:0.16 ~steel_f:0.84 () in
  [ "ic_mox", 900.0, default_spx_ic_mox_mixture
  ; "oc_mox", 900.0, oc_mox
  ; "rad_blanket", 900.0, blanket
  ; "ax_blanket", 900.0, blanket
  ; "scp_abs", 720.0, abs_b4c
  ; "scp_foll", 720.0, foll
  ; "sac_abs", 720.0, abs_b4c
  ; "dimep_dil", 720.0, dimep
  ; "neutron_guide", 720.0, guide
  ; "steel_refl", 720.0, refl
  ; "na_plenum", 720.0, foll
  ]
;;

let spx_region_geom reg_id =
  match reg_id with
  | "ic_mox" -> 5.272e6, 0.0
  | "oc_mox" -> 4.662e6, 0.0
  | "rad_blanket" -> 9.990e6, 0.0
  | "ax_blanket" -> 5.960e6, 0.0
  | "scp_abs" -> 5.83e5, 1.5e-4
  | "scp_foll" -> 6.66e5, 0.0
  | "sac_abs" -> 8.32e4, 1.5e-4
  | "dimep_dil" -> 9.99e5, 0.0
  | "neutron_guide" -> 1.66e5, 0.0
  | "steel_refl" -> 1.615e7, 2.0e-4
  | "na_plenum" -> 6.471e6, 6.0e-4
  | _ -> 5.0e6, 0.0
;;

(** Mean chord [cm] of the single-assembly channels (DIMEP diluent, SCP / SAC absorbers
    and followers, neutron guide): [4 A / P] of the hexagonal assembly cross-section, i.e.
    the 17.90 cm pitch. These steel / sodium channels are narrower than the neutron mean
    free path in the iron and sodium resonance windows, so the window current is bounded
    by the channel width (see [normalize_phi_and_current]). Extended regions return
    [None]. *)
let spx_channel_chord_cm reg_id =
  match reg_id with
  | "dimep_dil" | "scp_foll" | "scp_abs" | "sac_abs" | "neutron_guide" -> Some 17.90
  | _ -> None
;;

(** Coupled interface geometry for Superphenix 1 nodal diffusion:
    [(reg_a, reg_b, A_ab/d_ab)] in [cm], matching [sfr_bench.rs] nodal diffusion weights
    between adjacent core regions. *)
let spx_coupling_pairs : (string * string * float) list =
  [ "ic_mox", "oc_mox", 1730.0
  ; "ic_mox", "ax_blanket", 4218.0
  ; "ic_mox", "dimep_dil", 12400.0
  ; "ic_mox", "scp_foll", 4132.0
  ; "oc_mox", "rad_blanket", 2423.0
  ; "oc_mox", "ax_blanket", 3730.0
  ; "oc_mox", "scp_foll", 10330.0
  ; "oc_mox", "neutron_guide", 344.0
  ; "rad_blanket", "neutron_guide", 688.0
  ; "rad_blanket", "steel_refl", 4986.0
  ; "rad_blanket", "na_plenum", 8325.0
  ; "ax_blanket", "na_plenum", 13245.0
  ; "scp_foll", "na_plenum", 666.0
  ; "scp_abs", "na_plenum", 1554.0
  ; "scp_abs", "scp_foll", 388.0
  ; "sac_abs", "na_plenum", 222.0
  ; "sac_abs", "scp_foll", 55.5
  ; "dimep_dil", "na_plenum", 500.0
  ; "steel_refl", "na_plenum", 6717.0
  ]
;;

(* - Reaction Indexing & Bondarenko Self-Shielding -------------------------- *)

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

type ss_grid =
  { n_rx_ss : int
  ; n_t : int
  ; n_s0 : int
  ; sqrt_t : float array
  ; ln_s0_asc : float array
  ; s0_orig_idx : int array
  ; s0_top : float
  }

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
      let v0 =
        (one_m_ws *. Array.unsafe_get ff (base0 + (o0 * stride_s0)))
        +. (ws_f *. Array.unsafe_get ff (base0 + (o1 * stride_s0)))
      in
      let v1 =
        (one_m_ws *. Array.unsafe_get ff (base1 + (o0 * stride_s0)))
        +. (ws_f *. Array.unsafe_get ff (base1 + (o1 * stride_s0)))
      in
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

type region_macro_state =
  { active : (nuclide_data * float) array
  ; active_idx : int array
  ; s0_by_k : float array
  ; fel_table : float array
  ; ff_table : float array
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

(** Solves the Bondarenko background cross section [sigma0_{k,g}] per nuclide in a
    homogeneous mixture and evaluates self-shielded macroscopic cross sections and
    f-factors. *)
let solve_bondarenko_mixture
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
  let fel_table = Array.make (n_mix * ng) 1.0 in
  let ff_table = Array.make (n_mix * ng) 1.0 in
  let s0_cur = Array.make n_mix grid.s0_top in
  let s0_next = Array.make n_mix grid.s0_top in
  let contrib = Array.make n_mix 0.0 in
  let mutable chi_weight_tot = 0.0 in
  let mutable unconverged = 0 in
  let mutable worst_rel = 0.0 in
  for g = 0 to ng - 1 do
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
        let #(o0, o1, ws) = sigma0_bracket grid s0_cur.(k) in
        let ft =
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
    let mutable st_acc = 0.0 in
    let mutable str_acc = 0.0 in
    let mutable nuf_acc = 0.0 in
    let mutable s0d_acc = 0.0 in
    for k = 0 to n_mix - 1 do
      let nuc, nk = active.(k) in
      let s0k = s0_cur.(k) in
      let k_g = (k * ng) + g in
      s0_by_k.(k_g) <- s0k;
      (* Compute sigma0 bracket [#(o0, o1, ws)] once per [(k, g)] and reuse across all 5
         self-shielded reactions below instead of repeating log + binary search 5x. *)
      let #(o0, o1, ws) = sigma0_bracket grid s0k in
      let ft =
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
      let fc =
        F.to_float
          (interp_f_bracket
             ~grid
             ~it0
             ~it1
             ~wt
             ~ng
             nuc
             ~rx_ss_opt:rx.idx_ss_c
             ~g
             ~o0
             ~o1
             ~ws)
      in
      let ff =
        F.to_float
          (interp_f_bracket
             ~grid
             ~it0
             ~it1
             ~wt
             ~ng
             nuc
             ~rx_ss_opt:rx.idx_ss_f
             ~g
             ~o0
             ~o1
             ~ws)
      in
      let fel =
        F.to_float
          (interp_f_bracket
             ~grid
             ~it0
             ~it1
             ~wt
             ~ng
             nuc
             ~rx_ss_opt:rx.idx_ss_el
             ~g
             ~o0
             ~o1
             ~ws)
      in
      let fp1 =
        F.to_float
          (interp_f_bracket
             ~grid
             ~it0
             ~it1
             ~wt
             ~ng
             nuc
             ~rx_ss_opt:rx.idx_ss_p1
             ~g
             ~o0
             ~o1
             ~ws)
      in
      fel_table.(k_g) <- fel;
      ff_table.(k_g) <- ff;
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
      let s0_diag_k =
        Float.max
          0.0
          (st_k -. sa_k +. sn2n_k +. (2.0 *. sn3n_k) -. (fel *. off_diag_p0.(k).(g)))
      in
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
  ; fel_table
  ; ff_table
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

(* - Dense Pivoting & Slowing-Down Solvers ---------------------------------- *)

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
    normalized P1 current spectrum [J(g) = phi(g) / (3 * Sigma_tr(g))]. *)
let normalize_phi_and_current
  ?(escape = 0.0)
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
    for g = 0 to g_fine - 1 do
      (* B1 current [J_g ~ D_g phi_g]; in a narrow channel the rational escape term
         [escape = 1 / chord] caps the streaming of resonance-window neutrons, which cross
         the channel without colliding (Wigner rational approximation). *)
      let jv = phi.(g) /. (3.0 *. (mac_tr.(g) +. escape)) in
      cur.(g) <- jv;
      cur_sum <- cur_sum +. jv
    done;
    for g = 0 to g_fine - 1 do
      cur.(g) <- cur.(g) /. cur_sum
    done;
    Ok (phi, cur))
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

type region_spectrum_data =
  { reg_id : string
  ; temp_k : float
  ; phi : float array
  ; cur : float array
  ; macro : region_macro_state
  }

(** Coupled multi-region 1968G slowing-down solver with per-region Bondarenko
    self-shielding, incident-energy [chi_matrix] fission source, and harmonic nodal
    diffusion coupling between regions. *)
let solve_multiregion_slowing_down_spectra
  ?(log = Atome_log.noop)
  ?(channel_streaming = true)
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
            solve_bondarenko_mixture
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
              solve_bondarenko_mixture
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
              let mr = macros.(r) in
              Array.fill fiss_src.(r) 0 g_fine 0.0;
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
                    let w = nk *. nu_t *. ff *. sf *. phi.(r).(src) in
                    wf_src.(src) <- w;
                    nuc_p <- nuc_p +. w
                  done;
                  tot_p <- tot_p +. (vols.(r) *. nuc_p);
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
                        fiss_src.(r).(dst) <- fiss_src.(r).(dst) +. acc
                      done
                    | None ->
                      for dst = 0 to g_fine - 1 do
                        fiss_src.(r).(dst)
                        <- fiss_src.(r).(dst) +. (nuc_p *. nuc.chi_prompt.(dst))
                      done)
                done)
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
        let rec build_out i acc =
          if i >= r_cnt
          then Ok (Array.of_list (List.rev acc))
          else (
            let escape =
              match spx_channel_chord_cm regs.(i) with
              | Some chord when channel_streaming -> 1.0 /. chord
              | _ -> 0.0
            in
            match
              normalize_phi_and_current ~escape ~g_fine ~mac_tr:macros.(i).mac_tr phi.(i)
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

(* - Collapse Validation & Region Condensation ------------------------------ *)

(** Validates target bounds, spectra, and absence of covariances, returning fine-group cut
    indices and fine->coarse map. *)
let validate_collapse_inputs
  ~(target_bounds_ev : Units.ev Units.qty array)
  ~(flux_spectrum : float array)
  ?current_spectrum
  (b : bundle)
  : (int array * int array * float array, Atome_error.Collapse.t) result
  =
  let fine_bounds = b.meta.energy_bounds_ev in
  let g_fine = Array.length fine_bounds - 1 in
  let g_coarse = Array.length target_bounds_ev - 1 in
  if Array.length b.covariances > 0
  then Error Bundle_contains_covariances
  else if g_coarse <= 0
  then Error Empty_target_bounds
  else if Array.length flux_spectrum <> g_fine
  then
    Error
      (Flux_spectrum_length_mismatch
         { got = Array.length flux_spectrum; expected = g_fine })
  else if Array.exists (fun w -> not (w > 0.0 && w < Float.infinity)) flux_spectrum
  then Error Invalid_flux_weights
  else (
    let w1_spectrum_res =
      match current_spectrum with
      | None -> Ok flux_spectrum
      | Some cur ->
        if Array.length cur <> g_fine
        then
          Error
            (Current_spectrum_length_mismatch
               { got = Array.length cur; expected = g_fine })
        else Ok cur
    in
    match w1_spectrum_res with
    | Error _ as e -> e
    | Ok w1_spectrum ->
      if Array.exists (fun w -> not (w > 0.0 && w < Float.infinity)) w1_spectrum
      then Error Invalid_current_weights
      else (
        let mutable bounds_ok = true in
        for gc = 0 to g_coarse - 1 do
          if not
               (Units.to_float target_bounds_ev.(gc)
                > Units.to_float target_bounds_ev.(gc + 1))
          then bounds_ok <- false
        done;
        if (not bounds_ok) || not (Units.to_float target_bounds_ev.(g_coarse) > 0.0)
        then Error Invalid_target_bounds
        else (
          let approx_eq a b =
            Float.abs (a -. b) <= 1e-4 *. Float.max 1e-12 (Float.abs a)
          in
          let fine_cut_indices = Array.make (g_coarse + 1) (-1) in
          let mutable search_start = 0 in
          let mutable align_err = None in
          for gc = 0 to g_coarse do
            if Option.is_none align_err
            then (
              let tgt = Units.to_float target_bounds_ev.(gc) in
              let mutable found = -1 in
              for hf = search_start to g_fine do
                if found < 0 && approx_eq (Units.to_float fine_bounds.(hf)) tgt
                then (
                  found <- hf;
                  search_start <- hf + 1)
              done;
              if found < 0
              then align_err <- Some (Unaligned_target_bound (F.of_float tgt))
              else fine_cut_indices.(gc) <- found)
          done;
          match align_err with
          | Some e -> Error e
          | None ->
            if fine_cut_indices.(0) <> 0 || fine_cut_indices.(g_coarse) <> g_fine
            then Error Target_endpoints_mismatch
            else (
              let fine_to_coarse = Array.make g_fine 0 in
              for gc = 0 to g_coarse - 1 do
                for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                  fine_to_coarse.(hf) <- gc
                done
              done;
              Ok (fine_cut_indices, fine_to_coarse, w1_spectrum)))))
;;

let dense_to_csr ~(g_coarse : int) ~(keep_diag : bool) (dense : float array) : csr_matrix =
  if g_coarse < 0 || Array.length dense <> g_coarse * g_coarse
  then invalid_arg "Collapse.dense_to_csr: dense matrix length is not g_coarse * g_coarse";
  let indptr = Array.make (g_coarse + 1) 0 in
  let mutable nnz = 0 in
  for dst = 0 to g_coarse - 1 do
    Array.unsafe_set indptr dst nnz;
    let row = dst * g_coarse in
    for src = 0 to g_coarse - 1 do
      let v = Array.unsafe_get dense (row + src) in
      if v <> 0.0 || (keep_diag && dst = src) then nnz <- nnz + 1
    done
  done;
  Array.unsafe_set indptr g_coarse nnz;
  let indices = Array.make nnz 0 in
  let values = Array.make nnz 0.0 in
  let mutable pos = 0 in
  for dst = 0 to g_coarse - 1 do
    let row = dst * g_coarse in
    for src = 0 to g_coarse - 1 do
      let v = Array.unsafe_get dense (row + src) in
      if v <> 0.0 || (keep_diag && dst = src)
      then (
        Array.unsafe_set indices pos src;
        Array.unsafe_set values pos v;
        pos <- pos + 1)
    done
  done;
  { n_rows = g_coarse; n_cols = g_coarse; indptr; indices; values }
;;

(** Condenses all nuclides for one region in two passes:
    1) collapse [sigma_inf], [l >= 1] scatter, and [f_factors] (current-weighted for
       [p1_transport]);
    2) solve coarse Bondarenko [sigma0] for self-shielded [l = 0] scatter + diagonal
       closure, fission spectra, and transmutation ratios. *)
let collapse_region_nuclides
  ?(log = Atome_log.noop)
  ~(b : bundle)
  ~(rx : rx_indices)
  ~(grid : ss_grid)
  ~(target_bounds_ev : Units.ev Units.qty array)
  ~(fine_cut_indices : int array)
  ~(fine_to_coarse : int array)
  ~(flux_spectrum : float array)
  ~(w1_spectrum : float array)
  ?(ss_reg : (float * region_macro_state) option)
  ()
  : nuclide_data array
  =
  let g_fine = Array.length b.meta.energy_bounds_ev - 1 in
  let g_coarse = Array.length target_bounds_ev - 1 in
  let n_rx = Array.length b.meta.rx_names in
  let n_rx_ss = grid.n_rx_ss in
  let n_t = grid.n_t in
  let n_s0 = grid.n_s0 in
  let i_del = Array.length b.meta.delayed_lambda_s_inv in
  let w0_coarse = Array.make g_coarse 0.0 in
  let w1_coarse = Array.make g_coarse 0.0 in
  for gc = 0 to g_coarse - 1 do
    for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
      w0_coarse.(gc) <- w0_coarse.(gc) +. flux_spectrum.(hf);
      w1_coarse.(gc) <- w1_coarse.(gc) +. w1_spectrum.(hf)
    done
  done;
  let rx_ss_is_p1_tr =
    Array.init n_rx_ss (fun i -> b.meta.rx_ss_names.(i) = "p1_transport")
  in
  let n_nuc = Array.length b.nuclides in
  let fine_ss_pos = Array.make n_nuc (-1) in
  (match ss_reg with
   | None -> ()
   | Some (_, mr) -> Array.iteri (fun k idx_n -> fine_ss_pos.(idx_n) <- k) mr.active_idx);
  (* Pass 1: collapse sigma_inf, l >= 1 scatter matrices, and f_factors (with exact
     current-weighted sig_tr_j / str_inf_coarse for p1_transport). *)
  let pass1_nucs =
    Array.map
      (fun (nuc : nuclide_data) ->
        let sigma_inf = Array.make (n_rx * g_coarse) 0.0 in
        for rxi = 0 to n_rx - 1 do
          let rx_fine_off = rxi * g_fine in
          let rx_coarse_off = rxi * g_coarse in
          for gc = 0 to g_coarse - 1 do
            let mutable acc = 0.0 in
            for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
              acc <- acc +. (nuc.sigma_inf.(rx_fine_off + hf) *. flux_spectrum.(hf))
            done;
            sigma_inf.(rx_coarse_off + gc) <- acc /. w0_coarse.(gc)
          done
        done;
        let n_l = Array.length nuc.scatter_l in
        (* Wait to build dense l=0 scatter until Pass 2, because Pass 2 enforces
           Bondarenko self-shielded off-diagonal scaling and GROUPR diagonal closure.
           Still keep an [indptr] of length [g_coarse + 1] so the coarse Bondarenko solve
           that runs on the pass-1 nuclides between the two passes stays safe. *)
        let scatter_hi =
          Array.init n_l (fun l ->
            if l = 0
            then
              (* Empty CSR placeholder (indptr length G+1) replaced in Pass 2. *)
              { n_rows = g_coarse
              ; n_cols = g_coarse
              ; indptr = Array.make (g_coarse + 1) 0
              ; indices = [||]
              ; values = [||]
              }
            else (
              let mf = nuc.scatter_l.(l) in
              let wl = if l = 1 then w1_spectrum else flux_spectrum in
              let wl_c = if l = 1 then w1_coarse else w0_coarse in
              let dense = Array.make (g_coarse * g_coarse) 0.0 in
              for dst_h = 0 to g_fine - 1 do
                let dst_c = Group_idx.of_int_dst fine_to_coarse.(dst_h) in
                let d_off = Group_idx.to_int_dst dst_c * g_coarse in
                for k = mf.indptr.(dst_h) to mf.indptr.(dst_h + 1) - 1 do
                  let src_h = mf.indices.(k) in
                  let src_c = Group_idx.of_int_src fine_to_coarse.(src_h) in
                  let s = Group_idx.to_int_src src_c in
                  dense.(d_off + s) <- dense.(d_off + s) +. (mf.values.(k) *. wl.(src_h))
                done
              done;
              for dst = 0 to g_coarse - 1 do
                let row = dst * g_coarse in
                for src = 0 to g_coarse - 1 do
                  dense.(row + src) <- dense.(row + src) /. wl_c.(src)
                done
              done;
              dense_to_csr ~g_coarse ~keep_diag:false dense))
        in
        let s1_out_coarse = Array.make g_coarse 0.0 in
        if n_l > 1
        then (
          let s1c = scatter_hi.(1) in
          for dst = 0 to g_coarse - 1 do
            for k = s1c.indptr.(dst) to s1c.indptr.(dst + 1) - 1 do
              let src = s1c.indices.(k) in
              s1_out_coarse.(src) <- s1_out_coarse.(src) +. s1c.values.(k)
            done
          done);
        let sig_el_fine =
          Array.init g_fine (fun hf ->
            Float.max
              0.0
              (nuc.sigma_inf.((rx.idx_t * g_fine) + hf)
               -. nuc.sigma_inf.((rx.idx_a * g_fine) + hf)))
        in
        let sig_tr_fine =
          if n_l > 1
          then (
            let s1 = nuc.scatter_l.(1) in
            let s1_col = Array.make g_fine 0.0 in
            for dst = 0 to g_fine - 1 do
              for k = s1.indptr.(dst) to s1.indptr.(dst + 1) - 1 do
                let col = s1.indices.(k) in
                if col >= 0 && col < g_fine
                then s1_col.(col) <- s1_col.(col) +. s1.values.(k)
              done
            done;
            Array.init g_fine (fun hf ->
              let st = nuc.sigma_inf.((rx.idx_t * g_fine) + hf) in
              let tr = st -. s1_col.(hf) in
              if tr > 0.0 then tr else st))
          else Array.init g_fine (fun hf -> nuc.sigma_inf.((rx.idx_t * g_fine) + hf))
        in
        let ones_fine = lazy (Array.make g_fine 1.0) in
        let ss_weight_arr_and_off =
          Array.init n_rx_ss (fun rx_ss ->
            match b.meta.rx_ss_names.(rx_ss) with
            | "total" -> nuc.sigma_inf, rx.idx_t * g_fine
            | "capture" -> nuc.sigma_inf, rx.idx_c * g_fine
            | "fission" -> nuc.sigma_inf, rx.idx_f * g_fine
            | "elastic" -> sig_el_fine, 0
            | "p1_transport" -> sig_tr_fine, 0
            | _ -> Lazy.force ones_fine, 0)
        in
        let f_factors = Array.make (n_rx_ss * n_t * n_s0 * g_coarse) 1.0 in
        for rx_ss = 0 to n_rx_ss - 1 do
          let is_p1 = rx_ss_is_p1_tr.(rx_ss) in
          let w_spec = if is_p1 then w1_spectrum else flux_spectrum in
          let w_c = if is_p1 then w1_coarse else w0_coarse in
          let rx_w, rx_w_off = ss_weight_arr_and_off.(rx_ss) in
          for it = 0 to n_t - 1 do
            for is = 0 to n_s0 - 1 do
              let fine_base = ((((rx_ss * n_t) + it) * n_s0) + is) * g_fine in
              let coarse_base = ((((rx_ss * n_t) + it) * n_s0) + is) * g_coarse in
              for gc = 0 to g_coarse - 1 do
                let mutable num = 0.0 in
                let mutable den = 0.0 in
                let mutable fallback_num = 0.0 in
                let sp_c = w_c.(gc) in
                for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                  let fv = nuc.f_factors.(fine_base + hf) in
                  let w_hf = w_spec.(hf) in
                  let rr_w = rx_w.(rx_w_off + hf) *. w_hf in
                  num <- num +. (fv *. rr_w);
                  den <- den +. rr_w;
                  fallback_num <- fallback_num +. (fv *. w_hf)
                done;
                let f_val =
                  if is_p1 && den > 0.0
                  then (
                    let sig_tr_j = num /. sp_c in
                    let st_c = sigma_inf.((rx.idx_t * g_coarse) + gc) in
                    let str_inf_c =
                      let d = st_c -. s1_out_coarse.(gc) in
                      if d > 0.0 then d else st_c
                    in
                    if str_inf_c > 0.0 && sig_tr_j > 0.0
                    then Float.max 1e-4 (sig_tr_j /. str_inf_c)
                    else Float.max 1e-4 (fallback_num /. sp_c))
                  else if den > 0.0
                  then num /. den
                  else fallback_num /. sp_c
                in
                f_factors.(coarse_base + gc) <- f_val
              done
            done
          done
        done;
        { nuc with
          sigma_inf
        ; f_factors
        ; scatter_l = scatter_hi
        ; chi_prompt = Array.make g_coarse 0.0
        ; chi_matrix = None
        ; chi_delayed = Array.make (i_del * g_coarse) 0.0
        ; nu_prompt = Array.make g_coarse 0.0
        ; nu_delayed = Array.make (i_del * g_coarse) 0.0
        ; transmutation_branching =
            { nuc.transmutation_branching with
              isomeric_ratios =
                Array.make (Array.length nuc.transmutation_branching.rx_id * g_coarse) 0.0
            }
        })
      b.nuclides
  in
  (* Solve coarse Bondarenko sigma0 for the region so fel_coarse matches xs.rs
     identically. *)
  let fel_coarse_by_k =
    match ss_reg with
    | None -> None
    | Some (temp_k, mr) ->
      let active_c =
        Array.mapi (fun k idx_n -> pass1_nucs.(idx_n), snd mr.active.(k)) mr.active_idx
      in
      let mc =
        solve_bondarenko_mixture
          ~energy_bounds_ev:target_bounds_ev
          ~i_del
          ~grid
          ~rx
          ~ng:g_coarse
          ~temp_k
          ~all_nuclides:pass1_nucs
          ~active:active_c
      in
      log_bondarenko_convergence ~log ~solver:"coarse_collapse" ~temp_k mc;
      Some mc.fel_table
  in
  (* Pass 2: finalize self-shielded scatter_l.(0), incident-energy chi_prompt /
     chi_matrix, nu, and transmutation isomeric ratios. *)
  Array.mapi
    (fun idx_n (nuc : nuclide_data) ->
      let c1 = pass1_nucs.(idx_n) in
      let sigma_inf = c1.sigma_inf in
      let k_ss = fine_ss_pos.(idx_n) in
      let k_fine_off = k_ss * g_fine in
      let k_coarse_off = k_ss * g_coarse in
      let[@inline] fel_fine_at hf =
        match ss_reg with
        | Some (_, mr) when k_ss >= 0 -> mr.fel_table.(k_fine_off + hf)
        | _ -> 1.0
      in
      let[@inline] ff_fine_at hf =
        match ss_reg with
        | Some (_, mr) when k_ss >= 0 -> mr.ff_table.(k_fine_off + hf)
        | _ -> 1.0
      in
      let[@inline] fel_coarse_at gc =
        match fel_coarse_by_k with
        | Some tbl when k_ss >= 0 -> Float.max 1e-6 tbl.(k_coarse_off + gc)
        | _ -> 1.0
      in
      let n_l = Array.length c1.scatter_l in
      let scatter_l = Array.copy c1.scatter_l in
      if n_l > 0
      then (
        let mf = nuc.scatter_l.(0) in
        let dense = Array.make (g_coarse * g_coarse) 0.0 in
        for dst_h = 0 to g_fine - 1 do
          let dst_c = fine_to_coarse.(dst_h) in
          let d_off = dst_c * g_coarse in
          for k = mf.indptr.(dst_h) to mf.indptr.(dst_h + 1) - 1 do
            let src_h = mf.indices.(k) in
            let src_c = fine_to_coarse.(src_h) in
            if dst_c <> src_c
            then
              dense.(d_off + src_c)
              <- dense.(d_off + src_c)
                 +. (fel_fine_at src_h *. mf.values.(k) *. flux_spectrum.(src_h))
          done
        done;
        let mutable groups_rescaled = 0 in
        let mutable min_scale = 1.0 in
        let mutable negative_diags = 0 in
        for src = 0 to g_coarse - 1 do
          let denom = fel_coarse_at src *. w0_coarse.(src) in
          let mutable off = 0.0 in
          for dst = 0 to g_coarse - 1 do
            if dst <> src
            then (
              let v = dense.((dst * g_coarse) + src) /. denom in
              dense.((dst * g_coarse) + src) <- v;
              off <- off +. v)
          done;
          let sig_t = sigma_inf.((rx.idx_t * g_coarse) + src) in
          let sig_a = sigma_inf.((rx.idx_a * g_coarse) + src) in
          let sig_n2n = sigma_inf.((rx.idx_n2n * g_coarse) + src) in
          let sig_n3n =
            match rx.idx_n3n with
            | This i3 -> sigma_inf.((i3 * g_coarse) + src)
            | Null -> 0.0
          in
          let avail = sig_t -. sig_a +. sig_n2n +. (2.0 *. sig_n3n) in
          if avail >= 0.0 && off > avail && off > 0.0
          then (
            let scale = avail /. off in
            groups_rescaled <- groups_rescaled + 1;
            if scale < min_scale then min_scale <- scale;
            for dst = 0 to g_coarse - 1 do
              if dst <> src
              then
                dense.((dst * g_coarse) + src) <- dense.((dst * g_coarse) + src) *. scale
            done;
            dense.((src * g_coarse) + src) <- 0.0)
          else (
            let diag = avail -. off in
            if diag < 0.0 then negative_diags <- negative_diags + 1;
            dense.((src * g_coarse) + src) <- diag)
        done;
        let groups_rescaled = groups_rescaled in
        let min_scale = min_scale in
        let negative_diags = negative_diags in
        if groups_rescaled > 0 || negative_diags > 0
        then (
          let zai = Nuclide_id.to_int nuc.zai in
          [%log.t.warn
            log
              "scatter matrix closure rescale"
              (zai : int)
              (groups_rescaled : int)
              (min_scale : float)
              (negative_diags : int)]);
        scatter_l.(0) <- dense_to_csr ~g_coarse ~keep_diag:true dense);
      (* Incident-energy fission-rate weighted chi_prompt & condensed chi_matrix *)
      let chi_prompt = Array.make g_coarse 0.0 in
      let chi_matrix =
        match nuc.chi_matrix with
        | None ->
          for gc = 0 to g_coarse - 1 do
            let mutable acc = 0.0 in
            for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
              acc <- acc +. nuc.chi_prompt.(hf)
            done;
            chi_prompt.(gc) <- acc
          done;
          None
        | Some cm ->
          let wf_src = Array.make g_fine 0.0 in
          let mutable wf_tot = 0.0 in
          for src_h = 0 to g_fine - 1 do
            let w =
              nuc.nu_prompt.(src_h)
              *. ff_fine_at src_h
              *. nuc.sigma_inf.((rx.idx_f * g_fine) + src_h)
              *. flux_spectrum.(src_h)
            in
            wf_src.(src_h) <- w;
            wf_tot <- wf_tot +. w
          done;
          let dense_cm = Array.make (g_coarse * g_coarse) 0.0 in
          let col_w = Array.make g_coarse 0.0 in
          for src_h = 0 to g_fine - 1 do
            let sc = fine_to_coarse.(src_h) in
            let w = if wf_tot > 0.0 then wf_src.(src_h) else flux_spectrum.(src_h) in
            col_w.(sc) <- col_w.(sc) +. w
          done;
          for dst_h = 0 to g_fine - 1 do
            let dc = fine_to_coarse.(dst_h) in
            for k = cm.indptr.(dst_h) to cm.indptr.(dst_h + 1) - 1 do
              let src_h = cm.indices.(k) in
              let sc = fine_to_coarse.(src_h) in
              let w = if wf_tot > 0.0 then wf_src.(src_h) else flux_spectrum.(src_h) in
              let v = cm.values.(k) *. w in
              dense_cm.((dc * g_coarse) + sc) <- dense_cm.((dc * g_coarse) + sc) +. v;
              if wf_tot > 0.0 then chi_prompt.(dc) <- chi_prompt.(dc) +. v
            done
          done;
          for sc = 0 to g_coarse - 1 do
            let mutable csum = 0.0 in
            for dc = 0 to g_coarse - 1 do
              csum <- csum +. dense_cm.((dc * g_coarse) + sc)
            done;
            if csum > 0.0
            then
              for dc = 0 to g_coarse - 1 do
                dense_cm.((dc * g_coarse) + sc) <- dense_cm.((dc * g_coarse) + sc) /. csum
              done
          done;
          if wf_tot <= 0.0 || Array.fold_left ( +. ) 0.0 chi_prompt <= 0.0
          then
            for gc = 0 to g_coarse - 1 do
              let mutable acc = 0.0 in
              for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                acc <- acc +. nuc.chi_prompt.(hf)
              done;
              chi_prompt.(gc) <- acc
            done;
          Some (dense_to_csr ~g_coarse ~keep_diag:false dense_cm)
      in
      let sum_cp = Array.fold_left ( +. ) 0.0 chi_prompt in
      if sum_cp > 0.0
      then
        for gc = 0 to g_coarse - 1 do
          chi_prompt.(gc) <- chi_prompt.(gc) /. sum_cp
        done;
      let chi_delayed = Array.make (i_del * g_coarse) 0.0 in
      for d = 0 to i_del - 1 do
        let mutable sum_cd = 0.0 in
        for gc = 0 to g_coarse - 1 do
          let mutable acc = 0.0 in
          for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
            acc <- acc +. nuc.chi_delayed.((d * g_fine) + hf)
          done;
          chi_delayed.((d * g_coarse) + gc) <- acc;
          sum_cd <- sum_cd +. acc
        done;
        if sum_cd > 0.0
        then
          for gc = 0 to g_coarse - 1 do
            chi_delayed.((d * g_coarse) + gc)
            <- chi_delayed.((d * g_coarse) + gc) /. sum_cd
          done
      done;
      let collapse_fiss_vec_into ~src ~src_off ~dst ~dst_off =
        for gc = 0 to g_coarse - 1 do
          let mutable num = 0.0 in
          let mutable den = 0.0 in
          let mutable fb = 0.0 in
          for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
            let v = src.(src_off + hf) in
            let wf =
              ff_fine_at hf
              *. nuc.sigma_inf.((rx.idx_f * g_fine) + hf)
              *. flux_spectrum.(hf)
            in
            num <- num +. (v *. wf);
            den <- den +. wf;
            fb <- fb +. (v *. flux_spectrum.(hf))
          done;
          dst.(dst_off + gc) <- (if den > 0.0 then num /. den else fb /. w0_coarse.(gc))
        done
      in
      let nu_prompt = Array.make g_coarse 0.0 in
      collapse_fiss_vec_into ~src:nuc.nu_prompt ~src_off:0 ~dst:nu_prompt ~dst_off:0;
      let nu_delayed = Array.make (i_del * g_coarse) 0.0 in
      for d = 0 to i_del - 1 do
        collapse_fiss_vec_into
          ~src:nuc.nu_delayed
          ~src_off:(d * g_fine)
          ~dst:nu_delayed
          ~dst_off:(d * g_coarse)
      done;
      let transmutation_rx_xs_fine rx_id hf =
        match rx_id with
        | 0 -> nuc.sigma_inf.((rx.idx_c * g_fine) + hf)
        | 1 -> nuc.sigma_inf.((rx.idx_n2n * g_fine) + hf)
        | 2 ->
          (match rx.idx_np with
           | This inp -> nuc.sigma_inf.((inp * g_fine) + hf)
           | Null -> 0.0)
        | 3 ->
          (match rx.idx_na with
           | This ina -> nuc.sigma_inf.((ina * g_fine) + hf)
           | Null -> 0.0)
        | 4 ->
          (* (n,n') isomeric ratios are weighted by the inelastic rate, not capture. *)
          (match rx.idx_inel with
           | This iin -> nuc.sigma_inf.((iin * g_fine) + hf)
           | Null -> 0.0)
        | _ -> nuc.sigma_inf.((rx.idx_c * g_fine) + hf)
      in
      let kt = Array.length nuc.transmutation_branching.rx_id in
      let isomeric_ratios = Array.make (kt * g_coarse) 0.0 in
      for t = 0 to kt - 1 do
        let rx_id = nuc.transmutation_branching.rx_id.(t) in
        for gc = 0 to g_coarse - 1 do
          let mutable num = 0.0 in
          let mutable den = 0.0 in
          let mutable fb = 0.0 in
          for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
            let br = nuc.transmutation_branching.isomeric_ratios.((t * g_fine) + hf) in
            let w_rr = transmutation_rx_xs_fine rx_id hf *. flux_spectrum.(hf) in
            num <- num +. (br *. w_rr);
            den <- den +. w_rr;
            fb <- fb +. (br *. flux_spectrum.(hf))
          done;
          isomeric_ratios.((t * g_coarse) + gc)
          <- (if den > 0.0 then num /. den else fb /. w0_coarse.(gc))
        done
      done;
      { c1 with
        scatter_l
      ; chi_prompt
      ; chi_matrix
      ; chi_delayed
      ; nu_prompt
      ; nu_delayed
      ; transmutation_branching = { nuc.transmutation_branching with isomeric_ratios }
      })
    b.nuclides
;;

let collapse_reg_g_arr
  ~g_fine
  ~g_coarse
  ~fine_cut_indices
  ~(reg_spectra : float array array)
  arr
  =
  let n_reg = Array.length reg_spectra in
  let out = Array.make (n_reg * g_coarse) 0.0 in
  for r = 0 to n_reg - 1 do
    let sp = reg_spectra.(r) in
    for gc = 0 to g_coarse - 1 do
      let mutable acc = 0.0 in
      let mutable wsum = 0.0 in
      for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
        acc <- acc +. (arr.((r * g_fine) + hf) *. sp.(hf));
        wsum <- wsum +. sp.(hf)
      done;
      out.((r * g_coarse) + gc) <- (if wsum > 0.0 then acc /. wsum else 0.0)
    done
  done;
  out
;;

let collapse_sph_factors
  ~g_fine
  ~g_coarse
  ~fine_cut_indices
  ~(region_ids : string array)
  ~(reg_spectra : float array array)
  ~(default_flux : float array)
  (sph : (string * float array) array)
  =
  let n_sph = Array.length sph in
  let rec loop i acc =
    if i >= n_sph
    then Ok (Array.of_list (List.rev acc))
    else (
      let reg, mu = sph.(i) in
      if Array.length mu = g_coarse
      then loop (i + 1) ((reg, mu) :: acc)
      else if Array.length mu = g_fine
      then (
        let sp =
          match find_index_null region_ids reg with
          | This r -> reg_spectra.(r)
          | Null -> default_flux
        in
        let mu_c =
          Array.init g_coarse (fun gc ->
            let mutable acc_mu = 0.0 in
            let mutable wsum = 0.0 in
            for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
              acc_mu <- acc_mu +. (mu.(hf) *. sp.(hf));
              wsum <- wsum +. sp.(hf)
            done;
            if wsum > 0.0 then acc_mu /. wsum else 1.0)
        in
        loop (i + 1) ((reg, mu_c) :: acc))
      else
        Error
          (Sph_length_mismatch { region = reg; got = Array.length mu; g_fine; g_coarse }))
  in
  loop 0 []
;;

(* - Public Collapse API ---------------------------------------------------- *)

(** Builds the output [Types.bundle] from condensed arrays, clears schema 2.0 covariances
    (incompatible with collapsed energy grids), and validates invariants. *)
let finalize_collapsed_bundle
  ~validate
  ~b
  ~g_fine
  ~g_coarse
  ~fine_cut_indices
  ~target_bounds_ev
  ~reg_spectra
  ~sph_factors
  ~nuclides
  ~region_nuclides
  =
  let collapsed =
    { meta = { b.meta with energy_bounds_ev = target_bounds_ev }
    ; inv_velocity_s_per_cm =
        collapse_reg_g_arr
          ~g_fine
          ~g_coarse
          ~fine_cut_indices
          ~reg_spectra
          b.inv_velocity_s_per_cm
    ; escape_xs =
        { b.escape_xs with
          dancoff =
            collapse_reg_g_arr
              ~g_fine
              ~g_coarse
              ~fine_cut_indices
              ~reg_spectra
              b.escape_xs.dancoff
        ; sigma_e_cm_inv =
            collapse_reg_g_arr
              ~g_fine
              ~g_coarse
              ~fine_cut_indices
              ~reg_spectra
              b.escape_xs.sigma_e_cm_inv
        }
    ; decay_heat = b.decay_heat
    ; sph_factors
    ; pin_form_factors = b.pin_form_factors
    ; nuclides
    ; region_nuclides
    ; covariances = [||]
    }
  in
  if validate
  then (
    match Validate.validate_bundle collapsed with
    | Error e -> Error (Validation e)
    | Ok () -> Ok collapsed)
  else Ok collapsed
;;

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

(** Coupled multi-region 1968G->33G collapse: solves coupled per-region spectra
    [(phi_r, J_r)], condenses [/region_nuclides/{reg_id}/{Z_A_M}] with self-shielded
    off-diagonal [s0], incident-energy [chi_matrix] prompt fission spectra, and
    current-weighted [f_p1], and stores the driver ([ic_mox] or region 0) collapsed
    library at [/nuclides/]. *)
let collapse_bundle_multiregion
  ?(log = Atome_log.noop)
  ?(validate = true)
  ?(channel_streaming = true)
  ~(target_bounds_ev : Units.ev Units.qty array)
  ?(default_temp_k = 900.0)
  ?(region_mixtures = default_spx_region_mixtures)
  (b : bundle)
  : (bundle, Atome_error.Collapse.t) result
  =
  let log = Atome_log.with_tags log [ "stage", "collapse" ] in
  match
    solve_multiregion_slowing_down_spectra
      ~log
      ~channel_streaming
      ~default_temp_k
      ~region_mixtures
      b
  with
  | Error _ as e -> e
  | Ok reg_sols ->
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
             let collapse_one (rs : region_spectrum_data) =
               let reg_log = Atome_log.with_tags log [ "region", rs.reg_id ] in
               collapse_region_nuclides
                 ~log:reg_log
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
             let region_nuclides =
               Array.map
                 (fun (rs : region_spectrum_data) -> rs.reg_id, collapse_one rs)
                 reg_sols
             in
             let driver_nuclides =
               match
                 Array.find_opt (fun (id, _) -> id = driver.reg_id) region_nuclides
               with
               | Some (_, n) -> n
               | None -> snd region_nuclides.(0)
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
               ~nuclides:driver_nuclides
               ~region_nuclides)))
;;

(* - Core-State Branches ---------------------------------------------------- *)

(** MOX regions: the sodium the void branch removes. *)
let spx_mox_regions = [ "ic_mox"; "oc_mox" ]

(** Fuel-zone regions: the homogenized mixtures the temperature branches heat. *)
let spx_fuel_zone_regions = [ "ic_mox"; "oc_mox"; "rad_blanket"; "ax_blanket" ]

(** Fuel temperatures [K] of the temperature branches. The nominal data (900 K) is the
    fourth point; Service B interpolates in [ln T] between neighbouring points. *)
let spx_branch_temperatures_k = [ 600.0; 1500.0; 2500.0 ]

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

type state_branch =
  { suffix : string
  ; regions : string list
  ; region_mixtures : (string * float * (int * float) list) list
  }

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
  ~(target_bounds_ev : Units.ev Units.qty array)
  ?(default_temp_k = 900.0)
  ?(region_mixtures = default_spx_region_mixtures)
  ~(branches : state_branch list)
  (b : bundle)
  : (bundle, Atome_error.Collapse.t) result
  =
  let collapse ~region_mixtures =
    collapse_bundle_multiregion
      ~log
      ~validate:false
      ~channel_streaming
      ~target_bounds_ev
      ~default_temp_k
      ~region_mixtures
      b
  in
  let rec add base = function
    | [] -> Ok base
    | br :: rest ->
      let br_log = Atome_log.with_tags log [ "branch", br.suffix ] in
      [%log.t.info
        br_log "collapsing state branch" ~regions:(List.length br.regions : int)];
      (match collapse ~region_mixtures:br.region_mixtures with
       | Error _ as e -> e
       | Ok branch ->
         (match
            append_state_branch ~base ~branch ~suffix:br.suffix ~regions:br.regions
          with
          | Error _ as e -> e
          | Ok merged -> add merged rest))
  in
  match collapse ~region_mixtures with
  | Error _ as e -> e
  | Ok base ->
    (match add base branches with
     | Error _ as e -> e
     | Ok merged ->
       if validate
       then (
         match Validate.validate_bundle merged with
         | Error e -> Error (Validation e)
         | Ok () -> Ok merged)
       else Ok merged)
;;
