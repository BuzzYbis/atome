open Atome_units
open Types

let find_index arr needle =
  let n = Array.length arr in
  let rec loop i =
    if i >= n then None else if arr.(i) = needle then Some i else loop (i + 1)
  in
  loop 0
;;

(** Default Superphénix 1 homogenized inner-core MOX atom densities [at/b-cm] matching
    [service_b/crates/atome-cli/src/sfr_bench.rs::density_for_spx_region_in_bundle] (95.5%
    TD MOX, 15.70% Pu+Am, 316Ti steel, 720 K sodium). Used by
    [solve_slowing_down_spectrum] when no custom mixture is provided. *)
let default_spx_ic_mox_mixture : (int * float) list =
  [ 922350, 0.0000177
  ; 922380, 0.0070635
  ; 942380, 0.0000026
  ; 942390, 0.0009258
  ; 942400, 0.0002967
  ; 942410, 0.0000633
  ; 942420, 0.0000198
  ; 952410, 0.0000106
  ; 80160, 0.0166320
  ; 110230, 0.0074990
  ; 260540, 0.0007453
  ; 260560, 0.0116890
  ; 260570, 0.0003058
  ; 240520, 0.0032340
  ; 240530, 0.0004410
  ; 280580, 0.0015920
  ; 280600, 0.0006130
  ; 250550, 0.0003675
  ; 420950, 0.0001176
  ; 420980, 0.0001764
  ]
;;

(** Solves the 0D homogeneous critical-buckling slowing-down balance
    [(Sigma_t(g) + D(g) B^2 - Sigma_s0(g,g)) phi(g) = chi(g) + sum_{s!=g} Sigma_s0(g,s) phi(s)]
    directly on a fine-group bundle (e.g. ECCO-1968), returning normalized [(phi, J)]
    where [J(g) = phi(g) / (3 * Sigma_tr(g))] is the P1 current spectrum for transport-XS
    condensation. Resolves fine-group elastic scattering dips (Na-23 2.85 keV, Fe-56 27.7
    keV, O-16 435 keV) and Bondarenko self-shielding in O(G_fine * nnz). *)
let solve_slowing_down_spectrum
  ?(temp_k = 900.0)
  ?(mixture = default_spx_ic_mox_mixture)
  (b : bundle)
  : (float array * float array, string) result
  =
  let g_fine = Array.length b.meta.energy_bounds_ev - 1 in
  let n_t = Array.length b.meta.temperature_grid_k in
  let n_s0 = Array.length b.meta.sigma0_grid_b in
  let n_rx_ss = Array.length b.meta.rx_ss_names in
  let i_del = Array.length b.meta.delayed_lambda_s_inv in
  if g_fine <= 0
  then Error "solve_slowing_down_spectrum: empty fine group structure"
  else if (not (Float.is_finite temp_k)) || temp_k <= 0.0
  then Error "solve_slowing_down_spectrum: temp_k must be finite and > 0"
  else (
    match
      ( find_index b.meta.rx_names "total"
      , find_index b.meta.rx_names "absorption"
      , find_index b.meta.rx_names "capture"
      , find_index b.meta.rx_names "fission"
      , find_index b.meta.rx_names "n2n" )
    with
    | None, _, _, _, _
    | _, None, _, _, _
    | _, _, None, _, _
    | _, _, _, None, _
    | _, _, _, _, None ->
      Error
        "solve_slowing_down_spectrum: missing required reaction \
         (total/absorption/capture/fission/n2n)"
    | Some idx_t, Some idx_a, Some idx_c, Some idx_f, Some idx_n2n ->
      let idx_n3n = find_index b.meta.rx_names "n3n" in
      let idx_np = find_index b.meta.rx_names "np" in
      let idx_na = find_index b.meta.rx_names "nalpha" in
      let idx_ss_t = find_index b.meta.rx_ss_names "total" in
      let idx_ss_c = find_index b.meta.rx_ss_names "capture" in
      let idx_ss_f = find_index b.meta.rx_ss_names "fission" in
      let idx_ss_el = find_index b.meta.rx_ss_names "elastic" in
      let idx_ss_p1 = find_index b.meta.rx_ss_names "p1_transport" in
      (* Select active mixture nuclides present in the bundle. *)
      let mix_tbl = Hashtbl.create 32 in
      List.iter (fun (z, d) -> if d > 0.0 then Hashtbl.replace mix_tbl z d) mixture;
      let matched =
        Array.to_list b.nuclides
        |> List.filter_map (fun nuc ->
          let z = Nuclide_id.to_int nuc.zai in
          match Hashtbl.find_opt mix_tbl z with
          | Some d -> Some (nuc, d)
          | None -> None)
      in
      let active =
        if matched <> []
        then Array.of_list matched
        else Array.map (fun nuc -> nuc, 1.0) b.nuclides
      in
      let n_mix = Array.length active in
      if n_mix = 0
      then Error "solve_slowing_down_spectrum: bundle contains no nuclides"
      else (
        (* Temperature bracket in sqrt(T) *)
        let sqrt_t =
          Array.init n_t (fun i ->
            Float.sqrt (Units.to_float b.meta.temperature_grid_k.(i)))
        in
        let st_q = Float.sqrt temp_k in
        let it0, it1, wt =
          if n_t <= 1 || st_q <= sqrt_t.(0)
          then 0, 0, 0.0
          else if st_q >= sqrt_t.(n_t - 1)
          then n_t - 1, n_t - 1, 0.0
          else (
            let mutable lo = 0 in
            for i = 0 to n_t - 2 do
              if sqrt_t.(i) <= st_q then lo <- i
            done;
            let hi = lo + 1 in
            let w = (st_q -. sqrt_t.(lo)) /. (sqrt_t.(hi) -. sqrt_t.(lo)) in
            lo, hi, Float.max 0.0 (Float.min 1.0 w))
        in
        (* Ascending ln(sigma0) lookup table mapping sorted pos -> original sigma0 index *)
        let s0_pairs =
          Array.init n_s0 (fun i ->
            Float.log (Float.max 1e-12 (Units.to_float b.meta.sigma0_grid_b.(i))), i)
        in
        Array.sort (fun (a, _) (c, _) -> Float.compare a c) s0_pairs;
        let ln_s0_asc = Array.map fst s0_pairs in
        let s0_orig_idx = Array.map snd s0_pairs in
        let s0_top = if n_s0 > 0 then Float.exp ln_s0_asc.(n_s0 - 1) else 1.0e10 in
        let interp_f
          (nuc : nuclide_data)
          (rx_ss_opt : int option)
          (g : int)
          (s0_val : float)
          =
          match rx_ss_opt with
          | None -> 1.0
          | Some rx_ss ->
            if n_rx_ss = 0 || n_t = 0 || n_s0 = 0
            then 1.0
            else (
              let ls = Float.log (Float.max 1e-12 s0_val) in
              let is0, is1, ws =
                if n_s0 = 1 || ls <= ln_s0_asc.(0)
                then 0, 0, 0.0
                else if ls >= ln_s0_asc.(n_s0 - 1)
                then n_s0 - 1, n_s0 - 1, 0.0
                else (
                  let mutable lo = 0 in
                  let mutable hi = n_s0 - 1 in
                  while hi - lo > 1 do
                    let mid = (lo + hi) lsr 1 in
                    if ln_s0_asc.(mid) <= ls then lo <- mid else hi <- mid
                  done;
                  let w = (ls -. ln_s0_asc.(lo)) /. (ln_s0_asc.(hi) -. ln_s0_asc.(lo)) in
                  lo, hi, Float.max 0.0 (Float.min 1.0 w))
              in
              let o0 = s0_orig_idx.(is0) in
              let o1 = s0_orig_idx.(is1) in
              let at it is_idx =
                nuc.f_factors.((((((rx_ss * n_t) + it) * n_s0) + is_idx) * g_fine) + g)
              in
              let v0 = ((1.0 -. ws) *. at it0 o0) +. (ws *. at it0 o1) in
              let v1 = ((1.0 -. ws) *. at it1 o0) +. (ws *. at it1 o1) in
              ((1.0 -. wt) *. v0) +. (wt *. v1))
        in
        (* Precompute per-nuclide off-diagonal P0 column sums and P1 out-scatter sums *)
        let off_diag_p0 =
          Array.init n_mix (fun k ->
            let nuc, _ = active.(k) in
            let col_sum = Array.make g_fine 0.0 in
            if Array.length nuc.scatter_l > 0
            then (
              let s0 = nuc.scatter_l.(0) in
              for dst = 0 to g_fine - 1 do
                for idx = s0.indptr.(dst) to s0.indptr.(dst + 1) - 1 do
                  let src = s0.indices.(idx) in
                  if src >= 0 && src < g_fine && src <> dst
                  then col_sum.(src) <- col_sum.(src) +. s0.values.(idx)
                done
              done);
            col_sum)
        in
        let p1_out_inf =
          Array.init n_mix (fun k ->
            let nuc, _ = active.(k) in
            let col_sum = Array.make g_fine 0.0 in
            if Array.length nuc.scatter_l > 1
            then (
              let s1 = nuc.scatter_l.(1) in
              for dst = 0 to g_fine - 1 do
                for idx = s1.indptr.(dst) to s1.indptr.(dst + 1) - 1 do
                  let src = s1.indices.(idx) in
                  if src >= 0 && src < g_fine
                  then col_sum.(src) <- col_sum.(src) +. s1.values.(idx)
                done
              done);
            col_sum)
        in
        (* Solve Bondarenko sigma0 fixed point and accumulate macroscopic 1D vectors *)
        let mac_t = Array.make g_fine 0.0 in
        let mac_tr = Array.make g_fine 0.0 in
        let mac_nuf = Array.make g_fine 0.0 in
        let mac_s0_diag = Array.make g_fine 0.0 in
        let mac_chi = Array.make g_fine 0.0 in
        let fel_table = Array.make (n_mix * g_fine) 1.0 in
        let s0_cur = Array.make n_mix s0_top in
        let s0_next = Array.make n_mix s0_top in
        let contrib = Array.make n_mix 0.0 in
        let mutable chi_weight_tot = 0.0 in
        for g = 0 to g_fine - 1 do
          for k = 0 to n_mix - 1 do
            s0_cur.(k) <- s0_top
          done;
          let mutable iter = 0 in
          let mutable converged = false in
          while iter < 16 && not converged do
            let mutable tot_cm_inv = 0.0 in
            for k = 0 to n_mix - 1 do
              let nuc, nk = active.(k) in
              let ft = interp_f nuc idx_ss_t g s0_cur.(k) in
              let c = nk *. ft *. nuc.sigma_inf.((idx_t * g_fine) + g) in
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
            iter <- iter + 1
          done;
          let mutable st_acc = 0.0 in
          let mutable str_acc = 0.0 in
          let mutable nuf_acc = 0.0 in
          let mutable s0d_acc = 0.0 in
          for k = 0 to n_mix - 1 do
            let nuc, nk = active.(k) in
            let s0k = s0_cur.(k) in
            let ft = interp_f nuc idx_ss_t g s0k in
            let fc = interp_f nuc idx_ss_c g s0k in
            let ff = interp_f nuc idx_ss_f g s0k in
            let fel = interp_f nuc idx_ss_el g s0k in
            let fp1 = interp_f nuc idx_ss_p1 g s0k in
            fel_table.((k * g_fine) + g) <- fel;
            let st_inf = nuc.sigma_inf.((idx_t * g_fine) + g) in
            let sc_inf = nuc.sigma_inf.((idx_c * g_fine) + g) in
            let sf_inf = nuc.sigma_inf.((idx_f * g_fine) + g) in
            let snp_inf =
              match idx_np with
              | Some i -> nuc.sigma_inf.((i * g_fine) + g)
              | None -> 0.0
            in
            let sna_inf =
              match idx_na with
              | Some i -> nuc.sigma_inf.((i * g_fine) + g)
              | None -> 0.0
            in
            let other_abs =
              Float.max
                0.0
                (nuc.sigma_inf.((idx_a * g_fine) + g)
                 -. (sc_inf +. sf_inf +. snp_inf +. sna_inf))
            in
            let st_k = ft *. st_inf in
            let sa_k =
              (fc *. sc_inf) +. (ff *. sf_inf) +. (ft *. (snp_inf +. sna_inf +. other_abs))
            in
            let sn2n_k = nuc.sigma_inf.((idx_n2n * g_fine) + g) in
            let sn3n_k =
              match idx_n3n with
              | Some i -> nuc.sigma_inf.((i * g_fine) + g)
              | None -> 0.0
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
                nu_tot <- nu_tot +. nuc.nu_delayed.((d * g_fine) + g)
              done;
              let nuf_k = nk *. nu_tot *. sf_k in
              nuf_acc <- nuf_acc +. nuf_k;
              (* Weight mixture chi by fast-energy fission cross sections (E > 10 keV) so
                 thermal 1/v peaks don't distort the initial fission source. *)
              if Units.to_float b.meta.energy_bounds_ev.(g) > 1.0e4
              then (
                chi_weight_tot <- chi_weight_tot +. nuf_k;
                for gp = 0 to g_fine - 1 do
                  mac_chi.(gp) <- mac_chi.(gp) +. (nuf_k *. nuc.chi_prompt.(gp))
                done))
          done;
          mac_t.(g) <- Float.max 1e-12 st_acc;
          mac_tr.(g) <- Float.max 1e-12 str_acc;
          mac_nuf.(g) <- nuf_acc;
          mac_s0_diag.(g) <- s0d_acc
        done;
        if chi_weight_tot > 0.0
        then
          for g = 0 to g_fine - 1 do
            mac_chi.(g) <- mac_chi.(g) /. chi_weight_tot
          done
        else (
          (* Non-fissile / thermal-only fallback: use first positive chi_prompt or top
             group *)
          let mutable found_chi = false in
          for k = 0 to n_mix - 1 do
            if not found_chi
            then (
              let nuc, _ = active.(k) in
              let s = Array.fold_left ( +. ) 0.0 nuc.chi_prompt in
              if s > 0.0
              then (
                found_chi <- true;
                for g = 0 to g_fine - 1 do
                  mac_chi.(g) <- nuc.chi_prompt.(g) /. s
                done))
          done;
          if not found_chi then mac_chi.(0) <- 1.0);
        (* Solve 0D slowing-down balance for a given geometric buckling B^2 [cm^-2] using
           each nuclide's sparse P0 CSR directly (zero dense G x G allocation). *)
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
              let mutable rhs = mac_chi.(dst) in
              for k = 0 to n_mix - 1 do
                let nuc, nk = active.(k) in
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
                         +. (nk *. fel_table.(k_off + src) *. s0.values.(idx) *. phi.(src))
                  done)
              done;
              let d_g = 1.0 /. (3.0 *. mac_tr.(dst)) in
              let rem =
                Float.max 1e-12 (mac_t.(dst) +. (d_g *. b2) -. mac_s0_diag.(dst))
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
            k_val <- k_val +. (mac_nuf.(g) *. phi.(g))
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
        (* Normalize phi and compute P1 current J(g) = phi(g) / (3 * Sigma_tr(g)),
           flooring empty extreme tails so every collapse weight is strictly positive and
           finite. *)
        let mutable max_phi = 0.0 in
        for g = 0 to g_fine - 1 do
          if phi.(g) > max_phi then max_phi <- phi.(g)
        done;
        if (not (Float.is_finite max_phi)) || max_phi <= 0.0
        then Error "solve_slowing_down_spectrum: vanishing slowing-down flux"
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
            let jv = phi.(g) /. (3.0 *. mac_tr.(g)) in
            cur.(g) <- jv;
            cur_sum <- cur_sum +. jv
          done;
          for g = 0 to g_fine - 1 do
            cur.(g) <- cur.(g) /. cur_sum
          done;
          Ok (phi, cur))))
;;

(** Collapses a fine-group bundle onto a strictly nested coarse energy grid via
    flux/current condensation (ATOME-SPEC-01 Eq. 3.3), enforcing NJOY GROUPR diagonal
    closure on l=0.

    Documented M1 group-collapse approximations (CR-A09):
    1. A single [flux_spectrum] (and optional [current_spectrum]) is used to condense
       every nuclide and every spatial region rather than per-region/per-nuclide weighting
       fluxes.
    2. Fine-grid [sph_factors] (when present) are flux-averaged onto the coarse grid as an
       approximation; exact SPH equivalence factors must be recomputed on the coarse group
       structure from a reference/homogenized coarse supercell solve.
    3. Lattice [dancoff] and [sigma_e_cm_inv] are flux-averaged across fine groups rather
       than recomputed from coarse geometry and collapsed total cross-sections. *)
let collapse_bundle
  ?(validate = true)
  ~(target_bounds_ev : Units.ev Units.qty array)
  ~(flux_spectrum : float array)
  ?current_spectrum
  (b : bundle)
  : (bundle, string) result
  =
  let fine_bounds = b.meta.energy_bounds_ev in
  let g_fine = Array.length fine_bounds - 1 in
  let g_coarse = Array.length target_bounds_ev - 1 in
  if Array.length b.covariances > 0
  then
    Error
      "cannot collapse a bundle carrying multigroup covariances (schema 2.0.0): ERRORR \
       covariances belong to the fine group structure; run ERRORR on the target grid \
       instead"
  else if g_coarse <= 0
  then Error "target_bounds_ev must define at least 1 coarse group"
  else if Array.length flux_spectrum <> g_fine
  then
    Error
      (Printf.sprintf
         "flux_spectrum length (%d) != fine groups (%d)"
         (Array.length flux_spectrum)
         g_fine)
  else if Array.exists (fun w -> (not (Float.is_finite w)) || w <= 0.0) flux_spectrum
  then Error "flux_spectrum weights must be finite and > 0"
  else (
    let w1_spectrum_res =
      match current_spectrum with
      | None -> Ok flux_spectrum
      | Some cur ->
        if Array.length cur <> g_fine
        then
          Error
            (Printf.sprintf
               "current_spectrum length (%d) != fine groups (%d)"
               (Array.length cur)
               g_fine)
        else Ok cur
    in
    match w1_spectrum_res with
    | Error _ as e -> e
    | Ok w1_spectrum ->
      if Array.exists (fun w -> (not (Float.is_finite w)) || w <= 0.0) w1_spectrum
      then Error "current_spectrum weights must be finite and > 0 when provided"
      else (
        (* Validate descending target bounds and nested boundary alignment *)
        let bounds_ok = ref true in
        for gc = 0 to g_coarse - 1 do
          if not
               (Units.to_float target_bounds_ev.(gc)
                > Units.to_float target_bounds_ev.(gc + 1))
          then bounds_ok := false
        done;
        if (not !bounds_ok) || Units.to_float target_bounds_ev.(g_coarse) <= 0.0
        then Error "target_bounds_ev must be strictly descending and positive"
        else (
          (* Relative 1e-4 tolerance handles NJOY2016 7-digit ENDF rounding vs 5-digit
             ECCO-33 bounds (max ~3.5e-5), still ~80x tighter than ECCO-1968 bin spacing. *)
          let approx_eq a b =
            Float.abs (a -. b) <= 1e-4 *. Float.max 1e-12 (Float.abs a)
          in
          let fine_cut_indices = Array.make (g_coarse + 1) (-1) in
          let search_start = ref 0 in
          let align_err = ref None in
          for gc = 0 to g_coarse do
            let tgt = Units.to_float target_bounds_ev.(gc) in
            let found = ref (-1) in
            for hf = !search_start to g_fine do
              if !found < 0 && approx_eq (Units.to_float fine_bounds.(hf)) tgt
              then (
                found := hf;
                search_start := hf + 1)
            done;
            if !found < 0
            then
              align_err
              := Some
                   (Printf.sprintf
                      "target bound %.12g eV not present in fine energy grid"
                      tgt)
            else fine_cut_indices.(gc) <- !found
          done;
          match !align_err with
          | Some msg -> Error msg
          | None ->
            if fine_cut_indices.(0) <> 0 || fine_cut_indices.(g_coarse) <> g_fine
            then
              Error
                "target_bounds_ev must span exact full fine-group endpoints [E_0, E_G]"
            else (
              let fine_to_coarse = Array.make g_fine 0 in
              let w0_coarse = Array.make g_coarse 0.0 in
              let w1_coarse = Array.make g_coarse 0.0 in
              for gc = 0 to g_coarse - 1 do
                for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                  fine_to_coarse.(hf) <- gc;
                  w0_coarse.(gc) <- w0_coarse.(gc) +. flux_spectrum.(hf);
                  w1_coarse.(gc) <- w1_coarse.(gc) +. w1_spectrum.(hf)
                done
              done;
              let n_reg = Array.length b.meta.region_ids in
              let n_rx = Array.length b.meta.rx_names in
              let n_rx_ss = Array.length b.meta.rx_ss_names in
              let n_t = Array.length b.meta.temperature_grid_k in
              let n_s0 = Array.length b.meta.sigma0_grid_b in
              let i_del = Array.length b.meta.delayed_lambda_s_inv in
              let collapse_reg_g arr =
                let out = Array.make (n_reg * g_coarse) 0.0 in
                for r = 0 to n_reg - 1 do
                  for gc = 0 to g_coarse - 1 do
                    let acc = ref 0.0 in
                    for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                      acc := !acc +. (arr.((r * g_fine) + hf) *. flux_spectrum.(hf))
                    done;
                    out.((r * g_coarse) + gc) <- !acc /. w0_coarse.(gc)
                  done
                done;
                out
              in
              match
                ( find_index b.meta.rx_names "total"
                , find_index b.meta.rx_names "absorption"
                , find_index b.meta.rx_names "fission"
                , find_index b.meta.rx_names "n2n" )
              with
              | None, _, _, _ | _, None, _, _ | _, _, None, _ | _, _, _, None ->
                Error "rx_names must contain 'total', 'absorption', 'fission', and 'n2n'"
              | Some idx_t, Some idx_a, Some idx_f, Some idx_n2n ->
                let idx_c = find_index b.meta.rx_names "capture" in
                let idx_n3n = find_index b.meta.rx_names "n3n" in
                let idx_np = find_index b.meta.rx_names "np" in
                let idx_na = find_index b.meta.rx_names "nalpha" in
                let rx_ss_is_p1_tr =
                  Array.init n_rx_ss (fun i -> b.meta.rx_ss_names.(i) = "p1_transport")
                in
                let collapse_nuc (nuc : nuclide_data) : nuclide_data =
                  (* 1. sigma_inf *)
                  let sigma_inf = Array.make (n_rx * g_coarse) 0.0 in
                  for rx = 0 to n_rx - 1 do
                    let rx_fine_off = rx * g_fine in
                    let rx_coarse_off = rx * g_coarse in
                    for gc = 0 to g_coarse - 1 do
                      let mutable acc = 0.0 in
                      for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                        acc
                        <- acc +. (nuc.sigma_inf.(rx_fine_off + hf) *. flux_spectrum.(hf))
                      done;
                      sigma_inf.(rx_coarse_off + gc) <- acc /. w0_coarse.(gc)
                    done
                  done;
                  (* Compute reaction-rate weights for f_factors in O(nnz) single pass *)
                  let sig_el_fine =
                    Array.init g_fine (fun hf ->
                      Float.max
                        0.0
                        (nuc.sigma_inf.((idx_t * g_fine) + hf)
                         -. nuc.sigma_inf.((idx_a * g_fine) + hf)))
                  in
                  let sig_tr_fine =
                    if Array.length nuc.scatter_l > 1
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
                        let st = nuc.sigma_inf.((idx_t * g_fine) + hf) in
                        let tr = st -. s1_col.(hf) in
                        if tr > 0.0 then tr else st))
                    else
                      Array.init g_fine (fun hf -> nuc.sigma_inf.((idx_t * g_fine) + hf))
                  in
                  let ss_weights_by_rx =
                    Array.init n_rx_ss (fun rx_ss ->
                      match b.meta.rx_ss_names.(rx_ss) with
                      | "total" ->
                        Array.init g_fine (fun hf ->
                          nuc.sigma_inf.((idx_t * g_fine) + hf))
                      | "capture" ->
                        (match idx_c with
                         | Some ic ->
                           Array.init g_fine (fun hf ->
                             nuc.sigma_inf.((ic * g_fine) + hf))
                         | None -> Array.make g_fine 0.0)
                      | "fission" ->
                        Array.init g_fine (fun hf ->
                          nuc.sigma_inf.((idx_f * g_fine) + hf))
                      | "elastic" -> sig_el_fine
                      | "p1_transport" -> sig_tr_fine
                      | _ -> Array.make g_fine 1.0)
                  in
                  (* 2. f_factors *)
                  let f_factors = Array.make (n_rx_ss * n_t * n_s0 * g_coarse) 1.0 in
                  for rx_ss = 0 to n_rx_ss - 1 do
                    let is_p1 = rx_ss_is_p1_tr.(rx_ss) in
                    let w_spec = if is_p1 then w1_spectrum else flux_spectrum in
                    let w_c = if is_p1 then w1_coarse else w0_coarse in
                    let rx_w = ss_weights_by_rx.(rx_ss) in
                    for it = 0 to n_t - 1 do
                      for is = 0 to n_s0 - 1 do
                        let fine_base = ((((rx_ss * n_t) + it) * n_s0) + is) * g_fine in
                        let coarse_base =
                          ((((rx_ss * n_t) + it) * n_s0) + is) * g_coarse
                        in
                        for gc = 0 to g_coarse - 1 do
                          let mutable num = 0.0 in
                          let mutable den = 0.0 in
                          let mutable fallback_num = 0.0 in
                          let sp_c = w_c.(gc) in
                          for
                            hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1
                          do
                            let fv = nuc.f_factors.(fine_base + hf) in
                            let w_hf = w_spec.(hf) in
                            let rr_w = rx_w.(hf) *. w_hf in
                            num <- num +. (fv *. rr_w);
                            den <- den +. rr_w;
                            fallback_num <- fallback_num +. (fv *. w_hf)
                          done;
                          f_factors.(coarse_base + gc)
                          <- (if den > 0.0 then num /. den else fallback_num /. sp_c)
                        done
                      done
                    done
                  done;
                  (* 3. Scatter matrices l = 0..L_max with Group_idx type safety *)
                  let n_l = Array.length nuc.scatter_l in
                  let scatter_l =
                    Array.init n_l (fun l ->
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
                          dense.(d_off + s)
                          <- dense.(d_off + s) +. (mf.values.(k) *. wl.(src_h))
                        done
                      done;
                      for dst = 0 to g_coarse - 1 do
                        let row = dst * g_coarse in
                        for src = 0 to g_coarse - 1 do
                          dense.(row + src) <- dense.(row + src) /. wl_c.(src)
                        done
                      done;
                      if l = 0
                      then
                        for src = 0 to g_coarse - 1 do
                          let mutable off = 0.0 in
                          for dst = 0 to g_coarse - 1 do
                            if dst <> src
                            then off <- off +. dense.((dst * g_coarse) + src)
                          done;
                          let sig_t = sigma_inf.((idx_t * g_coarse) + src) in
                          let sig_a = sigma_inf.((idx_a * g_coarse) + src) in
                          let sig_n2n = sigma_inf.((idx_n2n * g_coarse) + src) in
                          let sig_n3n =
                            match idx_n3n with
                            | Some i3 -> sigma_inf.((i3 * g_coarse) + src)
                            | None -> 0.0
                          in
                          let avail = sig_t -. sig_a +. sig_n2n +. (2.0 *. sig_n3n) in
                          if avail >= 0.0 && off > avail && off > 0.0
                          then (
                            (* Preserve exact NJOY GROUPR neutron conservation without
                               negative diagonal when fine->coarse off-diagonal slightly
                               exceeds total-abs+n2n+2*n3n. *)
                            let scale = avail /. off in
                            for dst = 0 to g_coarse - 1 do
                              if dst <> src
                              then
                                dense.((dst * g_coarse) + src)
                                <- dense.((dst * g_coarse) + src) *. scale
                            done;
                            dense.((src * g_coarse) + src) <- 0.0)
                          else dense.((src * g_coarse) + src) <- avail -. off
                        done;
                      (* Count-then-fill CSR in O(G_coarse^2), zero intermediate lists *)
                      let indptr = Array.make (g_coarse + 1) 0 in
                      let mutable nnz = 0 in
                      for dst = 0 to g_coarse - 1 do
                        indptr.(dst) <- nnz;
                        let row = dst * g_coarse in
                        for src = 0 to g_coarse - 1 do
                          let v = dense.(row + src) in
                          if v <> 0.0 || (l = 0 && dst = src) then nnz <- nnz + 1
                        done
                      done;
                      indptr.(g_coarse) <- nnz;
                      let indices = Array.make nnz 0 in
                      let values = Array.make nnz 0.0 in
                      let mutable pos = 0 in
                      for dst = 0 to g_coarse - 1 do
                        let row = dst * g_coarse in
                        for src = 0 to g_coarse - 1 do
                          let v = dense.(row + src) in
                          if v <> 0.0 || (l = 0 && dst = src)
                          then (
                            indices.(pos) <- src;
                            values.(pos) <- v;
                            pos <- pos + 1)
                        done
                      done;
                      { n_rows = g_coarse; n_cols = g_coarse; indptr; indices; values })
                  in
                  (* 4. Fission spectra chi (summed, normalized) & nu (fission-rate
                     weighted) *)
                  let chi_prompt =
                    Array.init g_coarse (fun gc ->
                      let acc = ref 0.0 in
                      for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                        acc := !acc +. nuc.chi_prompt.(hf)
                      done;
                      !acc)
                  in
                  let sum_cp = Array.fold_left ( +. ) 0.0 chi_prompt in
                  if sum_cp > 0.0
                  then
                    for gc = 0 to g_coarse - 1 do
                      chi_prompt.(gc) <- chi_prompt.(gc) /. sum_cp
                    done;
                  let chi_delayed = Array.make (i_del * g_coarse) 0.0 in
                  for d = 0 to i_del - 1 do
                    let sum_cd = ref 0.0 in
                    for gc = 0 to g_coarse - 1 do
                      let acc = ref 0.0 in
                      for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                        acc := !acc +. nuc.chi_delayed.((d * g_fine) + hf)
                      done;
                      chi_delayed.((d * g_coarse) + gc) <- !acc;
                      sum_cd := !sum_cd +. !acc
                    done;
                    if !sum_cd > 0.0
                    then
                      for gc = 0 to g_coarse - 1 do
                        chi_delayed.((d * g_coarse) + gc)
                        <- chi_delayed.((d * g_coarse) + gc) /. !sum_cd
                      done
                  done;
                  let collapse_fiss_vec vec =
                    Array.init g_coarse (fun gc ->
                      let num = ref 0.0 in
                      let den = ref 0.0 in
                      let fb = ref 0.0 in
                      for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                        let wf =
                          nuc.sigma_inf.((idx_f * g_fine) + hf) *. flux_spectrum.(hf)
                        in
                        num := !num +. (vec.(hf) *. wf);
                        den := !den +. wf;
                        fb := !fb +. (vec.(hf) *. flux_spectrum.(hf))
                      done;
                      if !den > 0.0 then !num /. !den else !fb /. w0_coarse.(gc))
                  in
                  let nu_prompt = collapse_fiss_vec nuc.nu_prompt in
                  let nu_delayed = Array.make (i_del * g_coarse) 0.0 in
                  for d = 0 to i_del - 1 do
                    let slice = Array.sub nuc.nu_delayed (d * g_fine) g_fine in
                    let cslice = collapse_fiss_vec slice in
                    Array.blit cslice 0 nu_delayed (d * g_coarse) g_coarse
                  done;
                  (* 5. Transmutation isomeric ratios weighted by channel reaction rate
                     (CR-A09). rx_id encoding: 0=(n,g), 1=(n,2n), 2=(n,p), 3=(n,alpha),
                     4=(n,n'). *)
                  let transmutation_rx_xs_fine rx_id hf =
                    match rx_id with
                    | 0 ->
                      (match idx_c with
                       | Some ic -> nuc.sigma_inf.((ic * g_fine) + hf)
                       | None -> 0.0)
                    | 1 -> nuc.sigma_inf.((idx_n2n * g_fine) + hf)
                    | 2 ->
                      (match idx_np with
                       | Some inp -> nuc.sigma_inf.((inp * g_fine) + hf)
                       | None -> 0.0)
                    | 3 ->
                      (match idx_na with
                       | Some ina -> nuc.sigma_inf.((ina * g_fine) + hf)
                       | None -> 0.0)
                    | _ ->
                      (match idx_c with
                       | Some ic -> nuc.sigma_inf.((ic * g_fine) + hf)
                       | None -> 0.0)
                  in
                  let kt = Array.length nuc.transmutation_branching.rx_id in
                  let isomeric_ratios = Array.make (kt * g_coarse) 0.0 in
                  for t = 0 to kt - 1 do
                    let rx_id = nuc.transmutation_branching.rx_id.(t) in
                    for gc = 0 to g_coarse - 1 do
                      let num = ref 0.0 in
                      let den = ref 0.0 in
                      let fb = ref 0.0 in
                      for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                        let br =
                          nuc.transmutation_branching.isomeric_ratios.((t * g_fine) + hf)
                        in
                        let w_rr =
                          transmutation_rx_xs_fine rx_id hf *. flux_spectrum.(hf)
                        in
                        num := !num +. (br *. w_rr);
                        den := !den +. w_rr;
                        fb := !fb +. (br *. flux_spectrum.(hf))
                      done;
                      isomeric_ratios.((t * g_coarse) + gc)
                      <- (if !den > 0.0 then !num /. !den else !fb /. w0_coarse.(gc))
                    done
                  done;
                  { nuc with
                    sigma_inf
                  ; f_factors
                  ; scatter_l
                  ; chi_prompt
                  ; chi_delayed
                  ; nu_prompt
                  ; nu_delayed
                  ; transmutation_branching =
                      { nuc.transmutation_branching with isomeric_ratios }
                  }
                in
                let sph_res =
                  let n_sph = Array.length b.sph_factors in
                  let rec loop_sph i acc =
                    if i >= n_sph
                    then Ok (Array.of_list (List.rev acc))
                    else (
                      let reg, mu = b.sph_factors.(i) in
                      if Array.length mu = g_coarse
                      then loop_sph (i + 1) ((reg, mu) :: acc)
                      else if Array.length mu = g_fine
                      then (
                        let mu_c =
                          Array.init g_coarse (fun gc ->
                            let acc_mu = ref 0.0 in
                            for
                              hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1
                            do
                              acc_mu := !acc_mu +. (mu.(hf) *. flux_spectrum.(hf))
                            done;
                            !acc_mu /. w0_coarse.(gc))
                        in
                        loop_sph (i + 1) ((reg, mu_c) :: acc))
                      else
                        Error
                          (Printf.sprintf
                             "SPH region '%s' length %d matches neither g_fine=%d nor \
                              g_coarse=%d"
                             reg
                             (Array.length mu)
                             g_fine
                             g_coarse))
                  in
                  loop_sph 0 []
                in
                (match sph_res with
                 | Error _ as e -> e
                 | Ok sph_factors ->
                   let collapsed =
                     { meta = { b.meta with energy_bounds_ev = target_bounds_ev }
                     ; inv_velocity_s_per_cm = collapse_reg_g b.inv_velocity_s_per_cm
                     ; escape_xs =
                         { b.escape_xs with
                           dancoff = collapse_reg_g b.escape_xs.dancoff
                         ; sigma_e_cm_inv = collapse_reg_g b.escape_xs.sigma_e_cm_inv
                         }
                     ; decay_heat = b.decay_heat
                     ; sph_factors
                     ; pin_form_factors = b.pin_form_factors
                     ; nuclides = Array.map collapse_nuc b.nuclides
                     ; covariances = [||]
                     }
                   in
                   if validate
                   then (
                     match Validate.validate_bundle collapsed with
                     | Error _ as e -> e
                     | Ok () -> Ok collapsed)
                   else Ok collapsed)))))
;;
