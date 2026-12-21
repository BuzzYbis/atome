(* SPDX-License-Identifier: MIT *)

(** Internal fine-to-coarse reaction/scattering condensation, SPH collapse, bundle
    finalization, and immutable [iarray] snapshot helpers for parallel [Collapse]. *)

open Atome_units
open Types
open Atome_error.Collapse
open Checks
open Import
open Collapse_shielding
module F = Stdlib_upstream_compatible.Float_u

(* - functions section - *)

(* Collapse validation and region condensation *)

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
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Guard above guarantees [g_coarse >= 0] and
     [Array.length dense = g_coarse * g_coarse]; [indptr] has length [g_coarse + 1].
     Second pass sees the exact same [nnz] predicates, keeping [0 <= pos < nnz]. *)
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
  (* -------------------------------- UNSAFE -------------------------------- *)
  { n_rows = g_coarse; n_cols = g_coarse; indptr; indices; values }
;;

(** Condenses all nuclides for one region in two passes:
    1) collapse [sigma_inf], [l >= 1] scatter, and [f_factors] (current-weighted for
       [p1_transport]);
    2) solve coarse Bondarenko [sigma0] for self-shielded [l = 0] scatter + diagonal
       closure, fission spectra, and transmutation ratios. *)
let collapse_region_nuclides
  ?(log = Atome_log.noop)
  ?(pchip_s0 = true)
  ?(rr_preserve = false)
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
     current-weighted sig_tr_j / str_inf_coarse for p1_transport). Reuse a single dense
     scratch buffer across all nuclides and Legendre orders, and keep [s1_out_coarse],
     [sig_el_fine], and [sig_tr_fine] so [rr_preserve] avoids O(G_coarse * nnz) rescans. *)
  let dense_scratch = Array.make (g_coarse * g_coarse) 0.0 in
  let pass1_s1_out = Array.make n_nuc [||] in
  let pass1_sig_el_f = Array.make n_nuc [||] in
  let pass1_sig_tr_f = Array.make n_nuc [||] in
  let pass1_nucs =
    Array.mapi
      (fun idx_n (nuc : nuclide_data) ->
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
              Array.fill dense_scratch 0 (g_coarse * g_coarse) 0.0;
              for dst_h = 0 to g_fine - 1 do
                let dst_c = Group_idx.of_int_dst fine_to_coarse.(dst_h) in
                let d_off = Group_idx.to_int_dst dst_c * g_coarse in
                for k = mf.indptr.(dst_h) to mf.indptr.(dst_h + 1) - 1 do
                  let src_h = mf.indices.(k) in
                  let src_c = Group_idx.of_int_src fine_to_coarse.(src_h) in
                  let s = Group_idx.to_int_src src_c in
                  dense_scratch.(d_off + s)
                  <- dense_scratch.(d_off + s) +. (mf.values.(k) *. wl.(src_h))
                done
              done;
              for dst = 0 to g_coarse - 1 do
                let row = dst * g_coarse in
                for src = 0 to g_coarse - 1 do
                  dense_scratch.(row + src) <- dense_scratch.(row + src) /. wl_c.(src)
                done
              done;
              dense_to_csr ~g_coarse ~keep_diag:false dense_scratch))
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
        pass1_s1_out.(idx_n) <- s1_out_coarse;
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
        pass1_sig_el_f.(idx_n) <- sig_el_fine;
        pass1_sig_tr_f.(idx_n) <- sig_tr_fine;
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
        let rr_w_arr = Array.make g_fine 0.0 in
        let den_c_arr = Array.make g_coarse 0.0 in
        let str_inf_c_arr = Array.make g_coarse 0.0 in
        for rx_ss = 0 to n_rx_ss - 1 do
          let is_p1 = rx_ss_is_p1_tr.(rx_ss) in
          let w_spec = if is_p1 then w1_spectrum else flux_spectrum in
          let w_c = if is_p1 then w1_coarse else w0_coarse in
          let rx_w, rx_w_off = ss_weight_arr_and_off.(rx_ss) in
          for gc = 0 to g_coarse - 1 do
            let mutable den = 0.0 in
            for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
              let rr_w = rx_w.(rx_w_off + hf) *. w_spec.(hf) in
              rr_w_arr.(hf) <- rr_w;
              den <- den +. rr_w
            done;
            den_c_arr.(gc) <- den;
            if is_p1
            then (
              let st_c = sigma_inf.((rx.idx_t * g_coarse) + gc) in
              let d = st_c -. s1_out_coarse.(gc) in
              str_inf_c_arr.(gc) <- (if d > 0.0 then d else st_c))
          done;
          for it = 0 to n_t - 1 do
            for is = 0 to n_s0 - 1 do
              let fine_base = ((((rx_ss * n_t) + it) * n_s0) + is) * g_fine in
              let coarse_base = ((((rx_ss * n_t) + it) * n_s0) + is) * g_coarse in
              for gc = 0 to g_coarse - 1 do
                let hf0 = fine_cut_indices.(gc) in
                let hf1 = fine_cut_indices.(gc + 1) - 1 in
                let mutable num = 0.0 in
                for hf = hf0 to hf1 do
                  num <- num +. (nuc.f_factors.(fine_base + hf) *. rr_w_arr.(hf))
                done;
                let den = den_c_arr.(gc) in
                let sp_c = w_c.(gc) in
                let f_val =
                  if is_p1 && den > 0.0
                  then (
                    let sig_tr_j = num /. sp_c in
                    let str_inf_c = str_inf_c_arr.(gc) in
                    if str_inf_c > 0.0 && sig_tr_j > 0.0
                    then Float.max 1e-4 (sig_tr_j /. str_inf_c)
                    else (
                      let mutable fallback_num = 0.0 in
                      for hf = hf0 to hf1 do
                        fallback_num
                        <- fallback_num +. (nuc.f_factors.(fine_base + hf) *. w_spec.(hf))
                      done;
                      Float.max 1e-4 (fallback_num /. sp_c)))
                  else if den > 0.0
                  then num /. den
                  else (
                    let mutable fallback_num = 0.0 in
                    for hf = hf0 to hf1 do
                      fallback_num
                      <- fallback_num +. (nuc.f_factors.(fine_base + hf) *. w_spec.(hf))
                    done;
                    fallback_num /. sp_c)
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
     identically. When [rr_preserve] is on, iterate 3 self-consistent passes scaling each
     active nuclide's coarse f_factors.(rx_ss, *, *, gc) so the 33G Bondarenko reaction
     rate reproduces the exact 1968G self-shielded rate (including subgroup mutual
     shielding when enabled on the fine solve). *)
  let fel_coarse_by_k =
    match ss_reg with
    | None -> None
    | Some (temp_k, mr) ->
      let active_c =
        Array.mapi (fun k idx_n -> pass1_nucs.(idx_n), snd mr.active.(k)) mr.active_idx
      in
      let n_mix = Array.length active_c in
      if rr_preserve && n_mix > 0
      then (
        let rx_ss_opts =
          [| rx.idx_ss_t; rx.idx_ss_c; rx.idx_ss_f; rx.idx_ss_el; rx.idx_ss_p1 |]
        in
        let fine_f_tbls =
          [| mr.ft_table; mr.fc_table; mr.ff_table; mr.fel_table; mr.fp1_table |]
        in
        let fine_rr = Array.init n_mix (fun _ -> Array.make (5 * g_coarse) 0.0) in
        for k = 0 to n_mix - 1 do
          let idx_n = mr.active_idx.(k) in
          let nuc_f = b.nuclides.(idx_n) in
          let k_off = k * g_fine in
          let rx_wf_arr_and_off =
            [| nuc_f.sigma_inf, rx.idx_t * g_fine
             ; nuc_f.sigma_inf, rx.idx_c * g_fine
             ; nuc_f.sigma_inf, rx.idx_f * g_fine
             ; pass1_sig_el_f.(idx_n), 0
             ; pass1_sig_tr_f.(idx_n), 0
            |]
          in
          for ri = 0 to 4 do
            let f_tbl = fine_f_tbls.(ri) in
            let w_arr = if ri = 4 then w1_spectrum else flux_spectrum in
            let rr_w, rr_off = rx_wf_arr_and_off.(ri) in
            for gc = 0 to g_coarse - 1 do
              let mutable acc = 0.0 in
              for hf = fine_cut_indices.(gc) to fine_cut_indices.(gc + 1) - 1 do
                acc <- acc +. (f_tbl.(k_off + hf) *. rr_w.(rr_off + hf) *. w_arr.(hf))
              done;
              fine_rr.(k).((ri * g_coarse) + gc) <- acc
            done
          done
        done;
        let coarse_rx_w k ri gc =
          let nuc_c, _ = active_c.(k) in
          match ri with
          | 0 -> nuc_c.sigma_inf.((rx.idx_t * g_coarse) + gc)
          | 1 -> nuc_c.sigma_inf.((rx.idx_c * g_coarse) + gc)
          | 2 -> nuc_c.sigma_inf.((rx.idx_f * g_coarse) + gc)
          | 3 ->
            Float.max
              0.0
              (nuc_c.sigma_inf.((rx.idx_t * g_coarse) + gc)
               -. nuc_c.sigma_inf.((rx.idx_a * g_coarse) + gc))
          | _ ->
            let st = nuc_c.sigma_inf.((rx.idx_t * g_coarse) + gc) in
            let s1_col = pass1_s1_out.(mr.active_idx.(k)).(gc) in
            if st -. s1_col > 0.0 then st -. s1_col else st
        in
        for pass = 0 to 2 do
          let mc =
            solve_bondarenko_mixture_opt
              ~pchip_s0
              ~subgroup_mutual:0
              ~energy_bounds_ev:target_bounds_ev
              ~i_del
              ~grid
              ~rx
              ~ng:g_coarse
              ~temp_k
              ~all_nuclides:pass1_nucs
              ~active:active_c
          in
          let coarse_f_tbls =
            [| mc.ft_table; mc.fc_table; mc.ff_table; mc.fel_table; mc.fp1_table |]
          in
          for k = 0 to n_mix - 1 do
            let nuc_c, _ = active_c.(k) in
            let zai = Nuclide_id.to_int nuc_c.zai in
            let k_off = k * g_coarse in
            for ri = 0 to 4 do
              match rx_ss_opts.(ri) with
              | Null -> ()
              | This rx_ss ->
                let w_c = if ri = 4 then w1_coarse else w0_coarse in
                let f_tbl = coarse_f_tbls.(ri) in
                for gc = 0 to g_coarse - 1 do
                  let r_f = fine_rr.(k).((ri * g_coarse) + gc) in
                  let r_c = f_tbl.(k_off + gc) *. coarse_rx_w k ri gc *. w_c.(gc) in
                  if r_f > 0.0 && r_c > 0.0
                  then (
                    let eta = Float.max 0.5 (Float.min 2.0 (r_f /. r_c)) in
                    if pass = 2
                       && gc >= 17
                       && gc <= 26
                       && ((zai = 922380 && ri = 1) || (zai = 942390 && ri = 2))
                    then
                      [%log.t.debug
                        log
                          "rr_preserve eta"
                          (zai : int)
                          ~rx:(ri : int)
                          ~group:(gc : int)
                          (eta : float)];
                    for it = 0 to n_t - 1 do
                      for is = 0 to n_s0 - 1 do
                        let pos =
                          (((((rx_ss * n_t) + it) * n_s0) + is) * g_coarse) + gc
                        in
                        nuc_c.f_factors.(pos)
                        <- Float.max 1e-6 (nuc_c.f_factors.(pos) *. eta)
                      done
                    done)
                done
            done
          done
        done;
        let mc_final =
          solve_bondarenko_mixture_opt
            ~pchip_s0
            ~subgroup_mutual:0
            ~energy_bounds_ev:target_bounds_ev
            ~i_del
            ~grid
            ~rx
            ~ng:g_coarse
            ~temp_k
            ~all_nuclides:pass1_nucs
            ~active:active_c
        in
        log_bondarenko_convergence ~log ~solver:"coarse_collapse_rr" ~temp_k mc_final;
        Some mc_final.fel_table)
      else (
        let mc =
          solve_bondarenko_mixture_opt
            ~pchip_s0
            ~subgroup_mutual:0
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
        Some mc.fel_table)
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
        Array.fill dense_scratch 0 (g_coarse * g_coarse) 0.0;
        let dense = dense_scratch in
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

(* Public collapse API *)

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
