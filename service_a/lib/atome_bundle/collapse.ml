open Atome_units
open Types

let find_index arr needle =
  let n = Array.length arr in
  let rec loop i =
    if i >= n then None else if arr.(i) = needle then Some i else loop (i + 1)
  in
  loop 0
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
          let approx_eq a b = Float.abs (a -. b) <= 1e-9 *. Float.max 1.0 (Float.abs a) in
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
                          dense.((src * g_coarse) + src)
                          <- sig_t -. sig_a +. sig_n2n +. (2.0 *. sig_n3n) -. off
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
