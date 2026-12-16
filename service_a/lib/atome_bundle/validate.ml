open Atome_units
open Types

let find_index arr needle =
  let n = Array.length arr in
  let rec loop i =
    if i >= n then None else if arr.(i) = needle then Some i else loop (i + 1)
  in
  loop 0
;;

let contains_substring ~needle s =
  let nl = String.length needle in
  let sl = String.length s in
  let rec loop i =
    if i + nl > sl
    then false
    else if String.sub s i nl = needle
    then true
    else loop (i + 1)
  in
  loop 0
;;

let is_safe_region_id r =
  String.length r > 0
  && r <> "."
  && (not (String.contains r '/'))
  && (not (String.contains r '\\'))
  && (not (String.contains r '\000'))
  && not (contains_substring ~needle:".." r)
;;

let is_valid_zai tz =
  if tz >= 9_900_000 && tz <= 9_909_999
  then Result.is_ok (Nuclide_id.make_lfp tz)
  else if tz >= 0
  then (
    let z = tz / 10_000 in
    let rem = tz mod 10_000 in
    let a = rem / 10 in
    let isomer = rem mod 10 in
    Result.is_ok (Nuclide_id.make ~z ~a ~isomer))
  else false
;;

let is_strictly_ascending_pos arr =
  let n = Array.length arr in
  let ok = ref (n > 0) in
  for i = 0 to n - 1 do
    if (not (Float.is_finite arr.(i))) || arr.(i) <= 0.0 then ok := false;
    if i + 1 < n && not (arr.(i) < arr.(i + 1)) then ok := false
  done;
  !ok
;;

let is_strictly_monotonic_pos arr =
  let n = Array.length arr in
  if n < 2
  then false
  else (
    let all_pos = Array.for_all (fun v -> Float.is_finite v && v > 0.0) arr in
    if not all_pos
    then false
    else (
      let asc = ref true in
      let desc = ref true in
      for i = 0 to n - 2 do
        if not (arr.(i) < arr.(i + 1)) then asc := false;
        if not (arr.(i) > arr.(i + 1)) then desc := false
      done;
      !asc || !desc))
;;

let validate_csr label g (m : csr_matrix) =
  if m.n_rows <> g || m.n_cols <> g
  then
    Error (Printf.sprintf "%s: CSR dimensions %dx%d != %dx%d" label m.n_rows m.n_cols g g)
  else if Array.length m.indptr <> g + 1
  then Error (Printf.sprintf "%s: indptr length != G+1" label)
  else if m.indptr.(0) <> 0
  then Error (Printf.sprintf "%s: indptr.(0) != 0" label)
  else if m.indptr.(g) <> Array.length m.indices
  then Error (Printf.sprintf "%s: indptr.(G) != nnz" label)
  else if Array.length m.values <> Array.length m.indices
  then Error (Printf.sprintf "%s: values length != indices length" label)
  else (
    let rec check_rows r =
      if r >= g
      then Ok ()
      else if m.indptr.(r) > m.indptr.(r + 1)
      then Error (Printf.sprintf "%s: indptr not monotonic at row %d" label r)
      else check_rows (r + 1)
    in
    match check_rows 0 with
    | Error _ as e -> e
    | Ok () ->
      let nnz = Array.length m.indices in
      let rec check_cols k =
        if k >= nnz
        then Ok ()
        else if m.indices.(k) < 0 || m.indices.(k) >= g
        then Error (Printf.sprintf "%s: column index out of bounds at %d" label k)
        else if not (Float.is_finite m.values.(k))
        then Error (Printf.sprintf "%s: non-finite CSR value at %d" label k)
        else check_cols (k + 1)
      in
      check_cols 0)
;;

module F = Stdlib_upstream_compatible.Float_u

(** Sum of column [src_g] of [m] outside the diagonal, as an unboxed float. Checked
    [@zero_alloc] by the OxCaml compiler. *)
let[@zero_alloc] off_diag_column_sum_u (m : csr_matrix) src_g : float# =
  let mutable sum = F.of_float 0.0 in
  for dst_g = 0 to m.n_rows - 1 do
    if dst_g <> src_g
    then
      for k = m.indptr.(dst_g) to m.indptr.(dst_g + 1) - 1 do
        if m.indices.(k) = src_g then sum <- F.add sum (F.of_float m.values.(k))
      done
  done;
  sum
;;

(** Diagonal entry [m.(g).(g)] (0.0 when absent; the last stored one if repeated), as an
    unboxed float. Checked [@zero_alloc]. *)
let[@zero_alloc] diag_entry_u (m : csr_matrix) g : float# =
  let mutable v = F.of_float 0.0 in
  for k = m.indptr.(g) to m.indptr.(g + 1) - 1 do
    if m.indices.(k) = g then v <- F.of_float m.values.(k)
  done;
  v
;;

let off_diag_column_sum (m : csr_matrix) src_g =
  F.to_float (off_diag_column_sum_u m src_g)
;;

let diag_entry (m : csr_matrix) g = F.to_float (diag_entry_u m g)

(** Single-pass O(nnz) computation of off-diagonal column sums and diagonal entries of
    [m], matching [off_diag_column_sum_u] and [diag_entry_u] accumulation order
    bit-for-bit. Checked [@zero_alloc] by the OxCaml compiler. *)
let[@zero_alloc] csr_column_sums_and_diags_into
  (m : csr_matrix)
  ~(off_diag : float array)
  ~(diag : float array)
  =
  let g = m.n_rows in
  for i = 0 to g - 1 do
    Array.unsafe_set off_diag i 0.0;
    Array.unsafe_set diag i 0.0
  done;
  let indptr = m.indptr in
  let indices = m.indices in
  let values = m.values in
  for dst = 0 to g - 1 do
    let k_end = Array.unsafe_get indptr (dst + 1) - 1 in
    for k = Array.unsafe_get indptr dst to k_end do
      let src = Array.unsafe_get indices k in
      let v = Array.unsafe_get values k in
      if src = dst
      then Array.unsafe_set diag dst v
      else Array.unsafe_set off_diag src (Array.unsafe_get off_diag src +. v)
    done
  done
;;

(** Schema 2.0.0 covariances: one per bundle nuclide at most, [G] groups, distinct
    positive u32 reaction codes, [N * N] finite matrices ([N = R * G]), [rel_cov]
    symmetric within [1e-12] of its largest entry with a non-negative diagonal, [factor]
    lower-triangular, and a finite non-negative [clip_frobenius_rel]. *)
let validate_covariances (b : bundle) g =
  let nuclide_zais = Hashtbl.create (max 4 (Array.length b.nuclides)) in
  Array.iter
    (fun (nuc : nuclide_data) ->
      Hashtbl.replace nuclide_zais (Nuclide_id.to_int nuc.zai) ())
    b.nuclides;
  let seen = Hashtbl.create (max 4 (Array.length b.covariances)) in
  let check (c : nuclide_covariance) =
    let zai = Nuclide_id.to_int c.zai in
    let bad msg = Error (Printf.sprintf "covariance of ZAI %d: %s" zai msg) in
    let r = Array.length c.reactions in
    let n = r * c.n_groups in
    if Hashtbl.mem seen zai
    then bad "duplicate ZAI"
    else if not (Hashtbl.mem nuclide_zais zai)
    then bad "ZAI is not a nuclide of the bundle"
    else if c.n_groups <> g
    then bad (Printf.sprintf "n_groups %d != G=%d" c.n_groups g)
    else if r = 0
    then bad "no reactions"
    else if Array.exists (fun mt -> mt <= 0 || mt > 0xffff_ffff) c.reactions
    then bad "reaction codes must be positive u32 values"
    else if List.length (List.sort_uniq compare (Array.to_list c.reactions)) <> r
    then bad "duplicate reaction code"
    else if Array.length c.rel_cov <> n * n || Array.length c.factor <> n * n
    then bad (Printf.sprintf "rel_cov/factor length != N*N with N=%d" n)
    else if (not (Float.is_finite c.clip_frobenius_rel)) || c.clip_frobenius_rel < 0.0
    then bad "clip_frobenius_rel must be finite and >= 0"
    else if Array.exists (fun v -> not (Float.is_finite v)) c.rel_cov
            || Array.exists (fun v -> not (Float.is_finite v)) c.factor
    then bad "non-finite rel_cov or factor entry"
    else (
      let scale = Array.fold_left (fun m v -> Float.max m (Float.abs v)) 0.0 c.rel_cov in
      let err = ref None in
      for i = 0 to n - 1 do
        if Option.is_none !err && c.rel_cov.((i * n) + i) < 0.0
        then err := Some (Printf.sprintf "negative variance at index %d" i);
        for j = i + 1 to n - 1 do
          if Option.is_none !err
          then
            if Float.abs (c.rel_cov.((i * n) + j) -. c.rel_cov.((j * n) + i))
               > 1e-12 *. scale
            then err := Some (Printf.sprintf "rel_cov not symmetric at (%d, %d)" i j)
            else if c.factor.((i * n) + j) <> 0.0
            then
              err := Some (Printf.sprintf "factor not lower-triangular at (%d, %d)" i j)
        done
      done;
      match !err with
      | Some msg -> bad msg
      | None ->
        Hashtbl.add seen zai ();
        Ok ())
  in
  let rec loop idx =
    if idx >= Array.length b.covariances
    then Ok ()
    else (
      match check b.covariances.(idx) with
      | Error _ as e -> e
      | Ok () -> loop (idx + 1))
  in
  loop 0
;;

let validate_bundle (b : bundle) =
  let eb = b.meta.energy_bounds_ev in
  let g = Array.length eb - 1 in
  if g <= 0
  then Error "energy_bounds_ev must have at least 2 bounds (G >= 1)"
  else if not
            (let ok = ref true in
             for i = 0 to g - 1 do
               if not (Units.to_float eb.(i) > Units.to_float eb.(i + 1)) then ok := false
             done;
             Units.to_float eb.(g) > 0.0 && Float.is_finite (Units.to_float eb.(0)) && !ok)
  then Error "Invariant (i): energy_bounds_ev must satisfy E_0 > E_1 > ... > E_G > 0"
  else (
    let n_reg = Array.length b.meta.region_ids in
    let n_rx = Array.length b.meta.rx_names in
    let n_rx_ss = Array.length b.meta.rx_ss_names in
    let n_t = Array.length b.meta.temperature_grid_k in
    let n_s0 = Array.length b.meta.sigma0_grid_b in
    let i_del = Array.length b.meta.delayed_lambda_s_inv in
    if n_reg = 0
    then Error "region_ids cannot be empty"
    else if Array.exists (fun r -> not (is_safe_region_id r)) b.meta.region_ids
    then
      Error
        "region_ids must be non-empty safe HDF5 path segments (no '/', '..', '\\', or \
         NUL)"
    else if let seen_regs = Hashtbl.create n_reg in
            let dup = ref false in
            Array.iter
              (fun r ->
                if Hashtbl.mem seen_regs r
                then dup := true
                else Hashtbl.add seen_regs r ())
              b.meta.region_ids;
            !dup
    then Error "region_ids contains duplicate entries"
    else if Array.length b.inv_velocity_s_per_cm <> n_reg * g
    then Error "inv_velocity_s_per_cm shape mismatch"
    else if Array.exists
              (fun v -> (not (Float.is_finite v)) || v <= 0.0)
              b.inv_velocity_s_per_cm
    then Error "inv_velocity_s_per_cm entries must be finite and > 0"
    else if n_t < 2 || n_s0 < 2
    then Error "temperature_grid_k and sigma0_grid_b must each have >= 2 entries"
    else if not
              (is_strictly_ascending_pos
                 (Array.map Units.to_float b.meta.temperature_grid_k))
    then Error "temperature_grid_k must be strictly ascending, finite, and > 0"
    else if not
              (is_strictly_monotonic_pos (Array.map Units.to_float b.meta.sigma0_grid_b))
    then
      Error
        "sigma0_grid_b must be strictly monotonic (ascending or descending), finite, and \
         > 0"
    else if Array.exists
              (fun q ->
                let v = Units.to_float q in
                (not (Float.is_finite v)) || v <= 0.0)
              b.meta.delayed_lambda_s_inv
    then Error "delayed_lambda_s_inv entries must be finite and > 0"
    else if (not (Float.is_finite b.escape_xs.bell_factor))
            || b.escape_xs.bell_factor <= 0.0
            || Array.length b.escape_xs.mean_chord_cm <> n_reg
            || Array.exists
                 (fun v -> (not (Float.is_finite v)) || v <= 0.0)
                 b.escape_xs.mean_chord_cm
            || Array.length b.escape_xs.dancoff <> n_reg * g
            || Array.exists
                 (fun c -> (not (Float.is_finite c)) || c < 0.0 || c > 1.0)
                 b.escape_xs.dancoff
            || Array.length b.escape_xs.sigma_e_cm_inv <> n_reg * g
            || Array.exists
                 (fun v -> (not (Float.is_finite v)) || v < 0.0)
                 b.escape_xs.sigma_e_cm_inv
    then Error "escape_xs domain or shape check failed (dancoff must lie in [0, 1])"
    else if Array.length b.decay_heat.alpha_h = 0
            || Array.length b.decay_heat.alpha_h
               <> Array.length b.decay_heat.lambda_h_s_inv
            || Array.exists
                 (fun v -> (not (Float.is_finite v)) || v < 0.0)
                 b.decay_heat.alpha_h
            || Array.exists
                 (fun v -> (not (Float.is_finite v)) || v <= 0.0)
                 b.decay_heat.lambda_h_s_inv
            || Float.abs (Array.fold_left ( +. ) 0.0 b.decay_heat.alpha_h -. 1.0) > 1e-5
    then
      Error
        "decay_heat metadata must be non-empty with equal lengths, alpha_h >= 0 summing \
         to 1, lambda_h_s_inv > 0"
    else if Array.length b.nuclides = 0
    then Error "nuclides cannot be empty"
    else (
      match
        ( find_index b.meta.rx_names "total"
        , find_index b.meta.rx_names "absorption"
        , find_index b.meta.rx_names "fission"
        , find_index b.meta.rx_names "n2n" )
      with
      | Some idx_t, Some idx_a, Some idx_f, Some idx_n2n ->
        let idx_nu_f = find_index b.meta.rx_names "nu_fission" in
        let idx_n3n = find_index b.meta.rx_names "n3n" in
        let check_nuclide (nuc : nuclide_data) =
          let zai = Nuclide_id.to_int nuc.zai in
          if (not (Float.is_finite nuc.atomic_mass_amu)) || nuc.atomic_mass_amu <= 0.0
          then Error (Printf.sprintf "nuclide %d: invalid atomic_mass_amu" zai)
          else if let dlam = Units.to_float nuc.decay_lambda_s_inv in
                  let sflam = Units.to_float nuc.lambda_sf_s_inv in
                  let kp = Units.to_float nuc.kappa_prompt_ev in
                  let kd = Units.to_float nuc.kappa_decay_ev in
                  let kc = Units.to_float nuc.kappa_capture_ev in
                  not
                    (Float.is_finite dlam
                     && dlam >= 0.0
                     && Float.is_finite sflam
                     && sflam >= 0.0
                     && Float.is_finite kp
                     && kp >= 0.0
                     && Float.is_finite kd
                     && kd >= 0.0
                     && Float.is_finite kc
                     && kc >= 0.0)
          then
            Error
              (Printf.sprintf "nuclide %d: negative or non-finite scalar metadata" zai)
          else if Array.length nuc.sigma_inf <> n_rx * g
          then Error (Printf.sprintf "nuclide %d: sigma_inf shape mismatch" zai)
          else if Array.exists (fun v -> v < 0.0 || not (Float.is_finite v)) nuc.sigma_inf
          then Error (Printf.sprintf "Invariant (iii): nuclide %d negative sigma_inf" zai)
          else if Array.length nuc.f_factors <> n_rx_ss * n_t * n_s0 * g
          then Error (Printf.sprintf "nuclide %d: f_factors shape mismatch" zai)
          else if Array.exists
                    (fun v -> v <= 0.0 || not (Float.is_finite v))
                    nuc.f_factors
          then
            Error
              (Printf.sprintf "Invariant (iii): nuclide %d non-positive f_factors" zai)
          else if Array.length nuc.chi_prompt <> g
          then
            Error
              (Printf.sprintf
                 "nuclide %d: chi_prompt length %d != G=%d"
                 zai
                 (Array.length nuc.chi_prompt)
                 g)
          else if Array.exists
                    (fun v -> (not (Float.is_finite v)) || v < 0.0)
                    nuc.chi_prompt
          then Error (Printf.sprintf "nuclide %d: negative or non-finite chi_prompt" zai)
          else if Array.length nuc.chi_delayed <> i_del * g
          then
            Error
              (Printf.sprintf
                 "nuclide %d: chi_delayed length %d != I*G=%d"
                 zai
                 (Array.length nuc.chi_delayed)
                 (i_del * g))
          else if Array.exists
                    (fun v -> (not (Float.is_finite v)) || v < 0.0)
                    nuc.chi_delayed
          then Error (Printf.sprintf "nuclide %d: negative or non-finite chi_delayed" zai)
          else if Array.length nuc.nu_prompt <> g
          then
            Error
              (Printf.sprintf
                 "nuclide %d: nu_prompt length %d != G=%d"
                 zai
                 (Array.length nuc.nu_prompt)
                 g)
          else if Array.exists
                    (fun v -> (not (Float.is_finite v)) || v < 0.0 || v > 20.0)
                    nuc.nu_prompt
          then
            Error
              (Printf.sprintf
                 "nuclide %d: negative, non-finite, or unphysical (> 20) nu_prompt"
                 zai)
          else if Array.length nuc.nu_delayed <> i_del * g
          then
            Error
              (Printf.sprintf
                 "nuclide %d: nu_delayed length %d != I*G=%d"
                 zai
                 (Array.length nuc.nu_delayed)
                 (i_del * g))
          else if Array.exists
                    (fun v -> (not (Float.is_finite v)) || v < 0.0)
                    nuc.nu_delayed
          then Error (Printf.sprintf "nuclide %d: negative or non-finite nu_delayed" zai)
          else (
            let rec bad_nu_group grp =
              if grp >= g
              then None
              else (
                let nu_p = nuc.nu_prompt.(grp) in
                let nu_d_sum = ref 0.0 in
                for d = 0 to i_del - 1 do
                  nu_d_sum := !nu_d_sum +. nuc.nu_delayed.((d * g) + grp)
                done;
                if !nu_d_sum > 1.0
                then
                  Some
                    (Printf.sprintf
                       "nuclide %d g=%d unphysical nu_delayed sum %.12g > 1.0"
                       zai
                       grp
                       !nu_d_sum)
                else (
                  match idx_nu_f with
                  | Some idx_nf ->
                    let sig_f = nuc.sigma_inf.((idx_f * g) + grp) in
                    let nu_sig_f = nuc.sigma_inf.((idx_nf * g) + grp) in
                    let expected = (nu_p +. !nu_d_sum) *. sig_f in
                    let tol = (1e-2 *. Float.max nu_sig_f expected) +. 1e-9 in
                    if Float.abs (nu_sig_f -. expected) > tol
                    then
                      Some
                        (Printf.sprintf
                           "nuclide %d g=%d nu_fission=%.12g disagrees with \
                            (nu_p+nu_d)*sig_f=%.12g"
                           zai
                           grp
                           nu_sig_f
                           expected)
                    else bad_nu_group (grp + 1)
                  | None -> bad_nu_group (grp + 1)))
            in
            match bad_nu_group 0 with
            | Some msg -> Error msg
            | None ->
              if Array.length nuc.scatter_l <> b.meta.legendre_order_max + 1
              then Error (Printf.sprintf "nuclide %d: scatter_l length mismatch" zai)
              else (
                let rec check_l l =
                  if l >= Array.length nuc.scatter_l
                  then Ok ()
                  else (
                    match
                      validate_csr
                        (Printf.sprintf "nuclide %d l=%d" zai l)
                        g
                        nuc.scatter_l.(l)
                    with
                    | Error _ as e -> e
                    | Ok () -> check_l (l + 1))
                in
                match check_l 0 with
                | Error _ as e -> e
                | Ok () ->
                  let is_fissile =
                    Array.exists (fun v -> v > 0.0) nuc.nu_prompt
                    ||
                    let found = ref false in
                    for grp = 0 to g - 1 do
                      if nuc.sigma_inf.((idx_f * g) + grp) > 0.0 then found := true
                    done;
                    !found
                  in
                  let spectra_ok =
                    if not is_fissile
                    then Ok ()
                    else (
                      let sum_p = Array.fold_left ( +. ) 0.0 nuc.chi_prompt in
                      if Float.abs (sum_p -. 1.0) > 1e-10
                      then
                        Error
                          (Printf.sprintf
                             "Invariant (ii): nuclide %d chi_prompt sum = %.12g != 1"
                             zai
                             sum_p)
                      else (
                        let rec check_del d =
                          if d >= i_del
                          then Ok ()
                          else (
                            let sum_d = ref 0.0 in
                            for grp = 0 to g - 1 do
                              sum_d := !sum_d +. nuc.chi_delayed.((d * g) + grp)
                            done;
                            if Float.abs (!sum_d -. 1.0) > 1e-10
                            then
                              Error
                                (Printf.sprintf
                                   "Invariant (ii): nuclide %d chi_delayed[%d] sum != 1"
                                   zai
                                   d)
                            else check_del (d + 1))
                        in
                        check_del 0))
                  in
                  (match spectra_ok with
                   | Error _ as e -> e
                   | Ok () ->
                     let db = nuc.decay_branching in
                     let kd = Array.length db.mode_id in
                     if Array.length db.target_zais <> kd
                        || Array.length db.branching_ratios <> kd
                     then
                       Error
                         (Printf.sprintf
                            "nuclide %d: decay_branching array length mismatch"
                            zai)
                     else if Array.exists (fun m -> m < 0 || m > 7) db.mode_id
                     then
                       Error
                         (Printf.sprintf
                            "nuclide %d: decay_branching mode_id outside documented 0..7 \
                             range"
                            zai)
                     else if Array.exists (fun tz -> not (is_valid_zai tz)) db.target_zais
                     then
                       Error (Printf.sprintf "nuclide %d: invalid decay target ZAI" zai)
                     else if Array.exists
                               (fun br ->
                                 (not (Float.is_finite br)) || br < 0.0 || br > 1.0)
                               db.branching_ratios
                     then
                       Error
                         (Printf.sprintf
                            "nuclide %d: decay branching ratio outside [0, 1]"
                            zai)
                     else (
                       let decay_ok =
                         if Units.to_float nuc.decay_lambda_s_inv > 0.0 && kd > 0
                         then (
                           let s = Array.fold_left ( +. ) 0.0 db.branching_ratios in
                           if Float.abs (s -. 1.0) > 1e-10
                           then
                             Error
                               (Printf.sprintf
                                  "Invariant (iv): nuclide %d decay branching sum = \
                                   %.12g != 1"
                                  zai
                                  s)
                           else Ok ())
                         else Ok ()
                       in
                       match decay_ok with
                       | Error _ as e -> e
                       | Ok () ->
                         let tb = nuc.transmutation_branching in
                         let kt = Array.length tb.rx_id in
                         if Array.length tb.target_zais <> kt
                            || Array.length tb.isomeric_ratios <> kt * g
                         then
                           Error
                             (Printf.sprintf
                                "nuclide %d: transmutation_branching shape mismatch"
                                zai)
                         else if Array.exists (fun r -> r < 0 || r > 255) tb.rx_id
                         then
                           Error
                             (Printf.sprintf
                                "nuclide %d: transmutation_branching rx_id out of u8 \
                                 range"
                                zai)
                         else if Array.exists
                                   (fun tz -> not (is_valid_zai tz))
                                   tb.target_zais
                         then
                           Error
                             (Printf.sprintf
                                "nuclide %d: invalid transmutation target ZAI"
                                zai)
                         else if Array.exists
                                   (fun v ->
                                     (not (Float.is_finite v)) || v < 0.0 || v > 1.0)
                                   tb.isomeric_ratios
                         then
                           Error
                             (Printf.sprintf
                                "nuclide %d: isomeric_ratios outside [0, 1]"
                                zai)
                         else (
                           let fy = nuc.fission_yields in
                           let ne = Array.length fy.incident_energies_ev in
                           let ky = Array.length fy.product_zais in
                           let ksf = Array.length fy.sf_product_zais in
                           if ne = 0 <> (ky = 0)
                              || Array.length fy.indep_yields <> ne * ky
                              || Array.length fy.cum_yields <> ne * ky
                              || Array.length fy.sf_yields <> ksf
                           then
                             Error
                               (Printf.sprintf
                                  "nuclide %d: fission_yields shape mismatch"
                                  zai)
                           else if Array.exists
                                     (fun v -> (not (Float.is_finite v)) || v < 0.0)
                                     fy.incident_energies_ev
                                   || (ne >= 2
                                       && not
                                            (is_strictly_ascending_pos
                                               fy.incident_energies_ev))
                           then
                             Error
                               (Printf.sprintf
                                  "nuclide %d: invalid fission_yields \
                                   incident_energies_ev"
                                  zai)
                           else if Array.exists
                                     (fun pz -> not (is_valid_zai pz))
                                     fy.product_zais
                           then
                             Error
                               (Printf.sprintf
                                  "nuclide %d: invalid fission product ZAI"
                                  zai)
                           else if Array.exists
                                     (fun pz -> not (is_valid_zai pz))
                                     fy.sf_product_zais
                           then
                             Error
                               (Printf.sprintf "nuclide %d: invalid SF product ZAI" zai)
                           else if Array.exists
                                     (fun v -> (not (Float.is_finite v)) || v < 0.0)
                                     fy.indep_yields
                                   || Array.exists
                                        (fun v -> (not (Float.is_finite v)) || v < 0.0)
                                        fy.cum_yields
                                   || Array.exists
                                        (fun v -> (not (Float.is_finite v)) || v < 0.0)
                                        fy.sf_yields
                           then
                             Error
                               (Printf.sprintf
                                  "nuclide %d: negative or non-finite fission yield"
                                  zai)
                           else (
                             (* NJOY GROUPR neutron-production closure check: single
                                O(nnz) CSR pass *)
                             let s0 = nuc.scatter_l.(0) in
                             let off_diag_arr = Array.make g 0.0 in
                             let diag_arr = Array.make g 0.0 in
                             csr_column_sums_and_diags_into
                               s0
                               ~off_diag:off_diag_arr
                               ~diag:diag_arr;
                             let rec check_g src_g =
                               if src_g >= g
                               then Ok ()
                               else (
                                 let sig_t = nuc.sigma_inf.((idx_t * g) + src_g) in
                                 let sig_a = nuc.sigma_inf.((idx_a * g) + src_g) in
                                 let sig_n2n = nuc.sigma_inf.((idx_n2n * g) + src_g) in
                                 let sig_n3n =
                                   match idx_n3n with
                                   | Some idx -> nuc.sigma_inf.((idx * g) + src_g)
                                   | None -> 0.0
                                 in
                                 let off_diag = Array.unsafe_get off_diag_arr src_g in
                                 let expected =
                                   sig_t
                                   -. sig_a
                                   +. sig_n2n
                                   +. (2.0 *. sig_n3n)
                                   -. off_diag
                                 in
                                 let actual = Array.unsafe_get diag_arr src_g in
                                 let tol = 1e-9 *. Float.max 1.0 (Float.abs sig_t) in
                                 if expected < -1e-11
                                 then
                                   Error
                                     (Printf.sprintf
                                        "NJOY GROUPR closure: nuclide %d g=%d implied \
                                         diagonal %.12g < 0"
                                        zai
                                        src_g
                                        expected)
                                 else if Float.abs (actual -. expected) > tol
                                 then
                                   Error
                                     (Printf.sprintf
                                        "NJOY GROUPR closure: nuclide %d g=%d \
                                         actual=%.12g != expected=%.12g"
                                        zai
                                        src_g
                                        actual
                                        expected)
                                 else check_g (src_g + 1))
                             in
                             check_g 0))))))
        in
        let seen_zais = Hashtbl.create (Array.length b.nuclides) in
        let rec loop_nucs i =
          if i >= Array.length b.nuclides
          then Ok ()
          else (
            let zai = Nuclide_id.to_int b.nuclides.(i).zai in
            if Hashtbl.mem seen_zais zai
            then Error (Printf.sprintf "duplicate nuclide ZAI %d" zai)
            else (
              Hashtbl.add seen_zais zai ();
              match check_nuclide b.nuclides.(i) with
              | Error _ as e -> e
              | Ok () -> loop_nucs (i + 1)))
        in
        let seen_sph_regs = Hashtbl.create (max 4 (Array.length b.sph_factors)) in
        let rec check_sph idx =
          if idx >= Array.length b.sph_factors
          then Ok ()
          else (
            let reg, mu = b.sph_factors.(idx) in
            if Hashtbl.mem seen_sph_regs reg
            then Error (Printf.sprintf "duplicate SPH region '%s'" reg)
            else if find_index b.meta.region_ids reg = None
            then
              Error
                (Printf.sprintf "SPH region '%s' not found in manifest region_ids" reg)
            else if Array.length mu <> g
            then
              Error
                (Printf.sprintf
                   "SPH region '%s' factor length %d != G=%d"
                   reg
                   (Array.length mu)
                   g)
            else if Array.exists (fun v -> (not (Float.is_finite v)) || v <= 0.0) mu
            then
              Error (Printf.sprintf "SPH region '%s' factors must be finite and > 0" reg)
            else (
              Hashtbl.add seen_sph_regs reg ();
              check_sph (idx + 1)))
        in
        let seen_pin_regs = Hashtbl.create (max 4 (Array.length b.pin_form_factors)) in
        let rec check_pin_recon idx =
          if idx >= Array.length b.pin_form_factors
          then Ok ()
          else (
            let reg, ff = b.pin_form_factors.(idx) in
            let n_pin = Array.length ff in
            if Hashtbl.mem seen_pin_regs reg
            then Error (Printf.sprintf "duplicate pin_recon region '%s'" reg)
            else if find_index b.meta.region_ids reg = None
            then
              Error
                (Printf.sprintf
                   "pin_recon region '%s' not found in manifest region_ids"
                   reg)
            else if n_pin = 0
            then Error (Printf.sprintf "pin_recon region '%s' form_factors empty" reg)
            else if Array.exists (fun v -> (not (Float.is_finite v)) || v <= 0.0) ff
            then
              Error
                (Printf.sprintf
                   "pin_recon region '%s' factors must be finite and > 0"
                   reg)
            else (
              let sum_ff = Array.fold_left ( +. ) 0.0 ff in
              let mean_ff = sum_ff /. float_of_int n_pin in
              if Float.abs (mean_ff -. 1.0) > 1e-9
              then
                Error
                  (Printf.sprintf
                     "pin_recon region '%s' mean factor %.12g != 1.0"
                     reg
                     mean_ff)
              else (
                Hashtbl.add seen_pin_regs reg ();
                check_pin_recon (idx + 1))))
        in
        let check_chi_mat (nuc : nuclide_data) =
          let zai = Nuclide_id.to_int nuc.zai in
          match nuc.chi_matrix with
          | None -> Ok ()
          | Some cm -> validate_csr (Printf.sprintf "nuclide %d chi_matrix" zai) g cm
        in
        let check_reg_nucs () =
          let seen_reg = Hashtbl.create (max 4 (Array.length b.region_nuclides)) in
          let expected_zais = Array.map (fun (n : nuclide_data) -> n.zai) b.nuclides in
          let rec check_reg i =
            if i >= Array.length b.region_nuclides
            then Ok ()
            else (
              let reg_id, reg_nucs = b.region_nuclides.(i) in
              if Hashtbl.mem seen_reg reg_id
              then Error (Printf.sprintf "duplicate region_nuclides entry '%s'" reg_id)
              else if find_index b.meta.region_ids reg_id = None
              then
                Error
                  (Printf.sprintf
                     "region_nuclides '%s' not found in manifest region_ids"
                     reg_id)
              else if Array.length reg_nucs <> Array.length expected_zais
              then
                Error
                  (Printf.sprintf
                     "region_nuclides '%s' count %d != nuclides %d"
                     reg_id
                     (Array.length reg_nucs)
                     (Array.length expected_zais))
              else (
                Hashtbl.add seen_reg reg_id ();
                let rec check_k k =
                  if k >= Array.length reg_nucs
                  then check_reg (i + 1)
                  else if reg_nucs.(k).zai <> expected_zais.(k)
                  then
                    Error
                      (Printf.sprintf
                         "region_nuclides '%s' ZAI mismatch at index %d"
                         reg_id
                         k)
                  else (
                    match check_nuclide reg_nucs.(k) with
                    | Error _ as e -> e
                    | Ok () ->
                      (match check_chi_mat reg_nucs.(k) with
                       | Error _ as e -> e
                       | Ok () -> check_k (k + 1)))
                in
                check_k 0))
          in
          check_reg 0
        in
        (match check_sph 0 with
         | Error _ as e -> e
         | Ok () ->
           (match check_pin_recon 0 with
            | Error _ as e -> e
            | Ok () ->
              (match loop_nucs 0 with
               | Error _ as e -> e
               | Ok () ->
                 let rec loop_chi i =
                   if i >= Array.length b.nuclides
                   then check_reg_nucs ()
                   else (
                     match check_chi_mat b.nuclides.(i) with
                     | Error _ as e -> e
                     | Ok () -> loop_chi (i + 1))
                 in
                 (match loop_chi 0 with
                  | Error _ as e -> e
                  | Ok () -> validate_covariances b g))))
      | _ -> Error "rx_names must contain 'total', 'absorption', 'fission', and 'n2n'"))
;;
