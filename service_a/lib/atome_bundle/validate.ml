(* SPDX-License-Identifier: MIT *)

(** Bundle invariant checker executed before HDF5 emission and after group collapse. Keeps
    per-element scalar checks [@zero_alloc] using index loops and [float#]. *)

open Atome_units
open Types
open Atome_error.Validate
module F = Stdlib_upstream_compatible.Float_u
open Checks

(* - internal helpers section - *)

(* Local copies on purpose: a cross-module call boxes the float argument in non-flambda
   builds, which the [@zero_alloc] loops of this file cannot afford. *)
let[@inline always] is_finite_f x = x > Float.neg_infinity && x < Float.infinity
let[@inline always] is_pos_finite_f x = x > 0.0 && x < Float.infinity
let[@inline always] is_nonneg_finite_f x = x >= 0.0 && x < Float.infinity

(* Scalar and string checks *)

(** Rejects empty names, path separators, [..], and NUL bytes before HDF5 path use. *)
let[@zero_alloc] is_safe_region_id r =
  String.length r > 0
  && r <> "."
  && (not (String.contains r '/'))
  && (not (String.contains r '\\'))
  && (not (String.contains r '\000'))
  && not (contains_substring ~haystack:r ~needle:"..")
;;

(** Checks ENDF-friendly ZAI encoding (normal [Z*10000 + A*10 + m] or LFP [99xxxxx]). *)
let[@zero_alloc] is_valid_zai tz =
  if tz >= 9_900_000 && tz <= 9_909_999
  then true
  else if tz >= 0
  then (
    let z = tz / 10_000 in
    let rem = tz mod 10_000 in
    let a = rem / 10 in
    let isomer = rem mod 10 in
    z <= 118 && a <= 300 && isomer <= 9)
  else false
;;

(** Returns [true] iff [arr] is non-empty, finite, > 0, and strictly ascending. *)
let[@zero_alloc] is_strictly_ascending_pos arr =
  let n = Array.length arr in
  let mutable ok = n > 0 in
  for i = 0 to n - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Loop bounds [0 <= i < n = Array.length arr] and explicit guard [i + 1 < n]
       before reading [i + 1]. *)
    let v = Array.unsafe_get arr i in
    if not (is_pos_finite_f v) then ok <- false;
    if i + 1 < n && not (v < Array.unsafe_get arr (i + 1)) then ok <- false
    (* ------------------------------- UNSAFE ------------------------------- *)
  done;
  ok
;;

let[@zero_alloc] is_strictly_ascending_pos_qty (arr : 'a Units.qty array) =
  let n = Array.length arr in
  let mutable ok = n > 0 in
  for i = 0 to n - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Loop bounds [0 <= i < n = Array.length arr] and explicit guard [i + 1 < n]
       before reading [i + 1]. *)
    let v = Units.to_float (Array.unsafe_get arr i) in
    if not (is_pos_finite_f v) then ok <- false;
    if i + 1 < n && not (v < Units.to_float (Array.unsafe_get arr (i + 1)))
    then ok <- false
    (* ------------------------------- UNSAFE ------------------------------- *)
  done;
  ok
;;

let[@zero_alloc] is_strictly_monotonic_pos_qty (arr : 'a Units.qty array) =
  let n = Array.length arr in
  if n < 2
  then false
  else (
    let mutable ok = true in
    let mutable asc = true in
    let mutable desc = true in
    for i = 0 to n - 1 do
      (* ------------------------------ UNSAFE ------------------------------ *)
      (* SAFETY: Loop bounds [0 <= i < n = Array.length arr] and explicit guard
         [i + 1 < n] before reading [i + 1]. *)
      let v = Units.to_float (Array.unsafe_get arr i) in
      if not (is_pos_finite_f v) then ok <- false;
      if i + 1 < n
      then (
        let v_next = Units.to_float (Array.unsafe_get arr (i + 1)) in
        if not (v < v_next) then asc <- false;
        if not (v > v_next) then desc <- false)
      (* ------------------------------ UNSAFE ------------------------------ *)
    done;
    ok && (asc || desc))
;;

(* CSR matrix checks and unboxed column sums *)

let[@zero_alloc strict] rec check_csr_rows (indptr : int array) g r =
  if r >= g
  then -1
  else (
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Caller verified [Array.length indptr = g + 1] and [0 <= r < g], so both [r]
       and [r + 1] are in bounds. *)
    let cur = Array.unsafe_get indptr r in
    let next = Array.unsafe_get indptr (r + 1) in
    (* ------------------------------- UNSAFE ------------------------------- *)
    if cur > next then r else check_csr_rows indptr g (r + 1))
;;

let[@zero_alloc strict] check_csr_entries
  (indptr : int array)
  (indices : int array)
  (values : float array)
  g
  : #(Atome_error.Csr_status.t * int)
  =
  let module S = Atome_error.Csr_status in
  let mutable status = S.Ok in
  let mutable bad_idx = 0 in
  let mutable r = 0 in
  while status = S.Ok && r < g do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Caller verified [Array.length indptr = g + 1], monotonic [indptr] with
       [indptr.(0) = 0] and
       [indptr.(g) = nnz = Array.length indices = Array.length values]. *)
    let k_start = Array.unsafe_get indptr r in
    let k_end = Array.unsafe_get indptr (r + 1) in
    let mutable prev_c = -1 in
    let mutable k = k_start in
    while status = S.Ok && k < k_end do
      let c = Array.unsafe_get indices k in
      if c < 0 || c >= g
      then (
        status <- S.Column_index_out_of_bounds;
        bad_idx <- k)
      else if c <= prev_c
      then (
        status <- S.Unsorted_column_index;
        bad_idx <- k)
      else (
        let v = Array.unsafe_get values k in
        if not (Float.equal (v -. v) 0.0)
        then (
          status <- S.Non_finite_value;
          bad_idx <- k)
        else (
          prev_c <- c;
          k <- k + 1))
    done;
    (* ------------------------------- UNSAFE ------------------------------- *)
    r <- r + 1
  done;
  #(status, bad_idx)
;;

let[@cold] decode_csr_reason g (m : csr_matrix) (status : Atome_error.Csr_status.t) arg
  : csr_reason
  =
  match status with
  | Atome_error.Csr_status.Dimension_mismatch ->
    Dimension_mismatch { rows = m.n_rows; cols = m.n_cols; expected = arg }
  | Indptr_length_mismatch ->
    Indptr_length_mismatch { got = Array.length m.indptr; expected = arg }
  | Indptr_nonzero_start -> Indptr_nonzero_start m.indptr.(0)
  | Indptr_nnz_mismatch ->
    Indptr_nnz_mismatch { indptr_end = m.indptr.(g); nnz = Array.length m.indices }
  | Values_length_mismatch ->
    Values_length_mismatch
      { values_len = Array.length m.values; indices_len = Array.length m.indices }
  | Indptr_not_monotonic -> Indptr_not_monotonic arg
  | Column_index_out_of_bounds -> Column_index_out_of_bounds arg
  | Unsorted_column_index -> Unsorted_column_index arg
  | Non_finite_value -> Non_finite_value arg
  | Ok -> invalid_arg "decode_csr_reason: unexpected Ok status"
;;

let[@cold] err_scatter_csr ~zai ~legendre g m status arg =
  Error
    (Csr_error
       { context = Scatter_csr { zai; legendre }
       ; reason = decode_csr_reason g m status arg
       })
;;

let[@cold] err_chi_csr ~zai g m status arg =
  Error
    (Csr_error { context = Chi_matrix_csr zai; reason = decode_csr_reason g m status arg })
;;

(** Single-pass O(nnz) computation of off-diagonal column sums and diagonal entries of
    [m], matching [off_diag_column_sum_u] and [diag_entry_u] accumulation order
    bit-for-bit. Checked [@zero_alloc] by the OxCaml compiler. *)
let[@zero_alloc] csr_column_sums_and_diags_into
  (m : csr_matrix)
  ~(off_diag : float array)
  ~(diag : float array)
  =
  let g = m.n_rows in
  let indptr = m.indptr in
  let indices = m.indices in
  let values = m.values in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller already validated [m] via [validate_csr_u g m] (so
     [Array.length indptr = g + 1], [0 <= indptr.(dst) <= indptr.(dst + 1) <= nnz],
     [0 <= src < g], [Array.length values = nnz]) and sized [off_diag] and [diag] to
     length [g]. *)
  for i = 0 to g - 1 do
    Array.unsafe_set off_diag i 0.0;
    Array.unsafe_set diag i 0.0
  done;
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

(* --------------------------------- UNSAFE --------------------------------- *)

(* Covariance matrix checks *)

let[@zero_alloc] max_llt_err_u (l : float array) (c : float array) n : float# =
  let mutable e = F.of_float 0.0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller verified [Array.length l = Array.length c = n * n]; loop bounds keep
     [0 <= k <= j <= i < n]. *)
  for i = 0 to n - 1 do
    let ri = i * n in
    for j = 0 to i do
      let rj = j * n in
      let mutable s = F.of_float 0.0 in
      for k = 0 to j do
        s
        <- F.add
             s
             (F.mul
                (F.of_float (Array.unsafe_get l (ri + k)))
                (F.of_float (Array.unsafe_get l (rj + k))))
      done;
      let d = F.abs (F.sub s (F.of_float (Array.unsafe_get c (ri + j)))) in
      e <- F.max e d
    done
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  e
;;

(** Schema 2.0.0 covariances: one per bundle nuclide at most, sorted ascending ZAI, [G]
    groups, distinct positive u32 reaction codes, [N * N] finite matrices ([N = R * G]),
    [rel_cov] symmetric within [1e-12] of its largest entry with a non-negative diagonal,
    [factor] lower-triangular with non-negative diagonal and [L L^T = rel_cov], and a
    finite non-negative [clip_frobenius_rel]. *)
let validate_covariances (b : bundle) g =
  let nuclide_zais = Hashtbl.create (max 4 (Array.length b.nuclides)) in
  Array.iter
    (fun (nuc : nuclide_data) ->
      Hashtbl.replace nuclide_zais (Nuclide_id.to_int nuc.zai) ())
    b.nuclides;
  let seen = Hashtbl.create (max 4 (Array.length b.covariances)) in
  let check ~prev_zai (c : nuclide_covariance) =
    let zai = Nuclide_id.to_int c.zai in
    let r = Array.length c.reactions in
    let n = r * c.n_groups in
    let has_dup_rx =
      let mutable dup = false in
      for i = 0 to r - 1 do
        for j = i + 1 to r - 1 do
          if c.reactions.(i) = c.reactions.(j) then dup <- true
        done
      done;
      dup
    in
    if Hashtbl.mem seen zai
    then Error (Cov_duplicate_zai zai)
    else if match prev_zai with
            | Some p when zai <= p -> true
            | _ -> false
    then Error (Cov_zais_not_ascending { prev = Option.get prev_zai; cur = zai })
    else if not (Hashtbl.mem nuclide_zais zai)
    then Error (Cov_unknown_zai zai)
    else if c.n_groups <> g
    then Error (Cov_n_groups_mismatch { zai; got = c.n_groups; expected = g })
    else if r = 0
    then Error (Cov_empty_reactions zai)
    else if Array.exists (fun mt -> mt <= 0 || mt > 0xffff_ffff) c.reactions
    then Error (Cov_invalid_reaction_code zai)
    else if has_dup_rx
    then Error (Cov_duplicate_reaction_code zai)
    else if Array.length c.rel_cov <> n * n || Array.length c.factor <> n * n
    then Error (Cov_matrix_shape_mismatch { zai; n })
    else if not (is_nonneg_finite_f c.clip_frobenius_rel)
    then Error (Cov_invalid_clip_frobenius zai)
    else if not (all_finite c.rel_cov && all_finite c.factor)
    then Error (Cov_non_finite_entry zai)
    else (
      let scale = max_abs_f64 c.rel_cov in
      let tol = 1e-12 *. scale in
      let mutable max_diag = 0.0 in
      let mutable err = None in
      let mutable i = 0 in
      while Option.is_none err && i < n do
        let ri = i * n in
        let d_i = c.rel_cov.(ri + i) in
        if d_i < 0.0
        then err <- Some (Cov_negative_variance { zai; index = i })
        else if c.factor.(ri + i) < 0.0
        then err <- Some (Cov_factor_negative_diagonal { zai; index = i })
        else (
          if d_i > max_diag then max_diag <- d_i;
          let mutable j = i + 1 in
          while Option.is_none err && j < n do
            if Float.abs (c.rel_cov.(ri + j) -. c.rel_cov.((j * n) + i)) > tol
            then err <- Some (Cov_not_symmetric { zai; row = i; col = j })
            else if c.factor.(ri + j) <> 0.0
            then err <- Some (Cov_factor_not_lower_triangular { zai; row = i; col = j });
            j <- j + 1
          done);
        i <- i + 1
      done;
      match err with
      | Some e -> Error e
      | None ->
        let llt_err = max_llt_err_u c.factor c.rel_cov n in
        let llt_tol = (1e-9 *. max_diag) +. 1e-12 in
        if not (F.to_float llt_err <= llt_tol)
        then
          Error
            (Cov_factor_llt_mismatch
               { zai; max_err = llt_err; max_diag = F.of_float max_diag })
        else (
          Hashtbl.add seen zai ();
          Ok (Some zai)))
  in
  let rec loop prev_zai idx =
    if idx >= Array.length b.covariances
    then Ok ()
    else (
      match check ~prev_zai b.covariances.(idx) with
      | Error _ as e -> e
      | Ok next_zai -> loop next_zai (idx + 1))
  in
  loop None 0
;;

(* - functions section - *)

(** Layer 1 zero-alloc CSR invariant check returning an immediate status and bad
    index/size. *)
let[@zero_alloc strict] validate_csr_u g (m : csr_matrix)
  : #(Atome_error.Csr_status.t * int)
  =
  let module S = Atome_error.Csr_status in
  let indptr = m.indptr in
  let indices = m.indices in
  let values = m.values in
  let nnz = Array.length indices in
  if m.n_rows <> g || m.n_cols <> g
  then #(S.Dimension_mismatch, g)
  else if Array.length indptr <> g + 1
  then #(S.Indptr_length_mismatch, g + 1)
  else (
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Branch guard above guarantees [Array.length indptr = g + 1] with [g >= 0],
       so indices [0] and [g] are valid. *)
    let indptr_0 = Array.unsafe_get indptr 0 in
    let indptr_g = Array.unsafe_get indptr g in
    (* ------------------------------- UNSAFE ------------------------------- *)
    if indptr_0 <> 0
    then #(S.Indptr_nonzero_start, 0)
    else if indptr_g <> nnz
    then #(S.Indptr_nnz_mismatch, 0)
    else if Array.length values <> nnz
    then #(S.Values_length_mismatch, 0)
    else (
      let bad_row = check_csr_rows indptr g 0 in
      if bad_row >= 0
      then #(S.Indptr_not_monotonic, bad_row)
      else check_csr_entries indptr indices values g))
;;

(** Validates all bundle invariants before writing to HDF5: descending positive energy
    grid, fission spectrum normalization, non-negativity of XS/f-factors, decay branching
    normalization, NJOY GROUPR l=0 scattering closure, and optional schema 2.0
    covariances. *)
let validate_bundle (b : bundle) =
  let eb = b.meta.energy_bounds_ev in
  let g = Array.length eb - 1 in
  if g <= 0
  then Error Empty_energy_bounds
  else if not
            (let mutable ok = true in
             for i = 0 to g - 1 do
               if not (Units.to_float eb.(i) > Units.to_float eb.(i + 1)) then ok <- false
             done;
             Units.to_float eb.(g) > 0.0 && is_finite_f (Units.to_float eb.(0)) && ok)
  then Error Energy_bounds_not_descending
  else (
    let n_reg = Array.length b.meta.region_ids in
    let n_rx = Array.length b.meta.rx_names in
    let n_rx_ss = Array.length b.meta.rx_ss_names in
    let n_t = Array.length b.meta.temperature_grid_k in
    let n_s0 = Array.length b.meta.sigma0_grid_b in
    let i_del = Array.length b.meta.delayed_lambda_s_inv in
    if b.meta.legendre_order_max < 0
    then Error (Negative_legendre_order b.meta.legendre_order_max)
    else if n_reg = 0
    then Error Empty_region_ids
    else if Array.exists (fun r -> not (is_safe_region_id r)) b.meta.region_ids
    then Error Unsafe_region_id
    else if let seen_regs = Hashtbl.create n_reg in
            let mutable dup = false in
            for i = 0 to n_reg - 1 do
              let r = b.meta.region_ids.(i) in
              if Hashtbl.mem seen_regs r then dup <- true else Hashtbl.add seen_regs r ()
            done;
            dup
    then Error Duplicate_region_id
    else (
      let first_dup (arr : string array) =
        let seen = Hashtbl.create (max 4 (Array.length arr)) in
        let mutable dup = None in
        for i = 0 to Array.length arr - 1 do
          if Option.is_none dup
          then (
            let s = arr.(i) in
            if Hashtbl.mem seen s then dup <- Some s else Hashtbl.add seen s ())
        done;
        dup
      in
      match first_dup b.meta.rx_names, first_dup b.meta.rx_ss_names with
      | Some dup, _ -> Error (Duplicate_rx_name dup)
      | _, Some dup -> Error (Duplicate_rx_ss_name dup)
      | None, None ->
        if Array.length b.inv_velocity_s_per_cm <> n_reg * g
        then Error Inv_velocity_shape_mismatch
        else if not (all_pos_finite b.inv_velocity_s_per_cm)
        then Error Inv_velocity_non_positive
        else if n_t < 2 || n_s0 < 2
        then Error Insufficient_grid_entries
        else if not (is_strictly_ascending_pos_qty b.meta.temperature_grid_k)
        then Error Non_ascending_temperature_grid
        else if not (is_strictly_monotonic_pos_qty b.meta.sigma0_grid_b)
        then Error Non_monotonic_sigma0_grid
        else if Array.exists
                  (fun q -> not (is_pos_finite_f (Units.to_float q)))
                  b.meta.delayed_lambda_s_inv
        then Error Delayed_lambda_non_positive
        else if (not (is_pos_finite_f b.escape_xs.bell_factor))
                || Array.length b.escape_xs.mean_chord_cm <> n_reg
                || (not (all_pos_finite b.escape_xs.mean_chord_cm))
                || Array.length b.escape_xs.dancoff <> n_reg * g
                || (not (all_in_range b.escape_xs.dancoff ~lo:0.0 ~hi:1.0))
                || Array.length b.escape_xs.sigma_e_cm_inv <> n_reg * g
                || not (all_nonneg_finite b.escape_xs.sigma_e_cm_inv)
        then Error Invalid_escape_xs
        else if Array.length b.decay_heat.alpha_h = 0
                || Array.length b.decay_heat.alpha_h
                   <> Array.length b.decay_heat.lambda_h_s_inv
                || (not (all_nonneg_finite b.decay_heat.alpha_h))
                || (not (all_pos_finite b.decay_heat.lambda_h_s_inv))
                || Float.abs (Array.fold_left ( +. ) 0.0 b.decay_heat.alpha_h -. 1.0)
                   > 1e-5
        then Error Invalid_decay_heat_metadata
        else if Array.length b.nuclides = 0
        then Error Empty_nuclides
        else (
          match
            ( find_index_null b.meta.rx_names "total"
            , find_index_null b.meta.rx_names "absorption"
            , find_index_null b.meta.rx_names "fission"
            , find_index_null b.meta.rx_names "n2n" )
          with
          | This idx_t, This idx_a, This idx_f, This idx_n2n ->
            let idx_nu_f = find_index_null b.meta.rx_names "nu_fission" in
            let idx_n3n = find_index_null b.meta.rx_names "n3n" in
            let check_nuclide (nuc : nuclide_data) =
              let zai = Nuclide_id.to_int nuc.zai in
              if not (is_pos_finite_f nuc.atomic_mass_amu)
              then Error (Invalid_atomic_mass zai)
              else if let dlam = Units.to_float nuc.decay_lambda_s_inv in
                      let sflam = Units.to_float nuc.lambda_sf_s_inv in
                      let kp = Units.to_float nuc.kappa_prompt_ev in
                      let kd = Units.to_float nuc.kappa_decay_ev in
                      let kc = Units.to_float nuc.kappa_capture_ev in
                      not
                        (is_nonneg_finite_f dlam
                         && is_nonneg_finite_f sflam
                         && is_nonneg_finite_f kp
                         && is_nonneg_finite_f kd
                         && is_nonneg_finite_f kc)
              then Error (Invalid_nuclide_scalar_metadata zai)
              else if Array.length nuc.sigma_inf <> n_rx * g
              then Error (Sigma_inf_shape_mismatch zai)
              else if not (all_nonneg_finite nuc.sigma_inf)
              then Error (Negative_sigma_inf zai)
              else if Array.length nuc.f_factors <> n_rx_ss * n_t * n_s0 * g
              then Error (F_factors_shape_mismatch zai)
              else if not (all_pos_finite nuc.f_factors)
              then Error (Non_positive_f_factors zai)
              else if Array.length nuc.chi_prompt <> g
              then
                Error
                  (Chi_prompt_length_mismatch
                     { zai; got = Array.length nuc.chi_prompt; expected = g })
              else if not (all_nonneg_finite nuc.chi_prompt)
              then Error (Negative_chi_prompt zai)
              else if Array.length nuc.chi_delayed <> i_del * g
              then
                Error
                  (Chi_delayed_length_mismatch
                     { zai; got = Array.length nuc.chi_delayed; expected = i_del * g })
              else if not (all_nonneg_finite nuc.chi_delayed)
              then Error (Negative_chi_delayed zai)
              else if Array.length nuc.nu_prompt <> g
              then
                Error
                  (Nu_prompt_length_mismatch
                     { zai; got = Array.length nuc.nu_prompt; expected = g })
              else if not (all_in_range nuc.nu_prompt ~lo:0.0 ~hi:20.0)
              then Error (Invalid_nu_prompt zai)
              else if Array.length nuc.nu_delayed <> i_del * g
              then
                Error
                  (Nu_delayed_length_mismatch
                     { zai; got = Array.length nuc.nu_delayed; expected = i_del * g })
              else if not (all_nonneg_finite nuc.nu_delayed)
              then Error (Negative_nu_delayed zai)
              else (
                let rec bad_nu_group grp =
                  if grp >= g
                  then None
                  else (
                    let nu_p = nuc.nu_prompt.(grp) in
                    let mutable nu_d_sum = 0.0 in
                    for d = 0 to i_del - 1 do
                      nu_d_sum <- nu_d_sum +. nuc.nu_delayed.((d * g) + grp)
                    done;
                    if nu_d_sum > 1.0
                    then
                      Some
                        (Unphysical_nu_delayed_sum
                           { zai; group = grp; sum = F.of_float nu_d_sum })
                    else (
                      match idx_nu_f with
                      | This idx_nf ->
                        let sig_f = nuc.sigma_inf.((idx_f * g) + grp) in
                        let nu_sig_f = nuc.sigma_inf.((idx_nf * g) + grp) in
                        let expected = (nu_p +. nu_d_sum) *. sig_f in
                        let tol = (1e-2 *. Float.max nu_sig_f expected) +. 1e-9 in
                        if Float.abs (nu_sig_f -. expected) > tol
                        then
                          Some
                            (Nu_fission_mismatch
                               { zai
                               ; group = grp
                               ; nu_sig_f = F.of_float nu_sig_f
                               ; expected = F.of_float expected
                               })
                        else bad_nu_group (grp + 1)
                      | Null -> bad_nu_group (grp + 1)))
                in
                match bad_nu_group 0 with
                | Some e -> Error e
                | None ->
                  if Array.length nuc.scatter_l <> b.meta.legendre_order_max + 1
                  then Error (Scatter_l_length_mismatch zai)
                  else (
                    let rec check_l l =
                      if l >= Array.length nuc.scatter_l
                      then Ok ()
                      else (
                        let m = nuc.scatter_l.(l) in
                        let #(status, arg) = validate_csr_u g m in
                        match status with
                        | Atome_error.Csr_status.Ok -> check_l (l + 1)
                        | _ -> err_scatter_csr ~zai ~legendre:l g m status arg)
                    in
                    match check_l 0 with
                    | Error _ as e -> e
                    | Ok () ->
                      let is_fissile =
                        Array.exists (fun v -> v > 0.0) nuc.nu_prompt
                        ||
                        let mutable found = false in
                        for grp = 0 to g - 1 do
                          if nuc.sigma_inf.((idx_f * g) + grp) > 0.0 then found <- true
                        done;
                        found
                      in
                      let spectra_ok =
                        if not is_fissile
                        then Ok ()
                        else (
                          let sum_p = Array.fold_left ( +. ) 0.0 nuc.chi_prompt in
                          if Float.abs (sum_p -. 1.0) > 1e-10
                          then
                            Error
                              (Chi_prompt_not_normalized { zai; sum = F.of_float sum_p })
                          else (
                            let rec check_del d =
                              if d >= i_del
                              then Ok ()
                              else (
                                let mutable sum_d = 0.0 in
                                for grp = 0 to g - 1 do
                                  sum_d <- sum_d +. nuc.chi_delayed.((d * g) + grp)
                                done;
                                if Float.abs (sum_d -. 1.0) > 1e-10
                                then
                                  Error (Chi_delayed_not_normalized { zai; family = d })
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
                         then Error (Decay_branching_length_mismatch zai)
                         else if Array.exists (fun m -> m < 0 || m > 7) db.mode_id
                         then Error (Decay_mode_out_of_range zai)
                         else if Array.exists
                                   (fun tz -> not (is_valid_zai tz))
                                   db.target_zais
                         then Error (Invalid_decay_target_zai zai)
                         else if not (all_in_range db.branching_ratios ~lo:0.0 ~hi:1.0)
                         then Error (Decay_branching_ratio_out_of_range zai)
                         else (
                           let decay_ok =
                             if Units.to_float nuc.decay_lambda_s_inv > 0.0 && kd > 0
                             then (
                               let s = Array.fold_left ( +. ) 0.0 db.branching_ratios in
                               if Float.abs (s -. 1.0) > 1e-10
                               then
                                 Error
                                   (Decay_branching_not_normalized
                                      { zai; sum = F.of_float s })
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
                             then Error (Transmutation_branching_shape_mismatch zai)
                             else if Array.exists (fun r -> r < 0 || r > 255) tb.rx_id
                             then Error (Transmutation_rx_id_out_of_range zai)
                             else if Array.exists
                                       (fun tz -> not (is_valid_zai tz))
                                       tb.target_zais
                             then Error (Invalid_transmutation_target_zai zai)
                             else if not (all_in_range tb.isomeric_ratios ~lo:0.0 ~hi:1.0)
                             then Error (Isomeric_ratios_out_of_range zai)
                             else (
                               let fy = nuc.fission_yields in
                               let ne = Array.length fy.incident_energies_ev in
                               let ky = Array.length fy.product_zais in
                               let ksf = Array.length fy.sf_product_zais in
                               let product_zais_sorted =
                                 let mutable ok = true in
                                 for i = 0 to ky - 2 do
                                   if fy.product_zais.(i) >= fy.product_zais.(i + 1)
                                   then ok <- false
                                 done;
                                 ok
                               in
                               if ne = 0 <> (ky = 0)
                                  || Array.length fy.indep_yields <> ne * ky
                                  || Array.length fy.cum_yields <> ne * ky
                                  || Array.length fy.sf_yields <> ksf
                               then Error (Fission_yields_shape_mismatch zai)
                               else if (not (all_nonneg_finite fy.incident_energies_ev))
                                       || (ne >= 2
                                           && not
                                                (is_strictly_ascending_pos
                                                   fy.incident_energies_ev))
                               then Error (Invalid_fission_yield_energies zai)
                               else if Array.exists
                                         (fun pz -> not (is_valid_zai pz))
                                         fy.product_zais
                               then Error (Invalid_fission_product_zai zai)
                               else if not product_zais_sorted
                               then Error (Unsorted_fission_product_zais zai)
                               else if Array.exists
                                         (fun pz -> not (is_valid_zai pz))
                                         fy.sf_product_zais
                               then Error (Invalid_sf_product_zai zai)
                               else if (not (all_nonneg_finite fy.indep_yields))
                                       || (not (all_nonneg_finite fy.cum_yields))
                                       || not (all_nonneg_finite fy.sf_yields)
                               then Error (Negative_or_non_finite_fission_yield zai)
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
                                     let sig_n2n =
                                       nuc.sigma_inf.((idx_n2n * g) + src_g)
                                     in
                                     let sig_n3n =
                                       match idx_n3n with
                                       | This idx -> nuc.sigma_inf.((idx * g) + src_g)
                                       | Null -> 0.0
                                     in
                                     let off_diag = off_diag_arr.(src_g) in
                                     let actual = diag_arr.(src_g) in
                                     let expected =
                                       sig_t
                                       -. sig_a
                                       +. sig_n2n
                                       +. (2.0 *. sig_n3n)
                                       -. off_diag
                                     in
                                     let tol = 1e-9 *. Float.max 1.0 (Float.abs sig_t) in
                                     if expected < -1e-11
                                     then
                                       Error
                                         (Gendf_closure_negative_diagonal
                                            { zai
                                            ; group = src_g
                                            ; implied = F.of_float expected
                                            })
                                     else if Float.abs (actual -. expected) > tol
                                     then
                                       Error
                                         (Gendf_closure_mismatch
                                            { zai
                                            ; group = src_g
                                            ; actual = F.of_float actual
                                            ; expected = F.of_float expected
                                            })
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
                then Error (Duplicate_nuclide_zai zai)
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
                then Error (Duplicate_sph_region reg)
                else if find_index_null b.meta.region_ids reg = Null
                then Error (Unknown_sph_region reg)
                else if Array.length mu <> g
                then
                  Error
                    (Sph_length_mismatch
                       { region = reg; got = Array.length mu; expected = g })
                else if not (all_pos_finite mu)
                then Error (Sph_factor_non_positive reg)
                else (
                  Hashtbl.add seen_sph_regs reg ();
                  check_sph (idx + 1)))
            in
            let seen_pin_regs =
              Hashtbl.create (max 4 (Array.length b.pin_form_factors))
            in
            let rec check_pin_recon idx =
              if idx >= Array.length b.pin_form_factors
              then Ok ()
              else (
                let reg, ff = b.pin_form_factors.(idx) in
                let n_pin = Array.length ff in
                if Hashtbl.mem seen_pin_regs reg
                then Error (Duplicate_pin_recon_region reg)
                else if find_index_null b.meta.region_ids reg = Null
                then Error (Unknown_pin_recon_region reg)
                else if n_pin = 0
                then Error (Pin_recon_empty reg)
                else if not (all_pos_finite ff)
                then Error (Pin_recon_factor_non_positive reg)
                else (
                  let sum_ff = Array.fold_left ( +. ) 0.0 ff in
                  let mean_ff = sum_ff /. float_of_int n_pin in
                  if Float.abs (mean_ff -. 1.0) > 1e-9
                  then
                    Error
                      (Pin_recon_mean_not_unit { region = reg; mean = F.of_float mean_ff })
                  else (
                    Hashtbl.add seen_pin_regs reg ();
                    check_pin_recon (idx + 1))))
            in
            let check_chi_mat (nuc : nuclide_data) =
              let zai = Nuclide_id.to_int nuc.zai in
              match nuc.chi_matrix with
              | None -> Ok ()
              | Some cm ->
                let #(status, arg) = validate_csr_u g cm in
                (match status with
                 | Atome_error.Csr_status.Ok ->
                   let nnz = Array.length cm.values in
                   let col_sum = Array.make g 0.0 in
                   let mutable neg_idx = -1 in
                   let mutable k = 0 in
                   while neg_idx < 0 && k < nnz do
                     let v = cm.values.(k) in
                     if v < 0.0
                     then neg_idx <- k
                     else (
                       let col = cm.indices.(k) in
                       col_sum.(col) <- col_sum.(col) +. v;
                       k <- k + 1)
                   done;
                   if neg_idx >= 0
                   then Error (Chi_matrix_negative_entry { zai; index = neg_idx })
                   else (
                     let mutable bad_col = -1 in
                     let mutable c = 0 in
                     while bad_col < 0 && c < g do
                       let s = col_sum.(c) in
                       if s > 0.0 && Float.abs (s -. 1.0) > 1e-6
                       then bad_col <- c
                       else c <- c + 1
                     done;
                     if bad_col >= 0
                     then
                       Error
                         (Chi_matrix_column_not_normalized
                            { zai; col = bad_col; sum = F.of_float col_sum.(bad_col) })
                     else Ok ())
                 | _ -> err_chi_csr ~zai g cm status arg)
            in
            let check_reg_nucs () =
              let seen_reg = Hashtbl.create (max 4 (Array.length b.region_nuclides)) in
              let expected_zais =
                Array.map (fun (n : nuclide_data) -> n.zai) b.nuclides
              in
              let rec check_reg i =
                if i >= Array.length b.region_nuclides
                then Ok ()
                else (
                  let reg_id, reg_nucs = b.region_nuclides.(i) in
                  if Hashtbl.mem seen_reg reg_id
                  then Error (Duplicate_region_nuclides reg_id)
                  else if find_index_null b.meta.region_ids reg_id = Null
                  then Error (Unknown_region_nuclides reg_id)
                  else if Array.length reg_nucs <> Array.length expected_zais
                  then
                    Error
                      (Region_nuclides_count_mismatch
                         { region = reg_id
                         ; got = Array.length reg_nucs
                         ; expected = Array.length expected_zais
                         })
                  else (
                    Hashtbl.add seen_reg reg_id ();
                    let rec check_k k =
                      if k >= Array.length reg_nucs
                      then check_reg (i + 1)
                      else if reg_nucs.(k).zai <> expected_zais.(k)
                      then
                        Error
                          (Region_nuclides_zai_mismatch { region = reg_id; index = k })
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
          | _ -> Error Missing_required_rx_names)))
;;
