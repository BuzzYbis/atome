(* SPDX-License-Identifier: MIT *)

(** Insight 4: Arithmetic Tensor Geometry (ATG) 4D Bondarenko [(rx, T, sigma0, g)] TT-SVD
    compression with exact L2-optimal PAV [sigma0] monotonicity projection and hard
    [0.85x] anti-bloat gating. *)

open Atome_units

(* - constants section - *)

let anti_bloat_ratio_cap = 0.85
let jacobi_max_sweeps = 60
let jacobi_rel_tol = 1.0e-13

(* - types section - *)

type bondarenko_atg_report =
  { zai : int
  ; rel_eps : float
  ; dims : int array
  ; best_perm : int array
  ; ranks : int array
  ; dense_params : int
  ; compressed_params : int
  ; compression_ratio : float
  ; accepted : bool
  ; max_rel_err : float
  ; mono_violations : int
  }

type bondarenko_atg_compressed =
  | Tt of
      { cores : float array * float array * float array * float array
      ; ranks : int array
      ; perm : int array
      ; dims : int array
      ; report : bondarenko_atg_report
      }
  | Dense_fallback of
      { data : float array
      ; report : bondarenko_atg_report
      }

type bundle_atg_report =
  { library_id : string
  ; bondarenko : bondarenko_atg_report list
  }

(* - internal helpers section - *)

let l2_norm v =
  let mutable s = 0.0 in
  for i = 0 to Array.length v - 1 do
    let x = v.(i) in
    s <- s +. (x *. x)
  done;
  Float.sqrt s
;;

let jacobi_sym_eigen a_in n =
  let a = Array.copy a_in in
  let v = Array.make (n * n) 0.0 in
  for i = 0 to n - 1 do
    v.((i * n) + i) <- 1.0
  done;
  let mutable scale = 1.0e-30 in
  for i = 0 to Array.length a - 1 do
    let av = Float.abs a.(i) in
    if av > scale then scale <- av
  done;
  let tol = jacobi_rel_tol *. scale in
  let mutable sweep = 0 in
  let mutable converged = false in
  while sweep < jacobi_max_sweeps && not converged do
    sweep <- sweep + 1;
    let mutable max_off = 0.0 in
    for p = 0 to n - 1 do
      for q = p + 1 to n - 1 do
        let av = Float.abs a.((p * n) + q) in
        if av > max_off then max_off <- av
      done
    done;
    if max_off <= tol
    then converged <- true
    else
      for p = 0 to n - 1 do
        for q = p + 1 to n - 1 do
          let apq = a.((p * n) + q) in
          if Float.abs apq > tol
          then (
            let app = a.((p * n) + p) in
            let aqq = a.((q * n) + q) in
            let tau = (aqq -. app) /. (2.0 *. apq) in
            let t =
              if tau >= 0.0
              then 1.0 /. (tau +. Float.hypot tau 1.0)
              else -1.0 /. (-.tau +. Float.hypot tau 1.0)
            in
            let c = 1.0 /. Float.hypot t 1.0 in
            let s = t *. c in
            a.((p * n) + p) <- app -. (t *. apq);
            a.((q * n) + q) <- aqq +. (t *. apq);
            a.((p * n) + q) <- 0.0;
            a.((q * n) + p) <- 0.0;
            for r = 0 to n - 1 do
              if r <> p && r <> q
              then (
                let arp = a.((r * n) + p) in
                let arq = a.((r * n) + q) in
                let np = (c *. arp) -. (s *. arq) in
                let nq = (s *. arp) +. (c *. arq) in
                a.((r * n) + p) <- np;
                a.((p * n) + r) <- np;
                a.((r * n) + q) <- nq;
                a.((q * n) + r) <- nq)
            done;
            for r = 0 to n - 1 do
              let vrp = v.((r * n) + p) in
              let vrq = v.((r * n) + q) in
              v.((r * n) + p) <- (c *. vrp) -. (s *. vrq);
              v.((r * n) + q) <- (s *. vrp) +. (c *. vrq)
            done)
        done
      done
  done;
  let pairs = Array.init n (fun i -> a.((i * n) + i), i) in
  Array.sort (fun (x, _) (y, _) -> Float.compare y x) pairs;
  let evals = Array.init n (fun i -> Float.max 0.0 (fst pairs.(i))) in
  let evecs = Array.make (n * n) 0.0 in
  for col_new = 0 to n - 1 do
    let col_old = snd pairs.(col_new) in
    for row = 0 to n - 1 do
      evecs.((row * n) + col_new) <- v.((row * n) + col_old)
    done
  done;
  evals, evecs
;;

let svd_thin a ~m ~n =
  let k = Int.min m n in
  if m <= n
  then (
    let gram = Array.make (m * m) 0.0 in
    for i = 0 to m - 1 do
      for j = i to m - 1 do
        let mutable sum = 0.0 in
        for c = 0 to n - 1 do
          sum <- sum +. (a.((i * n) + c) *. a.((j * n) + c))
        done;
        gram.((i * m) + j) <- sum;
        gram.((j * m) + i) <- sum
      done
    done;
    let evals, u = jacobi_sym_eigen gram m in
    let s = Array.init k (fun r -> Float.sqrt evals.(r)) in
    let s_floor = 1.0e-15 *. Float.max s.(0) 1.0e-30 in
    let vt = Array.make (k * n) 0.0 in
    for r = 0 to k - 1 do
      if s.(r) > s_floor
      then (
        let inv_s = 1.0 /. s.(r) in
        for c = 0 to n - 1 do
          let mutable sum = 0.0 in
          for i = 0 to m - 1 do
            sum <- sum +. (u.((i * m) + r) *. a.((i * n) + c))
          done;
          vt.((r * n) + c) <- sum *. inv_s
        done)
    done;
    u, s, vt, k)
  else (
    let gram = Array.make (n * n) 0.0 in
    for i = 0 to n - 1 do
      for j = i to n - 1 do
        let mutable sum = 0.0 in
        for r = 0 to m - 1 do
          sum <- sum +. (a.((r * n) + i) *. a.((r * n) + j))
        done;
        gram.((i * n) + j) <- sum;
        gram.((j * n) + i) <- sum
      done
    done;
    let evals, v = jacobi_sym_eigen gram n in
    let s = Array.init k (fun r -> Float.sqrt evals.(r)) in
    let s_floor = 1.0e-15 *. Float.max s.(0) 1.0e-30 in
    let vt = Array.make (k * n) 0.0 in
    let u = Array.make (m * k) 0.0 in
    for r = 0 to k - 1 do
      for c = 0 to n - 1 do
        vt.((r * n) + c) <- v.((c * n) + r)
      done;
      if s.(r) > s_floor
      then (
        let inv_s = 1.0 /. s.(r) in
        for i = 0 to m - 1 do
          let mutable sum = 0.0 in
          for c = 0 to n - 1 do
            sum <- sum +. (a.((i * n) + c) *. v.((c * n) + r))
          done;
          u.((i * k) + r) <- sum *. inv_s
        done)
    done;
    u, s, vt, k)
;;

let eps_rank sigmas rel_eps =
  let len = Array.length sigmas in
  if len = 0
  then 1
  else (
    let mutable total_sq = 0.0 in
    for i = 0 to len - 1 do
      total_sq <- total_sq +. (sigmas.(i) *. sigmas.(i))
    done;
    let thr_sq = rel_eps *. rel_eps *. total_sq in
    let mutable tail_sq = 0.0 in
    let mutable drop_c = 0 in
    let mutable i = len - 1 in
    let mutable stop = false in
    while i >= 0 && not stop do
      let next = tail_sq +. (sigmas.(i) *. sigmas.(i)) in
      if next <= thr_sq
      then (
        tail_sq <- next;
        drop_c <- drop_c + 1;
        i <- i - 1)
      else stop <- true
    done;
    Int.max 1 (len - drop_c))
;;

let delta_rank sigmas abs_delta =
  let len = Array.length sigmas in
  if len = 0
  then 1
  else (
    let thr_sq = abs_delta *. abs_delta in
    let mutable tail_sq = 0.0 in
    let mutable drop_c = 0 in
    let mutable i = len - 1 in
    let mutable stop = false in
    while i >= 0 && not stop do
      let next = tail_sq +. (sigmas.(i) *. sigmas.(i)) in
      if next <= thr_sq
      then (
        tail_sq <- next;
        drop_c <- drop_c + 1;
        i <- i - 1)
      else stop <- true
    done;
    Int.max 1 (len - drop_c))
;;

let idx4 dims i0 i1 i2 i3 = (((((i0 * dims.(1)) + i1) * dims.(2)) + i2) * dims.(3)) + i3

let unfold_4d data dims left_modes =
  let is_left m = Array.exists (fun x -> x = m) left_modes in
  let right_modes =
    let lst = ref [] in
    for m = 3 downto 0 do
      if not (is_left m) then lst := m :: !lst
    done;
    Array.of_list !lst
  in
  let rows = Array.fold_left (fun acc m -> acc * dims.(m)) 1 left_modes in
  let cols = Array.fold_left (fun acc m -> acc * dims.(m)) 1 right_modes in
  let mat = Array.make (rows * cols) 0.0 in
  let idx = Array.make 4 0 in
  for i0 = 0 to dims.(0) - 1 do
    idx.(0) <- i0;
    for i1 = 0 to dims.(1) - 1 do
      idx.(1) <- i1;
      for i2 = 0 to dims.(2) - 1 do
        idx.(2) <- i2;
        for i3 = 0 to dims.(3) - 1 do
          idx.(3) <- i3;
          let mutable r = 0 in
          for p = 0 to Array.length left_modes - 1 do
            let m = left_modes.(p) in
            r <- (r * dims.(m)) + idx.(m)
          done;
          let mutable c = 0 in
          for p = 0 to Array.length right_modes - 1 do
            let m = right_modes.(p) in
            c <- (c * dims.(m)) + idx.(m)
          done;
          mat.((r * cols) + c) <- data.(idx4 dims i0 i1 i2 i3)
        done
      done
    done
  done;
  mat, rows, cols
;;

let bipartition_eps_rank_4d data dims left_modes rel_eps =
  let mat, rows, cols = unfold_4d data dims left_modes in
  let _, s, _, _ = svd_thin mat ~m:rows ~n:cols in
  eps_rank s rel_eps
;;

let total_crofton_price_4d data dims rel_eps =
  let masks =
    [| [| 0 |]; [| 1 |]; [| 2 |]; [| 3 |]; [| 0; 1 |]; [| 0; 2 |]; [| 0; 3 |] |]
  in
  let mutable sum = 0.0 in
  for i = 0 to Array.length masks - 1 do
    let r = bipartition_eps_rank_4d data dims masks.(i) rel_eps in
    sum <- sum +. (Float.log (Float.of_int (Int.max 1 r)) /. Float.log 2.0)
  done;
  sum
;;

let mode_mul_4d data dims ~axis mat =
  let dm = dims.(axis) in
  let out = Array.make (Array.length data) 0.0 in
  let idx = Array.make 4 0 in
  let src = Array.make 4 0 in
  for i0 = 0 to dims.(0) - 1 do
    idx.(0) <- i0;
    for i1 = 0 to dims.(1) - 1 do
      idx.(1) <- i1;
      for i2 = 0 to dims.(2) - 1 do
        idx.(2) <- i2;
        for i3 = 0 to dims.(3) - 1 do
          idx.(3) <- i3;
          let row = idx.(axis) in
          src.(0) <- i0;
          src.(1) <- i1;
          src.(2) <- i2;
          src.(3) <- i3;
          let mutable sum = 0.0 in
          for col = 0 to dm - 1 do
            src.(axis) <- col;
            sum
            <- sum
               +. (mat.((row * dm) + col)
                   *. data.(idx4 dims src.(0) src.(1) src.(2) src.(3)))
          done;
          out.(idx4 dims i0 i1 i2 i3) <- sum
        done
      done
    done
  done;
  out
;;

let unique_tt_perms_4d () =
  let out = ref [] in
  for a = 0 to 3 do
    for b = 0 to 3 do
      if b <> a
      then
        for c = 0 to 3 do
          if c <> a && c <> b
          then (
            let d = 6 - a - b - c in
            if a < d then out := [| a; b; c; d |] :: !out)
        done
    done
  done;
  Array.of_list (List.rev !out)
;;

let mask_of_modes modes = Array.fold_left (fun acc m -> acc lor (1 lsl m)) 0 modes

let permute_4d data dims perm =
  let dp = [| dims.(perm.(0)); dims.(perm.(1)); dims.(perm.(2)); dims.(perm.(3)) |] in
  let out = Array.make (Array.length data) 0.0 in
  let idx = Array.make 4 0 in
  for i0 = 0 to dp.(0) - 1 do
    idx.(perm.(0)) <- i0;
    for i1 = 0 to dp.(1) - 1 do
      idx.(perm.(1)) <- i1;
      for i2 = 0 to dp.(2) - 1 do
        idx.(perm.(2)) <- i2;
        for i3 = 0 to dp.(3) - 1 do
          idx.(perm.(3)) <- i3;
          let dst = idx4 dp i0 i1 i2 i3 in
          out.(dst) <- data.(idx4 dims idx.(0) idx.(1) idx.(2) idx.(3))
        done
      done
    done
  done;
  out, dp
;;

let tt_svd_4d data dims perm rel_eps =
  let tp, dp = permute_4d data dims perm in
  let delta = rel_eps *. l2_norm tp /. Float.sqrt 3.0 in
  let m0 = dp.(0) in
  let n0 = dp.(1) * dp.(2) * dp.(3) in
  let u0, s0, vt0, k0 = svd_thin tp ~m:m0 ~n:n0 in
  let r1 = delta_rank s0 delta in
  let c0 = Array.make (m0 * r1) 0.0 in
  for row = 0 to m0 - 1 do
    for col = 0 to r1 - 1 do
      c0.((row * r1) + col) <- u0.((row * k0) + col)
    done
  done;
  let rem1 = Array.make (r1 * n0) 0.0 in
  for row = 0 to r1 - 1 do
    for col = 0 to n0 - 1 do
      rem1.((row * n0) + col) <- s0.(row) *. vt0.((row * n0) + col)
    done
  done;
  let m1 = r1 * dp.(1) in
  let n1 = dp.(2) * dp.(3) in
  let u1, s1, vt1, k1 = svd_thin rem1 ~m:m1 ~n:n1 in
  let r2 = delta_rank s1 delta in
  let c1 = Array.make (m1 * r2) 0.0 in
  for row = 0 to m1 - 1 do
    for col = 0 to r2 - 1 do
      c1.((row * r2) + col) <- u1.((row * k1) + col)
    done
  done;
  let rem2 = Array.make (r2 * n1) 0.0 in
  for row = 0 to r2 - 1 do
    for col = 0 to n1 - 1 do
      rem2.((row * n1) + col) <- s1.(row) *. vt1.((row * n1) + col)
    done
  done;
  let m2 = r2 * dp.(2) in
  let n2 = dp.(3) in
  let u2, s2, vt2, k2 = svd_thin rem2 ~m:m2 ~n:n2 in
  let r3 = delta_rank s2 delta in
  let c2 = Array.make (m2 * r3) 0.0 in
  for row = 0 to m2 - 1 do
    for col = 0 to r3 - 1 do
      c2.((row * r3) + col) <- u2.((row * k2) + col)
    done
  done;
  let c3 = Array.make (r3 * n2) 0.0 in
  for row = 0 to r3 - 1 do
    for col = 0 to n2 - 1 do
      c3.((row * n2) + col) <- s2.(row) *. vt2.((row * n2) + col)
    done
  done;
  (c0, c1, c2, c3), [| r1; r2; r3 |], dp
;;

let reconstruct_tt_4d (c0, c1, c2, c3) ranks perm dims_orig dp =
  let d0, d1, d2, d3 = dp.(0), dp.(1), dp.(2), dp.(3) in
  let r1, r2, r3 = ranks.(0), ranks.(1), ranks.(2) in
  let t01 = Array.make (d0 * d1 * r2) 0.0 in
  for i0 = 0 to d0 - 1 do
    for i1 = 0 to d1 - 1 do
      let dst_row = ((i0 * d1) + i1) * r2 in
      for b = 0 to r2 - 1 do
        let mutable sum = 0.0 in
        for a = 0 to r1 - 1 do
          sum <- sum +. (c0.((i0 * r1) + a) *. c1.((((a * d1) + i1) * r2) + b))
        done;
        t01.(dst_row + b) <- sum
      done
    done
  done;
  let t23 = Array.make (r2 * d2 * d3) 0.0 in
  for b = 0 to r2 - 1 do
    for i2 = 0 to d2 - 1 do
      for i3 = 0 to d3 - 1 do
        let mutable sum = 0.0 in
        for c = 0 to r3 - 1 do
          sum <- sum +. (c2.((((b * d2) + i2) * r3) + c) *. c3.((c * d3) + i3))
        done;
        t23.((b * d2 * d3) + (i2 * d3) + i3) <- sum
      done
    done
  done;
  let out = Array.make (Array.length t01 / r2 * d2 * d3) 0.0 in
  let idx_o = Array.make 4 0 in
  for i0 = 0 to d0 - 1 do
    idx_o.(perm.(0)) <- i0;
    for i1 = 0 to d1 - 1 do
      idx_o.(perm.(1)) <- i1;
      let row01 = ((i0 * d1) + i1) * r2 in
      for i2 = 0 to d2 - 1 do
        idx_o.(perm.(2)) <- i2;
        for i3 = 0 to d3 - 1 do
          idx_o.(perm.(3)) <- i3;
          let col23 = (i2 * d3) + i3 in
          let mutable sum = 0.0 in
          for b = 0 to r2 - 1 do
            sum <- sum +. (t01.(row01 + b) *. t23.((b * d2 * d3) + col23))
          done;
          out.(idx4 dims_orig idx_o.(0) idx_o.(1) idx_o.(2) idx_o.(3)) <- sum
        done
      done
    done
  done;
  out
;;

let count_mono_violations dims s0_order orig rec_f =
  let n_rx, n_t, n_s0, n_g = dims.(0), dims.(1), dims.(2), dims.(3) in
  if n_s0 < 2
  then 0
  else (
    let mutable violations = 0 in
    for rx = 0 to n_rx - 1 do
      for t = 0 to n_t - 1 do
        for g = 0 to n_g - 1 do
          let mutable inc = true in
          let mutable dec = true in
          for k = 0 to n_s0 - 2 do
            let a = orig.(idx4 dims rx t s0_order.(k) g) in
            let b = orig.(idx4 dims rx t s0_order.(k + 1) g) in
            if b < a -. 1.0e-12 then inc <- false;
            if b > a +. 1.0e-12 then dec <- false
          done;
          if inc || dec
          then
            for k = 0 to n_s0 - 2 do
              let a = rec_f.(idx4 dims rx t s0_order.(k) g) in
              let b = rec_f.(idx4 dims rx t s0_order.(k + 1) g) in
              if inc && b < a -. 1.0e-9 then violations <- violations + 1;
              if dec && b > a +. 1.0e-9 then violations <- violations + 1
            done
        done
      done
    done;
    violations)
;;

(* - public functions section - *)

let pav_increasing y =
  let n = Array.length y in
  if n <= 1
  then Array.copy y
  else (
    let vals = Array.make n 0.0 in
    let wts = Array.make n 0.0 in
    let cnts = Array.make n 0 in
    let mutable top = -1 in
    for i = 0 to n - 1 do
      top <- top + 1;
      vals.(top) <- y.(i);
      wts.(top) <- 1.0;
      cnts.(top) <- 1;
      while top > 0 && vals.(top - 1) > vals.(top) do
        let w_sum = wts.(top - 1) +. wts.(top) in
        vals.(top - 1)
        <- ((vals.(top - 1) *. wts.(top - 1)) +. (vals.(top) *. wts.(top))) /. w_sum;
        wts.(top - 1) <- w_sum;
        cnts.(top - 1) <- cnts.(top - 1) + cnts.(top);
        top <- top - 1
      done
    done;
    let out = Array.make n 0.0 in
    let mutable pos = 0 in
    for b = 0 to top do
      let v = vals.(b) in
      for _ = 1 to cnts.(b) do
        out.(pos) <- v;
        pos <- pos + 1
      done
    done;
    out)
;;

let pav_decreasing y =
  let neg = Array.map (fun x -> -.x) y in
  Array.map (fun x -> -.x) (pav_increasing neg)
;;

let project_monotone_sigma0 dims s0_order orig rec_f =
  let n_rx, n_t, n_s0, n_g = dims.(0), dims.(1), dims.(2), dims.(3) in
  let out = Array.copy rec_f in
  if n_s0 < 2
  then out
  else (
    let slice_orig = Array.make n_s0 0.0 in
    let slice_rec = Array.make n_s0 0.0 in
    for rx = 0 to n_rx - 1 do
      for t = 0 to n_t - 1 do
        for g = 0 to n_g - 1 do
          let mutable inc = true in
          let mutable dec = true in
          let mutable lo_o = Float.infinity in
          let mutable hi_o = Float.neg_infinity in
          for k = 0 to n_s0 - 1 do
            let idx = idx4 dims rx t s0_order.(k) g in
            let vo = orig.(idx) in
            slice_orig.(k) <- vo;
            slice_rec.(k) <- out.(idx);
            if vo < lo_o then lo_o <- vo;
            if vo > hi_o then hi_o <- vo
          done;
          for k = 0 to n_s0 - 2 do
            if slice_orig.(k + 1) < slice_orig.(k) -. 1.0e-12 then inc <- false;
            if slice_orig.(k + 1) > slice_orig.(k) +. 1.0e-12 then dec <- false
          done;
          let projected =
            if inc
            then Some (pav_increasing slice_rec)
            else if dec
            then Some (pav_decreasing slice_rec)
            else None
          in
          match projected with
          | None -> ()
          | Some p ->
            for k = 0 to n_s0 - 1 do
              let v = Float.max lo_o (Float.min hi_o p.(k)) in
              out.(idx4 dims rx t s0_order.(k) g) <- v
            done
        done
      done
    done;
    out)
;;

let sorted_sigma0_order (b : Types.bundle) =
  let n_s0 = Int.max 1 (Array.length b.meta.sigma0_grid_b) in
  let pairs = Array.init n_s0 (fun i -> Units.to_float b.meta.sigma0_grid_b.(i), i) in
  Array.sort (fun (a, _) (c, _) -> Float.compare a c) pairs;
  Array.map snd pairs
;;

let compress_bondarenko_4d ~rel_eps (b : Types.bundle) (nuc : Types.nuclide_data) =
  let n_rx = Int.max 1 (Array.length b.meta.rx_ss_names) in
  let n_t = Int.max 1 (Array.length b.meta.temperature_grid_k) in
  let n_s0 = Int.max 1 (Array.length b.meta.sigma0_grid_b) in
  let n_g = Int.max 1 (Array.length b.meta.energy_bounds_ev - 1) in
  let dims = [| n_rx; n_t; n_s0; n_g |] in
  let dense = n_rx * n_t * n_s0 * n_g in
  let zai = Nuclide_id.to_int nuc.zai in
  if Array.length nuc.f_factors <> dense || dense = 0
  then (
    let report =
      { zai
      ; rel_eps
      ; dims
      ; best_perm = [| 0; 1; 2; 3 |]
      ; ranks = [||]
      ; dense_params = dense
      ; compressed_params = dense
      ; compression_ratio = 1.0
      ; accepted = false
      ; max_rel_err = 0.0
      ; mono_violations = 0
      }
    in
    Dense_fallback { data = Array.copy nuc.f_factors; report })
  else (
    let rank_tbl = Array.make 16 1 in
    let masks =
      [| [| 0 |]; [| 1 |]; [| 2 |]; [| 3 |]; [| 0; 1 |]; [| 0; 2 |]; [| 0; 3 |] |]
    in
    for i = 0 to Array.length masks - 1 do
      let m = mask_of_modes masks.(i) in
      let r = bipartition_eps_rank_4d nuc.f_factors dims masks.(i) rel_eps in
      rank_tbl.(m) <- r;
      rank_tbl.(15 lxor m) <- r
    done;
    let perms = unique_tt_perms_4d () in
    let mutable best_perm = perms.(0) in
    let mutable best_params = max_int in
    for i = 0 to Array.length perms - 1 do
      let p = perms.(i) in
      let m1 = 1 lsl p.(0) in
      let m2 = m1 lor (1 lsl p.(1)) in
      let m3 = m2 lor (1 lsl p.(2)) in
      let r1, r2, r3 = rank_tbl.(m1), rank_tbl.(m2), rank_tbl.(m3) in
      let pred =
        (dims.(p.(0)) * r1)
        + (r1 * dims.(p.(1)) * r2)
        + (r2 * dims.(p.(2)) * r3)
        + (r3 * dims.(p.(3)))
      in
      if pred < best_params
      then (
        best_params <- pred;
        best_perm <- p)
    done;
    let cores, ranks, dp = tt_svd_4d nuc.f_factors dims best_perm rel_eps in
    let c0, c1, c2, c3 = cores in
    let actual_params =
      Array.length c0 + Array.length c1 + Array.length c2 + Array.length c3
    in
    let ratio = Float.of_int dense /. Float.of_int (Int.max 1 actual_params) in
    let accepted =
      Float.of_int actual_params /. Float.of_int (Int.max 1 dense) <= anti_bloat_ratio_cap
    in
    let s0_order = sorted_sigma0_order b in
    let rec_raw = reconstruct_tt_4d cores ranks best_perm dims dp in
    let rec_f = project_monotone_sigma0 dims s0_order nuc.f_factors rec_raw in
    let mutable max_rel_err = 0.0 in
    for i = 0 to dense - 1 do
      let orig = nuc.f_factors.(i) in
      let rel = Float.abs (rec_f.(i) -. orig) /. Float.max (Float.abs orig) 1.0e-30 in
      if rel > max_rel_err then max_rel_err <- rel
    done;
    let mono_violations = count_mono_violations dims s0_order nuc.f_factors rec_f in
    let report =
      { zai
      ; rel_eps
      ; dims
      ; best_perm
      ; ranks
      ; dense_params = dense
      ; compressed_params = (if accepted then actual_params else dense)
      ; compression_ratio = (if accepted then ratio else 1.0)
      ; accepted
      ; max_rel_err = (if accepted then max_rel_err else 0.0)
      ; mono_violations = (if accepted then mono_violations else 0)
      }
    in
    if accepted
    then Tt { cores; ranks; perm = best_perm; dims; report }
    else Dense_fallback { data = Array.copy nuc.f_factors; report })
;;

let reconstruct_bondarenko_4d ~sigma0_grid_b orig = function
  | Dense_fallback { data; _ } -> Array.copy data
  | Tt { cores; ranks; perm; dims; _ } ->
    let dp = [| dims.(perm.(0)); dims.(perm.(1)); dims.(perm.(2)); dims.(perm.(3)) |] in
    let rec_raw = reconstruct_tt_4d cores ranks perm dims dp in
    let n_s0 = Int.max 1 (Array.length sigma0_grid_b) in
    let pairs = Array.init n_s0 (fun i -> Units.to_float sigma0_grid_b.(i), i) in
    Array.sort (fun (a, _) (c, _) -> Float.compare a c) pairs;
    let s0_order = Array.map snd pairs in
    project_monotone_sigma0 dims s0_order orig rec_raw
;;

let analyze_bondarenko_4d ~rel_eps (b : Types.bundle) (nuc : Types.nuclide_data) =
  match compress_bondarenko_4d ~rel_eps b nuc with
  | Tt { report; _ } | Dense_fallback { report; _ } -> report
;;

let analyze_bundle ~tolerances (b : Types.bundle) =
  let bond = ref [] in
  for ti = 0 to Array.length tolerances - 1 do
    let rel_eps = tolerances.(ti) in
    for ni = 0 to Array.length b.nuclides - 1 do
      let nuc = b.nuclides.(ni) in
      bond := analyze_bondarenko_4d ~rel_eps b nuc :: !bond
    done
  done;
  { library_id = b.meta.library_id; bondarenko = List.rev !bond }
;;

let format_csv (rep : bundle_atg_report) =
  let buf = Buffer.create 1024 in
  Buffer.add_string
    buf
    "kind,zai,rel_eps,perm,ranks,dense_params,compressed_params,ratio,accepted,max_rel_err,mono_violations\n";
  List.iter
    (fun r ->
      let perm_s =
        String.concat " " (Array.to_list (Array.map string_of_int r.best_perm))
      in
      let rank_s = String.concat " " (Array.to_list (Array.map string_of_int r.ranks)) in
      Buffer.add_string
        buf
        (Printf.sprintf
           "bondarenko_4d,%d,%.1e,\"[%s]\",\"[%s]\",%d,%d,%.3f,%b,%.3e,%d\n"
           r.zai
           r.rel_eps
           perm_s
           rank_s
           r.dense_params
           r.compressed_params
           r.compression_ratio
           r.accepted
           r.max_rel_err
           r.mono_violations))
    rep.bondarenko;
  Buffer.contents buf
;;

let write_csv ~path rep =
  let oc = open_out path in
  output_string oc (format_csv rep);
  close_out oc
;;
