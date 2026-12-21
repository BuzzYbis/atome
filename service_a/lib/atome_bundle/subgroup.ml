(* SPDX-License-Identifier: MIT *)

module F = Stdlib_upstream_compatible.Float_u

(* - types section - *)

type rx_kind =
  | Total
  | Capture
  | Fission
  | Elastic
  | P1_transport

type band =
  { prob : float
  ; sig_t : float
  }

type eff_factors =
  { ft : float
  ; fc : float
  ; ff : float
  ; fel : float
  ; fp1 : float
  }

type fit_stats =
  { used_bands : int
  ; fell_back : bool
  ; max_abs_err : float
  }

(* - internal helpers section - *)

let solve_2x2 a00 a01 a10 a11 b0 b1 : (float * float) option =
  let det = (a00 *. a11) -. (a01 *. a10) in
  if Float.abs det <= 1e-30 || not (Float.is_finite det)
  then None
  else (
    let inv = 1.0 /. det in
    let x0 = ((a11 *. b0) -. (a01 *. b1)) *. inv in
    let x1 = ((a00 *. b1) -. (a10 *. b0)) *. inv in
    if Float.is_finite x0 && Float.is_finite x1 then Some (x0, x1) else None)
;;

let[@cold] fail_invalid msg = invalid_arg msg
let[@cold] fail_invalid_f msg : float# = F.of_float (invalid_arg msg)

(* In-place Gaussian elimination with partial pivoting on row-major [n x n] [a] and RHS
   [b]. Returns [true] on success, leaving the solution in [b]; returns [false] on
   singular or non-finite pivot. Checked [@zero_alloc]. *)
let[@zero_alloc] solve_linear_inplace_ok n (a : float array) (b : float array) : bool =
  let mutable ok = true in
  for k = 0 to n - 1 do
    if ok
    then (
      let mutable piv = k in
      let mutable best = Float.abs a.((k * n) + k) in
      for i = k + 1 to n - 1 do
        let av = Float.abs a.((i * n) + k) in
        if av > best
        then (
          best <- av;
          piv <- i)
      done;
      if best <= 1e-30 || not (best < Float.infinity)
      then ok <- false
      else (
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
        let inv = 1.0 /. a.((k * n) + k) in
        for i = k + 1 to n - 1 do
          let fac = a.((i * n) + k) *. inv in
          if fac <> 0.0
          then (
            for j = k to n - 1 do
              a.((i * n) + j) <- a.((i * n) + j) -. (fac *. a.((k * n) + j))
            done;
            b.(i) <- b.(i) -. (fac *. b.(k)))
        done))
  done;
  if not ok
  then false
  else (
    for i = n - 1 downto 0 do
      if ok
      then (
        let mutable s = b.(i) in
        for j = i + 1 to n - 1 do
          s <- s -. (a.((i * n) + j) *. b.(j))
        done;
        let d = a.((i * n) + i) in
        if Float.abs d <= 1e-30 || not (d < Float.infinity)
        then ok <- false
        else (
          let xi = s /. d in
          if not (xi > Float.neg_infinity && xi < Float.infinity)
          then ok <- false
          else b.(i) <- xi))
    done;
    ok)
;;

let extract_finite_knots ~sig_t_inf ~s0_grid ~ft_vals =
  let n = Array.length s0_grid in
  let mutable cnt = 0 in
  for i = 0 to n - 1 do
    let s0 = s0_grid.(i) in
    let ft = ft_vals.(i) in
    if s0 > 0.0 && s0 < 1.0e8 && Float.is_finite s0 && Float.is_finite ft && ft > 0.0
    then cnt <- cnt + 1
  done;
  let ks0 = Array.make cnt 0.0 in
  let ky = Array.make cnt 0.0 in
  let mutable p = 0 in
  for i = 0 to n - 1 do
    let s0 = s0_grid.(i) in
    let ft = ft_vals.(i) in
    if s0 > 0.0 && s0 < 1.0e8 && Float.is_finite s0 && Float.is_finite ft && ft > 0.0
    then (
      ks0.(p) <- s0;
      ky.(p) <- ft *. sig_t_inf;
      p <- p + 1)
  done;
  ks0, ky
;;

let[@zero_alloc] eval_table_ft_u ~(sig_t_inf : float#) (bands : band array) (s0 : float#)
  : float#
  =
  let st_f = F.to_float sig_t_inf in
  if st_f <= 1e-12
  then #1.0
  else (
    let s0_f = F.to_float s0 in
    let mutable inv_sum = 0.0 in
    for i = 0 to Array.length bands - 1 do
      let b = bands.(i) in
      let denom = b.sig_t +. s0_f in
      inv_sum <- (inv_sum +. (b.prob /. if denom > 1e-30 then denom else 1e-30))
    done;
    if inv_sum <= 1e-30 || not (inv_sum < Float.infinity)
    then #1.0
    else F.of_float (((1.0 /. inv_sum) -. s0_f) /. st_f))
;;

let eval_table_ft ~sig_t_inf (bands : band array) s0 =
  F.to_float (eval_table_ft_u ~sig_t_inf:(F.of_float sig_t_inf) bands (F.of_float s0))
;;

let[@zero_alloc] max_knot_err_u
  ~(sig_t_inf : float#)
  ~(ks0 : float array)
  ~(ky : float array)
  bands
  : float#
  =
  let st_f = F.to_float sig_t_inf in
  let mutable me = 0.0 in
  for i = 0 to Array.length ks0 - 1 do
    let s0 = ks0.(i) in
    let ft_ref = ky.(i) /. st_f in
    let ft_eval = F.to_float (eval_table_ft_u ~sig_t_inf bands (F.of_float s0)) in
    let err = Float.abs (ft_eval -. ft_ref) in
    if err > me then me <- err
  done;
  F.of_float me
;;

(* Extracts 2-band table from (S, Q, P): (z - st1)(z - st2) = z^2 - (S+Q)z + P. *)
let bands_from_2 ~sig_t_inf q p =
  let s = sig_t_inf in
  if not (q > 0.0 && p > 0.0 && p < s *. q && Float.is_finite q && Float.is_finite p)
  then None
  else (
    let b = s +. q in
    let disc = (b *. b) -. (4.0 *. p) in
    if not (disc > 0.0 && Float.is_finite disc)
    then None
    else (
      let sd = Float.sqrt disc in
      let st1 = 0.5 *. (b -. sd) in
      let st2 = 0.5 *. (b +. sd) in
      if not (st1 > 0.0 && st2 > st1 && Float.is_finite st1 && Float.is_finite st2)
      then None
      else (
        let p1 = (st2 -. s) /. (st2 -. st1) in
        let p2 = 1.0 -. p1 in
        if p1 > 1e-9 && p2 > 1e-9 && Float.is_finite p1 && Float.is_finite p2
        then Some [| { prob = p1; sig_t = st1 }; { prob = p2; sig_t = st2 } |]
        else None)))
;;

(* Exact 2-knot solve on the closest pair surrounding typical SFR dilutions (10 b, 300 b). *)
let fit_2band_exact ~sig_t_inf ~(ks0 : float array) ~(ky : float array) =
  let m = Array.length ks0 in
  if m < 2
  then None
  else (
    let pick_closest target exclude =
      let mutable best_i = -1 in
      let mutable best_d = Float.infinity in
      let lt = Float.log target in
      for i = 0 to m - 1 do
        if i <> exclude
        then (
          let d = Float.abs (Float.log ks0.(i) -. lt) in
          if d < best_d
          then (
            best_d <- d;
            best_i <- i))
      done;
      best_i
    in
    let i1 = pick_closest 10.0 (-1) in
    let i2 = pick_closest 300.0 i1 in
    if i1 < 0 || i2 < 0
    then None
    else (
      let s1 = ks0.(i1)
      and y1 = ky.(i1)
      and s2 = ks0.(i2)
      and y2 = ky.(i2) in
      match
        solve_2x2 y1 (-1.0) y2 (-1.0) ((sig_t_inf -. y1) *. s1) ((sig_t_inf -. y2) *. s2)
      with
      | Some (q, p) -> bands_from_2 ~sig_t_inf q p
      | None -> None))
;;

let fit_2band ~sig_t_inf ~(ks0 : float array) ~(ky : float array) =
  let m = Array.length ks0 in
  if m < 2
  then None
  else (
    (* Fit y_m Q - P = (S - y_m) s0_m with weight w_m = 1 / (s0_m + y_m). *)
    let mutable a00 = 0.0 in
    let mutable a01 = 0.0 in
    let mutable a11 = 0.0 in
    let mutable b0 = 0.0 in
    let mutable b1 = 0.0 in
    for i = 0 to m - 1 do
      let s0 = ks0.(i) in
      let y = ky.(i) in
      let w = 1.0 /. Float.max 1e-30 (s0 +. y) in
      let w2 = w *. w in
      let r = (sig_t_inf -. y) *. s0 in
      a00 <- a00 +. (w2 *. y *. y);
      a01 <- a01 -. (w2 *. y);
      a11 <- a11 +. w2;
      b0 <- b0 +. (w2 *. y *. r);
      b1 <- b1 -. (w2 *. r)
    done;
    match solve_2x2 a00 a01 a01 a11 b0 b1 with
    | Some (q, p) ->
      (match bands_from_2 ~sig_t_inf q p with
       | Some bs -> Some bs
       | None -> fit_2band_exact ~sig_t_inf ~ks0 ~ky)
    | None -> fit_2band_exact ~sig_t_inf ~ks0 ~ky)
;;

(* Three real distinct roots of depressed/monic cubic z^3 + b z^2 + c z + d = 0 via
   trigonometric Vieta formula. Returns sorted ascending roots if all 3 are real. *)
let cubic_real_roots b c d =
  let b3 = b /. 3.0 in
  let p = c -. (b *. b /. 3.0) in
  let q = (2.0 *. b *. b *. b /. 27.0) -. (b *. c /. 3.0) +. d in
  let disc = (0.25 *. q *. q) +. (p *. p *. p /. 27.0) in
  if not (p < 0.0 && disc < 0.0 && Float.is_finite p && Float.is_finite q)
  then None
  else (
    let r = 2.0 *. Float.sqrt (-.p /. 3.0) in
    let arg = Float.max (-1.0) (Float.min 1.0 (3.0 *. q /. (p *. r))) in
    let theta = Float.acos arg in
    let t0 = r *. Float.cos (theta /. 3.0) in
    let t1 = r *. Float.cos ((theta -. (2.0 *. Float.pi)) /. 3.0) in
    let t2 = r *. Float.cos ((theta -. (4.0 *. Float.pi)) /. 3.0) in
    let mutable r0 = t0 -. b3 in
    let mutable r1 = t1 -. b3 in
    let mutable r2 = t2 -. b3 in
    if r0 > r1
    then (
      let tmp = r0 in
      r0 <- r1;
      r1 <- tmp);
    if r1 > r2
    then (
      let tmp = r1 in
      r1 <- r2;
      r2 <- tmp);
    if r0 > r1
    then (
      let tmp = r0 in
      r0 <- r1;
      r1 <- tmp);
    if Float.is_finite r0 && Float.is_finite r1 && Float.is_finite r2
    then Some [| r0; r1; r2 |]
    else None)
;;

let fit_3band ~sig_t_inf ~(ks0 : float array) ~(ky : float array) =
  let m = Array.length ks0 in
  if m < 4
  then None
  else (
    let s = sig_t_inf in
    let mutable d1 = 0.0 in
    let mutable d0 = 0.0 in
    let mutable c1 = 0.0 in
    let mutable c0 = 0.0 in
    let mutable ok = true in
    let ata = Array.make 16 0.0 in
    let atb = Array.make 4 0.0 in
    (* 3 Sanathanan-Koerner reweighted iterations: y_m d1 s0 + y_m d0 - c1 s0 - c0 = (S -
       y_m) s0^2 *)
    for it = 0 to 2 do
      if ok
      then (
        Array.fill ata 0 16 0.0;
        Array.fill atb 0 4 0.0;
        for i = 0 to m - 1 do
          let s0 = ks0.(i) in
          let y = ky.(i) in
          let w =
            if it = 0
            then 1.0 /. Float.max 1e-30 ((s0 +. y) *. (s0 +. y))
            else (
              let den = (s0 *. s0) +. (d1 *. s0) +. d0 in
              if Float.abs den > 1e-30 then 1.0 /. Float.abs den else 0.0)
          in
          let w2 = w *. w in
          let r0 = y *. s0 in
          let r1 = y in
          let r2 = -.s0 in
          let r3 = -1.0 in
          let rhs = (s -. y) *. s0 *. s0 in
          let wrhs = w2 *. rhs in
          atb.(0) <- atb.(0) +. (wrhs *. r0);
          atb.(1) <- atb.(1) +. (wrhs *. r1);
          atb.(2) <- atb.(2) +. (wrhs *. r2);
          atb.(3) <- atb.(3) +. (wrhs *. r3);
          let w0 = w2 *. r0 in
          let w1 = w2 *. r1 in
          let w2r = w2 *. r2 in
          let w3 = w2 *. r3 in
          ata.(0) <- ata.(0) +. (w0 *. r0);
          ata.(1) <- ata.(1) +. (w0 *. r1);
          ata.(2) <- ata.(2) +. (w0 *. r2);
          ata.(3) <- ata.(3) +. (w0 *. r3);
          ata.(4) <- ata.(4) +. (w1 *. r0);
          ata.(5) <- ata.(5) +. (w1 *. r1);
          ata.(6) <- ata.(6) +. (w1 *. r2);
          ata.(7) <- ata.(7) +. (w1 *. r3);
          ata.(8) <- ata.(8) +. (w2r *. r0);
          ata.(9) <- ata.(9) +. (w2r *. r1);
          ata.(10) <- ata.(10) +. (w2r *. r2);
          ata.(11) <- ata.(11) +. (w2r *. r3);
          ata.(12) <- ata.(12) +. (w3 *. r0);
          ata.(13) <- ata.(13) +. (w3 *. r1);
          ata.(14) <- ata.(14) +. (w3 *. r2);
          ata.(15) <- ata.(15) +. (w3 *. r3)
        done;
        if solve_linear_inplace_ok 4 ata atb
        then (
          d1 <- atb.(0);
          d0 <- atb.(1);
          c1 <- atb.(2);
          c0 <- atb.(3))
        else ok <- false)
    done;
    if not ok
    then None
    else (
      (* z^3 - (S + d1) z^2 + (c1 + d0) z - c0 = 0 *)
      match cubic_real_roots (-.(s +. d1)) (c1 +. d0) (-.c0) with
      | None -> None
      | Some roots ->
        let st0 = roots.(0)
        and st1 = roots.(1)
        and st2 = roots.(2) in
        if not (st0 > 0.0 && st1 > st0 && st2 > st1)
        then None
        else (
          let d1_f = d1 in
          let d0_f = d0 in
          let res_at st o1 o2 =
            ((st *. st) -. (d1_f *. st) +. d0_f) /. ((st -. o1) *. (st -. o2))
          in
          let p0 = res_at st0 st1 st2 in
          let p1 = res_at st1 st0 st2 in
          let p2 = res_at st2 st0 st1 in
          let psum = p0 +. p1 +. p2 in
          if p0 > 1e-9
             && p1 > 1e-9
             && p2 > 1e-9
             && Float.is_finite psum
             && Float.abs (psum -. 1.0) < 1e-4
          then
            Some
              [| { prob = p0 /. psum; sig_t = st0 }
               ; { prob = p1 /. psum; sig_t = st1 }
               ; { prob = p2 /. psum; sig_t = st2 }
              |]
          else None)))
;;

(* - functions section - *)

let[@zero_alloc] pchip_slopes_into
  ~(xs : float array)
  ~(ys : float array)
  ~(slopes : float array)
  =
  let n = Array.length xs in
  if Array.length ys < n || Array.length slopes < n
  then fail_invalid "Subgroup.pchip_slopes_into: array length mismatch";
  if n < 2
  then (if n = 1 then slopes.(0) <- 0.0)
  else if n = 2
  then (
    let h = xs.(1) -. xs.(0) in
    if not (h > 0.0)
    then fail_invalid "Subgroup.pchip_slopes_into: knots must be strictly ascending";
    let d = (ys.(1) -. ys.(0)) /. h in
    slopes.(0) <- d;
    slopes.(1) <- d)
  else (
    let[@inline always] endpoint_slope ha hb da db =
      if ha +. hb <= 0.0
      then 0.0
      else (
        let s = ((((2.0 *. ha) +. hb) *. da) -. (ha *. db)) /. (ha +. hb) in
        if s *. da <= 0.0
        then 0.0
        else if da *. db <= 0.0 && Float.abs s > 3.0 *. Float.abs da
        then 3.0 *. da
        else s)
    in
    let h0 = xs.(1) -. xs.(0) in
    let h1 = xs.(2) -. xs.(1) in
    if not (h0 > 0.0 && h1 > 0.0)
    then fail_invalid "Subgroup.pchip_slopes_into: knots must be strictly ascending";
    let d0 = (ys.(1) -. ys.(0)) /. h0 in
    let d1 = (ys.(2) -. ys.(1)) /. h1 in
    slopes.(0) <- endpoint_slope h0 h1 d0 d1;
    let mutable h_prev = h0 in
    let mutable d_prev = d0 in
    let mutable h_cur = h1 in
    let mutable d_cur = d1 in
    for i = 1 to n - 2 do
      if i > 1
      then (
        h_prev <- h_cur;
        d_prev <- d_cur;
        h_cur <- xs.(i + 1) -. xs.(i);
        if not (h_cur > 0.0)
        then fail_invalid "Subgroup.pchip_slopes_into: knots must be strictly ascending";
        d_cur <- (ys.(i + 1) -. ys.(i)) /. h_cur);
      if d_prev *. d_cur > 0.0
      then (
        let w1 = (2.0 *. h_cur) +. h_prev in
        let w2 = h_cur +. (2.0 *. h_prev) in
        slopes.(i) <- (w1 +. w2) /. ((w1 /. d_prev) +. (w2 /. d_cur)))
      else slopes.(i) <- 0.0
    done;
    slopes.(n - 1) <- endpoint_slope h_cur h_prev d_cur d_prev)
;;

let pchip_slopes ~(xs : float array) ~(ys : float array) : float array =
  let n = Array.length xs in
  let slopes = Array.make n 0.0 in
  pchip_slopes_into ~xs ~ys ~slopes;
  slopes
;;

(** Computes the clamped Hermite interval and basis weights
    [#(lo, hi, h00, h10_h, h01, h11_h)] once for [x] on strictly ascending [xs], so all 5
    self-shielded reactions reuse a single binary search and cubic evaluation. *)
let[@zero_alloc] pchip_bracket ~(xs : float array) (x : float#)
  : #(int * int * float# * float# * float# * float#)
  =
  let n = Array.length xs in
  if n <= 1
  then #(0, 0, #1.0, #0.0, #0.0, #0.0)
  else (
    let xf = F.to_float x in
    (* -------------------------------- UNSAFE -------------------------------- *)
    (* SAFETY: Branch guard guarantees [n >= 2]; binary search maintains
       [0 <= lo < mid < hi <= n - 1]. *)
    if xf <= Array.unsafe_get xs 0
    then #(0, 0, #1.0, #0.0, #0.0, #0.0)
    else if xf >= Array.unsafe_get xs (n - 1)
    then #(n - 1, n - 1, #1.0, #0.0, #0.0, #0.0)
    else (
      let mutable lo = 0 in
      let mutable hi = n - 1 in
      while hi - lo > 1 do
        let mid = (lo + hi) lsr 1 in
        if Array.unsafe_get xs mid <= xf then lo <- mid else hi <- mid
      done;
      let xlo = Array.unsafe_get xs lo in
      let h = Array.unsafe_get xs hi -. xlo in
      (* ------------------------------ UNSAFE ------------------------------ *)
      if h <= 0.0
      then #(lo, lo, #1.0, #0.0, #0.0, #0.0)
      else (
        let t = (xf -. xlo) /. h in
        let t2 = t *. t in
        let t3 = t2 *. t in
        let h00 = (2.0 *. t3) -. (3.0 *. t2) +. 1.0 in
        let h10_h = (t3 -. (2.0 *. t2) +. t) *. h in
        let h01 = (-2.0 *. t3) +. (3.0 *. t2) in
        let h11_h = (t3 -. t2) *. h in
        #(lo, hi, F.of_float h00, F.of_float h10_h, F.of_float h01, F.of_float h11_h))))
;;

(** Evaluates a PCHIP curve using a precomputed [pchip_bracket]. Zero-allocation. *)
let[@inline always] [@zero_alloc] eval_pchip_bracket_u
  ~(ys : float array)
  ~(slopes : float array)
  ~lo
  ~hi
  ~(h00 : float#)
  ~(h10_h : float#)
  ~(h01 : float#)
  ~(h11_h : float#)
  : float#
  =
  let n = Array.length ys in
  if n = 0
  then #1.0
  else if lo < 0 || hi >= n || Array.length slopes < n
  then fail_invalid_f "Subgroup.eval_pchip_bracket_u: index out of bounds"
  else (
    (* -------------------------------- UNSAFE -------------------------------- *)
    (* SAFETY: Explicit guard above checks [0 <= lo, hi < n <= Array.length ys, slopes]. *)
    let ylo = F.of_float (Array.unsafe_get ys lo) in
    let slo = F.of_float (Array.unsafe_get slopes lo) in
    let yhi = F.of_float (Array.unsafe_get ys hi) in
    let shi = F.of_float (Array.unsafe_get slopes hi) in
    (* -------------------------------- UNSAFE -------------------------------- *)
    F.add
      (F.add (F.mul h00 ylo) (F.mul h10_h slo))
      (F.add (F.mul h01 yhi) (F.mul h11_h shi)))
;;

let[@zero_alloc] eval_pchip_u
  ~(xs : float array)
  ~(ys : float array)
  ~(slopes : float array)
  (x : float#)
  : float#
  =
  let n = Array.length xs in
  if n = 0
  then #1.0
  else (
    let #(lo, hi, h00, h10_h, h01, h11_h) = pchip_bracket ~xs x in
    eval_pchip_bracket_u ~ys ~slopes ~lo ~hi ~h00 ~h10_h ~h01 ~h11_h)
;;

let eval_pchip ~(xs : float array) ~(ys : float array) ~(slopes : float array) x =
  F.to_float (eval_pchip_u ~xs ~ys ~slopes (F.of_float x))
;;

let fit_probability_table ~n_bands ~sig_t_inf ~s0_grid ~ft_vals =
  let one_band = [| { prob = 1.0; sig_t = Float.max 0.0 sig_t_inf } |] in
  if sig_t_inf <= 1e-12 || n_bands <= 1
  then one_band, { used_bands = 1; fell_back = false; max_abs_err = 0.0 }
  else (
    let mutable max_dev = 0.0 in
    for i = 0 to Array.length ft_vals - 1 do
      let d = Float.abs (ft_vals.(i) -. 1.0) in
      if d > max_dev then max_dev <- d
    done;
    if max_dev < 1e-4
    then one_band, { used_bands = 1; fell_back = false; max_abs_err = max_dev }
    else (
      let ks0, ky = extract_finite_knots ~sig_t_inf ~s0_grid ~ft_vals in
      let st_u = F.of_float sig_t_inf in
      let finish bands fell_back =
        let err = F.to_float (max_knot_err_u ~sig_t_inf:st_u ~ks0 ~ky bands) in
        bands, { used_bands = Array.length bands; fell_back; max_abs_err = err }
      in
      if n_bands >= 3
      then (
        match fit_3band ~sig_t_inf ~ks0 ~ky with
        | Some b3 -> finish b3 false
        | None ->
          (match fit_2band ~sig_t_inf ~ks0 ~ky with
           | Some b2 -> finish b2 true
           | None -> finish one_band true))
      else (
        match fit_2band ~sig_t_inf ~ks0 ~ky with
        | Some b2 -> finish b2 false
        | None -> finish one_band true)))
;;

let eval_mutual_shielding_5
  ?(max_res = 4)
  ~(densities : float array)
  ~(sig_t_inf : float array)
  ~(ft_bond : float array)
  ~(tables : band array array)
  ~(eval_f5 : int -> float -> #(float# * float# * float# * float# * float#))
  ()
  =
  let n_mix = Array.length densities in
  (* Rank resonant nuclides (tables with >= 2 bands) by N_k^2 * Var(sig_t_k). *)
  let scored = ref [] in
  let is_sel = Array.make n_mix false in
  for k = 0 to n_mix - 1 do
    let bs = tables.(k) in
    if Array.length bs >= 2 && densities.(k) > 0.0
    then (
      let s_mean = sig_t_inf.(k) in
      let mutable var = 0.0 in
      for i = 0 to Array.length bs - 1 do
        let d = bs.(i).sig_t -. s_mean in
        var <- var +. (bs.(i).prob *. d *. d)
      done;
      let score = densities.(k) *. densities.(k) *. var in
      if score > 0.0 then scored := (score, k) :: !scored)
  done;
  let sorted = List.sort (fun (a, _) (b, _) -> Float.compare b a) !scored in
  let sel_list =
    let rec take acc rem = function
      | _ when rem <= 0 -> List.rev acc
      | [] -> List.rev acc
      | (_, k) :: rest ->
        is_sel.(k) <- true;
        take (k :: acc) (rem - 1) rest
    in
    take [] max_res sorted
  in
  let sel = Array.of_list sel_list in
  let n_sel = Array.length sel in
  let mutable sig_smooth_all = 0.0 in
  for l = 0 to n_mix - 1 do
    if not is_sel.(l)
    then
      sig_smooth_all <- sig_smooth_all +. (densities.(l) *. ft_bond.(l) *. sig_t_inf.(l))
  done;
  let sig_smooth_all = sig_smooth_all in
  let others_buf = Array.make (max 1 n_sel) 0 in
  let idx_buf = Array.make (max 1 n_sel) 0 in
  let lens_buf = Array.make (max 1 n_sel) 0 in
  Array.init n_mix (fun k ->
    let nk = densities.(k) in
    if nk <= 0.0
    then { ft = 1.0; fc = 1.0; ff = 1.0; fel = 1.0; fp1 = 1.0 }
    else (
      let smooth_other =
        if is_sel.(k)
        then sig_smooth_all
        else sig_smooth_all -. (nk *. ft_bond.(k) *. sig_t_inf.(k))
      in
      let mutable n_o = 0 in
      for p = 0 to n_sel - 1 do
        let l = sel.(p) in
        if l <> k
        then (
          others_buf.(n_o) <- l;
          lens_buf.(n_o) <- Array.length tables.(l);
          idx_buf.(n_o) <- 0;
          n_o <- n_o + 1)
      done;
      let mutable num_t = 0.0 in
      let mutable num_c = 0.0 in
      let mutable num_f = 0.0 in
      let mutable num_el = 0.0 in
      let mutable num_p1 = 0.0 in
      let mutable den = 0.0 in
      let st_inf_k = sig_t_inf.(k) in
      if n_o = 0
      then (
        let s0_s = Float.max 1e-3 (smooth_other /. nk) in
        let #(ft_u, fc_u, ff_u, fel_u, fp1_u) = eval_f5 k s0_s in
        let ft_s = F.to_float ft_u in
        let phi_s = 1.0 /. Float.max 1e-30 ((ft_s *. st_inf_k) +. s0_s) in
        den <- phi_s;
        num_t <- phi_s *. ft_s;
        num_c <- phi_s *. F.to_float fc_u;
        num_f <- phi_s *. F.to_float ff_u;
        num_el <- phi_s *. F.to_float fel_u;
        num_p1 <- phi_s *. F.to_float fp1_u)
      else (
        let mutable done_iter = false in
        while not done_iter do
          let mutable w_acc = 1.0 in
          let mutable sig_acc = smooth_other in
          for p = 0 to n_o - 1 do
            let l = others_buf.(p) in
            let b = tables.(l).(idx_buf.(p)) in
            w_acc <- w_acc *. b.prob;
            sig_acc <- sig_acc +. (densities.(l) *. b.sig_t)
          done;
          let s0_s = Float.max 1e-3 (sig_acc /. nk) in
          let #(ft_u, fc_u, ff_u, fel_u, fp1_u) = eval_f5 k s0_s in
          let ft_s = F.to_float ft_u in
          let phi_s = 1.0 /. Float.max 1e-30 ((ft_s *. st_inf_k) +. s0_s) in
          let wp = w_acc *. phi_s in
          den <- den +. wp;
          num_t <- num_t +. (wp *. ft_s);
          num_c <- num_c +. (wp *. F.to_float fc_u);
          num_f <- num_f +. (wp *. F.to_float ff_u);
          num_el <- num_el +. (wp *. F.to_float fel_u);
          num_p1 <- num_p1 +. (wp *. F.to_float fp1_u);
          let mutable p = n_o - 1 in
          while p >= 0 && idx_buf.(p) + 1 >= lens_buf.(p) do
            idx_buf.(p) <- 0;
            p <- p - 1
          done;
          if p < 0 then done_iter <- true else idx_buf.(p) <- idx_buf.(p) + 1
        done);
      if den > 0.0 && Float.is_finite den
      then
        { ft = num_t /. den
        ; fc = num_c /. den
        ; ff = num_f /. den
        ; fel = num_el /. den
        ; fp1 = num_p1 /. den
        }
      else { ft = 1.0; fc = 1.0; ff = 1.0; fel = 1.0; fp1 = 1.0 }))
;;

let eval_mutual_shielding
  ?(max_res = 4)
  ~(densities : float array)
  ~(sig_t_inf : float array)
  ~(ft_bond : float array)
  ~(tables : band array array)
  ~(eval_f : int -> rx_kind -> float -> float)
  ()
  =
  eval_mutual_shielding_5
    ~max_res
    ~densities
    ~sig_t_inf
    ~ft_bond
    ~tables
    ~eval_f5:(fun k s0 ->
      #( F.of_float (eval_f k Total s0)
       , F.of_float (eval_f k Capture s0)
       , F.of_float (eval_f k Fission s0)
       , F.of_float (eval_f k Elastic s0)
       , F.of_float (eval_f k P1_transport s0) ))
    ()
;;
