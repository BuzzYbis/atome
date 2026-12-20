(* SPDX-License-Identifier: MIT *)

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

let solve_linear_small n (a : float array) (b : float array) =
  let a = Array.copy a in
  let b = Array.copy b in
  let mutable ok = true in
  for k = 0 to n - 1 do
    let mutable piv = k in
    let mutable best = Float.abs a.((k * n) + k) in
    for i = k + 1 to n - 1 do
      let av = Float.abs a.((i * n) + k) in
      if av > best
      then (
        best <- av;
        piv <- i)
    done;
    if best <= 1e-30 || not (Float.is_finite best)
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
      done)
  done;
  if not ok
  then None
  else (
    for i = n - 1 downto 0 do
      let mutable s = b.(i) in
      for j = i + 1 to n - 1 do
        s <- s -. (a.((i * n) + j) *. b.(j))
      done;
      let d = a.((i * n) + i) in
      if Float.abs d <= 1e-30 || not (Float.is_finite d)
      then ok <- false
      else b.(i) <- s /. d
    done;
    if ok && Array.for_all Float.is_finite b then Some b else None)
;;

let extract_finite_knots ~sig_t_inf ~s0_grid ~ft_vals =
  let n = Array.length s0_grid in
  let acc = ref [] in
  for i = 0 to n - 1 do
    let s0 = s0_grid.(i) in
    let ft = ft_vals.(i) in
    if s0 > 0.0 && s0 < 1.0e8 && Float.is_finite s0 && Float.is_finite ft && ft > 0.0
    then acc := (s0, ft *. sig_t_inf) :: !acc
  done;
  Array.of_list (List.rev !acc)
;;

let eval_table_ft ~sig_t_inf (bands : band array) s0 =
  if sig_t_inf <= 1e-12
  then 1.0
  else (
    let mutable inv_sum = 0.0 in
    for i = 0 to Array.length bands - 1 do
      let b = bands.(i) in
      inv_sum <- inv_sum +. (b.prob /. Float.max 1e-30 (b.sig_t +. s0))
    done;
    if inv_sum <= 1e-30 || not (Float.is_finite inv_sum)
    then 1.0
    else ((1.0 /. inv_sum) -. s0) /. sig_t_inf)
;;

let max_knot_err ~sig_t_inf ~knots bands =
  let mutable me = 0.0 in
  for i = 0 to Array.length knots - 1 do
    let s0, y = knots.(i) in
    let ft_ref = y /. sig_t_inf in
    let err = Float.abs (eval_table_ft ~sig_t_inf bands s0 -. ft_ref) in
    if err > me then me <- err
  done;
  me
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
let fit_2band_exact ~sig_t_inf ~knots =
  let m = Array.length knots in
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
          let s0, _ = knots.(i) in
          let d = Float.abs (Float.log s0 -. lt) in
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
      let s1, y1 = knots.(i1) in
      let s2, y2 = knots.(i2) in
      let a = [| y1; -1.0; y2; -1.0 |] in
      let rhs = [| (sig_t_inf -. y1) *. s1; (sig_t_inf -. y2) *. s2 |] in
      match solve_linear_small 2 a rhs with
      | Some sol -> bands_from_2 ~sig_t_inf sol.(0) sol.(1)
      | None -> None))
;;

let fit_2band ~sig_t_inf ~knots =
  let m = Array.length knots in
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
      let s0, y = knots.(i) in
      let w = 1.0 /. Float.max 1e-30 (s0 +. y) in
      let w2 = w *. w in
      let r = (sig_t_inf -. y) *. s0 in
      a00 <- a00 +. (w2 *. y *. y);
      a01 <- a01 -. (w2 *. y);
      a11 <- a11 +. w2;
      b0 <- b0 +. (w2 *. y *. r);
      b1 <- b1 -. (w2 *. r)
    done;
    let a = [| a00; a01; a01; a11 |] in
    let rhs = [| b0; b1 |] in
    match solve_linear_small 2 a rhs with
    | Some sol ->
      (match bands_from_2 ~sig_t_inf sol.(0) sol.(1) with
       | Some bs -> Some bs
       | None -> fit_2band_exact ~sig_t_inf ~knots)
    | None -> fit_2band_exact ~sig_t_inf ~knots)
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
    let roots = [| t0 -. b3; t1 -. b3; t2 -. b3 |] in
    Array.sort Float.compare roots;
    if Array.for_all Float.is_finite roots then Some roots else None)
;;

let fit_3band ~sig_t_inf ~knots =
  let m = Array.length knots in
  if m < 4
  then None
  else (
    let s = sig_t_inf in
    let d1 = ref 0.0 in
    let d0 = ref 0.0 in
    let c1 = ref 0.0 in
    let c0 = ref 0.0 in
    let ok = ref true in
    (* 3 Sanathanan-Koerner reweighted iterations: y_m d1 s0 + y_m d0 - c1 s0 - c0 = (S -
       y_m) s0^2 *)
    for it = 0 to 2 do
      if !ok
      then (
        let ata = Array.make 16 0.0 in
        let atb = Array.make 4 0.0 in
        for i = 0 to m - 1 do
          let s0, y = knots.(i) in
          let w =
            if it = 0
            then 1.0 /. Float.max 1e-30 ((s0 +. y) *. (s0 +. y))
            else (
              let den = (s0 *. s0) +. (!d1 *. s0) +. !d0 in
              if Float.abs den > 1e-30 then 1.0 /. Float.abs den else 0.0)
          in
          let w2 = w *. w in
          let row = [| y *. s0; y; -.s0; -1.0 |] in
          let rhs = (s -. y) *. s0 *. s0 in
          for r = 0 to 3 do
            atb.(r) <- atb.(r) +. (w2 *. row.(r) *. rhs);
            for c = 0 to 3 do
              ata.((r * 4) + c) <- ata.((r * 4) + c) +. (w2 *. row.(r) *. row.(c))
            done
          done
        done;
        match solve_linear_small 4 ata atb with
        | None -> ok := false
        | Some sol ->
          d1 := sol.(0);
          d0 := sol.(1);
          c1 := sol.(2);
          c0 := sol.(3))
    done;
    if not !ok
    then None
    else (
      (* z^3 - (S + d1) z^2 + (c1 + d0) z - c0 = 0 *)
      match cubic_real_roots (-.(s +. !d1)) (!c1 +. !d0) (-. !c0) with
      | None -> None
      | Some roots ->
        let st0 = roots.(0)
        and st1 = roots.(1)
        and st2 = roots.(2) in
        if not (st0 > 0.0 && st1 > st0 && st2 > st1)
        then None
        else (
          let res_at st o1 o2 =
            ((st *. st) -. (!d1 *. st) +. !d0) /. ((st -. o1) *. (st -. o2))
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

let pchip_slopes ~(xs : float array) ~(ys : float array) : float array =
  let n = Array.length xs in
  let slopes = Array.make n 0.0 in
  if n < 2
  then slopes
  else if n = 2
  then (
    let d = (ys.(1) -. ys.(0)) /. (xs.(1) -. xs.(0)) in
    slopes.(0) <- d;
    slopes.(1) <- d;
    slopes)
  else (
    let h = Array.init (n - 1) (fun i -> xs.(i + 1) -. xs.(i)) in
    let delta = Array.init (n - 1) (fun i -> (ys.(i + 1) -. ys.(i)) /. h.(i)) in
    for i = 1 to n - 2 do
      let d0 = delta.(i - 1) in
      let d1 = delta.(i) in
      if d0 *. d1 > 0.0
      then (
        let w1 = (2.0 *. h.(i)) +. h.(i - 1) in
        let w2 = h.(i) +. (2.0 *. h.(i - 1)) in
        slopes.(i) <- (w1 +. w2) /. ((w1 /. d0) +. (w2 /. d1)))
      else slopes.(i) <- 0.0
    done;
    let endpoint_slope ha hb da db =
      let s = ((((2.0 *. ha) +. hb) *. da) -. (ha *. db)) /. (ha +. hb) in
      if s *. da <= 0.0
      then 0.0
      else if da *. db <= 0.0 && Float.abs s > 3.0 *. Float.abs da
      then 3.0 *. da
      else s
    in
    slopes.(0) <- endpoint_slope h.(0) h.(1) delta.(0) delta.(1);
    slopes.(n - 1) <- endpoint_slope h.(n - 2) h.(n - 3) delta.(n - 2) delta.(n - 3);
    slopes)
;;

let eval_pchip ~(xs : float array) ~(ys : float array) ~(slopes : float array) x =
  let n = Array.length xs in
  if n = 0
  then 1.0
  else if n = 1 || x <= xs.(0)
  then ys.(0)
  else if x >= xs.(n - 1)
  then ys.(n - 1)
  else (
    let mutable lo = 0 in
    let mutable hi = n - 1 in
    while hi - lo > 1 do
      let mid = (lo + hi) lsr 1 in
      if xs.(mid) <= x then lo <- mid else hi <- mid
    done;
    let h = xs.(hi) -. xs.(lo) in
    let t = (x -. xs.(lo)) /. h in
    let t2 = t *. t in
    let t3 = t2 *. t in
    let h00 = (2.0 *. t3) -. (3.0 *. t2) +. 1.0 in
    let h10 = t3 -. (2.0 *. t2) +. t in
    let h01 = (-2.0 *. t3) +. (3.0 *. t2) in
    let h11 = t3 -. t2 in
    (h00 *. ys.(lo))
    +. (h10 *. h *. slopes.(lo))
    +. (h01 *. ys.(hi))
    +. (h11 *. h *. slopes.(hi)))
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
      let knots = extract_finite_knots ~sig_t_inf ~s0_grid ~ft_vals in
      let finish bands fell_back =
        let err = max_knot_err ~sig_t_inf ~knots bands in
        bands, { used_bands = Array.length bands; fell_back; max_abs_err = err }
      in
      if n_bands >= 3
      then (
        match fit_3band ~sig_t_inf ~knots with
        | Some b3 -> finish b3 false
        | None ->
          (match fit_2band ~sig_t_inf ~knots with
           | Some b2 -> finish b2 true
           | None -> finish one_band true))
      else (
        match fit_2band ~sig_t_inf ~knots with
        | Some b2 -> finish b2 false
        | None -> finish one_band true)))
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
      let others =
        Array.init
          (if is_sel.(k) then n_sel - 1 else n_sel)
          (let p = ref 0 in
           fun _ ->
             while sel.(!p) = k do
               incr p
             done;
             let idx = sel.(!p) in
             incr p;
             idx)
      in
      let n_o = Array.length others in
      let num_t = ref 0.0 in
      let num_c = ref 0.0 in
      let num_f = ref 0.0 in
      let num_el = ref 0.0 in
      let num_p1 = ref 0.0 in
      let den = ref 0.0 in
      let st_inf_k = sig_t_inf.(k) in
      let rec enum pos w_acc sig_acc =
        if pos >= n_o
        then (
          let s0_s = Float.max 1e-3 (sig_acc /. nk) in
          let ft_s = eval_f k Total s0_s in
          let phi_s = 1.0 /. Float.max 1e-30 ((ft_s *. st_inf_k) +. s0_s) in
          let wp = w_acc *. phi_s in
          den := !den +. wp;
          num_t := !num_t +. (wp *. ft_s);
          num_c := !num_c +. (wp *. eval_f k Capture s0_s);
          num_f := !num_f +. (wp *. eval_f k Fission s0_s);
          num_el := !num_el +. (wp *. eval_f k Elastic s0_s);
          num_p1 := !num_p1 +. (wp *. eval_f k P1_transport s0_s))
        else (
          let l = others.(pos) in
          let nl = densities.(l) in
          let bs = tables.(l) in
          for i = 0 to Array.length bs - 1 do
            let b = bs.(i) in
            enum (pos + 1) (w_acc *. b.prob) (sig_acc +. (nl *. b.sig_t))
          done)
      in
      enum 0 1.0 smooth_other;
      if !den > 0.0 && Float.is_finite !den
      then
        { ft = !num_t /. !den
        ; fc = !num_c /. !den
        ; ff = !num_f /. !den
        ; fel = !num_el /. !den
        ; fp1 = !num_p1 /. !den
        }
      else { ft = 1.0; fc = 1.0; ff = 1.0; fel = 1.0; fp1 = 1.0 }))
;;
