(* SPDX-License-Identifier: MIT *)

(** Multigroup relative covariances (bundle schema 2.0.0) from NJOY ERRORR tapes.

    Per nuclide, the reactions kept are, in matrix order: elastic (2), inelastic (4),
    (n,2n) (16), fission (18), capture (102), then nubar (452 when present, else prompt
    nubar 456), then the prompt fission spectrum ([Errorr.chi_mt] = 1018, from MF35/MT18).
    A reaction is present when its diagonal block is on a tape; every other reaction is
    dropped (and reported). The matrix [C] of order [N = R * G] (index [r * G + g], group
    0 = highest energy) is assembled from the diagonal blocks and the cross blocks between
    kept reactions (an ERRORR block of MT1 > MT also fills its mirror), symmetrized
    ([(C + C^T) / 2]), projected on the PSD cone by clipping the negative eigenvalues of a
    Householder tridiagonalization + symmetric QL decomposition, and factored by a
    lower-triangular [L] with [L L^T = C_clip]: the semi-definite Cholesky factor when it
    is accurate, else a QR-based one (see [factor_of_clip]). *)

open Atome_units
open Atome_endf
open Types
open Atome_error.Covariance
open Import
module F = Stdlib_upstream_compatible.Float_u

(* - constants section - *)

(** Canonical reaction MTs assembled before nubar (452/456) and chi (1018): elastic (2),
    inelastic (4), (n,2n) (16), fission (18), capture (102). *)
let primary_reactions = [ 2; 4; 16; 18; 102 ]

(* - types section - *)

type clip =
  { clipped : float array (** PSD, exactly symmetric, non-negative diagonal *)
  ; frobenius_rel : float (** [||C - C_clip||_F / ||C||_F], 0 when nothing clipped *)
  ; n_negative : int (** eigenvalues below minus the round-off threshold *)
  ; min_eigenvalue : float (** of the symmetrized input *)
  ; sqrt_factor : float array
  (** [B = V diag(sqrt(max(w, 0)))], row-major: [B B^T = C_clip] up to round-off *)
  }

type factor =
  { l : float array (** lower-triangular, row-major *)
  ; llt_max_abs_err : float (** [max |L L^T - C_clip|] *)
  ; cholesky : bool (** [false] when the QR fallback was used *)
  ; zero_pivots : int (** zero columns of the semi-definite Cholesky attempt *)
  }

type nuclide_report =
  { cov : nuclide_covariance
  ; dropped : int list (** present reactions not kept *)
  ; n_negative : int
  ; min_eigenvalue : float
  ; factor_cholesky : bool (** [false]: QR fallback, see [factor_of_clip] *)
  ; zero_pivots : int
  ; llt_max_abs_err : float
  }

(* - exceptions section - *)

exception Ql_failed of int

(* - internal helpers section - *)

(* Row-major n*n dense symmetric matrix operations. *)

(** Raises [Invalid_argument] unless [a] is a row-major [n * n] matrix: the guard every
    exported entry runs before its unchecked inner loops. *)
let check_square name (a : float array) n =
  if n < 0 || Array.length a <> n * n
  then invalid_arg (name ^ ": matrix length is not n * n")
;;

(** Symmetrizes [a] in place to [(a + a^T) / 2]. Checked [@zero_alloc]. *)
let[@zero_alloc] symmetrize_inplace (a : float array) n =
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller ran [check_square] guaranteeing [Array.length a = n * n]; loop bounds
     keep [0 <= i < j < n], so both [i * n + j] and [j * n + i] are in [[0, n * n - 1]]. *)
  for i = 0 to n - 1 do
    let ri = i * n in
    for j = i + 1 to n - 1 do
      let ij = ri + j in
      let ji = (j * n) + i in
      let v = 0.5 *. (Array.unsafe_get a ij +. Array.unsafe_get a ji) in
      Array.unsafe_set a ij v;
      Array.unsafe_set a ji v
    done
  done
;;

(* --------------------------------- UNSAFE --------------------------------- *)

(** [(A + A^T) / 2], returning a fresh symmetric matrix. *)
let symmetrize (a : float array) n =
  let s = Array.copy a in
  symmetrize_inplace s n;
  s
;;

let[@zero_alloc] frobenius_sq_u (a : float array) : float# =
  let mutable acc = F.of_float 0.0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Loop bounds [0 <= i <= Array.length a - 1]. *)
  for i = 0 to Array.length a - 1 do
    let v = F.of_float (Array.unsafe_get a i) in
    acc <- F.add acc (F.mul v v)
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  acc
;;

(** Householder tridiagonalization ([tred2]) + implicit symmetric QL with Wilkinson shifts
    ([tql2]) operating directly on a pre-symmetrized working buffer [z] (overwritten with
    eigenvectors [V]). *)
let sym_eigen_mut (z : float array) n =
  let d = Array.make n 0.0 in
  let e = Array.make n 0.0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller verified [n >= 2] and [Array.length z = n * n]; [d], [e], and [g_buf]
     have length [n], and [qt] has length [n * n]. All indices satisfy
     [0 <= i, j, k, l, m < n]. *)
  (* 1. Householder tridiagonalization (Wilkinson-Reinsch tred2, row-major contiguous). *)
  for i = n - 1 downto 1 do
    let l = i - 1 in
    let ri = i * n in
    let mutable scale = 0.0 in
    if l > 0
    then
      for k = 0 to l do
        scale <- scale +. Float.abs (Array.unsafe_get z (ri + k))
      done;
    if scale = 0.0
    then (
      Array.unsafe_set e i (Array.unsafe_get z (ri + l));
      Array.unsafe_set d i 0.0)
    else (
      let inv_scale = 1.0 /. scale in
      let mutable h = 0.0 in
      for k = 0 to l do
        let v = Array.unsafe_get z (ri + k) *. inv_scale in
        Array.unsafe_set z (ri + k) v;
        h <- h +. (v *. v)
      done;
      let f = Array.unsafe_get z (ri + l) in
      let g = if f >= 0.0 then -.Float.sqrt h else Float.sqrt h in
      Array.unsafe_set e i (scale *. g);
      h <- h -. (f *. g);
      Array.unsafe_set z (ri + l) (f -. g);
      (* p = A_{0..l, 0..l} u / h accumulated with unit-stride row reads only. *)
      for j = 0 to l do
        Array.unsafe_set e j 0.0
      done;
      for j = 0 to l do
        let rj = j * n in
        let uj = Array.unsafe_get z (ri + j) in
        Array.unsafe_set z (rj + i) (uj /. h);
        let mutable g_acc = 0.0 in
        for k = 0 to j - 1 do
          let zjk = Array.unsafe_get z (rj + k) in
          g_acc <- g_acc +. (zjk *. Array.unsafe_get z (ri + k));
          Array.unsafe_set e k (Array.unsafe_get e k +. (zjk *. uj))
        done;
        g_acc <- g_acc +. (Array.unsafe_get z (rj + j) *. uj);
        Array.unsafe_set e j (Array.unsafe_get e j +. g_acc)
      done;
      let mutable f_acc = 0.0 in
      for j = 0 to l do
        let ej = Array.unsafe_get e j /. h in
        Array.unsafe_set e j ej;
        f_acc <- f_acc +. (ej *. Array.unsafe_get z (ri + j))
      done;
      let hh = f_acc /. (h +. h) in
      for j = 0 to l do
        let uj = Array.unsafe_get z (ri + j) in
        let qj = Array.unsafe_get e j -. (hh *. uj) in
        Array.unsafe_set e j qj;
        let rj = j * n in
        for k = 0 to j do
          let uk = Array.unsafe_get z (ri + k) in
          let qk = Array.unsafe_get e k in
          let jk = rj + k in
          Array.unsafe_set z jk (Array.unsafe_get z jk -. (uj *. qk) -. (qj *. uk))
        done
      done;
      Array.unsafe_set d i h)
  done;
  Array.unsafe_set d 0 0.0;
  Array.unsafe_set e 0 0.0;
  (* 2. Accumulate orthogonal Householder transform Q in-place (contiguous rows). *)
  let g_buf = Array.make n 0.0 in
  for i = 0 to n - 1 do
    let l = i - 1 in
    let ri = i * n in
    if Array.unsafe_get d i <> 0.0
    then (
      for j = 0 to l do
        Array.unsafe_set g_buf j 0.0
      done;
      for k = 0 to l do
        let uk = Array.unsafe_get z (ri + k) in
        let rk = k * n in
        for j = 0 to l do
          Array.unsafe_set
            g_buf
            j
            (Array.unsafe_get g_buf j +. (uk *. Array.unsafe_get z (rk + j)))
        done
      done;
      for k = 0 to l do
        let ukh = Array.unsafe_get z ((k * n) + i) in
        let rk = k * n in
        for j = 0 to l do
          let kj = rk + j in
          Array.unsafe_set
            z
            kj
            (Array.unsafe_get z kj -. (ukh *. Array.unsafe_get g_buf j))
        done
      done);
    Array.unsafe_set d i (Array.unsafe_get z (ri + i));
    Array.unsafe_set z (ri + i) 1.0;
    for j = 0 to l do
      Array.unsafe_set z (ri + j) 0.0;
      Array.unsafe_set z ((j * n) + i) 0.0
    done
  done;
  (* Transpose Q -> Q^T so tql2 rotates contiguous rows instead of strided columns. *)
  let qt = Array.make (n * n) 0.0 in
  for i = 0 to n - 1 do
    let ri = i * n in
    for j = 0 to n - 1 do
      Array.unsafe_set qt ((j * n) + i) (Array.unsafe_get z (ri + j))
    done
  done;
  (* 3. Implicit symmetric QL algorithm with Wilkinson shifts (tql2). *)
  for i = 1 to n - 1 do
    Array.unsafe_set e (i - 1) (Array.unsafe_get e i)
  done;
  Array.unsafe_set e (n - 1) 0.0;
  for l = 0 to n - 1 do
    let mutable iter = 0 in
    let mutable done_l = false in
    while not done_l do
      let mutable m = l in
      let mutable found = false in
      while m < n - 1 && not found do
        let dd =
          Float.abs (Array.unsafe_get d m) +. Float.abs (Array.unsafe_get d (m + 1))
        in
        if Float.abs (Array.unsafe_get e m) +. dd = dd then found <- true else m <- m + 1
      done;
      if m = l
      then done_l <- true
      else (
        iter <- iter + 1;
        if iter > 60 then raise_notrace (Ql_failed n);
        let dl = Array.unsafe_get d l in
        let dl1 = Array.unsafe_get d (l + 1) in
        let el = Array.unsafe_get e l in
        let g0 = (dl1 -. dl) /. (2.0 *. el) in
        let r0 = Float.hypot g0 1.0 in
        let mutable g =
          Array.unsafe_get d m -. dl +. (el /. (g0 +. Float.copy_sign r0 g0))
        in
        let mutable s = 1.0 in
        let mutable c = 1.0 in
        let mutable p = 0.0 in
        let mutable broke = false in
        let mutable i = m - 1 in
        while i >= l && not broke do
          let ei = Array.unsafe_get e i in
          let f = s *. ei in
          let b = c *. ei in
          let r = Float.hypot f g in
          Array.unsafe_set e (i + 1) r;
          if r = 0.0
          then (
            Array.unsafe_set d (i + 1) (Array.unsafe_get d (i + 1) -. p);
            Array.unsafe_set e m 0.0;
            broke <- true)
          else (
            s <- f /. r;
            c <- g /. r;
            g <- Array.unsafe_get d (i + 1) -. p;
            let r2 = ((Array.unsafe_get d i -. g) *. s) +. (2.0 *. c *. b) in
            p <- s *. r2;
            Array.unsafe_set d (i + 1) (g +. p);
            g <- (c *. r2) -. b;
            let ri = i * n in
            let ri1 = ri + n in
            for k = 0 to n - 1 do
              let q_i = Array.unsafe_get qt (ri + k) in
              let q_i1 = Array.unsafe_get qt (ri1 + k) in
              Array.unsafe_set qt (ri1 + k) ((s *. q_i) +. (c *. q_i1));
              Array.unsafe_set qt (ri + k) ((c *. q_i) -. (s *. q_i1))
            done;
            i <- i - 1)
        done;
        if not broke
        then (
          Array.unsafe_set d l (Array.unsafe_get d l -. p);
          Array.unsafe_set e l g;
          Array.unsafe_set e m 0.0))
    done
  done;
  (* Transpose Q^T -> V (column k of V is eigenvector k). *)
  for i = 0 to n - 1 do
    let ri = i * n in
    for j = 0 to n - 1 do
      Array.unsafe_set z ((j * n) + i) (Array.unsafe_get qt (ri + j))
    done
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  d, z
;;

(** [max |(L L^T)_ij - C_ij|] over the lower triangle as an unboxed float. Checked
    [@zero_alloc]. *)
let[@zero_alloc] max_abs_llt_error_u (l : float array) (c : float array) n : float# =
  let mutable e = F.of_float 0.0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller ran [check_square] on both [l] and [c] for order [n]; loop bounds keep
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
      (* [F.max] propagates NaN: a NaN residual must fail the factor gate. *)
      e <- F.max e d
    done
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  e
;;

let[@zero_alloc] max_diagonal_u (c : float array) n : float# =
  let mutable m = F.of_float 0.0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller ran [check_square] on [c] for order [n]; [0 <= i < n]. *)
  for i = 0 to n - 1 do
    (* [F.max] propagates NaN, as [Float.max] did before the unboxed rewrite. *)
    m <- F.max m (F.of_float (Array.unsafe_get c ((i * n) + i)))
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  m
;;

(** Matrix order of the present reactions (see the module documentation). *)
let reaction_order (present : int list) =
  let has mt = List.mem mt present in
  List.filter has primary_reactions
  @ (if has 452 then [ 452 ] else if has 456 then [ 456 ] else [])
  @ if has Errorr.chi_mt then [ Errorr.chi_mt ] else []
;;

let transpose (m : float array) g =
  let out = Array.make (g * g) 0.0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller passes [g * g] block [m] and [out] has length [g * g]; loop bounds
     keep [0 <= i, j < g]. *)
  for i = 0 to g - 1 do
    let ri = i * g in
    for j = 0 to g - 1 do
      Array.unsafe_set out (ri + j) (Array.unsafe_get m ((j * g) + i))
    done
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  out
;;

let int_list_to_string l = "[" ^ String.concat "; " (List.map string_of_int l) ^ "]"

(** Logs one ERRORR parser note: individually skipped other-material partners and unused
    sections are routine (their count is logged at info per tape); an MF35 partner that is
    not the MT18 fission spectrum is worth an info line of its own. *)
let log_tape_warning ~log ~path (w : Errorr.warning) =
  match w with
  | Skipped_partner { mat; mf; mt; mat1; mt1; reason = Other_material } ->
    [%log.t.debug
      log
        "ERRORR partner skipped (other material)"
        ~tape:(path : string)
        (mat : int)
        (mf : int)
        (mt : int)
        (mat1 : int)
        (mt1 : int)]
  | Skipped_partner { mat; mf; mt; mat1; mt1; reason = Not_fission_spectrum } ->
    [%log.t.info
      log
        "ERRORR MF35 partner skipped (not a fission spectrum)"
        ~tape:(path : string)
        (mat : int)
        (mf : int)
        (mt : int)
        (mat1 : int)
        (mt1 : int)]
  | Section_skipped { mat; mf; mt } ->
    [%log.t.debug
      log
        "ERRORR section skipped (not used by Atome)"
        ~tape:(path : string)
        (mat : int)
        (mf : int)
        (mt : int)]
;;

(* - functions section - *)

(** Frobenius norm [sqrt(sum_ij a_ij^2)] evaluated with unboxed [float#] accumulation. *)
let frobenius (a : float array) = F.to_float (F.sqrt (frobenius_sq_u a))

(** Symmetric eigendecomposition [A = V diag(w) V^T] via [tred2] + [tql2] on
    [(a0 + a0^T)/2]. *)
let sym_eigen (a0 : float array) n =
  check_square "Covariance.sym_eigen" a0 n;
  if n = 0
  then [||], [||]
  else if n = 1
  then [| a0.(0) |], [| 1.0 |]
  else (
    try sym_eigen_mut (symmetrize a0 n) n with
    | Ql_failed m ->
      failwith
        (Printf.sprintf
           "Covariance.sym_eigen: QL iteration did not converge (order %d)"
           m))
;;

(** Projection of [(C + C^T) / 2] on the PSD cone: negative eigenvalues are zeroed and
    [C_clip = V diag(max(w, 0)) V^T]. Eigenvalues within round-off ([n * eps * max|w|]) of
    zero do not trigger clipping when the diagonal is non-negative. *)
let psd_clip (c : float array) n =
  check_square "Covariance.psd_clip" c n;
  let cs = symmetrize c n in
  (* Optimization: psd_clip mutates [Array.copy cs] via [sym_eigen_mut] directly instead
     of re-running [symmetrize] a second time before eigendecomposition. *)
  let w, v = if n <= 1 then sym_eigen cs n else sym_eigen_mut (Array.copy cs) n in
  let max_abs = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0.0 w in
  let tol = float_of_int (max n 1) *. epsilon_float *. max_abs in
  let min_eigenvalue = Array.fold_left Float.min Float.infinity w in
  let significant_negative = Array.exists (fun x -> x < -.tol) w in
  let mutable diag_ok = true in
  let wp = Array.map (fun x -> if x > 0.0 then x else 0.0) w in
  let sqrt_wp = Array.map Float.sqrt wp in
  (* Reuse eigenvector buffer [v] in place as [sqrt_factor = V diag(sqrt(max(w, 0)))]. *)
  let sqrt_factor = v in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: [check_square] verified [Array.length cs = n * n]; [sqrt_factor] has length
     [n * n], and [sqrt_wp] has length [n]. *)
  for i = 0 to n - 1 do
    if Array.unsafe_get cs ((i * n) + i) < 0.0 then diag_ok <- false
  done;
  for i = 0 to n - 1 do
    let ri = i * n in
    for k = 0 to n - 1 do
      let idx = ri + k in
      Array.unsafe_set
        sqrt_factor
        idx
        (Array.unsafe_get sqrt_factor idx *. Array.unsafe_get sqrt_wp k)
    done
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  if (not significant_negative) && diag_ok
  then { clipped = cs; frobenius_rel = 0.0; n_negative = 0; min_eigenvalue; sqrt_factor }
  else (
    let out = Array.make (n * n) 0.0 in
    let mutable diff = 0.0 in
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [cs], [sqrt_factor], and [out] all have length [n * n]; loop indices
       satisfy [0 <= i, j, k < n] and [0 <= k < n * n]. *)
    for i = 0 to n - 1 do
      let ri = i * n in
      for j = i to n - 1 do
        let rj = j * n in
        let mutable s = 0.0 in
        for k = 0 to n - 1 do
          s
          <- s
             +. (Array.unsafe_get sqrt_factor (ri + k)
                 *. Array.unsafe_get sqrt_factor (rj + k))
        done;
        Array.unsafe_set out (ri + j) s;
        Array.unsafe_set out (rj + i) s
      done
    done;
    for k = 0 to (n * n) - 1 do
      let d = Array.unsafe_get cs k -. Array.unsafe_get out k in
      diff <- diff +. (d *. d)
    done;
    (* ------------------------------- UNSAFE ------------------------------- *)
    let norm_c = frobenius cs in
    { clipped = out
    ; frobenius_rel = (if norm_c > 0.0 then Float.sqrt diff /. norm_c else 0.0)
    ; n_negative = Array.fold_left (fun acc x -> if x < -.tol then acc + 1 else acc) 0 w
    ; min_eigenvalue
    ; sqrt_factor
    })
;;

(* Cholesky and Householder LQ factoring *)

(** Lower-triangular semi-definite Cholesky factor of the symmetric PSD [c]: a pivot not
    above [rel_pivot_tol * max diagonal] gives a zero column. Returns [L] (row-major) and
    the number of zero columns. *)
let semidefinite_cholesky ?(rel_pivot_tol = 1e-12) (c : float array) n =
  check_square "Covariance.semidefinite_cholesky" c n;
  let l = Array.make (n * n) 0.0 in
  let mutable max_diag = 0.0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: [check_square] guarantees [Array.length c = n * n] and [l] has length
     [n * n]; all row/column indices [i, j, k] stay in [[0, n - 1]]. *)
  for i = 0 to n - 1 do
    max_diag <- Float.max max_diag (Array.unsafe_get c ((i * n) + i))
  done;
  let tol = rel_pivot_tol *. max_diag in
  let mutable zero_columns = 0 in
  for j = 0 to n - 1 do
    let rj = j * n in
    let mutable d = Array.unsafe_get c (rj + j) in
    for k = 0 to j - 1 do
      let x = Array.unsafe_get l (rj + k) in
      d <- d -. (x *. x)
    done;
    if d > tol
    then (
      let ljj = Float.sqrt d in
      Array.unsafe_set l (rj + j) ljj;
      for i = j + 1 to n - 1 do
        let ri = i * n in
        let mutable s = Array.unsafe_get c (ri + j) in
        for k = 0 to j - 1 do
          s <- s -. (Array.unsafe_get l (ri + k) *. Array.unsafe_get l (rj + k))
        done;
        Array.unsafe_set l (ri + j) (s /. ljj)
      done)
    else zero_columns <- zero_columns + 1
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  l, zero_columns
;;

(** Lower-triangular [L] with [L L^T = B B^T] for a square row-major [b]: computed via
    right Householder LQ decomposition of [B] ([B = L Q], columns of [L] sign-flipped to a
    non-negative diagonal). Every inner loop runs at unit stride over contiguous rows of
    [B] with zero transpose, and stays backward stable regardless of rank. *)
let lower_factor_of_square_root (b : float array) n =
  check_square "Covariance.lower_factor_of_square_root" b n;
  let l = Array.copy b in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: [check_square] guarantees [Array.length l = Array.length b = n * n]; loop
     bounds keep [0 <= k, i, j < n]. *)
  for k = 0 to n - 1 do
    let rk = k * n in
    let mutable norm2 = 0.0 in
    for j = k to n - 1 do
      let x = Array.unsafe_get l (rk + j) in
      norm2 <- norm2 +. (x *. x)
    done;
    if norm2 > 0.0
    then (
      let bkk = Array.unsafe_get l (rk + k) in
      let norm = Float.sqrt norm2 in
      let alpha = if bkk > 0.0 then -.norm else norm in
      let vk = bkk -. alpha in
      let vnorm2 = norm2 -. (bkk *. bkk) +. (vk *. vk) in
      if vnorm2 > 0.0
      then (
        let two_over_vnorm2 = 2.0 /. vnorm2 in
        for i = k + 1 to n - 1 do
          let ri = i * n in
          let mutable dot = vk *. Array.unsafe_get l (ri + k) in
          for j = k + 1 to n - 1 do
            dot <- dot +. (Array.unsafe_get l (rk + j) *. Array.unsafe_get l (ri + j))
          done;
          let f = two_over_vnorm2 *. dot in
          Array.unsafe_set l (ri + k) (Array.unsafe_get l (ri + k) -. (f *. vk));
          for j = k + 1 to n - 1 do
            let ij = ri + j in
            Array.unsafe_set
              l
              ij
              (Array.unsafe_get l ij -. (f *. Array.unsafe_get l (rk + j)))
          done
        done);
      Array.unsafe_set l (rk + k) alpha;
      for j = k + 1 to n - 1 do
        Array.unsafe_set l (rk + j) 0.0
      done)
  done;
  for j = 0 to n - 1 do
    if Array.unsafe_get l ((j * n) + j) < 0.0
    then
      for i = j to n - 1 do
        let ij = (i * n) + j in
        Array.unsafe_set l ij (-.Array.unsafe_get l ij)
      done
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  l
;;

(** [max |(L L^T)_ij - C_ij|] over the lower triangle (both are symmetric). *)
let max_abs_llt_error (l : float array) (c : float array) n =
  check_square "Covariance.max_abs_llt_error" l n;
  check_square "Covariance.max_abs_llt_error" c n;
  F.to_float (max_abs_llt_error_u l c n)
;;

let max_diagonal (c : float array) n =
  check_square "Covariance.max_diagonal" c n;
  F.to_float (max_diagonal_u c n)
;;

(** Lower-triangular factor of [cl.clipped]: the semi-definite Cholesky factor
    ([rel_pivot_tol] = 1e-12) when it reproduces [C_clip] within [1e-12 * max diagonal].
    Without pivoting, that factorization amplifies round-off through the tiny pivots of
    the rank-deficient matrices the clip produces (on NJOY's U-238 reference tapes of test
    15 it misses [C_clip] by 2e-5 for variances near 1e-3); [L] then comes from
    [lower_factor_of_square_root cl.sqrt_factor] instead. *)
let factor_of_clip ?(rel_pivot_tol = 1e-12) (cl : clip) n =
  check_square "Covariance.factor_of_clip" cl.clipped n;
  let max_diag = max_diagonal cl.clipped n in
  let l, zero_pivots = semidefinite_cholesky ~rel_pivot_tol cl.clipped n in
  let err = max_abs_llt_error l cl.clipped n in
  if err <= 1e-12 *. max_diag
  then { l; llt_max_abs_err = err; cholesky = true; zero_pivots }
  else (
    let l_qr = lower_factor_of_square_root cl.sqrt_factor n in
    let err_qr = max_abs_llt_error l_qr cl.clipped n in
    if err_qr < err
    then { l = l_qr; llt_max_abs_err = err_qr; cholesky = false; zero_pivots }
    else { l; llt_max_abs_err = err; cholesky = true; zero_pivots })
;;

(* ERRORR covariance assembly *)

(* Pre-assembled per-nuclide covariance matrix ready for parallel PSD clip & factoring.
   All fields are immutable so [Par.map] can distribute [O(N^3)] eigen/factor work across
   OxCaml domains with static mode safety. *)
type prepared_nuclide =
  { p_zai : Nuclide_id.t
  ; p_zai_i : int
  ; p_kept : int iarray
  ; p_g : int
  ; p_c : float iarray
  ; p_dropped : int list
  }

let prepare_nuclide ~zai ~(energy_bounds_ev : float array) tapes
  : (prepared_nuclide option * int list, Atome_error.Covariance.t) result
  =
  let g = Array.length energy_bounds_ev - 1 in
  let zai_i = Nuclide_id.to_int zai in
  let grid_error =
    List.find_map
      (fun (path, (t : Errorr.tape)) ->
        if t.num_groups <> g
        then Some (Ngn_mismatch { path; zai = zai_i; got = t.num_groups; expected = g })
        else (
          let mutable bad = None in
          for k = g downto 0 do
            let e0 = energy_bounds_ev.(k) in
            let ek = t.energy_bounds_ev.(k) in
            if Float.abs (ek -. e0) > 1e-4 *. Float.max 1e-12 (Float.abs e0)
            then
              bad
              <- Some
                   (Energy_bound_mismatch
                      { path
                      ; zai = zai_i
                      ; idx = k
                      ; got_ev = F.of_float ek
                      ; expected_ev = F.of_float e0
                      })
          done;
          bad))
      tapes
  in
  match grid_error with
  | Some e -> Error e
  | None ->
    (* Canonical blocks (a, b) with a <= b, rows = groups of a, columns = groups of b. *)
    let tbl : (int * int, float array) Hashtbl.t = Hashtbl.create 64 in
    let dup =
      List.find_map
        (fun (path, (t : Errorr.tape)) ->
          List.find_map
            (fun (b : Errorr.cov_block) ->
              let key, m =
                if b.mt <= b.mt1
                then (b.mt, b.mt1), b.matrix
                else (b.mt1, b.mt), transpose b.matrix g
              in
              if Hashtbl.mem tbl key
              then
                Some
                  (Duplicate_cov_block { path; zai = zai_i; mt1 = fst key; mt2 = snd key })
              else if Array.exists
                        (fun x -> not (x > Float.neg_infinity && x < Float.infinity))
                        m
              then
                Some
                  (Non_finite_cov_block
                     { path; zai = zai_i; mt1 = fst key; mt2 = snd key })
              else (
                Hashtbl.replace tbl key m;
                None))
            t.blocks)
        tapes
    in
    (match dup with
     | Some e -> Error e
     | None ->
       let present =
         Hashtbl.fold (fun (a, b) _ acc -> if a = b then a :: acc else acc) tbl []
         |> List.sort_uniq compare
       in
       let kept = reaction_order present in
       let dropped = List.filter (fun mt -> not (List.mem mt kept)) present in
       (match kept with
        | [] -> Ok (None, dropped)
        | _ ->
          let r = List.length kept in
          let n = r * g in
          let kept_arr = Array.of_list kept in
          let index mt =
            let rec find i =
              if i >= r then None else if kept_arr.(i) = mt then Some i else find (i + 1)
            in
            find 0
          in
          let c = Array.make (n * n) 0.0 in
          Hashtbl.iter
            (fun (a, b) m ->
              match index a, index b with
              | Some ra, Some rb ->
                for g1 = 0 to g - 1 do
                  for g2 = 0 to g - 1 do
                    let x = m.((g1 * g) + g2) in
                    let i = (ra * g) + g1 in
                    let j = (rb * g) + g2 in
                    c.((i * n) + j) <- x;
                    if ra <> rb then c.((j * n) + i) <- x
                  done
                done
              | _ -> ())
            tbl;
          symmetrize_inplace c n;
          let mutable max_diag = 0.0 in
          for i = 0 to n - 1 do
            max_diag <- Float.max max_diag (Float.abs c.((i * n) + i))
          done;
          let mutable neg = None in
          for i = n - 1 downto 0 do
            let d = c.((i * n) + i) in
            if d < -1e-9 *. max_diag then neg <- Some (i, d)
          done;
          (match neg with
           | Some (i, d) ->
             Error
               (Negative_relative_variance
                  { zai = zai_i
                  ; variance = F.of_float d
                  ; mt = kept_arr.(i / g)
                  ; group = i mod g
                  ; max_diag = F.of_float max_diag
                  })
           | None ->
             Ok
               ( Some
                   { p_zai = zai
                   ; p_zai_i = zai_i
                   ; p_kept = Iarray.of_array kept_arr
                   ; p_g = g
                   ; p_c = Iarray.of_array c
                   ; p_dropped = dropped
                   }
               , dropped ))))
;;

let factor_prepared (p : prepared_nuclide)
  : (nuclide_report, Atome_error.Covariance.t) result
  =
  let kept_arr = Iarray.to_array p.p_kept in
  let n = Array.length kept_arr * p.p_g in
  let c = Iarray.to_array p.p_c in
  try
    let cl = psd_clip c n in
    let f = factor_of_clip cl n in
    let clip_max_diag = max_diagonal cl.clipped n in
    if not (f.llt_max_abs_err <= 1e-10 *. clip_max_diag)
    then
      Error
        (Factor_residual_too_large
           { zai = p.p_zai_i
           ; max_err = F.of_float f.llt_max_abs_err
           ; max_diag = F.of_float clip_max_diag
           })
    else
      Ok
        { cov =
            { zai = p.p_zai
            ; reactions = kept_arr
            ; n_groups = p.p_g
            ; rel_cov = cl.clipped
            ; factor = f.l
            ; clip_frobenius_rel = cl.frobenius_rel
            }
        ; dropped = p.p_dropped
        ; n_negative = cl.n_negative
        ; min_eigenvalue = cl.min_eigenvalue
        ; factor_cholesky = f.cholesky
        ; zero_pivots = f.zero_pivots
        ; llt_max_abs_err = f.llt_max_abs_err
        }
  with
  | Ql_failed ord -> Error (Ql_did_not_converge ord)
;;

(** The covariance of nuclide [zai] from its ERRORR tapes [(path, tape)]: [Ok None] when
    no kept reaction is present. [energy_bounds_ev] are the bundle bounds (descending). *)
let assemble_nuclide ~zai ~(energy_bounds_ev : float array) tapes =
  match prepare_nuclide ~zai ~energy_bounds_ev tapes with
  | Error _ as e -> e
  | Ok (None, dropped) -> Ok (None, dropped)
  | Ok (Some p, dropped) ->
    (match factor_prepared p with
     | Error _ as e -> e
     | Ok rep -> Ok (Some rep, dropped))
;;

(** Covariances of the bundle nuclides [nuclide_zais] from parsed ERRORR tapes
    [(path, tape)], in ascending ZAI. The ZAI of a tape is its ZA with the LISO that
    [mat_liso] (MAT -> LISO, as for the GENDF tapes) gives its MAT, 0 by default. Skipped
    blocks, dropped reactions and the clip / factor statistics go to [log] as structured
    entries (warn when the PSD clip changed the matrix or no covariance is written). *)
let covariances_of_tapes
  ?(log = Atome_log.noop)
  ~(energy_bounds_ev : float array)
  ~(nuclide_zais : int list)
  ?(mat_liso = [])
  (tapes : (string * Errorr.tape) list)
  : (nuclide_covariance array, Atome_error.Covariance.t) result
  =
  let by_zai : (int, Nuclide_id.t * (string * Errorr.tape) list) Hashtbl.t =
    Hashtbl.create 16
  in
  let rec collect_tapes = function
    | [] -> Ok ()
    | (path, (t : Errorr.tape)) :: rest ->
      let liso = Option.value (List.assoc_opt t.mat mat_liso) ~default:0 in
      (match Endf_record.za_liso_to_nuclide_id ~za:t.za ~liso with
       | Error cause -> Error (Tape_endf_error { path; cause })
       | Ok zai ->
         let z = Nuclide_id.to_int zai in
         if not (List.mem z nuclide_zais)
         then Error (Unknown_bundle_nuclide { path; zai = z; za = t.za; mat = t.mat })
         else (
           List.iter (log_tape_warning ~log ~path) t.warnings;
           if t.other_material_blocks > 0
           then
             [%log.t.info
               log
                 "ERRORR other-material partner blocks ignored"
                 ~tape:(path : string)
                 ~mat:(t.mat : int)
                 ~blocks:(t.other_material_blocks : int)];
           let prev =
             match Hashtbl.find_opt by_zai z with
             | Some (_, l) -> l
             | None -> []
           in
           Hashtbl.replace by_zai z (zai, (path, t) :: prev);
           collect_tapes rest))
  in
  match collect_tapes tapes with
  | Error _ as e -> e
  | Ok () ->
    let zais = Hashtbl.fold (fun z _ acc -> z :: acc) by_zai [] |> List.sort compare in
    let rec prepare_all acc = function
      | [] -> Ok (List.rev acc)
      | z :: rest ->
        let zai, ts_rev = Hashtbl.find by_zai z in
        (match prepare_nuclide ~zai ~energy_bounds_ev (List.rev ts_rev) with
         | Error _ as e -> e
         | Ok (p_opt, dropped) -> prepare_all ((z, p_opt, dropped) :: acc) rest)
    in
    (match prepare_all [] zais with
     | Error _ as e -> e
     | Ok prepared ->
       let to_factor = List.filter_map (fun (_, p_opt, _) -> p_opt) prepared in
       let factored = Par.map factor_prepared (Iarray.of_list to_factor) in
       let rec loop fi acc = function
         | [] -> Ok (Array.of_list (List.rev acc))
         | (z, None, dropped) :: rest ->
           let present_mts = int_list_to_string dropped in
           [%log.t.warn
             log
               "no covariance written: no supported reaction in the ERRORR tapes"
               ~zai:(z : int)
               (present_mts : string)];
           loop fi acc rest
         | (z, Some _, _) :: rest ->
           (match factored.(fi) with
            | Error exn -> raise exn
            | Ok (Error e) -> Error e
            | Ok (Ok rep) ->
              let reactions = int_list_to_string (Array.to_list rep.cov.reactions) in
              let groups = rep.cov.n_groups in
              let order = Array.length rep.cov.reactions * groups in
              let dropped_mts = int_list_to_string rep.dropped in
              let n_negative = rep.n_negative in
              let min_eigenvalue = rep.min_eigenvalue in
              let frobenius_rel = rep.cov.clip_frobenius_rel in
              let factor =
                if rep.factor_cholesky
                then "semidefinite_cholesky"
                else "qr_of_eigen_sqrt"
              in
              let zero_pivots = rep.zero_pivots in
              let llt_max_abs_err = rep.llt_max_abs_err in
              if n_negative > 0
              then
                [%log.t.warn
                  log
                    "covariance assembled with PSD clip"
                    ~zai:(z : int)
                    (reactions : string)
                    (groups : int)
                    (order : int)
                    (dropped_mts : string)
                    (n_negative : int)
                    (min_eigenvalue : float)
                    (frobenius_rel : float)
                    (factor : string)
                    (zero_pivots : int)
                    (llt_max_abs_err : float)]
              else
                [%log.t.info
                  log
                    "covariance assembled"
                    ~zai:(z : int)
                    (reactions : string)
                    (groups : int)
                    (order : int)
                    (dropped_mts : string)
                    (factor : string)
                    (zero_pivots : int)
                    (llt_max_abs_err : float)];
              loop (fi + 1) (rep.cov :: acc) rest)
       in
       loop 0 [] prepared)
;;

(** [covariances_of_tapes] of the ERRORR tapes at [paths] (parse errors name the file).
    Independent ERRORR tapes are parsed in parallel across OxCaml domains and replayed in
    deterministic input order. *)
let covariances_of_files
  ?log
  ~energy_bounds_ev
  ~nuclide_zais
  ?mat_liso
  (paths : string list)
  =
  let outcomes = Par.map Errorr.parse_file (Iarray.of_list paths) in
  let rec collect i acc = function
    | [] -> Ok (List.rev acc)
    | p :: rest ->
      (match outcomes.(i) with
       | Error exn -> raise exn
       | Ok (Error cause) -> Error (Tape_parse_error { path = p; cause })
       | Ok (Ok t) -> collect (i + 1) ((p, t) :: acc) rest)
  in
  match collect 0 [] paths with
  | Error _ as e -> e
  | Ok tapes -> covariances_of_tapes ?log ~energy_bounds_ev ~nuclide_zais ?mat_liso tapes
;;

(** Attaches [/uq/covariances] (and compatible [pin_form_factors] when [base] carries
    none) from [cov_source] onto [base], upgrading the bundle to Schema 2.0.0 without
    modifying any cross-section, branch, or SPH dataset of [base]. *)
let attach_covariances ~(base : Types.bundle) ~(cov_source : Types.bundle)
  : (Types.bundle, Atome_error.Covariance.t) result
  =
  if Array.length cov_source.covariances = 0
  then Error Attach_empty_source
  else (
    let eb_base = base.meta.energy_bounds_ev in
    let eb_cov = cov_source.meta.energy_bounds_ev in
    let g_base = Array.length eb_base - 1 in
    let g_cov = Array.length eb_cov - 1 in
    if g_base <= 0 || g_base <> g_cov
    then Error (Attach_group_count_mismatch { base_groups = g_base; cov_groups = g_cov })
    else (
      let rec check_bounds i =
        if i >= Array.length eb_base
        then Ok ()
        else (
          let a = Units.to_float eb_base.(i) in
          let b = Units.to_float eb_cov.(i) in
          let scale = Float.max 1e-30 (Float.max (Float.abs a) (Float.abs b)) in
          if Float.abs (a -. b) <= 1e-6 *. scale
          then check_bounds (i + 1)
          else
            Error
              (Attach_energy_bound_mismatch
                 { idx = i; base_ev = F.of_float a; cov_ev = F.of_float b }))
      in
      match check_bounds 0 with
      | Error _ as e -> e
      | Ok () ->
        let base_zais =
          Array.to_list base.nuclides
          |> List.map (fun (n : Types.nuclide_data) -> Nuclide_id.to_int n.zai)
        in
        let rec check_covs i =
          if i >= Array.length cov_source.covariances
          then Ok ()
          else (
            let c = cov_source.covariances.(i) in
            let z = Nuclide_id.to_int c.zai in
            if c.n_groups <> g_base
            then
              Error
                (Attach_cov_group_mismatch
                   { zai = z; got = c.n_groups; expected = g_base })
            else if not (List.mem z base_zais)
            then Error (Attach_unknown_zai z)
            else check_covs (i + 1))
        in
        (match check_covs 0 with
         | Error _ as e -> e
         | Ok () ->
           let covs = Array.copy cov_source.covariances in
           Array.sort
             (fun (a : Types.nuclide_covariance) (b : Types.nuclide_covariance) ->
               compare (Nuclide_id.to_int a.zai) (Nuclide_id.to_int b.zai))
             covs;
           let copied_pins =
             Array.length base.pin_form_factors = 0
             && Array.length cov_source.pin_form_factors > 0
           in
           let pin_form_factors =
             if copied_pins
             then
               Array.to_list cov_source.pin_form_factors
               |> List.filter (fun (reg_id, _) ->
                 Array.exists (String.equal reg_id) base.meta.region_ids)
               |> Array.of_list
             else base.pin_form_factors
           in
           let lib_id =
             let id = base.meta.library_id in
             if Checks.contains_substring ~haystack:id ~needle:"+COV"
                || Checks.contains_substring ~haystack:id ~needle:"-COV"
             then id
             else id ^ "+COV"
           in
           let openmc_version =
             let v = String.trim base.meta.openmc_version in
             if Array.length pin_form_factors > Array.length base.pin_form_factors
                && (v = "" || String.equal (String.lowercase_ascii v) "none")
             then cov_source.meta.openmc_version
             else base.meta.openmc_version
           in
           Ok
             { base with
               meta = { base.meta with library_id = lib_id; openmc_version }
             ; pin_form_factors
             ; covariances = covs
             })))
;;
