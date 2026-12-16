open Atome_units
open Atome_endf
open Types

(** Multigroup relative covariances (bundle schema 2.0.0) from NJOY ERRORR tapes.

    Per nuclide, the reactions kept are, in matrix order: elastic (2), inelastic (4),
    (n,2n) (16), fission (18), capture (102), then nubar (452 when present, else prompt
    nubar 456), then the prompt fission spectrum ([Errorr.chi_mt] = 1018, from MF35/MT18).
    A reaction is present when its diagonal block is on a tape; every other reaction is
    dropped (and reported). The matrix [C] of order [N = R * G] (index [r * G + g], group
    0 = highest energy) is assembled from the diagonal blocks and the cross blocks between
    kept reactions (an ERRORR block of MT1 > MT also fills its mirror), symmetrized
    ([(C + C^T) / 2]), projected on the PSD cone by clipping the negative eigenvalues of a
    cyclic Jacobi decomposition, and factored by a lower-triangular [L] with
    [L L^T = C_clip]: the semi-definite Cholesky factor when it is accurate, else a
    QR-based one (see [factor_of_clip]). *)

let primary_reactions = [ 2; 4; 16; 18; 102 ]

(** {1 Dense symmetric linear algebra (row-major [n * n] float arrays)} *)

(** [(A + A^T) / 2], exactly symmetric. *)
let symmetrize (a : float array) n =
  let s = Array.copy a in
  for i = 0 to n - 1 do
    for j = i + 1 to n - 1 do
      let v = 0.5 *. (a.((i * n) + j) +. a.((j * n) + i)) in
      s.((i * n) + j) <- v;
      s.((j * n) + i) <- v
    done
  done;
  s
;;

let frobenius (a : float array) =
  Float.sqrt (Array.fold_left (fun acc v -> acc +. (v *. v)) 0.0 a)
;;

(** Householder tridiagonalization ([tred2]) + implicit symmetric QL with Wilkinson shifts
    ([tql2]) of the symmetric matrix [a0] (symmetrized first). Returns [(w, v)] with
    [A = V diag(w) V^T]: eigenvector [k] is column [k] of the row-major [v]
    ([v.(i * n + k)]). O(n^3) total with contiguous row-major inner loops, replacing the
    strided cyclic Jacobi sweeps so large 1968-group covariance matrices stay tractable. *)
let sym_eigen (a0 : float array) n =
  if n < 0 || Array.length a0 <> n * n
  then invalid_arg "Covariance.sym_eigen: matrix length is not n * n";
  if n = 0
  then [||], [||]
  else if n = 1
  then [| a0.(0) |], [| 1.0 |]
  else (
    let z = symmetrize a0 n in
    let d = Array.make n 0.0 in
    let e = Array.make n 0.0 in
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
          if Float.abs (Array.unsafe_get e m) +. dd = dd
          then found <- true
          else m <- m + 1
        done;
        if m = l
        then done_l <- true
        else (
          iter <- iter + 1;
          if iter > 60 then failwith "Covariance.sym_eigen: QL iteration did not converge";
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
    d, z)
;;

(** Legacy name retained for callers and tests; delegates to [sym_eigen] (Householder
    tridiagonalization + implicit symmetric QL). *)
let jacobi_eigen ?max_sweeps:_ (a0 : float array) n = sym_eigen a0 n

type clip =
  { clipped : float array (** PSD, exactly symmetric, non-negative diagonal *)
  ; frobenius_rel : float (** [||C - C_clip||_F / ||C||_F], 0 when nothing clipped *)
  ; n_negative : int (** eigenvalues below minus the round-off threshold *)
  ; min_eigenvalue : float (** of the symmetrized input *)
  ; sqrt_factor : float array
  (** [B = V diag(sqrt(max(w, 0)))], row-major: [B B^T = C_clip] up to round-off *)
  }

(** Projection of [(C + C^T) / 2] on the PSD cone: its eigenvalues below zero are set to
    zero and [C_clip = V diag(max(w, 0)) V^T]. Eigenvalues within the Jacobi round-off
    ([n * eps * max|w|]) of zero do not count as negative: a PSD input (with a
    non-negative diagonal) comes back unchanged. *)
let psd_clip (c : float array) n =
  let cs = symmetrize c n in
  let w, v = jacobi_eigen cs n in
  let max_abs = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0.0 w in
  let tol = float_of_int (max n 1) *. epsilon_float *. max_abs in
  let min_eigenvalue = Array.fold_left Float.min Float.infinity w in
  let significant_negative = Array.exists (fun x -> x < -.tol) w in
  let diag_ok =
    let ok = ref true in
    for i = 0 to n - 1 do
      if cs.((i * n) + i) < 0.0 then ok := false
    done;
    !ok
  in
  let wp = Array.map (fun x -> if x > 0.0 then x else 0.0) w in
  let sqrt_wp = Array.map Float.sqrt wp in
  let sqrt_factor = Array.make (n * n) 0.0 in
  for i = 0 to n - 1 do
    let ri = i * n in
    for k = 0 to n - 1 do
      Array.unsafe_set
        sqrt_factor
        (ri + k)
        (Array.unsafe_get v (ri + k) *. Array.unsafe_get sqrt_wp k)
    done
  done;
  if (not significant_negative) && diag_ok
  then { clipped = cs; frobenius_rel = 0.0; n_negative = 0; min_eigenvalue; sqrt_factor }
  else (
    let out = Array.make (n * n) 0.0 in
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
    let norm_c = frobenius cs in
    let diff = ref 0.0 in
    Array.iteri
      (fun k x ->
        let d = x -. out.(k) in
        diff := !diff +. (d *. d))
      cs;
    { clipped = out
    ; frobenius_rel = (if norm_c > 0.0 then Float.sqrt !diff /. norm_c else 0.0)
    ; n_negative = Array.fold_left (fun acc x -> if x < -.tol then acc + 1 else acc) 0 w
    ; min_eigenvalue
    ; sqrt_factor
    })
;;

(** Lower-triangular semi-definite Cholesky factor of the symmetric PSD [c]: a pivot not
    above [rel_pivot_tol * max diagonal] gives a zero column. Returns [L] (row-major) and
    the number of zero columns. *)
let semidefinite_cholesky ?(rel_pivot_tol = 1e-12) (c : float array) n =
  let l = Array.make (n * n) 0.0 in
  let max_diag = ref 0.0 in
  for i = 0 to n - 1 do
    max_diag := Float.max !max_diag c.((i * n) + i)
  done;
  let tol = rel_pivot_tol *. !max_diag in
  let zero_columns = ref 0 in
  for j = 0 to n - 1 do
    let rj = j * n in
    let d = ref c.(rj + j) in
    for k = 0 to j - 1 do
      let x = Array.unsafe_get l (rj + k) in
      d := !d -. (x *. x)
    done;
    if !d > tol
    then (
      let ljj = Float.sqrt !d in
      l.(rj + j) <- ljj;
      for i = j + 1 to n - 1 do
        let ri = i * n in
        let s = ref c.(ri + j) in
        for k = 0 to j - 1 do
          s := !s -. (Array.unsafe_get l (ri + k) *. Array.unsafe_get l (rj + k))
        done;
        l.(ri + j) <- !s /. ljj
      done)
    else incr zero_columns
  done;
  l, !zero_columns
;;

(** Lower-triangular [L] with [L L^T = B B^T] for a square row-major [b]: computed via
    right Householder LQ decomposition of [B] ([B = L Q], columns of [L] sign-flipped to a
    non-negative diagonal). Every inner loop runs at unit stride over contiguous rows of
    [B] with zero transpose, and stays backward stable regardless of rank. *)
let lower_factor_of_square_root (b : float array) n =
  let l = Array.copy b in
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
  l
;;

(** [max |(L L^T)_ij - C_ij|] over the lower triangle (both are symmetric). *)
let max_abs_llt_error (l : float array) (c : float array) n =
  let e = ref 0.0 in
  for i = 0 to n - 1 do
    for j = 0 to i do
      let s = ref 0.0 in
      for k = 0 to j do
        s := !s +. (Array.unsafe_get l ((i * n) + k) *. Array.unsafe_get l ((j * n) + k))
      done;
      e := Float.max !e (Float.abs (!s -. c.((i * n) + j)))
    done
  done;
  !e
;;

type factor =
  { l : float array (** lower-triangular, row-major *)
  ; llt_max_abs_err : float (** [max |L L^T - C_clip|] *)
  ; cholesky : bool (** [false] when the QR fallback was used *)
  ; zero_pivots : int (** zero columns of the semi-definite Cholesky attempt *)
  }

let max_diagonal (c : float array) n =
  let m = ref 0.0 in
  for i = 0 to n - 1 do
    m := Float.max !m c.((i * n) + i)
  done;
  !m
;;

(** Lower-triangular factor of [cl.clipped]: the semi-definite Cholesky factor
    ([rel_pivot_tol] = 1e-12) when it reproduces [C_clip] within [1e-12 * max diagonal].
    Without pivoting, that factorization amplifies round-off through the tiny pivots of
    the rank-deficient matrices the clip produces (on NJOY's U-238 reference tapes of test
    15 it misses [C_clip] by 2e-5 for variances near 1e-3); [L] then comes from
    [lower_factor_of_square_root cl.sqrt_factor] instead. *)
let factor_of_clip ?(rel_pivot_tol = 1e-12) (cl : clip) n =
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

(** {1 Assembly from ERRORR tapes} *)

(** Matrix order of the present reactions (see the module documentation). *)
let reaction_order (present : int list) =
  let has mt = List.mem mt present in
  List.filter has primary_reactions
  @ (if has 452 then [ 452 ] else if has 456 then [ 456 ] else [])
  @ if has Errorr.chi_mt then [ Errorr.chi_mt ] else []
;;

type nuclide_report =
  { cov : nuclide_covariance
  ; dropped : int list (** present reactions not kept *)
  ; n_negative : int
  ; min_eigenvalue : float
  ; factor_cholesky : bool (** [false]: QR fallback, see [factor_of_clip] *)
  ; zero_pivots : int
  ; llt_max_abs_err : float
  }

let transpose (m : float array) g =
  Array.init (g * g) (fun k ->
    let i = k / g in
    let j = k mod g in
    m.((j * g) + i))
;;

let int_list_to_string l = "[" ^ String.concat "; " (List.map string_of_int l) ^ "]"

(** The covariance of nuclide [zai] from its ERRORR tapes [(path, tape)]: [Ok None] when
    no kept reaction is present. [energy_bounds_ev] are the bundle bounds (descending). *)
let assemble_nuclide ~zai ~(energy_bounds_ev : float array) tapes =
  let g = Array.length energy_bounds_ev - 1 in
  let zai_i = Nuclide_id.to_int zai in
  let grid_error =
    List.find_map
      (fun (path, (t : Errorr.tape)) ->
        if t.num_groups <> g
        then
          Some
            (Printf.sprintf
               "ERRORR tape %s (ZAI %d): NGN=%d differs from the bundle's G=%d"
               path
               zai_i
               t.num_groups
               g)
        else (
          let bad = ref None in
          for k = g downto 0 do
            let e0 = energy_bounds_ev.(k) in
            let ek = t.energy_bounds_ev.(k) in
            if Float.abs (ek -. e0) > 1e-4 *. Float.max 1e-12 (Float.abs e0)
            then
              bad
              := Some
                   (Printf.sprintf
                      "ERRORR tape %s (ZAI %d): energy bound %d = %.12g eV differs from \
                       the bundle's %.12g eV"
                      path
                      zai_i
                      k
                      ek
                      e0)
          done;
          !bad))
      tapes
  in
  match grid_error with
  | Some msg -> Error msg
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
                  (Printf.sprintf
                     "ERRORR tape %s (ZAI %d): duplicate covariance block (MT %d, MT %d)"
                     path
                     zai_i
                     (fst key)
                     (snd key))
              else if Array.exists (fun x -> not (Float.is_finite x)) m
              then
                Some
                  (Printf.sprintf
                     "ERRORR tape %s (ZAI %d): non-finite covariance in block (MT %d, MT \
                      %d)"
                     path
                     zai_i
                     (fst key)
                     (snd key))
              else (
                Hashtbl.replace tbl key m;
                None))
            t.blocks)
        tapes
    in
    (match dup with
     | Some msg -> Error msg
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
          let cs = symmetrize c n in
          let max_diag = ref 0.0 in
          for i = 0 to n - 1 do
            max_diag := Float.max !max_diag (Float.abs cs.((i * n) + i))
          done;
          let neg = ref None in
          for i = n - 1 downto 0 do
            let d = cs.((i * n) + i) in
            if d < -1e-9 *. !max_diag then neg := Some (i, d)
          done;
          (match !neg with
           | Some (i, d) ->
             Error
               (Printf.sprintf
                  "ZAI %d: negative relative variance %.6g for MT %d group %d (beyond \
                   round-off of the largest variance %.6g)"
                  zai_i
                  d
                  kept_arr.(i / g)
                  (i mod g)
                  !max_diag)
           | None ->
             let cl = psd_clip cs n in
             let f = factor_of_clip cl n in
             let clip_max_diag = max_diagonal cl.clipped n in
             if not (f.llt_max_abs_err <= 1e-10 *. clip_max_diag)
             then
               Error
                 (Printf.sprintf
                    "ZAI %d: covariance factor max|L L^T - C_clip| = %.3e exceeds 1e-10 \
                     * max diagonal %.3e"
                    zai_i
                    f.llt_max_abs_err
                    clip_max_diag)
             else
               Ok
                 ( Some
                     { cov =
                         { zai
                         ; reactions = kept_arr
                         ; n_groups = g
                         ; rel_cov = cl.clipped
                         ; factor = f.l
                         ; clip_frobenius_rel = cl.frobenius_rel
                         }
                     ; dropped
                     ; n_negative = cl.n_negative
                     ; min_eigenvalue = cl.min_eigenvalue
                     ; factor_cholesky = f.cholesky
                     ; zero_pivots = f.zero_pivots
                     ; llt_max_abs_err = f.llt_max_abs_err
                     }
                 , dropped ))))
;;

(** Covariances of the bundle nuclides [nuclide_zais] from parsed ERRORR tapes
    [(path, tape)], in ascending ZAI. The ZAI of a tape is its ZA with the LISO that
    [mat_liso] (MAT -> LISO, as for the GENDF tapes) gives its MAT, 0 by default. Returns
    the covariances and the log lines (skipped blocks, dropped reactions, clip and factor
    statistics). *)
let covariances_of_tapes
  ~(energy_bounds_ev : float array)
  ~(nuclide_zais : int list)
  ?(mat_liso = [])
  (tapes : (string * Errorr.tape) list)
  : (nuclide_covariance array * string list, string) result
  =
  let logs = ref [] in
  let log s = logs := s :: !logs in
  let by_zai : (int, Nuclide_id.t * (string * Errorr.tape) list) Hashtbl.t =
    Hashtbl.create 16
  in
  let zai_error =
    List.find_map
      (fun (path, (t : Errorr.tape)) ->
        let liso = Option.value (List.assoc_opt t.mat mat_liso) ~default:0 in
        match Endf_record.za_liso_to_nuclide_id ~za:t.za ~liso with
        | Error msg -> Some (Printf.sprintf "ERRORR tape %s: %s" path msg)
        | Ok zai ->
          let z = Nuclide_id.to_int zai in
          if not (List.mem z nuclide_zais)
          then
            Some
              (Printf.sprintf
                 "ERRORR tape %s: ZAI %d (ZA %d, MAT %d) is not a nuclide of the bundle"
                 path
                 z
                 t.za
                 t.mat)
          else (
            List.iter
              (fun w -> log (Printf.sprintf "ERRORR tape %s: %s" path w))
              t.warnings;
            if t.other_material_blocks > 0
            then
              log
                (Printf.sprintf
                   "ERRORR tape %s: %d other-material partner block(s) ignored"
                   path
                   t.other_material_blocks);
            let prev =
              match Hashtbl.find_opt by_zai z with
              | Some (_, l) -> l
              | None -> []
            in
            Hashtbl.replace by_zai z (zai, prev @ [ path, t ]);
            None))
      tapes
  in
  match zai_error with
  | Some msg -> Error msg
  | None ->
    let zais = Hashtbl.fold (fun z _ acc -> z :: acc) by_zai [] |> List.sort compare in
    let rec loop acc = function
      | [] -> Ok (Array.of_list (List.rev acc), List.rev !logs)
      | z :: rest ->
        let zai, ts = Hashtbl.find by_zai z in
        (match assemble_nuclide ~zai ~energy_bounds_ev ts with
         | Error _ as e -> e
         | Ok (None, dropped) ->
           log
             (Printf.sprintf
                "ZAI %d: no supported reaction in its ERRORR tapes (present %s); no \
                 covariance written"
                z
                (int_list_to_string dropped));
           loop acc rest
         | Ok (Some rep, _) ->
           let n = Array.length rep.cov.reactions * rep.cov.n_groups in
           log
             (Printf.sprintf
                "ZAI %d: covariance over MT %s (G=%d, N=%d)%s; PSD clip: %d negative \
                 eigenvalue(s) (min %.3e), ||C-C_clip||_F/||C||_F = %.3e; factor: %s, \
                 max|LL^T-C_clip| = %.3e"
                z
                (int_list_to_string (Array.to_list rep.cov.reactions))
                rep.cov.n_groups
                n
                (match rep.dropped with
                 | [] -> ""
                 | d -> "; dropped MT " ^ int_list_to_string d)
                rep.n_negative
                rep.min_eigenvalue
                rep.cov.clip_frobenius_rel
                (if rep.factor_cholesky
                 then
                   Printf.sprintf
                     "semi-definite Cholesky (%d zero pivot(s))"
                     rep.zero_pivots
                 else "QR of the eigen square root (Cholesky round-off too large)")
                rep.llt_max_abs_err);
           loop (rep.cov :: acc) rest)
    in
    loop [] zais
;;

(** [covariances_of_tapes] of the ERRORR tapes at [paths] (parse errors name the file).
    Independent ERRORR tapes are parsed in parallel across OxCaml domains and replayed in
    deterministic input order. *)
let covariances_of_files ~energy_bounds_ev ~nuclide_zais ?mat_liso (paths : string list) =
  let outcomes = Par.map Errorr.parse_file (Iarray.of_list paths) in
  let rec collect i acc = function
    | [] -> Ok (List.rev acc)
    | p :: rest ->
      (match outcomes.(i) with
       | Error exn -> raise exn
       | Ok (Error msg) -> Error (Printf.sprintf "ERRORR tape %s: %s" p msg)
       | Ok (Ok t) -> collect (i + 1) ((p, t) :: acc) rest)
  in
  match collect 0 [] paths with
  | Error _ as e -> e
  | Ok tapes -> covariances_of_tapes ~energy_bounds_ev ~nuclide_zais ?mat_liso tapes
;;
