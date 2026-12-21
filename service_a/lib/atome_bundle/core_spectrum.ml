(* SPDX-License-Identifier: MIT *)

open Import
module F = Stdlib_upstream_compatible.Float_u
module E = Atome_error.Core_spectrum

(* - types section - *)

type zone =
  | Inner_core
  | Outer_core
  | Radial_blanket
  | Control_rod
  | Shutdown_rod
  | Diluent
  | Neutron_guide
  | Reflector

type assembly =
  { q : int
  ; r : int
  ; zone : zone
  }

type layout =
  { pitch_cm : float
  ; cols : assembly array
  ; z_edges_cm : float array
  ; node_region : int array
  }

type region_data =
  { sig_rem : float array
  ; diff : float array
  ; nu_sig_f : float array
  ; chi : float array
  ; scat_indptr : int array
  ; scat_src : int array
  ; scat_val : float array
  }

type solution =
  { k_eff : float
  ; outers : int
  ; region_flux : float array array
  ; region_current : float array array
  ; region_current_axial : float array array
  ; region_current_radial : float array array
  ; region_current_face : float array array
  ; region_volume : float array
  ; node_phi : float array array
  }

(* Node connectivity: 6 radial directions (axis k = d / 2, sign + for even d) then down
   and up. [nb] is [-1] on a vacuum face. *)
type mesh =
  { n : int
  ; nb : int array (** [n * 8] *)
  ; vol : float array (** [n] *)
  ; area : float array (** [n * 8] face area *)
  ; half : float array (** [n * 8] centre-to-face distance *)
  ; region_nodes : int array array (** node lists per region *)
  }

(* - internal helpers section - *)

let n_dir = 8

(* Axial-coordinate steps of the radial directions: axis 0 (1, 0), axis 1 (0, 1), axis 2
   (1, -1), each followed by its opposite. *)
let radial_step = function
  | 0 -> 1, 0
  | 1 -> -1, 0
  | 2 -> 0, 1
  | 3 -> 0, -1
  | 4 -> 1, -1
  | _ -> -1, 1
;;

(* In-plane angle of each axis: the six neighbours (1,0), (0,1), (-1,1), (-1,0), (0,-1),
   (1,-1) lie 60 degrees apart, so axis 1 is at +60 and axis 2 at -60 degrees. *)
let axis_angle = function
  | 0 -> 0.0
  | 1 -> Float.pi /. 3.0
  | _ -> -.Float.pi /. 3.0
;;

let zone_of_string = function
  | "InnerCoreMox" -> Some Inner_core
  | "OuterCoreMox" -> Some Outer_core
  | "RadialBlanket" -> Some Radial_blanket
  | "MainControlRod" -> Some Control_rod
  | "BackupShutdown" -> Some Shutdown_rod
  | "SteelDiluent" -> Some Diluent
  | "NeutronGuide" -> Some Neutron_guide
  | "SteelReflector" -> Some Reflector
  | _ -> None
;;

type axial_kind =
  | Lower_plenum
  | Lower_blanket
  | Active
  | Upper_blanket
  | Upper_plenum

(* Region name of a zone in an axial layer, all rods withdrawn (Service B
   [build_core_regions_3d] with zero insertion: absorber above the active core, follower
   in and below it). *)
let region_name zone ax =
  match zone, ax with
  | (Inner_core | Outer_core | Radial_blanket), (Lower_plenum | Upper_plenum) ->
    "na_plenum"
  | Inner_core, Active -> "ic_mox"
  | Outer_core, Active -> "oc_mox"
  | (Inner_core | Outer_core), (Lower_blanket | Upper_blanket) -> "ax_blanket"
  | Radial_blanket, (Lower_blanket | Active | Upper_blanket) -> "rad_blanket"
  | Control_rod, (Upper_blanket | Upper_plenum) -> "scp_abs"
  | Shutdown_rod, (Upper_blanket | Upper_plenum) -> "sac_abs"
  | (Control_rod | Shutdown_rod), (Lower_plenum | Lower_blanket | Active) -> "scp_foll"
  | Diluent, _ -> "dimep_dil"
  | Neutron_guide, _ -> "neutron_guide"
  | Reflector, _ -> "steel_refl"
;;

let build_mesh (l : layout) ~n_regions =
  let n_col = Array.length l.cols in
  let nz = Array.length l.z_edges_cm - 1 in
  let n = n_col * nz in
  let col_of = Hashtbl.create (2 * n_col) in
  Array.iteri (fun c a -> Hashtbl.replace col_of (a.q, a.r) c) l.cols;
  let p = l.pitch_cm in
  let hex_area = 0.5 *. Float.sqrt 3.0 *. p *. p in
  let side = p /. Float.sqrt 3.0 in
  let nb = Array.make (n * n_dir) (-1) in
  let vol = Array.make n 0.0 in
  let area = Array.make (n * n_dir) 0.0 in
  let half = Array.make (n * n_dir) 0.0 in
  for iz = 0 to nz - 1 do
    let dz = l.z_edges_cm.(iz + 1) -. l.z_edges_cm.(iz) in
    for c = 0 to n_col - 1 do
      let i = (iz * n_col) + c in
      vol.(i) <- hex_area *. dz;
      let a = l.cols.(c) in
      for d = 0 to 5 do
        let dq, dr = radial_step d in
        (match Hashtbl.find_opt col_of (a.q + dq, a.r + dr) with
         | Some c2 -> nb.((i * n_dir) + d) <- (iz * n_col) + c2
         | None -> ());
        area.((i * n_dir) + d) <- side *. dz;
        half.((i * n_dir) + d) <- 0.5 *. p
      done;
      if iz > 0 then nb.((i * n_dir) + 6) <- ((iz - 1) * n_col) + c;
      if iz < nz - 1 then nb.((i * n_dir) + 7) <- ((iz + 1) * n_col) + c;
      for d = 6 to 7 do
        area.((i * n_dir) + d) <- hex_area;
        half.((i * n_dir) + d) <- 0.5 *. dz
      done
    done
  done;
  let counts = Array.make n_regions 0 in
  Array.iter (fun r -> counts.(r) <- counts.(r) + 1) l.node_region;
  let region_nodes = Array.map (fun k -> Array.make k 0) counts in
  let fill = Array.make n_regions 0 in
  Array.iteri
    (fun i r ->
      region_nodes.(r).(fill.(r)) <- i;
      fill.(r) <- fill.(r) + 1)
    l.node_region;
  { n; nb; vol; area; half; region_nodes }
;;

let[@inline] opp_dir = function
  | 0 -> 1
  | 1 -> 0
  | 2 -> 3
  | 3 -> 2
  | 4 -> 5
  | 5 -> 4
  | 6 -> 7
  | _ -> 6
;;

let[@cold] fail_short msg = invalid_arg msg

(* Face couplings of one group: [coef.(i * 8 + d)] = [A / (h_i / D_i + h_j / D_j)], or
   [A / (h_i / D_i + 2)] on a vacuum face (Marshak [J = phi / 2]); [diag.(i)] =
   [V_i rem_i + sum_d coef]. *)
let[@zero_alloc] fill_couplings
  m
  ~(node_region : int array)
  ~(d_reg : float array)
  ~(rem_reg : float array)
  (coef : float array)
  (diag : float array)
  =
  let n = m.n in
  let n_reg = Array.length d_reg in
  let nb = m.nb in
  let area = m.area in
  let half = m.half in
  let vol = m.vol in
  if Array.length rem_reg < n_reg
     || Array.length node_region < n
     || Array.length coef < n * n_dir
     || Array.length diag < n
     || Array.length nb < n * n_dir
     || Array.length area < n * n_dir
     || Array.length half < n * n_dir
     || Array.length vol < n
  then fail_short "Core_spectrum.fill_couplings: buffer too short";
  for i = 0 to n - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [i < n <= Array.length node_region]; region index is validated in
       [build_mesh] and checked against [n_reg]; all [k < n * n_dir] and [j < n]. *)
    let ri = Array.unsafe_get node_region i in
    if ri < 0 || ri >= n_reg then fail_short "Core_spectrum: region out of range";
    let di = Array.unsafe_get d_reg ri in
    let mutable s = 0.0 in
    let base = i * n_dir in
    for d = 0 to n_dir - 1 do
      let k = base + d in
      let j = Array.unsafe_get nb k in
      let c =
        if j >= 0
        then (
          let rj = Array.unsafe_get node_region j in
          let dj = Array.unsafe_get d_reg rj in
          let k_opp = (j * n_dir) + opp_dir d in
          Array.unsafe_get area k
          /. ((Array.unsafe_get half k /. di) +. (Array.unsafe_get half k_opp /. dj)))
        else Array.unsafe_get area k /. ((Array.unsafe_get half k /. di) +. 2.0)
      in
      Array.unsafe_set coef k c;
      s <- s +. c
    done;
    Array.unsafe_set diag i ((Array.unsafe_get vol i *. Array.unsafe_get rem_reg ri) +. s)
    (* ------------------------------- UNSAFE ------------------------------- *)
  done
;;

(* y = A x for the coupling matrix of [fill_couplings]. *)
let[@zero_alloc] matvec
  m
  (coef : float array)
  (diag : float array)
  (x : float array)
  (y : float array)
  =
  let n = m.n in
  let nb = m.nb in
  if Array.length coef < n * n_dir
     || Array.length nb < n * n_dir
     || Array.length diag < n
     || Array.length x < n
     || Array.length y < n
  then fail_short "Core_spectrum.matvec: buffer too short";
  for i = 0 to n - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Lengths checked above; [build_mesh] guarantees [nb.(k) < n]. *)
    let mutable s = Array.unsafe_get diag i *. Array.unsafe_get x i in
    let base = i * n_dir in
    for d = 0 to n_dir - 1 do
      let k = base + d in
      let j = Array.unsafe_get nb k in
      if j >= 0 then s <- s -. (Array.unsafe_get coef k *. Array.unsafe_get x j)
    done;
    Array.unsafe_set y i s
    (* ------------------------------- UNSAFE ------------------------------- *)
  done
;;

(* Jacobi-preconditioned conjugate gradients on [A x = b], [x] holding the start value.
   The matrix is symmetric positive definite (diagonally dominant, positive removal or
   vacuum leakage). Returns the iteration count. *)
let[@zero_alloc] cg
  m
  (coef : float array)
  (diag : float array)
  ~(b : float array)
  ~(x : float array)
  ~work:((r, z, p, ap) : float array * float array * float array * float array)
  =
  let n = m.n in
  if Array.length diag < n
     || Array.length b < n
     || Array.length x < n
     || Array.length r < n
     || Array.length z < n
     || Array.length p < n
     || Array.length ap < n
  then fail_short "Core_spectrum.cg: buffer too short";
  matvec m coef diag x ap;
  let mutable bnorm = 0.0 in
  let mutable rz = 0.0 in
  for i = 0 to n - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: All vector lengths checked [>= n] above. *)
    let bi = Array.unsafe_get b i in
    let ri = bi -. Array.unsafe_get ap i in
    let zi = ri /. Array.unsafe_get diag i in
    Array.unsafe_set r i ri;
    Array.unsafe_set z i zi;
    Array.unsafe_set p i zi;
    rz <- rz +. (ri *. zi);
    bnorm <- bnorm +. (bi *. bi)
    (* ------------------------------- UNSAFE ------------------------------- *)
  done;
  let tol2 = 1e-20 *. bnorm in
  let mutable rr = tol2 +. 1.0 in
  let mutable it = 0 in
  let mutable broken = false in
  while it < 400 && (not broken) && rr > tol2 && rz > 0.0 do
    matvec m coef diag p ap;
    let mutable pap = 0.0 in
    for i = 0 to n - 1 do
      (* ------------------------------ UNSAFE ------------------------------ *)
      (* SAFETY: All vector lengths checked [>= n] above. *)
      pap <- pap +. (Array.unsafe_get p i *. Array.unsafe_get ap i)
      (* ------------------------------ UNSAFE ------------------------------ *)
    done;
    if not (pap > 0.0 && pap < Float.infinity)
    then broken <- true
    else (
      let alpha = rz /. pap in
      let mutable rz_new = 0.0 in
      let mutable rr_new = 0.0 in
      for i = 0 to n - 1 do
        (* ----------------------------- UNSAFE ----------------------------- *)
        (* SAFETY: All vector lengths checked [>= n] above. *)
        let xi = Array.unsafe_get x i +. (alpha *. Array.unsafe_get p i) in
        let ri = Array.unsafe_get r i -. (alpha *. Array.unsafe_get ap i) in
        let zi = ri /. Array.unsafe_get diag i in
        Array.unsafe_set x i xi;
        Array.unsafe_set r i ri;
        Array.unsafe_set z i zi;
        rz_new <- rz_new +. (ri *. zi);
        rr_new <- rr_new +. (ri *. ri)
        (* ----------------------------- UNSAFE ----------------------------- *)
      done;
      let beta = rz_new /. rz in
      for i = 0 to n - 1 do
        (* ----------------------------- UNSAFE ----------------------------- *)
        (* SAFETY: All vector lengths checked [>= n] above. *)
        Array.unsafe_set p i (Array.unsafe_get z i +. (beta *. Array.unsafe_get p i))
        (* ----------------------------- UNSAFE ----------------------------- *)
      done;
      rz <- rz_new;
      rr <- rr_new;
      it <- it + 1)
  done;
  for i = 0 to n - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [x] length checked [>= n] above. *)
    if Array.unsafe_get x i < 0.0
    then
      Array.unsafe_set x i 0.0
      (* ------------------------------- UNSAFE ------------------------------- *)
  done;
  it
;;

(* One multigroup problem ([ng] groups) on the mesh: per-region removal, diffusion,
   production, fission spectrum and off-diagonal scattering rows. *)
type problem =
  { ng : int
  ; rem : float array array (** [R][ng] *)
  ; dif : float array array
  ; nuf : float array array
  ; chi : float array array
  ; s_ptr : int array array (** [R][ng + 1] *)
  ; s_src : int array array
  ; s_val : float array array
  }

let problem_of_regions ng (regions : region_data array) =
  { ng
  ; rem = Array.map (fun (x : region_data) -> x.sig_rem) regions
  ; dif = Array.map (fun (x : region_data) -> x.diff) regions
  ; nuf = Array.map (fun (x : region_data) -> x.nu_sig_f) regions
  ; chi = Array.map (fun (x : region_data) -> x.chi) regions
  ; s_ptr = Array.map (fun (x : region_data) -> x.scat_indptr) regions
  ; s_src = Array.map (fun (x : region_data) -> x.scat_src) regions
  ; s_val = Array.map (fun (x : region_data) -> x.scat_val) regions
  }
;;

(* Broad-group problem: fine groups split into [nb] contiguous blocks, collapsed per
   region with the weights [w] ([R][G]); used only for the starting spatial shape. *)
let broad_problem (pr : problem) ~(w : float array array) ~nb =
  let g = pr.ng in
  let block f = Int.min (nb - 1) (f * nb / g) in
  let nr = Array.length pr.rem in
  let wsum r b =
    let mutable s = 0.0 in
    for f = 0 to g - 1 do
      if block f = b then s <- s +. w.(r).(f)
    done;
    Float.max s 1e-300
  in
  let rem = Array.make_matrix nr nb 0.0 in
  let dif = Array.make_matrix nr nb 0.0 in
  let nuf = Array.make_matrix nr nb 0.0 in
  let chi = Array.make_matrix nr nb 0.0 in
  let tr = Array.init nr (fun _ -> Array.make_matrix nb nb 0.0) in
  for r = 0 to nr - 1 do
    let ws = Array.init nb (wsum r) in
    for f = 0 to g - 1 do
      let b = block f in
      let wf = w.(r).(f) /. ws.(b) in
      rem.(r).(b) <- rem.(r).(b) +. (wf *. pr.rem.(r).(f));
      dif.(r).(b) <- dif.(r).(b) +. (wf *. pr.dif.(r).(f));
      nuf.(r).(b) <- nuf.(r).(b) +. (wf *. pr.nuf.(r).(f));
      chi.(r).(b) <- chi.(r).(b) +. pr.chi.(r).(f);
      for k = pr.s_ptr.(r).(f) to pr.s_ptr.(r).(f + 1) - 1 do
        let src = pr.s_src.(r).(k) in
        let bs = block src in
        tr.(r).(b).(bs) <- tr.(r).(b).(bs) +. (pr.s_val.(r).(k) *. w.(r).(src) /. ws.(bs))
      done
    done;
    (* In-block transfers leave the broad group's removal. *)
    for b = 0 to nb - 1 do
      rem.(r).(b) <- Float.max 1e-12 (rem.(r).(b) -. tr.(r).(b).(b));
      tr.(r).(b).(b) <- 0.0
    done
  done;
  let s_ptr = Array.make nr [||] in
  let s_src = Array.make nr [||] in
  let s_val = Array.make nr [||] in
  for r = 0 to nr - 1 do
    let ptr = Array.make (nb + 1) 0 in
    let src = ref [] in
    let vals = ref [] in
    let cnt = ref 0 in
    for b = 0 to nb - 1 do
      for bs = 0 to nb - 1 do
        if tr.(r).(b).(bs) <> 0.0
        then (
          src := bs :: !src;
          vals := tr.(r).(b).(bs) :: !vals;
          incr cnt)
      done;
      ptr.(b + 1) <- !cnt
    done;
    s_ptr.(r) <- ptr;
    s_src.(r) <- Array.of_list (List.rev !src);
    s_val.(r) <- Array.of_list (List.rev !vals)
  done;
  { ng = nb; rem; dif; nuf; chi; s_ptr; s_src; s_val }
;;

(* Workspace of the power iteration. [phi.(g)] is the node flux of group g. *)
type state =
  { phi : float array array
  ; fis : float array (** node production [sum_g nuf phi] *)
  ; rhs : float array
  ; coef : float array
  ; diag : float array
  ; d_reg : float array
  ; rem_reg : float array
  ; work : float array * float array * float array * float array
  }

let make_state m ng =
  let nr = Array.length m.region_nodes in
  { phi = Array.init ng (fun _ -> Array.make m.n 0.0)
  ; fis = Array.make m.n 0.0
  ; rhs = Array.make m.n 0.0
  ; coef = Array.make (m.n * n_dir) 0.0
  ; diag = Array.make m.n 0.0
  ; d_reg = Array.make nr 0.0
  ; rem_reg = Array.make nr 0.0
  ; work = Array.make m.n 0.0, Array.make m.n 0.0, Array.make m.n 0.0, Array.make m.n 0.0
  }
;;

let[@zero_alloc] load_group_params (pr : problem) g st =
  let nr = Array.length st.d_reg in
  for r = 0 to nr - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [st.d_reg] and [st.rem_reg] are sized to [nr = Array.length pr.dif]. *)
    Array.unsafe_set st.d_reg r (Array.unsafe_get (Array.unsafe_get pr.dif r) g);
    Array.unsafe_set st.rem_reg r (Array.unsafe_get (Array.unsafe_get pr.rem r) g)
    (* ------------------------------- UNSAFE ------------------------------- *)
  done
;;

let production m (pr : problem) ~node_region st =
  let mutable tot = 0.0 in
  for i = 0 to m.n - 1 do
    let r = node_region.(i) in
    let mutable s = 0.0 in
    for g = 0 to pr.ng - 1 do
      s <- s +. (pr.nuf.(r).(g) *. st.phi.(g).(i))
    done;
    st.fis.(i) <- s;
    tot <- tot +. (m.vol.(i) *. s)
  done;
  tot
;;

(* One outer iteration: downward Gauss-Seidel sweep over the groups with the fission
   source [chi F / k] of the current production. Returns the CG iteration total. *)
let sweep m (pr : problem) ~node_region ~k st =
  let nr = Array.length m.region_nodes in
  let mutable its = 0 in
  for g = 0 to pr.ng - 1 do
    for i = 0 to m.n - 1 do
      let r = node_region.(i) in
      st.rhs.(i) <- pr.chi.(r).(g) *. st.fis.(i) /. k
    done;
    for r = 0 to nr - 1 do
      let nodes = m.region_nodes.(r) in
      let n_nodes = Array.length nodes in
      let ptr = pr.s_ptr.(r) in
      for e = ptr.(g) to ptr.(g + 1) - 1 do
        let v = pr.s_val.(r).(e) in
        let src_phi = st.phi.(pr.s_src.(r).(e)) in
        for t = 0 to n_nodes - 1 do
          let i = nodes.(t) in
          st.rhs.(i) <- st.rhs.(i) +. (v *. src_phi.(i))
        done
      done
    done;
    for i = 0 to m.n - 1 do
      st.rhs.(i) <- st.rhs.(i) *. m.vol.(i)
    done;
    load_group_params pr g st;
    fill_couplings m ~node_region ~d_reg:st.d_reg ~rem_reg:st.rem_reg st.coef st.diag;
    its <- its + cg m st.coef st.diag ~b:st.rhs ~x:st.phi.(g) ~work:st.work
  done;
  its
;;

let region_spectra m ng (phi : float array array) =
  Array.map
    (fun nodes ->
      Array.init ng (fun g ->
        let mutable s = 0.0 in
        for t = 0 to Array.length nodes - 1 do
          let i = nodes.(t) in
          s <- s +. (m.vol.(i) *. phi.(g).(i))
        done;
        s))
    m.region_nodes
;;

(* Largest L1 change between the normalized region spectra [a] and [b]. *)
let spectra_change (a : float array array) (b : float array array) =
  let mutable worst = 0.0 in
  for r = 0 to Array.length a - 1 do
    let sa = Array.fold_left ( +. ) 0.0 a.(r) in
    let sb = Array.fold_left ( +. ) 0.0 b.(r) in
    if sa > 0.0 && sb > 0.0
    then (
      let mutable d = 0.0 in
      for g = 0 to Array.length a.(r) - 1 do
        d <- d +. Float.abs ((a.(r).(g) /. sa) -. (b.(r).(g) /. sb))
      done;
      if d > worst then worst <- d)
  done;
  worst
;;

(* Unboxed per-node Cartesian current vector [(jx, jy, jz)] returning unboxed
   [#(float# * float# * float#)] so the streaming passes over [G * N] stay zero-alloc. *)
let[@inline always] [@zero_alloc] node_j_u
  ~(nb : int array)
  ~(area : float array)
  ~(coef : float array)
  ~(phi : float array)
  ~(cosa0 : float#)
  ~(cosa1 : float#)
  ~(cosa2 : float#)
  ~(sina0 : float#)
  ~(sina1 : float#)
  ~(sina2 : float#)
  i
  : #(float# * float# * float#)
  =
  let base = i * n_dir in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller verified [0 <= i < m.n], [Array.length phi >= m.n],
     [Array.length nb, area, coef >= m.n * n_dir], and [nb.(k) < m.n]. *)
  let phi_i = F.of_float (Array.unsafe_get phi i) in
  let[@inline always] along d =
    let k = base + d in
    let j = Array.unsafe_get nb k in
    let phi_j = if j >= 0 then F.of_float (Array.unsafe_get phi j) else #0.0 in
    let out = F.mul (F.of_float (Array.unsafe_get coef k)) (F.sub phi_i phi_j) in
    if d land 1 = 0 then out else F.neg out
  in
  let j0 = F.mul #0.5 (F.add (along 0) (along 1)) in
  let j1 = F.mul #0.5 (F.add (along 2) (along 3)) in
  let j2 = F.mul #0.5 (F.add (along 4) (along 5)) in
  let two_thirds = F.div #2.0 #3.0 in
  let jx =
    F.mul two_thirds (F.add (F.add (F.mul j0 cosa0) (F.mul j1 cosa1)) (F.mul j2 cosa2))
  in
  let jy =
    F.mul two_thirds (F.add (F.add (F.mul j0 sina0) (F.mul j1 sina1)) (F.mul j2 sina2))
  in
  let k6 = base + 6 in
  let k7 = base + 7 in
  let j6 = Array.unsafe_get nb k6 in
  let j7 = Array.unsafe_get nb k7 in
  let out_dn =
    F.mul
      (F.of_float (Array.unsafe_get coef k6))
      (F.sub phi_i (if j6 >= 0 then F.of_float (Array.unsafe_get phi j6) else #0.0))
  in
  let out_up =
    F.mul
      (F.of_float (Array.unsafe_get coef k7))
      (F.sub phi_i (if j7 >= 0 then F.of_float (Array.unsafe_get phi j7) else #0.0))
  in
  let jz = F.mul #0.5 (F.sub out_up out_dn) in
  let ar = F.of_float (Array.unsafe_get area base) in
  let az = F.of_float (Array.unsafe_get area k6) in
  (* -------------------------------- UNSAFE -------------------------------- *)
  #(F.div jx ar, F.div jy ar, F.div jz az)
;;

let[@zero_alloc] accum_currents_pass1
  m
  ~(coef : float array)
  ~(phi : float array)
  ~(tx : float array)
  ~(ty : float array)
  ~(tz : float array)
  ~(cosa0 : float#)
  ~(cosa1 : float#)
  ~(cosa2 : float#)
  ~(sina0 : float#)
  ~(sina1 : float#)
  ~(sina2 : float#)
  =
  let n = m.n in
  let nb = m.nb in
  let area = m.area in
  if Array.length nb < n * n_dir
     || Array.length area < n * n_dir
     || Array.length coef < n * n_dir
     || Array.length phi < n
     || Array.length tx < n
     || Array.length ty < n
     || Array.length tz < n
  then fail_short "Core_spectrum.accum_currents_pass1: buffer too short";
  for i = 0 to n - 1 do
    let #(jx, jy, jz) =
      node_j_u ~nb ~area ~coef ~phi ~cosa0 ~cosa1 ~cosa2 ~sina0 ~sina1 ~sina2 i
    in
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: Lengths of [tx], [ty], [tz] checked [>= n] above. *)
    Array.unsafe_set tx i (Array.unsafe_get tx i +. F.to_float jx);
    Array.unsafe_set ty i (Array.unsafe_get ty i +. F.to_float jy);
    Array.unsafe_set tz i (Array.unsafe_get tz i +. F.to_float jz)
    (* ------------------------------- UNSAFE ------------------------------- *)
  done
;;

let[@zero_alloc] project_region_currents_pass2
  m
  ~(coef : float array)
  ~(phi : float array)
  ~(nodes : int array)
  ~(ux_arr : float array)
  ~(uy_arr : float array)
  ~(sz_arr : float array)
  ~(vx_arr : float array)
  ~(vy_arr : float array)
  ~(vz_arr : float array)
  ~(cosa0 : float#)
  ~(cosa1 : float#)
  ~(cosa2 : float#)
  ~(sina0 : float#)
  ~(sina1 : float#)
  ~(sina2 : float#)
  : #(float# * float# * float#)
  =
  let n = m.n in
  let nb = m.nb in
  let area = m.area in
  if Array.length nb < n * n_dir
     || Array.length area < n * n_dir
     || Array.length coef < n * n_dir
     || Array.length phi < n
     || Array.length ux_arr < n
     || Array.length uy_arr < n
     || Array.length sz_arr < n
     || Array.length vx_arr < n
     || Array.length vy_arr < n
     || Array.length vz_arr < n
  then fail_short "Core_spectrum.project_region_currents_pass2: buffer too short";
  let n_nodes = Array.length nodes in
  let mutable s_rad = #0.0 in
  let mutable s_ax = #0.0 in
  let mutable s_all = #0.0 in
  for t = 0 to n_nodes - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= t < n_nodes = Array.length nodes]; [build_mesh] guarantees
       [0 <= i < m.n]; all weight arrays verified [>= n] above. *)
    let i = Array.unsafe_get nodes t in
    let #(jx, jy, jz) =
      node_j_u ~nb ~area ~coef ~phi ~cosa0 ~cosa1 ~cosa2 ~sina0 ~sina1 ~sina2 i
    in
    let ux = F.of_float (Array.unsafe_get ux_arr i) in
    let uy = F.of_float (Array.unsafe_get uy_arr i) in
    let sz = F.of_float (Array.unsafe_get sz_arr i) in
    let vx = F.of_float (Array.unsafe_get vx_arr i) in
    let vy = F.of_float (Array.unsafe_get vy_arr i) in
    let vz = F.of_float (Array.unsafe_get vz_arr i) in
    s_rad <- F.add s_rad (F.add (F.mul ux jx) (F.mul uy jy));
    s_ax <- F.add s_ax (F.mul sz jz);
    s_all <- F.add s_all (F.add (F.add (F.mul vx jx) (F.mul vy jy)) (F.mul vz jz))
    (* ------------------------------- UNSAFE ------------------------------- *)
  done;
  #(s_all, s_ax, s_rad)
;;

(* Volume-weighted 3D face-resolved RMS current density across [nodes]:
   [J_face,i = sqrt((1/3) sum_{d=0..5} J_{i,d}^2 + (1/2) (J_{i,6}^2 + J_{i,7}^2))]. Equals
   [||J_i||] for any uniform gradient (O(2)-invariant) without cancelling opposing radial
   face currents inside symmetric single-assembly channels. *)
let[@zero_alloc] accum_region_face_current_pass2
  m
  ~(coef : float array)
  ~(phi : float array)
  ~(nodes : int array)
  : float#
  =
  let n = m.n in
  let nb = m.nb in
  let area = m.area in
  let vol = m.vol in
  if Array.length nb < n * n_dir
     || Array.length area < n * n_dir
     || Array.length coef < n * n_dir
     || Array.length phi < n
     || Array.length vol < n
  then fail_short "Core_spectrum.accum_region_face_current_pass2: buffer too short";
  let n_nodes = Array.length nodes in
  let third = F.div #1.0 #3.0 in
  let mutable s_face = #0.0 in
  for t = 0 to n_nodes - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= t < n_nodes = Array.length nodes]; [build_mesh] guarantees
       [0 <= i < m.n] and [nb.(k) < m.n]; all buffers verified above. *)
    let i = Array.unsafe_get nodes t in
    let base = i * n_dir in
    let phi_i = F.of_float (Array.unsafe_get phi i) in
    let mutable rad_sum2 = #0.0 in
    for d = 0 to 5 do
      let k = base + d in
      let j = Array.unsafe_get nb k in
      let phi_j = if j >= 0 then F.of_float (Array.unsafe_get phi j) else #0.0 in
      let jd =
        F.div
          (F.mul (F.of_float (Array.unsafe_get coef k)) (F.sub phi_i phi_j))
          (F.of_float (Array.unsafe_get area k))
      in
      rad_sum2 <- F.add rad_sum2 (F.mul jd jd)
    done;
    let k6 = base + 6 in
    let j6_idx = Array.unsafe_get nb k6 in
    let phi_j6 = if j6_idx >= 0 then F.of_float (Array.unsafe_get phi j6_idx) else #0.0 in
    let j6 =
      F.div
        (F.mul (F.of_float (Array.unsafe_get coef k6)) (F.sub phi_i phi_j6))
        (F.of_float (Array.unsafe_get area k6))
    in
    let k7 = base + 7 in
    let j7_idx = Array.unsafe_get nb k7 in
    let phi_j7 = if j7_idx >= 0 then F.of_float (Array.unsafe_get phi j7_idx) else #0.0 in
    let j7 =
      F.div
        (F.mul (F.of_float (Array.unsafe_get coef k7)) (F.sub phi_i phi_j7))
        (F.of_float (Array.unsafe_get area k7))
    in
    let rad2 = F.mul third rad_sum2 in
    let ax2 = F.mul #0.5 (F.add (F.mul j6 j6) (F.mul j7 j7)) in
    let j_face = F.sqrt (F.add rad2 ax2) in
    s_face <- F.add s_face (F.mul (F.of_float (Array.unsafe_get vol i)) j_face)
    (* ------------------------------- UNSAFE ------------------------------- *)
  done;
  s_face
;;

(* Sign-weighted current spectra per region (all, axial, radial) and 3D face-resolved RMS
   current spectra from the converged fluxes using two zero-alloc streaming passes over
   energy groups so peak memory is O(N) rather than O(G * N). *)
let currents m (pr : problem) ~node_region st =
  let ng = pr.ng in
  let n = m.n in
  let nr = Array.length m.region_nodes in
  let cosa0 = F.of_float (Float.cos (axis_angle 0)) in
  let cosa1 = F.of_float (Float.cos (axis_angle 1)) in
  let cosa2 = F.of_float (Float.cos (axis_angle 2)) in
  let sina0 = F.of_float (Float.sin (axis_angle 0)) in
  let sina1 = F.of_float (Float.sin (axis_angle 1)) in
  let sina2 = F.of_float (Float.sin (axis_angle 2)) in
  let tx = Array.make n 0.0 in
  let ty = Array.make n 0.0 in
  let tz = Array.make n 0.0 in
  (* Pass 1: integrate group currents per node to determine sign-weighting directions. *)
  for g = 0 to ng - 1 do
    load_group_params pr g st;
    fill_couplings m ~node_region ~d_reg:st.d_reg ~rem_reg:st.rem_reg st.coef st.diag;
    accum_currents_pass1
      m
      ~coef:st.coef
      ~phi:st.phi.(g)
      ~tx
      ~ty
      ~tz
      ~cosa0
      ~cosa1
      ~cosa2
      ~sina0
      ~sina1
      ~sina2
  done;
  (* Compute per-node unit direction weights using each region's peak current norm. *)
  let ux_arr = Array.make n 0.0 in
  let uy_arr = Array.make n 0.0 in
  let sz_arr = Array.make n 0.0 in
  let vx_arr = Array.make n 0.0 in
  let vy_arr = Array.make n 0.0 in
  let vz_arr = Array.make n 0.0 in
  for r = 0 to nr - 1 do
    let nodes = m.region_nodes.(r) in
    let n_nodes = Array.length nodes in
    let mutable max_j_r = 0.0 in
    for t = 0 to n_nodes - 1 do
      let i = nodes.(t) in
      let n3 = Float.hypot (Float.hypot tx.(i) ty.(i)) tz.(i) in
      if n3 > max_j_r then max_j_r <- n3
    done;
    let eps_j = 1e-6 *. max_j_r in
    for t = 0 to n_nodes - 1 do
      let i = nodes.(t) in
      let vol = m.vol.(i) in
      let txi = tx.(i) in
      let tyi = ty.(i) in
      let tzi = tz.(i) in
      let rn = Float.hypot txi tyi in
      let n3 = Float.hypot rn tzi in
      if rn > eps_j
      then (
        ux_arr.(i) <- vol *. (txi /. rn);
        uy_arr.(i) <- vol *. (tyi /. rn));
      if Float.abs tzi > eps_j then sz_arr.(i) <- (vol *. if tzi >= 0.0 then 1.0 else -1.0);
      if n3 > eps_j
      then (
        vx_arr.(i) <- vol *. (txi /. n3);
        vy_arr.(i) <- vol *. (tyi /. n3);
        vz_arr.(i) <- vol *. (tzi /. n3))
    done
  done;
  (* Pass 2: project each group's node currents onto the region totals. *)
  let all = Array.make_matrix nr ng 0.0 in
  let ax = Array.make_matrix nr ng 0.0 in
  let rad = Array.make_matrix nr ng 0.0 in
  let face = Array.make_matrix nr ng 0.0 in
  for g = 0 to ng - 1 do
    load_group_params pr g st;
    fill_couplings m ~node_region ~d_reg:st.d_reg ~rem_reg:st.rem_reg st.coef st.diag;
    let phi = st.phi.(g) in
    for r = 0 to nr - 1 do
      let nodes = m.region_nodes.(r) in
      let #(s_all, s_ax, s_rad) =
        project_region_currents_pass2
          m
          ~coef:st.coef
          ~phi
          ~nodes
          ~ux_arr
          ~uy_arr
          ~sz_arr
          ~vx_arr
          ~vy_arr
          ~vz_arr
          ~cosa0
          ~cosa1
          ~cosa2
          ~sina0
          ~sina1
          ~sina2
      in
      let s_face = accum_region_face_current_pass2 m ~coef:st.coef ~phi ~nodes in
      rad.(r).(g) <- F.to_float s_rad;
      ax.(r).(g) <- F.to_float s_ax;
      all.(r).(g) <- F.to_float s_all;
      face.(r).(g) <- F.to_float s_face
    done
  done;
  all, ax, rad, face
;;

(* - functions section - *)

let spx_layout
  ?(n_active = 8)
  ?(n_blanket = 3)
  ?(n_plenum = 2)
  ~pitch_cm
  ~region
  (cols : assembly array)
  =
  if n_active < 1
  then Error (E.Invalid_n_active n_active)
  else if n_blanket < 1
  then Error (E.Invalid_n_blanket n_blanket)
  else if n_plenum < 1
  then Error (E.Invalid_n_plenum n_plenum)
  else (
    let layers =
      List.init n_plenum (fun _ -> 20.0 /. Float.of_int n_plenum, Lower_plenum)
      @ List.init n_blanket (fun _ -> 30.0 /. Float.of_int n_blanket, Lower_blanket)
      @ List.init n_active (fun _ -> 100.0 /. Float.of_int n_active, Active)
      @ List.init n_blanket (fun _ -> 30.0 /. Float.of_int n_blanket, Upper_blanket)
      @ List.init n_plenum (fun _ -> 20.0 /. Float.of_int n_plenum, Upper_plenum)
      |> Array.of_list
    in
    let nz = Array.length layers in
    let z_edges_cm = Array.make (nz + 1) 0.0 in
    Array.iteri (fun k (dz, _) -> z_edges_cm.(k + 1) <- z_edges_cm.(k) +. dz) layers;
    let n_col = Array.length cols in
    let missing = ref None in
    let node_region =
      Array.init (nz * n_col) (fun i ->
        let name = region_name cols.(i mod n_col).zone (snd layers.(i / n_col)) in
        (* As Service B: a bundle without a neutron-guide region uses the diluent's. *)
        let found =
          match region name, name with
          | None, "neutron_guide" -> region "dimep_dil"
          | r, _ -> r
        in
        match found with
        | Some r -> r
        | None ->
          missing := Some name;
          0)
    in
    match !missing with
    | Some name -> Error (E.Missing_bundle_region name)
    | None -> Ok { pitch_cm; cols; z_edges_cm; node_region })
;;

let solve
  ?(log = Atome_log.noop)
  ?(max_outer = 60)
  ?(tol = 1e-5)
  ?init_phi
  (l : layout)
  regions
  ~init
  =
  let nr = Array.length regions in
  if nr = 0 || Array.length init <> nr
  then Error E.Empty_or_mismatched_regions
  else (
    let ng = Array.length regions.(0).sig_rem in
    let m = build_mesh l ~n_regions:nr in
    let node_region = l.node_region in
    let pr = problem_of_regions ng regions in
    let st = make_state m ng in
    let mutable k = 1.0 in
    let warm_started =
      match init_phi with
      | Some p0
        when Array.length p0 = ng
             && (ng = 0 || Array.length p0.(0) = m.n)
             && Array.for_all (fun row -> Array.length row = m.n) p0 ->
        for f = 0 to ng - 1 do
          Array.blit p0.(f) 0 st.phi.(f) 0 m.n
        done;
        [%log.t.info log "core spectrum warm-started from previous node flux"];
        true
      | _ -> false
    in
    (* 1. Broad-group solve: converged spatial shape and k in 12 blocks of the fine
          groups. Always run so a warm-started perturbed branch gets the new branch's k
          and global spatial tilt in <1 s instead of converging them at 1968G. *)
    let nb = Int.min 12 ng in
    let block f = Int.min (nb - 1) (f * nb / ng) in
    let bp = broad_problem pr ~w:init ~nb in
    let bst = make_state m nb in
    let old_broad =
      if warm_started
      then (
        let ob = Array.make_matrix nb m.n 0.0 in
        for f = 0 to ng - 1 do
          let b = block f in
          let row = ob.(b) in
          let src = st.phi.(f) in
          for i = 0 to m.n - 1 do
            row.(i) <- row.(i) +. src.(i)
          done
        done;
        for b = 0 to nb - 1 do
          Array.blit ob.(b) 0 bst.phi.(b) 0 m.n
        done;
        ob)
      else (
        for g = 0 to nb - 1 do
          Array.fill bst.phi.(g) 0 m.n 1.0
        done;
        [||])
    in
    let mutable p_old = production m bp ~node_region bst in
    let mutable solve_err =
      if p_old > 0.0 && Float.is_finite p_old
      then None
      else Some E.Zero_fission_production
    in
    let mutable it_b = 0 in
    let mutable dk = 1.0 in
    while Option.is_none solve_err && it_b < 2000 && dk > 1e-8 do
      ignore (sweep m bp ~node_region ~k bst);
      let p_new = production m bp ~node_region bst in
      if not (p_new > 0.0 && Float.is_finite p_new)
      then solve_err <- Some E.Zero_fission_production
      else (
        let k_new = k *. p_new /. p_old in
        if not (k_new > 0.0 && Float.is_finite k_new)
        then solve_err <- Some E.Non_finite_solution
        else (
          dk <- Float.abs (k_new -. k);
          k <- k_new;
          p_old <- p_new;
          it_b <- it_b + 1))
    done;
    match solve_err with
    | Some e -> Error e
    | None ->
      let broad_iterations = it_b in
      let broad_k = k in
      [%log.t.info
        log "core spectrum broad start" (broad_iterations : int) (broad_k : float)];
      (* 2. Prolongation: scale warm-started fine flux by the broad spatial ratio, or on a
         cold start multiply the broad flux by the region's fine shape in the block. *)
      let bsum = Array.make_matrix nr nb 0.0 in
      for r = 0 to nr - 1 do
        for f = 0 to ng - 1 do
          bsum.(r).(block f) <- bsum.(r).(block f) +. init.(r).(f)
        done
      done;
      if warm_started
      then
        for f = 0 to ng - 1 do
          let b = block f in
          let ob = old_broad.(b) in
          let nb_phi = bst.phi.(b) in
          let dst = st.phi.(f) in
          for i = 0 to m.n - 1 do
            if ob.(i) > 0.0
            then dst.(i) <- dst.(i) *. (nb_phi.(i) /. ob.(i))
            else (
              let r = node_region.(i) in
              let s = bsum.(r).(b) in
              dst.(i) <- (if s > 0.0 then nb_phi.(i) *. init.(r).(f) /. s else 0.0))
          done
        done
      else
        for f = 0 to ng - 1 do
          let b = block f in
          for i = 0 to m.n - 1 do
            let r = node_region.(i) in
            let s = bsum.(r).(b) in
            st.phi.(f).(i)
            <- (if s > 0.0 then bst.phi.(b).(i) *. init.(r).(f) /. s else 0.0)
          done
        done;
      (* 3. Fine-group outer iterations until the region spectra stop changing. *)
      let mutable p_old = production m pr ~node_region st in
      let mutable spec_old = region_spectra m ng st.phi in
      let mutable outer = 0 in
      let mutable fine_done = false in
      let mutable fine_err =
        if p_old > 0.0 && Float.is_finite p_old
        then None
        else Some E.Zero_fission_production
      in
      while Option.is_none fine_err && outer < max_outer && not fine_done do
        let cg_its = sweep m pr ~node_region ~k st in
        let p_new = production m pr ~node_region st in
        if not (p_new > 0.0 && Float.is_finite p_new)
        then fine_err <- Some E.Zero_fission_production
        else (
          let k_new = k *. p_new /. p_old in
          if not (k_new > 0.0 && Float.is_finite k_new)
          then fine_err <- Some E.Non_finite_solution
          else (
            let spec = region_spectra m ng st.phi in
            let change = spectra_change spec spec_old in
            let dk = Float.abs (k_new -. k) in
            let iteration = outer in
            [%log.t.info
              log
                "core spectrum outer"
                (iteration : int)
                (k_new : float)
                (dk : float)
                (change : float)
                (cg_its : int)];
            k <- k_new;
            p_old <- p_new;
            spec_old <- spec;
            outer <- outer + 1;
            if dk < tol && change < 10.0 *. tol then fine_done <- true))
      done;
      (match fine_err with
       | Some e -> Error e
       | None ->
         let all, ax, rad, face = currents m pr ~node_region st in
         Ok
           { k_eff = k
           ; outers = outer
           ; region_flux = spec_old
           ; region_current = all
           ; region_current_axial = ax
           ; region_current_radial = rad
           ; region_current_face = face
           ; region_volume =
               Array.map
                 (fun nodes -> Array.fold_left (fun s i -> s +. m.vol.(i)) 0.0 nodes)
                 m.region_nodes
           ; node_phi = st.phi
           }))
;;
