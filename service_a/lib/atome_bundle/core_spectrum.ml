(* SPDX-License-Identifier: MIT *)

open Import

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

(* Face couplings of one group: [coef.(i * 8 + d)] = [A / (h_i / D_i + h_j / D_j)], or
   [A / (h_i / D_i + 2)] on a vacuum face (Marshak [J = phi / 2]); [diag.(i)] =
   [V_i rem_i + sum_d coef]. *)
let fill_couplings
  m
  ~node_region
  ~(d_of : int -> float)
  ~(rem_of : int -> float)
  coef
  diag
  =
  for i = 0 to m.n - 1 do
    let di = d_of node_region.(i) in
    let mutable s = 0.0 in
    for d = 0 to n_dir - 1 do
      let k = (i * n_dir) + d in
      let j = m.nb.(k) in
      let c =
        if j >= 0
        then (
          let dj = d_of node_region.(j) in
          let k_opp = (j * n_dir) + opp_dir d in
          m.area.(k) /. ((m.half.(k) /. di) +. (m.half.(k_opp) /. dj)))
        else m.area.(k) /. ((m.half.(k) /. di) +. 2.0)
      in
      coef.(k) <- c;
      s <- s +. c
    done;
    diag.(i) <- (m.vol.(i) *. rem_of node_region.(i)) +. s
  done
;;

(* y = A x for the coupling matrix of [fill_couplings]. *)
let matvec m coef diag (x : float array) (y : float array) =
  for i = 0 to m.n - 1 do
    let mutable s = diag.(i) *. x.(i) in
    for d = 0 to n_dir - 1 do
      let k = (i * n_dir) + d in
      let j = m.nb.(k) in
      if j >= 0 then s <- s -. (coef.(k) *. x.(j))
    done;
    y.(i) <- s
  done
;;

(* Jacobi-preconditioned conjugate gradients on [A x = b], [x] holding the start value.
   The matrix is symmetric positive definite (diagonally dominant, positive removal or
   vacuum leakage). Returns the iteration count. *)
let cg m coef diag ~(b : float array) ~(x : float array) ~work:(r, z, p, ap) =
  let n = m.n in
  matvec m coef diag x ap;
  let mutable bnorm = 0.0 in
  let mutable rz = 0.0 in
  for i = 0 to n - 1 do
    r.(i) <- b.(i) -. ap.(i);
    z.(i) <- r.(i) /. diag.(i);
    p.(i) <- z.(i);
    rz <- rz +. (r.(i) *. z.(i));
    bnorm <- bnorm +. (b.(i) *. b.(i))
  done;
  let tol2 = 1e-20 *. bnorm in
  let mutable rr = tol2 +. 1.0 in
  let mutable it = 0 in
  while it < 400 && rr > tol2 && rz > 0.0 do
    matvec m coef diag p ap;
    let mutable pap = 0.0 in
    for i = 0 to n - 1 do
      pap <- pap +. (p.(i) *. ap.(i))
    done;
    let alpha = rz /. pap in
    let mutable rz_new = 0.0 in
    let mutable rr_new = 0.0 in
    for i = 0 to n - 1 do
      x.(i) <- x.(i) +. (alpha *. p.(i));
      r.(i) <- r.(i) -. (alpha *. ap.(i));
      z.(i) <- r.(i) /. diag.(i);
      rz_new <- rz_new +. (r.(i) *. z.(i));
      rr_new <- rr_new +. (r.(i) *. r.(i))
    done;
    let beta = rz_new /. rz in
    for i = 0 to n - 1 do
      p.(i) <- z.(i) +. (beta *. p.(i))
    done;
    rz <- rz_new;
    rr <- rr_new;
    it <- it + 1
  done;
  for i = 0 to n - 1 do
    if x.(i) < 0.0 then x.(i) <- 0.0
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
  ; work : float array * float array * float array * float array
  }

let make_state m ng =
  { phi = Array.init ng (fun _ -> Array.make m.n 0.0)
  ; fis = Array.make m.n 0.0
  ; rhs = Array.make m.n 0.0
  ; coef = Array.make (m.n * n_dir) 0.0
  ; diag = Array.make m.n 0.0
  ; work = Array.make m.n 0.0, Array.make m.n 0.0, Array.make m.n 0.0, Array.make m.n 0.0
  }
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
  let mutable its = 0 in
  for g = 0 to pr.ng - 1 do
    for i = 0 to m.n - 1 do
      let r = node_region.(i) in
      st.rhs.(i) <- pr.chi.(r).(g) *. st.fis.(i) /. k
    done;
    Array.iteri
      (fun r nodes ->
        let ptr = pr.s_ptr.(r) in
        for e = ptr.(g) to ptr.(g + 1) - 1 do
          let v = pr.s_val.(r).(e) in
          let src_phi = st.phi.(pr.s_src.(r).(e)) in
          for t = 0 to Array.length nodes - 1 do
            let i = nodes.(t) in
            st.rhs.(i) <- st.rhs.(i) +. (v *. src_phi.(i))
          done
        done)
      m.region_nodes;
    for i = 0 to m.n - 1 do
      st.rhs.(i) <- st.rhs.(i) *. m.vol.(i)
    done;
    fill_couplings
      m
      ~node_region
      ~d_of:(fun r -> pr.dif.(r).(g))
      ~rem_of:(fun r -> pr.rem.(r).(g))
      st.coef
      st.diag;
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

(* Sign-weighted current spectra per region (all, axial, radial) from the converged
   fluxes: node current components from the face currents of each axis, each component
   weighted by the sign of its energy-integrated current. *)
let currents m (pr : problem) ~node_region st =
  let ng = pr.ng in
  let nr = Array.length m.region_nodes in
  (* [jc.(g)] holds the node components x, y, z of group g. *)
  let jc = Array.init ng (fun _ -> Array.make (3 * m.n) 0.0) in
  let cosa = Array.init 3 (fun a -> Float.cos (axis_angle a)) in
  let sina = Array.init 3 (fun a -> Float.sin (axis_angle a)) in
  for g = 0 to ng - 1 do
    fill_couplings
      m
      ~node_region
      ~d_of:(fun r -> pr.dif.(r).(g))
      ~rem_of:(fun r -> pr.rem.(r).(g))
      st.coef
      st.diag;
    let phi = st.phi.(g) in
    for i = 0 to m.n - 1 do
      (* Current along the + direction of each axis, through the + and - faces. *)
      let along d =
        let k = (i * n_dir) + d in
        let j = m.nb.(k) in
        let out = st.coef.(k) *. (phi.(i) -. if j >= 0 then phi.(j) else 0.0) in
        if d mod 2 = 0 then out else -.out
      in
      let mutable jx = 0.0 in
      let mutable jy = 0.0 in
      for a = 0 to 2 do
        let ja = 0.5 *. (along (2 * a) +. along ((2 * a) + 1)) in
        jx <- jx +. (2.0 /. 3.0 *. ja *. cosa.(a));
        jy <- jy +. (2.0 /. 3.0 *. ja *. sina.(a))
      done;
      (* Directions 6 (down) and 7 (up): the up component is the outflow through the top
         minus the outflow through the bottom. *)
      let k6 = (i * n_dir) + 6 in
      let k7 = (i * n_dir) + 7 in
      let out_dn =
        st.coef.(k6) *. (phi.(i) -. if m.nb.(k6) >= 0 then phi.(m.nb.(k6)) else 0.0)
      in
      let out_up =
        st.coef.(k7) *. (phi.(i) -. if m.nb.(k7) >= 0 then phi.(m.nb.(k7)) else 0.0)
      in
      let jz = 0.5 *. (out_up -. out_dn) in
      (* Face currents are rates [cm^2 * flux / cm]; divide by the face area scale so
         radial and axial components compare per unit area. *)
      let ar = m.area.(i * n_dir) in
      let az = m.area.(k6) in
      jc.(g).(3 * i) <- jx /. ar;
      jc.(g).((3 * i) + 1) <- jy /. ar;
      jc.(g).((3 * i) + 2) <- jz /. az
    done
  done;
  let all = Array.make_matrix nr ng 0.0 in
  let ax = Array.make_matrix nr ng 0.0 in
  let rad = Array.make_matrix nr ng 0.0 in
  Array.iteri
    (fun r nodes ->
      let n_nodes = Array.length nodes in
      let txs = Array.make n_nodes 0.0 in
      let tys = Array.make n_nodes 0.0 in
      let tzs = Array.make n_nodes 0.0 in
      let mutable max_j_r = 0.0 in
      for t = 0 to n_nodes - 1 do
        let i = nodes.(t) in
        let mutable tx = 0.0 in
        let mutable ty = 0.0 in
        let mutable tz = 0.0 in
        for g = 0 to ng - 1 do
          let base = 3 * i in
          tx <- tx +. jc.(g).(base);
          ty <- ty +. jc.(g).(base + 1);
          tz <- tz +. jc.(g).(base + 2)
        done;
        txs.(t) <- tx;
        tys.(t) <- ty;
        tzs.(t) <- tz;
        let n3 = Float.hypot (Float.hypot tx ty) tz in
        if n3 > max_j_r then max_j_r <- n3
      done;
      let eps_j = 1e-6 *. max_j_r in
      for t = 0 to n_nodes - 1 do
        let i = nodes.(t) in
        let vol = m.vol.(i) in
        let tx = txs.(t) in
        let ty = tys.(t) in
        let tz = tzs.(t) in
        let rn = Float.hypot tx ty in
        let n3 = Float.hypot rn tz in
        if rn > eps_j
        then (
          let ux = tx /. rn in
          let uy = ty /. rn in
          let dst = rad.(r) in
          for g = 0 to ng - 1 do
            let base = 3 * i in
            dst.(g)
            <- dst.(g) +. (vol *. ((ux *. jc.(g).(base)) +. (uy *. jc.(g).(base + 1))))
          done);
        if Float.abs tz > eps_j
        then (
          let sz = if tz >= 0.0 then 1.0 else -1.0 in
          let dst = ax.(r) in
          for g = 0 to ng - 1 do
            dst.(g) <- dst.(g) +. (vol *. sz *. jc.(g).((3 * i) + 2))
          done);
        if n3 > eps_j
        then (
          let vx = tx /. n3 in
          let vy = ty /. n3 in
          let vz = tz /. n3 in
          let dst = all.(r) in
          for g = 0 to ng - 1 do
            let base = 3 * i in
            dst.(g)
            <- dst.(g)
               +. (vol
                   *. ((vx *. jc.(g).(base))
                       +. (vy *. jc.(g).(base + 1))
                       +. (vz *. jc.(g).(base + 2))))
          done)
      done)
    m.region_nodes;
  all, ax, rad
;;

(* - functions section - *)

let spx_layout ?(n_active = 4) ~pitch_cm ~region (cols : assembly array) =
  if n_active < 1
  then Error "n_active must be >= 1"
  else (
    let layers =
      [ 20.0, Lower_plenum; 30.0, Lower_blanket ]
      @ List.init n_active (fun _ -> 100.0 /. Float.of_int n_active, Active)
      @ [ 30.0, Upper_blanket; 20.0, Upper_plenum ]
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
    | Some name -> Error ("no bundle region for " ^ name)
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
  then Error "core spectrum: region data and init spectra must be non-empty and match"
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
    let mutable it_b = 0 in
    let mutable dk = 1.0 in
    while it_b < 2000 && dk > 1e-8 do
      ignore (sweep m bp ~node_region ~k bst);
      let p_new = production m bp ~node_region bst in
      let k_new = k *. p_new /. p_old in
      dk <- Float.abs (k_new -. k);
      k <- k_new;
      p_old <- p_new;
      it_b <- it_b + 1
    done;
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
    while outer < max_outer && not fine_done do
      let cg_its = sweep m pr ~node_region ~k st in
      let p_new = production m pr ~node_region st in
      let k_new = k *. p_new /. p_old in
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
      if dk < tol && change < 10.0 *. tol then fine_done <- true
    done;
    let all, ax, rad = currents m pr ~node_region st in
    Ok
      { k_eff = k
      ; outers = outer
      ; region_flux = spec_old
      ; region_current = all
      ; region_current_axial = ax
      ; region_current_radial = rad
      ; region_volume =
          Array.map
            (fun nodes -> Array.fold_left (fun s i -> s +. m.vol.(i)) 0.0 nodes)
            m.region_nodes
      ; node_phi = st.phi
      })
;;
