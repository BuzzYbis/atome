(* SPDX-License-Identifier: MIT *)

(** Internal Superphénix composition defaults, channel geometry, hexagonal-prism
    first-flight escape probabilities, and colorset current helpers for [Collapse]. *)

module F = Stdlib_upstream_compatible.Float_u

(* - constants section - *)

(** Natural-Na atomic density at 720 K [atom/b-cm], matching
    [service_b/crates/atome-cli/src/sfr_bench.rs]. *)
let spx_n_na_pure_720k = 0.022185634558

(** Constructs one Superphénix 1 homogenized mixture (in [atom/b-cm]) with 316Ti steel and
    natural B4C isotopic splits matching [sfr_bench.rs::density_for_spx_region_in_bundle]. *)
let make_spx_mixture
  ?(u235 = 0.0)
  ?(u238 = 0.0)
  ?(pu238 = 0.0)
  ?(pu239 = 0.0)
  ?(pu240 = 0.0)
  ?(pu241 = 0.0)
  ?(pu242 = 0.0)
  ?(am241 = 0.0)
  ?(o16 = 0.0)
  ~na_f
  ~steel_f
  ?(b10 = 0.0)
  ()
  : (int * float) list
  =
  let base =
    [ 922350, u235
    ; 922380, u238
    ; 942380, pu238
    ; 942390, pu239
    ; 942400, pu240
    ; 942410, pu241
    ; 942420, pu242
    ; 952410, am241
    ; 80160, o16
    ; 110230, na_f *. spx_n_na_pure_720k
    ; 260540, steel_f *. 0.052 *. 0.0585
    ; 260560, steel_f *. 0.052 *. 0.9175
    ; 260570, steel_f *. 0.052 *. 0.0240
    ; 240520, steel_f *. 0.015 *. 0.880
    ; 240530, steel_f *. 0.015 *. 0.120
    ; 280580, steel_f *. 0.009 *. 0.722
    ; 280600, steel_f *. 0.009 *. 0.278
    ; 250550, steel_f *. 0.0015
    ; 420950, steel_f *. 0.0012 *. 0.40
    ; 420980, steel_f *. 0.0012 *. 0.60
    ]
  in
  let with_b4c =
    if b10 > 0.0
    then
      (50100, b10)
      :: (50110, b10 /. 9.0)
      :: (60120, b10 /. 0.90 *. 0.25)
      :: (60000, b10 /. 0.90 *. 0.25)
      :: base
    else base
  in
  List.filter (fun (_, d) -> d > 0.0) with_b4c
;;

(** Default Superphénix 1 homogenized inner-core MOX atom densities [at/b-cm] matching
    [service_b/crates/atome-cli/src/sfr_bench.rs::density_for_spx_region_in_bundle] (95.5%
    TD MOX, 15.70% Pu+Am, 316Ti steel, 720 K sodium). Used by
    [solve_slowing_down_spectrum] when no custom mixture is provided. *)
let default_spx_ic_mox_mixture : (int * float) list =
  make_spx_mixture
    ~u235:0.0000177
    ~u238:0.0070635
    ~pu238:0.0000026
    ~pu239:0.0009258
    ~pu240:0.0002967
    ~pu241:0.0000633
    ~pu242:0.0000198
    ~am241:0.0000106
    ~o16:0.0166320
    ~na_f:0.3384
    ~steel_f:0.2450
    ()
;;

(** All 11 Superphénix 1 region specs: [(region_id, temp_k, vol_cm3, b2_ext, mixture)].
    Fuel/blankets run at 900 K; sodium, steel diluent, reflector, and B4C absorber at
    720 K. *)
let default_spx_region_mixtures : (string * float * (int * float) list) list =
  let oc_mox =
    make_spx_mixture
      ~u235:0.0000169
      ~u238:0.0067283
      ~pu238:0.0000033
      ~pu239:0.0011617
      ~pu240:0.0003723
      ~pu241:0.0000794
      ~pu242:0.0000248
      ~am241:0.0000133
      ~o16:0.0166320
      ~na_f:0.3384
      ~steel_f:0.2450
      ()
  in
  let blanket =
    make_spx_mixture
      ~u235:0.0000270
      ~u238:0.0107730
      ~o16:0.0216000
      ~na_f:0.34
      ~steel_f:0.20
      ()
  in
  let abs_b4c = make_spx_mixture ~na_f:0.38 ~steel_f:0.26 ~b10:0.0200 () in
  let foll = make_spx_mixture ~na_f:0.82 ~steel_f:0.18 () in
  let dimep = make_spx_mixture ~na_f:0.28 ~steel_f:0.72 () in
  let guide = make_spx_mixture ~na_f:0.55 ~steel_f:0.45 () in
  let refl = make_spx_mixture ~na_f:0.16 ~steel_f:0.84 () in
  [ "ic_mox", 900.0, default_spx_ic_mox_mixture
  ; "oc_mox", 900.0, oc_mox
  ; "rad_blanket", 900.0, blanket
  ; "ax_blanket", 900.0, blanket
  ; "scp_abs", 720.0, abs_b4c
  ; "scp_foll", 720.0, foll
  ; "sac_abs", 720.0, abs_b4c
  ; "dimep_dil", 720.0, dimep
  ; "neutron_guide", 720.0, guide
  ; "steel_refl", 720.0, refl
  ; "na_plenum", 720.0, foll
  ]
;;

(** MOX regions: the sodium the void branch removes. *)
let spx_mox_regions = [ "ic_mox"; "oc_mox" ]

(** Fuel-zone regions: the homogenized mixtures the temperature branches heat. *)
let spx_fuel_zone_regions = [ "ic_mox"; "oc_mox"; "rad_blanket"; "ax_blanket" ]

(** Fuel temperatures [K] of the temperature branches. The nominal data (900 K) is the
    fourth point; Service B interpolates in [ln T] between neighbouring points. *)
let spx_branch_temperatures_k = [ 600.0; 1500.0; 2500.0 ]

(* - types section - *)

type channel_current =
  | Rational_chord
  | Colorset_first_flight

type prism_escape =
  { esc_lo : float array (** bin lower in-plane distance [cm] *)
  ; esc_hi : float array (** bin upper in-plane distance [cm] *)
  ; esc_w : float array (** bin probability (sums to 1) *)
  ; esc_mean_s : float (** mean in-plane distance [cm] *)
  ; esc_gl_cos : float array (** [cos u_k] for Gauss-Legendre nodes on [[0, pi/2]] *)
  ; esc_gl_w_cos2 : float array (** [w_k * cos^2 u_k] *)
  }

(* - internal helpers section - *)

let spx_region_geom reg_id =
  match reg_id with
  | "ic_mox" -> 5.272e6, 0.0
  | "oc_mox" -> 4.662e6, 0.0
  | "rad_blanket" -> 9.990e6, 0.0
  | "ax_blanket" -> 5.960e6, 0.0
  | "scp_abs" -> 5.83e5, 1.5e-4
  | "scp_foll" -> 6.66e5, 0.0
  | "sac_abs" -> 8.32e4, 1.5e-4
  | "dimep_dil" -> 9.99e5, 0.0
  | "neutron_guide" -> 1.66e5, 0.0
  | "steel_refl" -> 1.615e7, 2.0e-4
  | "na_plenum" -> 6.471e6, 6.0e-4
  | _ -> 5.0e6, 0.0
;;

(** Mean chord [cm] of the single-assembly channels (DIMEP diluent, SCP / SAC absorbers
    and followers, neutron guide): [4 A / P] of the hexagonal assembly cross-section, i.e.
    the 17.90 cm pitch. These steel / sodium channels are narrower than the neutron mean
    free path in the iron and sodium resonance windows, so the window current is bounded
    by the channel width (see [normalize_phi_and_current]). Extended regions return
    [None]. *)
let spx_channel_chord_cm reg_id =
  match reg_id with
  | "dimep_dil" | "scp_foll" | "scp_abs" | "sac_abs" | "neutron_guide" -> Some 17.90
  | _ -> None
;;

(* Channel current: first-flight colorset *)

(** [n]-point Gauss-Legendre nodes and weights on [[a, b]] (Newton iteration on [P_n]). *)
let gauss_legendre ~n ~a ~b =
  let x = Array.make n 0.0 in
  let w = Array.make n 0.0 in
  let xm = 0.5 *. (b +. a) in
  let xl = 0.5 *. (b -. a) in
  let fn = Float.of_int n in
  for i = 0 to ((n + 1) / 2) - 1 do
    let mutable z = Float.cos (Float.pi *. (Float.of_int i +. 0.75) /. (fn +. 0.5)) in
    let mutable pp = 1.0 in
    let mutable dz = 1.0 in
    let mutable it = 0 in
    while Float.abs dz > 1e-15 && it < 100 do
      let mutable p1 = 1.0 in
      let mutable p2 = 0.0 in
      for j = 1 to n do
        let p3 = p2 in
        p2 <- p1;
        let fj = Float.of_int j in
        p1 <- ((((2.0 *. fj) -. 1.0) *. z *. p2) -. ((fj -. 1.0) *. p3)) /. fj
      done;
      pp <- fn *. ((z *. p1) -. p2) /. ((z *. z) -. 1.0);
      dz <- p1 /. pp;
      z <- z -. dz;
      it <- it + 1
    done;
    x.(i) <- xm -. (xl *. z);
    x.(n - 1 - i) <- xm +. (xl *. z);
    w.(i) <- 2.0 *. xl /. ((1.0 -. (z *. z)) *. pp *. pp);
    w.(n - 1 - i) <- w.(i)
  done;
  x, w
;;

(** Bickley-Naylor function [Ki_3(x) = int_0^{pi/2} cos^2 u exp (-x / cos u) du] using
    precomputed [cos u_k] and [w_k * cos^2 u_k]. Checked [@zero_alloc]. *)
let[@zero_alloc] bickley_ki3_u ~(cos_u : float array) ~(w_cos2 : float array) (x : float#)
  : float#
  =
  let xf = F.to_float x in
  let n = Array.length cos_u in
  let mutable s = 0.0 in
  for k = 0 to n - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [hex_prism_escape] sizes [cos_u] and [w_cos2] identically to [n = 24]. *)
    let c = Array.unsafe_get cos_u k in
    s <- s +. (Array.unsafe_get w_cos2 k *. Float.exp (-.xf /. c))
    (* ------------------------------- UNSAFE ------------------------------- *)
  done;
  F.of_float s
;;

(* - functions section - *)

(** In-plane distance from a uniform interior point of a regular hexagon (flat-to-flat
    [pitch_cm]) to its boundary along a uniform in-plane direction: a 96 x 96 midpoint
    grid of the bounding box (points inside the hexagon) times 96 directions, binned into
    256 equal-width bins. With 3D-isotropic directions the distance is [s / sin theta],
    which [prism_escape_terms] integrates exactly in the polar angle. *)
let hex_prism_escape ~pitch_cm =
  let half = 0.5 *. pitch_cm in
  let ymax = pitch_cm /. Float.sqrt 3.0 in
  let normals = [| 0.0; Float.pi /. 3.0; 2.0 *. Float.pi /. 3.0 |] in
  let nx = Array.map Float.cos normals in
  let ny = Array.map Float.sin normals in
  let n_grid = 96 in
  let n_dir = 96 in
  let n_bins = 256 in
  let s_max = 2.0 *. ymax in
  let width = s_max /. Float.of_int n_bins in
  let counts = Array.make n_bins 0.0 in
  let mutable total = 0.0 in
  let mutable sum_s = 0.0 in
  for ix = 0 to n_grid - 1 do
    for iy = 0 to n_grid - 1 do
      let x = ((Float.of_int ix +. 0.5) /. Float.of_int n_grid *. pitch_cm) -. half in
      let y = ((Float.of_int iy +. 0.5) /. Float.of_int n_grid *. 2.0 *. ymax) -. ymax in
      let inside =
        Float.abs ((nx.(0) *. x) +. (ny.(0) *. y)) <= half
        && Float.abs ((nx.(1) *. x) +. (ny.(1) *. y)) <= half
        && Float.abs ((nx.(2) *. x) +. (ny.(2) *. y)) <= half
      in
      if inside
      then
        for id = 0 to n_dir - 1 do
          let a = 2.0 *. Float.pi *. (Float.of_int id +. 0.5) /. Float.of_int n_dir in
          let dx = Float.cos a in
          let dy = Float.sin a in
          let mutable s = Float.infinity in
          for k = 0 to 2 do
            let nd = (nx.(k) *. dx) +. (ny.(k) *. dy) in
            let nr = (nx.(k) *. x) +. (ny.(k) *. y) in
            if Float.abs nd > 1e-15
            then (
              let t = if nd > 0.0 then (half -. nr) /. nd else (-.half -. nr) /. nd in
              if t < s then s <- t)
          done;
          let b = Int.min (n_bins - 1) (Int.max 0 (Float.to_int (s /. width))) in
          counts.(b) <- counts.(b) +. 1.0;
          total <- total +. 1.0;
          sum_s <- sum_s +. s
        done
    done
  done;
  let n_total = total in
  let ux, uw = gauss_legendre ~n:24 ~a:0.0 ~b:(0.5 *. Float.pi) in
  let esc_gl_cos = Array.map Float.cos ux in
  let esc_gl_w_cos2 = Array.mapi (fun k w -> w *. esc_gl_cos.(k) *. esc_gl_cos.(k)) uw in
  { esc_lo = Array.init n_bins (fun b -> Float.of_int b *. width)
  ; esc_hi = Array.init n_bins (fun b -> Float.of_int (b + 1) *. width)
  ; esc_w = Array.map (fun c -> c /. n_total) counts
  ; esc_mean_s = sum_s /. n_total
  ; esc_gl_cos
  ; esc_gl_w_cos2
  }
;;

(** Zero-allocation unboxed [(P, (1 - P) / sigma)] for [esc] at [sigma] [1/cm]. *)
let[@zero_alloc] prism_escape_terms_u (esc : prism_escape) (sigma : float#)
  : #(float# * float#)
  =
  let sf = F.to_float sigma in
  if not (sf > 1e-9)
  then #(#1.0, F.of_float (0.5 *. Float.pi *. esc.esc_mean_s))
  else (
    let n = Array.length esc.esc_w in
    let cos_u = esc.esc_gl_cos in
    let w_cos2 = esc.esc_gl_w_cos2 in
    let mutable p = 0.0 in
    let mutable q = 0.0 in
    let mutable k_lo =
      F.to_float (bickley_ki3_u ~cos_u ~w_cos2 (F.of_float (sf *. esc.esc_lo.(0))))
    in
    for b = 0 to n - 1 do
      let x_lo = sf *. esc.esc_lo.(b) in
      let x_hi = sf *. esc.esc_hi.(b) in
      let k_hi = F.to_float (bickley_ki3_u ~cos_u ~w_cos2 (F.of_float x_hi)) in
      let wb = esc.esc_w.(b) in
      if wb > 0.0
      then (
        let mean_ki2 = (k_lo -. k_hi) /. (x_hi -. x_lo) in
        p <- p +. (wb *. mean_ki2);
        q <- q +. (wb *. (1.0 -. mean_ki2)));
      k_lo <- k_hi
    done;
    #(F.of_float p, F.of_float (q /. sf)))
;;

(** [(P, (1 - P) / sigma)] for the infinite prism of [esc] at total cross section [sigma]
    [1/cm]: [P = <Ki_2 (sigma s)>] is the 3D-isotropic first-flight escape probability of
    a uniform interior source, each distance bin integrated exactly
    ([int Ki_2 = -Ki_3 / sigma]). [(1 - P) / sigma] tends to [pi/2 <s>] when the prism is
    transparent (the rational [1 / (sigma + 1/l)] gives [l]). *)
let prism_escape_terms esc sigma =
  let #(p, q) = prism_escape_terms_u esc (F.of_float sigma) in
  F.to_float p, F.to_float q
;;

(** Region-averaged current spectrum of a single-assembly channel (first-flight colorset,
    3D-isotropic average of the gradient directions):
    [J(g) = (1 - P) phi(g) / (3 Sigma_tr(g)) + P J_n(g)], [P] the escape probability of
    the prism at [Sigma_tr(g)], [J_n] the B1 current [phi / (3 Sigma_tr)] of the
    neighbours weighted by [neighbours] (coupling, any positive scale; empty = no
    in-streaming). A neutron reaching a point of the channel was last emitted either in
    the channel (first term) or in the surrounding medium, from which it streamed in
    without colliding (second term). When the neighbours equal the channel this is the B1
    current; for an opaque channel too; the rational form [phi / (3 (Sigma_tr + 1/l))] is
    the same expression with the Wigner [P] and no in-streaming. *)
let colorset_channel_current
  esc
  ~(mac_tr : float array)
  ~(phi : float array)
  ~(neighbours : (float * float array * float array) list)
  =
  let g_fine = Array.length phi in
  let w_sum = List.fold_left (fun acc (w, _, _) -> acc +. w) 0.0 neighbours in
  Array.init g_fine (fun g ->
    let #(p_u, q_u) = prism_escape_terms_u esc (F.of_float mac_tr.(g)) in
    let p = F.to_float p_u in
    let own = F.to_float q_u *. phi.(g) /. 3.0 in
    if w_sum > 0.0
    then (
      let j_n =
        List.fold_left
          (fun acc (w, phi_n, tr_n) ->
            let t = tr_n.(g) in
            if t > 0.0 then acc +. (w *. phi_n.(g) /. (3.0 *. t)) else acc)
          0.0
          neighbours
        /. w_sum
      in
      own +. (p *. j_n))
    else own)
;;

(** Coupled interface geometry for Superphenix 1 nodal diffusion:
    [(reg_a, reg_b, A_ab/d_ab)] in [cm], matching [sfr_bench.rs] nodal diffusion weights
    between adjacent core regions. *)
let spx_coupling_pairs : (string * string * float) list =
  [ "ic_mox", "oc_mox", 1730.0
  ; "ic_mox", "ax_blanket", 4218.0
  ; "ic_mox", "dimep_dil", 12400.0
  ; "ic_mox", "scp_foll", 4132.0
  ; "oc_mox", "rad_blanket", 2423.0
  ; "oc_mox", "ax_blanket", 3730.0
  ; "oc_mox", "scp_foll", 10330.0
  ; "oc_mox", "neutron_guide", 344.0
  ; "rad_blanket", "neutron_guide", 688.0
  ; "rad_blanket", "steel_refl", 4986.0
  ; "rad_blanket", "na_plenum", 8325.0
  ; "ax_blanket", "na_plenum", 13245.0
  ; "scp_foll", "na_plenum", 666.0
  ; "scp_abs", "na_plenum", 1554.0
  ; "scp_abs", "scp_foll", 388.0
  ; "sac_abs", "na_plenum", 222.0
  ; "sac_abs", "scp_foll", 55.5
  ; "dimep_dil", "na_plenum", 500.0
  ; "steel_refl", "na_plenum", 6717.0
  ]
;;
