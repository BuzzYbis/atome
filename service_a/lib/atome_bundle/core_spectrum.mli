@@ (* SPDX-License-Identifier: MIT *) portable

(** Fine-group whole-core spectrum: multigroup diffusion on a hexagonal-z node mesh of an
    actual core loading (one node per assembly and axial layer), giving every region its
    flux spectrum and a direction-resolved current spectrum.

    It replaces the 11-region coupling network of
    [Collapse.solve_multiregion_slowing_down_spectra] when a core map is given. The
    network treats each region as one point, so it sees neither the loading (how many
    diluent assemblies, where) nor the direction of the current; this model sees both.
    Region spectra from an ultrafine-group whole-core calculation are the MC2-3 practice
    for fast-reactor cross sections. *)

(* - types section - *)

(** Assembly zone of a core-map entry (the [zone] field of [atome-cli emit-core-map]). *)
type zone =
  | Inner_core
  | Outer_core
  | Radial_blanket
  | Control_rod
  | Shutdown_rod
  | Diluent
  | Neutron_guide
  | Reflector

(** One assembly of a core map: axial hex coordinates and zone. *)
type assembly =
  { q : int
  ; r : int
  ; zone : zone
  }

(** Hexagonal-z node mesh: [n_col] columns of [nz] layers, node [iz * n_col + c]. *)
type layout =
  { pitch_cm : float
  ; cols : assembly array
  ; z_edges_cm : float array (** [nz + 1] ascending *)
  ; node_region : int array (** region index of every node *)
  }

(** Region data per fine group (Atome order, fastest first). *)
type region_data =
  { sig_rem : float array (** [Sigma_t - Sigma_s(g -> g)] [1/cm] *)
  ; diff : float array (** [D = 1 / (3 Sigma_tr)] [cm] *)
  ; nu_sig_f : float array (** [1/cm] *)
  ; chi : float array (** fission spectrum, sums to 1 (zero if not fissile) *)
  ; scat_indptr : int array (** [G + 1], rows are destination groups *)
  ; scat_src : int array (** source group of each entry *)
  ; scat_val : float array (** [Sigma_s(src -> dst)] [1/cm], off-diagonal only *)
  }

(** Converged spectra. Current spectra are direction-weighted sums over nodes and
    Cartesian components: each node's group current is projected onto the unit direction
    of its energy-integrated current (all/radial) or its axial sign. [region_current_face]
    accumulates the volume-weighted 3D face-resolved RMS current density
    [sqrt((1/3) * sum_{d=0..5} J_{i,d}^2 + (1/2) * (J_{i,6}^2 + J_{i,7}^2))] with
    [J_{i,d} = C_{i,d} (phi_i - phi_{j_d}) / A_{i,d}], which equals [||J_i||] identically
    for any uniform gradient (O(2)-invariant) and stays strictly positive under symmetric
    6-face channel in-/out-streaming and counter-flow groups. *)
type solution =
  { k_eff : float
  ; outers : int
  ; region_flux : float array array (** [R][G] volume-integrated flux *)
  ; region_current : float array array (** [R][G] axial + radial *)
  ; region_current_axial : float array array (** [R][G] *)
  ; region_current_radial : float array array (** [R][G] *)
  ; region_current_face : float array array
  (** [R][G] 3D face-resolved RMS current density *)
  ; region_volume : float array (** [R] cm^3 *)
  ; node_phi : float array array (** [G][N] converged node fluxes for warm starts *)
  }

(* - functions section - *)

(** Zone of an [atome-cli emit-core-map] [zone] string ([InnerCoreMox], ...). *)
val zone_of_string : string -> zone option

(** Superphenix hexagonal-z layout of [cols] (assembly pitch [pitch_cm]): [n_plenum]
    layers of the 20 cm lower plenum, [n_blanket] layers of the 30 cm lower blanket,
    [n_active] layers of the 100 cm active core, [n_blanket] layers of the 30 cm upper
    blanket, and [n_plenum] layers of the 20 cm upper plenum (default 18 layers totaling
    200 cm, matching Service B's canonical axial grid), all rods withdrawn (absorber above
    the active core, follower below), as Service B's [build_core_regions_3d]. [region]
    maps a region name ([ic_mox], [scp_foll], ...) to its index ([neutron_guide] falls
    back to [dimep_dil], as in Service B); [Error] names a missing one. *)
val spx_layout
  :  ?n_active:int
  -> ?n_blanket:int
  -> ?n_plenum:int
  -> pitch_cm:float
  -> region:(string -> int option)
  -> assembly array
  -> (layout, Atome_error.Core_spectrum.t) result

(** Power iteration on [layout] with [regions] (indexed as [node_region]): fission source
    [chi_r F / k], one downward Gauss-Seidel sweep over the groups per outer iteration,
    each group solved by Jacobi-preconditioned conjugate gradients. Finite-difference
    coupling [A / (h_i / D_i + h_j / D_j)] between face-sharing nodes, Marshak vacuum
    ([J = phi / 2]) on the outer faces. [init] gives each region's starting spectrum
    ([R][G], e.g. the network solution). Always runs a 12-group broad start to converge
    the branch's eigenvalue and global spatial tilt rapidly; when [init_phi] is provided
    with matching dimensions ([G][N]), the broad start warm-starts from collapsed
    [init_phi] and fine groups are rescaled by the broad-group spatial ratio rather than
    cold-prolonged from [init]. Stops when k changes by less than [tol] and the region
    spectra L1 change by less than [10 tol], or after [max_outer] iterations. *)
val solve
  :  ?log:Atome_log.t
  -> ?max_outer:int
  -> ?tol:float
  -> ?init_phi:float array array
  -> layout
  -> region_data array
  -> init:float array array
  -> (solution, Atome_error.Core_spectrum.t) result
