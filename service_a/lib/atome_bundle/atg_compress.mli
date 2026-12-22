(* SPDX-License-Identifier: MIT *)

(** Insight 4: Arithmetic Tensor Geometry (ATG) 4D Bondarenko self-shielding
    [(rx, T, sigma0, g)] TT-SVD compression with exact L2-optimal Pool Adjacent Violators
    (PAV) [sigma0] monotonicity projection and hard [0.85x] anti-bloat gating.

    Note: [P0] scattering SVD ([scatter_p0_svd]) was retired after live 33G JEFF-3.3
    benchmarks showed full-rank triangular matrices (0.50x bloat vs. sparse CSR); sparse
    CSR remains the production scattering representation. *)

(* - constants section - *)

(** Hard anti-bloat ratio cap: reject TT whenever params > 0.85 * dense. *)
val anti_bloat_ratio_cap : float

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

(** Compressed 4D Bondarenko table or lossless dense fallback (anti-bloat gated). *)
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

(* - functions section - *)

(** Symmetric cyclic Jacobi eigendecomposition of row-major [n x n] matrix [a]. Returns
    [(evals_desc, evecs_col_major)]. *)
val jacobi_sym_eigen : float array -> int -> float array * float array

(** Thin SVD [A = U * diag(s) * V^T] of row-major [m x n] matrix [a]. Returns
    [(u, s, vt, k)]. *)
val svd_thin
  :  float array
  -> m:int
  -> n:int
  -> float array * float array * float array * int

(** Smallest rank [r >= 1] whose discarded Frobenius tail is [<= rel_eps * ||s||]. *)
val eps_rank : float array -> float -> int

(** Total Cauchy-Crofton bipartition price [sum log2(r_eps)] of a 4D tensor. *)
val total_crofton_price_4d : float array -> int array -> float -> float

(** Applies a local [d x d] linear map along mode [axis] of a 4D tensor. *)
val mode_mul_4d : float array -> int array -> axis:int -> float array -> float array

(** Exact L2-optimal non-decreasing Pool Adjacent Violators (PAV) projection. *)
val pav_increasing : float array -> float array

(** Exact L2-optimal non-increasing Pool Adjacent Violators (PAV) projection. *)
val pav_decreasing : float array -> float array

(** Projects every monotone [(rx, T, g)] slice of [rec_f] along sorted [sigma0] onto the
    monotone cone matching [orig], guaranteeing [mono_violations = 0]. *)
val project_monotone_sigma0
  :  int array
  -> int array
  -> float array
  -> float array
  -> float array

(** Compresses 4D Bondarenko [f_factors] [(rx, T, sigma0, g)] with PAV monotonicity
    projection and automatic [0.85x] anti-bloat fallback to dense storage. *)
val compress_bondarenko_4d
  :  rel_eps:float
  -> Types.bundle
  -> Types.nuclide_data
  -> bondarenko_atg_compressed

(** Reconstructs a [bondarenko_atg_compressed] table with PAV monotonicity applied. *)
val reconstruct_bondarenko_4d
  :  sigma0_grid_b:Atome_units.Units.barn Atome_units.Units.qty array
  -> float array
  -> bondarenko_atg_compressed
  -> float array

(** Analyzes 4D Bondarenko [f_factors] [(rx, T, sigma0, g)] compression after PAV [sigma0]
    monotonicity projection for one nuclide. *)
val analyze_bondarenko_4d
  :  rel_eps:float
  -> Types.bundle
  -> Types.nuclide_data
  -> bondarenko_atg_report

(** Runs PAV-projected Bondarenko ATG analysis across all nuclides and [tolerances]. *)
val analyze_bundle : tolerances:float array -> Types.bundle -> bundle_atg_report

(** Formats a [bundle_atg_report] as CSV. *)
val format_csv : bundle_atg_report -> string

(** Writes a [bundle_atg_report] CSV to [path]. *)
val write_csv : path:string -> bundle_atg_report -> unit
