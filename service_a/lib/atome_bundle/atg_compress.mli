(* SPDX-License-Identifier: MIT *)

(** Insight 4: Arithmetic Tensor Geometry (ATG) 4D Bondarenko self-shielding
    [(rx, T, sigma0, g)] and [sigma_s0] low-rank compression analyzer with hard [0.85x]
    anti-bloat gating and [sigma0] monotonicity verification. *)

(* - constants section - *)

(** Hard anti-bloat ratio cap: reject TT/SVD whenever params > 0.85 * dense. *)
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

type scatter_atg_report =
  { zai : int
  ; rel_eps : float
  ; n_groups : int
  ; eps_rank : int
  ; dense_params : int
  ; low_rank_params : int
  ; compression_ratio : float
  ; accepted : bool
  }

type bundle_atg_report =
  { library_id : string
  ; bondarenko : bondarenko_atg_report list
  ; scatter : scatter_atg_report list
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

(** Analyzes 4D Bondarenko [f_factors] [(rx, T, sigma0, g)] compression and [sigma0]
    monotonicity preservation for one nuclide. *)
val analyze_bondarenko_4d
  :  rel_eps:float
  -> Types.bundle
  -> Types.nuclide_data
  -> bondarenko_atg_report

(** Analyzes [P0] scattering matrix [scatter_l.(0)] low-rank structure. *)
val analyze_scatter_svd
  :  rel_eps:float
  -> Types.bundle
  -> Types.nuclide_data
  -> scatter_atg_report

(** Runs both Bondarenko and scattering ATG analyses across all nuclides and [tolerances]. *)
val analyze_bundle : tolerances:float array -> Types.bundle -> bundle_atg_report

(** Formats a [bundle_atg_report] as CSV. *)
val format_csv : bundle_atg_report -> string

(** Writes a [bundle_atg_report] CSV to [path]. *)
val write_csv : path:string -> bundle_atg_report -> unit
