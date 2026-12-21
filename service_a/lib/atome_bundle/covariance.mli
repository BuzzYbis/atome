@@ (* SPDX-License-Identifier: MIT *) portable

(** Multigroup relative covariances (bundle schema 2.0.0) from NJOY ERRORR tapes.

    For each nuclide, keeps diagonal and cross blocks for reactions in canonical order:
    elastic (2), inelastic (4), (n,2n) (16), fission (18), capture (102), nubar (452 or
    456), and prompt fission spectrum (1018). The assembled matrix [C] is symmetrized,
    projected onto the PSD cone, and factored as lower-triangular [L] satisfying
    [L L^T = C_clip]. *)

(* - types section - *)

type clip =
  { clipped : float array (** PSD, symmetric, non-negative diagonal *)
  ; frobenius_rel : float (** [||C - C_clip||_F / ||C||_F], 0 when unclipped *)
  ; n_negative : int (** eigenvalues below round-off tolerance *)
  ; min_eigenvalue : float (** minimum eigenvalue of symmetrized input *)
  ; sqrt_factor : float array (** [B = V diag(sqrt(max(w, 0)))], [B B^T = C_clip] *)
  }

type factor =
  { l : float array (** lower-triangular factor, row-major *)
  ; llt_max_abs_err : float (** [max |L L^T - C_clip|] *)
  ; cholesky : bool (** [false] when rank-robust square-root fallback was selected *)
  ; zero_pivots : int (** zero columns in the Cholesky attempt *)
  }

type nuclide_report =
  { cov : Types.nuclide_covariance
  ; dropped : int list (** present reactions not in the canonical kept set *)
  ; n_negative : int
  ; min_eigenvalue : float
  ; factor_cholesky : bool
  ; zero_pivots : int
  ; llt_max_abs_err : float
  }

(* - functions section - *)

(** Frobenius norm [sqrt(sum_ij a_ij^2)]. *)
val frobenius : float array -> float

(** Orthogonal eigendecomposition [A = V diag(w) V^T] of [(a0 + a0^T) / 2]. Eigenvector
    [k] is column [k] of [V]. *)
val sym_eigen : float array -> int -> float array * float array

(** Projects [(C + C^T) / 2] onto the PSD cone by clamping negative eigenvalues. *)
val psd_clip : float array -> int -> clip

(** Semi-definite Cholesky factor [L] of symmetric PSD [c] (zeroing pivots below
    [rel_pivot_tol * max_diag]); returns [(L, zero_column_count)]. *)
val semidefinite_cholesky
  :  ?rel_pivot_tol:float
  -> float array
  -> int
  -> float array * int

(** Computes a lower-triangular [L] with non-negative diagonal such that [L L^T = B B^T]. *)
val lower_factor_of_square_root : float array -> int -> float array

(** Maximum entrywise error [max |(L L^T)_ij - C_ij|] over the lower triangle. *)
val max_abs_llt_error : float array -> float array -> int -> float

(** Maximum diagonal entry [max(0, max_i c_{ii})] of row-major [n x n] matrix [c]. *)
val max_diagonal : float array -> int -> float

(** Factors [cl.clipped], switching to a square-root factor fallback when Cholesky
    reconstruction residual exceeds [1e-12 * max_diag]. *)
val factor_of_clip : ?rel_pivot_tol:float -> clip -> int -> factor

(** Assembles, validates, PSD-clips, and factors one nuclide's covariance matrix from its
    parsed ERRORR tapes [(path, tape)]. Returns [(None, dropped)] if no kept reaction
    appears. *)
val assemble_nuclide
  :  zai:Atome_units.Nuclide_id.t
  -> energy_bounds_ev:float array
  -> (string * Atome_endf.Errorr.tape) list
  -> (nuclide_report option * int list, Atome_error.Covariance.t) result

(** Computes schema 2.0 covariances (ascending ZAI) and diagnostic log lines from parsed
    ERRORR tapes. *)
val covariances_of_tapes
  :  ?log:Atome_log.t
  -> energy_bounds_ev:float array
  -> nuclide_zais:int list
  -> ?mat_liso:(int * int) list
  -> (string * Atome_endf.Errorr.tape) list
  -> (Types.nuclide_covariance array, Atome_error.Covariance.t) result

(** Parses ERRORR files concurrently across domains and runs [covariances_of_tapes] in
    deterministic input order. *)
val covariances_of_files
  :  ?log:Atome_log.t
  -> energy_bounds_ev:float array
  -> nuclide_zais:int list
  -> ?mat_liso:(int * int) list
  -> string list
  -> (Types.nuclide_covariance array, Atome_error.Covariance.t) result

(** Attaches [/uq/covariances] (and compatible [pin_form_factors] when [base] carries
    none) from [cov_source] onto [base], preserving all cross-section, branch, and SPH
    tables of [base] verbatim. Validates matching energy grids and that every covariance
    ZAI exists in [base.nuclides]. *)
val attach_covariances
  :  base:Types.bundle
  -> cov_source:Types.bundle
  -> (Types.bundle, Atome_error.Covariance.t) result
