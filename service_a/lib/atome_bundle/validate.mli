@@ (* SPDX-License-Identifier: MIT *) portable

(** Bundle invariant checker run prior to HDF5 emission.

    Verifies:
    - strictly descending positive energy grid ([E_0 > ... > E_G > 0]);
    - safe, non-duplicate region IDs and positive velocity/grid arrays;
    - non-negative [sigma_inf], strictly positive [f_factors], normalized fission spectra
      and decay branchings;
    - CSR matrix bounds/finiteness and NJOY GROUPR [l = 0] scattering diagonal closure;
    - schema 2.0 symmetric PSD covariance matrices and lower-triangular Cholesky factors. *)

(* - functions section - *)

(** Layer 1 zero-alloc CSR invariant check returning an immediate status and bad
    index/size. *)
val validate_csr_u : int -> Types.csr_matrix -> #(Atome_error.Csr_status.t * int)
[@@zero_alloc strict]

(** Runs all structural, physical, and numerical invariant checks on [bundle]. *)
val validate_bundle : Types.bundle -> (unit, Atome_error.Validate.t) result
