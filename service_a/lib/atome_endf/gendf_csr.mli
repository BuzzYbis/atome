@@ (* SPDX-License-Identifier: MIT *) portable

(** Internal CSR scattering and column-normalized fission-spectrum matrix builders. *)

open Atome_units

(* - types section - *)

type sparse_entry =
  { dst : Group_idx.dst
  ; src : Group_idx.src
  ; value : float
  }

type csr_scatter =
  { n_rows : int
  ; n_cols : int
  ; indptr : int array
  ; indices : int array
  ; values : float array
  }

type row_bucket

(* - functions section - *)

val empty_csr : ng:int -> keep_diag:bool -> csr_scatter
val make_row_bucket : unit -> row_bucket
val push_row_bucket : row_bucket -> int -> float -> unit
val csr_of_row_buckets : ng:int -> keep_diag:bool -> row_bucket array -> csr_scatter
val csr_of_buckets : ng:int -> keep_diag:bool -> (int * float) list array -> csr_scatter

val csr_col_normalized_of_buckets
  :  ng:int
  -> (int * float) list array
  -> csr_scatter option
