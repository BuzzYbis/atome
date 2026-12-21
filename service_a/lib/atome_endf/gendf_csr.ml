(* SPDX-License-Identifier: MIT *)

(** Internal CSR scattering and prompt-fission-spectrum matrix builders for [Gendf]. *)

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

(* - functions section - *)

(** Builds an empty [ng x ng] CSR matrix; when [keep_diag = true] pre-allocates zero
    diagonal entries so downstream GROUPR closure checks always see a diagonal slot. *)
let empty_csr ~ng ~keep_diag : csr_scatter =
  if keep_diag
  then
    { n_rows = ng
    ; n_cols = ng
    ; indptr = Array.init (ng + 1) (fun i -> i)
    ; indices = Array.init ng (fun i -> i)
    ; values = Array.make ng 0.0
    }
  else
    { n_rows = ng
    ; n_cols = ng
    ; indptr = Array.make (ng + 1) 0
    ; indices = [||]
    ; values = [||]
    }
;;

(** Flat growable per-row scatter bucket avoiding per-entry boxed [(int * float) list]
    allocation churn on large 1968G GENDF tapes. *)
type row_bucket =
  { mutable len : int
  ; mutable idx : int array
  ; mutable vals : float array
  }

let make_row_bucket () = { len = 0; idx = [||]; vals = [||] }

let[@inline] push_row_bucket (b : row_bucket) src v =
  let n = b.len in
  let cap = Array.length b.idx in
  if n = cap
  then (
    let new_cap = if cap = 0 then 8 else cap * 2 in
    let new_idx = Array.make new_cap 0 in
    let new_vals = Array.make new_cap 0.0 in
    if n > 0
    then (
      Array.blit b.idx 0 new_idx 0 n;
      Array.blit b.vals 0 new_vals 0 n);
    b.idx <- new_idx;
    b.vals <- new_vals);
  b.idx.(n) <- src;
  b.vals.(n) <- v;
  b.len <- n + 1
;;

(** Converts flat per-row scatter buckets to a sorted CSR matrix using a single
    [ng]-element accumulator buffer, preserving exact insertion-order summation. *)
let csr_of_row_buckets ~ng ~keep_diag (buckets : row_bucket array) : csr_scatter =
  let acc = Array.make ng 0.0 in
  let seen = Array.make ng false in
  let touched = Array.make ng 0 in
  let indptr = Array.make (ng + 1) 0 in
  let rows_idx = Array.make ng [||] in
  let rows_val = Array.make ng [||] in
  let mutable total_nnz = 0 in
  for dst = 0 to ng - 1 do
    indptr.(dst) <- total_nnz;
    let mutable n_touch = 0 in
    if dst < Array.length buckets
    then (
      let b = buckets.(dst) in
      let b_idx = b.idx in
      let b_vals = b.vals in
      for k = 0 to b.len - 1 do
        let src = b_idx.(k) in
        let v = b_vals.(k) in
        if not seen.(src)
        then (
          seen.(src) <- true;
          touched.(n_touch) <- src;
          n_touch <- n_touch + 1);
        acc.(src) <- acc.(src) +. v
      done);
    if keep_diag && not seen.(dst)
    then (
      seen.(dst) <- true;
      touched.(n_touch) <- dst;
      n_touch <- n_touch + 1);
    (* Sort touched column indices ascending (insertion sort is fast for sparse rows). *)
    for i = 1 to n_touch - 1 do
      let key = touched.(i) in
      let mutable j = i - 1 in
      while j >= 0 && touched.(j) > key do
        touched.(j + 1) <- touched.(j);
        j <- j - 1
      done;
      touched.(j + 1) <- key
    done;
    let mutable row_nnz = 0 in
    for i = 0 to n_touch - 1 do
      let src = touched.(i) in
      if acc.(src) <> 0.0 || (keep_diag && src = dst) then row_nnz <- row_nnz + 1
    done;
    let r_idx = Array.make row_nnz 0 in
    let r_val = Array.make row_nnz 0.0 in
    let mutable p = 0 in
    for i = 0 to n_touch - 1 do
      let src = touched.(i) in
      let v = acc.(src) in
      if v <> 0.0 || (keep_diag && src = dst)
      then (
        r_idx.(p) <- src;
        r_val.(p) <- v;
        p <- p + 1);
      acc.(src) <- 0.0;
      seen.(src) <- false
    done;
    rows_idx.(dst) <- r_idx;
    rows_val.(dst) <- r_val;
    total_nnz <- total_nnz + row_nnz
  done;
  indptr.(ng) <- total_nnz;
  let indices = Array.make total_nnz 0 in
  let values = Array.make total_nnz 0.0 in
  let mutable pos = 0 in
  for dst = 0 to ng - 1 do
    let ri = rows_idx.(dst) in
    let rv = rows_val.(dst) in
    let len = Array.length ri in
    Array.blit ri 0 indices pos len;
    Array.blit rv 0 values pos len;
    pos <- pos + len
  done;
  { n_rows = ng; n_cols = ng; indptr; indices; values }
;;

(** Converts per-row sparse [(src, val)] buckets (stored in reverse insertion order) to a
    sorted CSR matrix using a single [ng]-element accumulator buffer, preserving
    insertion-order summation. *)
let csr_of_buckets ~ng ~keep_diag (buckets : (int * float) list array) : csr_scatter =
  let acc = Array.make ng 0.0 in
  let seen = Array.make ng false in
  let touched = Array.make ng 0 in
  let indptr = Array.make (ng + 1) 0 in
  let rows_idx = Array.make ng [||] in
  let rows_val = Array.make ng [||] in
  let mutable total_nnz = 0 in
  for dst = 0 to ng - 1 do
    indptr.(dst) <- total_nnz;
    let mutable n_touch = 0 in
    let mutable cur = if dst < Array.length buckets then List.rev buckets.(dst) else [] in
    while
      match cur with
      | [] -> false
      | (src, v) :: rest ->
        if not seen.(src)
        then (
          seen.(src) <- true;
          touched.(n_touch) <- src;
          n_touch <- n_touch + 1);
        acc.(src) <- acc.(src) +. v;
        cur <- rest;
        true
    do
      ()
    done;
    if keep_diag && not seen.(dst)
    then (
      seen.(dst) <- true;
      touched.(n_touch) <- dst;
      n_touch <- n_touch + 1);
    (* Sort touched column indices ascending (insertion sort is fast for sparse rows). *)
    for i = 1 to n_touch - 1 do
      let key = touched.(i) in
      let mutable j = i - 1 in
      while j >= 0 && touched.(j) > key do
        touched.(j + 1) <- touched.(j);
        j <- j - 1
      done;
      touched.(j + 1) <- key
    done;
    let mutable row_nnz = 0 in
    for i = 0 to n_touch - 1 do
      let src = touched.(i) in
      if acc.(src) <> 0.0 || (keep_diag && src = dst) then row_nnz <- row_nnz + 1
    done;
    let r_idx = Array.make row_nnz 0 in
    let r_val = Array.make row_nnz 0.0 in
    let mutable p = 0 in
    for i = 0 to n_touch - 1 do
      let src = touched.(i) in
      let v = acc.(src) in
      if v <> 0.0 || (keep_diag && src = dst)
      then (
        r_idx.(p) <- src;
        r_val.(p) <- v;
        p <- p + 1);
      acc.(src) <- 0.0;
      seen.(src) <- false
    done;
    rows_idx.(dst) <- r_idx;
    rows_val.(dst) <- r_val;
    total_nnz <- total_nnz + row_nnz
  done;
  indptr.(ng) <- total_nnz;
  let indices = Array.make total_nnz 0 in
  let values = Array.make total_nnz 0.0 in
  let mutable pos = 0 in
  for dst = 0 to ng - 1 do
    let ri = rows_idx.(dst) in
    let rv = rows_val.(dst) in
    let len = Array.length ri in
    Array.blit ri 0 indices pos len;
    Array.blit rv 0 values pos len;
    pos <- pos + len
  done;
  { n_rows = ng; n_cols = ng; indptr; indices; values }
;;

(** Column-normalizes sparse [(src, val)] buckets into a CSR matrix using only O(G)
    scratch memory. Returns [None] if all columns are empty/zero. *)
let csr_col_normalized_of_buckets ~ng (buckets : (int * float) list array)
  : csr_scatter option
  =
  let raw_csr = csr_of_buckets ~ng ~keep_diag:false buckets in
  let col_sum = Array.make ng 0.0 in
  let nnz = Array.length raw_csr.indices in
  for k = 0 to nnz - 1 do
    let v = raw_csr.values.(k) in
    if v > 0.0
    then (
      let src = raw_csr.indices.(k) in
      col_sum.(src) <- col_sum.(src) +. v)
  done;
  let col_inv = Array.make ng 0.0 in
  let mutable any_col = false in
  for src = 0 to ng - 1 do
    if col_sum.(src) > 0.0
    then (
      any_col <- true;
      col_inv.(src) <- 1.0 /. col_sum.(src))
  done;
  if not any_col
  then None
  else (
    let indptr = Array.make (ng + 1) 0 in
    let mutable out_nnz = 0 in
    for dst = 0 to ng - 1 do
      indptr.(dst) <- out_nnz;
      for k = raw_csr.indptr.(dst) to raw_csr.indptr.(dst + 1) - 1 do
        let src = raw_csr.indices.(k) in
        let v = raw_csr.values.(k) in
        if v > 0.0 && col_inv.(src) > 0.0 then out_nnz <- out_nnz + 1
      done
    done;
    indptr.(ng) <- out_nnz;
    let indices = Array.make out_nnz 0 in
    let values = Array.make out_nnz 0.0 in
    let mutable p = 0 in
    for dst = 0 to ng - 1 do
      for k = raw_csr.indptr.(dst) to raw_csr.indptr.(dst + 1) - 1 do
        let src = raw_csr.indices.(k) in
        let v = raw_csr.values.(k) in
        let inv = col_inv.(src) in
        if v > 0.0 && inv > 0.0
        then (
          indices.(p) <- src;
          values.(p) <- v *. inv;
          p <- p + 1)
      done
    done;
    Some { n_rows = ng; n_cols = ng; indptr; indices; values })
;;
