(* SPDX-License-Identifier: MIT *)

(** Allocation-free string-array lookup shared by the bundle validators and the group
    collapse. *)

(* - functions section - *)

let[@zero_alloc] find_index_null (arr : string array) (needle : string) : int or_null =
  let n = Array.length arr in
  let mutable found = -1 in
  let mutable i = 0 in
  while found < 0 && i < n do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= i < n = Array.length arr] is enforced by the loop guard. *)
    if String.equal (Array.unsafe_get arr i) needle
    then found <- i
    else
      i <- i + 1
      (* ------------------------------ UNSAFE ------------------------------ *)
  done;
  if found >= 0 then This found else Null
;;

let[@zero_alloc] all_finite (arr : float array) : bool =
  let n = Array.length arr in
  let mutable ok = true in
  let mutable i = 0 in
  while ok && i < n do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= i < n = Array.length arr] is enforced by the loop guard. *)
    if not (Float.is_finite (Array.unsafe_get arr i)) then ok <- false;
    (* ------------------------------- UNSAFE ------------------------------- *)
    i <- i + 1
  done;
  ok
;;

let[@zero_alloc] all_pos_finite (arr : float array) : bool =
  let n = Array.length arr in
  let mutable ok = true in
  let mutable i = 0 in
  while ok && i < n do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= i < n = Array.length arr] is enforced by the loop guard. *)
    let v = Array.unsafe_get arr i in
    if not (Float.is_finite v && v > 0.0) then ok <- false;
    (* ------------------------------- UNSAFE ------------------------------- *)
    i <- i + 1
  done;
  ok
;;

let[@zero_alloc] all_nonneg_finite (arr : float array) : bool =
  let n = Array.length arr in
  let mutable ok = true in
  let mutable i = 0 in
  while ok && i < n do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= i < n = Array.length arr] is enforced by the loop guard. *)
    let v = Array.unsafe_get arr i in
    if not (Float.is_finite v && v >= 0.0) then ok <- false;
    (* ------------------------------- UNSAFE ------------------------------- *)
    i <- i + 1
  done;
  ok
;;

let[@zero_alloc] all_in_range (arr : float array) ~lo ~hi : bool =
  let n = Array.length arr in
  let mutable ok = true in
  let mutable i = 0 in
  while ok && i < n do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= i < n = Array.length arr] is enforced by the loop guard. *)
    let v = Array.unsafe_get arr i in
    if not (Float.is_finite v && v >= lo && v <= hi) then ok <- false;
    (* ------------------------------- UNSAFE ------------------------------- *)
    i <- i + 1
  done;
  ok
;;

let max_abs_f64 (arr : float array) : float =
  let n = Array.length arr in
  let mutable m = 0.0 in
  for i = 0 to n - 1 do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= i < n = Array.length arr] is enforced by the loop bounds. *)
    let v = Array.unsafe_get arr i in
    (* ------------------------------- UNSAFE ------------------------------- *)
    let av = if v < 0.0 then -.v else v in
    if av > m then m <- av
  done;
  m
;;

let[@zero_alloc] contains_substring ~(haystack : string) ~(needle : string) : bool =
  let hl = String.length haystack in
  let nl = String.length needle in
  if nl = 0
  then true
  else if nl > hl
  then false
  else (
    let mutable found = false in
    let mutable i = 0 in
    while (not found) && i <= hl - nl do
      let mutable j = 0 in
      let mutable eq = true in
      while eq && j < nl do
        if String.get haystack (i + j) <> String.get needle j
        then eq <- false
        else j <- j + 1
      done;
      if eq then found <- true else i <- i + 1
    done;
    found)
;;
