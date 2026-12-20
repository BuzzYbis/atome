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
