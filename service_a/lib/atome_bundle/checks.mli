@@ (* SPDX-License-Identifier: MIT *) portable

(** Allocation-free string-array lookup shared by the bundle validators and the group
    collapse. *)

(* - functions section - *)

(** Index of the first element equal to [needle], or [Null]. *)
val find_index_null : string array -> string -> int or_null
[@@zero_alloc]
