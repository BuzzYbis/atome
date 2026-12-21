@@ (* SPDX-License-Identifier: MIT *) portable

(** Allocation-free string-array lookup shared by the bundle validators and the group
    collapse. *)

(* - functions section - *)

(** Index of the first element equal to [needle], or [Null]. *)
val find_index_null : string array -> string -> int or_null
[@@zero_alloc]

(** True iff every element is finite. *)
val all_finite : float array -> bool
[@@zero_alloc]

(** True iff every element is strictly positive and finite. *)
val all_pos_finite : float array -> bool
[@@zero_alloc]

(** True iff every element is non-negative and finite. *)
val all_nonneg_finite : float array -> bool
[@@zero_alloc]

(** True iff every element is finite and within [[lo, hi]]. *)
val all_in_range : float array -> lo:float -> hi:float -> bool
[@@zero_alloc]

(** Maximum absolute value across [arr] (0.0 for an empty array). *)
val max_abs_f64 : float array -> float

(** True iff [needle] occurs as a substring of [haystack]. *)
val contains_substring : haystack:string -> needle:string -> bool
[@@zero_alloc]
