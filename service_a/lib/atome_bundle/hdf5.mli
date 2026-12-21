@@ (* SPDX-License-Identifier: MIT *) portable

(** HDF5 read/write bindings backed by native C stubs.

    Calls are thread-safe (serialized internally) and disable HDF5 object time tracking on
    file creation so identical inputs produce byte-identical outputs. *)

(* - types section - *)

(** Opaque lifecycle-tracked HDF5 file handle backed by a C custom block with finalizer
    and mutex-guarded closed state. *)
type file

(* - functions section - *)

(** Returns the runtime libhdf5 version string (e.g. ["1.14.6"]). *)
val libversion : unit -> string

(** Creates or truncates an HDF5 file at [path] and returns its handle. *)
val create : string -> file

(** Opens an existing HDF5 file at [path] in read-only mode. *)
val open_readonly : string -> file

(** Closes an open HDF5 file handle. *)
val close : file -> unit

(** [exists file path] returns [true] iff every group/dataset along [path] exists. *)
val exists : file -> string -> bool

(** Opens a new HDF5 file at [path], runs [f fid], and guarantees [close fid]. *)
val with_new_file : string -> (file -> 'a) -> 'a

(** Opens [path] read-only, runs [f fid], and guarantees [close fid]. *)
val with_readonly_file : string -> (file -> 'a) -> 'a

(** Writes a flat [float array] as IEEE float64 with shape [dims] (creating parent
    groups). *)
val write_f64 : file -> string -> int array -> float array -> unit

(** Writes a 1-element float64 dataset at [path]. *)
val write_f64_scalar : file -> string -> float -> unit

(** Writes an [int array] as unsigned 32-bit integers ([0 .. 0xffff_ffff]). *)
val write_u32 : file -> string -> int array -> int array -> unit

(** Writes a 1-element uint32 dataset at [path]. *)
val write_u32_scalar : file -> string -> int -> unit

(** Writes an [int array] as signed 32-bit integers with shape [dims]. *)
val write_i32 : file -> string -> int array -> int array -> unit

(** Writes a scalar (rank-0) int32 dataset at [path]. *)
val write_i32_scalar : file -> string -> int -> unit

(** Writes an [int array] as unsigned 8-bit integers ([0 .. 255]). *)
val write_u8 : file -> string -> int array -> int array -> unit

(** Writes a fixed-length null-terminated C-string dataset ([H5T_STR_NULLTERM]) with shape
    [dims]. *)
val write_strings : file -> string -> int array -> string array -> unit

(** Reads a float64 dataset, returning [(dims, flat_values)]. *)
val read_f64_shaped : file -> string -> int array * float array

(** Reads a float64 dataset as a flat [float array]. *)
val read_f64_flat : file -> string -> float array

(** Reads an integer dataset as a flat [int array]. *)
val read_int_flat : file -> string -> int array

(** Reads an integer dataset as a flat [int64 array]. *)
val read_i64_flat : file -> string -> int64 array

(** Reads a variable- or fixed-length HDF5 string dataset. *)
val read_strings : file -> string -> string array
