(* SPDX-License-Identifier: MIT *)

(** Thin OCaml bindings over [hdf5_stubs.c]. Calls serialize under a C mutex because
    libhdf5 may be built without thread-safety; object time tracking is disabled on
    creation so identical inputs yield byte-identical HDF5 files. *)

(* - types section - *)

(** Opaque custom-block HDF5 file handle managed by [hdf5_stubs.c]. *)
type file

(* - externals section - *)

(* --------------------------------- UNSAFE --------------------------------- *)
(* SAFETY: Native C23 stubs in [hdf5_stubs.c] validate every HDF5 handle, dimension
   product, and OCaml array length, and serialize libhdf5 calls under a process-wide mutex
   after releasing the OCaml runtime lock. *)
external libversion : unit -> string @@ portable = "caml_atome_h5_libversion"
external create : string -> file @@ portable = "caml_atome_h5_create"
external open_readonly : string -> file @@ portable = "caml_atome_h5_open_readonly"
external close : file -> unit @@ portable = "caml_atome_h5_close"
external exists : file -> string -> bool @@ portable = "caml_atome_h5_exists"

external read_f64_shaped
  :  file
  -> string
  -> int array * float array
  @@ portable
  = "caml_atome_h5_read_f64_shaped"

external read_f64_flat
  :  file
  -> string
  -> float array
  @@ portable
  = "caml_atome_h5_read_f64_flat"

external read_int_flat
  :  file
  -> string
  -> int array
  @@ portable
  = "caml_atome_h5_read_int_flat"

external read_i64_flat
  :  file
  -> string
  -> int64 array
  @@ portable
  = "caml_atome_h5_read_i64_flat"

external read_strings
  :  file
  -> string
  -> string array
  @@ portable
  = "caml_atome_h5_read_strings"

external write_f64_array
  :  file
  -> string
  -> int array
  -> float array
  -> unit
  @@ portable
  = "caml_atome_h5_write_f64_array"

external write_u32_array
  :  file
  -> string
  -> int array
  -> int array
  -> unit
  @@ portable
  = "caml_atome_h5_write_u32_array"

external write_i32_array
  :  file
  -> string
  -> int array
  -> int array
  -> unit
  @@ portable
  = "caml_atome_h5_write_i32_array"

external write_u8_array
  :  file
  -> string
  -> int array
  -> int array
  -> unit
  @@ portable
  = "caml_atome_h5_write_u8_array"

external write_strings
  :  file
  -> string
  -> int array
  -> string array
  -> unit
  @@ portable
  = "caml_atome_h5_write_strings"
(* --------------------------------- UNSAFE --------------------------------- *)

(* - functions section - *)

let write_f64 file path dims arr = write_f64_array file path dims arr
let write_f64_scalar file path v = write_f64 file path [| 1 |] [| v |]
let write_u32 file path dims arr = write_u32_array file path dims arr
let write_u32_scalar file path v = write_u32 file path [| 1 |] [| v |]
let write_i32 file path dims arr = write_i32_array file path dims arr
let write_i32_scalar file path v = write_i32 file path [||] [| v |]
let write_u8 file path dims arr = write_u8_array file path dims arr

let with_new_file path f =
  let fid = create path in
  Fun.protect ~finally:(fun () -> close fid) (fun () -> f fid)
;;

let with_readonly_file path f =
  let fid = open_readonly path in
  Fun.protect ~finally:(fun () -> close fid) (fun () -> f fid)
;;
