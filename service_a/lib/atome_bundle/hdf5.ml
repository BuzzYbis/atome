(* SPDX-License-Identifier: MIT *)

(** Thin OCaml bindings over [hdf5_stubs.c]. Calls serialize under a C mutex because
    libhdf5 may be built without thread-safety; object time tracking is disabled on
    creation so identical inputs yield byte-identical HDF5 files. *)

(* - types section - *)

type file = int64

(* - externals section - *)

(* --------------------------------- UNSAFE --------------------------------- *)
(* SAFETY: Native C23 stubs in [hdf5_stubs.c] validate every HDF5 handle, dimension
   product, and OCaml/Bigarray buffer length, and serialize libhdf5 calls under a
   process-wide mutex after releasing the OCaml runtime lock. *)
external libversion : unit -> string = "caml_atome_h5_libversion"
external create : string -> file = "caml_atome_h5_create"
external open_readonly : string -> file = "caml_atome_h5_open_readonly"
external close : file -> unit = "caml_atome_h5_close"
external exists : file -> string -> bool = "caml_atome_h5_exists"

external read_f64_shaped_ba
  :  file
  -> string
  -> int array * (float, Bigarray.float64_elt, Bigarray.c_layout) Bigarray.Array1.t
  = "caml_atome_h5_read_f64_shaped"

external read_f64_ba
  :  file
  -> string
  -> (float, Bigarray.float64_elt, Bigarray.c_layout) Bigarray.Array1.t
  = "caml_atome_h5_read_f64_flat"

external read_i64_ba
  :  file
  -> string
  -> (int64, Bigarray.int64_elt, Bigarray.c_layout) Bigarray.Array1.t
  = "caml_atome_h5_read_i64_flat"

external read_strings : file -> string -> string array = "caml_atome_h5_read_strings"

external write_f64_array
  :  file
  -> string
  -> int array
  -> float array
  -> unit
  = "caml_atome_h5_write_f64_array"

external write_u32_ba
  :  file
  -> string
  -> int array
  -> (int32, Bigarray.int32_elt, Bigarray.c_layout) Bigarray.Array1.t
  -> unit
  = "caml_atome_h5_write_u32"

external write_i32_ba
  :  file
  -> string
  -> int array
  -> (int32, Bigarray.int32_elt, Bigarray.c_layout) Bigarray.Array1.t
  -> unit
  = "caml_atome_h5_write_i32"

external write_u8_ba
  :  file
  -> string
  -> int array
  -> (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
  -> unit
  = "caml_atome_h5_write_u8"

external write_strings
  :  file
  -> string
  -> int array
  -> string array
  -> unit
  = "caml_atome_h5_write_strings"
(* --------------------------------- UNSAFE --------------------------------- *)

(* - functions section - *)

let write_f64 file path dims arr = write_f64_array file path dims arr
let write_f64_scalar file path v = write_f64 file path [| 1 |] [| v |]

let write_u32 file path dims arr =
  let ba = Bigarray.Array1.create Bigarray.int32 Bigarray.c_layout (Array.length arr) in
  Array.iteri
    (fun i v ->
      if v < 0 || v > 0xffff_ffff
      then invalid_arg (Printf.sprintf "Hdf5.write_u32 value %d out of uint32 range" v);
      Bigarray.Array1.set ba i (Int32.of_int v))
    arr;
  write_u32_ba file path dims ba
;;

let write_u32_scalar file path v = write_u32 file path [| 1 |] [| v |]

let write_i32 file path dims arr =
  let ba = Bigarray.Array1.create Bigarray.int32 Bigarray.c_layout (Array.length arr) in
  let i32_min = Int32.to_int Int32.min_int in
  let i32_max = Int32.to_int Int32.max_int in
  Array.iteri
    (fun i v ->
      if v < i32_min || v > i32_max
      then invalid_arg (Printf.sprintf "Hdf5.write_i32 value %d out of int32 range" v);
      Bigarray.Array1.set ba i (Int32.of_int v))
    arr;
  write_i32_ba file path dims ba
;;

let write_i32_scalar file path v = write_i32 file path [||] [| v |]

let write_u8 file path dims arr =
  let ba =
    Bigarray.Array1.create Bigarray.int8_unsigned Bigarray.c_layout (Array.length arr)
  in
  Array.iteri
    (fun i v ->
      if v < 0 || v > 255
      then invalid_arg (Printf.sprintf "Hdf5.write_u8 value %d out of uint8 range" v);
      Bigarray.Array1.set ba i v)
    arr;
  write_u8_ba file path dims ba
;;

let with_new_file path f =
  let fid = create path in
  Fun.protect ~finally:(fun () -> close fid) (fun () -> f fid)
;;

let with_readonly_file path f =
  let fid = open_readonly path in
  Fun.protect ~finally:(fun () -> close fid) (fun () -> f fid)
;;

let read_f64_shaped file path =
  let dims, ba = read_f64_shaped_ba file path in
  let n = Bigarray.Array1.dim ba in
  dims, Array.init n (fun i -> Bigarray.Array1.get ba i)
;;

let read_f64_flat file path =
  let ba = read_f64_ba file path in
  let n = Bigarray.Array1.dim ba in
  Array.init n (fun i -> Bigarray.Array1.get ba i)
;;

let read_i64_flat file path =
  let ba = read_i64_ba file path in
  let n = Bigarray.Array1.dim ba in
  Array.init n (fun i -> Bigarray.Array1.get ba i)
;;
