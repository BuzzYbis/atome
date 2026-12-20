(* SPDX-License-Identifier: MIT *)

(** Atomic bundle writer ([bundle.h5] + [manifest.json]) and streaming SHA-256 helpers. *)

(* - functions section - *)

(** Writes [s] verbatim to [path] in binary mode. *)
val write_file_string : string -> string -> unit

(** Hex-encoded SHA-256 digest of string [s]. *)
val sha256_hex : string -> string

(** Feeds the contents of file [path] into [ctx] in 64 KiB streaming chunks. *)
val sha256_feed_file : Digestif.SHA256.ctx -> string -> Digestif.SHA256.ctx

(** Validates [bundle] and writes [bundle.h5] and [manifest.json] atomically via a staging
    directory inside [out_dir]'s parent. Enforces the 64 KiB [manifest.json] cap and
    returns the [bundle.h5] SHA-256 hex digest. *)
val write_bundle : out_dir:string -> Types.bundle -> (string, Atome_error.Writer.t) result
