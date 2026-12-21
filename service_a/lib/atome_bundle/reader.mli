(* SPDX-License-Identifier: MIT *)

(** Reads a bundle directory ([manifest.json] + [bundle.h5], as written by
    [Writer.write_bundle]) back into a [Types.bundle], checking every dataset length
    against the manifest dimensions, verifying [bundle_sha256] (by default), and running
    [Validate.validate_bundle] (by default). Every stored field round-trips, [chi_matrix]
    included when the bundle has it (bundles written before it was stored read back
    [None]). *)

(* - functions section - *)

val read_bundle
  :  ?validate:bool
  -> ?verify_sha256:bool
  -> string
  -> (Types.bundle, Atome_error.Reader.t) result
