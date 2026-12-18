(** Public entry module for [atome_service_a.bundle]. *)

module Types = Types
module Hdf5 = Hdf5
module Validate = Validate
module Writer = Writer
module Reader = Reader
module Synthetic = Synthetic
module Escape_xs = Escape_xs
module Collapse = Collapse
module Sph = Sph
module External_decks = External_decks
module Par = Par
module Covariance = Covariance
module Pipeline = Pipeline
module Cli = Cli

let version = Atome_endf.version
let sha256_hex = Writer.sha256_hex
