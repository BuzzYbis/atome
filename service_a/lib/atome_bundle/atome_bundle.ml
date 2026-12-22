(* SPDX-License-Identifier: MIT *)

(** Public entry module for [atome_service_a.bundle]. *)

(* - constants section - *)

let version = Atome_endf.version

(* - modules section - *)

module Types = Types
module Hdf5 = Hdf5
module Validate = Validate
module Writer = Writer
module Reader = Reader
module Synthetic = Synthetic
module Escape_xs = Escape_xs
module Core_spectrum = Core_spectrum
module Subgroup = Subgroup
module Collapse = Collapse
module Sph = Sph
module External_decks = External_decks
module Par = Par
module Covariance = Covariance
module Pipeline = Pipeline
module Atg_compress = Atg_compress
module Cli = Cli

(* - functions section - *)

let sha256_hex = Writer.sha256_hex
