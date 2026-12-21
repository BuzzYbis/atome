(* SPDX-License-Identifier: MIT *)

(** Centralized OxCaml error hierarchy: immediate kernel status enums, immutable_data
    domain variants carrying inline unboxed [float#] payloads, and cold boundary
    formatting. Re-exports internal per-subsystem error modules. *)

(* - modules section - *)

module Annulus_status = Error_endf.Annulus_status
module Csr_status = Error_endf.Csr_status
module Nuclide_id = Error_endf.Nuclide_id
module Endf_record = Error_endf.Endf_record
module Mf1_mt458 = Error_endf.Mf1_mt458
module Mf8_mt454_459 = Error_endf.Mf8_mt454_459
module Mf8_mt457 = Error_endf.Mf8_mt457
module Errorr = Error_endf.Errorr
module Gendf = Error_endf.Gendf
module Escape_xs = Error_validate.Escape_xs
module Validate = Error_validate.Validate
module Writer = Error_bundle.Writer
module Reader = Error_bundle.Reader
module Core_spectrum = Error_bundle.Core_spectrum
module Collapse = Error_bundle.Collapse
module Covariance = Error_bundle.Covariance
module Sph = Error_bundle.Sph
module External_decks = Error_bundle.External_decks
module Pipeline = Error_bundle.Pipeline
module App = Error_bundle.App
