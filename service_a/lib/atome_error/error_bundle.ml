(* SPDX-License-Identifier: MIT *)

(** Internal bundle I/O, collapse, covariance, SPH, pipeline, and application error
    definitions re-exported by [Atome_error]. *)

open Error_endf
open Error_validate

(* - modules section - *)

module Writer = struct
  (* types *)
  type t =
    | Validation of Validate.t
    | Manifest_too_large of int
    | Io_error of string

  (* functions *)
  let equal (a : t) (b : t) =
    match a, b with
    | Validation x, Validation y -> Validate.equal x y
    | Manifest_too_large x, Manifest_too_large y -> x = y
    | Io_error x, Io_error y -> x = y
    | _, _ -> false
  ;;

  let pp fmt = function
    | Validation e -> Validate.pp fmt e
    | Manifest_too_large bytes ->
      Format.fprintf fmt "manifest.json exceeds lightweight 64 KiB cap (%d bytes)" bytes
    | Io_error msg -> Format.fprintf fmt "bundle write failed: %s" msg
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Reader = struct
  (* types *)
  type t =
    | Manifest_error of
        { path : string
        ; detail : string
        }
    | Missing_dataset of string
    | Shape_mismatch of
        { dataset : string
        ; expected : int
        ; got : int
        }
    | Invalid_nuclide of
        { zai : int
        ; cause : Nuclide_id.t
        }
    | Unsafe_region_id of string
    | Checksum_mismatch of
        { expected : string
        ; got : string
        }
    | Validation of Validate.t
    | Hdf5_error of string

  (* functions *)
  let equal (a : t) (b : t) =
    match a, b with
    | Validation x, Validation y -> Validate.equal x y
    | Validation _, _ | _, Validation _ -> false
    | x, y -> x = y
  ;;

  let pp fmt = function
    | Manifest_error { path; detail } ->
      Format.fprintf fmt "bundle manifest %s: %s" path detail
    | Missing_dataset path -> Format.fprintf fmt "bundle.h5: missing dataset %s" path
    | Shape_mismatch { dataset; expected; got } ->
      Format.fprintf fmt "bundle.h5: %s has %d values, expected %d" dataset got expected
    | Invalid_nuclide { zai; cause } ->
      Format.fprintf fmt "bundle nuclide %d: %a" zai Nuclide_id.pp cause
    | Unsafe_region_id reg ->
      Format.fprintf fmt "bundle manifest: unsafe region_id '%s'" reg
    | Checksum_mismatch { expected; got } ->
      Format.fprintf
        fmt
        "bundle.h5 SHA-256 mismatch (manifest=%s, actual=%s)"
        expected
        got
    | Validation e -> Validate.pp fmt e
    | Hdf5_error msg -> Format.fprintf fmt "bundle.h5 read failed: %s" msg
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Core_spectrum = struct
  (* types *)
  type t =
    | Invalid_n_active of int
    | Invalid_n_blanket of int
    | Invalid_n_plenum of int
    | Missing_bundle_region of string
    | Empty_or_mismatched_regions
    | Zero_fission_production
    | Non_finite_solution

  (* functions *)
  let equal (a : t) (b : t) = a = b

  let pp fmt = function
    | Invalid_n_active n -> Format.fprintf fmt "n_active=%d must be >= 1" n
    | Invalid_n_blanket n -> Format.fprintf fmt "n_blanket=%d must be >= 1" n
    | Invalid_n_plenum n -> Format.fprintf fmt "n_plenum=%d must be >= 1" n
    | Missing_bundle_region name -> Format.fprintf fmt "no bundle region for %s" name
    | Empty_or_mismatched_regions ->
      Format.pp_print_string
        fmt
        "core spectrum: region data and init spectra must be non-empty and match"
    | Zero_fission_production ->
      Format.pp_print_string fmt "core spectrum: vanishing fission production"
    | Non_finite_solution ->
      Format.pp_print_string fmt "core spectrum: non-finite eigenvalue or flux"
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Collapse = struct
  (* types *)
  type t =
    | Missing_required_reaction of string
    | Vanishing_scalar_flux
    | Empty_fine_groups
    | Non_positive_temperature
    | Empty_nuclides
    | Empty_groups_or_regions
    | Bundle_contains_covariances
    | Empty_target_bounds
    | Flux_spectrum_length_mismatch of
        { got : int
        ; expected : int
        }
    | Invalid_flux_weights
    | Current_spectrum_length_mismatch of
        { got : int
        ; expected : int
        }
    | Invalid_current_weights
    | Invalid_target_bounds
    | Unaligned_target_bound of float#
    | Target_endpoints_mismatch
    | Sph_length_mismatch of
        { region : string
        ; got : int
        ; g_fine : int
        ; g_coarse : int
        }
    | F_factors_length_mismatch of
        { fn_name : string
        ; zai : int
        ; got : int
        ; expected : int
        }
    | Missing_branch_region of
        { branch : string
        ; region : string
        }
    | Core_spectrum of Core_spectrum.t
    | Validation of Validate.t

  (* functions *)
  let equal (a : t) (b : t) =
    match a, b with
    | Unaligned_target_bound x, Unaligned_target_bound y -> eq_f x y
    | Validation x, Validation y -> Validate.equal x y
    | Core_spectrum x, Core_spectrum y -> Core_spectrum.equal x y
    | (Unaligned_target_bound _ | Validation _ | Core_spectrum _), _
    | _, (Unaligned_target_bound _ | Validation _ | Core_spectrum _) -> false
    | x, y -> x = y
  ;;

  let pp fmt = function
    | Missing_required_reaction fn_name ->
      Format.fprintf
        fmt
        "%s: missing required reaction (total/absorption/capture/fission/n2n)"
        fn_name
    | Vanishing_scalar_flux ->
      Format.pp_print_string fmt "slowing-down solver: vanishing scalar flux"
    | Empty_fine_groups ->
      Format.pp_print_string fmt "solve_slowing_down_spectrum: empty fine group structure"
    | Non_positive_temperature ->
      Format.pp_print_string
        fmt
        "solve_slowing_down_spectrum: temp_k must be finite and > 0"
    | Empty_nuclides ->
      Format.pp_print_string
        fmt
        "solve_slowing_down_spectrum: bundle contains no nuclides"
    | Empty_groups_or_regions ->
      Format.pp_print_string
        fmt
        "solve_multiregion_slowing_down_spectra: empty groups or regions"
    | Bundle_contains_covariances ->
      Format.pp_print_string
        fmt
        "cannot collapse a bundle carrying multigroup covariances (schema 2.0.0): ERRORR \
         covariances belong to the fine group structure; run ERRORR on the target grid \
         instead"
    | Empty_target_bounds ->
      Format.pp_print_string fmt "target_bounds_ev must define at least 1 coarse group"
    | Flux_spectrum_length_mismatch { got; expected } ->
      Format.fprintf fmt "flux_spectrum length (%d) != fine groups (%d)" got expected
    | Invalid_flux_weights ->
      Format.pp_print_string fmt "flux_spectrum weights must be finite and > 0"
    | Current_spectrum_length_mismatch { got; expected } ->
      Format.fprintf fmt "current_spectrum length (%d) != fine groups (%d)" got expected
    | Invalid_current_weights ->
      Format.pp_print_string
        fmt
        "current_spectrum weights must be finite and > 0 when provided"
    | Invalid_target_bounds ->
      Format.pp_print_string
        fmt
        "target_bounds_ev must be strictly descending and positive"
    | F_factors_length_mismatch { fn_name; zai; got; expected } ->
      Format.fprintf
        fmt
        "%s: nuclide %d has %d f-factors, expected N_rx_ss * N_T * N_s0 * G = %d"
        fn_name
        zai
        got
        expected
    | Missing_branch_region { branch; region } ->
      Format.fprintf
        fmt
        "state branch %s: region %s is not in the collapsed bundle"
        branch
        region
    | Core_spectrum e -> Format.fprintf fmt "core-map spectrum: %a" Core_spectrum.pp e
    | Unaligned_target_bound tgt ->
      Format.fprintf
        fmt
        "target bound %.12g eV not present in fine energy grid"
        (F.to_float tgt)
    | Target_endpoints_mismatch ->
      Format.pp_print_string
        fmt
        "target_bounds_ev must span exact full fine-group endpoints [E_0, E_G]"
    | Sph_length_mismatch { region; got; g_fine; g_coarse } ->
      Format.fprintf
        fmt
        "SPH region '%s' length %d matches neither g_fine=%d nor g_coarse=%d"
        region
        got
        g_fine
        g_coarse
    | Validation e -> Validate.pp fmt e
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Covariance = struct
  (* types *)
  type t =
    | Ngn_mismatch of
        { path : string
        ; zai : int
        ; got : int
        ; expected : int
        }
    | Energy_bound_mismatch of
        { path : string
        ; zai : int
        ; idx : int
        ; got_ev : float#
        ; expected_ev : float#
        }
    | Duplicate_cov_block of
        { path : string
        ; zai : int
        ; mt1 : int
        ; mt2 : int
        }
    | Non_finite_cov_block of
        { path : string
        ; zai : int
        ; mt1 : int
        ; mt2 : int
        }
    | Negative_relative_variance of
        { zai : int
        ; variance : float#
        ; mt : int
        ; group : int
        ; max_diag : float#
        }
    | Factor_residual_too_large of
        { zai : int
        ; max_err : float#
        ; max_diag : float#
        }
    | Ql_did_not_converge of int
    | Tape_endf_error of
        { path : string
        ; cause : Endf_record.t
        }
    | Tape_parse_error of
        { path : string
        ; cause : Errorr.t
        }
    | Unknown_bundle_nuclide of
        { path : string
        ; zai : int
        ; za : int
        ; mat : int
        }
    | Attach_empty_source
    | Attach_group_count_mismatch of
        { base_groups : int
        ; cov_groups : int
        }
    | Attach_energy_bound_mismatch of
        { idx : int
        ; base_ev : float#
        ; cov_ev : float#
        }
    | Attach_cov_group_mismatch of
        { zai : int
        ; got : int
        ; expected : int
        }
    | Attach_unknown_zai of int

  (* functions *)
  let equal (a : t) (b : t) =
    match a, b with
    | Energy_bound_mismatch x, Energy_bound_mismatch y ->
      x.path = y.path
      && x.zai = y.zai
      && x.idx = y.idx
      && eq_f x.got_ev y.got_ev
      && eq_f x.expected_ev y.expected_ev
    | Negative_relative_variance x, Negative_relative_variance y ->
      x.zai = y.zai
      && eq_f x.variance y.variance
      && x.mt = y.mt
      && x.group = y.group
      && eq_f x.max_diag y.max_diag
    | Factor_residual_too_large x, Factor_residual_too_large y ->
      x.zai = y.zai && eq_f x.max_err y.max_err && eq_f x.max_diag y.max_diag
    | Tape_parse_error x, Tape_parse_error y ->
      x.path = y.path && Errorr.equal x.cause y.cause
    | Attach_energy_bound_mismatch x, Attach_energy_bound_mismatch y ->
      x.idx = y.idx && eq_f x.base_ev y.base_ev && eq_f x.cov_ev y.cov_ev
    | ( ( Energy_bound_mismatch _
        | Negative_relative_variance _
        | Factor_residual_too_large _
        | Tape_parse_error _
        | Attach_energy_bound_mismatch _ )
      , _ )
    | ( _
      , ( Energy_bound_mismatch _
        | Negative_relative_variance _
        | Factor_residual_too_large _
        | Tape_parse_error _
        | Attach_energy_bound_mismatch _ ) ) -> false
    | x, y -> x = y
  ;;

  let pp fmt = function
    | Ngn_mismatch { path; zai; got; expected } ->
      Format.fprintf
        fmt
        "ERRORR tape %s (ZAI %d): NGN=%d differs from the bundle's G=%d"
        path
        zai
        got
        expected
    | Energy_bound_mismatch { path; zai; idx; got_ev; expected_ev } ->
      Format.fprintf
        fmt
        "ERRORR tape %s (ZAI %d): energy bound %d = %.12g eV differs from the bundle's \
         %.12g eV"
        path
        zai
        idx
        (F.to_float got_ev)
        (F.to_float expected_ev)
    | Duplicate_cov_block { path; zai; mt1; mt2 } ->
      Format.fprintf
        fmt
        "ERRORR tape %s (ZAI %d): duplicate covariance block (MT %d, MT %d)"
        path
        zai
        mt1
        mt2
    | Non_finite_cov_block { path; zai; mt1; mt2 } ->
      Format.fprintf
        fmt
        "ERRORR tape %s (ZAI %d): non-finite covariance in block (MT %d, MT %d)"
        path
        zai
        mt1
        mt2
    | Negative_relative_variance { zai; variance; mt; group; max_diag } ->
      Format.fprintf
        fmt
        "ZAI %d: negative relative variance %.6g for MT %d group %d (beyond round-off of \
         the largest variance %.6g)"
        zai
        (F.to_float variance)
        mt
        group
        (F.to_float max_diag)
    | Factor_residual_too_large { zai; max_err; max_diag } ->
      Format.fprintf
        fmt
        "ZAI %d: covariance factor max|L L^T - C_clip| = %.3e exceeds 1e-10 * max \
         diagonal %.3e"
        zai
        (F.to_float max_err)
        (F.to_float max_diag)
    | Ql_did_not_converge n ->
      Format.fprintf
        fmt
        "Covariance.sym_eigen: QL iteration did not converge (order %d)"
        n
    | Tape_endf_error { path; cause } ->
      Format.fprintf fmt "ERRORR tape %s: %a" path Endf_record.pp cause
    | Tape_parse_error { path; cause } ->
      Format.fprintf fmt "ERRORR tape %s: %a" path Errorr.pp cause
    | Unknown_bundle_nuclide { path; zai; za; mat } ->
      Format.fprintf
        fmt
        "ERRORR tape %s: ZAI %d (ZA %d, MAT %d) is not a nuclide of the bundle"
        path
        zai
        za
        mat
    | Attach_empty_source ->
      Format.pp_print_string fmt "covariance source bundle contains no /uq/covariances"
    | Attach_group_count_mismatch { base_groups; cov_groups } ->
      Format.fprintf
        fmt
        "energy group count mismatch: base has %d groups, cov_source has %d groups"
        base_groups
        cov_groups
    | Attach_energy_bound_mismatch { idx; base_ev; cov_ev } ->
      Format.fprintf
        fmt
        "energy bound mismatch at index %d: base=%.12g eV vs cov_source=%.12g eV"
        idx
        (F.to_float base_ev)
        (F.to_float cov_ev)
    | Attach_cov_group_mismatch { zai; got; expected } ->
      Format.fprintf fmt "covariance ZAI %d has n_groups=%d, expected %d" zai got expected
    | Attach_unknown_zai zai ->
      Format.fprintf fmt "covariance ZAI %d is not present in base bundle nuclides" zai
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Sph = struct
  (* types *)
  type t =
    | Json_missing_regions
    | Json_parse_error of
        { path : string
        ; detail : string
        }
    | Json_write_error of
        { path : string
        ; detail : string
        }
    | Tally_dataset_not_found of string
    | Tally_invalid_realizations of int
    | Tally_results_shape_mismatch of string
    | Tally_empty_results of int
    | Tally_score_index_out_of_bounds of
        { idx : int
        ; n_scores : int
        ; tally_id : int
        }
    | Tally_score_bins_not_found of string
    | Tally_score_bins_length_mismatch of
        { got : int
        ; expected : int
        }
    | Tally_score_not_found of
        { score : string
        ; path : string
        }
    | Tally_missing_filters of
        { tally_id : int
        ; n_filter_bins : int
        ; path : string
        }
    | Filter_missing_type of string
    | Filter_missing_bins of string
    | Filter_insufficient_bounds of int
    | Filter_non_monotonic_bounds of int
    | Filter_invalid_nbins of string
    | Filter_empty_bins of string
    | Filter_missing_descriptor of int
    | Tally_filter_product_mismatch of
        { tally_id : int
        ; prod : int
        ; n_filter_bins : int
        }
    | Tally_duplicate_energy_filters of int
    | Tally_unidentifiable_filters of int
    | Tally_too_many_filters of
        { tally_id : int
        ; n_filters : int
        }
    | Tally_hdf5_error of string
    | Invalid_sph_dimensions
    | Non_positive_region_vols
    | Flux_length_mismatch
    | Negative_or_non_finite_flux of
        { region : int
        ; group : int
        }
    | Invalid_vw_dimensions
    | Rate_flux_length_mismatch
    | Negative_or_non_finite_entry of
        { field : string
        ; region : int
        ; group : int
        }
    | Invalid_fixed_point_params
    | Fixed_point_did_not_converge of int
    | Tally_length_mismatch
    | Missing_hom_source
    | Norm_region_not_found of string
    | Norm_region_non_positive of string
    | Norm_region_length_mismatch of
        { region : string
        ; got : int
        ; norm_region : string
        ; expected : int
        }
    | Invalid_n_pins
    | Pin_tally_length_mismatch of
        { tally_id : int
        ; len : int
        ; n_pins : int
        }
    | Pin_rates_non_positive of int
    | Pin_mean_non_positive

  (* functions *)
  let pp fmt = function
    | Json_missing_regions ->
      Format.pp_print_string fmt "SPH JSON must contain object field 'regions'"
    | Json_parse_error { path; detail } ->
      Format.fprintf fmt "failed parsing SPH JSON %s: %s" path detail
    | Json_write_error { path; detail } ->
      Format.fprintf fmt "failed writing SPH JSON %s: %s" path detail
    | Tally_dataset_not_found path ->
      Format.fprintf fmt "OpenMC tally dataset %s not found" path
    | Tally_invalid_realizations tally_id ->
      Format.fprintf fmt "OpenMC tally %d invalid n_realizations" tally_id
    | Tally_results_shape_mismatch path ->
      Format.fprintf
        fmt
        "OpenMC v18.2 results %s must have shape [n_filter_bins, n_scores, 2]"
        path
    | Tally_empty_results tally_id ->
      Format.fprintf fmt "OpenMC tally %d has empty results" tally_id
    | Tally_score_index_out_of_bounds { idx; n_scores; tally_id } ->
      Format.fprintf
        fmt
        "score_index %d out of bounds [0, %d) for tally %d"
        idx
        n_scores
        tally_id
    | Tally_score_bins_not_found path ->
      Format.fprintf fmt "OpenMC score_bins dataset %s not found" path
    | Tally_score_bins_length_mismatch { got; expected } ->
      Format.fprintf fmt "score_bins length (%d) != n_scores (%d)" got expected
    | Tally_score_not_found { score; path } ->
      Format.fprintf fmt "score '%s' not found in %s" score path
    | Tally_missing_filters { tally_id; n_filter_bins; path } ->
      Format.fprintf
        fmt
        "OpenMC tally %d has %d filter bins but missing %s"
        tally_id
        n_filter_bins
        path
    | Filter_missing_type path -> Format.fprintf fmt "missing OpenMC filter type %s" path
    | Filter_missing_bins path -> Format.fprintf fmt "missing energy filter bins %s" path
    | Filter_insufficient_bounds f_id ->
      Format.fprintf fmt "energy filter %d needs >= 2 bounds" f_id
    | Filter_non_monotonic_bounds f_id ->
      Format.fprintf fmt "energy filter %d bounds are not strictly monotonic" f_id
    | Filter_invalid_nbins path -> Format.fprintf fmt "invalid n_bins at %s" path
    | Filter_empty_bins path -> Format.fprintf fmt "empty bins at %s" path
    | Filter_missing_descriptor f_id ->
      Format.fprintf fmt "missing bins/n_bins for filter %d" f_id
    | Tally_filter_product_mismatch { tally_id; prod; n_filter_bins } ->
      Format.fprintf
        fmt
        "OpenMC tally %d filter bin product %d != results dim %d"
        tally_id
        prod
        n_filter_bins
    | Tally_duplicate_energy_filters tally_id ->
      Format.fprintf fmt "OpenMC tally %d has duplicate energy filters" tally_id
    | Tally_unidentifiable_filters tally_id ->
      Format.fprintf fmt "OpenMC tally %d missing identifiable filter types" tally_id
    | Tally_too_many_filters { tally_id; n_filters } ->
      Format.fprintf
        fmt
        "OpenMC tally %d has %d filters (expected <= 2: spatial + energy)"
        tally_id
        n_filters
    | Tally_hdf5_error detail ->
      Format.fprintf fmt "HDF5 OpenMC tally read failed: %s" detail
    | Invalid_sph_dimensions ->
      Format.pp_print_string fmt "invalid region count or n_groups for SPH"
    | Non_positive_region_vols ->
      Format.pp_print_string fmt "region_vols must all be finite and > 0"
    | Flux_length_mismatch ->
      Format.pp_print_string
        fmt
        "ref_flux and hom_flux lengths must equal n_reg * n_groups"
    | Negative_or_non_finite_flux { region; group } ->
      Format.fprintf fmt "negative or non-finite flux in region %d group %d" region group
    | Invalid_vw_dimensions ->
      Format.pp_print_string
        fmt
        "invalid n_groups or array length for volume-weighted SPH"
    | Rate_flux_length_mismatch ->
      Format.pp_print_string
        fmt
        "ref_rate, hom_rate, ref_flux, and hom_flux lengths must equal n_reg * n_groups"
    | Negative_or_non_finite_entry { field; region; group } ->
      Format.fprintf
        fmt
        "negative or non-finite %s at region %d group %d"
        field
        region
        group
    | Invalid_fixed_point_params ->
      Format.pp_print_string fmt "invalid fixed-point SPH parameters"
    | Fixed_point_did_not_converge max_iter ->
      Format.fprintf
        fmt
        "SPH fixed-point iteration did not converge in %d iterations"
        max_iter
    | Tally_length_mismatch ->
      Format.pp_print_string fmt "OpenMC tally length mismatch against n_reg * n_groups"
    | Missing_hom_source ->
      Format.pp_print_string fmt "SPH from OpenMC requires either hom_h5_path or hom_flux"
    | Norm_region_not_found reg ->
      Format.fprintf fmt "SPH normalization region '%s' not found in table" reg
    | Norm_region_non_positive reg ->
      Format.fprintf
        fmt
        "SPH normalization region '%s' contains non-positive or non-finite values"
        reg
    | Norm_region_length_mismatch { region; got; norm_region; expected } ->
      Format.fprintf
        fmt
        "SPH region '%s' length %d != norm region '%s' length %d"
        region
        got
        norm_region
        expected
    | Invalid_n_pins ->
      Format.pp_print_string fmt "n_pins must be > 0 for pin form-factor extraction"
    | Pin_tally_length_mismatch { tally_id; len; n_pins } ->
      Format.fprintf
        fmt
        "OpenMC tally %d length %d is neither n_pins=%d nor a multiple n_pins*G"
        tally_id
        len
        n_pins
    | Pin_rates_non_positive tally_id ->
      Format.fprintf
        fmt
        "OpenMC tally %d pin fission rates must be finite and > 0"
        tally_id
    | Pin_mean_non_positive ->
      Format.pp_print_string fmt "pin form factor mean must be finite and > 0"
  ;;

  let equal (a : t) (b : t) = a = b
  let to_string err = Format.asprintf "%a" pp err
end

module External_decks = struct
  (* types *)
  type t =
    | Empty_mfcovs
    | Unsupported_mfcovs of int list
    | Duplicate_mfcov
    | Missing_groupr_temperature
    | Io_error of string

  (* functions *)
  let equal (a : t) (b : t) = a = b

  let pp fmt = function
    | Empty_mfcovs ->
      Format.pp_print_string
        fmt
        "ERRORR deck needs at least one covariance file (33, 31 or 35)"
    | Unsupported_mfcovs codes ->
      Format.fprintf
        fmt
        "unsupported ERRORR covariance file(s) %s (expected 33, 31 or 35)"
        (String.concat ", " (List.map string_of_int codes))
    | Duplicate_mfcov -> Format.pp_print_string fmt "duplicate ERRORR covariance file"
    | Missing_groupr_temperature ->
      Format.pp_print_string fmt "ERRORR deck needs a GROUPR temperature"
    | Io_error msg -> Format.pp_print_string fmt msg
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Pipeline = struct
  (* types *)
  type t =
    | Internal_outcome_mismatch
    | No_gendf_nuclides
    | Gendf_group_count_mismatch of
        { zai : int
        ; expected : int
        }
    | Gendf_temp_grid_length_mismatch of
        { zai : int
        ; expected : int
        }
    | Gendf_sigma0_grid_length_mismatch of
        { zai : int
        ; expected : int
        }
    | Gendf_energy_bounds_mismatch of
        { zai : int
        ; idx : int
        }
    | Gendf_temp_grid_mismatch of
        { zai : int
        ; idx : int
        }
    | Gendf_sigma0_grid_mismatch of
        { zai : int
        ; idx : int
        }
    | Transmutation_ratio_length_mismatch of
        { zai : int
        ; rx_id : int
        ; got : int
        ; expected : int
        }
    | Unaligned_coarse_bound of float#
    | Region_spectrum_length_mismatch of
        { region : string
        ; got : int
        ; expected : int
        }
    | Invalid_region_spectrum_weights of string
    | Conflicting_sph_sources
    | Missing_mt458_for_fissile of int
    | Missing_collapse_spectrum
    | Unknown_transmutation_rx of string
    | Invalid_transmutation_rx_type
    | Config_json_error of
        { path : string
        ; detail : string
        }
    | Build_io_error of string

  (* functions *)
  let pp fmt = function
    | Internal_outcome_mismatch ->
      Format.pp_print_string fmt "internal: ingestion outcome mismatch"
    | No_gendf_nuclides -> Format.pp_print_string fmt "no GENDF nuclides parsed"
    | Gendf_group_count_mismatch { zai; expected } ->
      Format.fprintf fmt "GENDF ZAI %d group count != %d" zai expected
    | Gendf_temp_grid_length_mismatch { zai; expected } ->
      Format.fprintf fmt "GENDF ZAI %d temperature grid length != %d" zai expected
    | Gendf_sigma0_grid_length_mismatch { zai; expected } ->
      Format.fprintf fmt "GENDF ZAI %d sigma0 grid length != %d" zai expected
    | Gendf_energy_bounds_mismatch { zai; idx } ->
      Format.fprintf fmt "GENDF ZAI %d energy_bounds mismatch at %d" zai idx
    | Gendf_temp_grid_mismatch { zai; idx } ->
      Format.fprintf fmt "GENDF ZAI %d temp_grid_k mismatch at %d" zai idx
    | Gendf_sigma0_grid_mismatch { zai; idx } ->
      Format.fprintf fmt "GENDF ZAI %d sigma0_grid_b mismatch at %d" zai idx
    | Transmutation_ratio_length_mismatch { zai; rx_id; got; expected } ->
      Format.fprintf
        fmt
        "transmutation_branching for ZAI %d rx_id=%d has ratio length %d (expected 1 or \
         G=%d)"
        zai
        rx_id
        got
        expected
    | Unaligned_coarse_bound tgt ->
      Format.fprintf
        fmt
        "target bound %.12g eV not present in fine energy grid"
        (F.to_float tgt)
    | Region_spectrum_length_mismatch { region; got; expected } ->
      Format.fprintf fmt "region_spectra['%s'] length %d != G_fine=%d" region got expected
    | Invalid_region_spectrum_weights region ->
      Format.fprintf fmt "region_spectra['%s'] entries must be finite and > 0" region
    | Conflicting_sph_sources ->
      Format.pp_print_string fmt "cannot specify both sph_json and sph_openmc"
    | Missing_mt458_for_fissile zai ->
      Format.fprintf
        fmt
        "fissile nuclide %d lacks required MF1/MT458 fission energy data"
        zai
    | Missing_collapse_spectrum ->
      Format.pp_print_string
        fmt
        "both target_bounds_ev and flux_spectrum (or auto_slowing_down=true) must be set \
         together"
    | Unknown_transmutation_rx s -> Format.fprintf fmt "unknown transmutation rx '%s'" s
    | Invalid_transmutation_rx_type ->
      Format.pp_print_string fmt "transmutation rx must be int or string"
    | Config_json_error { path; detail } ->
      Format.fprintf fmt "config JSON error (%s): %s" path detail
    | Build_io_error detail -> Format.fprintf fmt "bundle build failed: %s" detail
  ;;

  let equal (a : t) (b : t) =
    match a, b with
    | Unaligned_coarse_bound x, Unaligned_coarse_bound y -> eq_f x y
    | Unaligned_coarse_bound _, _ | _, Unaligned_coarse_bound _ -> false
    | x, y -> x = y
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module App = struct
  (* types *)
  type t =
    | Nuclide of Nuclide_id.t
    | Endf of Endf_record.t
    | Mf1_mt458 of Mf1_mt458.t
    | Mf8_mt454_459 of Mf8_mt454_459.t
    | Mf8_mt457 of Mf8_mt457.t
    | Errorr of Errorr.t
    | Gendf of Gendf.t
    | Escape_xs of Escape_xs.t
    | Validate of Validate.t
    | Writer of Writer.t
    | Reader of Reader.t
    | Collapse of Collapse.t
    | Covariance of Covariance.t
    | Sph of Sph.t
    | External_decks of External_decks.t
    | Pipeline of Pipeline.t
    | File_context of
        { path : string
        ; cause : t
        }

  let rec equal (a : t) (b : t) =
    match a, b with
    | Nuclide x, Nuclide y -> Nuclide_id.equal x y
    | Endf x, Endf y -> Endf_record.equal x y
    | Mf1_mt458 x, Mf1_mt458 y -> Mf1_mt458.equal x y
    | Mf8_mt454_459 x, Mf8_mt454_459 y -> Mf8_mt454_459.equal x y
    | Mf8_mt457 x, Mf8_mt457 y -> Mf8_mt457.equal x y
    | Errorr x, Errorr y -> Errorr.equal x y
    | Gendf x, Gendf y -> Gendf.equal x y
    | Escape_xs x, Escape_xs y -> Escape_xs.equal x y
    | Validate x, Validate y -> Validate.equal x y
    | Writer x, Writer y -> Writer.equal x y
    | Reader x, Reader y -> Reader.equal x y
    | Collapse x, Collapse y -> Collapse.equal x y
    | Covariance x, Covariance y -> Covariance.equal x y
    | Sph x, Sph y -> Sph.equal x y
    | External_decks x, External_decks y -> External_decks.equal x y
    | Pipeline x, Pipeline y -> Pipeline.equal x y
    | File_context x, File_context y -> x.path = y.path && equal x.cause y.cause
    | _, _ -> false
  ;;

  let rec pp fmt = function
    | Nuclide e -> Nuclide_id.pp fmt e
    | Endf e -> Endf_record.pp fmt e
    | Mf1_mt458 e -> Mf1_mt458.pp fmt e
    | Mf8_mt454_459 e -> Mf8_mt454_459.pp fmt e
    | Mf8_mt457 e -> Mf8_mt457.pp fmt e
    | Errorr e -> Errorr.pp fmt e
    | Gendf e -> Gendf.pp fmt e
    | Escape_xs e -> Escape_xs.pp fmt e
    | Validate e -> Validate.pp fmt e
    | Writer e -> Writer.pp fmt e
    | Reader e -> Reader.pp fmt e
    | Collapse e -> Collapse.pp fmt e
    | Covariance e -> Covariance.pp fmt e
    | Sph e -> Sph.pp fmt e
    | External_decks e -> External_decks.pp fmt e
    | Pipeline e -> Pipeline.pp fmt e
    | File_context { path; cause } -> Format.fprintf fmt "%s: %a" path pp cause
  ;;

  let to_string err = Format.asprintf "%a" pp err
end
