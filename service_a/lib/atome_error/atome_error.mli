@@ (* SPDX-License-Identifier: MIT *) portable

(** Centralized OxCaml error definitions for [atome_service_a].

    Organized by layer temperature:
    - Hot compute kernels: [immediate] status enums returned in unboxed tuples
      [#(status * float#)] or [#(status * int)] with zero heap allocation;
    - Core domain & validation modules: closed variants annotated [: immutable_data] so
      errors cross [portable] and [contended] domain boundaries automatically, carrying
      unboxed [float#] fields inline to avoid extra float heap boxes;
    - Cold orchestration / CLI boundary: [App.t] composing subsystem variants for
      single-edge formatting.

    Values carrying [float#] fields are mixed blocks: polymorphic [compare], [(=)],
    [Hashtbl.hash] and [Marshal] raise [Invalid_argument] on them. Match on constructors
    or use each submodule's [equal] function (or rendered [to_string]) instead. *)

(* - modules section - *)

(** Zero-alloc status enum for unboxed annular chord calculations. *)
module Annulus_status : sig
  (* types *)
  type t : immediate =
    | Ok
    | Invalid_radii

  (* functions *)
  val equal : t -> t -> bool
end

(** Zero-alloc status enum for CSR structural and finiteness checks. *)
module Csr_status : sig
  (* types *)
  type t : immediate =
    | Ok
    | Dimension_mismatch
    | Indptr_length_mismatch
    | Indptr_nonzero_start
    | Indptr_nnz_mismatch
    | Values_length_mismatch
    | Indptr_not_monotonic
    | Column_index_out_of_bounds
    | Unsorted_column_index
    | Non_finite_value

  (* functions *)
  val equal : t -> t -> bool
end

(** Nuclide ZAI bounds errors. *)
module Nuclide_id : sig
  (* types *)
  type t : immutable_data =
    | Z_out_of_bounds of int
    | A_out_of_bounds of int
    | Isomer_out_of_bounds of int
    | Lfp_zai_out_of_bounds of int

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** ENDF-6 fixed-format card, CONT, LIST, and ZA/LISO parsing errors. *)
module Endf_record : sig
  (* types *)
  type t : immutable_data =
    | Invalid_float of
        { raw : string
        ; normalized : string
        }
    | Invalid_int of string
    | Malformed_mat_mf_mt of
        { line : string
        ; cause : t
        }
    | Unexpected_eof_list_header
    | Negative_list_npl of int
    | Truncated_list of
        { need : int
        ; left : int
        }
    | Non_positive_za of int
    | Invalid_nuclide of Nuclide_id.t

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** ENDF-6 MF=1/MT=458 fission-energy-release parsing errors. *)
module Mf1_mt458 : sig
  (* types *)
  type t : immutable_data =
    | Truncated_section
    | Insufficient_list_entries of int
    | Endf_error of Endf_record.t

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** ENDF-6 MF=8/MT=454 and MT=459 fission product yield parsing errors. *)
module Mf8_mt454_459 : sig
  (* types *)
  type t : immutable_data =
    | Invalid_le_plus_1 of
        { le_plus_1 : int
        ; mt : int
        }
    | Invalid_incident_energy of
        { energy_ev : float#
        ; mt : int
        }
    | Non_ascending_incident_energy of
        { idx : int
        ; mt : int
        }
    | Invalid_nfp of
        { nfp : int
        ; mt : int
        ; zai : int
        }
    | Negative_or_non_finite_yield of
        { yield : float#
        ; mt : int
        }
    | Endf_error of Endf_record.t

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** ENDF-6 MF=8/MT=457 decay-chain and RTYP decoding errors. *)
module Mf8_mt457 : sig
  (* types *)
  type rtyp_error : immutable_data =
    | Non_positive_rtyp of float#
    | Out_of_range_rfs of int
    | Malformed_rtyp of float#
    | Unsupported_primary_code of
        { rtyp : float#
        ; code : int
        }
    | Unsupported_digit of
        { rtyp : float#
        ; digit : char
        }
    | Invalid_target_nuclide of
        { rtyp : float#
        ; z : int
        ; a : int
        ; isomer : int
        ; cause : Nuclide_id.t
        }

  type t : immutable_data =
    | Endf_error of Endf_record.t
    | Invalid_ndk of
        { ndk : int
        ; zai : int
        }
    | Negative_branching_ratio of int
    | Branching_sum_deviation of
        { zai : int
        ; br_sum : float#
        ; dev : float#
        }

  val equal_rtyp : rtyp_error -> rtyp_error -> bool
  val pp_rtyp : Format.formatter -> rtyp_error -> unit
  val rtyp_to_string : rtyp_error -> string

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** NJOY2016 ERRORR tape parsing errors. *)
module Errorr : sig
  (* types *)
  type section : immutable_data =
    { mat : int
    ; mf : int
    ; mt : int
    }

  type t : immutable_data =
    | Endf_error of Endf_record.t
    | List_runs_into_next_section of
        { section : section
        ; npl : int
        ; next : section
        }
    | Group_count_mismatch of
        { section : section
        ; got : int
        ; expected : int
        }
    | Truncated_group_structure of section
    | Invalid_ngn of
        { section : section
        ; ngn : int
        }
    | Bounds_count_mismatch of
        { section : section
        ; got : int
        ; expected : int
        }
    | Invalid_za_awr of
        { section : section
        ; za : int
        ; awr : float#
        }
    | Non_ascending_group_bounds of section
    | Unclosed_covariance_matrix of
        { section : section
        ; mat1 : int
        ; mt1 : int
        ; ngn : int
        }
    | Row_ng2_mismatch of
        { section : section
        ; mat1 : int
        ; mt1 : int
        ; ig : int
        ; ng2 : int
        ; npl : int
        }
    | Row_out_of_order of
        { section : section
        ; mat1 : int
        ; mt1 : int
        ; ig : int
        ; prev_ig : int
        ; ngn : int
        }
    | Row_columns_out_of_range of
        { section : section
        ; mat1 : int
        ; mt1 : int
        ; ig : int
        ; col_lo : int
        ; col_hi : int
        ; ngn : int
        }
    | Negative_nk of
        { section : section
        ; nk : int
        }
    | Trailing_records_after_partners of
        { section : section
        ; nk : int
        }
    | Missing_partner_subsection of
        { section : section
        ; index : int
        ; nk : int
        }
    | Partner_ngn_mismatch of
        { section : section
        ; mat1 : int
        ; mt1 : int
        ; got : int
        ; expected : int
        }
    | Multiple_materials of
        { mat : int
        ; prev_mat : int
        }
    | Section_before_mf1_mt451 of section
    | Duplicate_group_structure of section
    | Duplicate_section of section
    | Duplicate_cov_block of
        { section : section
        ; mt : int
        ; mt1 : int
        }
    | Missing_mf1_mt451

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** NJOY2016 GROUPR GENDF parsing and temperature-merging errors. *)
module Gendf : sig
  (* types *)
  type t : immutable_data =
    | Endf_error of Endf_record.t
    | Invalid_nz of
        { nz : int
        ; mat : int
        }
    | Invalid_ntw of
        { ntw : int
        ; mat : int
        }
    | Invalid_ngn of
        { ngn : int
        ; mat : int
        }
    | Short_mf1_mt451_list of
        { len : int
        ; ntw : int
        ; nz : int
        ; ngn : int
        }
    | Invalid_section_head of
        { mf : int
        ; mt : int
        ; nl : int
        ; nz : int
        ; mat : int
        }
    | Invalid_mf3_fission_ng2 of
        { mt : int
        ; ng2 : int
        }
    | Empty_temp_block_list
    | Non_ascending_temperature of
        { mat : int
        ; temp_cur_k : float#
        ; temp_prev_k : float#
        }
    | Mismatched_group_count of
        { mat : int
        ; got : int
        ; expected : int
        }
    | Mismatched_sigma0_length of
        { mat : int
        ; got : int
        ; expected : int
        }
    | Mismatched_energy_bound of
        { mat : int
        ; idx : int
        }
    | Mismatched_sigma0_value of
        { mat : int
        ; idx : int
        }
    | Invalid_sigma_inf of
        { zai : int
        ; sigma_inf : float#
        ; rx_name : string
        ; g : int
        }
    | Invalid_sigma of
        { zai : int
        ; sigma : float#
        ; rx_name : string
        ; t_idx : int
        ; s0_idx : int
        ; g : int
        }
    | Invalid_f_factor of
        { zai : int
        ; ratio : float#
        ; sigma : float#
        ; sigma_inf : float#
        ; rx_name : string
        ; t_idx : int
        ; s0_idx : int
        ; g : int
        }

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Wigner-Bell-Dancoff escape cross section domain errors. *)
module Escape_xs : sig
  (* types *)
  type t : immutable_data =
    | Invalid_annular_radii of
        { r_in_cm : float#
        ; r_fo_cm : float#
        }
    | Empty_grid of
        { n_reg : int
        ; n_groups : int
        }
    | Invalid_bell_factor of float#
    | Dancoff_length_mismatch of
        { got : int
        ; expected : int
        }
    | Invalid_mean_chord of
        { reg : int
        ; mean_chord_cm : float#
        }
    | Dancoff_out_of_range of
        { reg : int
        ; group : int
        ; dancoff : float#
        }
    | Non_positive_denominator of
        { reg : int
        ; group : int
        }

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Pre-emission bundle and CSR validation errors. *)
module Validate : sig
  (* types *)
  type csr_context : immutable_data =
    | Scatter_csr of
        { zai : int
        ; legendre : int
        }
    | Chi_matrix_csr of int

  type csr_reason : immutable_data =
    | Dimension_mismatch of
        { rows : int
        ; cols : int
        ; expected : int
        }
    | Indptr_length_mismatch of
        { got : int
        ; expected : int
        }
    | Indptr_nonzero_start of int
    | Indptr_nnz_mismatch of
        { indptr_end : int
        ; nnz : int
        }
    | Values_length_mismatch of
        { values_len : int
        ; indices_len : int
        }
    | Indptr_not_monotonic of int
    | Column_index_out_of_bounds of int
    | Unsorted_column_index of int
    | Non_finite_value of int

  type csr_error : immutable_data =
    { context : csr_context
    ; reason : csr_reason
    }

  type t : immutable_data =
    | Empty_energy_bounds
    | Energy_bounds_not_descending
    | Empty_region_ids
    | Unsafe_region_id
    | Duplicate_region_id
    | Inv_velocity_shape_mismatch
    | Inv_velocity_non_positive
    | Insufficient_grid_entries
    | Non_ascending_temperature_grid
    | Non_monotonic_sigma0_grid
    | Delayed_lambda_non_positive
    | Invalid_escape_xs
    | Invalid_decay_heat_metadata
    | Empty_nuclides
    | Missing_required_rx_names
    | Duplicate_sph_region of string
    | Unknown_sph_region of string
    | Sph_length_mismatch of
        { region : string
        ; got : int
        ; expected : int
        }
    | Sph_factor_non_positive of string
    | Duplicate_pin_recon_region of string
    | Unknown_pin_recon_region of string
    | Pin_recon_empty of string
    | Pin_recon_factor_non_positive of string
    | Pin_recon_mean_not_unit of
        { region : string
        ; mean : float#
        }
    | Duplicate_nuclide_zai of int
    | Invalid_atomic_mass of int
    | Invalid_nuclide_scalar_metadata of int
    | Sigma_inf_shape_mismatch of int
    | Negative_sigma_inf of int
    | F_factors_shape_mismatch of int
    | Non_positive_f_factors of int
    | Chi_prompt_length_mismatch of
        { zai : int
        ; got : int
        ; expected : int
        }
    | Negative_chi_prompt of int
    | Chi_delayed_length_mismatch of
        { zai : int
        ; got : int
        ; expected : int
        }
    | Negative_chi_delayed of int
    | Nu_prompt_length_mismatch of
        { zai : int
        ; got : int
        ; expected : int
        }
    | Invalid_nu_prompt of int
    | Nu_delayed_length_mismatch of
        { zai : int
        ; got : int
        ; expected : int
        }
    | Negative_nu_delayed of int
    | Unphysical_nu_delayed_sum of
        { zai : int
        ; group : int
        ; sum : float#
        }
    | Nu_fission_mismatch of
        { zai : int
        ; group : int
        ; nu_sig_f : float#
        ; expected : float#
        }
    | Scatter_l_length_mismatch of int
    | Csr_error of csr_error
    | Chi_prompt_not_normalized of
        { zai : int
        ; sum : float#
        }
    | Chi_delayed_not_normalized of
        { zai : int
        ; family : int
        }
    | Decay_branching_length_mismatch of int
    | Decay_mode_out_of_range of int
    | Invalid_decay_target_zai of int
    | Decay_branching_ratio_out_of_range of int
    | Decay_branching_not_normalized of
        { zai : int
        ; sum : float#
        }
    | Transmutation_branching_shape_mismatch of int
    | Transmutation_rx_id_out_of_range of int
    | Invalid_transmutation_target_zai of int
    | Isomeric_ratios_out_of_range of int
    | Fission_yields_shape_mismatch of int
    | Invalid_fission_yield_energies of int
    | Invalid_fission_product_zai of int
    | Invalid_sf_product_zai of int
    | Negative_or_non_finite_fission_yield of int
    | Gendf_closure_negative_diagonal of
        { zai : int
        ; group : int
        ; implied : float#
        }
    | Gendf_closure_mismatch of
        { zai : int
        ; group : int
        ; actual : float#
        ; expected : float#
        }
    | Duplicate_region_nuclides of string
    | Unknown_region_nuclides of string
    | Region_nuclides_count_mismatch of
        { region : string
        ; got : int
        ; expected : int
        }
    | Region_nuclides_zai_mismatch of
        { region : string
        ; index : int
        }
    | Cov_duplicate_zai of int
    | Cov_unknown_zai of int
    | Cov_n_groups_mismatch of
        { zai : int
        ; got : int
        ; expected : int
        }
    | Cov_empty_reactions of int
    | Cov_invalid_reaction_code of int
    | Cov_duplicate_reaction_code of int
    | Cov_matrix_shape_mismatch of
        { zai : int
        ; n : int
        }
    | Cov_invalid_clip_frobenius of int
    | Cov_non_finite_entry of int
    | Cov_negative_variance of
        { zai : int
        ; index : int
        }
    | Cov_not_symmetric of
        { zai : int
        ; row : int
        ; col : int
        }
    | Cov_factor_not_lower_triangular of
        { zai : int
        ; row : int
        ; col : int
        }
    | Negative_legendre_order of int
    | Duplicate_rx_name of string
    | Duplicate_rx_ss_name of string
    | Unsorted_fission_product_zais of int
    | Chi_matrix_negative_entry of
        { zai : int
        ; index : int
        }
    | Chi_matrix_column_not_normalized of
        { zai : int
        ; col : int
        ; sum : float#
        }
    | Cov_zais_not_ascending of
        { prev : int
        ; cur : int
        }
    | Cov_factor_negative_diagonal of
        { zai : int
        ; index : int
        }
    | Cov_factor_llt_mismatch of
        { zai : int
        ; max_err : float#
        ; max_diag : float#
        }

  val equal_csr : csr_error -> csr_error -> bool
  val pp_csr : Format.formatter -> csr_error -> unit
  val csr_to_string : csr_error -> string

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Atomic bundle writer errors. *)
module Writer : sig
  (* types *)
  type t : immutable_data =
    | Validation of Validate.t
    | Manifest_too_large of int
    | Io_error of string

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Bundle directory read-back errors ([Reader.read_bundle]). *)
module Reader : sig
  (* types *)
  type t : immutable_data =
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
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Fine-group whole-core spectrum solver errors ([Core_spectrum]). *)
module Core_spectrum : sig
  (* types *)
  type t : immutable_data =
    | Invalid_n_active of int
    | Invalid_n_blanket of int
    | Invalid_n_plenum of int
    | Missing_bundle_region of string
    | Empty_or_mismatched_regions
    | Zero_fission_production
    | Non_finite_solution

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Slowing-down solver and group-collapse errors. *)
module Collapse : sig
  (* types *)
  type t : immutable_data =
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
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Multigroup covariance assembly and factorization errors. *)
module Covariance : sig
  (* types *)
  type t : immutable_data =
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
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** SPH factor and OpenMC tally / JSON errors. *)
module Sph : sig
  (* types *)
  type t : immutable_data =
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
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** NJOY2016 and OpenMC deck-generator errors. *)
module External_decks : sig
  (* types *)
  type t : immutable_data =
    | Empty_mfcovs
    | Unsupported_mfcovs of int list
    | Duplicate_mfcov
    | Missing_groupr_temperature
    | Io_error of string

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Orchestration and config-loading errors in [Pipeline]. *)
module Pipeline : sig
  (* types *)
  type t : immutable_data =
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
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end

(** Top-level error sum composing all subsystem domain errors for orchestration and CLI. *)
module App : sig
  (* types *)
  type t : immutable_data =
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

  (* functions *)
  val equal : t -> t -> bool
  val pp : Format.formatter -> t -> unit
  val to_string : t -> string
end
