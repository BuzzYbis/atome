(* SPDX-License-Identifier: MIT *)

(** Internal escape-XS and bundle validation error definitions re-exported by
    [Atome_error]. *)

open Error_endf

(* - modules section - *)

module Escape_xs = struct
  (* types *)
  type t =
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
  let pp fmt = function
    | Invalid_annular_radii { r_in_cm; r_fo_cm } ->
      Format.fprintf
        fmt
        "invalid annular fuel radii (r_in=%.6g, r_fo=%.6g)"
        (F.to_float r_in_cm)
        (F.to_float r_fo_cm)
    | Empty_grid { n_reg; n_groups } ->
      Format.fprintf
        fmt
        "escape_xs grid dimensions must be positive (n_reg=%d, n_groups=%d)"
        n_reg
        n_groups
    | Invalid_bell_factor bell_factor ->
      Format.fprintf
        fmt
        "bell_factor=%.6g must be finite and > 0"
        (F.to_float bell_factor)
    | Dancoff_length_mismatch { got; expected } ->
      Format.fprintf fmt "dancoff length %d != n_reg*G=%d" got expected
    | Invalid_mean_chord { reg; mean_chord_cm } ->
      Format.fprintf
        fmt
        "mean_chord_cm[%d]=%.6g must be finite and > 0"
        reg
        (F.to_float mean_chord_cm)
    | Dancoff_out_of_range { reg; group; dancoff } ->
      Format.fprintf
        fmt
        "dancoff[%d,%d]=%.6g must lie in [0, 1]"
        reg
        group
        (F.to_float dancoff)
    | Non_positive_denominator { reg; group } ->
      Format.fprintf fmt "escape_xs denominator <= 0 at region=%d group=%d" reg group
  ;;

  let equal (a : t) (b : t) =
    match a, b with
    | Invalid_annular_radii x, Invalid_annular_radii y ->
      eq_f x.r_in_cm y.r_in_cm && eq_f x.r_fo_cm y.r_fo_cm
    | Empty_grid x, Empty_grid y -> x.n_reg = y.n_reg && x.n_groups = y.n_groups
    | Invalid_bell_factor x, Invalid_bell_factor y -> eq_f x y
    | Dancoff_length_mismatch x, Dancoff_length_mismatch y ->
      x.got = y.got && x.expected = y.expected
    | Invalid_mean_chord x, Invalid_mean_chord y ->
      x.reg = y.reg && eq_f x.mean_chord_cm y.mean_chord_cm
    | Dancoff_out_of_range x, Dancoff_out_of_range y ->
      x.reg = y.reg && x.group = y.group && eq_f x.dancoff y.dancoff
    | Non_positive_denominator x, Non_positive_denominator y ->
      x.reg = y.reg && x.group = y.group
    | _, _ -> false
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Validate = struct
  (* types *)
  type csr_context =
    | Scatter_csr of
        { zai : int
        ; legendre : int
        }
    | Chi_matrix_csr of int

  type csr_reason =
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

  type csr_error =
    { context : csr_context
    ; reason : csr_reason
    }

  type t =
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

  let pp_csr_context fmt = function
    | Scatter_csr { zai; legendre } -> Format.fprintf fmt "nuclide %d l=%d" zai legendre
    | Chi_matrix_csr zai -> Format.fprintf fmt "nuclide %d chi_matrix" zai
  ;;

  let pp_csr_reason fmt = function
    | Dimension_mismatch { rows; cols; expected } ->
      Format.fprintf fmt "CSR dimensions %dx%d != %dx%d" rows cols expected expected
    | Indptr_length_mismatch _ -> Format.pp_print_string fmt "indptr length != G+1"
    | Indptr_nonzero_start _ -> Format.pp_print_string fmt "indptr.(0) != 0"
    | Indptr_nnz_mismatch _ -> Format.pp_print_string fmt "indptr.(G) != nnz"
    | Values_length_mismatch _ ->
      Format.pp_print_string fmt "values length != indices length"
    | Indptr_not_monotonic r -> Format.fprintf fmt "indptr not monotonic at row %d" r
    | Column_index_out_of_bounds k ->
      Format.fprintf fmt "column index out of bounds at %d" k
    | Unsorted_column_index k ->
      Format.fprintf fmt "duplicate or unsorted CSR column index at %d" k
    | Non_finite_value k -> Format.fprintf fmt "non-finite CSR value at %d" k
  ;;

  let equal_csr (a : csr_error) (b : csr_error) = a = b

  let pp_csr fmt { context; reason } =
    Format.fprintf fmt "%a: %a" pp_csr_context context pp_csr_reason reason
  ;;

  let csr_to_string err = Format.asprintf "%a" pp_csr err

  (* functions *)
  let pp fmt = function
    | Empty_energy_bounds ->
      Format.pp_print_string fmt "energy_bounds_ev must have at least 2 bounds (G >= 1)"
    | Energy_bounds_not_descending ->
      Format.pp_print_string
        fmt
        "Invariant (i): energy_bounds_ev must satisfy E_0 > E_1 > ... > E_G > 0"
    | Empty_region_ids -> Format.pp_print_string fmt "region_ids cannot be empty"
    | Unsafe_region_id ->
      Format.pp_print_string
        fmt
        "region_ids must be non-empty safe HDF5 path segments (no '/', '..', '\\', or \
         NUL)"
    | Duplicate_region_id ->
      Format.pp_print_string fmt "region_ids contains duplicate entries"
    | Inv_velocity_shape_mismatch ->
      Format.pp_print_string fmt "inv_velocity_s_per_cm shape mismatch"
    | Inv_velocity_non_positive ->
      Format.pp_print_string fmt "inv_velocity_s_per_cm entries must be finite and > 0"
    | Insufficient_grid_entries ->
      Format.pp_print_string
        fmt
        "temperature_grid_k and sigma0_grid_b must each have >= 2 entries"
    | Non_ascending_temperature_grid ->
      Format.pp_print_string
        fmt
        "temperature_grid_k must be strictly ascending, finite, and > 0"
    | Non_monotonic_sigma0_grid ->
      Format.pp_print_string
        fmt
        "sigma0_grid_b must be strictly monotonic (ascending or descending), finite, and \
         > 0"
    | Delayed_lambda_non_positive ->
      Format.pp_print_string fmt "delayed_lambda_s_inv entries must be finite and > 0"
    | Invalid_escape_xs ->
      Format.pp_print_string
        fmt
        "escape_xs domain or shape check failed (dancoff must lie in [0, 1])"
    | Invalid_decay_heat_metadata ->
      Format.pp_print_string
        fmt
        "decay_heat metadata must be non-empty with equal lengths, alpha_h >= 0 summing \
         to 1, lambda_h_s_inv > 0"
    | Empty_nuclides -> Format.pp_print_string fmt "nuclides cannot be empty"
    | Missing_required_rx_names ->
      Format.pp_print_string
        fmt
        "rx_names must contain 'total', 'absorption', 'fission', and 'n2n'"
    | Duplicate_sph_region reg -> Format.fprintf fmt "duplicate SPH region '%s'" reg
    | Unknown_sph_region reg ->
      Format.fprintf fmt "SPH region '%s' not found in manifest region_ids" reg
    | Sph_length_mismatch { region; got; expected } ->
      Format.fprintf fmt "SPH region '%s' factor length %d != G=%d" region got expected
    | Sph_factor_non_positive reg ->
      Format.fprintf fmt "SPH region '%s' factors must be finite and > 0" reg
    | Duplicate_pin_recon_region reg ->
      Format.fprintf fmt "duplicate pin_recon region '%s'" reg
    | Unknown_pin_recon_region reg ->
      Format.fprintf fmt "pin_recon region '%s' not found in manifest region_ids" reg
    | Pin_recon_empty reg ->
      Format.fprintf fmt "pin_recon region '%s' form_factors empty" reg
    | Pin_recon_factor_non_positive reg ->
      Format.fprintf fmt "pin_recon region '%s' factors must be finite and > 0" reg
    | Pin_recon_mean_not_unit { region; mean } ->
      Format.fprintf
        fmt
        "pin_recon region '%s' mean factor %.12g != 1.0"
        region
        (F.to_float mean)
    | Duplicate_nuclide_zai zai -> Format.fprintf fmt "duplicate nuclide ZAI %d" zai
    | Invalid_atomic_mass zai ->
      Format.fprintf fmt "nuclide %d: invalid atomic_mass_amu" zai
    | Invalid_nuclide_scalar_metadata zai ->
      Format.fprintf fmt "nuclide %d: negative or non-finite scalar metadata" zai
    | Sigma_inf_shape_mismatch zai ->
      Format.fprintf fmt "nuclide %d: sigma_inf shape mismatch" zai
    | Negative_sigma_inf zai ->
      Format.fprintf fmt "Invariant (iii): nuclide %d negative sigma_inf" zai
    | F_factors_shape_mismatch zai ->
      Format.fprintf fmt "nuclide %d: f_factors shape mismatch" zai
    | Non_positive_f_factors zai ->
      Format.fprintf fmt "Invariant (iii): nuclide %d non-positive f_factors" zai
    | Chi_prompt_length_mismatch { zai; got; expected } ->
      Format.fprintf fmt "nuclide %d: chi_prompt length %d != G=%d" zai got expected
    | Negative_chi_prompt zai ->
      Format.fprintf fmt "nuclide %d: negative or non-finite chi_prompt" zai
    | Chi_delayed_length_mismatch { zai; got; expected } ->
      Format.fprintf fmt "nuclide %d: chi_delayed length %d != I*G=%d" zai got expected
    | Negative_chi_delayed zai ->
      Format.fprintf fmt "nuclide %d: negative or non-finite chi_delayed" zai
    | Nu_prompt_length_mismatch { zai; got; expected } ->
      Format.fprintf fmt "nuclide %d: nu_prompt length %d != G=%d" zai got expected
    | Invalid_nu_prompt zai ->
      Format.fprintf
        fmt
        "nuclide %d: negative, non-finite, or unphysical (> 20) nu_prompt"
        zai
    | Nu_delayed_length_mismatch { zai; got; expected } ->
      Format.fprintf fmt "nuclide %d: nu_delayed length %d != I*G=%d" zai got expected
    | Negative_nu_delayed zai ->
      Format.fprintf fmt "nuclide %d: negative or non-finite nu_delayed" zai
    | Unphysical_nu_delayed_sum { zai; group; sum } ->
      Format.fprintf
        fmt
        "nuclide %d g=%d unphysical nu_delayed sum %.12g > 1.0"
        zai
        group
        (F.to_float sum)
    | Nu_fission_mismatch { zai; group; nu_sig_f; expected } ->
      Format.fprintf
        fmt
        "nuclide %d g=%d nu_fission=%.12g disagrees with (nu_p+nu_d)*sig_f=%.12g"
        zai
        group
        (F.to_float nu_sig_f)
        (F.to_float expected)
    | Scatter_l_length_mismatch zai ->
      Format.fprintf fmt "nuclide %d: scatter_l length mismatch" zai
    | Csr_error e -> pp_csr fmt e
    | Chi_prompt_not_normalized { zai; sum } ->
      Format.fprintf
        fmt
        "Invariant (ii): nuclide %d chi_prompt sum = %.12g != 1"
        zai
        (F.to_float sum)
    | Chi_delayed_not_normalized { zai; family } ->
      Format.fprintf fmt "Invariant (ii): nuclide %d chi_delayed[%d] sum != 1" zai family
    | Decay_branching_length_mismatch zai ->
      Format.fprintf fmt "nuclide %d: decay_branching array length mismatch" zai
    | Decay_mode_out_of_range zai ->
      Format.fprintf
        fmt
        "nuclide %d: decay_branching mode_id outside documented 0..7 range"
        zai
    | Invalid_decay_target_zai zai ->
      Format.fprintf fmt "nuclide %d: invalid decay target ZAI" zai
    | Decay_branching_ratio_out_of_range zai ->
      Format.fprintf fmt "nuclide %d: decay branching ratio outside [0, 1]" zai
    | Decay_branching_not_normalized { zai; sum } ->
      Format.fprintf
        fmt
        "Invariant (iv): nuclide %d decay branching sum = %.12g != 1"
        zai
        (F.to_float sum)
    | Transmutation_branching_shape_mismatch zai ->
      Format.fprintf fmt "nuclide %d: transmutation_branching shape mismatch" zai
    | Transmutation_rx_id_out_of_range zai ->
      Format.fprintf fmt "nuclide %d: transmutation_branching rx_id out of u8 range" zai
    | Invalid_transmutation_target_zai zai ->
      Format.fprintf fmt "nuclide %d: invalid transmutation target ZAI" zai
    | Isomeric_ratios_out_of_range zai ->
      Format.fprintf fmt "nuclide %d: isomeric_ratios outside [0, 1]" zai
    | Fission_yields_shape_mismatch zai ->
      Format.fprintf fmt "nuclide %d: fission_yields shape mismatch" zai
    | Invalid_fission_yield_energies zai ->
      Format.fprintf fmt "nuclide %d: invalid fission_yields incident_energies_ev" zai
    | Invalid_fission_product_zai zai ->
      Format.fprintf fmt "nuclide %d: invalid fission product ZAI" zai
    | Invalid_sf_product_zai zai ->
      Format.fprintf fmt "nuclide %d: invalid SF product ZAI" zai
    | Negative_or_non_finite_fission_yield zai ->
      Format.fprintf fmt "nuclide %d: negative or non-finite fission yield" zai
    | Gendf_closure_negative_diagonal { zai; group; implied } ->
      Format.fprintf
        fmt
        "NJOY GROUPR closure: nuclide %d g=%d implied diagonal %.12g < 0"
        zai
        group
        (F.to_float implied)
    | Gendf_closure_mismatch { zai; group; actual; expected } ->
      Format.fprintf
        fmt
        "NJOY GROUPR closure: nuclide %d g=%d actual=%.12g != expected=%.12g"
        zai
        group
        (F.to_float actual)
        (F.to_float expected)
    | Duplicate_region_nuclides reg ->
      Format.fprintf fmt "duplicate region_nuclides entry '%s'" reg
    | Unknown_region_nuclides reg ->
      Format.fprintf fmt "region_nuclides '%s' not found in manifest region_ids" reg
    | Region_nuclides_count_mismatch { region; got; expected } ->
      Format.fprintf
        fmt
        "region_nuclides '%s' count %d != nuclides %d"
        region
        got
        expected
    | Region_nuclides_zai_mismatch { region; index } ->
      Format.fprintf fmt "region_nuclides '%s' ZAI mismatch at index %d" region index
    | Cov_duplicate_zai zai ->
      Format.fprintf fmt "covariance of ZAI %d: duplicate ZAI" zai
    | Cov_unknown_zai zai ->
      Format.fprintf fmt "covariance of ZAI %d: ZAI is not a nuclide of the bundle" zai
    | Cov_n_groups_mismatch { zai; got; expected } ->
      Format.fprintf fmt "covariance of ZAI %d: n_groups %d != G=%d" zai got expected
    | Cov_empty_reactions zai ->
      Format.fprintf fmt "covariance of ZAI %d: no reactions" zai
    | Cov_invalid_reaction_code zai ->
      Format.fprintf
        fmt
        "covariance of ZAI %d: reaction codes must be positive u32 values"
        zai
    | Cov_duplicate_reaction_code zai ->
      Format.fprintf fmt "covariance of ZAI %d: duplicate reaction code" zai
    | Cov_matrix_shape_mismatch { zai; n } ->
      Format.fprintf
        fmt
        "covariance of ZAI %d: rel_cov/factor length != N*N with N=%d"
        zai
        n
    | Cov_invalid_clip_frobenius zai ->
      Format.fprintf
        fmt
        "covariance of ZAI %d: clip_frobenius_rel must be finite and >= 0"
        zai
    | Cov_non_finite_entry zai ->
      Format.fprintf fmt "covariance of ZAI %d: non-finite rel_cov or factor entry" zai
    | Cov_negative_variance { zai; index } ->
      Format.fprintf fmt "covariance of ZAI %d: negative variance at index %d" zai index
    | Cov_not_symmetric { zai; row; col } ->
      Format.fprintf
        fmt
        "covariance of ZAI %d: rel_cov not symmetric at (%d, %d)"
        zai
        row
        col
    | Cov_factor_not_lower_triangular { zai; row; col } ->
      Format.fprintf
        fmt
        "covariance of ZAI %d: factor not lower-triangular at (%d, %d)"
        zai
        row
        col
    | Negative_legendre_order l ->
      Format.fprintf fmt "legendre_order_max=%d must be >= 0" l
    | Duplicate_rx_name name ->
      Format.fprintf fmt "rx_names contains duplicate entry '%s'" name
    | Duplicate_rx_ss_name name ->
      Format.fprintf fmt "rx_ss_names contains duplicate entry '%s'" name
    | Unsorted_fission_product_zais zai ->
      Format.fprintf
        fmt
        "nuclide %d: fission_yields.product_zais must be strictly ascending"
        zai
    | Chi_matrix_negative_entry { zai; index } ->
      Format.fprintf fmt "nuclide %d: negative chi_matrix entry at %d" zai index
    | Chi_matrix_column_not_normalized { zai; col; sum } ->
      Format.fprintf
        fmt
        "nuclide %d: chi_matrix column %d sum = %.12g != 1.0"
        zai
        col
        (F.to_float sum)
    | Cov_zais_not_ascending { prev; cur } ->
      Format.fprintf fmt "covariances must be sorted in ascending ZAI (%d >= %d)" prev cur
    | Cov_factor_negative_diagonal { zai; index } ->
      Format.fprintf
        fmt
        "covariance of ZAI %d: negative factor diagonal at index %d"
        zai
        index
    | Cov_factor_llt_mismatch { zai; max_err; max_diag } ->
      Format.fprintf
        fmt
        "covariance of ZAI %d: factor max|L L^T - rel_cov| = %.3e exceeds tolerance for \
         max diag %.3e"
        zai
        (F.to_float max_err)
        (F.to_float max_diag)
  ;;

  let equal (a : t) (b : t) =
    match a, b with
    | Pin_recon_mean_not_unit x, Pin_recon_mean_not_unit y ->
      x.region = y.region && eq_f x.mean y.mean
    | Unphysical_nu_delayed_sum x, Unphysical_nu_delayed_sum y ->
      x.zai = y.zai && x.group = y.group && eq_f x.sum y.sum
    | Nu_fission_mismatch x, Nu_fission_mismatch y ->
      x.zai = y.zai
      && x.group = y.group
      && eq_f x.nu_sig_f y.nu_sig_f
      && eq_f x.expected y.expected
    | Chi_prompt_not_normalized x, Chi_prompt_not_normalized y ->
      x.zai = y.zai && eq_f x.sum y.sum
    | Decay_branching_not_normalized x, Decay_branching_not_normalized y ->
      x.zai = y.zai && eq_f x.sum y.sum
    | Gendf_closure_negative_diagonal x, Gendf_closure_negative_diagonal y ->
      x.zai = y.zai && x.group = y.group && eq_f x.implied y.implied
    | Gendf_closure_mismatch x, Gendf_closure_mismatch y ->
      x.zai = y.zai
      && x.group = y.group
      && eq_f x.actual y.actual
      && eq_f x.expected y.expected
    | Chi_matrix_column_not_normalized x, Chi_matrix_column_not_normalized y ->
      x.zai = y.zai && x.col = y.col && eq_f x.sum y.sum
    | Cov_factor_llt_mismatch x, Cov_factor_llt_mismatch y ->
      x.zai = y.zai && eq_f x.max_err y.max_err && eq_f x.max_diag y.max_diag
    | ( ( Pin_recon_mean_not_unit _
        | Unphysical_nu_delayed_sum _
        | Nu_fission_mismatch _
        | Chi_prompt_not_normalized _
        | Decay_branching_not_normalized _
        | Gendf_closure_negative_diagonal _
        | Gendf_closure_mismatch _
        | Chi_matrix_column_not_normalized _
        | Cov_factor_llt_mismatch _ )
      , _ )
    | ( _
      , ( Pin_recon_mean_not_unit _
        | Unphysical_nu_delayed_sum _
        | Nu_fission_mismatch _
        | Chi_prompt_not_normalized _
        | Decay_branching_not_normalized _
        | Gendf_closure_negative_diagonal _
        | Gendf_closure_mismatch _
        | Chi_matrix_column_not_normalized _
        | Cov_factor_llt_mismatch _ ) ) -> false
    | x, y -> x = y
  ;;

  let to_string err = Format.asprintf "%a" pp err
end
