(* SPDX-License-Identifier: MIT *)

(** Centralized OxCaml error hierarchy: immediate kernel status enums, immutable_data
    domain variants carrying inline unboxed [float#] payloads, and cold boundary
    formatting. *)

module F = Stdlib_upstream_compatible.Float_u

(* - modules section - *)

module Annulus_status = struct
  (* types *)
  type t =
    | Ok
    | Invalid_radii
end

module Csr_status = struct
  (* types *)
  type t =
    | Ok
    | Dimension_mismatch
    | Indptr_length_mismatch
    | Indptr_nonzero_start
    | Indptr_nnz_mismatch
    | Values_length_mismatch
    | Indptr_not_monotonic
    | Column_index_out_of_bounds
    | Non_finite_value
end

module Nuclide_id = struct
  (* types *)
  type t =
    | Z_out_of_bounds of int
    | A_out_of_bounds of int
    | Isomer_out_of_bounds of int
    | Lfp_zai_out_of_bounds of int

  (* functions *)
  let pp fmt = function
    | Z_out_of_bounds z -> Format.fprintf fmt "Z=%d out of bounds [0, 118]" z
    | A_out_of_bounds a -> Format.fprintf fmt "A=%d out of bounds [0, 300]" a
    | Isomer_out_of_bounds m -> Format.fprintf fmt "isomer=%d out of bounds [0, 9]" m
    | Lfp_zai_out_of_bounds zai ->
      Format.fprintf fmt "LFP ZAI=%d out of bounds [9900000, 9909999]" zai
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Endf_record = struct
  (* types *)
  type t =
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

  let rec pp fmt = function
    | Invalid_float { raw; normalized } ->
      Format.fprintf fmt "invalid ENDF float %S (normalized %S)" raw normalized
    | Invalid_int raw -> Format.fprintf fmt "invalid ENDF integer %S" raw
    | Malformed_mat_mf_mt { line; cause } ->
      Format.fprintf fmt "malformed MAT/MF/MT on line %S: %a" line pp cause
    | Unexpected_eof_list_header ->
      Format.pp_print_string fmt "unexpected EOF reading ENDF LIST header"
    | Negative_list_npl n1 -> Format.fprintf fmt "negative LIST NPL=%d" n1
    | Truncated_list { need; left } ->
      Format.fprintf
        fmt
        "truncated ENDF LIST (need %d data cards, only %d left)"
        need
        left
    | Non_positive_za za -> Format.fprintf fmt "invalid non-positive ZA=%d" za
    | Invalid_nuclide e -> Nuclide_id.pp fmt e
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Mf1_mt458 = struct
  (* types *)
  type t =
    | Truncated_section
    | Insufficient_list_entries of int
    | Endf_error of Endf_record.t

  (* functions *)
  let pp fmt = function
    | Truncated_section -> Format.pp_print_string fmt "truncated MF=1/MT=458 section"
    | Insufficient_list_entries got ->
      Format.fprintf fmt "MF=1/MT=458 expected >= 18 LIST entries, got %d" got
    | Endf_error e -> Endf_record.pp fmt e
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Mf8_mt454_459 = struct
  (* types *)
  type t =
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
  let pp fmt = function
    | Invalid_le_plus_1 { le_plus_1; mt } ->
      Format.fprintf fmt "invalid LE+1=%d in MF=8/MT=%d" le_plus_1 mt
    | Invalid_incident_energy { energy_ev; mt } ->
      Format.fprintf
        fmt
        "invalid incident energy %g in MF=8/MT=%d"
        (F.to_float energy_ev)
        mt
    | Non_ascending_incident_energy { idx; mt } ->
      Format.fprintf
        fmt
        "non-ascending incident_energies_ev at idx %d in MF=8/MT=%d"
        idx
        mt
    | Invalid_nfp { nfp; mt; zai } ->
      Format.fprintf fmt "invalid NFP=%d in MF=8/MT=%d for ZAI %d" nfp mt zai
    | Negative_or_non_finite_yield { yield; mt } ->
      Format.fprintf
        fmt
        "negative or non-finite yield %g in MF=8/MT=%d"
        (F.to_float yield)
        mt
    | Endf_error e -> Endf_record.pp fmt e
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Mf8_mt457 = struct
  (* types *)
  type rtyp_error =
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

  type t =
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

  let pp_rtyp fmt = function
    | Non_positive_rtyp rtyp ->
      Format.fprintf fmt "non-positive ENDF RTYP=%.3f" (F.to_float rtyp)
    | Out_of_range_rfs rfs -> Format.fprintf fmt "out-of-range daughter isomer RFS=%d" rfs
    | Malformed_rtyp rtyp ->
      Format.fprintf fmt "malformed ENDF RTYP=%.3f" (F.to_float rtyp)
    | Unsupported_primary_code { rtyp; code } ->
      Format.fprintf
        fmt
        "unsupported ENDF RTYP=%.3f (primary code %d outside 1..7)"
        (F.to_float rtyp)
        code
    | Unsupported_digit { rtyp; digit } ->
      Format.fprintf fmt "unsupported ENDF RTYP=%.3f (digit '%c')" (F.to_float rtyp) digit
    | Invalid_target_nuclide { rtyp; z; a; isomer; cause } ->
      Format.fprintf
        fmt
        "RTYP=%.3f invalid target (Z=%d,A=%d,m=%d): %a"
        (F.to_float rtyp)
        z
        a
        isomer
        Nuclide_id.pp
        cause
  ;;

  let rtyp_to_string err = Format.asprintf "%a" pp_rtyp err

  (* functions *)
  let pp fmt = function
    | Endf_error e -> Endf_record.pp fmt e
    | Invalid_ndk { ndk; zai } ->
      Format.fprintf fmt "invalid NDK=%d in MF=8/MT=457 for ZAI %d" ndk zai
    | Negative_branching_ratio zai ->
      Format.fprintf fmt "negative branching ratio for ZAI %d" zai
    | Branching_sum_deviation { zai; br_sum; dev } ->
      Format.fprintf
        fmt
        "ZAI %d decay branching sum %.12g != 1.0 (deviation %.3e > 1e-3)"
        zai
        (F.to_float br_sum)
        (F.to_float dev)
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Errorr = struct
  (* types *)
  type section =
    { mat : int
    ; mf : int
    ; mt : int
    }

  type t =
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

  let pp_section fmt s = Format.fprintf fmt "MAT %d MF%d/MT%d" s.mat s.mf s.mt

  (* functions *)
  let pp fmt = function
    | Endf_error e -> Endf_record.pp fmt e
    | List_runs_into_next_section { section; npl; next } ->
      Format.fprintf
        fmt
        "%a: LIST of %d values runs into %a"
        pp_section
        section
        npl
        pp_section
        next
    | Group_count_mismatch { section; got; expected } ->
      Format.fprintf
        fmt
        "%a: %d group values, expected NGN=%d"
        pp_section
        section
        got
        expected
    | Truncated_group_structure section ->
      Format.fprintf fmt "%a: truncated group-structure record" pp_section section
    | Invalid_ngn { section; ngn } ->
      Format.fprintf fmt "%a: invalid NGN=%d" pp_section section ngn
    | Bounds_count_mismatch { section; got; expected } ->
      Format.fprintf
        fmt
        "%a: %d group bounds, expected NGN+1=%d"
        pp_section
        section
        got
        expected
    | Invalid_za_awr { section; za; awr } ->
      Format.fprintf
        fmt
        "%a: invalid ZA=%d / AWR=%g"
        pp_section
        section
        za
        (F.to_float awr)
    | Non_ascending_group_bounds section ->
      Format.fprintf
        fmt
        "%a: group bounds are not finite, non-negative and strictly ascending"
        pp_section
        section
    | Unclosed_covariance_matrix { section; mat1; mt1; ngn } ->
      Format.fprintf
        fmt
        "%a partner MAT1=%d MT1=%d: covariance matrix not closed by row IG=NGN=%d"
        pp_section
        section
        mat1
        mt1
        ngn
    | Row_ng2_mismatch { section; mat1; mt1; ig; ng2; npl } ->
      Format.fprintf
        fmt
        "%a partner MAT1=%d MT1=%d: row IG=%d has NG2=%d but NPL=%d"
        pp_section
        section
        mat1
        mt1
        ig
        ng2
        npl
    | Row_out_of_order { section; mat1; mt1; ig; prev_ig; ngn } ->
      Format.fprintf
        fmt
        "%a partner MAT1=%d MT1=%d: row IG=%d out of order (previous %d, NGN=%d)"
        pp_section
        section
        mat1
        mt1
        ig
        prev_ig
        ngn
    | Row_columns_out_of_range { section; mat1; mt1; ig; col_lo; col_hi; ngn } ->
      Format.fprintf
        fmt
        "%a partner MAT1=%d MT1=%d: row IG=%d columns %d..%d outside 1..%d"
        pp_section
        section
        mat1
        mt1
        ig
        col_lo
        col_hi
        ngn
    | Negative_nk { section; nk } ->
      Format.fprintf fmt "%a: negative NK=%d" pp_section section nk
    | Trailing_records_after_partners { section; nk } ->
      Format.fprintf
        fmt
        "%a: records follow the NK=%d partner subsections"
        pp_section
        section
        nk
    | Missing_partner_subsection { section; index; nk } ->
      Format.fprintf
        fmt
        "%a: partner subsection %d of NK=%d missing"
        pp_section
        section
        index
        nk
    | Partner_ngn_mismatch { section; mat1; mt1; got; expected } ->
      Format.fprintf
        fmt
        "%a: partner MAT1=%d MT1=%d has NGN=%d, expected %d"
        pp_section
        section
        mat1
        mt1
        got
        expected
    | Multiple_materials { mat; prev_mat } ->
      Format.fprintf
        fmt
        "ERRORR tape holds a second material (MAT %d after MAT %d); one material per \
         tape is supported"
        mat
        prev_mat
    | Section_before_mf1_mt451 section ->
      Format.fprintf fmt "%a precedes the MF1/MT451 group structure" pp_section section
    | Duplicate_group_structure section ->
      Format.fprintf fmt "%a: duplicate group structure" pp_section section
    | Duplicate_section section ->
      Format.fprintf fmt "%a: duplicate section" pp_section section
    | Duplicate_cov_block { section; mt; mt1 } ->
      Format.fprintf
        fmt
        "%a: duplicate covariance block (MT %d, MT1 %d)"
        pp_section
        section
        mt
        mt1
    | Missing_mf1_mt451 ->
      Format.pp_print_string
        fmt
        "no MF1/MT451 record: empty tape or not an NJOY ERRORR output tape"
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Gendf = struct
  (* types *)
  type t =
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
  let pp fmt = function
    | Endf_error e -> Endf_record.pp fmt e
    | Invalid_nz { nz; mat } ->
      Format.fprintf fmt "invalid NZ=%d in GENDF MF=1/MT=451 HEAD (MAT=%d)" nz mat
    | Invalid_ntw { ntw; mat } ->
      Format.fprintf fmt "invalid NTW=%d in GENDF MF=1/MT=451 HEAD (MAT=%d)" ntw mat
    | Invalid_ngn { ngn; mat } ->
      Format.fprintf fmt "invalid NGN=%d in GENDF MAT=%d" ngn mat
    | Short_mf1_mt451_list { len; ntw; nz; ngn } ->
      Format.fprintf
        fmt
        "GENDF MF=1/MT=451 LIST length %d < ntw(%d)+nz(%d)+ngn(%d)+1"
        len
        ntw
        nz
        ngn
    | Invalid_section_head { mf; mt; nl; nz; mat } ->
      Format.fprintf fmt "invalid MF=%d/MT=%d HEAD NL=%d NZ=%d (MAT=%d)" mf mt nl nz mat
    | Invalid_mf3_fission_ng2 { mt; ng2 } ->
      Format.fprintf
        fmt
        "MF=3/MT=%d expected >= 3 slots (flux/dntc, nu, sig_f), got NG2=%d"
        mt
        ng2
    | Empty_temp_block_list ->
      Format.pp_print_string fmt "cannot merge empty list of GENDF temperature blocks"
    | Non_ascending_temperature { mat; temp_cur_k; temp_prev_k } ->
      Format.fprintf
        fmt
        "GENDF MAT=%d duplicate/non-ascending temperature %.6g K vs %.6g K"
        mat
        (F.to_float temp_cur_k)
        (F.to_float temp_prev_k)
    | Mismatched_group_count { mat; got; expected } ->
      Format.fprintf
        fmt
        "GENDF MAT=%d mismatched group count across temperatures (%d vs %d)"
        mat
        got
        expected
    | Mismatched_sigma0_length { mat; got; expected } ->
      Format.fprintf
        fmt
        "GENDF MAT=%d mismatched sigma0 grid length across temperatures (%d vs %d)"
        mat
        got
        expected
    | Mismatched_energy_bound { mat; idx } ->
      Format.fprintf
        fmt
        "GENDF MAT=%d energy_bounds mismatch across temperatures at k=%d"
        mat
        idx
    | Mismatched_sigma0_value { mat; idx } ->
      Format.fprintf
        fmt
        "GENDF MAT=%d sigma0_b mismatch across temperatures at is=%d"
        mat
        idx
    | Invalid_sigma_inf { zai; sigma_inf; rx_name; g } ->
      Format.fprintf
        fmt
        "GENDF ZAI %d invalid sigma_inf=%.12g for %s at g=%d"
        zai
        (F.to_float sigma_inf)
        rx_name
        g
    | Invalid_sigma { zai; sigma; rx_name; t_idx; s0_idx; g } ->
      Format.fprintf
        fmt
        "GENDF ZAI %d invalid sigma=%.12g for %s at T_idx=%d s0_idx=%d g=%d"
        zai
        (F.to_float sigma)
        rx_name
        t_idx
        s0_idx
        g
    | Invalid_f_factor { zai; ratio; sigma; sigma_inf; rx_name; t_idx; s0_idx; g } ->
      Format.fprintf
        fmt
        "GENDF ZAI %d invalid f-factor ratio %.12g (sigma=%.12g, sigma_inf=%.12g) for %s \
         at T_idx=%d s0_idx=%d g=%d"
        zai
        (F.to_float ratio)
        (F.to_float sigma)
        (F.to_float sigma_inf)
        rx_name
        t_idx
        s0_idx
        g
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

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
    | Non_finite_value k -> Format.fprintf fmt "non-finite CSR value at %d" k
  ;;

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
  ;;

  let to_string err = Format.asprintf "%a" pp err
end

module Writer = struct
  (* types *)
  type t =
    | Validation of Validate.t
    | Manifest_too_large of int
    | Io_error of string

  (* functions *)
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
    | Hdf5_error of string

  (* functions *)
  let pp fmt = function
    | Manifest_error { path; detail } ->
      Format.fprintf fmt "bundle manifest %s: %s" path detail
    | Missing_dataset path -> Format.fprintf fmt "bundle.h5: missing dataset %s" path
    | Shape_mismatch { dataset; expected; got } ->
      Format.fprintf fmt "bundle.h5: %s has %d values, expected %d" dataset got expected
    | Invalid_nuclide { zai; cause } ->
      Format.fprintf fmt "bundle nuclide %d: %a" zai Nuclide_id.pp cause
    | Hdf5_error msg -> Format.fprintf fmt "bundle.h5 read failed: %s" msg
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
    | Core_spectrum of string
    | Validation of Validate.t

  (* functions *)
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
    | Core_spectrum msg -> Format.fprintf fmt "core-map spectrum: %s" msg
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

  (* functions *)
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
