(* SPDX-License-Identifier: MIT *)

(** Internal ENDF/GENDF/ERRORR and kernel-status error definitions re-exported by
    [Atome_error]. *)

module F = Stdlib_upstream_compatible.Float_u

let eq_f (a : float#) (b : float#) = Float.equal (F.to_float a) (F.to_float b)

(* - modules section - *)

module Annulus_status = struct
  (* types *)
  type t =
    | Ok
    | Invalid_radii

  (* functions *)
  let equal (a : t) (b : t) = a = b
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
    | Unsorted_column_index
    | Non_finite_value

  (* functions *)
  let equal (a : t) (b : t) = a = b
end

module Nuclide_id = struct
  (* types *)
  type t =
    | Z_out_of_bounds of int
    | A_out_of_bounds of int
    | Isomer_out_of_bounds of int
    | Lfp_zai_out_of_bounds of int

  (* functions *)
  let equal (a : t) (b : t) = a = b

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

  let equal (a : t) (b : t) = a = b
  let to_string err = Format.asprintf "%a" pp err
end

module Mf1_mt458 = struct
  (* types *)
  type t =
    | Truncated_section
    | Insufficient_list_entries of int
    | Endf_error of Endf_record.t

  (* functions *)
  let equal (a : t) (b : t) = a = b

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

  let equal (a : t) (b : t) =
    match a, b with
    | Invalid_le_plus_1 x, Invalid_le_plus_1 y -> x.le_plus_1 = y.le_plus_1 && x.mt = y.mt
    | Invalid_incident_energy x, Invalid_incident_energy y ->
      eq_f x.energy_ev y.energy_ev && x.mt = y.mt
    | Non_ascending_incident_energy x, Non_ascending_incident_energy y ->
      x.idx = y.idx && x.mt = y.mt
    | Invalid_nfp x, Invalid_nfp y -> x.nfp = y.nfp && x.mt = y.mt && x.zai = y.zai
    | Negative_or_non_finite_yield x, Negative_or_non_finite_yield y ->
      eq_f x.yield y.yield && x.mt = y.mt
    | Endf_error x, Endf_error y -> Endf_record.equal x y
    | _, _ -> false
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

  let equal_rtyp (a : rtyp_error) (b : rtyp_error) =
    match a, b with
    | Non_positive_rtyp x, Non_positive_rtyp y -> eq_f x y
    | Out_of_range_rfs x, Out_of_range_rfs y -> x = y
    | Malformed_rtyp x, Malformed_rtyp y -> eq_f x y
    | Unsupported_primary_code x, Unsupported_primary_code y ->
      eq_f x.rtyp y.rtyp && x.code = y.code
    | Unsupported_digit x, Unsupported_digit y -> eq_f x.rtyp y.rtyp && x.digit = y.digit
    | Invalid_target_nuclide x, Invalid_target_nuclide y ->
      eq_f x.rtyp y.rtyp
      && x.z = y.z
      && x.a = y.a
      && x.isomer = y.isomer
      && Nuclide_id.equal x.cause y.cause
    | _, _ -> false
  ;;

  let equal (a : t) (b : t) =
    match a, b with
    | Endf_error x, Endf_error y -> Endf_record.equal x y
    | Invalid_ndk x, Invalid_ndk y -> x.ndk = y.ndk && x.zai = y.zai
    | Negative_branching_ratio x, Negative_branching_ratio y -> x = y
    | Branching_sum_deviation x, Branching_sum_deviation y ->
      x.zai = y.zai && eq_f x.br_sum y.br_sum && eq_f x.dev y.dev
    | _, _ -> false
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

  let equal (a : t) (b : t) =
    match a, b with
    | Invalid_za_awr x, Invalid_za_awr y ->
      x.section = y.section && x.za = y.za && eq_f x.awr y.awr
    | Invalid_za_awr _, _ | _, Invalid_za_awr _ -> false
    | x, y -> x = y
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

  let equal (a : t) (b : t) =
    match a, b with
    | Non_ascending_temperature x, Non_ascending_temperature y ->
      x.mat = y.mat && eq_f x.temp_cur_k y.temp_cur_k && eq_f x.temp_prev_k y.temp_prev_k
    | Invalid_sigma_inf x, Invalid_sigma_inf y ->
      x.zai = y.zai && eq_f x.sigma_inf y.sigma_inf && x.rx_name = y.rx_name && x.g = y.g
    | Invalid_sigma x, Invalid_sigma y ->
      x.zai = y.zai
      && eq_f x.sigma y.sigma
      && x.rx_name = y.rx_name
      && x.t_idx = y.t_idx
      && x.s0_idx = y.s0_idx
      && x.g = y.g
    | Invalid_f_factor x, Invalid_f_factor y ->
      x.zai = y.zai
      && eq_f x.ratio y.ratio
      && eq_f x.sigma y.sigma
      && eq_f x.sigma_inf y.sigma_inf
      && x.rx_name = y.rx_name
      && x.t_idx = y.t_idx
      && x.s0_idx = y.s0_idx
      && x.g = y.g
    | ( ( Non_ascending_temperature _
        | Invalid_sigma_inf _
        | Invalid_sigma _
        | Invalid_f_factor _ )
      , _ )
    | ( _
      , ( Non_ascending_temperature _
        | Invalid_sigma_inf _
        | Invalid_sigma _
        | Invalid_f_factor _ ) ) -> false
    | x, y -> x = y
  ;;

  let to_string err = Format.asprintf "%a" pp err
end
