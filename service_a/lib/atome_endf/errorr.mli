@@ (* SPDX-License-Identifier: MIT *) portable

(** NJOY2016 ERRORR output tape parser (ASCII, ENDF-like 6 x E11 fields).

    Record layout written by [errorr.f90] (subroutines [sigc], [fssigc] and [covout]) and
    checked against the NJOY2016 reference tapes of tests 15 (MF31 and MF33) and 27
    (MF35):
    - MF1/MT451: HEAD [ZA, AWR, IVERF, 0, -11 (-12 for mfcov=35), 0], then LIST
      [TEMPIN, 0, NGN, 0, NGN+1, 0] holding the NGN+1 group bounds in eV, ascending;
    - MF3/MT: LIST [ZA, 0, 0, 0, NGN, 0], the group cross sections (ascending energy);
    - MF5/MT18 (mfcov=35): LIST [0, EFMEAN, 0, 0, NGN, 0], the group fission spectrum;
    - MF33/MT (mfcov=33, and mfcov=31 whose nubar covariances MT452/455/456 are written as
      MF33) and MF35/MT18 (mfcov=35): HEAD [ZA, AWR, 0, 0, 0, NK], then for each of the NK
      partners a CONT [0, 0, MAT1, MT1, 0, NGN] followed by row LIST records
      [0, 0, NG2, IG2LO, NG2, IG] holding cov(IG, IG2LO .. IG2LO+NG2-1) (1-based,
      ascending energy). All-zero rows are omitted; row IG = NGN is always written and
      closes the matrix.

    Every group index is reversed to the Atome order (group 0 = highest energy). One
    material per tape (one ERRORR run per output tape). Every value is [portable]. *)

(* - constants section - *)

(** Reaction code of the prompt fission spectrum (MF35/MT18) covariances. *)
val chi_mt : int

(* - types section - *)

type cov_block =
  { mt : int (** row reaction (MT; [chi_mt] for MF35/MT18) *)
  ; mt1 : int (** column reaction (MT; [chi_mt] for MF35/MT18) *)
  ; mat1 : int (** always 0 (same material): other-material partners are not kept *)
  ; matrix : float array
  (** [NGN * NGN] row-major in Atome group order: [matrix.(g * NGN + g')] is the relative
      covariance of [mt] in group [g] with [mt1] in group [g'] *)
  }

(** Why a covariance partner block was skipped. *)
type skip_reason =
  | Other_material (** its MAT1 is another material *)
  | Not_fission_spectrum (** an MF35 partner other than MT18 *)

(** One skipped ERRORR block or section, located by the MAT / MF / MT of its section. *)
type warning =
  | Skipped_partner of
      { mat : int
      ; mf : int
      ; mt : int
      ; mat1 : int
      ; mt1 : int
      ; reason : skip_reason
      }
  | Section_skipped of
      { mat : int
      ; mf : int
      ; mt : int
      }

type tape =
  { mat : int
  ; za : int
  ; awr : float
  ; temp_k : float (** ERRORR TEMPIN *)
  ; num_groups : int (** NGN *)
  ; energy_bounds_ev : float array (** [NGN + 1], descending (Atome order) *)
  ; xs_by_mt : (int * float array) list (** MF3 group values [NGN] per MT, tape order *)
  ; chi : float array option (** MF5/MT18 group fission spectrum [NGN] (mfcov=35) *)
  ; blocks : cov_block list (** covariance blocks in tape order *)
  ; other_material_blocks : int (** partner blocks skipped because MAT1 is another MAT *)
  ; warnings : warning list (** skipped blocks and sections, tape order *)
  }

(* - functions section - *)

(** One-line rendering, e.g.
    ["MAT 9228 MF33/MT102: skipped partner MAT1=9437 MT1=18 (other material)"]. *)
val warning_to_string : warning -> string

val parse_cards : Endf_record.card array -> (tape, Atome_error.Errorr.t) result
val parse_string : string -> (tape, Atome_error.Errorr.t) result
val parse_file : string -> (tape, Atome_error.Errorr.t) result
