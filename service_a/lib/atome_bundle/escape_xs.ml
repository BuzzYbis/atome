open Types

(** Annular fuel pellet mean chord length referred to outer surface [cm] (ATOME-SPEC-01
    Eq. 3.6): l_bar = 4 * V_fuel / S_outer = 2 * (r_fo^2 - r_in^2) / r_fo. *)
let mean_chord_annular_cm ~r_in_cm ~r_fo_cm =
  if (not (Float.is_finite r_in_cm && Float.is_finite r_fo_cm))
     || r_in_cm < 0.0
     || r_fo_cm <= r_in_cm
  then
    Error (Printf.sprintf "invalid annular radii r_in=%.6g r_fo=%.6g cm" r_in_cm r_fo_cm)
  else Ok (2.0 *. ((r_fo_cm *. r_fo_cm) -. (r_in_cm *. r_in_cm)) /. r_fo_cm)
;;

(** Computes lattice escape cross-sections Sigma_[{e,r,g}] [cm^-1] via Wigner-Bell-Dancoff
    rational equivalence (ATOME-SPEC-01 Eq. 3.6). *)
let compute_escape_xs ~bell_factor ~mean_chord_cm ~dancoff ~n_groups =
  let n_reg = Array.length mean_chord_cm in
  if n_reg = 0 || n_groups <= 0
  then Error "escape_xs requires n_reg >= 1 and n_groups >= 1"
  else if (not (Float.is_finite bell_factor)) || bell_factor <= 0.0
  then Error (Printf.sprintf "bell_factor=%.6g must be > 0" bell_factor)
  else if Array.length dancoff <> n_reg * n_groups
  then
    Error
      (Printf.sprintf
         "dancoff length (%d) != n_reg * n_groups (%d)"
         (Array.length dancoff)
         (n_reg * n_groups))
  else (
    let sigma_e_cm_inv = Array.make (n_reg * n_groups) 0.0 in
    let err = ref None in
    for r = 0 to n_reg - 1 do
      let lbar = mean_chord_cm.(r) in
      if (not (Float.is_finite lbar)) || lbar <= 0.0
      then err := Some (Printf.sprintf "mean_chord_cm[%d]=%.6g must be > 0" r lbar)
      else
        for g = 0 to n_groups - 1 do
          let idx = (r * n_groups) + g in
          let c = dancoff.(idx) in
          if (not (Float.is_finite c)) || c < 0.0 || c > 1.0
          then err := Some (Printf.sprintf "dancoff[%d,%d]=%.6g outside [0,1]" r g c)
          else (
            let denom = 1.0 +. ((bell_factor -. 1.0) *. c) in
            if denom <= 0.0
            then err := Some "invalid Bell/Dancoff denominator <= 0"
            else sigma_e_cm_inv.(idx) <- bell_factor /. lbar *. ((1.0 -. c) /. denom))
        done
    done;
    match !err with
    | Some msg -> Error msg
    | None -> Ok { bell_factor; mean_chord_cm; dancoff; sigma_e_cm_inv })
;;
