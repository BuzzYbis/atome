(* - Physical Units --------------------------------------------------------- *)

(** Phantom-typed physical units, group indices, and canonical ZAI identifiers. *)
module Units = struct
  type barn
  type cm_inv
  type atom_per_b_cm
  type kelvin
  type ev
  type s_inv
  type 'u qty = float

  external barn : float -> barn qty @@ portable = "%identity"
  external cm_inv : float -> cm_inv qty @@ portable = "%identity"
  external atom_per_b_cm : float -> atom_per_b_cm qty @@ portable = "%identity"
  external kelvin : float -> kelvin qty @@ portable = "%identity"
  external ev : float -> ev qty @@ portable = "%identity"
  external s_inv : float -> s_inv qty @@ portable = "%identity"
  external to_float : 'u qty -> float @@ portable = "%identity"

  let[@inline] add a b = a +. b
  let[@inline] sub a b = a -. b
  let[@inline] scale s x = s *. x
  let[@inline] mul_density_xs n xs = n *. xs
  let[@inline] sqrt_kelvin t = Float.sqrt t
end

(* - Energy Group Indices --------------------------------------------------- *)

module Group_idx = struct
  type src = int
  type dst = int

  external of_int_src : int -> src @@ portable = "%identity"
  external of_int_dst : int -> dst @@ portable = "%identity"
  external to_int_src : src -> int @@ portable = "%identity"
  external to_int_dst : dst -> int @@ portable = "%identity"
end

(* - Canonical Nuclide Identifiers ------------------------------------------ *)

module Nuclide_id = struct
  type t = int

  (* Cold failure constructors keep error allocation stubs off hot validation paths. *)
  let[@cold] err_z z : ('a, Atome_error.Nuclide_id.t) result =
    Error (Atome_error.Nuclide_id.Z_out_of_bounds z)
  ;;

  let[@cold] err_a a : ('a, Atome_error.Nuclide_id.t) result =
    Error (Atome_error.Nuclide_id.A_out_of_bounds a)
  ;;

  let[@cold] err_isomer m : ('a, Atome_error.Nuclide_id.t) result =
    Error (Atome_error.Nuclide_id.Isomer_out_of_bounds m)
  ;;

  let[@cold] err_lfp zai : ('a, Atome_error.Nuclide_id.t) result =
    Error (Atome_error.Nuclide_id.Lfp_zai_out_of_bounds zai)
  ;;

  (* Reserved ZAI band [9900000..9909999] for lumped fission products (LFPs). *)
  let lfp_min = 9_900_000
  let lfp_max = 9_909_999

  let[@zero_alloc strict] make_or_null ~z ~a ~isomer : t or_null =
    if z >= 0 && z <= 118 && a >= 0 && a <= 300 && isomer >= 0 && isomer <= 9
    then This ((z * 10_000) + (a * 10) + isomer)
    else Null
  ;;

  let make ~z ~a ~isomer =
    match make_or_null ~z ~a ~isomer with
    | This id -> Ok id
    | Null ->
      if z < 0 || z > 118
      then err_z z
      else if a < 0 || a > 300
      then err_a a
      else err_isomer isomer
  ;;

  let make_lfp zai = if zai >= lfp_min && zai <= lfp_max then Ok zai else err_lfp zai
  let[@zero_alloc] is_lfp zai = zai >= lfp_min && zai <= lfp_max

  let z_a_m zai =
    if is_lfp zai
    then None
    else (
      let z = zai / 10_000 in
      let rem = zai mod 10_000 in
      let a = rem / 10 in
      let m = rem mod 10 in
      Some (z, a, m))
  ;;

  external to_int : t -> int @@ portable = "%identity"

  let to_hdf5_group zai =
    match z_a_m zai with
    | Some (z, a, m) -> Printf.sprintf "%d_%d_%d" z a m
    | None -> Printf.sprintf "lfp/%d" zai
  ;;
end
