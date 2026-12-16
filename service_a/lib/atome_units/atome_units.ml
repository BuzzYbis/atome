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

  let add a b = a +. b
  let sub a b = a -. b
  let scale s x = s *. x
  let mul_density_xs n xs = n *. xs
  let sqrt_kelvin t = Float.sqrt t
end

module Group_idx = struct
  type src = int
  type dst = int

  external of_int_src : int -> src @@ portable = "%identity"
  external of_int_dst : int -> dst @@ portable = "%identity"
  external to_int_src : src -> int @@ portable = "%identity"
  external to_int_dst : dst -> int @@ portable = "%identity"
end

module Nuclide_id = struct
  type t = int

  let lfp_min = 9_900_000
  let lfp_max = 9_909_999

  let make ~z ~a ~isomer =
    if z < 0 || z > 118
    then Error (Printf.sprintf "Z out of bounds [0..118]: %d" z)
    else if a < 0 || a > 300
    then Error (Printf.sprintf "A out of bounds [0..300]: %d" a)
    else if isomer < 0 || isomer > 9
    then Error (Printf.sprintf "isomer out of bounds [0..9]: %d" isomer)
    else Ok ((z * 10_000) + (a * 10) + isomer)
  ;;

  let make_lfp zai =
    if zai >= lfp_min && zai <= lfp_max
    then Ok zai
    else Error (Printf.sprintf "LFP ZAI out of bounds [9900000..9909999]: %d" zai)
  ;;

  let is_lfp zai = zai >= lfp_min && zai <= lfp_max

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
