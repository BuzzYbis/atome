(** Phantom-typed physical units, energy-group indices, and canonical nuclide IDs.

    Every value is [portable]: the OxCaml mode checker verifies that none captures shared
    mutable state, so the parsers built on them may run on any domain. *)

module Units : sig @@ portable
  type barn
  type cm_inv
  type atom_per_b_cm
  type kelvin
  type ev
  type s_inv

  (** Exposed as [private float] for Flambda2 unboxing; [of_float] is hidden. *)
  type 'u qty = private float

  external barn : float -> barn qty = "%identity"
  external cm_inv : float -> cm_inv qty = "%identity"
  external atom_per_b_cm : float -> atom_per_b_cm qty = "%identity"
  external kelvin : float -> kelvin qty = "%identity"
  external ev : float -> ev qty = "%identity"
  external s_inv : float -> s_inv qty = "%identity"
  external to_float : 'u qty -> float = "%identity"
  val add : 'u qty -> 'u qty -> 'u qty
  val sub : 'u qty -> 'u qty -> 'u qty
  val scale : float -> 'u qty -> 'u qty
  val mul_density_xs : atom_per_b_cm qty -> barn qty -> cm_inv qty
  val sqrt_kelvin : kelvin qty -> float
end

module Group_idx : sig @@ portable
  type src = private int
  type dst = private int

  external of_int_src : int -> src = "%identity"
  external of_int_dst : int -> dst = "%identity"
  external to_int_src : src -> int = "%identity"
  external to_int_dst : dst -> int = "%identity"
end

module Nuclide_id : sig @@ portable
  (** Canonical ZAI integer: [z * 10000 + a * 10 + isomer] or LFP [9900000..9909999]. *)
  type t = private int

  val make : z:int -> a:int -> isomer:int -> (t, string) result
  val make_lfp : int -> (t, string) result
  val z_a_m : t -> (int * int * int) option
  val is_lfp : t -> bool
  external to_int : t -> int = "%identity"
  val to_hdf5_group : t -> string
end
