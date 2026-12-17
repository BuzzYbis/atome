(** Phantom-typed physical units, energy-group indices, and canonical nuclide IDs.

    Every value is [portable]: the OxCaml mode checker verifies that none captures shared
    mutable state, so the parsers built on them may run on any domain. *)

(** {1 Physical Units} *)

module Units : sig @@ portable
  type barn
  type cm_inv
  type atom_per_b_cm
  type kelvin
  type ev
  type s_inv

  (** Phantom-tagged scalar quantity; zero runtime boxing overhead over [float]. *)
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

  (** Microscopic XS [barn] * number density [atom/b-cm] -> macroscopic XS [cm^-1]. *)
  val mul_density_xs : atom_per_b_cm qty -> barn qty -> cm_inv qty

  val sqrt_kelvin : kelvin qty -> float
end

(** {1 Energy Group Indices} *)

(** Distinct source/destination energy-group indices (0 = highest energy). *)
module Group_idx : sig @@ portable
  type src = private int
  type dst = private int

  external of_int_src : int -> src = "%identity"
  external of_int_dst : int -> dst = "%identity"
  external to_int_src : src -> int = "%identity"
  external to_int_dst : dst -> int = "%identity"
end

(** {1 Nuclide Identifiers} *)

module Nuclide_id : sig @@ portable
  (** Canonical ZAI integer: [z * 10000 + a * 10 + isomer] or LFP [9900000..9909999]. *)
  type t = private int

  (** Zero-alloc fast check returning [Null] when bounds are violated. *)
  val make_or_null : z:int -> a:int -> isomer:int -> t or_null
  [@@zero_alloc strict]

  (** Validates [z in 0..118], [a in 0..300], [isomer in 0..9] and packs into canonical
      ZAI. *)
  val make : z:int -> a:int -> isomer:int -> (t, Atome_error.Nuclide_id.t) result

  (** Validates and wraps a lumped fission product ZAI ([9900000..9909999]). *)
  val make_lfp : int -> (t, Atome_error.Nuclide_id.t) result

  (** Decodes [(z, a, isomer)], or [None] for lumped fission products. *)
  val z_a_m : t -> (int * int * int) option

  (** [true] iff [t] is a lumped fission product ZAI. *)
  val is_lfp : t -> bool
  [@@zero_alloc]

  external to_int : t -> int = "%identity"

  (** HDF5 group name: ["{Z}_{A}_{M}"] or ["lfp/{zai}"]. *)
  val to_hdf5_group : t -> string
end
