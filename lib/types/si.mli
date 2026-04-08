(* si.mli *)

(** This module implement the relevant subset of SI for our nuclear simulation. The full
    definition of SI can be found at: https://doi.org/10.6028/NIST.SP.330-2019.

    We use the SI special publication for simplicity since its regroup everything in one
    pulbication. See also: https://www.bipm.org/en/. *)

(* SI base units see NIST.SP.330-2019 p.06. *)

(** s *)
type second

(** m *)
type meter

(** kg *)
type kilogram

(** K *)
type kelvin

(** mol *)
type mole

(* SI derived types see NIST.SP.330-2019 p.15. *)

(** Pa = kg·m⁻¹·s⁻² *)
type pascal

(** J = kg·m²·s⁻² *)
type joule

(** W = kg·m²·s⁻³ = J·s⁻¹ *)
type watt

(** (becquerel) bq = s⁻¹ *)
type bq

(** Gy = m²·s⁻² = J·kg⁻¹ (equal to a 100 Rad) *)
type gray

(** Sv = m²·s⁻² = J·kg⁻¹ = Gy·Wᵣ (where Wᵣ is a constant Weighting Factor) (equal to a 100
    Rem) *)
type sievert

(** Core measure type for our SI phantom, using unboxed [float#]. *)
type 'a measure = float#

(* Constructors for SI base unit. *)

(** Time measurment constructor, return a [measure] of [second]. *)
val time : t:float# -> second measure

(** Lenght measurment constructor, return a [measure] of [meter]. *)
val lenght : l:float# -> meter measure

(** Mass measurment constructor, return a [measure] of [kilogram]. *)
val mass : m:float# -> kilogram measure

(** Temperature measurment constructor, return a [measure] of [kelvin]. *)
val temp : t:float# -> kelvin measure

(** Amount of substance measurment constructor, return a [measure] of [mole]. *)
val subs : n:float# -> mole measure

(* Constructors for SI derived types. *)

(** Pressure measurment constructor, return a [measure] of [pascal]. *)
val pressure : p:float# -> pascal measure

(** Energy measurment constructor, return a [measure] of [joule]. *)
val energy : e:float# -> joule measure

(** Power measurment constructor, return a [measure] of [watt]. *)
val power : w:float# -> watt measure

(** Activity referred to a radionuclide measurment constructor, return a [measure] of [bq]
    (becquerel). *)
val activity : bq:float# -> bq measure

(** Absorbed dose measurment constructor, return a [measure] of [gray]. *)
val dose : gy:float# -> gray measure

(** Dose equivalent measurment constructor, return a [measure] of [sievert]. *)
val eq_dose : gy:gray measure -> wr:float# -> sievert measure

(* Arithmetics *)

(** Add two [measure] together. *)
val add : 'a measure -> 'a measure -> 'a measure

(** Substract a [measure] from another one. *)
val sub : 'a measure -> 'a measure -> 'a measure

(** Multiply a [measure] by a scalar value. *)
val mut_scalar : 'a measure -> float# -> 'a measure

(* Constants see NIST.SP.330-2019 p.04 *)

(** Speed of light in the vaccum (299 792 458 m·s⁻¹) *)
val c : unit -> float#

(** Planck constant (6.626 070 15e-34 J·s) *)
val h : unit -> float#

(** Boltzmann constant (1.380 649e-23 J·K⁻¹) *)
val k : unit -> float#

(** Avogadro constant (6.022 140 76e23 mol⁻¹) *)
val na : unit -> float#
