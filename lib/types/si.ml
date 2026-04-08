(* si.ml *)

open Float_u

type second
type meter
type kilogram
type kelvin
type mole
type pascal
type joule
type watt
type bq
type gray
type sievert
type 'a measure = float#

let time ~(t : float#) : second measure = t [@@inline always]
let lenght ~(l : float#) : meter measure = l [@@inline always]
let mass ~(m : float#) : kilogram measure = m [@@inline always]
let temp ~(t : float#) : kelvin measure = t [@@inline always]
let subs ~(n : float#) : mole measure = n [@@inline always]
let pressure ~(p : float#) : pascal measure = p [@@inline always]
let energy ~(e : float#) : joule measure = e [@@inline always]
let power ~(w : float#) : watt measure = w [@@inline always]
let activity ~(bq : float#) : bq measure = bq [@@inline always]
let dose ~(gy : float#) : gray measure = gy [@@inline always]

let eq_dose ~(gy : gray measure) ~(wr : float#) : sievert measure = gy * wr
[@@inline always]
;;

let add a b = a + b [@@inline always]
let sub a b = a - b [@@inline always]
let mut_scalar a scalar = a * scalar [@@inline always]
let c () = #299_792_458. [@@inline always]
let h () = #6.626_070_15e-34 [@@inline always]
let k () = #1.380_649e-23 [@@inline always]
let na () = #6.022_140_76e23 [@@inline always]
