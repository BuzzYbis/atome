type barn
type 'u qty = private float

val barn : float -> barn qty
val to_float : 'u qty -> float
val add : 'u qty -> 'u qty -> 'u qty
