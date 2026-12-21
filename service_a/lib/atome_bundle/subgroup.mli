@@ (* SPDX-License-Identifier: MIT *) portable

(** Fritsch-Carlson PCHIP interpolation in [ln(sigma0)] and Ribon-Maillard / Stieltjes
    probability-table subgroup mutual resonance shielding. *)

(* - types section - *)

(** Self-shielded reaction slot used by mutual-shielding callbacks. *)
type rx_kind =
  | Total
  | Capture
  | Fission
  | Elastic
  | P1_transport

(** One probability-table band: weight [prob > 0] and total cross section [sig_t > 0] [b]. *)
type band =
  { prob : float
  ; sig_t : float
  }

(** Effective mixture-shielded Bondarenko factors returned for one nuclide at one group. *)
type eff_factors =
  { ft : float
  ; fc : float
  ; ff : float
  ; fel : float
  ; fp1 : float
  }

(** Fit quality summary for one nuclide's probability table at one group. *)
type fit_stats =
  { used_bands : int
  ; fell_back : bool
  ; max_abs_err : float
  }

(* - functions section - *)

(** Monotone cubic Hermite slopes (Fritsch-Carlson) for strictly ascending [xs] and
    matching values [ys]. Endpoint slopes use one-sided differences clamped for
    monotonicity; local extrema get zero slope. *)
val pchip_slopes : xs:float array -> ys:float array -> float array

(** Zero-allocation variant writing Fritsch-Carlson slopes into preallocated [slopes]. *)
val pchip_slopes_into : xs:float array -> ys:float array -> slopes:float array -> unit
[@@zero_alloc]

(** Zero-allocation clamped Hermite bracket and basis weights
    [#(lo, hi, h00, h10_h, h01, h11_h)] for [x] on strictly ascending [xs], allowing
    callers to reuse one binary search across all 5 self-shielded reactions. *)
val pchip_bracket
  :  xs:float array
  -> float#
  -> #(int * int * float# * float# * float# * float#)
[@@zero_alloc]

(** Zero-allocation PCHIP evaluation from a precomputed [pchip_bracket]. *)
val eval_pchip_bracket_u
  :  ys:float array
  -> slopes:float array
  -> lo:int
  -> hi:int
  -> h00:float#
  -> h10_h:float#
  -> h01:float#
  -> h11_h:float#
  -> float#
[@@zero_alloc]

(** Zero-allocation unboxed PCHIP evaluation at [x] (clamped to [[xs.(0), xs.(n-1)]]). *)
val eval_pchip_u
  :  xs:float array
  -> ys:float array
  -> slopes:float array
  -> float#
  -> float#
[@@zero_alloc]

(** Evaluates the Fritsch-Carlson PCHIP curve at [x] (clamped to [[xs.(0), xs.(n-1)]]). *)
val eval_pchip : xs:float array -> ys:float array -> slopes:float array -> float -> float

(** Zero-allocation unboxed [eval_table_ft]. *)
val eval_table_ft_u : sig_t_inf:float# -> band array -> float# -> float#
[@@zero_alloc]

(** Evaluates the total Bondarenko factor [f_t(s0)] implied by probability table [bands]
    for infinite-dilute total cross section [sig_t_inf]. *)
val eval_table_ft : sig_t_inf:float -> band array -> float -> float

(** Fits a 2- or 3-band Ribon-Maillard / Stieltjes probability table to one nuclide's
    total Bondarenko factor curve [(s0_grid, ft_vals)] at one energy group. Finite knots
    satisfy [s0 < 1e8]. Non-resonant groups return a 1-band table. Non-physical 3-band
    fits fall back cleanly to 2-band, and non-physical 2-band fits fall back to an exact
    2-knot solve or 1-band. *)
val fit_probability_table
  :  n_bands:int
  -> sig_t_inf:float
  -> s0_grid:float array
  -> ft_vals:float array
  -> band array * fit_stats

(** Batched 5-reaction variant of [eval_mutual_shielding] returning all 5 factors
    [#(ft, fc, ff, fel, fp1)] per state so callers compute [ln(s0)] and the grid bracket
    once per state instead of 5 times. *)
val eval_mutual_shielding_5
  :  ?max_res:int
  -> densities:float array
  -> sig_t_inf:float array
  -> ft_bond:float array
  -> tables:band array array
  -> eval_f5:(int -> float -> #(float# * float# * float# * float# * float#))
  -> unit
  -> eff_factors array

(** Evaluates uncorrelated multi-nuclide mutual resonance shielding at one fine group.
    Selects up to [max_res] (default 4) resonant nuclides ranked by [N_k^2 * Var(sig_t)]
    and enumerates the Cartesian product of their probability-table states for every
    active nuclide [k], weighting each state by the flux depression
    [1 / (f_t(s0_s) * sig_t_inf_k + s0_s)]. *)
val eval_mutual_shielding
  :  ?max_res:int
  -> densities:float array
  -> sig_t_inf:float array
  -> ft_bond:float array
  -> tables:band array array
  -> eval_f:(int -> rx_kind -> float -> float)
  -> unit
  -> eff_factors array
