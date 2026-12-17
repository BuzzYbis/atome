(** Superhomogenisation (SPH) equivalence factors and Tier-1 pin power reconstruction from
    OpenMC v18.2 HDF5 statepoints and JSON tables. *)

(** {1 Types & JSON I/O} *)

(** [(region_id, mu_g[G])] pairs. *)
type sph_table = (string * float array) array

type score_selector =
  | Score_index of int
  | Score_name of string

(** Loads [(region_id, values)] from JSON object [{"regions": { ... }}]. *)
val load_sph_json : string -> (sph_table, Atome_error.Sph.t) result

(** Writes [sph_table] to JSON at [~path]. *)
val write_sph_json : path:string -> sph_table -> (unit, Atome_error.Sph.t) result

(** {1 OpenMC Tallies & Selengut SPH Solvers} *)

(** Reads mean tally scores from an OpenMC v18.2 statepoint ([sum / n_realizations]),
    reversing ascending energy-filter bins to Atome descending order and normalizing
    2-filter axes to [[spatial, energy]]. *)
val read_openmc_tally_mean
  :  h5_path:string
  -> tally_id:int
  -> score:score_selector
  -> unit
  -> (float array, Atome_error.Sph.t) result

(** Selengut flux-volume-normalized SPH factors [mu_{m,g}] preserving volume-integrated
    flux across regions. Flat flux arrays are indexed [m * n_groups + g]. *)
val compute_sph_from_flux_ratios
  :  ref_flux:float array
  -> hom_flux:float array
  -> region_vols:float array
  -> n_groups:int
  -> (float array, Atome_error.Sph.t) result

(** Volume-weighted reaction-rate SPH factors [mu_vw_{m,g}] for homogenized Bondarenko
    cross sections; falls back to [1.0] in negligible/vanishing rate bins. *)
val compute_sph_from_rate_ratios
  :  ref_rate:float array
  -> hom_rate:float array
  -> ref_flux:float array
  -> hom_flux:float array
  -> n_groups:int
  -> (float array, Atome_error.Sph.t) result

(** Fixed-point SPH iteration from [mu^(0) = 1.0] until relative change [< tol]. *)
val solve_sph_fixed_point
  :  ?log:Atome_log.t
  -> ref_flux:float array
  -> region_vols:float array
  -> n_groups:int
  -> ?max_iter:int
  -> ?tol:float
  -> ?relax:float
  -> eval_hom_flux:(float array -> (float array, Atome_error.Sph.t) result)
  -> unit
  -> (float array, Atome_error.Sph.t) result

(** Computes [sph_table] from OpenMC reference and homogenized statepoints (or
    [hom_flux]). *)
val sph_from_openmc_statepoint
  :  ref_h5_path:string
  -> tally_id:int
  -> ?score:score_selector
  -> ?hom_h5_path:string
  -> ?hom_flux:float array
  -> region_ids:string array
  -> region_vols:float array
  -> n_groups:int
  -> unit
  -> (sph_table, Atome_error.Sph.t) result

(** Divides every region's [mu[g]] by [norm_region]'s [mu[g]] and omits [norm_region] so
    driver fuel remains unscaled ([mu = 1.0]). *)
val normalize_sph_to_region
  :  norm_region:string
  -> sph_table
  -> (sph_table, Atome_error.Sph.t) result

(** Volume-weighted SPH factors from OpenMC statepoints with optional driver
    normalization. *)
val sph_vw_from_openmc_statepoint
  :  ref_h5_path:string
  -> tally_id:int
  -> ?rate_score:score_selector
  -> ?norm_region:string
  -> hom_h5_path:string
  -> region_ids:string array
  -> n_groups:int
  -> unit
  -> (sph_table, Atome_error.Sph.t) result

(** {1 Schema v1.5 Pin Power Reconstruction} *)

(** [(region_id, pin_form_factors[N_pin])] pairs (Schema v1.5). *)
type pin_recon_table = (string * float array) array

val load_pin_recon_json : string -> (pin_recon_table, Atome_error.Sph.t) result

val write_pin_recon_json
  :  path:string
  -> pin_recon_table
  -> (unit, Atome_error.Sph.t) result

(** Extracts unit-mean normalized per-pin form factors from an OpenMC [<distribcell>]
    tally, summing across energy groups if present. *)
val extract_pin_form_factors_from_openmc
  :  h5_path:string
  -> tally_id:int
  -> ?score:score_selector
  -> n_pins:int
  -> unit
  -> (float array, Atome_error.Sph.t) result
