(** NJOY2016 and OpenMC input-deck generators (headless CLI workflows, zero Python). *)

(** {1 NJOY2016 Deck Emitters} *)

(** Emits an NJOY2016 [moder/reconr/broadr/unresr/groupr/stop] deck on custom
    [energy_bounds_ev] ([ign=1], [iwt=4]). *)
val emit_njoy2016_deck
  :  za:int
  -> mat:int
  -> library_name:string
  -> temp_grid_k:float array
  -> sigma0_grid_b:float array
  -> energy_bounds_ev:float array
  -> string

(** Emits an NJOY2016 deck using built-in ECCO 1968-group structure ([ign=20]). *)
val emit_njoy2016_ecco1968_deck
  :  za:int
  -> mat:int
  -> library_name:string
  -> temp_grid_k:float array
  -> sigma0_grid_b:float array
  -> string

(** Emits an NJOY2016 GROUPR + ERRORR covariance deck for [mfcovs] (subset of
    [33; 31; 35]). *)
val emit_njoy2016_errorr_deck
  :  za:int
  -> mat:int
  -> library_name:string
  -> temp_grid_k:float array
  -> sigma0_grid_b:float array
  -> energy_bounds_ev:float array
  -> mfcovs:int list
  -> (string, Atome_error.External_decks.t) result

(** {1 OpenMC XML Deck Emitters} *)

(** Emits OpenMC XML files for a Superphenix MOX + B4C CSD supercell in [out_dir]. *)
val emit_openmc_supercell_xml
  :  out_dir:string
  -> energy_bounds_ev:float array
  -> (unit, Atome_error.External_decks.t) result

(** Formats [<hex_lattice>] universe IDs in OpenMC [orientation="y"] scanline order. *)
val hex_lattice_universes
  :  n_rings:int
  -> univ_id:int
  -> ?corner_na_uid:int option
  -> unit
  -> string

(** Emits Tier-1 OpenMC validation decks (pin lattices, transversal column, color-set). *)
val emit_openmc_tier1_decks
  :  out_dir:string
  -> energy_bounds_ev:float array
  -> (unit, Atome_error.External_decks.t) result
