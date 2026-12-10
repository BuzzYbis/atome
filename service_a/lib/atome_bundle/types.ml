open Atome_units

type csr_matrix =
  { n_rows : int
  ; n_cols : int
  ; indptr : int array
  ; indices : int array
  ; values : float array
  }

type decay_branching =
  { mode_id : int array
  ; target_zais : int array
  ; branching_ratios : float array
  }

type transmutation_branching =
  { rx_id : int array
  ; target_zais : int array
  ; isomeric_ratios : float array
  }

type fission_yields =
  { incident_energies_ev : float array
  ; product_zais : int array
  ; indep_yields : float array
  ; cum_yields : float array
  ; sf_product_zais : int array
  ; sf_yields : float array
  }

type nuclide_data =
  { zai : Nuclide_id.t
  ; atomic_mass_amu : float
  ; decay_lambda_s_inv : Units.s_inv Units.qty
  ; lambda_sf_s_inv : Units.s_inv Units.qty
  ; kappa_prompt_ev : Units.ev Units.qty
  ; kappa_decay_ev : Units.ev Units.qty
  ; kappa_capture_ev : Units.ev Units.qty
  ; sigma_inf : float array (** [N_rx * G] *)
  ; f_factors : float array (** [N_rx_ss * N_T * N_s0 * G] *)
  ; scatter_l : csr_matrix array (** len = legendre_order_max + 1; row = dst, col = src *)
  ; chi_prompt : float array
  ; chi_delayed : float array (** [I * G] *)
  ; nu_prompt : float array
  ; nu_delayed : float array (** [I * G] *)
  ; decay_branching : decay_branching
  ; transmutation_branching : transmutation_branching
  ; fission_yields : fission_yields
  }

type escape_xs_metadata =
  { bell_factor : float
  ; mean_chord_cm : float array
  ; dancoff : float array (** [N_reg * G] *)
  ; sigma_e_cm_inv : float array (** [N_reg * G] *)
  }

type decay_heat_metadata =
  { alpha_h : float array
  ; lambda_h_s_inv : float array
  }

type bundle_metadata =
  { library_id : string
  ; sha256_provenance : string
  ; njoy_version : string
  ; openmc_version : string
  ; hdf5_version : string
  ; energy_bounds_ev : Units.ev Units.qty array
  ; delayed_lambda_s_inv : Units.s_inv Units.qty array
  ; legendre_order_max : int
  ; allow_upscatter : bool
  ; temperature_grid_k : Units.kelvin Units.qty array
  ; sigma0_grid_b : Units.barn Units.qty array
  ; region_ids : string array
  ; rx_names : string array
  ; rx_ss_names : string array
  }

type bundle =
  { meta : bundle_metadata
  ; inv_velocity_s_per_cm : float array (** [N_reg * G] *)
  ; escape_xs : escape_xs_metadata
  ; decay_heat : decay_heat_metadata
  ; sph_factors : (string * float array) array (** optional (region_id, mu_g[G]) *)
  ; pin_form_factors : (string * float array) array
  (** optional (region_id, f_pin[N_pin]), mean = 1.0 (Schema v1.5) *)
  ; nuclides : nuclide_data array
  }
