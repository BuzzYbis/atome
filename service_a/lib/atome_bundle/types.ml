(* SPDX-License-Identifier: MIT *)

(** Bundle data model written to [bundle.h5] and [manifest.json]. Group indices run [0]
    (highest energy) to [G - 1] (lowest). Multidimensional tensors are row-major flat
    arrays. *)

open Atome_units

(* - types section - *)

(** Compressed Sparse Row [G x G] scattering or fission matrix ([row = dst, col = src]). *)
type csr_matrix =
  { n_rows : int
  ; n_cols : int
  ; indptr : int array
  ; indices : int array
  ; values : float array
  }

(** Radioactive decay channels of one nuclide. *)
type decay_branching =
  { mode_id : int array
  (** 0:beta-, 1:EC/beta+, 2:alpha, 3:IT, 4:beta-xn, 5:SF, 6:n, 7:p *)
  ; target_zais : int array
  ; branching_ratios : float array (** sum to 1.0 when [decay_lambda_s_inv > 0] *)
  }

(** Neutron-induced transmutation channels and group-dependent branching ratios. *)
type transmutation_branching =
  { rx_id : int array (** 0:(n,g), 1:(n,2n), 2:(n,p), 3:(n,alpha), 4:(n,n') *)
  ; target_zais : int array
  ; isomeric_ratios : float array (** flat [K_t * G] *)
  }

(** Incident-energy-dependent and spontaneous fission product yields. *)
type fission_yields =
  { incident_energies_ev : float array (** ascending [N_E] *)
  ; product_zais : int array (** sorted [K_y] *)
  ; indep_yields : float array (** flat [N_E * K_y] *)
  ; cum_yields : float array (** flat [N_E * K_y] *)
  ; sf_product_zais : int array (** [K_sf] *)
  ; sf_yields : float array (** [K_sf] *)
  }

(** Multigroup relative covariance of one nuclide (bundle schema 2.0.0,
    [/uq/covariances/{Z}_{A}_{M}]), assembled from NJOY ERRORR tapes and PSD-clipped.
    Declared before [nuclide_data] so that an unannotated [x.zai] keeps meaning a
    [nuclide_data] field. *)
type nuclide_covariance =
  { zai : Nuclide_id.t
  ; reactions : int array
  (** ENDF MT codes in matrix order; 1018 = prompt fission spectrum (MF35/MT18) *)
  ; n_groups : int (** G, the bundle's group count *)
  ; rel_cov : float array
  (** [N * N] row-major, N = R * G, index [r * G + g] (g = 0 highest energy), after the
      PSD clip *)
  ; factor : float array (** [N * N] row-major lower-triangular L, L L^T = rel_cov *)
  ; clip_frobenius_rel : float (** ||C - C_clip||_F / ||C||_F, 0 when nothing clipped *)
  }

(** Per-nuclide multigroup nuclear data, decay, transmutation, and fission yields. *)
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
  ; chi_matrix : csr_matrix option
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
  ; region_nuclides : (string * nuclide_data array) array
  ; covariances : nuclide_covariance array
  (** optional multigroup covariances, ascending ZAI (Schema v2.0) *)
  }
