(* SPDX-License-Identifier: MIT *)

(** Internal immutable [iarray] bundle and region-solution snapshots for mode-checked
    parallel [Collapse] workers via [Par.map]. *)

open Atome_units
open Types
open Collapse_shielding

(* - types and snapshot functions section - *)

(* Immutable bundle snapshot using [iarray]s so independent state branches and per-region
   collapses can be fanned out across OxCaml domains via [Par.map] with static mode safety
   and zero unsafe casts, while keeping results bit-exact deterministic. *)
type frozen_csr =
  { f_n_rows : int
  ; f_n_cols : int
  ; f_indptr : int iarray
  ; f_indices : int iarray
  ; f_values : float iarray
  }

type frozen_nuclide =
  { fn_zai : Nuclide_id.t
  ; fn_atomic_mass_amu : float
  ; fn_decay_lambda_s_inv : Units.s_inv Units.qty
  ; fn_lambda_sf_s_inv : Units.s_inv Units.qty
  ; fn_kappa_prompt_ev : Units.ev Units.qty
  ; fn_kappa_decay_ev : Units.ev Units.qty
  ; fn_kappa_capture_ev : Units.ev Units.qty
  ; fn_sigma_inf : float iarray
  ; fn_f_factors : float iarray
  ; fn_scatter_l : frozen_csr iarray
  ; fn_chi_prompt : float iarray
  ; fn_chi_matrix : frozen_csr option
  ; fn_chi_delayed : float iarray
  ; fn_nu_prompt : float iarray
  ; fn_nu_delayed : float iarray
  ; fn_decay_mode_id : int iarray
  ; fn_decay_target_zais : int iarray
  ; fn_decay_br : float iarray
  ; fn_trans_rx_id : int iarray
  ; fn_trans_target_zais : int iarray
  ; fn_trans_iso : float iarray
  ; fn_fy_e : float iarray
  ; fn_fy_pz : int iarray
  ; fn_fy_indep : float iarray
  ; fn_fy_cum : float iarray
  ; fn_fy_sf_pz : int iarray
  ; fn_fy_sf_y : float iarray
  }

type frozen_bundle =
  { fb_library_id : string
  ; fb_sha256_provenance : string
  ; fb_njoy_version : string
  ; fb_openmc_version : string
  ; fb_hdf5_version : string
  ; fb_energy_bounds_ev : Units.ev Units.qty iarray
  ; fb_delayed_lambda_s_inv : Units.s_inv Units.qty iarray
  ; fb_legendre_order_max : int
  ; fb_allow_upscatter : bool
  ; fb_temperature_grid_k : Units.kelvin Units.qty iarray
  ; fb_sigma0_grid_b : Units.barn Units.qty iarray
  ; fb_region_ids : string iarray
  ; fb_rx_names : string iarray
  ; fb_rx_ss_names : string iarray
  ; fb_inv_velocity : float iarray
  ; fb_bell_factor : float
  ; fb_mean_chord_cm : float iarray
  ; fb_dancoff : float iarray
  ; fb_sigma_e : float iarray
  ; fb_alpha_h : float iarray
  ; fb_lambda_h : float iarray
  ; fb_sph_factors : (string * float iarray) iarray
  ; fb_pin_form_factors : (string * float iarray) iarray
  ; fb_nuclides : frozen_nuclide iarray
  }

let freeze_csr (m : csr_matrix) : frozen_csr =
  { f_n_rows = m.n_rows
  ; f_n_cols = m.n_cols
  ; f_indptr = Iarray.of_array m.indptr
  ; f_indices = Iarray.of_array m.indices
  ; f_values = Iarray.of_array m.values
  }
;;

let thaw_csr (m : frozen_csr) : csr_matrix =
  { n_rows = m.f_n_rows
  ; n_cols = m.f_n_cols
  ; indptr = Iarray.to_array m.f_indptr
  ; indices = Iarray.to_array m.f_indices
  ; values = Iarray.to_array m.f_values
  }
;;

let freeze_nuclide (n : nuclide_data) : frozen_nuclide =
  { fn_zai = n.zai
  ; fn_atomic_mass_amu = n.atomic_mass_amu
  ; fn_decay_lambda_s_inv = n.decay_lambda_s_inv
  ; fn_lambda_sf_s_inv = n.lambda_sf_s_inv
  ; fn_kappa_prompt_ev = n.kappa_prompt_ev
  ; fn_kappa_decay_ev = n.kappa_decay_ev
  ; fn_kappa_capture_ev = n.kappa_capture_ev
  ; fn_sigma_inf = Iarray.of_array n.sigma_inf
  ; fn_f_factors = Iarray.of_array n.f_factors
  ; fn_scatter_l = Iarray.of_array (Array.map freeze_csr n.scatter_l)
  ; fn_chi_prompt = Iarray.of_array n.chi_prompt
  ; fn_chi_matrix = Option.map freeze_csr n.chi_matrix
  ; fn_chi_delayed = Iarray.of_array n.chi_delayed
  ; fn_nu_prompt = Iarray.of_array n.nu_prompt
  ; fn_nu_delayed = Iarray.of_array n.nu_delayed
  ; fn_decay_mode_id = Iarray.of_array n.decay_branching.mode_id
  ; fn_decay_target_zais = Iarray.of_array n.decay_branching.target_zais
  ; fn_decay_br = Iarray.of_array n.decay_branching.branching_ratios
  ; fn_trans_rx_id = Iarray.of_array n.transmutation_branching.rx_id
  ; fn_trans_target_zais = Iarray.of_array n.transmutation_branching.target_zais
  ; fn_trans_iso = Iarray.of_array n.transmutation_branching.isomeric_ratios
  ; fn_fy_e = Iarray.of_array n.fission_yields.incident_energies_ev
  ; fn_fy_pz = Iarray.of_array n.fission_yields.product_zais
  ; fn_fy_indep = Iarray.of_array n.fission_yields.indep_yields
  ; fn_fy_cum = Iarray.of_array n.fission_yields.cum_yields
  ; fn_fy_sf_pz = Iarray.of_array n.fission_yields.sf_product_zais
  ; fn_fy_sf_y = Iarray.of_array n.fission_yields.sf_yields
  }
;;

let thaw_nuclide (n : frozen_nuclide) : nuclide_data =
  { zai = n.fn_zai
  ; atomic_mass_amu = n.fn_atomic_mass_amu
  ; decay_lambda_s_inv = n.fn_decay_lambda_s_inv
  ; lambda_sf_s_inv = n.fn_lambda_sf_s_inv
  ; kappa_prompt_ev = n.fn_kappa_prompt_ev
  ; kappa_decay_ev = n.fn_kappa_decay_ev
  ; kappa_capture_ev = n.fn_kappa_capture_ev
  ; sigma_inf = Iarray.to_array n.fn_sigma_inf
  ; f_factors = Iarray.to_array n.fn_f_factors
  ; scatter_l = Array.map thaw_csr (Iarray.to_array n.fn_scatter_l)
  ; chi_prompt = Iarray.to_array n.fn_chi_prompt
  ; chi_matrix = Option.map thaw_csr n.fn_chi_matrix
  ; chi_delayed = Iarray.to_array n.fn_chi_delayed
  ; nu_prompt = Iarray.to_array n.fn_nu_prompt
  ; nu_delayed = Iarray.to_array n.fn_nu_delayed
  ; decay_branching =
      { mode_id = Iarray.to_array n.fn_decay_mode_id
      ; target_zais = Iarray.to_array n.fn_decay_target_zais
      ; branching_ratios = Iarray.to_array n.fn_decay_br
      }
  ; transmutation_branching =
      { rx_id = Iarray.to_array n.fn_trans_rx_id
      ; target_zais = Iarray.to_array n.fn_trans_target_zais
      ; isomeric_ratios = Iarray.to_array n.fn_trans_iso
      }
  ; fission_yields =
      { incident_energies_ev = Iarray.to_array n.fn_fy_e
      ; product_zais = Iarray.to_array n.fn_fy_pz
      ; indep_yields = Iarray.to_array n.fn_fy_indep
      ; cum_yields = Iarray.to_array n.fn_fy_cum
      ; sf_product_zais = Iarray.to_array n.fn_fy_sf_pz
      ; sf_yields = Iarray.to_array n.fn_fy_sf_y
      }
  }
;;

let freeze_bundle (b : bundle) : frozen_bundle =
  { fb_library_id = b.meta.library_id
  ; fb_sha256_provenance = b.meta.sha256_provenance
  ; fb_njoy_version = b.meta.njoy_version
  ; fb_openmc_version = b.meta.openmc_version
  ; fb_hdf5_version = b.meta.hdf5_version
  ; fb_energy_bounds_ev = Iarray.of_array b.meta.energy_bounds_ev
  ; fb_delayed_lambda_s_inv = Iarray.of_array b.meta.delayed_lambda_s_inv
  ; fb_legendre_order_max = b.meta.legendre_order_max
  ; fb_allow_upscatter = b.meta.allow_upscatter
  ; fb_temperature_grid_k = Iarray.of_array b.meta.temperature_grid_k
  ; fb_sigma0_grid_b = Iarray.of_array b.meta.sigma0_grid_b
  ; fb_region_ids = Iarray.of_array b.meta.region_ids
  ; fb_rx_names = Iarray.of_array b.meta.rx_names
  ; fb_rx_ss_names = Iarray.of_array b.meta.rx_ss_names
  ; fb_inv_velocity = Iarray.of_array b.inv_velocity_s_per_cm
  ; fb_bell_factor = b.escape_xs.bell_factor
  ; fb_mean_chord_cm = Iarray.of_array b.escape_xs.mean_chord_cm
  ; fb_dancoff = Iarray.of_array b.escape_xs.dancoff
  ; fb_sigma_e = Iarray.of_array b.escape_xs.sigma_e_cm_inv
  ; fb_alpha_h = Iarray.of_array b.decay_heat.alpha_h
  ; fb_lambda_h = Iarray.of_array b.decay_heat.lambda_h_s_inv
  ; fb_sph_factors =
      Iarray.of_array (Array.map (fun (r, a) -> r, Iarray.of_array a) b.sph_factors)
  ; fb_pin_form_factors =
      Iarray.of_array (Array.map (fun (r, a) -> r, Iarray.of_array a) b.pin_form_factors)
  ; fb_nuclides = Iarray.of_array (Array.map freeze_nuclide b.nuclides)
  }
;;

let thaw_bundle (fb : frozen_bundle) : bundle =
  { meta =
      { library_id = fb.fb_library_id
      ; sha256_provenance = fb.fb_sha256_provenance
      ; njoy_version = fb.fb_njoy_version
      ; openmc_version = fb.fb_openmc_version
      ; hdf5_version = fb.fb_hdf5_version
      ; energy_bounds_ev = Iarray.to_array fb.fb_energy_bounds_ev
      ; delayed_lambda_s_inv = Iarray.to_array fb.fb_delayed_lambda_s_inv
      ; legendre_order_max = fb.fb_legendre_order_max
      ; allow_upscatter = fb.fb_allow_upscatter
      ; temperature_grid_k = Iarray.to_array fb.fb_temperature_grid_k
      ; sigma0_grid_b = Iarray.to_array fb.fb_sigma0_grid_b
      ; region_ids = Iarray.to_array fb.fb_region_ids
      ; rx_names = Iarray.to_array fb.fb_rx_names
      ; rx_ss_names = Iarray.to_array fb.fb_rx_ss_names
      }
  ; inv_velocity_s_per_cm = Iarray.to_array fb.fb_inv_velocity
  ; escape_xs =
      { bell_factor = fb.fb_bell_factor
      ; mean_chord_cm = Iarray.to_array fb.fb_mean_chord_cm
      ; dancoff = Iarray.to_array fb.fb_dancoff
      ; sigma_e_cm_inv = Iarray.to_array fb.fb_sigma_e
      }
  ; decay_heat =
      { alpha_h = Iarray.to_array fb.fb_alpha_h
      ; lambda_h_s_inv = Iarray.to_array fb.fb_lambda_h
      }
  ; sph_factors =
      Array.map (fun (r, a) -> r, Iarray.to_array a) (Iarray.to_array fb.fb_sph_factors)
  ; pin_form_factors =
      Array.map
        (fun (r, a) -> r, Iarray.to_array a)
        (Iarray.to_array fb.fb_pin_form_factors)
  ; nuclides = Array.map thaw_nuclide (Iarray.to_array fb.fb_nuclides)
  ; region_nuclides = [||]
  ; covariances = [||]
  }
;;

type frozen_region_sol =
  { fr_reg_id : string
  ; fr_temp_k : float
  ; fr_phi : float iarray
  ; fr_cur : float iarray
  ; fr_active_idx : int iarray
  ; fr_active_dens : float iarray
  ; fr_s0_by_k : float iarray
  ; fr_ft : float iarray
  ; fr_fc : float iarray
  ; fr_fel : float iarray
  ; fr_ff : float iarray
  ; fr_fp1 : float iarray
  ; fr_mac_t : float iarray
  ; fr_mac_tr : float iarray
  ; fr_mac_nuf : float iarray
  ; fr_mac_s0_diag : float iarray
  ; fr_mac_chi : float iarray
  ; fr_has_fiss : bool
  ; fr_ss_unconv : int
  ; fr_ss_worst : float
  }

let freeze_region_sol (rs : region_spectrum_data) : frozen_region_sol =
  let m = rs.macro in
  { fr_reg_id = rs.reg_id
  ; fr_temp_k = rs.temp_k
  ; fr_phi = Iarray.of_array rs.phi
  ; fr_cur = Iarray.of_array rs.cur
  ; fr_active_idx = Iarray.of_array m.active_idx
  ; fr_active_dens = Iarray.of_array (Array.map snd m.active)
  ; fr_s0_by_k = Iarray.of_array m.s0_by_k
  ; fr_ft = Iarray.of_array m.ft_table
  ; fr_fc = Iarray.of_array m.fc_table
  ; fr_fel = Iarray.of_array m.fel_table
  ; fr_ff = Iarray.of_array m.ff_table
  ; fr_fp1 = Iarray.of_array m.fp1_table
  ; fr_mac_t = Iarray.of_array m.mac_t
  ; fr_mac_tr = Iarray.of_array m.mac_tr
  ; fr_mac_nuf = Iarray.of_array m.mac_nuf
  ; fr_mac_s0_diag = Iarray.of_array m.mac_s0_diag
  ; fr_mac_chi = Iarray.of_array m.mac_chi
  ; fr_has_fiss = m.has_fiss
  ; fr_ss_unconv = m.ss_unconverged_groups
  ; fr_ss_worst = m.ss_worst_rel_change
  }
;;

let thaw_region_sol (nuclides : nuclide_data array) (fr : frozen_region_sol)
  : region_spectrum_data
  =
  let active_idx = Iarray.to_array fr.fr_active_idx in
  let active_dens = Iarray.to_array fr.fr_active_dens in
  let active = Array.mapi (fun k i -> nuclides.(i), active_dens.(k)) active_idx in
  { reg_id = fr.fr_reg_id
  ; temp_k = fr.fr_temp_k
  ; phi = Iarray.to_array fr.fr_phi
  ; cur = Iarray.to_array fr.fr_cur
  ; macro =
      { active
      ; active_idx
      ; s0_by_k = Iarray.to_array fr.fr_s0_by_k
      ; ft_table = Iarray.to_array fr.fr_ft
      ; fc_table = Iarray.to_array fr.fr_fc
      ; fel_table = Iarray.to_array fr.fr_fel
      ; ff_table = Iarray.to_array fr.fr_ff
      ; fp1_table = Iarray.to_array fr.fr_fp1
      ; mac_t = Iarray.to_array fr.fr_mac_t
      ; mac_tr = Iarray.to_array fr.fr_mac_tr
      ; mac_nuf = Iarray.to_array fr.fr_mac_nuf
      ; mac_s0_diag = Iarray.to_array fr.fr_mac_s0_diag
      ; mac_chi = Iarray.to_array fr.fr_mac_chi
      ; has_fiss = fr.fr_has_fiss
      ; ss_unconverged_groups = fr.fr_ss_unconv
      ; ss_worst_rel_change = fr.fr_ss_worst
      }
  }
;;
