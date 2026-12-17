open Atome_units
open Types

(* - Default Grids & Reference Constants ------------------------------------ *)

(** Canonical synthetic reaction rows aligned with [Gendf.rx_names]. *)
let default_rx_names =
  [| "total"
   ; "absorption"
   ; "capture"
   ; "fission"
   ; "n2n"
   ; "np"
   ; "nalpha"
   ; "nu_fission"
   ; "dest"
  |]
;;

(** Canonical 5 self-shielded reactions along axis 0 of [f_factors]. *)
let default_rx_ss_names = [| "total"; "capture"; "fission"; "elastic"; "p1_transport" |]

(** Standard 8-group JEFF-3.3 delayed neutron precursor decay constants [s^-1]. *)
let jeff_delayed_lambda =
  Array.map
    Units.s_inv
    [| 0.01246; 0.02829; 0.04252; 0.13304; 0.29247; 0.66649; 1.63478; 3.55460 |]
;;

(** Synthetic self-shielding temperatures [K] and dilution grid [barn]. *)
let default_temp_grid = Array.map Units.kelvin [| 293.6; 600.0; 900.0; 1200.0 |]

let default_s0_grid = Array.map Units.barn [| 1.0e4; 1.0e3; 1.0e2; 1.0e1 |]

(* - Matrix & Bundle Constructors ------------------------------------------- *)

let must_zai z a isomer =
  match Nuclide_id.make ~z ~a ~isomer with
  | Ok id -> id
  | Error e -> failwith (Atome_error.Nuclide_id.to_string e)
;;

(** Dense GxG (row = dst g', col = src g) to CSR, computing diagonal `g -> g` via NJOY
    GROUPR closure: sigma_[{s0, g->g}] = sigma_[{t,g}] - sigma_[{a,g}] +
    sigma_[{(n,2n),g}] - sum_[{g' != g}] sigma_[{s0, g->g'}]. *)
let build_s0_csr_with_groupr_closure ~g ~sig_t ~sig_a ~sig_n2n ~off_diag_dense =
  let dense = Array.make (g * g) 0.0 in
  for src = 0 to g - 1 do
    let mutable off_sum = 0.0 in
    for dst = 0 to g - 1 do
      if dst <> src
      then (
        let v = off_diag_dense.((dst * g) + src) in
        dense.((dst * g) + src) <- v;
        off_sum <- off_sum +. v)
    done;
    let diag = sig_t.(src) -. sig_a.(src) +. sig_n2n.(src) -. off_sum in
    dense.((src * g) + src) <- diag
  done;
  (* Reverse-accumulate indices/values once and reverse at the end to avoid quadratic
     [List.length] or re-allocations when compacting large synthetic matrices. *)
  let indptr = Array.make (g + 1) 0 in
  let mutable nnz = 0 in
  let mutable idx_list = [] in
  let mutable val_list = [] in
  for dst = 0 to g - 1 do
    indptr.(dst) <- nnz;
    for src = 0 to g - 1 do
      let v = dense.((dst * g) + src) in
      if v <> 0.0 || dst = src
      then (
        idx_list <- src :: idx_list;
        val_list <- v :: val_list;
        nnz <- nnz + 1)
    done
  done;
  indptr.(g) <- nnz;
  { n_rows = g
  ; n_cols = g
  ; indptr
  ; indices = Array.of_list (List.rev idx_list)
  ; values = Array.of_list (List.rev val_list)
  }
;;

(** Builds an empty [g x g] CSR scatter matrix with zero non-zeros. *)
let zero_csr g =
  { n_rows = g; n_cols = g; indptr = Array.make (g + 1) 0; indices = [||]; values = [||] }
;;

(** Synthetic 2-group analytic fixture matching ATOME-SPEC-01 Eq. (7.2) (`chi_1=1,
    chi_2=0`, no upscatter) with non-zero `(n,2n)` and exact linear-in-`sqrt(T)` /
    `ln(sigma0)` `f_factors`. *)
let make_two_group_analytic () : bundle =
  let g = 2 in
  let i_del = Array.length jeff_delayed_lambda in
  let n_rx = Array.length default_rx_names in
  let n_rx_ss = Array.length default_rx_ss_names in
  let n_t = Array.length default_temp_grid in
  let n_s0 = Array.length default_s0_grid in
  let make_f_tensor base slopes_t slopes_s0 =
    let arr = Array.make (n_rx_ss * n_t * n_s0 * g) 1.0 in
    let sqrt_t0 = Float.sqrt 293.6 in
    for rx = 0 to n_rx_ss - 1 do
      for t = 0 to n_t - 1 do
        let st = Units.sqrt_kelvin default_temp_grid.(t) -. sqrt_t0 in
        for s = 0 to n_s0 - 1 do
          let ls0 = Float.log (Units.to_float default_s0_grid.(s)) in
          for grp = 0 to g - 1 do
            let v = base.(rx) +. (slopes_t.(rx) *. st) +. (slopes_s0.(rx) *. ls0) in
            let idx = (((((rx * n_t) + t) * n_s0) + s) * g) + grp in
            arr.(idx) <- v
          done
        done
      done
    done;
    arr
  in
  (* U-235 synthetic 2-group data (non-zero n2n in group 0) *)
  let u235_t = [| 10.0; 25.0 |] in
  let u235_c = [| 0.5; 2.0 |] in
  let u235_f = [| 1.5; 6.0 |] in
  let u235_n2n = [| 0.05; 0.0 |] in
  let u235_a = [| u235_c.(0) +. u235_f.(0); u235_c.(1) +. u235_f.(1) |] in
  let u235_nu = [| 2.50; 2.43 |] in
  let u235_nuf = [| u235_nu.(0) *. u235_f.(0); u235_nu.(1) *. u235_f.(1) |] in
  let u235_dest = [| u235_a.(0) +. u235_n2n.(0); u235_a.(1) +. u235_n2n.(1) |] in
  let u235_sig = Array.make (n_rx * g) 0.0 in
  for grp = 0 to g - 1 do
    u235_sig.((0 * g) + grp) <- u235_t.(grp);
    u235_sig.((1 * g) + grp) <- u235_a.(grp);
    u235_sig.((2 * g) + grp) <- u235_c.(grp);
    u235_sig.((3 * g) + grp) <- u235_f.(grp);
    u235_sig.((4 * g) + grp) <- u235_n2n.(grp);
    u235_sig.((7 * g) + grp) <- u235_nuf.(grp);
    u235_sig.((8 * g) + grp) <- u235_dest.(grp)
  done;
  (* Down-scatter 0 -> 1 is stored at row = dst 1, col = src 0 *)
  let u235_off = [| 0.0; 0.0; 1.2; 0.0 |] in
  let u235_s0 =
    build_s0_csr_with_groupr_closure
      ~g
      ~sig_t:u235_t
      ~sig_a:u235_a
      ~sig_n2n:u235_n2n
      ~off_diag_dense:u235_off
  in
  let u235_f_factors =
    make_f_tensor
      [| 0.85; 0.80; 0.88; 0.90; 0.92 |]
      [| 0.002; 0.003; 0.0015; 0.001; 0.0008 |]
      [| 0.012; 0.015; 0.008; 0.006; 0.005 |]
  in
  let beta_i = 0.0065 /. float_of_int i_del in
  let u235_chi_d = Array.make (i_del * g) 0.0 in
  let u235_nu_d = Array.make (i_del * g) 0.0 in
  for d = 0 to i_del - 1 do
    u235_chi_d.(d * g) <- 1.0;
    u235_nu_d.(d * g) <- u235_nu.(0) *. beta_i;
    u235_nu_d.((d * g) + 1) <- u235_nu.(1) *. beta_i
  done;
  let u235 =
    { zai = must_zai 92 235 0
    ; atomic_mass_amu = 235.0439299
    ; decay_lambda_s_inv = Units.s_inv 0.0
    ; lambda_sf_s_inv = Units.s_inv 0.0
    ; kappa_prompt_ev = Units.ev 193.4e6
    ; kappa_decay_ev = Units.ev 8.8e6
    ; kappa_capture_ev = Units.ev 6.5e6
    ; sigma_inf = u235_sig
    ; f_factors = u235_f_factors
    ; scatter_l = [| u235_s0; zero_csr g; zero_csr g; zero_csr g |]
    ; chi_prompt = [| 1.0; 0.0 |]
    ; chi_matrix = None
    ; chi_delayed = u235_chi_d
    ; nu_prompt = [| u235_nu.(0) *. (1.0 -. 0.0065); u235_nu.(1) *. (1.0 -. 0.0065) |]
    ; nu_delayed = u235_nu_d
    ; decay_branching = { mode_id = [||]; target_zais = [||]; branching_ratios = [||] }
    ; transmutation_branching =
        { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [||]
        ; sf_yields = [||]
        }
    }
  in
  (* Na-23 synthetic 2-group data *)
  let na_t = [| 3.5; 4.2 |] in
  let na_c = [| 0.002; 0.02 |] in
  let na_n2n = [| 0.0; 0.0 |] in
  let na_sig = Array.make (n_rx * g) 0.0 in
  for grp = 0 to g - 1 do
    na_sig.((0 * g) + grp) <- na_t.(grp);
    na_sig.((1 * g) + grp) <- na_c.(grp);
    na_sig.((2 * g) + grp) <- na_c.(grp);
    na_sig.((8 * g) + grp) <- na_c.(grp)
  done;
  let na_off = [| 0.0; 0.0; 0.4; 0.0 |] in
  let na_s0 =
    build_s0_csr_with_groupr_closure
      ~g
      ~sig_t:na_t
      ~sig_a:na_c
      ~sig_n2n:na_n2n
      ~off_diag_dense:na_off
  in
  let na_f_factors =
    make_f_tensor
      [| 0.95; 0.98; 1.00; 0.95; 0.96 |]
      [| 0.0005; 0.0002; 0.0; 0.0005; 0.0004 |]
      [| 0.003; 0.001; 0.0; 0.003; 0.002 |]
  in
  let na23 =
    { zai = must_zai 11 23 0
    ; atomic_mass_amu = 22.9897693
    ; decay_lambda_s_inv = Units.s_inv 0.0
    ; lambda_sf_s_inv = Units.s_inv 0.0
    ; kappa_prompt_ev = Units.ev 0.0
    ; kappa_decay_ev = Units.ev 0.0
    ; kappa_capture_ev = Units.ev 6.96e6
    ; sigma_inf = na_sig
    ; f_factors = na_f_factors
    ; scatter_l = [| na_s0; zero_csr g; zero_csr g; zero_csr g |]
    ; chi_prompt = [| 0.0; 0.0 |]
    ; chi_matrix = None
    ; chi_delayed = Array.make (i_del * g) 0.0
    ; nu_prompt = [| 0.0; 0.0 |]
    ; nu_delayed = Array.make (i_del * g) 0.0
    ; decay_branching = { mode_id = [||]; target_zais = [||]; branching_ratios = [||] }
    ; transmutation_branching =
        { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [||]
        ; sf_yields = [||]
        }
    }
  in
  { meta =
      { library_id = "SYNTHETIC-2G"
      ; sha256_provenance =
          "0000000000000000000000000000000000000000000000000000000000000000"
      ; njoy_version = "2016.78"
      ; openmc_version = "0.15.0"
      ; hdf5_version = Hdf5.libversion ()
      ; energy_bounds_ev = Array.map Units.ev [| 1.964e7; 1.0e5; 1.0e-5 |]
      ; delayed_lambda_s_inv = jeff_delayed_lambda
      ; legendre_order_max = 3
      ; allow_upscatter = false
      ; temperature_grid_k = default_temp_grid
      ; sigma0_grid_b = default_s0_grid
      ; region_ids = [| "core" |]
      ; rx_names = default_rx_names
      ; rx_ss_names = default_rx_ss_names
      }
  ; inv_velocity_s_per_cm = [| 1.0e-9; 5.0e-7 |]
  ; escape_xs =
      { bell_factor = 1.20
      ; mean_chord_cm = [| 0.60 |]
      ; dancoff = [| 0.35; 0.35 |]
      ; sigma_e_cm_inv = [| 1.15; 1.15 |]
      }
  ; decay_heat = { alpha_h = [| 1.0 |]; lambda_h_s_inv = [| 0.01 |] }
  ; sph_factors = [||]
  ; pin_form_factors = [||]
  ; nuclides = [| u235; na23 |]
  ; region_nuclides = [||]
  ; covariances = [||]
  }
;;

(** Standard ERANOS / ECCO 33-group fast-reactor energy boundaries [eV], descending from
    19.64 MeV to 1e-5 eV (34 boundary points -> 33 energy groups). *)
let ecco33_bounds_ev =
  [| 1.9640e7
   ; 1.0000e7
   ; 6.0653e6
   ; 3.6788e6
   ; 2.2313e6
   ; 1.3534e6
   ; 8.2085e5
   ; 4.9787e5
   ; 3.0197e5
   ; 1.8316e5
   ; 1.1109e5
   ; 6.7379e4
   ; 4.0868e4
   ; 2.4788e4
   ; 1.5034e4
   ; 9.1188e3
   ; 5.5308e3
   ; 3.3546e3
   ; 2.0347e3
   ; 1.2341e3
   ; 7.4852e2
   ; 4.5400e2
   ; 3.0432e2
   ; 1.4863e2
   ; 9.1661e1
   ; 6.7904e1
   ; 4.0169e1
   ; 2.2603e1
   ; 1.3710e1
   ; 8.3153
   ; 4.0000
   ; 0.5400
   ; 0.1000
   ; 1.0000e-5
  |]
;;

let make_ecco33_smoke () : bundle =
  let g = 33 in
  let i_del = Array.length jeff_delayed_lambda in
  let n_rx = Array.length default_rx_names in
  let n_rx_ss = Array.length default_rx_ss_names in
  let n_t = Array.length default_temp_grid in
  let n_s0 = Array.length default_s0_grid in
  let make_steel_f_factors () =
    let arr = Array.make (n_rx_ss * n_t * n_s0 * g) 1.0 in
    let sqrt_t0 = Float.sqrt 293.6 in
    for rx = 0 to n_rx_ss - 1 do
      if rx <> 2
      then
        for t = 0 to n_t - 1 do
          let st = Units.sqrt_kelvin default_temp_grid.(t) -. sqrt_t0 in
          for s = 0 to n_s0 - 1 do
            let ls0 = Float.log (Units.to_float default_s0_grid.(s)) in
            for grp = 8 to 25 do
              let v = 0.72 +. (0.0025 *. st) +. (0.020 *. ls0) in
              let idx = (((((rx * n_t) + t) * n_s0) + s) * g) + grp in
              arr.(idx) <- v
            done
          done
        done
    done;
    arr
  in
  let make_nuc ~steel z a m mass fissile =
    let sig_t = Array.make g 8.0 in
    let sig_c = Array.make g 0.3 in
    let sig_f = Array.init g (fun _ -> if fissile then 1.8 else 0.0) in
    let sig_n2n = Array.init g (fun grp -> if grp < 2 then 0.02 else 0.0) in
    let sig_a = Array.init g (fun grp -> sig_c.(grp) +. sig_f.(grp)) in
    let sig_inf = Array.make (n_rx * g) 0.0 in
    for grp = 0 to g - 1 do
      sig_inf.((0 * g) + grp) <- sig_t.(grp);
      sig_inf.((1 * g) + grp) <- sig_a.(grp);
      sig_inf.((2 * g) + grp) <- sig_c.(grp);
      sig_inf.((3 * g) + grp) <- sig_f.(grp);
      sig_inf.((4 * g) + grp) <- sig_n2n.(grp);
      sig_inf.((7 * g) + grp) <- 2.9 *. sig_f.(grp);
      sig_inf.((8 * g) + grp) <- sig_a.(grp) +. sig_n2n.(grp)
    done;
    let off = Array.make (g * g) 0.0 in
    for src = 0 to g - 2 do
      off.(((src + 1) * g) + src) <- 0.5
    done;
    let s0 =
      build_s0_csr_with_groupr_closure ~g ~sig_t ~sig_a ~sig_n2n ~off_diag_dense:off
    in
    let chi_p = Array.init g (fun grp -> if fissile && grp = 4 then 1.0 else 0.0) in
    let chi_d = Array.make (i_del * g) 0.0 in
    let nu_p = Array.init g (fun _ -> if fissile then 2.88 else 0.0) in
    let nu_d = Array.make (i_del * g) 0.0 in
    if fissile
    then
      for d = 0 to i_del - 1 do
        chi_d.((d * g) + 6) <- 1.0;
        for grp = 0 to g - 1 do
          nu_d.((d * g) + grp) <- 0.02 /. float_of_int i_del
        done
      done;
    { zai = must_zai z a m
    ; atomic_mass_amu = mass
    ; decay_lambda_s_inv = Units.s_inv 0.0
    ; lambda_sf_s_inv = Units.s_inv 0.0
    ; kappa_prompt_ev = Units.ev (if fissile then 198.0e6 else 0.0)
    ; kappa_decay_ev = Units.ev (if fissile then 9.0e6 else 0.0)
    ; kappa_capture_ev = Units.ev 6.5e6
    ; sigma_inf = sig_inf
    ; f_factors =
        (if steel
         then make_steel_f_factors ()
         else Array.make (n_rx_ss * n_t * n_s0 * g) 1.0)
    ; scatter_l = [| s0; zero_csr g; zero_csr g; zero_csr g |]
    ; chi_prompt = chi_p
    ; chi_matrix = None
    ; chi_delayed = chi_d
    ; nu_prompt = nu_p
    ; nu_delayed = nu_d
    ; decay_branching = { mode_id = [||]; target_zais = [||]; branching_ratios = [||] }
    ; transmutation_branching =
        { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [||]
        ; sf_yields = [||]
        }
    }
  in
  let region_ids = [| "ic_mox"; "oc_mox"; "rad_blanket" |] in
  let n_reg = Array.length region_ids in
  { meta =
      { library_id = "SYNTHETIC-ECCO33"
      ; sha256_provenance =
          "0000000000000000000000000000000000000000000000000000000000000000"
      ; njoy_version = "2016.78"
      ; openmc_version = "0.15.0"
      ; hdf5_version = Hdf5.libversion ()
      ; energy_bounds_ev = Array.map Units.ev ecco33_bounds_ev
      ; delayed_lambda_s_inv = jeff_delayed_lambda
      ; legendre_order_max = 3
      ; allow_upscatter = false
      ; temperature_grid_k = default_temp_grid
      ; sigma0_grid_b = default_s0_grid
      ; region_ids
      ; rx_names = default_rx_names
      ; rx_ss_names = default_rx_ss_names
      }
  ; inv_velocity_s_per_cm = Array.make (n_reg * g) 1.0e-8
  ; escape_xs =
      { bell_factor = 1.20
      ; mean_chord_cm = Array.make n_reg 0.55
      ; dancoff = Array.make (n_reg * g) 0.30
      ; sigma_e_cm_inv = Array.make (n_reg * g) 1.20
      }
  ; decay_heat = { alpha_h = [| 1.0 |]; lambda_h_s_inv = [| 0.01 |] }
  ; sph_factors = [||]
  ; pin_form_factors = [||]
  ; nuclides =
      [| make_nuc ~steel:false 92 235 0 235.0439 true
       ; make_nuc ~steel:false 92 238 0 238.0508 true
       ; make_nuc ~steel:false 94 239 0 239.0522 true
       ; make_nuc ~steel:false 94 240 0 240.0538 true
       ; make_nuc ~steel:false 11 23 0 22.9898 false
       ; make_nuc ~steel:true 26 56 0 55.9349 false
       ; make_nuc ~steel:true 24 52 0 51.9405 false
       ; make_nuc ~steel:true 28 58 0 57.9353 false
      |]
  ; region_nuclides = [||]
  ; covariances = [||]
  }
;;

(** Synthetic 2-group bundle containing B-10 (ZAI 50100) with tiny MT102 radiative
    capture, large MT107 (n,alpha), and exact absorption = capture + fission + np +
    nalpha. *)
let make_b10_absorber_test () : bundle =
  let base = make_two_group_analytic () in
  let g = 2 in
  let i_del = Array.length jeff_delayed_lambda in
  let n_rx = Array.length default_rx_names in
  let n_rx_ss = Array.length default_rx_ss_names in
  let n_t = Array.length default_temp_grid in
  let n_s0 = Array.length default_s0_grid in
  let b10_t = [| 4.5201; 29.0005 |] in
  let b10_c = [| 1.0e-4; 5.0e-4 |] in
  let b10_np = [| 0.02; 0.0 |] in
  let b10_na = [| 1.5; 25.0 |] in
  let b10_n2n = [| 0.0; 0.0 |] in
  let b10_a = Array.init g (fun grp -> b10_c.(grp) +. b10_np.(grp) +. b10_na.(grp)) in
  let b10_sig = Array.make (n_rx * g) 0.0 in
  for grp = 0 to g - 1 do
    b10_sig.((0 * g) + grp) <- b10_t.(grp);
    b10_sig.((1 * g) + grp) <- b10_a.(grp);
    b10_sig.((2 * g) + grp) <- b10_c.(grp);
    b10_sig.((5 * g) + grp) <- b10_np.(grp);
    b10_sig.((6 * g) + grp) <- b10_na.(grp);
    b10_sig.((8 * g) + grp) <- b10_a.(grp) +. b10_n2n.(grp)
  done;
  let b10_off = [| 0.0; 0.0; 0.2; 0.0 |] in
  let b10_s0 =
    build_s0_csr_with_groupr_closure
      ~g
      ~sig_t:b10_t
      ~sig_a:b10_a
      ~sig_n2n:b10_n2n
      ~off_diag_dense:b10_off
  in
  let b10 =
    { zai = must_zai 5 10 0
    ; atomic_mass_amu = 10.0129369
    ; decay_lambda_s_inv = Units.s_inv 0.0
    ; lambda_sf_s_inv = Units.s_inv 0.0
    ; kappa_prompt_ev = Units.ev 0.0
    ; kappa_decay_ev = Units.ev 0.0
    ; kappa_capture_ev = Units.ev 2.79e6
    ; sigma_inf = b10_sig
    ; f_factors = Array.make (n_rx_ss * n_t * n_s0 * g) 1.0
    ; scatter_l = [| b10_s0; zero_csr g; zero_csr g; zero_csr g |]
    ; chi_prompt = [| 0.0; 0.0 |]
    ; chi_matrix = None
    ; chi_delayed = Array.make (i_del * g) 0.0
    ; nu_prompt = [| 0.0; 0.0 |]
    ; nu_delayed = Array.make (i_del * g) 0.0
    ; decay_branching = { mode_id = [||]; target_zais = [||]; branching_ratios = [||] }
    ; transmutation_branching =
        { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [||]
        ; sf_yields = [||]
        }
    }
  in
  { base with
    meta =
      { base.meta with
        library_id = "SYNTHETIC-B10-2G"
      ; hdf5_version = Hdf5.libversion ()
      }
  ; nuclides = [| b10; base.nuclides.(0) |]
  }
;;

let make_ring_pin_form_factors ~outer_ring ~slope =
  let n_pin = (3 * outer_ring * (outer_ring + 1)) + 1 in
  let raw = Array.make n_pin 1.0 in
  let mutable idx = 1 in
  for ring = 1 to outer_ring do
    let len = 6 * ring in
    let r_frac = float_of_int ring /. float_of_int outer_ring in
    let val_r = 1.0 +. (slope *. ((r_frac *. r_frac) -. 0.45)) in
    for pos = 0 to len - 1 do
      (* Mild azimuthal 6-fold variation near inter-wrapper corner channels *)
      let corner_mod = if pos mod ring = 0 then 1.008 else 0.998 in
      raw.(idx) <- val_r *. corner_mod;
      idx <- idx + 1
    done
  done;
  let mean = Array.fold_left ( +. ) 0.0 raw /. float_of_int n_pin in
  Array.map (fun v -> v /. mean) raw
;;

(** Schema v1.5 synthetic ECCO-33 Superphenix bundle carrying 10 core regions, B-10
    absorber + Fe/Cr/Ni resonance shielding + color-set SPH factors + exact 271/91-pin
    normalized Tier 1 power form factors. *)
let make_spx_v15_ecco33 () : bundle =
  let base = make_ecco33_smoke () in
  let g = 33 in
  let i_del = Array.length jeff_delayed_lambda in
  let n_rx = Array.length default_rx_names in
  let n_rx_ss = Array.length default_rx_ss_names in
  let n_t = Array.length default_temp_grid in
  let n_s0 = Array.length default_s0_grid in
  let make_extra_nuc ~zai ~mass ~fissile ~sig_c_val ~sig_na_val =
    let sig_t = Array.make g (6.0 +. sig_c_val +. sig_na_val) in
    let sig_c = Array.make g sig_c_val in
    let sig_f = Array.init g (fun _ -> if fissile then 2.1 else 0.0) in
    let sig_na = Array.make g sig_na_val in
    let sig_n2n = Array.make g 0.0 in
    let sig_a = Array.init g (fun k -> sig_c.(k) +. sig_f.(k) +. sig_na.(k)) in
    let sig_inf = Array.make (n_rx * g) 0.0 in
    for grp = 0 to g - 1 do
      sig_inf.((0 * g) + grp) <- sig_t.(grp);
      sig_inf.((1 * g) + grp) <- sig_a.(grp);
      sig_inf.((2 * g) + grp) <- sig_c.(grp);
      sig_inf.((3 * g) + grp) <- sig_f.(grp);
      sig_inf.((6 * g) + grp) <- sig_na.(grp);
      sig_inf.((7 * g) + grp) <- (if fissile then 2.9 *. sig_f.(grp) else 0.0);
      sig_inf.((8 * g) + grp) <- sig_a.(grp)
    done;
    let off = Array.make (g * g) 0.0 in
    for src = 0 to g - 2 do
      off.(((src + 1) * g) + src) <- 0.35
    done;
    let s0 =
      build_s0_csr_with_groupr_closure ~g ~sig_t ~sig_a ~sig_n2n ~off_diag_dense:off
    in
    let chi_p = Array.init g (fun grp -> if fissile && grp = 4 then 1.0 else 0.0) in
    let chi_d = Array.make (i_del * g) 0.0 in
    let nu_p = Array.init g (fun _ -> if fissile then 2.88 else 0.0) in
    let nu_d = Array.make (i_del * g) 0.0 in
    if fissile
    then
      for d = 0 to i_del - 1 do
        chi_d.((d * g) + 6) <- 1.0;
        for grp = 0 to g - 1 do
          nu_d.((d * g) + grp) <- 0.02 /. float_of_int i_del
        done
      done;
    { zai =
        (match
           Nuclide_id.make ~z:(zai / 10_000) ~a:(zai mod 10_000 / 10) ~isomer:(zai mod 10)
         with
         | Ok id -> id
         | Error e -> failwith (Atome_error.Nuclide_id.to_string e))
    ; atomic_mass_amu = mass
    ; decay_lambda_s_inv = Units.s_inv 0.0
    ; lambda_sf_s_inv = Units.s_inv 0.0
    ; kappa_prompt_ev = Units.ev (if fissile then 200.0e6 else 0.0)
    ; kappa_decay_ev = Units.ev (if fissile then 9.2e6 else 0.0)
    ; kappa_capture_ev = Units.ev 6.5e6
    ; sigma_inf = sig_inf
    ; f_factors = Array.make (n_rx_ss * n_t * n_s0 * g) 1.0
    ; scatter_l = [| s0; zero_csr g; zero_csr g; zero_csr g |]
    ; chi_prompt = chi_p
    ; chi_matrix = None
    ; chi_delayed = chi_d
    ; nu_prompt = nu_p
    ; nu_delayed = nu_d
    ; decay_branching = { mode_id = [||]; target_zais = [||]; branching_ratios = [||] }
    ; transmutation_branching =
        { rx_id = [||]; target_zais = [||]; isomeric_ratios = [||] }
    ; fission_yields =
        { incident_energies_ev = [||]
        ; product_zais = [||]
        ; indep_yields = [||]
        ; cum_yields = [||]
        ; sf_product_zais = [||]
        ; sf_yields = [||]
        }
    }
  in
  let region_ids =
    [| "ic_mox"
     ; "oc_mox"
     ; "rad_blanket"
     ; "ax_blanket"
     ; "scp_abs"
     ; "scp_foll"
     ; "sac_abs"
     ; "dimep_dil"
     ; "steel_refl"
     ; "na_plenum"
    |]
  in
  let n_reg = Array.length region_ids in
  let scp_sph =
    Array.init g (fun grp -> 0.84 +. (0.12 *. (1.0 -. (float_of_int grp /. 32.0))))
  in
  let sac_sph =
    Array.init g (fun grp -> 0.86 +. (0.10 *. (1.0 -. (float_of_int grp /. 32.0))))
  in
  let o16 =
    make_extra_nuc
      ~zai:80160
      ~mass:15.9949
      ~fissile:false
      ~sig_c_val:0.001
      ~sig_na_val:0.0
  in
  let pu241 =
    make_extra_nuc
      ~zai:942410
      ~mass:241.0568
      ~fissile:true
      ~sig_c_val:0.35
      ~sig_na_val:0.0
  in
  let b10 =
    make_extra_nuc
      ~zai:50100
      ~mass:10.0129
      ~fissile:false
      ~sig_c_val:0.001
      ~sig_na_val:4.5
  in
  { base with
    meta = { base.meta with library_id = "SYNTHETIC-SPX-ECCO33-V15"; region_ids }
  ; inv_velocity_s_per_cm = Array.make (n_reg * g) 1.0e-8
  ; escape_xs =
      { bell_factor = 1.20
      ; mean_chord_cm = Array.make n_reg 0.55
      ; dancoff = Array.make (n_reg * g) 0.30
      ; sigma_e_cm_inv = Array.make (n_reg * g) 1.20
      }
  ; sph_factors = [| "scp_abs", scp_sph; "sac_abs", sac_sph |]
  ; pin_form_factors =
      [| "ic_mox", make_ring_pin_form_factors ~outer_ring:9 ~slope:0.06
       ; "oc_mox", make_ring_pin_form_factors ~outer_ring:9 ~slope:0.10
       ; "rad_blanket", make_ring_pin_form_factors ~outer_ring:5 ~slope:(-0.22)
      |]
  ; nuclides = Array.append base.nuclides [| pu241; o16; b10 |]
  }
;;
