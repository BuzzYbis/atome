(* SPDX-License-Identifier: MIT *)

(** NJOY2016 GROUPR GENDF tape parser and temperature-block merger. *)

open Atome_units
open Import
open Gendf_csr
open Gendf_parse
module F = Stdlib_upstream_compatible.Float_u
module E = Atome_error.Gendf

let[@cold] err_endf e : ('a, E.t) result = Error (E.Endf_error e)

(* - constants section - *)

(** Canonical 11 reaction rows of [sigma_inf] (fixed schema order 0..10). Immutable so
    parallel GENDF workers share it safely across domains. *)
let rx_names_i : string iarray =
  [: "total"
   ; "absorption"
   ; "capture"
   ; "fission"
   ; "n2n"
   ; "np"
   ; "nalpha"
   ; "nu_fission"
   ; "dest"
   ; "n3n"
   ; "inelastic"
  :]
;;

let rx_names = Iarray.to_array rx_names_i

(** Canonical 5 self-shielded reactions stored along axis 0 of [f_factors]. *)
let rx_ss_names_i : string iarray =
  [: "total"; "capture"; "fission"; "elastic"; "p1_transport" :]
;;

let rx_ss_names = Iarray.to_array rx_ss_names_i

(* - types section - *)

type sparse_entry = Gendf_csr.sparse_entry =
  { dst : Group_idx.dst
  ; src : Group_idx.src
  ; value : float
  }

type csr_scatter = Gendf_csr.csr_scatter =
  { n_rows : int
  ; n_cols : int
  ; indptr : int array
  ; indices : int array
  ; values : float array
  }

type gendf_temp_block = Gendf_parse.gendf_temp_block =
  { mat : int
  ; za : int
  ; zai : Nuclide_id.t
  ; awr : float
  ; temp_k : Units.kelvin Units.qty
  ; sigma0_b : Units.barn Units.qty array
  ; energy_bounds_ev : Units.ev Units.qty array
  ; rx_by_mt : (int, float array) Hashtbl.t
  ; rx_p1_by_mt : (int, float array) Hashtbl.t
  ; flux_by_mt : (int, float array) Hashtbl.t
  ; p1_out_scatter : float array
  ; scatter_inf_csr : csr_scatter array
  ; fission_mat_dst : float array
  ; fission_chi_buckets : (int * float) list array
  ; fission_chi_ig0 : (int, float array) Hashtbl.t
  ; delayed_lambda_s_inv : float array option
  ; nu_delayed_by_family : (int, float array) Hashtbl.t
  ; chi_delayed_by_family : float array option
  ; chi_delayed_abundances : float array option
  ; legendre_max : int
  }

type gendf_nuclide =
  { zai : Nuclide_id.t
  ; atomic_mass_amu : float
  ; energy_bounds_ev : Units.ev Units.qty array
  ; temp_grid_k : Units.kelvin Units.qty array
  ; sigma0_grid_b : Units.barn Units.qty array
  ; sigma_inf : float array (** [N_rx * G], canonical rx_names order *)
  ; f_factors : float array (** [N_rx_ss * N_T * N_s0 * G], canonical rx_ss_names order *)
  ; scatter_l : csr_scatter array
  (** len = legendre_max + 1; direct CSR, row=dst col=src *)
  ; inv_vel_s_per_cm : float array option
  (** [G] from MT=259, converted from NJOY s/m to s/cm *)
  ; chi_prompt : float array (** [G] *)
  ; fission_chi_mat : csr_scatter option
  (** Optional column-normalized MF=6/MT=18 prompt chi matrix *)
  ; nu_prompt : float array (** [G] *)
  ; nu_delayed : float array (** [G] total delayed nu from MT=455 *)
  ; chi_delayed : float array
  (** [I_del * G] per-family delayed spectra from MF=5/MT=455 (empty if absent) *)
  ; delayed_lambda_s_inv : float array option
  (** [I_del] decay constants in s^-1 from MF=3 or MF=5 MT=455 *)
  ; nu_delayed_per_family : float array option
  (** [I_del * G] per-family delayed nu if available *)
  }

(* - functions section - *)

let[@zero_alloc] is_fission_mt mt = Gendf_parse.is_fission_mt mt

let[@zero_alloc] njoy_to_atome_group ~ng ~ig_njoy =
  Gendf_parse.njoy_to_atome_group ~ng ~ig_njoy
;;

let[@zero_alloc] index_of_max_sigma0 arr = Gendf_parse.index_of_max_sigma0 arr

(** Merge per-temperature GENDF blocks for one nuclide into [gendf_nuclide].
    Approximations:
    - [sigma_inf] is evaluated at the lowest temperature [sorted.(0)] and highest
      background cross section [iz_inf], so f(T, inf) may differ from 1.0 at T > T_0.
    - [capture] is strictly MT=102 (n,gamma) and self-shielded with MT=102 only.
    - [absorption] is MT=101 + MT=18 when MT=101 is present, or MT=102 + MT=103 + MT=107 +
      MT=18 otherwise (omitting minor charged-particle disappearance channels MT=104-106,
      108-117).
    - [inv_vel_s_per_cm] multiplies NJOY2016 GROUPR MT=259 (in s/m) by 0.01 (1e-2) to
      convert to s/cm.
    - [chi_prompt] uses MF=6/MT=18 IG=0 spectrum when present, or flux-weighted MF=6/MT=18
      matrix. *)
let merge_temp_blocks
  ?(mat_liso = [])
  ?(log = Atome_log.noop)
  (blocks : gendf_temp_block list)
  : (gendf_nuclide, E.t) result
  =
  match blocks with
  | [] -> Error E.Empty_temp_block_list
  | _ :: _ ->
    let sorted =
      List.sort
        (fun a b -> Float.compare (Units.to_float a.temp_k) (Units.to_float b.temp_k))
        blocks
      |> Array.of_list
    in
    let ref_blk = sorted.(0) in
    let nt = Array.length sorted in
    let ns0 = Array.length ref_blk.sigma0_b in
    let ng = Array.length ref_blk.energy_bounds_ev - 1 in
    let mutable grid_err = None in
    for it = 1 to nt - 1 do
      if Option.is_none grid_err
      then (
        let b = sorted.(it) in
        let t_prev = Units.to_float sorted.(it - 1).temp_k in
        let t_cur = Units.to_float b.temp_k in
        if t_cur <= t_prev
        then
          grid_err
          <- Some
               (E.Non_ascending_temperature
                  { mat = ref_blk.mat
                  ; temp_cur_k = F.of_float t_cur
                  ; temp_prev_k = F.of_float t_prev
                  })
        else if Array.length b.energy_bounds_ev <> ng + 1
        then
          grid_err
          <- Some
               (E.Mismatched_group_count
                  { mat = ref_blk.mat
                  ; got = Array.length b.energy_bounds_ev - 1
                  ; expected = ng
                  })
        else if Array.length b.sigma0_b <> ns0
        then
          grid_err
          <- Some
               (E.Mismatched_sigma0_length
                  { mat = ref_blk.mat; got = Array.length b.sigma0_b; expected = ns0 })
        else (
          for k = 0 to ng do
            if Option.is_none grid_err
            then (
              let e0 = Units.to_float ref_blk.energy_bounds_ev.(k) in
              let ei = Units.to_float b.energy_bounds_ev.(k) in
              if Float.abs (ei -. e0) > 1e-9 *. Float.max 1.0 (Float.abs e0)
              then
                grid_err
                <- Some (E.Mismatched_energy_bound { mat = ref_blk.mat; idx = k }))
          done;
          for is = 0 to ns0 - 1 do
            if Option.is_none grid_err
            then (
              let s0 = Units.to_float ref_blk.sigma0_b.(is) in
              let si = Units.to_float b.sigma0_b.(is) in
              if Float.abs (si -. s0) > 1e-9 *. Float.max 1.0 (Float.abs s0)
              then
                grid_err
                <- Some (E.Mismatched_sigma0_value { mat = ref_blk.mat; idx = is }))
          done))
    done;
    (match grid_err with
     | Some e -> Error e
     | None ->
       let zai_res =
         match List.assoc_opt ref_blk.mat mat_liso with
         | Some liso ->
           (match Endf_record.za_liso_to_nuclide_id ~za:ref_blk.za ~liso with
            | Ok _ as ok -> ok
            | Error e -> err_endf e)
         | None -> Ok ref_blk.zai
       in
       (match zai_res with
        | Error _ as e -> e
        | Ok resolved_zai ->
          let iz_inf = index_of_max_sigma0 ref_blk.sigma0_b in
          let temp_grid_k = Array.init nt (fun it -> sorted.(it).temp_k) in
          let l_max =
            Array.fold_left (fun acc blk -> max acc blk.legendre_max) 0 sorted
          in
          let zai_int = Nuclide_id.to_int resolved_zai in
          let[@inline] at_iz_g arr_opt iz g =
            match arr_opt with
            | None -> 0.0
            (* Checked read: [gendf_temp_block] is a public record, so its per-MT arrays
               are not guaranteed to be [n_sigma0 * ng] long. *)
            | Some arr -> arr.((iz * ng) + g)
          in
          let[@inline] at_inf_g arr_opt g = at_iz_g arr_opt iz_inf g in
          (* Hoist Hash-table lookups for all infinite-dilution MTs once per nuclide
             rather than repeating [Hashtbl.find_opt] inside every group [g] iteration. *)
          let rx_mt mt = Hashtbl.find_opt ref_blk.rx_by_mt mt in
          let inf_mt1 = rx_mt 1 in
          let inf_mt2 = rx_mt 2 in
          let inf_mt4 = rx_mt 4 in
          let inf_mt16 = rx_mt 16 in
          let inf_mt17 = rx_mt 17 in
          let inf_mt18 = rx_mt 18 in
          let inf_mt101 = rx_mt 101 in
          let inf_mt102 = rx_mt 102 in
          let inf_mt103 = rx_mt 103 in
          let inf_mt107 = rx_mt 107 in
          let inf_mt259 = rx_mt 259 in
          let inf_mt452 = rx_mt 452 in
          let inf_mt455 = rx_mt 455 in
          let inf_mt456 = rx_mt 456 in
          (* MT51-91 levels: the inelastic fallback for every group where MT4 is absent or
             not positive (built even when MT4 exists, as before). *)
          let inf_inel_levels =
            Array.init (91 - 51 + 1) (fun k -> rx_mt (51 + k))
            |> Array.to_list
            |> List.filter_map Fun.id
            |> Array.of_list
          in
          let has_mt101 = Option.is_some inf_mt101 in
          (* 1. Infinite-dilution sigma_inf [N_rx * G] at lowest T and max sigma0 *)
          let n_rx = Array.length rx_names in
          let sigma_inf = Array.make (n_rx * ng) 0.0 in
          for g = 0 to ng - 1 do
            let sig_t = at_inf_g inf_mt1 g in
            let sig_np = at_inf_g inf_mt103 g in
            let sig_na = at_inf_g inf_mt107 g in
            let sig_f = at_inf_g inf_mt18 g in
            let sig_c = at_inf_g inf_mt102 g in
            let sig_n2n = at_inf_g inf_mt16 g in
            let sig_n3n = at_inf_g inf_mt17 g in
            let sig_a =
              if has_mt101
              then at_inf_g inf_mt101 g +. sig_f
              else sig_c +. sig_f +. sig_np +. sig_na
            in
            let nu_tot =
              let n452 = at_inf_g inf_mt452 g in
              if n452 > 0.0 then n452 else at_inf_g inf_mt456 g +. at_inf_g inf_mt455 g
            in
            let nu_sig_f = nu_tot *. sig_f in
            let sig_dest = sig_a +. sig_n2n +. sig_n3n in
            let sig_inel =
              let s4 = at_inf_g inf_mt4 g in
              if s4 > 0.0
              then s4
              else (
                let mutable acc = 0.0 in
                let iz_off = iz_inf * ng in
                for k = 0 to Array.length inf_inel_levels - 1 do
                  acc <- acc +. inf_inel_levels.(k).(iz_off + g)
                done;
                acc)
            in
            sigma_inf.((0 * ng) + g) <- Float.max 0.0 sig_t;
            sigma_inf.((1 * ng) + g) <- Float.max 0.0 sig_a;
            sigma_inf.((2 * ng) + g) <- Float.max 0.0 sig_c;
            sigma_inf.((3 * ng) + g) <- Float.max 0.0 sig_f;
            sigma_inf.((4 * ng) + g) <- Float.max 0.0 sig_n2n;
            sigma_inf.((5 * ng) + g) <- Float.max 0.0 sig_np;
            sigma_inf.((6 * ng) + g) <- Float.max 0.0 sig_na;
            sigma_inf.((7 * ng) + g) <- Float.max 0.0 nu_sig_f;
            sigma_inf.((8 * ng) + g) <- Float.max 0.0 sig_dest;
            sigma_inf.((9 * ng) + g) <- Float.max 0.0 sig_n3n;
            sigma_inf.((10 * ng) + g) <- Float.max 0.0 sig_inel
          done;
          (* 2. Out-scatter P1 sums [iz * G + g] directly accumulated during MF=6 parsing. *)
          let[@inline] s1_at tab iz g =
            let k = (iz * ng) + g in
            (* --------------------------- UNSAFE --------------------------- *)
            (* SAFETY: Explicit [0 <= k < Array.length tab] check guards the load. *)
            if k >= 0 && k < Array.length tab then Array.unsafe_get tab k else 0.0
            (* --------------------------- UNSAFE --------------------------- *)
          in
          let s1_ref = ref_blk.p1_out_scatter in
          let s1_tabs = Array.map (fun b -> b.p1_out_scatter) sorted in
          let sig_tr_inf =
            Array.init ng (fun g ->
              let st = sigma_inf.((0 * ng) + g) in
              let s1 = s1_at s1_ref iz_inf g in
              let tr = st -. s1 in
              if tr > 0.0 then tr else st)
          in
          (* 3. Bondarenko f-factors [N_rx_ss * N_T * N_s0 * G] *)
          let n_rx_ss = Array.length rx_ss_names in
          let f_factors = Array.make (n_rx_ss * nt * ns0 * ng) 1.0 in
          let stride_rx = nt * ns0 * ng in
          (* Per-nuclide f-factor anomaly counters, logged once as a summary (each entry
             only at debug: a 1968-group tape can have thousands). *)
          let n_tiny_f = ref 0 in
          let min_tiny_f = ref 1.0 in
          let n_roundoff_clamped = ref 0 in
          let store_f ~rx_idx ~rx_name ~it ~is ~g ~base ~sig_val ~sig_inf_val =
            if not (sig_inf_val > Float.neg_infinity && sig_inf_val < Float.infinity)
            then
              Some
                (E.Invalid_sigma_inf
                   { zai = zai_int; sigma_inf = F.of_float sig_inf_val; rx_name; g })
            else if not (sig_val > Float.neg_infinity && sig_val < Float.infinity)
            then
              Some
                (E.Invalid_sigma
                   { zai = zai_int
                   ; sigma = F.of_float sig_val
                   ; rx_name
                   ; t_idx = it
                   ; s0_idx = is
                   ; g
                   })
            else (
              let dst_idx = (rx_idx * stride_rx) + base in
              (* -------------------------- UNSAFE -------------------------- *)
              (* SAFETY: [rx_idx in 0..n_rx_ss-1], [base = ((it * ns0 + is) * ng) + g],
                 and [Array.length f_factors = n_rx_ss * nt * ns0 * ng]. *)
              let err =
                if sig_inf_val <= 0.0
                then (
                  Array.unsafe_set f_factors dst_idx 1.0;
                  None)
                else if sig_val <= 0.0
                then (
                  (* Fine-group (1968G) NJOY2016 GROUPR/PURR quadrature at small sigma0
                     can emit tiny negative roundoff (e.g. -3e-4 b on Mn-55 capture) or
                     zero in a sub-threshold bin. Reject large negatives; clamp roundoff
                     cleanly. *)
                  let neg_tol = 0.05 *. Float.max 1.0 sig_inf_val in
                  if sig_val < -.neg_tol
                  then
                    Some
                      (E.Invalid_sigma
                         { zai = zai_int
                         ; sigma = F.of_float sig_val
                         ; rx_name
                         ; t_idx = it
                         ; s0_idx = is
                         ; g
                         })
                  else (
                    let v =
                      match rx_name with
                      | "total" | "p1_transport" -> 1.0
                      | _ -> 1e-12
                    in
                    incr n_roundoff_clamped;
                    [%log.t.debug
                      log
                        "GENDF round-off sigma clamped"
                        ~zai:(zai_int : int)
                        (rx_name : string)
                        ~sigma:(sig_val : float)
                        ~f_factor:(v : float)
                        ~t_idx:(it : int)
                        ~s0_idx:(is : int)
                        ~group:(g : int)];
                    Array.unsafe_set f_factors dst_idx v;
                    None))
                else (
                  let ratio = sig_val /. sig_inf_val in
                  if not (ratio > 0.0 && ratio < Float.infinity)
                  then
                    Some
                      (E.Invalid_f_factor
                         { zai = zai_int
                         ; ratio = F.of_float ratio
                         ; sigma = F.of_float sig_val
                         ; sigma_inf = F.of_float sig_inf_val
                         ; rx_name
                         ; t_idx = it
                         ; s0_idx = is
                         ; g
                         })
                  else (
                    if ratio < 1e-6
                    then (
                      incr n_tiny_f;
                      if ratio < !min_tiny_f then min_tiny_f := ratio;
                      [%log.t.debug
                        log
                          "tiny GENDF f-factor"
                          ~zai:(zai_int : int)
                          (rx_name : string)
                          (ratio : float)
                          ~t_idx:(it : int)
                          ~s0_idx:(is : int)
                          ~group:(g : int)]);
                    Array.unsafe_set f_factors dst_idx ratio;
                    None))
              in
              (* -------------------------- UNSAFE -------------------------- *)
              err)
          in
          let mutable f_err = None in
          for it = 0 to nt - 1 do
            if Option.is_none f_err
            then (
              let blk = sorted.(it) in
              let blk_mt1 = Hashtbl.find_opt blk.rx_by_mt 1 in
              let blk_mt102 = Hashtbl.find_opt blk.rx_by_mt 102 in
              let blk_mt18 = Hashtbl.find_opt blk.rx_by_mt 18 in
              let blk_mt2 = Hashtbl.find_opt blk.rx_by_mt 2 in
              let blk_p1_mt1 = Hashtbl.find_opt blk.rx_p1_by_mt 1 in
              let s1_tab = s1_tabs.(it) in
              for is = 0 to ns0 - 1 do
                if Option.is_none f_err
                then
                  for g = 0 to ng - 1 do
                    if Option.is_none f_err
                    then (
                      let base = (it * ns0 * ng) + (is * ng) + g in
                      let st_inf = sigma_inf.((0 * ng) + g) in
                      let sc_inf = sigma_inf.((2 * ng) + g) in
                      let sf_inf = sigma_inf.((3 * ng) + g) in
                      let sel_inf = at_inf_g inf_mt2 g in
                      let st = at_iz_g blk_mt1 is g in
                      let sc = at_iz_g blk_mt102 is g in
                      let sf = at_iz_g blk_mt18 is g in
                      let sel = at_iz_g blk_mt2 is g in
                      let total_p1 =
                        let st1 = at_iz_g blk_p1_mt1 is g in
                        if st1 > 0.0 then st1 else st
                      in
                      let str =
                        let cand = total_p1 -. s1_at s1_tab is g in
                        if cand > 0.0 then cand else total_p1
                      in
                      let e0 =
                        store_f
                          ~rx_idx:0
                          ~rx_name:"total"
                          ~it
                          ~is
                          ~g
                          ~base
                          ~sig_val:st
                          ~sig_inf_val:st_inf
                      in
                      let e1 =
                        if Option.is_some e0
                        then e0
                        else
                          store_f
                            ~rx_idx:1
                            ~rx_name:"capture"
                            ~it
                            ~is
                            ~g
                            ~base
                            ~sig_val:sc
                            ~sig_inf_val:sc_inf
                      in
                      let e2 =
                        if Option.is_some e1
                        then e1
                        else
                          store_f
                            ~rx_idx:2
                            ~rx_name:"fission"
                            ~it
                            ~is
                            ~g
                            ~base
                            ~sig_val:sf
                            ~sig_inf_val:sf_inf
                      in
                      let e3 =
                        if Option.is_some e2
                        then e2
                        else
                          store_f
                            ~rx_idx:3
                            ~rx_name:"elastic"
                            ~it
                            ~is
                            ~g
                            ~base
                            ~sig_val:sel
                            ~sig_inf_val:sel_inf
                      in
                      let e4 =
                        if Option.is_some e3
                        then e3
                        else
                          store_f
                            ~rx_idx:4
                            ~rx_name:"p1_transport"
                            ~it
                            ~is
                            ~g
                            ~base
                            ~sig_val:str
                            ~sig_inf_val:sig_tr_inf.(g)
                      in
                      if Option.is_some e4 then f_err <- e4)
                  done
              done)
          done;
          (match f_err with
           | Some e -> Error e
           | None ->
             let tiny_f_factors = !n_tiny_f in
             let min_tiny_ratio = !min_tiny_f in
             let roundoff_clamped = !n_roundoff_clamped in
             if tiny_f_factors > 0 || roundoff_clamped > 0
             then
               [%log.t.warn
                 log
                   "GENDF f-factor anomalies (tiny f kept, round-off sigma clamped)"
                   ~zai:(zai_int : int)
                   (tiny_f_factors : int)
                   (min_tiny_ratio : float)
                   (roundoff_clamped : int)];
             (* 4. Scattering matrices l = 0..l_max (infinite dilution) + NJOY GROUPR l=0
                diagonal closure directly on the CSR of sorted.(0) (O(nnz + G)). *)
             let scatter_l =
               Array.init (l_max + 1) (fun l ->
                 let base_csr =
                   if l < Array.length sorted.(0).scatter_inf_csr
                   then sorted.(0).scatter_inf_csr.(l)
                   else empty_csr ~ng ~keep_diag:(l = 0)
                 in
                 if l <> 0
                 then base_csr
                 else (
                   let off_diag = Array.make ng 0.0 in
                   for dst = 0 to ng - 1 do
                     for idx = base_csr.indptr.(dst) to base_csr.indptr.(dst + 1) - 1 do
                       let src = base_csr.indices.(idx) in
                       if dst <> src
                       then off_diag.(src) <- off_diag.(src) +. base_csr.values.(idx)
                     done
                   done;
                   let col_scale = Array.make ng 1.0 in
                   let diag_vals = Array.make ng 0.0 in
                   let mutable any_rescaled = false in
                   let mutable groups_rescaled = 0 in
                   let mutable min_scale = 1.0 in
                   let mutable negative_diags = 0 in
                   for src = 0 to ng - 1 do
                     let sig_t = sigma_inf.((0 * ng) + src) in
                     let sig_a = sigma_inf.((1 * ng) + src) in
                     let sig_n2n = sigma_inf.((4 * ng) + src) in
                     let sig_n3n = sigma_inf.((9 * ng) + src) in
                     let avail = sig_t -. sig_a +. sig_n2n +. (2.0 *. sig_n3n) in
                     let off = off_diag.(src) in
                     if avail >= 0.0 && off > avail && off > 0.0
                     then (
                       let scale = avail /. off in
                       col_scale.(src) <- scale;
                       diag_vals.(src) <- 0.0;
                       any_rescaled <- true;
                       groups_rescaled <- groups_rescaled + 1;
                       if scale < min_scale then min_scale <- scale)
                     else (
                       let diag = avail -. off in
                       if diag < 0.0 then negative_diags <- negative_diags + 1;
                       diag_vals.(src) <- diag)
                   done;
                   let groups_rescaled = groups_rescaled in
                   let min_scale = min_scale in
                   let negative_diags = negative_diags in
                   if groups_rescaled > 0 || negative_diags > 0
                   then
                     [%log.t.warn
                       log
                         "GENDF scatter closure rescale"
                         ~zai:(zai_int : int)
                         (groups_rescaled : int)
                         (min_scale : float)
                         (negative_diags : int)];
                   let values = Array.copy base_csr.values in
                   for dst = 0 to ng - 1 do
                     for idx = base_csr.indptr.(dst) to base_csr.indptr.(dst + 1) - 1 do
                       let src = base_csr.indices.(idx) in
                       if src = dst
                       then values.(idx) <- diag_vals.(dst)
                       else if any_rescaled && col_scale.(src) <> 1.0
                       then values.(idx) <- values.(idx) *. col_scale.(src)
                     done
                   done;
                   { base_csr with values }))
             in
             (* 5. Prompt fission spectrum chi_prompt: prefer MF=6/MT=18 IG=0 spectrum
                record when present; otherwise flux-weighted MF=6/MT=18 matrix. *)
             let chi_prompt = Array.make ng 0.0 in
             let mutable chi_sum = 0.0 in
             (match Hashtbl.find_opt sorted.(0).fission_chi_ig0 iz_inf with
              | Some ig0_arr when Array.length ig0_arr = ng ->
                let tot =
                  Array.fold_left (fun acc v -> acc +. Float.max 0.0 v) 0.0 ig0_arr
                in
                if tot > 0.0
                then (
                  for g = 0 to ng - 1 do
                    chi_prompt.(g) <- Float.max 0.0 ig0_arr.(g) /. tot
                  done;
                  chi_sum <- 1.0)
              | _ -> ());
             if chi_sum = 0.0
             then (
               let by_dst = sorted.(0).fission_mat_dst in
               if Array.length by_dst = ng
               then (
                 let tot =
                   Array.fold_left (fun acc v -> acc +. Float.max 0.0 v) 0.0 by_dst
                 in
                 if tot > 0.0
                 then (
                   for g = 0 to ng - 1 do
                     chi_prompt.(g) <- Float.max 0.0 by_dst.(g) /. tot
                   done;
                   chi_sum <- 1.0)));
             if chi_sum = 0.0
             then (
               let mutable is_fiss = false in
               let fiss_off = 3 * ng in
               for g = 0 to ng - 1 do
                 if sigma_inf.(fiss_off + g) > 0.0 then is_fiss <- true
               done;
               if is_fiss then chi_prompt.(0) <- 1.0);
             (* 6. nu_prompt (MT=456 or 452 - 455), delayed neutron spectra/yields/lambdas
                (MT=455), and inv_vel (MT=259: NJOY GROUPR s/m -> Atome s/cm). *)
             let nu_delayed =
               Array.init ng (fun g -> Float.max 0.0 (at_inf_g inf_mt455 g))
             in
             let nu_prompt =
               Array.init ng (fun g ->
                 let n456 = at_inf_g inf_mt456 g in
                 if n456 > 0.0
                 then n456
                 else Float.max 0.0 (at_inf_g inf_mt452 g -. nu_delayed.(g)))
             in
             let chi_delayed =
               match sorted.(0).chi_delayed_by_family with
               | Some a -> a
               | None -> [||]
             in
             let delayed_lambda_s_inv = sorted.(0).delayed_lambda_s_inv in
             let nu_delayed_per_family =
               match Hashtbl.find_opt sorted.(0).nu_delayed_by_family iz_inf with
               | Some a -> Some a
               | None ->
                 (match sorted.(0).chi_delayed_abundances with
                  | Some abund ->
                    let i_del = Array.length abund in
                    let out = Array.make (i_del * ng) 0.0 in
                    for d = 0 to i_del - 1 do
                      for g = 0 to ng - 1 do
                        out.((d * ng) + g) <- abund.(d) *. nu_delayed.(g)
                      done
                    done;
                    Some out
                  | None -> None)
             in
             let inv_vel_s_per_cm =
               if Option.is_some inf_mt259
               then
                 (* NJOY2016 GROUPR outputs MT=259 in s/m; multiply by 0.01 (1e-2) for
                    s/cm. *)
                 Some (Array.init ng (fun g -> 0.01 *. at_inf_g inf_mt259 g))
               else None
             in
             let fission_chi_mat =
               let raw = sorted.(0).fission_chi_buckets in
               if Array.length raw <> ng
               then None
               else csr_col_normalized_of_buckets ~ng raw
             in
             Ok
               { zai = resolved_zai
               ; atomic_mass_amu = ref_blk.awr *. 1.00866491595
               ; energy_bounds_ev = ref_blk.energy_bounds_ev
               ; temp_grid_k
               ; sigma0_grid_b = ref_blk.sigma0_b
               ; sigma_inf
               ; f_factors
               ; scatter_l
               ; inv_vel_s_per_cm
               ; chi_prompt
               ; fission_chi_mat
               ; nu_prompt
               ; nu_delayed
               ; chi_delayed
               ; delayed_lambda_s_inv
               ; nu_delayed_per_family
               })))
;;

let parse_string ?(mat_liso = []) ?(log = Atome_log.noop) (s : string)
  : (gendf_nuclide list, E.t) result
  =
  match collect_blocks_from_string s with
  | Error _ as e -> e
  | Ok tbl ->
    let pairs =
      Hashtbl.to_seq tbl
      |> List.of_seq
      |> List.sort (fun (m1, _) (m2, _) -> compare m1 m2)
    in
    let rec merge_all acc = function
      | [] -> Ok (List.rev acc)
      | (_, blks) :: rest ->
        (match merge_temp_blocks ~mat_liso ~log blks with
         | Error _ as e -> e
         | Ok nuc -> merge_all (nuc :: acc) rest)
    in
    merge_all [] pairs
;;

let parse_file ?(mat_liso = []) ?(log = Atome_log.noop) path =
  parse_string ~mat_liso ~log (Endf_record.read_file_string path)
;;
