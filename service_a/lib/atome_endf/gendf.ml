(* SPDX-License-Identifier: MIT *)

(** NJOY2016 GROUPR GENDF tape parser: parses per-temperature blocks via zero-copy SoA
    [Endf_record.tape], accumulates infinite-dilution scatter and P1 sums, and merges
    temperatures into one self-shielded [gendf_nuclide]. *)

open Atome_units
open Import
module F = Stdlib_upstream_compatible.Float_u
module E = Atome_error.Gendf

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

type sparse_entry =
  { dst : Group_idx.dst
  ; src : Group_idx.src
  ; value : float
  }

type csr_scatter =
  { n_rows : int
  ; n_cols : int
  ; indptr : int array
  ; indices : int array
  ; values : float array
  }

type gendf_temp_block =
  { mat : int
  ; za : int
  ; zai : Nuclide_id.t
  ; awr : float
  ; temp_k : Units.kelvin Units.qty
  ; sigma0_b : Units.barn Units.qty array
  ; energy_bounds_ev : Units.ev Units.qty array (** Descending E_0 > ... > E_G *)
  ; rx_by_mt : (int, float array) Hashtbl.t
  (** [N_s0 * G] P0 cross section indexed by atome group *)
  ; rx_p1_by_mt : (int, float array) Hashtbl.t
  (** [N_s0 * G] P1 cross section when NL >= 2 *)
  ; flux_by_mt : (int, float array) Hashtbl.t (** [N_s0 * G] scalar flux per MT *)
  ; p1_out_scatter : float array
  (** [N_s0 * G] non-fission P1 out-scatter sum across all MF=6 MTs *)
  ; scatter_inf_csr : csr_scatter array
  (** Infinite-dilution non-fission MF=6 scattering CSR per Legendre order *)
  ; fission_mat_dst : float array
  (** [G] flux-weighted MF=6/MT=18 secondary emission spectrum (fallback if IG=0 absent) *)
  ; fission_chi_dense : float array
  (** [G * G] dense MF=6/MT=18 secondary distribution [dst * G + src] (or empty) *)
  ; fission_chi_ig0 : (int, float array) Hashtbl.t
  (** iz -> [G] from MF=6/MT=18 IG=0 record *)
  ; delayed_lambda_s_inv : float array option
  (** [I_del] from MF=3/MT=455 or MF=5/MT=455 *)
  ; nu_delayed_by_family : (int, float array) Hashtbl.t
  (** iz -> [I_del * G] when MF=3/MT=455 has per-family data *)
  ; chi_delayed_by_family : float array option
  (** [I_del * G] normalized per family from MF=5/MT=455 *)
  ; chi_delayed_abundances : float array option
  (** [I_del] family weights if MF=5/MT=455 spectra were weighted *)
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

(* - internal helpers section - *)

let[@cold] err_endf e : ('a, E.t) result = Error (E.Endf_error e)
let[@cold] err_invalid_nz ~nz ~mat : ('a, E.t) result = Error (E.Invalid_nz { nz; mat })

let[@cold] err_invalid_ntw ~ntw ~mat : ('a, E.t) result =
  Error (E.Invalid_ntw { ntw; mat })
;;

let[@cold] err_invalid_ngn ~ngn ~mat : ('a, E.t) result =
  Error (E.Invalid_ngn { ngn; mat })
;;

let[@cold] err_short_mf1_mt451_list ~len ~ntw ~nz ~ngn : ('a, E.t) result =
  Error (E.Short_mf1_mt451_list { len; ntw; nz; ngn })
;;

let[@zero_alloc] is_fission_mt mt = mt = 18 || mt = 19 || mt = 20 || mt = 21 || mt = 38

let[@zero_alloc] njoy_to_atome_group ~ng ~ig_njoy =
  (* NJOY indexes 1 (lowest energy) .. NG (highest energy). Atome indexes 0 (fastest) ..
     G-1 (slowest). *)
  ng - ig_njoy
;;

let[@zero_alloc] index_of_max_sigma0 arr =
  let mutable best = 0 in
  for i = 1 to Array.length arr - 1 do
    if Units.to_float arr.(i) > Units.to_float arr.(best) then best <- i
  done;
  best
;;

(** Read MF=1/MT=451 LIST record while skipping the first [ntw] title words, which in
    NJOY2016 GROUPR output may hold Hollerith text or dummy floats. *)
let read_mt451_list_tape ~ntw (tape : Endf_record.tape) (idx : int)
  : (Endf_record.list_rec * int, E.t) result
  =
  match Endf_record.read_list_tape ~skip_first:ntw tape idx with
  | Ok _ as ok -> ok
  | Error e -> err_endf e
;;

(** Builds an empty [ng x ng] CSR matrix; when [keep_diag = true] pre-allocates zero
    diagonal entries so downstream GROUPR closure checks always see a diagonal slot. *)
let empty_csr ~ng ~keep_diag : csr_scatter =
  if keep_diag
  then
    { n_rows = ng
    ; n_cols = ng
    ; indptr = Array.init (ng + 1) (fun i -> i)
    ; indices = Array.init ng (fun i -> i)
    ; values = Array.make ng 0.0
    }
  else
    { n_rows = ng
    ; n_cols = ng
    ; indptr = Array.make (ng + 1) 0
    ; indices = [||]
    ; values = [||]
    }
;;

(** Converts row-major [dense] (row = dst, col = src) to CSR in two passes (count, then
    fill) whose only allocations are the three CSR arrays, omitting zeros unless
    [keep_diag && dst = src]. *)
let csr_of_dense ~ng ~keep_diag (dense : float array) : csr_scatter =
  let indptr = Array.make (ng + 1) 0 in
  let mutable nnz = 0 in
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: [dense] has length [ng * ng], [indptr] has length [ng + 1], and
     [indices]/[values] are sized to exact pass-1 [nnz], so every [dst], [src], and [pos]
     stays strictly in bounds. *)
  for dst = 0 to ng - 1 do
    Array.unsafe_set indptr dst nnz;
    let row = dst * ng in
    for src = 0 to ng - 1 do
      let v = Array.unsafe_get dense (row + src) in
      if v <> 0.0 || (keep_diag && dst = src) then nnz <- nnz + 1
    done
  done;
  Array.unsafe_set indptr ng nnz;
  let indices = Array.make nnz 0 in
  let values = Array.make nnz 0.0 in
  let mutable pos = 0 in
  for dst = 0 to ng - 1 do
    let row = dst * ng in
    for src = 0 to ng - 1 do
      let v = Array.unsafe_get dense (row + src) in
      if v <> 0.0 || (keep_diag && dst = src)
      then (
        Array.unsafe_set indices pos src;
        Array.unsafe_set values pos v;
        pos <- pos + 1)
    done
  done;
  (* -------------------------------- UNSAFE -------------------------------- *)
  { n_rows = ng; n_cols = ng; indptr; indices; values }
;;

(** Linear index in NJOY GROUPR LIST payload: [((slot * nz_sec + iz) * nl) + il]. *)
let[@inline] [@zero_alloc] idx_flat ~nl ~nz_sec ~il ~iz ~slot =
  (((slot * nz_sec) + iz) * nl) + il
;;

(** Writes group [at_g] into flat [[iz * ngn + at_g]]; broadcasts to all [nz] background
    cross sections when NJOY stored an infinite-dilution-only section ([nz_sec = 1]). *)
let[@inline] [@zero_alloc] fill_iz_group ~nz ~ngn ~nz_sec arr iz_src at_g v =
  (* -------------------------------- UNSAFE -------------------------------- *)
  (* SAFETY: Caller guarantees [Array.length arr = nz * ngn] and [0 <= at_g < ngn]; the
     loop and [iz_src < nz] guard enforce [0 <= iz * ngn + at_g < nz * ngn]. *)
  let () =
    if nz_sec = 1 && nz > 1
    then
      for iz = 0 to nz - 1 do
        Array.unsafe_set arr ((iz * ngn) + at_g) v
      done
    else if iz_src < nz
    then Array.unsafe_set arr ((iz_src * ngn) + at_g) v
  in
  (* -------------------------------- UNSAFE -------------------------------- *)
  ()
;;

(** Parses one MF=1/MT=451 GENDF temperature block starting at card [start_i].
    Optimization: reuses a single growable [list_buf] across every LIST record via
    [read_list_tape_reuse] (avoiding per-record [float array] allocations) and compacts
    dense scatter matrices to CSR only when [keep_scatter_if mat temp_k] selects it. *)
let parse_temp_block_tape
  ?(keep_scatter_if = fun _ _ -> true)
  (tape : Endf_record.tape)
  (start_i : int)
  : (gendf_temp_block * int, E.t) result
  =
  let n = Endf_record.tape_length tape in
  let mutable list_buf = Array.make 64 0.0 in
  match Endf_record.parse_cont_tape tape start_i with
  | Error e -> err_endf e
  | Ok head ->
    let za = int_of_float (Float.round head.c1) in
    let mat = head.mat in
    (* NJOY2016 groupr.f90 MF=1/MT=451 HEAD: C1=ZA, C2=AWR, L2=NZ, N1=-1, N2=NTW *)
    let nz = head.l2 in
    let ntw = head.n2 in
    if nz <= 0
    then err_invalid_nz ~nz ~mat
    else if ntw < 0
    then err_invalid_ntw ~ntw ~mat
    else (
      match Endf_record.za_liso_to_nuclide_id ~za ~liso:0 with
      | Error e -> err_endf e
      | Ok zai ->
        (match read_mt451_list_tape ~ntw tape (start_i + 1) with
         | Error _ as e -> e
         | Ok (l_meta, mut_cursor) ->
           (* NJOY MF=1/MT=451 LIST: C1=TEMP, C2=0, L1=NGN, L2=NGG, N1=NW, N2=0.
             data: title[0..NTW), sigma0[NTW..NTW+NZ), EGN[NTW+NZ..NTW+NZ+NGN+1) ascending,
             followed by EGG[..NGG+1] or 1 zero word when NGG=0. *)
           let temp_k = l_meta.head.c1 in
           let ngn = l_meta.head.l1 in
           if ngn <= 0
           then err_invalid_ngn ~ngn ~mat
           else if Array.length l_meta.values < ntw + nz + ngn + 1
           then err_short_mf1_mt451_list ~len:(Array.length l_meta.values) ~ntw ~nz ~ngn
           else (
             let sigma0_b =
               Array.init nz (fun iz -> Units.barn l_meta.values.(ntw + iz))
             in
             let iz_inf_blk = index_of_max_sigma0 sigma0_b in
             let egn_asc = Array.init (ngn + 1) (fun k -> l_meta.values.(ntw + nz + k)) in
             let energy_bounds_ev =
               Array.init (ngn + 1) (fun k -> Units.ev egn_asc.(ngn - k))
             in
             let rx_by_mt = Hashtbl.create 16 in
             let rx_p1_by_mt = Hashtbl.create 8 in
             let flux_by_mt = Hashtbl.create 16 in
             let p1_out_scatter = Array.make (nz * ngn) 0.0 in
             let fission_mat_dst = Array.make ngn 0.0 in
             let mutable fission_chi_dense : float array = [||] in
             let keep_scatter = keep_scatter_if mat temp_k in
             (* Dense infinite-dilution non-fission scatter accumulators [l -> ngn*ngn],
                allocated lazily on the lowest-temperature block and compacted to CSR at
                block end. *)
             let mutable dense_inf : float array array = [||] in
             let fission_chi_ig0 = Hashtbl.create 4 in
             let nu_delayed_by_family = Hashtbl.create 4 in
             let mutable delayed_lambda = None in
             let mutable chi_delayed = None in
             let mutable chi_delayed_abund = None in
             let mutable legendre_max = 0 in
             let mutable cursor = mut_cursor in
             let mutable scan_err = None in
             let mutable block_done = false in
             while Option.is_none scan_err && (not block_done) && cursor < n do
               let c_mat = tape.mat.(cursor) in
               let c_mf = tape.mf.(cursor) in
               let c_mt = tape.mt.(cursor) in
               if c_mat <> mat || (c_mf = 1 && c_mt = 451)
               then block_done <- true
               else if c_mt = 0 || c_mf = 0
               then cursor <- cursor + 1
               else if c_mf = 3
               then (
                 match Endf_record.parse_cont_tape tape cursor with
                 | Error e -> scan_err <- Some (E.Endf_error e)
                 | Ok h3 ->
                   (* NJOY2016 groupr.f90 section HEAD: L1=NL, L2=NZ, N1=LRFLAG, N2=NGI *)
                   let nl = h3.l1 in
                   let nz3 = h3.l2 in
                   if nl <= 0 || nz3 <= 0
                   then
                     scan_err
                     <- Some
                          (E.Invalid_section_head { mf = 3; mt = c_mt; nl; nz = nz3; mat })
                   else (
                     let mt = c_mt in
                     let rx_arr = Array.make (nz * ngn) 0.0 in
                     let fl_arr = Array.make (nz * ngn) 0.0 in
                     let rx_p1_arr =
                       if nl >= 2 then Some (Array.make (nz * ngn) 0.0) else None
                     in
                     let nu_fam_tmp =
                       if mt = 455 && nl > 1
                       then Some (Array.make (nl * nz * ngn) 0.0)
                       else None
                     in
                     let lam_tmp =
                       if mt = 455 && nl > 1 then Some (Array.make nl 0.0) else None
                     in
                     let fam_nonzero =
                       if mt = 455 && nl > 1 then Array.make nl false else [||]
                     in
                     let mutable j = cursor + 1 in
                     while
                       Option.is_none scan_err
                       && j < n
                       && tape.mat.(j) = mat
                       && tape.mf.(j) = 3
                       && tape.mt.(j) = mt
                     do
                       match Endf_record.read_list_tape_reuse ~buf:list_buf tape j with
                       | Error e -> scan_err <- Some (E.Endf_error e)
                       | Ok (lr_head, lr_values, _n1, next_j) ->
                         list_buf <- lr_values;
                         let ng2 = lr_head.l1 in
                         let ig = lr_head.n2 in
                         let at_g = njoy_to_atome_group ~ng:ngn ~ig_njoy:ig in
                         if at_g >= 0 && at_g < ngn && lr_head.n1 >= nl * nz3 * ng2
                         then
                           if mt = 452 || mt = 455 || mt = 456
                           then
                             (* NJOY2016 GROUPR MT452/455/456 write 3 slots:
                                [flux/dntc, nu, sig_f]. *)
                             if ng2 < 3
                             then scan_err <- Some (E.Invalid_mf3_fission_ng2 { mt; ng2 })
                             else
                               for iz = 0 to nz3 - 1 do
                                 if mt = 455
                                 then (
                                   (match lam_tmp with
                                    | Some larr ->
                                      for il = 0 to nl - 1 do
                                        let dntc =
                                          lr_values.(idx_flat
                                                       ~nl
                                                       ~nz_sec:nz3
                                                       ~il
                                                       ~iz
                                                       ~slot:0)
                                        in
                                        if dntc > 0.0 then larr.(il) <- dntc
                                      done
                                    | None -> ());
                                   let sig_f0 =
                                     lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:2)
                                   in
                                   let mutable nu_tot = 0.0 in
                                   for il = 0 to nl - 1 do
                                     let nu_il =
                                       lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il ~iz ~slot:1)
                                     in
                                     nu_tot <- nu_tot +. nu_il;
                                     match nu_fam_tmp with
                                     | Some farr ->
                                       if Float.abs nu_il > 0.0
                                       then fam_nonzero.(il) <- true;
                                       if nz3 = 1 && nz > 1
                                       then
                                         for zd = 0 to nz - 1 do
                                           farr.((((zd * nl) + il) * ngn) + at_g) <- nu_il
                                         done
                                       else if iz < nz
                                       then
                                         farr.((((iz * nl) + il) * ngn) + at_g) <- nu_il
                                     | None -> ()
                                   done;
                                   fill_iz_group
                                     ~nz
                                     ~ngn
                                     ~nz_sec:nz3
                                     fl_arr
                                     iz
                                     at_g
                                     sig_f0;
                                   fill_iz_group
                                     ~nz
                                     ~ngn
                                     ~nz_sec:nz3
                                     rx_arr
                                     iz
                                     at_g
                                     nu_tot)
                                 else (
                                   let flux =
                                     lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:0)
                                   in
                                   let nu =
                                     lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:1)
                                   in
                                   fill_iz_group ~nz ~ngn ~nz_sec:nz3 fl_arr iz at_g flux;
                                   fill_iz_group ~nz ~ngn ~nz_sec:nz3 rx_arr iz at_g nu)
                               done
                           else if ng2 >= 2
                           then
                             for iz = 0 to nz3 - 1 do
                               let fl0 =
                                 lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:0)
                               in
                               let rx0 =
                                 lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:1)
                               in
                               fill_iz_group ~nz ~ngn ~nz_sec:nz3 fl_arr iz at_g fl0;
                               fill_iz_group ~nz ~ngn ~nz_sec:nz3 rx_arr iz at_g rx0;
                               match rx_p1_arr with
                               | Some p1 ->
                                 let rx1 =
                                   lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il:1 ~iz ~slot:1)
                                 in
                                 fill_iz_group ~nz ~ngn ~nz_sec:nz3 p1 iz at_g rx1
                               | None -> ()
                             done;
                         j <- next_j
                     done;
                     if Option.is_none scan_err
                     then (
                       Hashtbl.replace rx_by_mt mt rx_arr;
                       Hashtbl.replace flux_by_mt mt fl_arr;
                       (match rx_p1_arr with
                        | Some p1 -> Hashtbl.replace rx_p1_by_mt mt p1
                        | None -> ());
                       (match lam_tmp with
                        | Some larr when Array.exists (fun v -> v > 0.0) larr ->
                          if Option.is_none delayed_lambda
                          then delayed_lambda <- Some larr
                        | _ -> ());
                       (match nu_fam_tmp with
                        | Some farr ->
                          let n_nz_fam =
                            Array.fold_left
                              (fun c b -> if b then c + 1 else c)
                              0
                              fam_nonzero
                          in
                          if n_nz_fam > 1
                          then
                            for iz = 0 to nz - 1 do
                              let slice = Array.sub farr (iz * nl * ngn) (nl * ngn) in
                              Hashtbl.replace nu_delayed_by_family iz slice
                            done
                        | None -> ());
                       cursor <- j)))
               else if c_mf = 5 && c_mt = 455
               then (
                 (* NJOY2016 MF=5/MT=455 delayed-neutron spectra: HEAD L1=NL (families),
                    L2=NZ, N2=NGI. LIST slot 0 = LAMBDA(NL) [s^-1], slot k >= 1 = CHID(NL,
                    ig2) for ig2 = ig2lo + k - 1 (when ig2lo > 0). *)
                 match Endf_record.parse_cont_tape tape cursor with
                 | Error e -> scan_err <- Some (E.Endf_error e)
                 | Ok h5 ->
                   let nl = h5.l1 in
                   let nz5 = h5.l2 in
                   if nl <= 0 || nz5 <= 0
                   then
                     scan_err
                     <- Some
                          (E.Invalid_section_head { mf = 5; mt = 455; nl; nz = nz5; mat })
                   else (
                     let lambdas = Array.make nl 0.0 in
                     let chid_raw = Array.make (nl * ngn) 0.0 in
                     let mutable j = cursor + 1 in
                     while
                       Option.is_none scan_err
                       && j < n
                       && tape.mat.(j) = mat
                       && tape.mf.(j) = 5
                       && tape.mt.(j) = 455
                     do
                       match Endf_record.read_list_tape_reuse ~buf:list_buf tape j with
                       | Error e -> scan_err <- Some (E.Endf_error e)
                       | Ok (lr_head, lr_values, _n1, next_j) ->
                         list_buf <- lr_values;
                         let ng2 = lr_head.l1 in
                         let ig2lo = lr_head.l2 in
                         if ng2 >= 2 && lr_head.n1 >= nl * nz5 * ng2
                         then
                           for il = 0 to nl - 1 do
                             let lam =
                               lr_values.(idx_flat ~nl ~nz_sec:nz5 ~il ~iz:0 ~slot:0)
                             in
                             if lam > 0.0 then lambdas.(il) <- lam;
                             for k = 1 to ng2 - 1 do
                               let ig2 = if ig2lo > 0 then ig2lo + k - 1 else k in
                               if ig2 >= 1 && ig2 <= ngn
                               then (
                                 let dst_i = njoy_to_atome_group ~ng:ngn ~ig_njoy:ig2 in
                                 let v =
                                   lr_values.(idx_flat ~nl ~nz_sec:nz5 ~il ~iz:0 ~slot:k)
                                 in
                                 chid_raw.((il * ngn) + dst_i)
                                 <- chid_raw.((il * ngn) + dst_i) +. v)
                             done
                           done;
                         j <- next_j
                     done;
                     if Option.is_none scan_err
                     then (
                       let row_sums =
                         Array.init nl (fun il ->
                           let mutable acc = 0.0 in
                           for g = 0 to ngn - 1 do
                             acc <- acc +. chid_raw.((il * ngn) + g)
                           done;
                           acc)
                       in
                       let total_sum = Array.fold_left ( +. ) 0.0 row_sums in
                       if nl > 1
                          && Float.abs (total_sum -. 1.0) < 0.05
                          && Array.for_all (fun s -> s < 0.9) row_sums
                       then
                         chi_delayed_abund
                         <- Some (Array.map (fun s -> s /. total_sum) row_sums);
                       let chid_norm = Array.make (nl * ngn) 0.0 in
                       for il = 0 to nl - 1 do
                         let rs = row_sums.(il) in
                         if rs > 0.0
                         then
                           for g = 0 to ngn - 1 do
                             chid_norm.((il * ngn) + g) <- chid_raw.((il * ngn) + g) /. rs
                           done
                       done;
                       chi_delayed <- Some chid_norm;
                       if Array.exists (fun v -> v > 0.0) lambdas
                       then delayed_lambda <- Some lambdas;
                       cursor <- j)))
               else if c_mf = 6
               then (
                 match Endf_record.parse_cont_tape tape cursor with
                 | Error e -> scan_err <- Some (E.Endf_error e)
                 | Ok h6 ->
                   (* NJOY2016 groupr.f90 section HEAD: L1=NL, L2=NZ, N1=LRFLAG, N2=NGI *)
                   let nl = h6.l1 in
                   let nz6 = h6.l2 in
                   if nl <= 0 || nz6 <= 0
                   then
                     scan_err
                     <- Some
                          (E.Invalid_section_head { mf = 6; mt = c_mt; nl; nz = nz6; mat })
                   else (
                     if nl - 1 > legendre_max then legendre_max <- nl - 1;
                     let mt = c_mt in
                     let fl6_arr =
                       match Hashtbl.find_opt flux_by_mt mt with
                       | Some a -> a
                       | None -> Array.make (nz * ngn) 0.0
                     in
                     let flux_mt1 =
                       if mt = 18 then Hashtbl.find_opt flux_by_mt 1 else None
                     in
                     let is_fiss_mt = is_fission_mt mt in
                     let n_iz = if nz6 = 1 && nz > 1 then nz else min nz nz6 in
                     let mutable j = cursor + 1 in
                     while
                       Option.is_none scan_err
                       && j < n
                       && tape.mat.(j) = mat
                       && tape.mf.(j) = 6
                       && tape.mt.(j) = mt
                     do
                       match Endf_record.read_list_tape_reuse ~buf:list_buf tape j with
                       | Error e -> scan_err <- Some (E.Endf_error e)
                       | Ok (lr_head, lr_values, _n1, next_j) ->
                         list_buf <- lr_values;
                         let ng2 = lr_head.l1 in
                         let ig2lo = lr_head.l2 in
                         let ig = lr_head.n2 in
                         if ng2 > 0 && lr_head.n1 >= nl * nz6 * ng2
                         then
                           if mt = 18 && ig = 0
                           then
                             (* NJOY2016 groupr.f90 label 460 (constant prompt fission
                                spectrum): no flux/dummy slot; slot k in [0..ng2-1] is
                                directly chi(ig2lo + k). *)
                             for iz_dst = 0 to n_iz - 1 do
                               let iz_src = if nz6 = 1 then 0 else iz_dst in
                               let chi_arr = Array.make ngn 0.0 in
                               for k = 0 to ng2 - 1 do
                                 let ig2 = if ig2lo > 0 then ig2lo + k else k + 1 in
                                 if ig2 >= 1 && ig2 <= ngn
                                 then (
                                   let dst_i = njoy_to_atome_group ~ng:ngn ~ig_njoy:ig2 in
                                   chi_arr.(dst_i)
                                   <- lr_values.(idx_flat
                                                   ~nl
                                                   ~nz_sec:nz6
                                                   ~il:0
                                                   ~iz:iz_src
                                                   ~slot:k))
                               done;
                               Hashtbl.replace fission_chi_ig0 iz_dst chi_arr
                             done
                           else if mt = 18 && ig >= 1 && ig2lo = 0
                           then (
                             let src_i = njoy_to_atome_group ~ng:ngn ~ig_njoy:ig in
                             if src_i >= 0 && src_i < ngn && ng2 >= 1
                             then
                               for iz_dst = 0 to n_iz - 1 do
                                 let iz_src = if nz6 = 1 then 0 else iz_dst in
                                 let fl =
                                   lr_values.(idx_flat
                                                ~nl
                                                ~nz_sec:nz6
                                                ~il:0
                                                ~iz:iz_src
                                                ~slot:0)
                                 in
                                 fl6_arr.((iz_dst * ngn) + src_i) <- fl
                               done)
                           else (
                             (* Slot 0 is flux; slot k >= 1 is secondary group ig2 =
                                ig2lo + k - 1 (when ig2lo > 0). *)
                             let src_i = njoy_to_atome_group ~ng:ngn ~ig_njoy:ig in
                             if src_i >= 0 && src_i < ngn
                             then
                               for iz_dst = 0 to n_iz - 1 do
                                 let iz_src = if nz6 = 1 then 0 else iz_dst in
                                 let fl =
                                   lr_values.(idx_flat
                                                ~nl
                                                ~nz_sec:nz6
                                                ~il:0
                                                ~iz:iz_src
                                                ~slot:0)
                                 in
                                 fl6_arr.((iz_dst * ngn) + src_i) <- fl;
                                 let fiss_w =
                                   if mt = 18 && iz_dst = iz_inf_blk
                                   then
                                     if fl > 0.0
                                     then fl
                                     else (
                                       match flux_mt1 with
                                       | Some a ->
                                         let p1 = a.((iz_inf_blk * ngn) + src_i) in
                                         if p1 > 0.0 then p1 else 1.0
                                       | None -> 1.0)
                                   else 0.0
                                 in
                                 for il = 0 to nl - 1 do
                                   let want_p1 = il = 1 && not is_fiss_mt in
                                   let want_inf =
                                     keep_scatter && iz_dst = iz_inf_blk && not is_fiss_mt
                                   in
                                   let want_fiss =
                                     mt = 18 && il = 0 && iz_dst = iz_inf_blk
                                   in
                                   if want_p1 || want_inf || want_fiss
                                   then (
                                     let dense_l =
                                       if want_inf
                                       then (
                                         if il >= Array.length dense_inf
                                         then (
                                           let cur = dense_inf in
                                           let next =
                                             Array.init (il + 1) (fun i ->
                                               if i < Array.length cur
                                               then cur.(i)
                                               else Array.make (ngn * ngn) 0.0)
                                           in
                                           dense_inf <- next);
                                         dense_inf.(il))
                                       else [||]
                                     in
                                     let p1_idx = (iz_dst * ngn) + src_i in
                                     for k = 1 to ng2 - 1 do
                                       let ig2 = if ig2lo > 0 then ig2lo + k - 1 else k in
                                       if ig2 >= 1 && ig2 <= ngn
                                       then (
                                         let dst_i =
                                           njoy_to_atome_group ~ng:ngn ~ig_njoy:ig2
                                         in
                                         let v =
                                           lr_values.(idx_flat
                                                        ~nl
                                                        ~nz_sec:nz6
                                                        ~il
                                                        ~iz:iz_src
                                                        ~slot:k)
                                         in
                                         if v <> 0.0
                                         then (
                                           if want_p1
                                           then
                                             p1_out_scatter.(p1_idx)
                                             <- p1_out_scatter.(p1_idx) +. v;
                                           if want_inf
                                           then (
                                             let idx = (dst_i * ngn) + src_i in
                                             dense_l.(idx) <- dense_l.(idx) +. v);
                                           if want_fiss
                                           then (
                                             fission_mat_dst.(dst_i)
                                             <- fission_mat_dst.(dst_i) +. (v *. fiss_w);
                                             if Array.length fission_chi_dense
                                                <> ngn * ngn
                                             then
                                               fission_chi_dense
                                               <- Array.make (ngn * ngn) 0.0;
                                             let idx = (dst_i * ngn) + src_i in
                                             fission_chi_dense.(idx)
                                             <- fission_chi_dense.(idx) +. v)))
                                     done)
                                 done
                               done);
                         j <- next_j
                     done;
                     if Option.is_none scan_err
                     then (
                       if not (Hashtbl.mem flux_by_mt mt)
                       then Hashtbl.replace flux_by_mt mt fl6_arr;
                       cursor <- j)))
               else
                 (* Skip unhandled MF (e.g., photon production MF=16). *)
                 cursor <- cursor + 1
             done;
             match scan_err with
             | Some e -> Error e
             | None ->
               let scatter_inf_csr =
                 if keep_scatter
                 then (
                   let n_l = legendre_max + 1 in
                   let cur = dense_inf in
                   let res =
                     Array.init n_l (fun l ->
                       if l < Array.length cur
                       then csr_of_dense ~ng:ngn ~keep_diag:(l = 0) cur.(l)
                       else empty_csr ~ng:ngn ~keep_diag:(l = 0))
                   in
                   dense_inf <- [||];
                   res)
                 else [||]
               in
               Ok
                 ( { mat
                   ; za
                   ; zai
                   ; awr = head.c2
                   ; temp_k = Units.kelvin temp_k
                   ; sigma0_b
                   ; energy_bounds_ev
                   ; rx_by_mt
                   ; rx_p1_by_mt
                   ; flux_by_mt
                   ; p1_out_scatter
                   ; scatter_inf_csr
                   ; fission_mat_dst
                   ; fission_chi_dense
                   ; fission_chi_ig0
                   ; delayed_lambda_s_inv = delayed_lambda
                   ; nu_delayed_by_family
                   ; chi_delayed_by_family = chi_delayed
                   ; chi_delayed_abundances = chi_delayed_abund
                   ; legendre_max
                   }
                 , cursor ))))
;;

(* - functions section - *)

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
               let raw = sorted.(0).fission_chi_dense in
               if Array.length raw <> ng * ng
               then None
               else (
                 let norm = Array.make (ng * ng) 0.0 in
                 let mutable any_col = false in
                 for src = 0 to ng - 1 do
                   let mutable col_sum = 0.0 in
                   for dst = 0 to ng - 1 do
                     let v = Float.max 0.0 raw.((dst * ng) + src) in
                     col_sum <- col_sum +. v
                   done;
                   if col_sum > 0.0
                   then (
                     any_col <- true;
                     let inv = 1.0 /. col_sum in
                     for dst = 0 to ng - 1 do
                       let v = Float.max 0.0 raw.((dst * ng) + src) in
                       if v > 0.0 then norm.((dst * ng) + src) <- v *. inv
                     done)
                 done;
                 if any_col then Some (csr_of_dense ~ng ~keep_diag:false norm) else None)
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
  match Endf_record.read_tape s with
  | Error e -> err_endf e
  | Ok tape ->
    let n = Endf_record.tape_length tape in
    let min_temp_by_mat = Hashtbl.create 16 in
    let keep_scatter_if mat temp_k =
      match Hashtbl.find_opt min_temp_by_mat mat with
      | None -> true
      | Some t -> temp_k < t
    in
    let rec collect_blocks i tbl =
      if i >= n
      then Ok tbl
      else if tape.mf.(i) = 1 && tape.mt.(i) = 451 && tape.mat.(i) > 0
      then (
        match parse_temp_block_tape ~keep_scatter_if tape i with
        | Error _ as e -> e
        | Ok (blk, next_i) ->
          let key = blk.mat in
          let tk = Units.to_float blk.temp_k in
          (match Hashtbl.find_opt min_temp_by_mat key with
           | None -> Hashtbl.replace min_temp_by_mat key tk
           | Some t when tk < t -> Hashtbl.replace min_temp_by_mat key tk
           | Some _ -> ());
          let prev =
            match Hashtbl.find_opt tbl key with
            | Some l -> l
            | None -> []
          in
          Hashtbl.replace tbl key (blk :: prev);
          collect_blocks next_i tbl)
      else collect_blocks (i + 1) tbl
    in
    (match collect_blocks 0 (Hashtbl.create 16) with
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
       merge_all [] pairs)
;;

let parse_file ?(mat_liso = []) ?(log = Atome_log.noop) path =
  parse_string ~mat_liso ~log (Endf_record.read_file_string path)
;;
