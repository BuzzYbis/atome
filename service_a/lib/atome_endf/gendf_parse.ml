(* SPDX-License-Identifier: MIT *)

(** Internal NJOY2016 GROUPR per-temperature block parser for [Gendf]. *)

open Atome_units
open Gendf_csr
module E = Atome_error.Gendf

(* - types section - *)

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
  ; fission_chi_buckets : (int * float) list array
  (** [G] per-dst sparse MF=6/MT=18 secondary emission buckets (empty if absent) *)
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

(** Linear index in NJOY GROUPR LIST payload: [((slot * nz_sec + iz) * nl) + il]. *)
let[@inline] [@zero_alloc] idx_flat ~nl ~nz_sec ~il ~iz ~slot =
  (((slot * nz_sec) + iz) * nl) + il
;;

(** Writes group [at_g] into flat [[iz * ngn + at_g]]; broadcasts to all [nz] background
    cross sections when NJOY stored an infinite-dilution-only section ([nz_sec = 1]). *)
let[@inline] [@zero_alloc] fill_iz_group ~nz ~ngn ~nz_sec arr iz_src at_g v =
  if Array.length arr >= nz * ngn && at_g >= 0 && at_g < ngn
  then
    if (* ------------------------------- UNSAFE ------------------------------- *)
       (* SAFETY: Guard above guarantees [Array.length arr >= nz * ngn] and
          [0 <= at_g < ngn]; the loop and [iz_src < nz] guard enforce
          [0 <= iz * ngn + at_g < nz * ngn]. *)
       nz_sec = 1 && nz > 1
    then
      for iz = 0 to nz - 1 do
        Array.unsafe_set arr ((iz * ngn) + at_g) v
      done
    else if iz_src >= 0 && iz_src < nz
    then Array.unsafe_set arr ((iz_src * ngn) + at_g) v
;;

(* ------------------------------- UNSAFE ------------------------------- *)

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
             let mutable fission_chi_buckets : (int * float) list array = [||] in
             let keep_scatter = keep_scatter_if mat temp_k in
             (* Flat per-row infinite-dilution non-fission scatter buckets [l][dst],
                allocated lazily on the lowest-temperature block and compacted to CSR at
                block end without per-entry tuple/cons boxing. *)
             let mutable sparse_inf : row_bucket array array = [||] in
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
                     let keep_rx =
                       keep_scatter || mt = 1 || mt = 2 || mt = 18 || mt = 102
                     in
                     let rx_arr = if keep_rx then Array.make (nz * ngn) 0.0 else [||] in
                     let fl_arr =
                       if keep_scatter && mt = 1 then Array.make (nz * ngn) 0.0 else [||]
                     in
                     let rx_p1_arr =
                       if nl >= 2 && mt = 1
                       then Some (Array.make (nz * ngn) 0.0)
                       else None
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
                                   if Array.length fl_arr > 0
                                   then
                                     fill_iz_group
                                       ~nz
                                       ~ngn
                                       ~nz_sec:nz3
                                       fl_arr
                                       iz
                                       at_g
                                       sig_f0;
                                   if Array.length rx_arr > 0
                                   then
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
                                   if Array.length fl_arr > 0
                                   then
                                     fill_iz_group
                                       ~nz
                                       ~ngn
                                       ~nz_sec:nz3
                                       fl_arr
                                       iz
                                       at_g
                                       flux;
                                   if Array.length rx_arr > 0
                                   then
                                     fill_iz_group ~nz ~ngn ~nz_sec:nz3 rx_arr iz at_g nu)
                               done
                           else if ng2 >= 2 && Array.length rx_arr > 0
                           then
                             for iz = 0 to nz3 - 1 do
                               if Array.length fl_arr > 0
                               then (
                                 let fl0 =
                                   lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:0)
                                 in
                                 fill_iz_group ~nz ~ngn ~nz_sec:nz3 fl_arr iz at_g fl0);
                               let rx0 =
                                 lr_values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:1)
                               in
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
                       if Array.length rx_arr > 0 then Hashtbl.replace rx_by_mt mt rx_arr;
                       if Array.length fl_arr > 0
                       then Hashtbl.replace flux_by_mt mt fl_arr;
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
                     let flux_mt1 =
                       if keep_scatter && mt = 18
                       then Hashtbl.find_opt flux_by_mt 1
                       else None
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
                           then ()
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
                                 let fiss_w =
                                   if keep_scatter && mt = 18 && iz_dst = iz_inf_blk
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
                                     keep_scatter
                                     && mt = 18
                                     && il = 0
                                     && iz_dst = iz_inf_blk
                                   in
                                   if want_p1 || want_inf || want_fiss
                                   then (
                                     let buckets_l =
                                       if want_inf
                                       then (
                                         if il >= Array.length sparse_inf
                                         then (
                                           let cur = sparse_inf in
                                           let next =
                                             Array.init (il + 1) (fun i ->
                                               if i < Array.length cur
                                               then cur.(i)
                                               else
                                                 Array.init ngn (fun _ ->
                                                   make_row_bucket ()))
                                           in
                                           sparse_inf <- next);
                                         sparse_inf.(il))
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
                                           then push_row_bucket buckets_l.(dst_i) src_i v;
                                           if want_fiss
                                           then (
                                             fission_mat_dst.(dst_i)
                                             <- fission_mat_dst.(dst_i) +. (v *. fiss_w);
                                             if Array.length fission_chi_buckets <> ngn
                                             then fission_chi_buckets <- Array.make ngn [];
                                             fission_chi_buckets.(dst_i)
                                             <- (src_i, v) :: fission_chi_buckets.(dst_i))))
                                     done)
                                 done
                               done);
                         j <- next_j
                     done;
                     if Option.is_none scan_err then cursor <- j))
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
                   let cur = sparse_inf in
                   let res =
                     Array.init n_l (fun l ->
                       if l < Array.length cur
                       then csr_of_row_buckets ~ng:ngn ~keep_diag:(l = 0) cur.(l)
                       else empty_csr ~ng:ngn ~keep_diag:(l = 0))
                   in
                   sparse_inf <- [||];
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
                   ; fission_chi_buckets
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

let collect_blocks_from_string (s : string) =
  match Endf_record.read_tape s with
  | Error e -> err_endf e
  | Ok tape ->
    let n = Endf_record.tape_length tape in
    (* Pre-scan MF=1/MT=451 headers to find each MAT's minimum temperature up front so
       even descending-temperature GENDF tapes only allocate scatter CSRs for the lowest
       temperature block. *)
    let min_temp_by_mat = Hashtbl.create 16 in
    for i = 0 to n - 2 do
      if tape.mf.(i) = 1
         && tape.mt.(i) = 451
         && tape.mat.(i) > 0
         && (i = 0 || tape.mf.(i - 1) <> 1 || tape.mt.(i - 1) <> 451)
      then (
        match Endf_record.parse_cont_tape tape (i + 1) with
        | Ok l_head ->
          let mat = tape.mat.(i) in
          let tk = l_head.c1 in
          (match Hashtbl.find_opt min_temp_by_mat mat with
           | None -> Hashtbl.replace min_temp_by_mat mat tk
           | Some prev when tk < prev -> Hashtbl.replace min_temp_by_mat mat tk
           | Some _ -> ())
        | Error _ -> ())
    done;
    let keep_scatter_if mat temp_k =
      match Hashtbl.find_opt min_temp_by_mat mat with
      | None -> true
      | Some t -> temp_k <= t
    in
    let rec loop i tbl =
      if i >= n
      then Ok tbl
      else if tape.mf.(i) = 1 && tape.mt.(i) = 451 && tape.mat.(i) > 0
      then (
        match parse_temp_block_tape ~keep_scatter_if tape i with
        | Error _ as e -> e
        | Ok (blk, next_i) ->
          let key = blk.mat in
          let prev =
            match Hashtbl.find_opt tbl key with
            | Some l -> l
            | None -> []
          in
          Hashtbl.replace tbl key (blk :: prev);
          loop next_i tbl)
      else loop (i + 1) tbl
    in
    loop 0 (Hashtbl.create 16)
;;
