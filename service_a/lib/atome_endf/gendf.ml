open Atome_units

type scatter_entry =
  { l : int
  ; iz : int
  ; src : Group_idx.src
  ; dst : Group_idx.dst
  ; value : float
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
  ; scatter_by_mt : (int, scatter_entry list) Hashtbl.t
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

type sparse_entry =
  { dst : Group_idx.dst
  ; src : Group_idx.src
  ; value : float
  }

type gendf_nuclide =
  { zai : Nuclide_id.t
  ; atomic_mass_amu : float
  ; energy_bounds_ev : Units.ev Units.qty array
  ; temp_grid_k : Units.kelvin Units.qty array
  ; sigma0_grid_b : Units.barn Units.qty array
  ; sigma_inf : float array (** [N_rx * G], canonical rx_names order *)
  ; f_factors : float array (** [N_rx_ss * N_T * N_s0 * G], canonical rx_ss_names order *)
  ; scatter_l : sparse_entry list array (** len = legendre_max + 1 *)
  ; inv_vel_s_per_cm : float array option
  (** [G] from MT=259, converted from NJOY s/m to s/cm *)
  ; chi_prompt : float array (** [G] *)
  ; nu_prompt : float array (** [G] *)
  ; nu_delayed : float array (** [G] total delayed nu from MT=455 *)
  ; chi_delayed : float array
  (** [I_del * G] per-family delayed spectra from MF=5/MT=455 (empty if absent) *)
  ; delayed_lambda_s_inv : float array option
  (** [I_del] decay constants in s^-1 from MF=3 or MF=5 MT=455 *)
  ; nu_delayed_per_family : float array option
  (** [I_del * G] per-family delayed nu if available *)
  }

let rx_names =
  [| "total"
   ; "absorption"
   ; "capture"
   ; "fission"
   ; "n2n"
   ; "np"
   ; "nalpha"
   ; "nu_fission"
   ; "dest"
   ; "n3n"
  |]
;;

let is_fission_mt mt = mt = 18 || mt = 19 || mt = 20 || mt = 21 || mt = 38
let rx_ss_names = [| "total"; "capture"; "fission"; "elastic"; "p1_transport" |]

let njoy_to_atome_group ~ng ~ig_njoy =
  (* NJOY indexes 1 (lowest energy) .. NG (highest energy). Atome indexes 0 (fastest) ..
     G-1 (slowest). *)
  ng - ig_njoy
;;

(** Read MF=1/MT=451 LIST record while skipping the first [ntw] title words, which in
    NJOY2016 GROUPR output may hold Hollerith text or dummy floats. *)
let read_mt451_list ~ntw (cards : Endf_record.card array) (idx : int)
  : (Endf_record.list_rec * int, string) result
  =
  if idx < 0 || idx >= Array.length cards
  then Error "unexpected EOF reading MF=1/MT=451 LIST header"
  else (
    match Endf_record.parse_cont cards.(idx) with
    | Error _ as e -> e
    | Ok head ->
      let n1 = head.n1 in
      if n1 < 0
      then Error (Printf.sprintf "negative MF=1/MT=451 LIST NPL=%d" n1)
      else (
        let n_cards = (n1 + 5) / 6 in
        if idx + 1 + n_cards > Array.length cards
        then
          Error
            (Printf.sprintf
               "truncated MF=1/MT=451 LIST (need %d data cards, only %d left)"
               n_cards
               (Array.length cards - idx - 1))
        else (
          let values = Array.make n1 0.0 in
          let mutable err = None in
          let mutable k = 0 in
          for row = 0 to n_cards - 1 do
            if Option.is_none err
            then (
              let c = cards.(idx + 1 + row) in
              for col = 0 to 5 do
                if k < n1 && Option.is_none err
                then
                  if k < ntw
                  then k <- k + 1
                  else (
                    match
                      Endf_record.parse_endf_float_into
                        (Endf_record.card_field c col)
                        values
                        k
                    with
                    | None -> k <- k + 1
                    | Some msg -> err <- Some msg)
              done)
          done;
          match err with
          | Some msg -> Error msg
          | None -> Ok ({ Endf_record.head; values }, idx + 1 + n_cards))))
;;

let parse_temp_block (cards : Endf_record.card array) (start_i : int)
  : (gendf_temp_block * int, string) result
  =
  let n = Array.length cards in
  match Endf_record.parse_cont cards.(start_i) with
  | Error _ as e -> e
  | Ok head ->
    let za = int_of_float (Float.round head.c1) in
    let mat = head.mat in
    (* NJOY2016 groupr.f90 MF=1/MT=451 HEAD: C1=ZA, C2=AWR, L2=NZ, N1=-1, N2=NTW *)
    let nz = head.l2 in
    let ntw = head.n2 in
    if nz <= 0
    then Error (Printf.sprintf "invalid NZ=%d in GENDF MF=1/MT=451 HEAD (MAT=%d)" nz mat)
    else if ntw < 0
    then
      Error (Printf.sprintf "invalid NTW=%d in GENDF MF=1/MT=451 HEAD (MAT=%d)" ntw mat)
    else (
      match Endf_record.za_liso_to_nuclide_id ~za ~liso:0 with
      | Error _ as e -> e
      | Ok zai ->
        (match read_mt451_list ~ntw cards (start_i + 1) with
         | Error _ as e -> e
         | Ok (l_meta, mut_cursor) ->
           (* NJOY MF=1/MT=451 LIST: C1=TEMP, C2=0, L1=NGN, L2=NGG, N1=NW, N2=0.
             data: title[0..NTW), sigma0[NTW..NTW+NZ), EGN[NTW+NZ..NTW+NZ+NGN+1) ascending,
             followed by EGG[..NGG+1] or 1 zero word when NGG=0. *)
           let temp_k = l_meta.head.c1 in
           let ngn = l_meta.head.l1 in
           if ngn <= 0
           then Error (Printf.sprintf "invalid NGN=%d in GENDF MAT=%d" ngn mat)
           else if Array.length l_meta.values < ntw + nz + ngn + 1
           then
             Error
               (Printf.sprintf
                  "GENDF MF=1/MT=451 LIST length %d < ntw(%d)+nz(%d)+ngn(%d)+1"
                  (Array.length l_meta.values)
                  ntw
                  nz
                  ngn)
           else (
             let sigma0_b =
               Array.init nz (fun iz -> Units.barn l_meta.values.(ntw + iz))
             in
             let egn_asc = Array.init (ngn + 1) (fun k -> l_meta.values.(ntw + nz + k)) in
             let energy_bounds_ev =
               Array.init (ngn + 1) (fun k -> Units.ev egn_asc.(ngn - k))
             in
             let rx_by_mt = Hashtbl.create 16 in
             let rx_p1_by_mt = Hashtbl.create 8 in
             let flux_by_mt = Hashtbl.create 16 in
             let scatter_by_mt = Hashtbl.create 16 in
             let fission_chi_ig0 = Hashtbl.create 4 in
             let nu_delayed_by_family = Hashtbl.create 4 in
             let delayed_lambda_ref = ref None in
             let chi_delayed_ref = ref None in
             let chi_delayed_abund_ref = ref None in
             let legendre_max = ref 0 in
             let idx_flat ~nl ~nz_sec ~il ~iz ~slot =
               (((slot * nz_sec) + iz) * nl) + il
             in
             let fill_iz_group ~nz_sec arr iz_src at_g v =
               if nz_sec = 1 && nz > 1
               then
                 for iz = 0 to nz - 1 do
                   arr.((iz * ngn) + at_g) <- v
                 done
               else if iz_src < nz
               then arr.((iz_src * ngn) + at_g) <- v
             in
             let iter_iz ~nz_sec f =
               if nz_sec = 1 && nz > 1
               then
                 for iz_dst = 0 to nz - 1 do
                   f ~iz_src:0 ~iz_dst
                 done
               else
                 for iz = 0 to min nz nz_sec - 1 do
                   f ~iz_src:iz ~iz_dst:iz
                 done
             in
             let rec scan_section cursor =
               if cursor >= n
               then Ok cursor
               else (
                 let c = cards.(cursor) in
                 if c.mat <> mat || (c.mf = 1 && c.mt = 451)
                 then Ok cursor
                 else if c.mt = 0 || c.mf = 0
                 then scan_section (cursor + 1)
                 else if c.mf = 3
                 then (
                   match Endf_record.parse_cont c with
                   | Error _ as e -> e
                   | Ok h3 ->
                     (* NJOY2016 groupr.f90 section HEAD: L1=NL, L2=NZ, N1=LRFLAG, N2=NGI *)
                     let nl = h3.l1 in
                     let nz3 = h3.l2 in
                     if nl <= 0 || nz3 <= 0
                     then
                       Error
                         (Printf.sprintf
                            "invalid MF=3/MT=%d HEAD NL=%d NZ=%d (MAT=%d)"
                            c.mt
                            nl
                            nz3
                            mat)
                     else (
                       let mt = c.mt in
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
                       let rec read_groups j =
                         if j >= n
                         then Ok j
                         else if cards.(j).mat <> mat
                                 || cards.(j).mf <> 3
                                 || cards.(j).mt <> mt
                         then Ok j
                         else (
                           match Endf_record.read_list cards j with
                           | Error _ as e -> e
                           | Ok (lr, next_j) ->
                             let ng2 = lr.head.l1 in
                             let ig = lr.head.n2 in
                             let at_g = njoy_to_atome_group ~ng:ngn ~ig_njoy:ig in
                             if at_g >= 0 && at_g < ngn && lr.head.n1 >= nl * nz3 * ng2
                             then
                               if mt = 452 || mt = 455 || mt = 456
                               then
                                 (* NJOY MT452/455/456 write 3 slots:
                                    [flux/dntc, numerator, denominator] *)
                                 if ng2 < 3
                                 then
                                   Error
                                     (Printf.sprintf
                                        "MF=3/MT=%d expected >= 3 slots (flux, num, \
                                         denom), got NG2=%d"
                                        mt
                                        ng2)
                                 else (
                                   for iz = 0 to nz3 - 1 do
                                     if mt = 455
                                     then (
                                       (match lam_tmp with
                                        | Some larr ->
                                          for il = 0 to nl - 1 do
                                            let dntc =
                                              lr.values.(idx_flat
                                                           ~nl
                                                           ~nz_sec:nz3
                                                           ~il
                                                           ~iz
                                                           ~slot:0)
                                            in
                                            if dntc > 0.0 then larr.(il) <- dntc
                                          done
                                        | None -> ());
                                       let den0 =
                                         lr.values.(idx_flat
                                                      ~nl
                                                      ~nz_sec:nz3
                                                      ~il:0
                                                      ~iz
                                                      ~slot:2)
                                       in
                                       let nu_tot = ref 0.0 in
                                       for il = 0 to nl - 1 do
                                         let num =
                                           lr.values.(idx_flat
                                                        ~nl
                                                        ~nz_sec:nz3
                                                        ~il
                                                        ~iz
                                                        ~slot:1)
                                         in
                                         let den_il =
                                           lr.values.(idx_flat
                                                        ~nl
                                                        ~nz_sec:nz3
                                                        ~il
                                                        ~iz
                                                        ~slot:2)
                                         in
                                         let den =
                                           if Float.abs den_il > 0.0 then den_il else den0
                                         in
                                         let nu_il =
                                           if Float.abs den > 0.0 then num /. den else 0.0
                                         in
                                         nu_tot := !nu_tot +. nu_il;
                                         match nu_fam_tmp with
                                         | Some farr ->
                                           if Float.abs nu_il > 0.0
                                           then fam_nonzero.(il) <- true;
                                           if nz3 = 1 && nz > 1
                                           then
                                             for zd = 0 to nz - 1 do
                                               farr.((((zd * nl) + il) * ngn) + at_g)
                                               <- nu_il
                                             done
                                           else if iz < nz
                                           then
                                             farr.((((iz * nl) + il) * ngn) + at_g)
                                             <- nu_il
                                         | None -> ()
                                       done;
                                       fill_iz_group ~nz_sec:nz3 fl_arr iz at_g den0;
                                       fill_iz_group ~nz_sec:nz3 rx_arr iz at_g !nu_tot)
                                     else (
                                       let flux =
                                         lr.values.(idx_flat
                                                      ~nl
                                                      ~nz_sec:nz3
                                                      ~il:0
                                                      ~iz
                                                      ~slot:0)
                                       in
                                       let num =
                                         lr.values.(idx_flat
                                                      ~nl
                                                      ~nz_sec:nz3
                                                      ~il:0
                                                      ~iz
                                                      ~slot:1)
                                       in
                                       let den =
                                         lr.values.(idx_flat
                                                      ~nl
                                                      ~nz_sec:nz3
                                                      ~il:0
                                                      ~iz
                                                      ~slot:2)
                                       in
                                       let nu =
                                         if Float.abs den > 0.0 then num /. den else 0.0
                                       in
                                       fill_iz_group ~nz_sec:nz3 fl_arr iz at_g flux;
                                       fill_iz_group ~nz_sec:nz3 rx_arr iz at_g nu)
                                   done;
                                   read_groups next_j)
                               else if ng2 >= 2
                               then (
                                 for iz = 0 to nz3 - 1 do
                                   let fl0 =
                                     lr.values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:0)
                                   in
                                   let rx0 =
                                     lr.values.(idx_flat ~nl ~nz_sec:nz3 ~il:0 ~iz ~slot:1)
                                   in
                                   fill_iz_group ~nz_sec:nz3 fl_arr iz at_g fl0;
                                   fill_iz_group ~nz_sec:nz3 rx_arr iz at_g rx0;
                                   match rx_p1_arr with
                                   | Some p1 ->
                                     let rx1 =
                                       lr.values.(idx_flat
                                                    ~nl
                                                    ~nz_sec:nz3
                                                    ~il:1
                                                    ~iz
                                                    ~slot:1)
                                     in
                                     fill_iz_group ~nz_sec:nz3 p1 iz at_g rx1
                                   | None -> ()
                                 done;
                                 read_groups next_j)
                               else read_groups next_j
                             else read_groups next_j)
                       in
                       match read_groups (cursor + 1) with
                       | Error _ as e -> e
                       | Ok next_c ->
                         Hashtbl.replace rx_by_mt mt rx_arr;
                         Hashtbl.replace flux_by_mt mt fl_arr;
                         (match rx_p1_arr with
                          | Some p1 -> Hashtbl.replace rx_p1_by_mt mt p1
                          | None -> ());
                         (match lam_tmp with
                          | Some larr when Array.exists (fun v -> v > 0.0) larr ->
                            if !delayed_lambda_ref = None
                            then delayed_lambda_ref := Some larr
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
                         scan_section next_c))
                 else if c.mf = 5 && c.mt = 455
                 then (
                   (* NJOY2016 MF=5/MT=455 delayed-neutron spectra: HEAD L1=NL (number of
                      delayed precursor families), L2=NZ, N2=NGI. LIST slot 0 = LAMBDA(NL)
                      [s^-1], slot k >= 1 = CHID(NL, ig2) for ig2 = ig2lo + k - 1 (when
                      ig2lo > 0). *)
                   match Endf_record.parse_cont c with
                   | Error _ as e -> e
                   | Ok h5 ->
                     let nl = h5.l1 in
                     let nz5 = h5.l2 in
                     if nl <= 0 || nz5 <= 0
                     then
                       Error
                         (Printf.sprintf
                            "invalid MF=5/MT=455 HEAD NL=%d NZ=%d (MAT=%d)"
                            nl
                            nz5
                            mat)
                     else (
                       let lambdas = Array.make nl 0.0 in
                       let chid_raw = Array.make (nl * ngn) 0.0 in
                       let rec read_delay_lists j =
                         if j >= n
                         then Ok j
                         else if cards.(j).mat <> mat
                                 || cards.(j).mf <> 5
                                 || cards.(j).mt <> 455
                         then Ok j
                         else (
                           match Endf_record.read_list cards j with
                           | Error _ as e -> e
                           | Ok (lr, next_j) ->
                             let ng2 = lr.head.l1 in
                             let ig2lo = lr.head.l2 in
                             if ng2 >= 2 && lr.head.n1 >= nl * nz5 * ng2
                             then
                               for il = 0 to nl - 1 do
                                 let lam =
                                   lr.values.(idx_flat ~nl ~nz_sec:nz5 ~il ~iz:0 ~slot:0)
                                 in
                                 if lam > 0.0 then lambdas.(il) <- lam;
                                 for k = 1 to ng2 - 1 do
                                   let ig2 = if ig2lo > 0 then ig2lo + k - 1 else k in
                                   if ig2 >= 1 && ig2 <= ngn
                                   then (
                                     let dst_i =
                                       njoy_to_atome_group ~ng:ngn ~ig_njoy:ig2
                                     in
                                     let v =
                                       lr.values.(idx_flat
                                                    ~nl
                                                    ~nz_sec:nz5
                                                    ~il
                                                    ~iz:0
                                                    ~slot:k)
                                     in
                                     chid_raw.((il * ngn) + dst_i)
                                     <- chid_raw.((il * ngn) + dst_i) +. v)
                                 done
                               done;
                             read_delay_lists next_j)
                       in
                       match read_delay_lists (cursor + 1) with
                       | Error _ as e -> e
                       | Ok next_c ->
                         let row_sums =
                           Array.init nl (fun il ->
                             let acc = ref 0.0 in
                             for g = 0 to ngn - 1 do
                               acc := !acc +. chid_raw.((il * ngn) + g)
                             done;
                             !acc)
                         in
                         let total_sum = Array.fold_left ( +. ) 0.0 row_sums in
                         if nl > 1
                            && Float.abs (total_sum -. 1.0) < 0.05
                            && Array.for_all (fun s -> s < 0.9) row_sums
                         then
                           chi_delayed_abund_ref
                           := Some (Array.map (fun s -> s /. total_sum) row_sums);
                         let chid_norm = Array.make (nl * ngn) 0.0 in
                         for il = 0 to nl - 1 do
                           let rs = row_sums.(il) in
                           if rs > 0.0
                           then
                             for g = 0 to ngn - 1 do
                               chid_norm.((il * ngn) + g)
                               <- chid_raw.((il * ngn) + g) /. rs
                             done
                         done;
                         chi_delayed_ref := Some chid_norm;
                         if Array.exists (fun v -> v > 0.0) lambdas
                         then delayed_lambda_ref := Some lambdas;
                         scan_section next_c))
                 else if c.mf = 6
                 then (
                   match Endf_record.parse_cont c with
                   | Error _ as e -> e
                   | Ok h6 ->
                     (* NJOY2016 groupr.f90 section HEAD: L1=NL, L2=NZ, N1=LRFLAG, N2=NGI *)
                     let nl = h6.l1 in
                     let nz6 = h6.l2 in
                     if nl <= 0 || nz6 <= 0
                     then
                       Error
                         (Printf.sprintf
                            "invalid MF=6/MT=%d HEAD NL=%d NZ=%d (MAT=%d)"
                            c.mt
                            nl
                            nz6
                            mat)
                     else (
                       if nl - 1 > !legendre_max then legendre_max := nl - 1;
                       let mt = c.mt in
                       let entries = ref [] in
                       let fl6_arr =
                         match Hashtbl.find_opt flux_by_mt mt with
                         | Some a -> a
                         | None -> Array.make (nz * ngn) 0.0
                       in
                       let rec read_bands j =
                         if j >= n
                         then Ok j
                         else if cards.(j).mat <> mat
                                 || cards.(j).mf <> 6
                                 || cards.(j).mt <> mt
                         then Ok j
                         else (
                           match Endf_record.read_list cards j with
                           | Error _ as e -> e
                           | Ok (lr, next_j) ->
                             let ng2 = lr.head.l1 in
                             let ig2lo = lr.head.l2 in
                             let ig = lr.head.n2 in
                             if ng2 > 0 && lr.head.n1 >= nl * nz6 * ng2
                             then
                               if mt = 18 && ig = 0
                               then
                                 (* NJOY MF=6/MT=18 IG=0 fission spectrum record: slot 0 =
                                    dummy/norm, slot k >= 1 = chi(ig2lo + k - 1) *)
                                 iter_iz ~nz_sec:nz6 (fun ~iz_src ~iz_dst ->
                                   let chi_arr = Array.make ngn 0.0 in
                                   for k = 1 to ng2 - 1 do
                                     let ig2 = if ig2lo > 0 then ig2lo + k - 1 else k in
                                     if ig2 >= 1 && ig2 <= ngn
                                     then (
                                       let dst_i =
                                         njoy_to_atome_group ~ng:ngn ~ig_njoy:ig2
                                       in
                                       chi_arr.(dst_i)
                                       <- lr.values.(idx_flat
                                                       ~nl
                                                       ~nz_sec:nz6
                                                       ~il:0
                                                       ~iz:iz_src
                                                       ~slot:k))
                                   done;
                                   Hashtbl.replace fission_chi_ig0 iz_dst chi_arr)
                               else if mt = 18 && ig >= 1 && ig2lo = 0
                               then (
                                 (* NJOY MF=6/MT=18 per-group IG2LO=0 record: [flux, ...] *)
                                 let src_i = njoy_to_atome_group ~ng:ngn ~ig_njoy:ig in
                                 if src_i >= 0 && src_i < ngn && ng2 >= 1
                                 then
                                   iter_iz ~nz_sec:nz6 (fun ~iz_src ~iz_dst ->
                                     let fl =
                                       lr.values.(idx_flat
                                                    ~nl
                                                    ~nz_sec:nz6
                                                    ~il:0
                                                    ~iz:iz_src
                                                    ~slot:0)
                                     in
                                     fl6_arr.((iz_dst * ngn) + src_i) <- fl))
                               else (
                                 (* Ordinary MF=6 scattering or full MF=6/MT=18 fission
                                    matrix: slot 0 (NJOY slot 1) is ALWAYS flux; slot k >=
                                    1 is secondary group ig2 = ig2lo + k - 1 (when ig2lo >
                                    0). *)
                                 let src_i = njoy_to_atome_group ~ng:ngn ~ig_njoy:ig in
                                 if src_i >= 0 && src_i < ngn
                                 then (
                                   let src = Group_idx.of_int_src src_i in
                                   iter_iz ~nz_sec:nz6 (fun ~iz_src ~iz_dst ->
                                     let fl =
                                       lr.values.(idx_flat
                                                    ~nl
                                                    ~nz_sec:nz6
                                                    ~il:0
                                                    ~iz:iz_src
                                                    ~slot:0)
                                     in
                                     fl6_arr.((iz_dst * ngn) + src_i) <- fl;
                                     for il = 0 to nl - 1 do
                                       for k = 1 to ng2 - 1 do
                                         let ig2 =
                                           if ig2lo > 0 then ig2lo + k - 1 else k
                                         in
                                         if ig2 >= 1 && ig2 <= ngn
                                         then (
                                           let dst_i =
                                             njoy_to_atome_group ~ng:ngn ~ig_njoy:ig2
                                           in
                                           let v =
                                             lr.values.(idx_flat
                                                          ~nl
                                                          ~nz_sec:nz6
                                                          ~il
                                                          ~iz:iz_src
                                                          ~slot:k)
                                           in
                                           if v <> 0.0
                                           then
                                             entries
                                             := { l = il
                                                ; iz = iz_dst
                                                ; src
                                                ; dst = Group_idx.of_int_dst dst_i
                                                ; value = v
                                                }
                                                :: !entries)
                                       done
                                     done)));
                             read_bands next_j)
                       in
                       match read_bands (cursor + 1) with
                       | Error _ as e -> e
                       | Ok next_c ->
                         if not (Hashtbl.mem flux_by_mt mt)
                         then Hashtbl.replace flux_by_mt mt fl6_arr;
                         Hashtbl.replace scatter_by_mt mt (List.rev !entries);
                         scan_section next_c))
                 else
                   (* Skip any unhandled MF (e.g., photon production MF=16) cleanly *)
                   scan_section (cursor + 1))
             in
             match scan_section mut_cursor with
             | Error _ as e -> e
             | Ok next_block_idx ->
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
                   ; scatter_by_mt
                   ; fission_chi_ig0
                   ; delayed_lambda_s_inv = !delayed_lambda_ref
                   ; nu_delayed_by_family
                   ; chi_delayed_by_family = !chi_delayed_ref
                   ; chi_delayed_abundances = !chi_delayed_abund_ref
                   ; legendre_max = !legendre_max
                   }
                 , next_block_idx ))))
;;

let index_of_max_sigma0 arr =
  let best = ref 0 in
  for i = 1 to Array.length arr - 1 do
    if Units.to_float arr.(i) > Units.to_float arr.(!best) then best := i
  done;
  !best
;;

(** Default warning sink: the message goes to stderr at once (flushed). *)
let prerr_warning msg = Printf.eprintf "%s%!" msg

(** Merge per-temperature GENDF blocks for one nuclide into [gendf_nuclide].
    Approximations documented per CR-A08 & CR-X01:
    - [sigma_inf] is evaluated at the lowest temperature [sorted.(0)] and highest
      background cross section [iz_inf], so f(T, inf) may differ from 1.0 at T > T_0.
    - [capture] is strictly MT=102 (n,gamma) and self-shielded with MT=102 only (CR-X01).
    - [absorption] is MT=101 + MT=18 when MT=101 is present, or MT=102 + MT=103 + MT=107 +
      MT=18 otherwise (omitting minor charged-particle disappearance channels MT=104-106,
      108-117).
    - [inv_vel_s_per_cm] multiplies NJOY2016 GROUPR MT=259 (in s/m) by 0.01 (1e-2) to
      convert to s/cm.
    - [chi_prompt] uses MF=6/MT=18 IG=0 spectrum when present, or flux-weighted MF=6/MT=18
      matrix. *)
let merge_temp_blocks
  ?(mat_liso = [])
  ?(warn = prerr_warning)
  (blocks : gendf_temp_block list)
  : (gendf_nuclide, string) result
  =
  match blocks with
  | [] -> Error "cannot merge empty list of GENDF temperature blocks"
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
    let grid_err = ref None in
    for it = 1 to nt - 1 do
      if !grid_err = None
      then (
        let b = sorted.(it) in
        let t_prev = Units.to_float sorted.(it - 1).temp_k in
        let t_cur = Units.to_float b.temp_k in
        if t_cur <= t_prev
        then
          grid_err
          := Some
               (Printf.sprintf
                  "GENDF MAT=%d duplicate/non-ascending temperature %.6g K vs %.6g K"
                  ref_blk.mat
                  t_cur
                  t_prev)
        else if Array.length b.energy_bounds_ev <> ng + 1
        then
          grid_err
          := Some
               (Printf.sprintf
                  "GENDF MAT=%d mismatched group count across temperatures (%d vs %d)"
                  ref_blk.mat
                  (Array.length b.energy_bounds_ev - 1)
                  ng)
        else if Array.length b.sigma0_b <> ns0
        then
          grid_err
          := Some
               (Printf.sprintf
                  "GENDF MAT=%d mismatched sigma0 grid length across temperatures (%d vs \
                   %d)"
                  ref_blk.mat
                  (Array.length b.sigma0_b)
                  ns0)
        else (
          for k = 0 to ng do
            if !grid_err = None
            then (
              let e0 = Units.to_float ref_blk.energy_bounds_ev.(k) in
              let ei = Units.to_float b.energy_bounds_ev.(k) in
              if Float.abs (ei -. e0) > 1e-9 *. Float.max 1.0 (Float.abs e0)
              then
                grid_err
                := Some
                     (Printf.sprintf
                        "GENDF MAT=%d energy_bounds mismatch across temperatures at k=%d"
                        ref_blk.mat
                        k))
          done;
          for is = 0 to ns0 - 1 do
            if !grid_err = None
            then (
              let s0 = Units.to_float ref_blk.sigma0_b.(is) in
              let si = Units.to_float b.sigma0_b.(is) in
              if Float.abs (si -. s0) > 1e-9 *. Float.max 1.0 (Float.abs s0)
              then
                grid_err
                := Some
                     (Printf.sprintf
                        "GENDF MAT=%d sigma0_b mismatch across temperatures at is=%d"
                        ref_blk.mat
                        is))
          done))
    done;
    (match !grid_err with
     | Some msg -> Error msg
     | None ->
       let zai_res =
         match List.assoc_opt ref_blk.mat mat_liso with
         | Some liso -> Endf_record.za_liso_to_nuclide_id ~za:ref_blk.za ~liso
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
          let get_mt_s0_g blk mt iz g =
            match Hashtbl.find_opt blk.rx_by_mt mt with
            | None -> 0.0
            | Some arr -> arr.((iz * ng) + g)
          in
          let get_p1_mt_s0_g blk mt iz g =
            match Hashtbl.find_opt blk.rx_p1_by_mt mt with
            | None -> 0.0
            | Some arr -> arr.((iz * ng) + g)
          in
          let get_inf_g mt g = get_mt_s0_g ref_blk mt iz_inf g in
          let has_mt101 = Hashtbl.mem ref_blk.rx_by_mt 101 in
          (* 1. Infinite-dilution sigma_inf [N_rx * G] at lowest T and max sigma0 *)
          let n_rx = Array.length rx_names in
          let sigma_inf = Array.make (n_rx * ng) 0.0 in
          for g = 0 to ng - 1 do
            let sig_t = get_inf_g 1 g in
            let sig_np = get_inf_g 103 g in
            let sig_na = get_inf_g 107 g in
            let sig_f = get_inf_g 18 g in
            let sig_c = get_inf_g 102 g in
            let sig_n2n = get_inf_g 16 g in
            let sig_n3n = get_inf_g 17 g in
            let sig_a =
              if has_mt101
              then get_inf_g 101 g +. sig_f
              else sig_c +. sig_f +. sig_np +. sig_na
            in
            let nu_tot =
              let n452 = get_inf_g 452 g in
              if n452 > 0.0 then n452 else get_inf_g 456 g +. get_inf_g 455 g
            in
            let nu_sig_f = nu_tot *. sig_f in
            let sig_dest = sig_a +. sig_n2n +. sig_n3n in
            sigma_inf.((0 * ng) + g) <- Float.max 0.0 sig_t;
            sigma_inf.((1 * ng) + g) <- Float.max 0.0 sig_a;
            sigma_inf.((2 * ng) + g) <- Float.max 0.0 sig_c;
            sigma_inf.((3 * ng) + g) <- Float.max 0.0 sig_f;
            sigma_inf.((4 * ng) + g) <- Float.max 0.0 sig_n2n;
            sigma_inf.((5 * ng) + g) <- Float.max 0.0 sig_np;
            sigma_inf.((6 * ng) + g) <- Float.max 0.0 sig_na;
            sigma_inf.((7 * ng) + g) <- Float.max 0.0 nu_sig_f;
            sigma_inf.((8 * ng) + g) <- Float.max 0.0 sig_dest;
            sigma_inf.((9 * ng) + g) <- Float.max 0.0 sig_n3n
          done;
          (* 2. Out-scatter P1 sums [iz * G + g] of one block for p1_transport
             self-shielding, accumulated in a single pass over its non-fission P1 entries.
             Each sum adds its entries in the same Hashtbl/list order as a per-(iz, g)
             scan, so the values are bitwise identical at O(entries) instead of O(N_T *
             N_s0 * G * entries). *)
          let s1_outscatter_table blk =
            let tab = Array.make (ns0 * ng) 0.0 in
            Hashtbl.iter
              (fun mt entries ->
                if not (is_fission_mt mt)
                then
                  List.iter
                    (fun (e : scatter_entry) ->
                      let g = Group_idx.to_int_src e.src in
                      if e.l = 1 && e.iz >= 0 && e.iz < ns0 && g >= 0 && g < ng
                      then (
                        let k = (e.iz * ng) + g in
                        tab.(k) <- tab.(k) +. e.value))
                    entries)
              blk.scatter_by_mt;
            tab
          in
          let s1_at tab iz g =
            let k = (iz * ng) + g in
            if k >= 0 && k < Array.length tab then tab.(k) else 0.0
          in
          let s1_ref = s1_outscatter_table ref_blk in
          let s1_tabs = Array.map s1_outscatter_table sorted in
          let total_p1_or_p0 blk iz g =
            let st1 = get_p1_mt_s0_g blk 1 iz g in
            if st1 > 0.0 then st1 else get_mt_s0_g blk 1 iz g
          in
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
          let compute_f ~rx_name ~it ~is ~g ~sig_val ~sig_inf_val =
            if (not (Float.is_finite sig_inf_val)) || sig_inf_val < 0.0
            then
              Error
                (Printf.sprintf
                   "GENDF ZAI %d invalid sigma_inf=%.12g for %s at g=%d"
                   zai_int
                   sig_inf_val
                   rx_name
                   g)
            else if (not (Float.is_finite sig_val)) || sig_val < 0.0
            then
              Error
                (Printf.sprintf
                   "GENDF ZAI %d invalid sigma=%.12g for %s at T_idx=%d s0_idx=%d g=%d"
                   zai_int
                   sig_val
                   rx_name
                   it
                   is
                   g)
            else if sig_inf_val = 0.0
            then Ok 1.0
            else if sig_val = 0.0
            then (
              match rx_name with
              | "total" | "p1_transport" ->
                Error
                  (Printf.sprintf
                     "GENDF ZAI %d zero %s (sigma_inf=%.12g) at T_idx=%d s0_idx=%d g=%d"
                     zai_int
                     rx_name
                     sig_inf_val
                     it
                     is
                     g)
              | _ ->
                warn
                  (Printf.sprintf
                     "Warning: GENDF ZAI %d zero threshold sigma for %s at T_idx=%d \
                      s0_idx=%d g=%d; clamping f=1e-12\n"
                     zai_int
                     rx_name
                     it
                     is
                     g);
                Ok 1e-12)
            else (
              let ratio = sig_val /. sig_inf_val in
              if (not (Float.is_finite ratio)) || ratio <= 0.0
              then
                Error
                  (Printf.sprintf
                     "GENDF ZAI %d invalid f-factor ratio %.12g (sigma=%.12g, \
                      sigma_inf=%.12g) for %s at T_idx=%d s0_idx=%d g=%d"
                     zai_int
                     ratio
                     sig_val
                     sig_inf_val
                     rx_name
                     it
                     is
                     g)
              else (
                if ratio < 1e-6
                then
                  warn
                    (Printf.sprintf
                       "Warning: GENDF ZAI %d tiny f-factor %.6e for %s at T_idx=%d \
                        s0_idx=%d g=%d\n"
                       zai_int
                       ratio
                       rx_name
                       it
                       is
                       g);
                Ok ratio))
          in
          let f_err = ref None in
          for it = 0 to nt - 1 do
            if !f_err = None
            then (
              let blk = sorted.(it) in
              for is = 0 to ns0 - 1 do
                if !f_err = None
                then
                  for g = 0 to ng - 1 do
                    if !f_err = None
                    then (
                      let base = (it * ns0 * ng) + (is * ng) + g in
                      let st_inf = sigma_inf.((0 * ng) + g) in
                      let sc_inf = sigma_inf.((2 * ng) + g) in
                      let sf_inf = sigma_inf.((3 * ng) + g) in
                      let sel_inf = get_inf_g 2 g in
                      let st = get_mt_s0_g blk 1 is g in
                      let sc = get_mt_s0_g blk 102 is g in
                      let sf = get_mt_s0_g blk 18 is g in
                      let sel = get_mt_s0_g blk 2 is g in
                      let str =
                        let cand = total_p1_or_p0 blk is g -. s1_at s1_tabs.(it) is g in
                        if cand > 0.0 then cand else total_p1_or_p0 blk is g
                      in
                      let checks =
                        [ 0, "total", st, st_inf
                        ; 1, "capture", sc, sc_inf
                        ; 2, "fission", sf, sf_inf
                        ; 3, "elastic", sel, sel_inf
                        ; 4, "p1_transport", str, sig_tr_inf.(g)
                        ]
                      in
                      List.iter
                        (fun (rx_idx, rx_name, sig_val, sig_inf_val) ->
                          if !f_err = None
                          then (
                            match compute_f ~rx_name ~it ~is ~g ~sig_val ~sig_inf_val with
                            | Ok v -> f_factors.((rx_idx * nt * ns0 * ng) + base) <- v
                            | Error msg -> f_err := Some msg))
                        checks)
                  done
              done)
          done;
          (match !f_err with
           | Some msg -> Error msg
           | None ->
             (* 4. Scattering matrices l = 0..l_max (infinite dilution) + NJOY GROUPR l=0
                diagonal closure *)
             let scatter_l = Array.make (l_max + 1) [] in
             for l = 0 to l_max do
               let dense = Array.make (ng * ng) 0.0 in
               Hashtbl.iter
                 (fun mt entries ->
                   if not (is_fission_mt mt)
                   then
                     List.iter
                       (fun e ->
                         if e.l = l && e.iz = iz_inf
                         then (
                           let dst = Group_idx.to_int_dst e.dst in
                           let src = Group_idx.to_int_src e.src in
                           dense.((dst * ng) + src) <- dense.((dst * ng) + src) +. e.value))
                       entries)
                 sorted.(0).scatter_by_mt;
               if l = 0
               then
                 for src = 0 to ng - 1 do
                   let off_diag = ref 0.0 in
                   for dst = 0 to ng - 1 do
                     if dst <> src then off_diag := !off_diag +. dense.((dst * ng) + src)
                   done;
                   let sig_t = sigma_inf.((0 * ng) + src) in
                   let sig_a = sigma_inf.((1 * ng) + src) in
                   let sig_n2n = sigma_inf.((4 * ng) + src) in
                   let sig_n3n = sigma_inf.((9 * ng) + src) in
                   dense.((src * ng) + src)
                   <- sig_t -. sig_a +. sig_n2n +. (2.0 *. sig_n3n) -. !off_diag
                 done;
               let sparse = ref [] in
               for dst = 0 to ng - 1 do
                 for src = 0 to ng - 1 do
                   let v = dense.((dst * ng) + src) in
                   if v <> 0.0 || (l = 0 && dst = src)
                   then
                     sparse
                     := { dst = Group_idx.of_int_dst dst
                        ; src = Group_idx.of_int_src src
                        ; value = v
                        }
                        :: !sparse
                 done
               done;
               scatter_l.(l) <- List.rev !sparse
             done;
             (* 5. Prompt fission spectrum chi_prompt: Prefer MF=6/MT=18 IG=0 spectrum
                record when present; otherwise reconstruct from flux-weighted MF=6/MT=18
                fission matrix (CR-A01 / CR-A08), or fallback if fissile. *)
             let chi_prompt = Array.make ng 0.0 in
             let chi_sum = ref 0.0 in
             (match Hashtbl.find_opt sorted.(0).fission_chi_ig0 iz_inf with
              | Some ig0_arr when Array.length ig0_arr = ng ->
                let tot = Array.fold_left ( +. ) 0.0 ig0_arr in
                if tot > 0.0
                then (
                  for g = 0 to ng - 1 do
                    chi_prompt.(g) <- ig0_arr.(g) /. tot
                  done;
                  chi_sum := 1.0)
              | _ -> ());
             if !chi_sum = 0.0
             then (
               match Hashtbl.find_opt sorted.(0).scatter_by_mt 18 with
               | Some entries ->
                 let phi_mt18 = Hashtbl.find_opt sorted.(0).flux_by_mt 18 in
                 let phi_mt1 = Hashtbl.find_opt sorted.(0).flux_by_mt 1 in
                 let get_phi src_i =
                   let p18 =
                     match phi_mt18 with
                     | Some a -> a.((iz_inf * ng) + src_i)
                     | None -> 0.0
                   in
                   if p18 > 0.0
                   then p18
                   else (
                     match phi_mt1 with
                     | Some a ->
                       let p1 = a.((iz_inf * ng) + src_i) in
                       if p1 > 0.0 then p1 else 1.0
                     | None -> 1.0)
                 in
                 let by_dst = Array.make ng 0.0 in
                 List.iter
                   (fun e ->
                     if e.l = 0 && e.iz = iz_inf
                     then (
                       let d = Group_idx.to_int_dst e.dst in
                       let s = Group_idx.to_int_src e.src in
                       by_dst.(d) <- by_dst.(d) +. (e.value *. get_phi s)))
                   entries;
                 let tot = Array.fold_left ( +. ) 0.0 by_dst in
                 if tot > 0.0
                 then (
                   for g = 0 to ng - 1 do
                     chi_prompt.(g) <- by_dst.(g) /. tot
                   done;
                   chi_sum := 1.0)
               | None -> ());
             if !chi_sum = 0.0
             then (
               let is_fiss =
                 Array.exists (fun v -> v > 0.0) (Array.sub sigma_inf (3 * ng) ng)
               in
               if is_fiss then chi_prompt.(0) <- 1.0);
             (* 6. nu_prompt (MT=456 or 452 - 455), delayed neutron spectra/yields/lambdas
                (MT=455), and inv_vel (MT=259: NJOY GROUPR outputs s/m -> multiply by 0.01
                for Atome s/cm). *)
             let nu_delayed = Array.init ng (fun g -> get_inf_g 455 g) in
             let nu_prompt =
               Array.init ng (fun g ->
                 let n456 = get_inf_g 456 g in
                 if n456 > 0.0
                 then n456
                 else Float.max 0.0 (get_inf_g 452 g -. nu_delayed.(g)))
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
               if Hashtbl.mem sorted.(0).rx_by_mt 259
               then
                 (* NJOY2016 GROUPR outputs MT=259 in s/m; multiply by 0.01 (1e-2) to
                    obtain s/cm. *)
                 Some (Array.init ng (fun g -> 0.01 *. get_inf_g 259 g))
               else None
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
               ; nu_prompt
               ; nu_delayed
               ; chi_delayed
               ; delayed_lambda_s_inv
               ; nu_delayed_per_family
               })))
;;

let parse_string ?(mat_liso = []) ?(warn = prerr_warning) (s : string)
  : (gendf_nuclide list, string) result
  =
  match Endf_record.read_cards s with
  | Error _ as e -> e
  | Ok cards ->
    let n = Array.length cards in
    let rec collect_blocks i tbl =
      if i >= n
      then Ok tbl
      else (
        let c = cards.(i) in
        if c.mf = 1 && c.mt = 451 && c.mat > 0
        then (
          match parse_temp_block cards i with
          | Error _ as e -> e
          | Ok (blk, next_i) ->
            let key = blk.mat in
            let prev =
              match Hashtbl.find_opt tbl key with
              | Some l -> l
              | None -> []
            in
            Hashtbl.replace tbl key (blk :: prev);
            collect_blocks next_i tbl)
        else collect_blocks (i + 1) tbl)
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
           (match merge_temp_blocks ~mat_liso ~warn blks with
            | Error _ as e -> e
            | Ok nuc -> merge_all (nuc :: acc) rest)
       in
       merge_all [] pairs)
;;

let parse_file ?(mat_liso = []) ?(warn = prerr_warning) path =
  parse_string ~mat_liso ~warn (Endf_record.read_file_string path)
;;
