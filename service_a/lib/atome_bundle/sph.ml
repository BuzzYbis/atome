type sph_table = (string * float array) array

type score_selector =
  | Score_index of int
  | Score_name of string

let load_sph_json path : (sph_table, string) result =
  try
    let json = Yojson.Safe.from_file path in
    match Yojson.Safe.Util.member "regions" json with
    | `Assoc pairs ->
      let entries =
        List.map
          (fun (reg, v) ->
            let arr =
              Yojson.Safe.Util.to_list v
              |> List.map Yojson.Safe.Util.to_float
              |> Array.of_list
            in
            reg, arr)
          pairs
        |> Array.of_list
      in
      Ok entries
    | _ -> Error "SPH JSON must contain object field 'regions'"
  with
  | exn ->
    Error (Printf.sprintf "failed parsing SPH JSON %s: %s" path (Printexc.to_string exn))
;;

let write_sph_json ~path (tbl : sph_table) : (unit, string) result =
  try
    let fields =
      Array.to_list
        (Array.map
           (fun (reg, mu) ->
             let vals = `List (Array.to_list (Array.map (fun v -> `Float v) mu)) in
             reg, vals)
           tbl)
    in
    let json = `Assoc [ "regions", `Assoc fields ] in
    let oc = open_out_bin path in
    Fun.protect
      ~finally:(fun () -> close_out oc)
      (fun () ->
        output_string oc (Yojson.Safe.pretty_to_string json);
        output_char oc '\n');
    Ok ()
  with
  | exn ->
    Error (Printf.sprintf "failed writing SPH JSON %s: %s" path (Printexc.to_string exn))
;;

let is_strictly_ascending (a : float array) =
  let n = Array.length a in
  let ok = ref (n >= 2) in
  for i = 0 to n - 2 do
    if not (Float.is_finite a.(i) && Float.is_finite a.(i + 1) && a.(i) < a.(i + 1))
    then ok := false
  done;
  !ok
;;

let is_strictly_descending (a : float array) =
  let n = Array.length a in
  let ok = ref (n >= 2) in
  for i = 0 to n - 2 do
    if not (Float.is_finite a.(i) && Float.is_finite a.(i + 1) && a.(i) > a.(i + 1))
    then ok := false
  done;
  !ok
;;

let permute_reversed_axes
  ~(dims : int array)
  ~(reverse_axes : bool array)
  (vals : float array)
  =
  let k = Array.length dims in
  let total = Array.length vals in
  if k = 0
  then Array.copy vals
  else (
    let out = Array.make total 0.0 in
    let coords = Array.make k 0 in
    for src_idx = 0 to total - 1 do
      let rem = ref src_idx in
      for ax = k - 1 downto 0 do
        let d = dims.(ax) in
        coords.(ax) <- !rem mod d;
        rem := !rem / d
      done;
      let dst_idx = ref 0 in
      for ax = 0 to k - 1 do
        let d = dims.(ax) in
        let c = if reverse_axes.(ax) then d - 1 - coords.(ax) else coords.(ax) in
        dst_idx := (!dst_idx * d) + c
      done;
      out.(!dst_idx) <- vals.(src_idx)
    done;
    out)
;;

(** Reads mean tally values from an OpenMC statepoint file (format v18.2).

    OpenMC v18.2 stores:
    - [/tallies/tally <id>/n_realizations]: integer realization count [>= 1]
    - [/tallies/tally <id>/results]: float64 tensor of shape [n_filter_bins, n_scores, 2]
      containing [(sum, sum_sq)], so mean = sum / n_realizations
    - [/tallies/tally <id>/score_bins]: 1D string dataset of length [n_scores]
    - [/tallies/tally <id>/filters]: 1D integer filter IDs, with each filter at
      [/tallies/filters/filter <fid>/type] and [/tallies/filters/filter <fid>/bins]

    Ascending OpenMC energy-filter bins are automatically reversed to Atome's descending
    group order (0 = fastest). *)
let read_openmc_tally_mean ~h5_path ~tally_id ~(score : score_selector) ()
  : (float array, string) result
  =
  try
    Hdf5.with_readonly_file h5_path (fun fid ->
      let t_prefix = Printf.sprintf "/tallies/tally %d" tally_id in
      let results_path = t_prefix ^ "/results" in
      let nreal_path = t_prefix ^ "/n_realizations" in
      if not (Hdf5.exists fid results_path)
      then Error (Printf.sprintf "OpenMC tally dataset %s not found" results_path)
      else if not (Hdf5.exists fid nreal_path)
      then Error (Printf.sprintf "OpenMC tally dataset %s not found" nreal_path)
      else (
        let nreal_arr = Hdf5.read_i64_flat fid nreal_path in
        if Array.length nreal_arr = 0 || nreal_arr.(0) <= 0L
        then Error (Printf.sprintf "OpenMC tally %d invalid n_realizations" tally_id)
        else (
          let n_real = Int64.to_float nreal_arr.(0) in
          let dims, raw = Hdf5.read_f64_shaped fid results_path in
          if Array.length dims <> 3 || dims.(2) <> 2
          then
            Error
              (Printf.sprintf
                 "OpenMC v18.2 results %s must have shape [n_filter_bins, n_scores, 2]"
                 results_path)
          else (
            let n_filter_bins = dims.(0) in
            let n_scores = dims.(1) in
            if n_filter_bins <= 0 || n_scores <= 0
            then Error (Printf.sprintf "OpenMC tally %d has empty results" tally_id)
            else (
              let score_idx_res =
                match score with
                | Score_index idx ->
                  if idx < 0 || idx >= n_scores
                  then
                    Error
                      (Printf.sprintf
                         "score_index %d out of bounds [0, %d) for tally %d"
                         idx
                         n_scores
                         tally_id)
                  else Ok idx
                | Score_name name ->
                  let scores_path = t_prefix ^ "/score_bins" in
                  if not (Hdf5.exists fid scores_path)
                  then
                    Error
                      (Printf.sprintf
                         "OpenMC score_bins dataset %s not found"
                         scores_path)
                  else (
                    let names = Hdf5.read_strings fid scores_path in
                    if Array.length names <> n_scores
                    then
                      Error
                        (Printf.sprintf
                           "score_bins length (%d) != n_scores (%d)"
                           (Array.length names)
                           n_scores)
                    else (
                      let found = ref None in
                      Array.iteri
                        (fun idx s ->
                          if !found = None && String.trim s = name then found := Some idx)
                        names;
                      match !found with
                      | Some idx -> Ok idx
                      | None ->
                        Error
                          (Printf.sprintf "score '%s' not found in %s" name scores_path)))
              in
              match score_idx_res with
              | Error _ as e -> e
              | Ok score_idx ->
                let means_raw =
                  Array.init n_filter_bins (fun b ->
                    let idx = ((b * n_scores) + score_idx) * 2 in
                    raw.(idx) /. n_real)
                in
                let filters_path = t_prefix ^ "/filters" in
                if not (Hdf5.exists fid filters_path)
                then
                  if n_filter_bins = 1
                  then Ok means_raw
                  else
                    Error
                      (Printf.sprintf
                         "OpenMC tally %d has %d filter bins but missing %s"
                         tally_id
                         n_filter_bins
                         filters_path)
                else (
                  let fids = Hdf5.read_i64_flat fid filters_path in
                  let n_filters = Array.length fids in
                  let axis_dims = Array.make n_filters 0 in
                  let axis_types = Array.make n_filters "" in
                  let reverse_axes = Array.make n_filters false in
                  let err = ref None in
                  for i = 0 to n_filters - 1 do
                    if !err = None
                    then (
                      let f_id = Int64.to_int fids.(i) in
                      let f_prefix = Printf.sprintf "/tallies/filters/filter %d" f_id in
                      let type_path = f_prefix ^ "/type" in
                      let bins_path = f_prefix ^ "/bins" in
                      let nbins_path = f_prefix ^ "/n_bins" in
                      if not (Hdf5.exists fid type_path)
                      then
                        err
                        := Some (Printf.sprintf "missing OpenMC filter type %s" type_path)
                      else (
                        let ftype_arr = Hdf5.read_strings fid type_path in
                        let ftype =
                          if Array.length ftype_arr > 0
                          then String.trim ftype_arr.(0)
                          else ""
                        in
                        axis_types.(i) <- ftype;
                        if ftype = "energy"
                        then
                          if not (Hdf5.exists fid bins_path)
                          then
                            err
                            := Some
                                 (Printf.sprintf
                                    "missing energy filter bins %s"
                                    bins_path)
                          else (
                            let bounds = Hdf5.read_f64_flat fid bins_path in
                            if Array.length bounds < 2
                            then
                              err
                              := Some
                                   (Printf.sprintf
                                      "energy filter %d needs >= 2 bounds"
                                      f_id)
                            else if is_strictly_ascending bounds
                            then (
                              axis_dims.(i) <- Array.length bounds - 1;
                              reverse_axes.(i) <- true)
                            else if is_strictly_descending bounds
                            then (
                              axis_dims.(i) <- Array.length bounds - 1;
                              reverse_axes.(i) <- false)
                            else
                              err
                              := Some
                                   (Printf.sprintf
                                      "energy filter %d bounds are not strictly monotonic"
                                      f_id))
                        else if Hdf5.exists fid nbins_path
                        then (
                          let nb = Hdf5.read_i64_flat fid nbins_path in
                          if Array.length nb = 0 || nb.(0) <= 0L
                          then
                            err := Some (Printf.sprintf "invalid n_bins at %s" nbins_path)
                          else axis_dims.(i) <- Int64.to_int nb.(0))
                        else if Hdf5.exists fid bins_path
                        then (
                          let bins = Hdf5.read_i64_flat fid bins_path in
                          if Array.length bins <= 0
                          then err := Some (Printf.sprintf "empty bins at %s" bins_path)
                          else axis_dims.(i) <- Array.length bins)
                        else
                          err
                          := Some
                               (Printf.sprintf "missing bins/n_bins for filter %d" f_id)))
                  done;
                  match !err with
                  | Some msg -> Error msg
                  | None ->
                    let prod = Array.fold_left ( * ) 1 axis_dims in
                    if prod <> n_filter_bins
                    then
                      Error
                        (Printf.sprintf
                           "OpenMC tally %d filter bin product %d != results dim %d"
                           tally_id
                           prod
                           n_filter_bins)
                    else (
                      let ordered =
                        permute_reversed_axes ~dims:axis_dims ~reverse_axes means_raw
                      in
                      if n_filters = 2
                      then
                        if axis_types.(0) = "energy" && axis_types.(1) = "energy"
                        then
                          Error
                            (Printf.sprintf
                               "OpenMC tally %d has duplicate energy filters"
                               tally_id)
                        else if axis_types.(0) = "energy"
                        then (
                          (* Transpose [energy, spatial] -> canonical [spatial, energy] *)
                          let g_dim = axis_dims.(0) in
                          let m_dim = axis_dims.(1) in
                          let out = Array.make (m_dim * g_dim) 0.0 in
                          for g = 0 to g_dim - 1 do
                            for m = 0 to m_dim - 1 do
                              out.((m * g_dim) + g) <- ordered.((g * m_dim) + m)
                            done
                          done;
                          Ok out)
                        else if axis_types.(1) = "energy"
                                || (axis_types.(0) <> "" && axis_types.(1) <> "")
                        then Ok ordered
                        else
                          Error
                            (Printf.sprintf
                               "OpenMC tally %d missing identifiable filter types"
                               tally_id)
                      else if n_filters > 2
                      then
                        Error
                          (Printf.sprintf
                             "OpenMC tally %d has %d filters (expected <= 2: spatial + \
                              energy)"
                             tally_id
                             n_filters)
                      else Ok ordered)))))))
  with
  | exn ->
    Error (Printf.sprintf "HDF5 OpenMC tally read failed: %s" (Printexc.to_string exn))
;;

(** Computes Selengut flux-volume-normalized SPH equivalence factors mu_[{m,g}]
    (ATOME-SPEC-01 Eq. 3.9): mu_[{m,g}] = (phi_ref_[{m,g}] / phi_hom_[{m,g}]) * (sum_k V_k
    phi_hom_[{k,g}] / sum_k V_k phi_ref_[{k,g}]) satisfying sum_m V_m * mu_[{m,g}] *
    phi_hom_[{m,g}] = sum_m V_m * phi_hom_[{m,g}] (preserving total volume-integrated flux
    and remaining invariant to arbitrary flux scaling). Flat flux arrays are indexed
    [m * n_groups + g]. *)
let compute_sph_from_flux_ratios ~ref_flux ~hom_flux ~region_vols ~n_groups =
  let n_reg = Array.length region_vols in
  if n_reg = 0 || n_groups <= 0
  then Error "invalid region count or n_groups for SPH"
  else if Array.exists (fun v -> (not (Float.is_finite v)) || v <= 0.0) region_vols
  then Error "region_vols must all be finite and > 0"
  else if Array.length ref_flux <> n_reg * n_groups
          || Array.length hom_flux <> n_reg * n_groups
  then Error "ref_flux and hom_flux lengths must equal n_reg * n_groups"
  else (
    let mu = Array.make (n_reg * n_groups) 1.0 in
    let err = ref None in
    for g = 0 to n_groups - 1 do
      if !err = None
      then (
        let phi_vol_ref = ref 0.0 in
        let phi_vol_hom = ref 0.0 in
        let any_zero = ref false in
        for m = 0 to n_reg - 1 do
          let rf = ref_flux.((m * n_groups) + g) in
          let hf = hom_flux.((m * n_groups) + g) in
          if (not (Float.is_finite rf && Float.is_finite hf)) || rf < 0.0 || hf < 0.0
          then
            err
            := Some
                 (Printf.sprintf "negative or non-finite flux in region %d group %d" m g)
          else if rf = 0.0 || hf = 0.0
          then any_zero := true
          else (
            let v = region_vols.(m) in
            phi_vol_ref := !phi_vol_ref +. (v *. rf);
            phi_vol_hom := !phi_vol_hom +. (v *. hf))
        done;
        if !err = None && not !any_zero
        then
          if !phi_vol_ref <= 0.0 || !phi_vol_hom <= 0.0
          then any_zero := true
          else (
            let norm = !phi_vol_hom /. !phi_vol_ref in
            for m = 0 to n_reg - 1 do
              let rf = ref_flux.((m * n_groups) + g) in
              let hf = hom_flux.((m * n_groups) + g) in
              mu.((m * n_groups) + g) <- rf /. hf *. norm
            done))
    done;
    match !err with
    | Some msg -> Error msg
    | None -> Ok mu)
;;

(** Computes volume-weighted reaction-rate SPH equivalence factors
    [mu_vw[{m,g}] = (R_ref[{m,g}] / R_hom[{m,g}]) * (sum_k Phi_hom[{k,g}] / sum_k Phi_ref[{k,g}])],
    preserving heterogeneous supercell reaction rates when applied to volume-weighted
    Bondarenko cross sections [(mu * Sigma_vw) * phi_hom = R_ref * norm]. Falls back to
    [1.0] when flux sums vanish or a region-group reaction rate is below [1e-9] of that
    region's peak group rate (e.g. black resonance / empty thermal bins). *)
let compute_sph_from_rate_ratios ~ref_rate ~hom_rate ~ref_flux ~hom_flux ~n_groups =
  let len = Array.length ref_rate in
  if n_groups <= 0 || len = 0 || len mod n_groups <> 0
  then Error "invalid n_groups or array length for volume-weighted SPH"
  else if Array.length hom_rate <> len
          || Array.length ref_flux <> len
          || Array.length hom_flux <> len
  then
    Error "ref_rate, hom_rate, ref_flux, and hom_flux lengths must equal n_reg * n_groups"
  else (
    let n_reg = len / n_groups in
    let err = ref None in
    let check_nonneg label arr =
      for i = 0 to len - 1 do
        if !err = None
        then (
          let v = arr.(i) in
          if (not (Float.is_finite v)) || v < 0.0
          then
            err
            := Some
                 (Printf.sprintf
                    "negative or non-finite %s at region %d group %d"
                    label
                    (i / n_groups)
                    (i mod n_groups)))
      done
    in
    check_nonneg "ref_rate" ref_rate;
    check_nonneg "hom_rate" hom_rate;
    check_nonneg "ref_flux" ref_flux;
    check_nonneg "hom_flux" hom_flux;
    match !err with
    | Some msg -> Error msg
    | None ->
      let max_ref = Array.make n_reg 0.0 in
      let max_hom = Array.make n_reg 0.0 in
      for m = 0 to n_reg - 1 do
        for g = 0 to n_groups - 1 do
          let rr = ref_rate.((m * n_groups) + g) in
          let hr = hom_rate.((m * n_groups) + g) in
          if rr > max_ref.(m) then max_ref.(m) <- rr;
          if hr > max_hom.(m) then max_hom.(m) <- hr
        done
      done;
      let mu = Array.make len 1.0 in
      for g = 0 to n_groups - 1 do
        let phi_ref_sum = ref 0.0 in
        let phi_hom_sum = ref 0.0 in
        for m = 0 to n_reg - 1 do
          phi_ref_sum := !phi_ref_sum +. ref_flux.((m * n_groups) + g);
          phi_hom_sum := !phi_hom_sum +. hom_flux.((m * n_groups) + g)
        done;
        if !phi_ref_sum > 0.0 && !phi_hom_sum > 0.0
        then (
          let norm = !phi_hom_sum /. !phi_ref_sum in
          for m = 0 to n_reg - 1 do
            let idx = (m * n_groups) + g in
            let rr = ref_rate.(idx) in
            let hr = hom_rate.(idx) in
            if max_ref.(m) > 0.0
               && max_hom.(m) > 0.0
               && rr > 1e-9 *. max_ref.(m)
               && hr > 1e-9 *. max_hom.(m)
            then mu.(idx) <- rr /. hr *. norm
          done)
      done;
      Ok mu)
;;

(** Fixed-point SPH iteration (ATOME-SPEC-01 Eq. 3.9): starting from mu^(0) = 1.0,
    repeatedly evaluates homogenized supercell flux [eval_hom_flux mu] and updates
    mu^(k+1) via Selengut flux-volume normalization until max_i |mu_new[i] - mu[i]| /
    mu[i] < tol. *)
let solve_sph_fixed_point
  ~ref_flux
  ~region_vols
  ~n_groups
  ?(max_iter = 30)
  ?(tol = 1e-6)
  ?(relax = 1.0)
  ~(eval_hom_flux : float array -> (float array, string) result)
  ()
  : (float array, string) result
  =
  let n_reg = Array.length region_vols in
  if n_reg = 0
     || n_groups <= 0
     || max_iter <= 0
     || tol <= 0.0
     || (not (Float.is_finite relax))
     || relax <= 0.0
     || relax > 1.0
  then Error "invalid fixed-point SPH parameters"
  else (
    let mu = Array.make (n_reg * n_groups) 1.0 in
    let rec iter k cur_mu =
      if k >= max_iter
      then
        Error
          (Printf.sprintf
             "SPH fixed-point iteration did not converge in %d iterations"
             max_iter)
      else (
        match eval_hom_flux cur_mu with
        | Error _ as e -> e
        | Ok hom_flux ->
          (match
             compute_sph_from_flux_ratios ~ref_flux ~hom_flux ~region_vols ~n_groups
           with
           | Error _ as e -> e
           | Ok ratio_mu ->
             let next_mu =
               Array.init (n_reg * n_groups) (fun i ->
                 ((1.0 -. relax) *. cur_mu.(i)) +. (relax *. ratio_mu.(i)))
             in
             let max_rel = ref 0.0 in
             for i = 0 to (n_reg * n_groups) - 1 do
               let diff =
                 Float.abs (next_mu.(i) -. cur_mu.(i))
                 /. Float.max 1e-30 (Float.abs next_mu.(i))
               in
               if diff > !max_rel then max_rel := diff
             done;
             if !max_rel < tol then Ok next_mu else iter (k + 1) next_mu))
    in
    iter 0 mu)
;;

let divide_openmc_volume_flux ~region_vols ~n_groups raw =
  let n_reg = Array.length region_vols in
  if Array.length raw <> n_reg * n_groups
  then Error "OpenMC tally length mismatch against n_reg * n_groups"
  else (
    let out = Array.make (n_reg * n_groups) 0.0 in
    for m = 0 to n_reg - 1 do
      let v = region_vols.(m) in
      for g = 0 to n_groups - 1 do
        out.((m * n_groups) + g) <- raw.((m * n_groups) + g) /. v
      done
    done;
    Ok out)
;;

let sph_from_openmc_statepoint
  ~ref_h5_path
  ~tally_id
  ?(score = Score_name "flux")
  ?hom_h5_path
  ?hom_flux
  ~region_ids
  ~region_vols
  ~n_groups
  ()
  : (sph_table, string) result
  =
  let n_reg = Array.length region_ids in
  if n_reg = 0 || n_groups <= 0 || Array.length region_vols <> n_reg
  then Error "invalid region_ids/region_vols lengths or n_groups for SPH"
  else if Array.exists (fun v -> (not (Float.is_finite v)) || v <= 0.0) region_vols
  then Error "region_vols must all be finite and > 0"
  else (
    match read_openmc_tally_mean ~h5_path:ref_h5_path ~tally_id ~score () with
    | Error _ as e -> e
    | Ok ref_raw ->
      (match divide_openmc_volume_flux ~region_vols ~n_groups ref_raw with
       | Error _ as e -> e
       | Ok ref_flux ->
         let hom_res =
           match hom_h5_path, hom_flux with
           | Some hp, _ ->
             (match read_openmc_tally_mean ~h5_path:hp ~tally_id ~score () with
              | Error _ as e -> e
              | Ok hom_raw -> divide_openmc_volume_flux ~region_vols ~n_groups hom_raw)
           | None, Some hf -> Ok hf
           | None, None -> Error "SPH from OpenMC requires either hom_h5_path or hom_flux"
         in
         (match hom_res with
          | Error _ as e -> e
          | Ok hf ->
            (match
               compute_sph_from_flux_ratios ~ref_flux ~hom_flux:hf ~region_vols ~n_groups
             with
             | Error _ as e -> e
             | Ok mu ->
               let tbl =
                 Array.init n_reg (fun m ->
                   region_ids.(m), Array.sub mu (m * n_groups) n_groups)
               in
               Ok tbl))))
;;

(** Normalizes an SPH factor table relative to a homogeneous driver medium [norm_region]
    (e.g. ["ic_mox"] in a 7-hex absorber colorset), dividing every other region's [mu[g]]
    by [mu_norm[g]] and omitting [norm_region] so homogeneous driver fuel keeps [mu = 1.0]
    core-wide while heterogeneous regions keep exact relative equivalence. *)
let normalize_sph_to_region ~(norm_region : string) (tbl : sph_table)
  : (sph_table, string) result
  =
  let ref_mu_opt =
    Array.fold_left
      (fun acc (reg, mu) -> if reg = norm_region then Some mu else acc)
      None
      tbl
  in
  match ref_mu_opt with
  | None ->
    Error (Printf.sprintf "SPH normalization region '%s' not found in table" norm_region)
  | Some ref_mu ->
    if Array.exists (fun v -> (not (Float.is_finite v)) || v <= 0.0) ref_mu
    then
      Error
        (Printf.sprintf
           "SPH normalization region '%s' contains non-positive or non-finite values"
           norm_region)
    else (
      let out = ref [] in
      let n_ref = Array.length ref_mu in
      let err = ref None in
      Array.iter
        (fun (reg, mu) ->
          if reg <> norm_region && !err = None
          then
            if Array.length mu <> n_ref
            then
              err
              := Some
                   (Printf.sprintf
                      "SPH region '%s' length %d != norm region '%s' length %d"
                      reg
                      (Array.length mu)
                      norm_region
                      n_ref)
            else (
              let scaled = Array.init n_ref (fun g -> mu.(g) /. ref_mu.(g)) in
              out := (reg, scaled) :: !out))
        tbl;
      match !err with
      | Some msg -> Error msg
      | None -> Ok (Array.of_list (List.rev !out)))
;;

(** Computes volume-weighted Bondarenko SPH equivalence factors directly from
    heterogeneous and homogenized OpenMC v18.2 statepoints using tally [rate_score]
    (default ["absorption"]) and ["flux"] with no region volume inputs needed. When
    [norm_region] is provided, normalizes all factors to [mu[norm_region, g] = 1.0] and
    omits [norm_region] from the returned table. *)
let sph_vw_from_openmc_statepoint
  ~ref_h5_path
  ~tally_id
  ?(rate_score = Score_name "absorption")
  ?norm_region
  ~hom_h5_path
  ~region_ids
  ~n_groups
  ()
  : (sph_table, string) result
  =
  let n_reg = Array.length region_ids in
  if n_reg = 0 || n_groups <= 0
  then Error "invalid region_ids length or n_groups for volume-weighted SPH"
  else (
    let read_pair h5_path =
      match read_openmc_tally_mean ~h5_path ~tally_id ~score:(Score_name "flux") () with
      | Error _ as e -> e
      | Ok flux ->
        (match read_openmc_tally_mean ~h5_path ~tally_id ~score:rate_score () with
         | Error _ as e -> e
         | Ok rate ->
           if Array.length flux <> n_reg * n_groups
              || Array.length rate <> n_reg * n_groups
           then Error "OpenMC tally length mismatch against n_reg * n_groups"
           else Ok (flux, rate))
    in
    match read_pair ref_h5_path with
    | Error _ as e -> e
    | Ok (ref_flux, ref_rate) ->
      (match read_pair hom_h5_path with
       | Error _ as e -> e
       | Ok (hom_flux, hom_rate) ->
         (match
            compute_sph_from_rate_ratios ~ref_rate ~hom_rate ~ref_flux ~hom_flux ~n_groups
          with
          | Error _ as e -> e
          | Ok mu ->
            let tbl =
              Array.init n_reg (fun m ->
                region_ids.(m), Array.sub mu (m * n_groups) n_groups)
            in
            (match norm_region with
             | Some reg -> normalize_sph_to_region ~norm_region:reg tbl
             | None -> Ok tbl))))
;;

type pin_recon_table = (string * float array) array

let load_pin_recon_json = load_sph_json
let write_pin_recon_json = write_sph_json

(** Extracts normalized per-pin power form factors `f_i = R_i / avg(R)` from an OpenMC
    v18.2 statepoint `<distribcell>` or pin-cell tally, requiring every pin value to be
    finite and strictly positive. If energy bins are also present (`len = n_pins * G`),
    group fission rates are summed per pin before normalization. *)
let extract_pin_form_factors_from_openmc
  ~h5_path
  ~tally_id
  ?(score = Score_name "fission")
  ~n_pins
  ()
  : (float array, string) result
  =
  if n_pins <= 0
  then Error "n_pins must be > 0 for pin form-factor extraction"
  else (
    match read_openmc_tally_mean ~h5_path ~tally_id ~score () with
    | Error _ as e -> e
    | Ok raw ->
      let len = Array.length raw in
      let per_pin_res =
        if len = n_pins
        then Ok raw
        else if len > n_pins && len mod n_pins = 0
        then (
          let g = len / n_pins in
          Ok
            (Array.init n_pins (fun p ->
               let acc = ref 0.0 in
               for grp = 0 to g - 1 do
                 acc := !acc +. raw.((p * g) + grp)
               done;
               !acc)))
        else
          Error
            (Printf.sprintf
               "OpenMC tally %d length %d is neither n_pins=%d nor a multiple n_pins*G"
               tally_id
               len
               n_pins)
      in
      (match per_pin_res with
       | Error _ as e -> e
       | Ok rates ->
         if Array.exists (fun v -> (not (Float.is_finite v)) || v <= 0.0) rates
         then
           Error
             (Printf.sprintf
                "OpenMC tally %d pin fission rates must be finite and > 0"
                tally_id)
         else (
           let sum = Array.fold_left ( +. ) 0.0 rates in
           let mean = sum /. float_of_int n_pins in
           if (not (Float.is_finite mean)) || mean <= 0.0
           then Error "pin form factor mean must be finite and > 0"
           else Ok (Array.map (fun r -> r /. mean) rates))))
;;
