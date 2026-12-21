(* SPDX-License-Identifier: MIT *)

(** Lightweight lock-free parallel map over immutable ['a iarray] inputs, self-scheduled
    through one shared atomic index counter (each domain claims the next item when it is
    free). The calling domain executes [~main] first, then helps drain the remaining items
    so one domain core is never wasted idling while awaiting workers. *)

(* - functions section - *)

let default_domains () = Domain.recommended_domain_count ()

let map_with_main
  : ('a : value mod contended portable) 'b 'c.
  ?domains:int
  -> ('a -> 'b) @ portable
  -> 'a iarray
  -> main:(unit -> 'c)
  -> ('b, exn) result array * 'c
  =
  fun ?domains f xs ~main ->
  let n = Iarray.length xs in
  let wanted =
    match domains with
    | Some d -> d
    | None -> default_domains ()
  in
  let n_spawn = max 0 (min (wanted - 1) (n - 1)) in
  let next = Atomic.make 0 in
  let run () =
    let rec loop acc =
      let i = Atomic.fetch_and_add next 1 in
      if i >= n
      then acc
      else (
        let r =
          match f (Iarray.get xs i) with
          | v -> Ok v
          | exception e -> Error e
        in
        loop ((i, r) :: acc))
    in
    loop []
  in
  (* Calling domain runs [main ()] concurrently with [n_spawn] workers, then helps drain
     remaining array slots before joining. Each worker accumulates [(idx, result)] locally
     so results are written only after join without shared-array false sharing. If
     spawning fails mid-way or [main ()] raises, remaining slots are cancelled and all
     spawned workers are joined before re-raising. *)
  let spawned =
    let rec spawn_loop k acc =
      if k <= 0
      then acc
      else (
        match (Domain.Safe.spawn [@alert "-do_not_spawn_domains"]) run with
        | d -> spawn_loop (k - 1) (d :: acc)
        | exception e ->
          Atomic.set next n;
          List.iter (fun d -> ignore (Domain.join d)) acc;
          raise e)
    in
    spawn_loop n_spawn []
  in
  let main_res =
    match main () with
    | v -> Ok v
    | exception e ->
      Atomic.set next n;
      Error e
  in
  match main_res with
  | Error e ->
    List.iter (fun d -> ignore (Domain.join d)) spawned;
    raise e
  | Ok c ->
    let results = Array.make n (Error (Failure "Par.map_with_main: unclaimed item")) in
    let place = List.iter (fun (i, r) -> results.(i) <- r) in
    place (run ());
    List.iter (fun d -> place (Domain.join d)) spawned;
    results, c
;;

let map
  : ('a : value mod contended portable) 'b.
  ?domains:int -> ('a -> 'b) @ portable -> 'a iarray -> ('b, exn) result array
  =
  fun ?domains f xs -> fst (map_with_main ?domains f xs ~main:(fun () -> ()))
;;
