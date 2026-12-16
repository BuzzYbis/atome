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
  let spawned =
    List.init n_spawn (fun _ -> (Domain.Safe.spawn [@alert "-do_not_spawn_domains"]) run)
  in
  let main_res =
    match main () with
    | v -> Ok v
    | exception e -> Error e
  in
  let results = Array.make n None in
  let place = List.iter (fun (i, r) -> results.(i) <- Some r) in
  place (run ());
  List.iter (fun d -> place (Domain.join d)) spawned;
  match main_res with
  | Error e -> raise e
  | Ok c ->
    ( Array.map
        (function
          | Some r -> r
          | None -> Error (Failure "Par.map_with_main: unclaimed item"))
        results
    , c )
;;

let map
  : ('a : value mod contended portable) 'b.
  ?domains:int -> ('a -> 'b) @ portable -> 'a iarray -> ('b, exn) result array
  =
  fun ?domains f xs -> fst (map_with_main ?domains f xs ~main:(fun () -> ()))
;;
