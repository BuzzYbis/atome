@@ portable

(** Deterministic data-parallel map on OCaml 5 domains, with data-race freedom checked by
    OxCaml modes rather than by convention:
    - the mapped function must be [portable] (it captures no shared mutable state), which
      the compiler verifies for every caller;
    - inputs travel in an immutable [iarray] of a type that crosses contention and
      portability (immutable data such as paths or task descriptors), so workers may read
      them concurrently;
    - workers claim items from one [Atomic] counter (dynamic load balancing), and results
      are placed by index, so the output never depends on scheduling.

    The calling domain first runs [main] (any code, portable or not, e.g. hashing with a
    non-OxCaml library), then helps with the remaining items. *)

(** Spawned workers plus the caller: [Domain.recommended_domain_count ()]. *)
val default_domains : unit -> int

(** [map_with_main ?domains f xs ~main] evaluates [f xs.:(i)] for every [i] on up to
    [domains - 1] spawned domains plus the caller, while the caller runs [main ()] first.
    Each item's outcome is [Ok v] or [Error exn] (an exception [f] raised), in input
    order. If [main] raises, every worker is joined before the exception is re-raised.
    With [domains <= 1] or a single item, nothing is spawned. *)
val map_with_main
  : ('a : value mod contended portable) 'b 'c.
  ?domains:int
  -> ('a -> 'b) @ portable
  -> 'a iarray
  -> main:(unit -> 'c)
  -> ('b, exn) result array * 'c

(** Convenience wrapper around [map_with_main] with no separate main-domain task. *)
val map
  : ('a : value mod contended portable) 'b.
  ?domains:int -> ('a -> 'b) @ portable -> 'a iarray -> ('b, exn) result array

(** Convenience wrapper around [map_with_main] with no separate main-domain task. *)
val map
  : ('a : value mod contended portable) 'b.
  ?domains:int -> ('a -> 'b) @ portable -> 'a iarray -> ('b, exn) result array
