@@ (* SPDX-License-Identifier: MIT *) portable

(** Deterministic data-parallel map across OCaml 5 domains, statically checked by OxCaml
    modes: [f] must be [portable] (capturing no shared mutable state), inputs live in an
    immutable [iarray], and results are always returned in input order.

    The calling domain executes [main] first and participates in finishing items. *)

(* - functions section - *)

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
