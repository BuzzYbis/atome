(* SPDX-License-Identifier: MIT *)

(** Command-line entrypoint for [atome_service_a] subcommands. *)

(* - functions section - *)

(** Parses [--log-level] and [--log-format] options from [args] (falling back to
    [ATOME_LOG] when provided via [env], defaulting to [Info] + [Text]), returning
    [(level, format, remaining_positional_args)]. *)
val parse_log_options
  :  ?env:string option
  -> string list
  -> (Atome_log.level * Atome_log.format * string list, string) result

(** Dispatches [Sys.argv] subcommands and exits non-zero on usage or pipeline errors. *)
val run : unit -> unit
