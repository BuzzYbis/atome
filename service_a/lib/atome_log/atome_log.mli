@@ (* SPDX-License-Identifier: MIT *) portable

(** Structured, portable, zero-global logging for [atome_service_a].

    Built on [ppx_log] and OxCaml [Capsule]-guarded sinks:
    - Call sites use [[%log.t.debug log ...]] / [[%log.t.info log ...]] /
      [[%log.t.warn log ...]] / [[%log.t.error log ...]] (or [[%log.portable.t.*]]).
    - Disabled levels short-circuit in [would_log] ([@zero_alloc strict]) without
      evaluating message expressions or allocating payloads.
    - No global logger is permitted: [Syntax.Ppx_log_syntax.Global] rejects compilation. *)

(* - types section - *)

(** Minimum log threshold; [Off] suppresses all log levels including [Error]. *)
type level : immediate =
  | Debug
  | Info
  | Warn
  | Error
  | Off

(** Wire rendering format for stderr and text-buffer sinks. *)
type format : immediate =
  | Text
  | Sexp

(* - modules section - *)

module Entry : sig
  (* types *)
  type t =
    { level : Ppx_log_types.Level.t
    ; time : string option
    ; tags : (string * string) list
    ; label : string option
    ; fields : (string * string) list
    ; raw_data : Ppx_log_types.Message_data.t
    ; source : Ppx_log_types.Message_source.t
    }

  (* functions *)

  (** Formats [t] as one human-readable text line (no trailing newline). *)
  val to_text_line : t -> string

  (** Formats [t] as one canonical machine S-expression line (no trailing newline). *)
  val to_sexp_line : t -> string
end

module Sink : sig
  (* types *)
  (** Portable, thread-safe log destination synchronized via an OxCaml [Capsule]. *)
  type t : value mod contended portable

  (** In-memory [Capsule]-guarded entry buffer for tests and deterministic parallel worker
      replay. *)
  type buffer : value mod contended portable

  (** [Capsule]-guarded formatted text buffer sink. *)
  type text_buffer : value mod contended portable

  (* constants *)

  (** Discards every log entry without I/O or synchronization. *)
  val null : t

  (* constructors *)

  (** Writes formatted lines to [stderr] under a [Capsule]-guarded mutex. [clock] defaults
      to UTC ISO-8601 wall-clock timestamps; pass [~clock:None] for deterministic
      timestamp-free output. *)
  val stderr : ?clock:(unit -> string) option @ portable -> format:format -> unit -> t

  (** Creates an in-memory entry buffer and its portable sink handle. *)
  val create_buffer : unit -> buffer * t

  (** Creates a formatted text buffer and its portable sink handle. *)
  val create_text_buffer : format:format -> unit -> text_buffer * t

  (* functions *)

  (** Snapshots buffered entries in emission order without clearing. *)
  val buffer_entries : buffer -> Entry.t list

  (** Atomically drains buffered entries in emission order and resets the buffer. *)
  val buffer_drain : buffer -> Entry.t list

  (** Clears all buffered entries. *)
  val buffer_clear : buffer -> unit

  (** Snapshots the accumulated formatted text. *)
  val text_buffer_contents : text_buffer -> string
end

(* - types section - *)

(** Portable logger handle carrying an atomic level cell, bound tags, and sink. *)
type t : value mod contended portable

(* - functions section - *)

(** Canonical lowercase name (["debug"], ["info"], ["warn"], ["error"], ["off"]). *)
val level_to_string : level -> string

(** Case-insensitive parser accepting ["debug"], ["info"], ["warn" | "warning"],
    ["error"], and ["off" | "none" | "quiet"]. *)
val level_of_string : string -> level option

(** Case-insensitive parser accepting ["text"] and ["sexp"]. *)
val format_of_string : string -> format option

(** Creates a logger filtering entries below [min_level] and dispatching to [sink]. *)
val create : ?tags:(string * string) list -> min_level:level -> sink:Sink.t -> unit -> t

(** Silent logger ([min_level = Off], [sink = Sink.null]) for defaults and benchmarks. *)
val noop : t

(** Returns a derived logger sharing the same level threshold and sink with extra tags. *)
val with_tags : t -> (string * string) list -> t

(** Atomically updates the minimum log level for [t] and loggers derived from it. *)
val set_level : t -> level -> unit

(** Reads the current minimum log level. *)
val min_level : t -> level

(** Allocation-free level predicate evaluated by [ppx_log] before building payloads. *)
val would_log : t -> Ppx_log_types.Level.t option -> bool
[@@zero_alloc strict]

(** A logger with [t]'s current level and no tags writing to a fresh in-memory buffer
    whose entries are time-stamped at emission with [t]'s sink clock (none when [t]'s sink
    has no clock, keeping deterministic setups deterministic): for worker domains whose
    entries are later [replay]ed through [t] in a fixed order. *)
val buffered_child : t -> Sink.buffer * t

(** Replays [entries] through [t] in order, honoring [t]'s current level filter and
    combining [t]'s tags with each entry's tags. *)
val replay : t -> Entry.t list -> unit

(* - modules section - *)

(** Open [Atome_log.Syntax] (typically via each library's [import.ml]) to bind
    [Ppx_log_syntax] for [[%log.t.*]] and [[%log.portable.t.*]] while refusing global
    [[%log.*]] calls at compile time. *)
module Syntax : sig
  module Ppx_log_syntax : sig
    (* types *)
    type time = string

    module Instance : sig
      (* types *)
      type nonrec t = t
      type return_type = unit

      (* constants *)
      val default : return_type

      (* functions *)
      val would_log : t -> Ppx_log_types.Level.t option -> bool [@@zero_alloc strict]

      val message
        :  ?level:Ppx_log_types.Level.t
        -> ?time:time
        -> ?tags:(string * string) list
        -> t
        -> Ppx_log_types.Message_data.t
        -> Ppx_log_types.Message_source.t
        -> return_type
    end

    (** Global logging is refused: a handle-less [[%log ...]] evaluates to this variant,
        which does not type-check where [unit] is expected, and raises the
        [global_logging] alert. *)
    module Global : sig
      (* types *)
      type return_type = [ `Do_not_use_global_logging__pass_an_explicit_Atome_log_t ]

      (* constants *)
      val default : return_type

      (* functions *)
      val would_log : Ppx_log_types.Level.t option -> bool
      [@@alert global_logging "pass an explicit Atome_log.t: [%log.t.<level> log ...]"]

      val message
        :  ?level:Ppx_log_types.Level.t
        -> ?time:time
        -> ?tags:(string * string) list
        -> Ppx_log_types.Message_data.t
        -> Ppx_log_types.Message_source.t
        -> return_type
      [@@alert global_logging "pass an explicit Atome_log.t: [%log.t.<level> log ...]"]
    end

    module Portable : sig
      module Instance = Instance
      module Global = Global
    end
  end
end
