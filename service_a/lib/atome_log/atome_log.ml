(* SPDX-License-Identifier: MIT *)

(** Structured, portable, zero-global logging backed by [ppx_log] and OxCaml [Capsule]. *)

module Sexp = Sexplib0.Sexp
module C = Capsule.Prim
module M = Capsule.Blocking_sync.Mutex

(* - types section - *)

type level =
  | Debug
  | Info
  | Warn
  | Error
  | Off

type format =
  | Text
  | Sexp

(** Pairs an existential capsule brand ['k] with its blocking mutex and encapsulated
    mutable state so the wrapper crosses portability and contention cleanly. *)
type 'a guarded =
  | Guarded :
      { mutex : 'k M.t
      ; data : ('a, 'k) C.Data.t
      }
      -> 'a guarded

(* - internal helpers section - *)

let[@inline always] [@zero_alloc strict] level_rank = function
  | Debug -> 0
  | Info -> 1
  | Warn -> 2
  | Error -> 3
  | Off -> 4
;;

let[@inline always] [@zero_alloc strict] rank_to_level = function
  | 0 -> Debug
  | 1 -> Info
  | 2 -> Warn
  | 3 -> Error
  | _ -> Off
;;

let[@inline always] [@zero_alloc strict] ppx_level_rank = function
  | None -> 1 (* ppx_log default level is Info *)
  | Some `Debug -> 0
  | Some `Info -> 1
  | Some `Warn -> 2
  | Some `Error -> 3
;;

let ppx_level_tag = function
  | `Debug -> "DEBUG"
  | `Info -> "INFO"
  | `Warn -> "WARN"
  | `Error -> "ERROR"
;;

let ppx_level_sexp_atom = function
  | `Debug -> "debug"
  | `Info -> "info"
  | `Warn -> "warn"
  | `Error -> "error"
;;

let make_guarded (f : (unit -> 'a) @ local once portable) : 'a guarded =
  let (P key) = C.create () in
  let mutex = M.create key in
  let data = Capsule.Data.create f in
  Guarded { mutex; data }
;;

let with_guarded
  (Guarded { mutex; data })
  (f : ('a -> unit) @ local once portable unyielding)
  : unit
  =
  let () = M.with_lock mutex ~f:(fun password -> C.Data.iter ~password ~f data) in
  ()
;;

let extract_guarded
  : type a (b : immutable_data).
    a guarded -> (a -> b) @ local once portable unyielding -> b
  =
  fun (Guarded { mutex; data }) f ->
  let { Base.Modes.Aliased.aliased = r } =
    M.with_lock mutex ~f:(fun password ->
      let res =
        C.Data.extract ~password ~f:(fun x -> { Base.Modes.Aliased.aliased = f x }) data
      in
      res)
  in
  r
;;

let render_tag_data (d : Ppx_log_types.Tag_data.t) : string =
  match d with
  | Int i -> Int.to_string i
  | Char c -> Printf.sprintf "%C" c
  | Float f -> Printf.sprintf "%.6g" f
  | String s -> s
  | Bool b -> Bool.to_string b
  | Sexp s -> Sexp.to_string_mach s
  | Json _ -> Ppx_log_types.Tag_data.Without_type_label.to_string d
;;

let format_kv_value (v : string) : string =
  let len = String.length v in
  let mutable needs_quote = len = 0 in
  let mutable i = 0 in
  while (not needs_quote) && i < len do
    (* ------------------------------- UNSAFE ------------------------------- *)
    (* SAFETY: [0 <= i < len = String.length v] is enforced by the loop guard. *)
    let c = String.unsafe_get v i in
    (* ------------------------------- UNSAFE ------------------------------- *)
    if c <= ' ' || c = '"' || c = '=' then needs_quote <- true else i <- i + 1
  done;
  if needs_quote then Printf.sprintf "%S" v else v
;;

let extract_label_and_fields (data : Ppx_log_types.Message_data.t)
  : string option * (string * string) list
  =
  match data with
  | `String s -> Some s, []
  | `Sexp s -> Some (Sexp.to_string_mach s), []
  | `Structured ms ->
    let label =
      match Ppx_log_types.Message_sexp.label ms with
      | None -> None
      | Some (String s | String_literal s) -> if String.length s = 0 then None else Some s
    in
    let fields =
      List.map
        (fun (tag : Ppx_log_types.Log_tag.t) -> tag.name, render_tag_data tag.data)
        (Ppx_log_types.Message_sexp.tags ms)
    in
    label, fields
;;

let utc_iso8601_now () : string =
  let t = Unix.gettimeofday () in
  let tm = Unix.gmtime t in
  let ms = int_of_float ((t -. Float.floor t) *. 1000.0) in
  Printf.sprintf
    "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ"
    (tm.Unix.tm_year + 1900)
    (tm.Unix.tm_mon + 1)
    tm.Unix.tm_mday
    tm.Unix.tm_hour
    tm.Unix.tm_min
    tm.Unix.tm_sec
    ms
;;

(* - modules section - *)

module Entry = struct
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
  let to_text_line (e : t) : string =
    let buf = Buffer.create 128 in
    (match e.time with
     | Some ts ->
       Buffer.add_string buf ts;
       Buffer.add_char buf ' '
     | None -> ());
    Buffer.add_string buf (ppx_level_tag e.level);
    if e.tags <> []
    then (
      Buffer.add_string buf " [";
      List.iteri
        (fun i (k, v) ->
          if i > 0 then Buffer.add_char buf ' ';
          Buffer.add_string buf k;
          Buffer.add_char buf '=';
          Buffer.add_string buf (format_kv_value v))
        e.tags;
      Buffer.add_char buf ']');
    (match e.label with
     | Some lbl ->
       Buffer.add_char buf ' ';
       Buffer.add_string buf lbl
     | None -> ());
    List.iter
      (fun (k, v) ->
        Buffer.add_char buf ' ';
        if String.length k > 0
        then (
          Buffer.add_string buf k;
          Buffer.add_char buf '=');
        Buffer.add_string buf (format_kv_value v))
      e.fields;
    Buffer.contents buf
  ;;

  let to_sexp_line (e : t) : string =
    let time_part =
      match e.time with
      | None -> []
      | Some ts -> [ Sexp.List [ Sexp.Atom "time"; Sexp.Atom ts ] ]
    in
    let level_part =
      [ Sexp.List [ Sexp.Atom "level"; Sexp.Atom (ppx_level_sexp_atom e.level) ] ]
    in
    let tags_part =
      match e.tags with
      | [] -> []
      | ts ->
        [ Sexp.List
            (Sexp.Atom "tags"
             :: List.map (fun (k, v) -> Sexp.List [ Sexp.Atom k; Sexp.Atom v ]) ts)
        ]
    in
    let msg_part =
      [ Sexp.List [ Sexp.Atom "msg"; Ppx_log_types.Message_data.sexp_of_t_hum e.raw_data ]
      ]
    in
    Sexp.to_string_mach (Sexp.List (time_part @ level_part @ tags_part @ msg_part))
  ;;
end

module Sink = struct
  (* types *)
  type buffer = Entry.t list ref guarded
  type text_buffer = Buffer.t guarded
  type clock_fn = { now : unit -> string @@ portable } [@@unboxed]

  type t =
    | Null
    | Stderr of
        { format : format
        ; clock : clock_fn option
        ; lock : unit guarded
        }
    | Entry_buffer of
        { buf : buffer
        ; clock : clock_fn option
        }
    | Text_buffer of
        { format : format
        ; buf : text_buffer
        }

  (* constants *)
  let null = Null

  (* constructors *)
  let stderr
    ?(clock : (unit -> string) option @ portable = Some utc_iso8601_now)
    ~format
    ()
    =
    let clock =
      match clock with
      | None -> None
      | Some now -> Some { now }
    in
    Stderr { format; clock; lock = make_guarded (fun () -> ()) }
  ;;

  let create_buffer_stamped clock =
    let b = make_guarded (fun () -> ref []) in
    b, Entry_buffer { buf = b; clock }
  ;;

  let create_buffer () = create_buffer_stamped None

  let create_text_buffer ~format () =
    let b = make_guarded (fun () -> Buffer.create 256) in
    b, Text_buffer { format; buf = b }
  ;;

  (* functions *)
  let clock_of = function
    | Stderr { clock; _ } | Entry_buffer { clock; _ } -> clock
    | Null | Text_buffer _ -> None
  ;;

  let buffer_entries (b : buffer) : Entry.t list =
    extract_guarded b (fun r -> List.rev !r)
  ;;

  let buffer_drain (b : buffer) : Entry.t list =
    extract_guarded b (fun r ->
      let out = List.rev !r in
      r := [];
      out)
  ;;

  let buffer_clear (b : buffer) : unit = with_guarded b (fun r -> r := [])

  let text_buffer_contents (b : text_buffer) : string =
    extract_guarded b (fun buf -> Buffer.contents buf)
  ;;

  let format_entry format entry =
    match format with
    | Text -> Entry.to_text_line entry
    | Sexp -> Entry.to_sexp_line entry
  ;;

  let emit (sink : t) (entry : Entry.t) : unit =
    match sink with
    | Null -> ()
    | Stderr { format; clock; lock } ->
      let entry =
        match entry.time, clock with
        | None, Some { now } -> { entry with time = Some (now ()) }
        | _ -> entry
      in
      let line = format_entry format entry in
      with_guarded lock (fun () ->
        output_string Stdlib.stderr line;
        output_char Stdlib.stderr '\n';
        flush Stdlib.stderr)
    | Entry_buffer { buf = b; clock } ->
      (* Stamped at emission (not at replay) when the destination sink has a clock. *)
      let entry =
        match entry.time, clock with
        | None, Some { now } -> { entry with time = Some (now ()) }
        | _ -> entry
      in
      with_guarded b (fun r -> r := entry :: !r)
    | Text_buffer { format; buf } ->
      let line = format_entry format entry in
      with_guarded buf (fun b ->
        Buffer.add_string b line;
        Buffer.add_char b '\n')
  ;;
end

(* - types section - *)

type t =
  { min_level_rank : int Atomic.t
  ; tags : (string * string) list
  ; sink : Sink.t
  }

(* - functions section - *)

let level_to_string = function
  | Debug -> "debug"
  | Info -> "info"
  | Warn -> "warn"
  | Error -> "error"
  | Off -> "off"
;;

let level_of_string s =
  match String.lowercase_ascii (String.trim s) with
  | "debug" -> Some Debug
  | "info" -> Some Info
  | "warn" | "warning" -> Some Warn
  | "error" -> Some Error
  | "off" | "none" | "quiet" -> Some Off
  | _ -> None
;;

let format_of_string s =
  match String.lowercase_ascii (String.trim s) with
  | "text" -> Some Text
  | "sexp" -> Some Sexp
  | _ -> None
;;

let create ?(tags = []) ~min_level ~sink () =
  { min_level_rank = Atomic.make (level_rank min_level); tags; sink }
;;

let noop = { min_level_rank = Atomic.make (level_rank Off); tags = []; sink = Sink.null }
let with_tags t extra = if extra = [] then t else { t with tags = t.tags @ extra }
let set_level t lvl = Atomic.set t.min_level_rank (level_rank lvl)
let min_level t = rank_to_level (Atomic.get t.min_level_rank)

(** Single atomic load + integer comparison so disabled log sites never allocate. *)
let[@inline always] [@zero_alloc strict] would_log t lvl =
  ppx_level_rank lvl >= Atomic.get t.min_level_rank
;;

let buffered_child t =
  let buf, sink = Sink.create_buffer_stamped (Sink.clock_of t.sink) in
  buf, create ~min_level:(min_level t) ~sink ()
;;

let replay t entries =
  List.iter
    (fun (e : Entry.t) ->
      if would_log t (Some e.level)
      then (
        let entry = if t.tags = [] then e else { e with tags = t.tags @ e.tags } in
        Sink.emit t.sink entry))
    entries
;;

let emit_message
  ?(level : Ppx_log_types.Level.t = `Info)
  ?(time : string option)
  ?(tags : (string * string) list = [])
  (t : t)
  (raw_data : Ppx_log_types.Message_data.t)
  (source : Ppx_log_types.Message_source.t)
  : unit
  =
  if would_log t (Some level)
  then (
    let label, fields = extract_label_and_fields raw_data in
    let merged_tags =
      match t.tags, tags with
      | [], [] -> []
      | a, [] -> a
      | [], b -> b
      | a, b -> a @ b
    in
    let entry : Entry.t =
      { level; time; tags = merged_tags; label; fields; raw_data; source }
    in
    Sink.emit t.sink entry)
;;

(* - modules section - *)

module Syntax = struct
  module Ppx_log_syntax = struct
    (* types *)
    type time = string

    module Instance = struct
      (* types *)
      type nonrec t = t
      type return_type = unit

      (* constants *)
      let default = ()

      (* functions *)
      let[@inline always] [@zero_alloc strict] would_log t lvl = would_log t lvl

      let message ?level ?time ?tags t data source =
        emit_message ?level ?time ?tags t data source
      ;;
    end

    module Global = struct
      (* types *)
      type return_type = [ `Do_not_use_global_logging__pass_an_explicit_Atome_log_t ]

      (* constants *)
      let default = `Do_not_use_global_logging__pass_an_explicit_Atome_log_t

      (* functions *)
      let would_log (_ : Ppx_log_types.Level.t option) = false

      let message
        ?level:(_ : Ppx_log_types.Level.t option)
        ?time:(_ : time option)
        ?tags:(_ : (string * string) list option)
        (_ : Ppx_log_types.Message_data.t)
        (_ : Ppx_log_types.Message_source.t)
        =
        default
      ;;
    end

    module Portable = struct
      module Instance = Instance
      module Global = Global
    end
  end
end
