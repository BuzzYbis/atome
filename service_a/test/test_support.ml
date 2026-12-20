(* SPDX-License-Identifier: MIT *)

(** Shared filesystem and fixture utilities for the Service A test suite. *)

(* - functions section - *)

(** Removes a temporary bundle output directory and its standard output files. *)
let cleanup_bundle_dir dir =
  let manifest_path = Filename.concat dir "manifest.json" in
  let h5_path = Filename.concat dir "bundle.h5" in
  (try Sys.remove manifest_path with
   | _ -> ());
  (try Sys.remove h5_path with
   | _ -> ());
  try Unix.rmdir dir with
  | _ -> ()
;;

(** Reads the full byte contents of [path] in binary mode. *)
let read_all_file path =
  let ic = open_in_bin path in
  Fun.protect
    ~finally:(fun () -> close_in ic)
    (fun () ->
      let len = in_channel_length ic in
      really_input_string ic len)
;;

(** Returns [true] iff [needle] occurs anywhere in [haystack]. *)
let contains_substring ~needle haystack =
  let n = String.length needle in
  let h = String.length haystack in
  let rec loop i =
    if i + n > h
    then false
    else if String.sub haystack i n = needle
    then true
    else loop (i + 1)
  in
  loop 0
;;

(** Locates a test fixture file across dune sandbox relative directories. *)
let find_fixture rel_path =
  let candidates =
    [ Filename.concat "fixtures" rel_path; Filename.concat "test/fixtures" rel_path ]
  in
  match List.find_opt Sys.file_exists candidates with
  | Some p -> p
  | None -> failwith ("fixture not found in sandbox: " ^ rel_path)
;;

(** Counts lines in [deck] whose trimmed contents equal [target]. *)
let count_lines_equal deck target =
  List.fold_left
    (fun acc l -> if String.trim l = target then acc + 1 else acc)
    0
    (String.split_on_char '\n' deck)
;;
