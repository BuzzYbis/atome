(* SPDX-License-Identifier: MIT *)

(** HDF5 compile and link flags, plus the C23 language flag for the stubs.

    The stubs are written in C23 (constexpr, nullptr, [= {}] initializers, bool /
    static_assert / alignof keywords, attributes). [-std=c23] is preferred; the older
    spelling [-std=c2x] is accepted only when the same probe, using those features,
    compiles unchanged with it (GCC 13). Anything older is rejected with a clear message
    instead of a wall of syntax errors. *)

(* - constants section - *)

let c23_probe =
  {|#include <stddef.h>
#include <stdint.h>
static_assert(sizeof(double) == 8U, "binary64");
constexpr int32_t k_n = 4;
[[noreturn]] static void die(void) { for (;;) { } }
int main(void)
{
    int32_t a[k_n] = {};
    int32_t* p = nullptr;
    bool ok = (p == nullptr) && alignof(int32_t) >= 1U;
    if (!ok) { die(); }
    return (int)a[0];
}
|}
;;

(* -------------------------------------------------------------------------- *)
(* - main section - *)
(* -------------------------------------------------------------------------- *)

let () =
  let module C = Configurator.V1 in
  C.main ~name:"hdf5" (fun c ->
    let std_flag =
      match
        List.find_opt
          (fun flag -> C.c_test c ~c_flags:[ flag ] c23_probe)
          [ "-std=c23"; "-std=c2x" ]
      with
      | Some flag -> flag
      | None ->
        let cc = Option.value (C.ocaml_config_var c "c_compiler") ~default:"cc" in
        C.die
          "Service A's HDF5 stubs are C23 and %S compiles neither -std=c23 nor -std=c2x \
           with constexpr / nullptr / {} initializers: use GCC >= 13 or Clang >= 18 \
           (create the opam switch with CC=<that compiler>)."
          cc
    in
    let default : C.Pkg_config.package_conf =
      if Sys.file_exists "/opt/homebrew/opt/hdf5/include/hdf5.h"
      then
        { cflags = [ "-I/opt/homebrew/opt/hdf5/include" ]
        ; libs = [ "-L/opt/homebrew/opt/hdf5/lib"; "-lhdf5" ]
        }
      else if Sys.file_exists "/usr/include/hdf5/serial/hdf5.h"
      then
        { cflags = [ "-I/usr/include/hdf5/serial" ]
        ; libs = [ "-L/usr/lib/x86_64-linux-gnu/hdf5/serial"; "-lhdf5" ]
        }
      else { cflags = []; libs = [ "-lhdf5" ] }
    in
    let conf =
      match C.Pkg_config.get c with
      | None -> default
      | Some pc ->
        (match C.Pkg_config.query pc ~package:"hdf5" with
         | None -> default
         | Some deps -> deps)
    in
    C.Flags.write_sexp "c_flags.sexp" (std_flag :: conf.cflags);
    C.Flags.write_sexp "c_library_flags.sexp" conf.libs)
;;
