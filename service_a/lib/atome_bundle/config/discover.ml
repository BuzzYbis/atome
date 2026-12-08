let () =
  let module C = Configurator.V1 in
  C.main ~name:"hdf5" (fun c ->
    let default : C.Pkg_config.package_conf =
      if Sys.file_exists "/opt/homebrew/opt/hdf5/include/hdf5.h"
      then
        { cflags = [ "-I/opt/homebrew/opt/hdf5/include" ]
        ; libs = [ "-L/opt/homebrew/opt/hdf5/lib"; "-lhdf5" ]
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
    C.Flags.write_sexp "c_flags.sexp" conf.cflags;
    C.Flags.write_sexp "c_library_flags.sexp" conf.libs)
;;
