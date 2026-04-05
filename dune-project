(lang dune 3.22)

(name atome)

(using oxcaml 0.1)

(generate_opam_files true)

(source
 (github BuzzYbis/atome))

(authors "BuzzY_ <contact@buzzybis.com>")

(maintainers "BuzzY_ <contact@buzzybis.com>")

(license MIT)

(documentation https://atome.buzzybis.com)

(package
 (name atome)
 (synopsis "A fast and predictable nuclear simulation software written in OxCaml.")
 (description "A fast and predictable nuclear simulation software written in OxCaml.
               Aiming to enable simulation for multiple type of nuclear reactor.")
 (depends ocaml)
 (tags
  ("nuclear simulation" "physics simulation" "numerical methods" "Jacobian-Free Newton-Krylov method")))

; See the complete stanza docs at https://dune.readthedocs.io/en/stable/reference/dune-project/index.html
