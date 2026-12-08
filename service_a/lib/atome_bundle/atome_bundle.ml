let version = Atome_endf.version
let sha256_hex s = Digestif.SHA256.(digest_string s |> to_hex)
