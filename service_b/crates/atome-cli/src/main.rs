//! Binary CLI entrypoint forwarding process arguments to [`atome_cli::run`].

fn main() -> std::process::ExitCode {
    atome_cli::run()
}
