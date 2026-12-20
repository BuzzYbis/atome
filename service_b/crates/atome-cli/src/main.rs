// SPDX-License-Identifier: MIT

//! Binary CLI entrypoint forwarding process arguments to [`atome_cli::run`].

// - constants section                                                                - //

/// Stack size of the global rayon workers: the command runs on one of them, so it keeps the
/// 8 MiB the main thread would have had.
const WORKER_STACK_BYTES: usize = 8 << 20;

// ------------------------------------------------------------------------------------ //
// - main section                                                                     - //
// ------------------------------------------------------------------------------------ //

fn main() -> std::process::ExitCode {
    // An already-initialized global pool is kept as is (the error only reports that case).
    let _ = rayon::ThreadPoolBuilder::new()
        .stack_size(WORKER_STACK_BYTES)
        .build_global();
    // Running the command on a pool worker lets every nested parallel kernel take rayon's
    // work-stealing fast path, instead of injecting a job and parking the main thread on a
    // condition variable for each of the thousands of short parallel regions in a solve.
    rayon::scope(|_| atome_cli::run())
}
