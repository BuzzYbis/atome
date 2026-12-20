// SPDX-License-Identifier: MIT

//! The ensemble runner.
//!
//! An ensemble is a list of replica inputs (sampled multipliers, or the points of a parametric
//! sweep) and a [`BatchSolver`] that turns a batch of inputs into a batch of outputs. The runner
//! cuts the replicas into batches of at most [`BatchSolver::max_batch`], keeps them in replica
//! order and summarizes every output. Three solvers implement the trait:
//! - [`ReplicaLoop`]: independent single-core solves (Phase 1), in parallel or one by one;
//! - the GPU replica sessions and the warp-batched kernels of `atome-cli` (Phases 1 and 2).
//!
//! Because a replica's input is a pure function of the seed and its index, and every solve is
//! deterministic, a replica re-solved alone reproduces its ensemble result.

use std::fmt::Write as _;
use std::time::Instant;

use rayon::prelude::*;

use crate::UqError;
use crate::stats::{OutputSummary, summarize};

// - traits section                                                                   - //

/// Solves batches of replicas.
pub trait BatchSolver {
    /// Labels of the outputs every solve returns.
    fn output_names(&self) -> Vec<String>;

    /// Largest batch one call accepts.
    fn max_batch(&self) -> usize;

    /// Solves the replicas `first..first + inputs.len()`; returns one output row per replica, in
    /// order.
    ///
    /// # Errors
    /// Returns [`UqError`] if a replica fails.
    fn solve_batch(
        &mut self,
        first: usize,
        inputs: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, UqError>;
}

/// Solves one replica on its own.
pub trait ReplicaSolver: Sync {
    /// Labels of the outputs.
    fn output_names(&self) -> Vec<String>;

    /// Solves replica `replica` with its input row.
    ///
    /// # Errors
    /// Returns [`UqError`] if the solve fails.
    fn solve(&self, replica: usize, input: &[f64]) -> Result<Vec<f64>, UqError>;
}

// - structures section                                                               - //

/// Independent replica solves as a [`BatchSolver`]: in parallel (`rayon`) or one by one. The
/// results are identical either way, in replica order.
pub struct ReplicaLoop<'a, S: ReplicaSolver> {
    /// The single-replica solver.
    pub solver: &'a S,
    /// Whether replicas run in parallel.
    pub parallel: bool,
}

impl<S: ReplicaSolver> BatchSolver for ReplicaLoop<'_, S> {
    // required functions
    fn output_names(&self) -> Vec<String> {
        self.solver.output_names()
    }

    fn max_batch(&self) -> usize {
        usize::MAX
    }

    fn solve_batch(
        &mut self,
        first: usize,
        inputs: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, UqError> {
        if self.parallel {
            inputs
                .par_iter()
                .enumerate()
                .map(|(i, x)| self.solver.solve(first + i, x))
                .collect()
        } else {
            inputs
                .iter()
                .enumerate()
                .map(|(i, x)| self.solver.solve(first + i, x))
                .collect()
        }
    }
}

/// A finished ensemble.
#[derive(Clone, Debug)]
pub struct EnsembleRun {
    /// Input labels.
    pub param_names: Vec<String>,
    /// Output labels.
    pub output_names: Vec<String>,
    /// Inputs, `[replica][parameter]`.
    pub inputs: Vec<Vec<f64>>,
    /// Outputs, `[replica][output]`.
    pub outputs: Vec<Vec<f64>>,
    /// Statistics of each output.
    pub summaries: Vec<OutputSummary>,
    /// Batches the solver was called with.
    pub batches: usize,
    /// Wall time of the solves `[s]`.
    pub wall_s: f64,
    /// Replicas the summaries cover (every replica, or the finite ones after
    /// [`EnsembleRun::summarize_finite`]).
    pub summarized: usize,
}

// - functions section                                                                - //

/// Runs the ensemble of `inputs` through `solver`, in batches of at most its `max_batch`.
///
/// # Errors
/// Returns [`UqError::InvalidInput`] for an empty ensemble, inconsistent rows or a solver that
/// returns the wrong number of rows or outputs, and the solver's errors.
pub fn run_ensemble(
    param_names: &[String],
    inputs: Vec<Vec<f64>>,
    solver: &mut dyn BatchSolver,
) -> Result<EnsembleRun, UqError> {
    if inputs.is_empty() || inputs.iter().any(|r| r.len() != param_names.len()) {
        return Err(UqError::InvalidInput(format!(
            "{} replica rows for {} parameters",
            inputs.len(),
            param_names.len()
        )));
    }
    let output_names = solver.output_names();
    let step = solver.max_batch().max(1);
    let t0 = Instant::now();
    let mut outputs = Vec::with_capacity(inputs.len());
    let mut batches = 0_usize;
    for (b, chunk) in inputs.chunks(step).enumerate() {
        let rows = solver.solve_batch(b * step, chunk)?;
        if rows.len() != chunk.len() || rows.iter().any(|r| r.len() != output_names.len())
        {
            return Err(UqError::InvalidInput(format!(
                "solver returned {} rows for {} replicas",
                rows.len(),
                chunk.len()
            )));
        }
        outputs.extend(rows);
        batches += 1;
    }
    let wall_s = t0.elapsed().as_secs_f64();
    let summaries = summarize(&output_names, &inputs, &outputs);
    let summarized = inputs.len();
    Ok(EnsembleRun {
        param_names: param_names.to_vec(),
        output_names,
        inputs,
        outputs,
        summaries,
        batches,
        wall_s,
        summarized,
    })
}

impl EnsembleRun {
    /// One row per replica: `replica,seed,<inputs>,<outputs>`.
    #[must_use]
    pub fn replicas_csv(&self, seed: u64) -> String {
        let mut csv = String::from("replica,seed");
        for p in &self.param_names {
            let _ = write!(csv, ",{p}");
        }
        for o in &self.output_names {
            let _ = write!(csv, ",{o}");
        }
        csv.push('\n');
        for (r, (x, y)) in self.inputs.iter().zip(&self.outputs).enumerate() {
            let _ = write!(csv, "{r},{seed}");
            for v in x.iter().chain(y) {
                let _ = write!(csv, ",{v:.12e}");
            }
            csv.push('\n');
        }
        csv
    }

    /// One row per output: moments, Wilks order and bounds, and the Spearman correlation with
    /// each parameter.
    #[must_use]
    pub fn summary_csv(&self, seed: u64) -> String {
        let mut csv = String::from(
            "output,n_replicas,seed,mean,std,wilks_order,lower_95_95,upper_95_95,two_sided_wilks_order,two_sided_lower_95_95,two_sided_upper_95_95",
        );
        for p in &self.param_names {
            let _ = write!(csv, ",spearman_{p}");
        }
        csv.push_str(",wall_s,batches\n");
        let bound =
            |b: Option<f64>| b.map_or_else(|| "NA".to_owned(), |v| format!("{v:.10e}"));
        for s in &self.summaries {
            let _ = write!(
                csv,
                "{},{},{seed},{:.10e},{:.6e},{},{},{},{},{},{}",
                s.name,
                self.summarized,
                s.moments.mean,
                s.moments.std,
                s.wilks.order,
                bound(s.wilks.lower),
                bound(s.wilks.upper),
                s.wilks_two_sided.order,
                bound(s.wilks_two_sided.lower),
                bound(s.wilks_two_sided.upper)
            );
            for r in &s.spearman {
                let _ = write!(csv, ",{r:.4}");
            }
            let _ = writeln!(csv, ",{:.3},{}", self.wall_s, self.batches);
        }
        csv
    }

    /// Replicas whose outputs are all finite (a failed replica carries `NaN` outputs).
    #[must_use]
    pub fn finite_replicas(&self) -> Vec<usize> {
        (0..self.outputs.len())
            .filter(|&r| self.outputs[r].iter().all(|v| v.is_finite()))
            .collect()
    }

    /// Recomputes the summaries over the replicas whose outputs are all finite; the failed
    /// replicas stay in the replica table. Returns how many replicas were left out.
    pub fn summarize_finite(&mut self) -> usize {
        let keep = self.finite_replicas();
        let inputs: Vec<Vec<f64>> =
            keep.iter().map(|&r| self.inputs[r].clone()).collect();
        let outputs: Vec<Vec<f64>> =
            keep.iter().map(|&r| self.outputs[r].clone()).collect();
        self.summaries = summarize(&self.output_names, &inputs, &outputs);
        self.summarized = keep.len();
        self.outputs.len() - keep.len()
    }

    /// Summary of the output `name`.
    #[must_use]
    pub fn summary(&self, name: &str) -> Option<&OutputSummary> {
        self.summaries.iter().find(|s| s.name == name)
    }

    /// Column of the output `name`, `[replica]`.
    #[must_use]
    pub fn output(&self, name: &str) -> Option<Vec<f64>> {
        let o = self.output_names.iter().position(|n| n == name)?;
        Some(self.outputs.iter().map(|r| r[o]).collect())
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::float_cmp,
        reason = "tests unwrap fixtures and compare deterministic results exactly"
    )]
    use super::*;

    struct Square;

    impl ReplicaSolver for Square {
        fn output_names(&self) -> Vec<String> {
            vec!["y".to_owned(), "replica".to_owned()]
        }

        fn solve(&self, replica: usize, input: &[f64]) -> Result<Vec<f64>, UqError> {
            Ok(vec![
                input[0] * input[0] + input[1],
                atome_kernel::cast::usize_to_f64(replica),
            ])
        }
    }

    /// A batch solver that only accepts batches of 7.
    struct Sevens(usize);

    impl BatchSolver for Sevens {
        fn output_names(&self) -> Vec<String> {
            vec!["y".to_owned(), "replica".to_owned()]
        }

        fn max_batch(&self) -> usize {
            7
        }

        fn solve_batch(
            &mut self,
            first: usize,
            inputs: &[Vec<f64>],
        ) -> Result<Vec<Vec<f64>>, UqError> {
            self.0 += 1;
            inputs
                .iter()
                .enumerate()
                .map(|(i, x)| Square.solve(first + i, x))
                .collect()
        }
    }

    #[test]
    fn batches_keep_replica_order_and_match_the_loop() {
        let names = vec!["a".to_owned(), "b".to_owned()];
        let inputs: Vec<Vec<f64>> = (0..61)
            .map(|i| {
                let x = atome_kernel::cast::usize_to_f64(i);
                vec![1.0 + 0.01 * x, -0.002 * x]
            })
            .collect();
        let par = run_ensemble(
            &names,
            inputs.clone(),
            &mut ReplicaLoop {
                solver: &Square,
                parallel: true,
            },
        )
        .unwrap();
        let mut sevens = Sevens(0);
        let batched = run_ensemble(&names, inputs, &mut sevens).unwrap();
        assert_eq!(sevens.0, 9);
        assert_eq!(batched.batches, 9);
        assert_eq!(par.outputs, batched.outputs);
        for (r, row) in batched.outputs.iter().enumerate() {
            assert_eq!(row[1], atome_kernel::cast::usize_to_f64(r));
        }
        let s = par.summary("y").unwrap();
        assert_eq!(s.wilks.order, 1);
        assert!(s.spearman[0] > 0.99 && s.spearman[1] < -0.99);
        assert_eq!(par.replicas_csv(3).lines().count(), 62);
        assert!(par.summary_csv(3).contains("spearman_a"));
    }

    #[test]
    fn failed_replicas_stay_in_the_table_and_leave_the_statistics() {
        let names = vec!["a".to_owned(), "b".to_owned()];
        let inputs: Vec<Vec<f64>> = (0..62)
            .map(|i| vec![1.0 + 0.01 * atome_kernel::cast::usize_to_f64(i), 0.0])
            .collect();
        let mut run = run_ensemble(
            &names,
            inputs,
            &mut ReplicaLoop {
                solver: &Square,
                parallel: false,
            },
        )
        .unwrap();
        run.outputs[5] = vec![f64::NAN; 2];
        run.outputs[40][0] = f64::INFINITY;
        assert_eq!(run.summarize_finite(), 2);
        assert_eq!(run.summarized, 60);
        assert_eq!(run.finite_replicas().len(), 60);
        let s = run.summary("y").unwrap();
        assert!(s.moments.mean.is_finite());
        assert_eq!(s.wilks.order, 1);
        // The failed replicas stay in the replica table; the summary counts the solved ones.
        assert_eq!(run.replicas_csv(1).lines().count(), 63);
        assert!(
            run.summary_csv(1)
                .lines()
                .nth(1)
                .unwrap()
                .starts_with("y,60,")
        );
    }

    #[test]
    fn malformed_ensembles_are_refused() {
        let names = vec!["a".to_owned(), "b".to_owned()];
        let mut lp = ReplicaLoop {
            solver: &Square,
            parallel: false,
        };
        assert!(run_ensemble(&names, vec![], &mut lp).is_err());
        assert!(run_ensemble(&names, vec![vec![1.0]], &mut lp).is_err());
    }
}
