#import "../common/template.typ": *
#import "../common/notation.typ": *

= Isotopic Depletion Solver (CRAM & Predictor-Corrector Burnup) <sec:num-depletion>

This chapter specifies the integration of the stiff Bateman system (Document 1, Section 4.1, Eqs. (4.1)--(4.2)) and its coupling to the flux over multi-day burnup steps. The Bateman integration of every burnup cycle runs on the CPU (`atome-depletion`), whichever backend solves the flux; a batched GPU CRAM-16 kernel exists alongside (@sec:num-cram-gpu), but the burnup stepper does not call it.

== Stiffness of the Bateman Matrix <sec:num-bateman-stiff>

Under piecewise-constant or interpolated group flux $phi(rvec, t)$, the Bateman matrix $Amat in RR^(N_"nuc" times N_"nuc")$ contains decay constants from $lambda_k tilde.op 10^(-17) thin "s"^(-1)$ ($attach("U", tl: 238)$) up to $lambda_k tilde.op 10^5 thin "s"^(-1)$ (short-lived fission fragments). Over a fast-reactor burnup step $Delta t tilde.op 0.86$--$4.3 times 10^6 thin "s"$ ($10$--$50 thin "EFPD"$), the dimensionless norm reaches
$ norm(Amat Delta t)_infinity tilde.op 10^(11) #[--] 10^(12), $ <eq:bateman-norm>
while the eigenvalues of $Amat Delta t$ cluster in a narrow wedge around the negative real axis $RR^-$ (except for minor complex pairs from cyclic $(n,gamma)$/$(n,2n)$/$alpha$-decay loops) @pusa2011. Explicit Runge--Kutta and Taylor methods are unusable at such norms; *Atome* evaluates $Nvec (t + Delta t) = exp(Amat Delta t) Nvec (t)$ by the *Chebyshev Rational Approximation Method (CRAM)*. The chain is the tracked-nuclide list given to `BundleBatemanBuilder`. Full chains carry 250--1,500 nuclides; the shipped `deplete-demo` cycle tracks three heavy nuclides, and the GPU benchmark (@sec:num-cram-gpu) a 16-nuclide closed chain.

== Chebyshev Rational Approximation Method (CRAM-14 / CRAM-16) <sec:num-cram>

Let $r_(K,K)(z) = p_K (z) slash q_K (z)$ be the best uniform rational approximation of order $K in {14, 16}$ to $e^z$ on $z in (-infinity, 0]$ @pusa2011. Because $Amat$ is real and $q_K$ has $K slash 2$ complex-conjugate pole pairs ${theta_k, overline(theta)_k}_(k=1)^(K slash 2)$ ($7$ for CRAM-14, $8$ for CRAM-16), the *Partial Fraction Decomposition (PFD)* form needs only $K slash 2$ shifted solves:
$ Nvec (t + Delta t) approx alpha_0 Nvec (t) + 2 thin RealPart sum_(k=1)^(K/2) (Amat Delta t - theta_k Imat)^(-1) alpha_k Nvec (t), $ <eq:cram-pfd>
where $alpha_0 = lim_(z -> -infinity) r_(K,K)(z)$ ($1.83 times 10^(-14)$ for CRAM-14, $2.12 times 10^(-16)$ for CRAM-16) and ${alpha_k, theta_k} subset CC$ are fixed constants. CRAM-14 takes Pusa's high-precision partial-fraction table @pusa2016, from which its IPF factors are derived algebraically; CRAM-16 takes the poles and IPF residues of Isotalo and Pusa @isotalo2016, also used by OpenMC @romano2015. `CramConfig::default()` selects CRAM-16 in IPF form with $M_"sub" = 1$ and negative-density clamping, the settings every driver uses.

=== Incomplete Partial Fraction (IPF) Stabilization & Substepping

In `f64` arithmetic, summing @eq:cram-pfd can lose accuracy to cancellation between large complex residues when nuclide densities span many orders of magnitude. Following Isotalo and Pusa @isotalo2016, *Atome* provides two safeguards:
1. *Incomplete Partial Fraction (IPF) form (default):* the approximation is applied as a product of $K slash 2$ factors,
   $ r_(K,K)(Amat Delta t) = alpha_0 product_(k=1)^(K/2) (Imat + 2 thin RealPart (tilde(alpha)_k (Amat Delta t - theta_k Imat)^(-1))), $ <eq:cram-ipf>
   with the same $K slash 2$ shifted solves and no sum of large terms @isotalo2016. The M4 scalar test bounds $abs(r(x) - e^x)$ at sample points $x in [-10^(12), 0]$ by $10^(-15)$ for IPF-16, against $5 times 10^(-14)$ for PFD-16 and $3 times 10^(-14)$ for both CRAM-14 forms.
2. *Fixed substepping:* an integer $M_"sub" >= 1$ (default $1$) applies the approximation $M_"sub"$ times with $h = Delta t slash M_"sub"$ @isotalo2016. CRAM is accurate along the whole negative real axis, so $M_"sub"$ is not tied to $norm(Amat Delta t)$. Every driver runs $M_"sub" = 1$; the M4 tests also run $M_"sub" = 4$ and $10$.

=== Sparsity Exploitation, Symbolic & Numeric LU Reuse

Each nuclide has few decay and transmutation transitions, so $Amat$ is very sparse. Every matrix is first brought to canonical CSR form (sorted columns, explicit diagonal; Creusot obligation C9). The sparsity pattern of $(Amat h - theta_k Imat)$ is the same for all poles, substeps, and zones, and its entries do not change across the $M_"sub"$ substeps of one CRAM call:
1. A fill-reducing *minimum-degree ordering* $upright(P)_"perm"$ of $Amat + Amat^T$ (`SymbolicOrdering::compute_min_degree`, with clique insertion capped at $48$ neighbours so that dense fission hubs stay cheap) is computed once per `BurnupStepper`, from the first zone's matrix, and shared by all zones, poles, and steps.
2. Each pole matrix is factored once per CRAM call by a left-looking Gilbert--Peierls @gilbert1988 sparse complex LU with threshold partial pivoting (the diagonal is kept when it is at least $0.1$ of the column maximum), and the $K slash 2$ factors $(L_k, U_k)$ serve all $M_"sub"$ substeps. A time-varying corrector (@sec:num-dep-coupling) makes several CRAM calls per step, each with its own numeric factorization over the shared ordering.
3. Independent burnup zones are depleted in parallel across `rayon` threads.

#algorithm-box([Substepped CRAM-$K$ (IPF / PFD) Bateman Depletion Step (`CramFactorizedStep`)])[
  + Canonicalize the sparse CSR matrix $Amat$ (Document 1, Eq. (4.2)) and set $h = Delta t slash M_"sub"$ ($M_"sub" >= 1$, default $1$).
  + Reuse the cached minimum-degree ordering $upright(P)_"perm"$ (computed on first use) and factor $(Amat h - theta_k Imat) = L_k U_k$ for $k = 1, dots, K slash 2$.
  + $Nvec <- Nvec (t)$
  + *if* `form == Ipf` *then*
    + *for* $s = 1, dots, M_"sub"$ *do*
      + *for* $k = 1, dots, K slash 2$ *do*
        + Triangular solves $(L_k U_k) y_k = Nvec$ in complex `f64` (real right-hand side, cached factors).
        + $Nvec <- Nvec + 2 thin RealPart (tilde(alpha)_k y_k)$
      + *end for*
      + $Nvec <- alpha_0 Nvec$
    + *end for*
  + *else* (`Pfd`)
    + *for* $s = 1, dots, M_"sub"$ *do*
      + $Nvec <- alpha_0 Nvec + 2 thin RealPart sum_(k=1)^(K slash 2) (L_k U_k)^(-1) (alpha_k Nvec)$
    + *end for*
  + *end if*
  + Clamp negative round-off ($N_k <- max(0, N_k)$) and return a `ClampSummary`: clamped density relative to the positive total, flagged above $10^(-10)$; the burnup stepper reports the worst value and the number of flagged zones per step.
] <alg:cram16>

Closed-chain atom conservation and the heavy-metal consumption against the fission energy (about $1.05 thin "g/MWd"$, within $5 thin %$) are checked by the M4 test suite, not at run time.

_Implementation:_ `atome-depletion::cram` (`CramConfig`, `CramFactorizedStep`, `deplete_zones_parallel`), `atome-depletion::sparse_lu`, `atome-depletion::c64`; `atome-kernel::bateman` (C9) and `atome-kernel::cram_ctrl` (C10).

=== Batched GPU CRAM-16 <sec:num-cram-gpu>

`atome-cuda::cram_gpu` (feature `cuda`) runs CRAM-16 in IPF form on many zones that share one CSR pattern. One CUDA thread owns one zone: it scatters $(Amat h - theta_k Imat)$ into a dense $N_"nuc" times N_"nuc"$ complex workspace and solves it by Gaussian elimination with partial pivoting, refactoring for every pole and substep (no factor reuse). Launches are chunked to at most 2,048 zones and $300 thin "MiB"$ of workspace ($16 N_"nuc"^2$ bytes per zone), and the host checks each zone's atom balance. The kernel serves the `DepletionEngine` implementation `CudaDepletionEngine` (constant flux), the CPU-oracle parity suite (maximum relative difference $4.0 times 10^(-15)$ from CPU CRAM, gate $10^(-12)$), a 256-zone parity gate that `deplete-demo` runs on CUDA hosts, and `gpu-kernels-bench`: 16,384 zones of a 16-nuclide closed chain in $8$ chunks take $0.026 thin "s"$ on the RTX PRO 6000 Blackwell, with atom balance $2.0 times 10^(-15)$ (`docs/results_gpu/g4/m8b_summary.csv`). Full-core 3D 33-group coupled CE/LI depletion on the CPU is exposed via `deplete-3d-bench` (`--solver fvm|nem`, `--bundle`); GPU CRAM inside a coupled depletion cycle is not yet implemented.

== Flux--Depletion Coupling Schemes <sec:num-dep-coupling>

Neutron spectra $phi(rvec, t)$ evolve as fissile isotopes burn and plutonium breeds, so constant-flux integration over a $10$--$50 thin "EFPD"$ step has first-order $O(Delta t)$ error. Following Isotalo and Aarnio @isotalo2011, `BurnupStepper` offers three schemes (@tab:burnup-coupling). Both predictor-corrector schemes integrate their time-varying matrix $Amat(tau)$, $tau in [0, 1]$, with a fourth-order commutator-free Magnus scheme (CF4) @blanes2006 of two CRAM exponentials:
$ Nvec_(n+1) = exp(Delta t (w_- Amat_1 + w_+ Amat_2)) thin exp(Delta t (w_+ Amat_1 + w_- Amat_2)) thin Nvec_n, $ <eq:cf4>
with $Amat_(1,2) = Amat(1/2 minus.plus sqrt(3) slash 6)$ at the Gauss nodes and $w_(plus.minus) = 1/4 plus.minus sqrt(3) slash 6$. For the linear CE/LI interpolant the two exponents reduce to $5/12 Amat_n + 1/12 Amat_"pred"$ and $1/12 Amat_n + 5/12 Amat_"pred"$, non-negative combinations of Metzler matrices, so each remains a valid Bateman generator. The quadratic LE/QI weights can be negative: when an exponent loses the Metzler sign pattern (entrywise test, relative tolerance $10^(-14)$), the step falls back to `n_quad_substeps` (default $8$) midpoint CRAM substeps on Metzler-clamped matrices, second-order accurate, and `BurnupStepStats` counts the fallbacks.

#figure(
  table(
    columns: (1fr, 2fr, 1.3fr),
    [*Scheme*], [*Matrix across $[t_n, t_(n+1)]$*], [*Cost, order & use*],
    [Constant Euler], [$Amat(Nvec_n, phi_n)$], [$1$ CRAM call; diagnostic baseline, $O(Delta t)$],
    [*CE/LI* @isotalo2011 (`BurnupConfig::default()`)], [Predictor: CRAM with $Amat_n = Amat(Nvec_n, phi_n)$ gives $Nvec^"pred"_(n+1)$; a flux solve there gives $Amat_"pred"$. Corrector: $Amat(tau) = (1 - tau) Amat_n + tau Amat_"pred"$, integrated from $Nvec_n$ by @eq:cf4], [$3$ CRAM calls and one extra flux solve per step; $O(Delta t^2)$; `fast` tier],
    [*LE/QI* @isotalo2011], [Predictor: $Amat(tau) = (1 + tau Delta t slash h_(n-1)) Amat_n - (tau Delta t slash h_(n-1)) Amat_(n-1)$ (Metzler-clamped), integrated by @eq:cf4. Corrector: quadratic Lagrange interpolation through $(Amat_(n-1), Amat_n, Amat_"pred")$ at $(t_(n-1), t_n, t_(n+1))$, integrated by @eq:cf4. CE/LI at the first step and after `reset_history()`], [$4$ CRAM calls and one extra flux solve per step; $O(Delta t^3)$; `deplete-demo` and the OECD/NEA burnup from the `standard` tier up],
  ),
  caption: [Flux--depletion predictor-corrector coupling schemes. $h_(n-1)$ is the previous step length; each CRAM call factors the $K slash 2$ pole matrices once.],
) <tab:burnup-coupling>

On a coupled two-zone `RZ` cycle, the M4 suite fits convergence orders of at least $0.90$ (constant Euler), $1.85$ (CE/LI), and $2.80$ (LE/QI) against a 64-step LE/QI reference.

*Poison substepping.* A step is split while a transient window is open and the equilibrium $attach("Xe", tl: 135) + attach("Sm", tl: 149)$ absorption fraction exceeds $50 thin "pcm"$. The fraction is either supplied by the caller or estimated, volume-weighted, from inventories saturated over the window (`estimate_equilibrium_poison_abs_fraction_pcm`). The window ($40 thin "h"$ by default) opens at start-up, at `reset_history()` after a discontinuous control or power change, and when the power (or the volume-weighted flux) changes by more than $5 thin %$ between steps. Inside it the step is cut into substeps of at most $2 thin "h"$, each a full predictor-corrector step with its own flux solve, and the remainder of the step beyond the window is one substep. In a fast spectrum the estimate stays below $50 thin "pcm"$ (M4 test), so SFR cycles are not split; the mechanism serves thermal-spectrum modes.

_Implementation:_ `atome-depletion::coupling` (`BurnupStepper`, `BurnupConfig`, `integrate_celi_cf4`, `integrate_time_varying_bateman`); `CramDepletionEngine` applies the same schemes to one zone from flux snapshots.
