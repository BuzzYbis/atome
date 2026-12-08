#import "../common/template.typ": *
#import "../common/notation.typ": *

= Isotopic Depletion Solver (CRAM & Predictor-Corrector Burnup) <sec:num-depletion>

This chapter specifies the numerical integration of the stiff Bateman depletion system (Document 1, Section 4.1, Eqs. (4.1)--(4.2)) and the high-order flux--depletion coupling across multi-hundred-day irradiation cycles.

== Stiffness of the Bateman Matrix <sec:num-bateman-stiff>

Under piecewise-constant or interpolated group flux $phi(rvec, t)$, the Bateman matrix $Amat in RR^(N_"nuc" times N_"nuc")$ ($N_"nuc" approx 250$--$1500$ nuclides) contains decay constants spanning from $lambda_k tilde.op 10^(-17) thin "s"^(-1)$ ($attach("U", tl: 238)$) up to $lambda_k tilde.op 10^5 thin "s"^(-1)$ (short-lived fission fragments). Over a typical fast-reactor burnup step $Delta t tilde.op 0.86$--$4.3 times 10^6 thin "s"$ ($10$--$50 thin "EFPD"$), the dimensionless matrix norm reaches
$ norm(Amat Delta t)_infinity tilde.op 10^(11) #[--] 10^(12), $ <eq:bateman-norm>
while all eigenvalues of $Amat Delta t$ lie tightly clustered in a narrow wedge around the negative real axis $RR^-$ (except for minor complex pairs from cyclic $(n,gamma)$/$(n,2n)$/$alpha$-decay loops) @pusa2011. Classical explicit Runge--Kutta and Taylor methods fail catastrophically on @eq:bateman-norm; *Atome* solves $Nvec (t + Delta t) = exp(Amat Delta t) Nvec (t)$ via the *Chebyshev Rational Approximation Method (CRAM)*.

== Chebyshev Rational Approximation Method (CRAM-14 / CRAM-16) <sec:num-cram>

Let $r_(K,K)(z) = p_K (z) / q_K (z)$ be the optimal uniform Chebyshev rational approximation of order $K in {14, 16}$ to $e^z$ on the negative real axis $z in (-infinity, 0]$ @pusa2011. Because $Amat$ is real and $q_K (z)$ has $K/2$ complex-conjugate pole pairs ${theta_k, overline(theta)_k}_(k=1)^(K/2)$ ($K/2 = 7$ for CRAM-14; $K/2 = 8$ for CRAM-16), the *Partial Fraction Decomposition (PFD)* form exploits conjugate symmetry to halve the number of linear solves:
$ Nvec (t + Delta t) approx alpha_0 Nvec (t) + 2 thin RealPart sum_(k=1)^(K/2) (Amat Delta t - theta_k Imat)^(-1) alpha_k Nvec (t), $ <eq:cram-pfd>
where $alpha_0 = lim_(z -> -infinity) r_(K,K)(z)$ ($2.12 times 10^(-16)$ for CRAM-16; $tilde.op 10^(-14)$ for CRAM-14) and ${alpha_k, theta_k} subset CC$ are fixed precomputed rational constants @pusa2011.

=== Incomplete Partial Fraction (IPF) Stabilization & Substepping

In standard IEEE-754 `f64` arithmetic, direct PFD summation @eq:cram-pfd can suffer floating-point cancellation between large complex residues when nuclide densities span many orders of magnitude, occasionally yielding small spurious negative densities or degraded relative accuracy. Following Isotalo and Pusa @isotalo2016, *Atome* adopts two synergistic safeguards:
1. *Incomplete Partial Fraction (IPF) Form:* Factors the rational approximation into a product of $K/2$ multiplicative factors:
   $ r_(K,K)(Amat Delta t) = alpha_0 product_(k=1)^(K/2) (Imat + 2 thin RealPart (tilde(alpha)_k (Amat Delta t - theta_k Imat)^(-1))), $ <eq:cram-ipf>
   requiring the identical $K/2$ shifted solves while eliminating large subtractive cancellations across orders of magnitude @isotalo2016.
2. *Fixed-Count Substepping ($M_"sub"$ substeps):* Because CRAM is uniformly accurate along the entire negative real axis regardless of $norm(Amat Delta t)$, step-norm-based splitting is unnecessary and counterproductive. Instead, the user configures a small integer substep count $M_"sub" >= 1$ (default $M_"sub" = 1$ in IPF mode; $M_"sub" = 4$--$10$ for high-precision short-lived isotope tracking) with $h = (Delta t) / M_"sub"$ @isotalo2016.

=== Sparsity Exploitation, Symbolic & Numeric LU Reuse

Each nuclide typically has fewer than $10$ non-zero decay/transmutation transitions, giving $Amat$ a density below $1\%$ ($"nnz"(Amat) < 10 N_"nuc"$). Because the sparsity graph of $(Amat h - theta_k Imat)$ is *identical* across all $K/2$ complex poles, all substeps, and all burnup zones, and the matrix entries themselves are *identical across all $M_"sub"$ substeps*:
1. Compute a single fill-reducing symbolic permutation $upright(P)_"perm"$ via a *minimum-degree ordering heuristic* (`SymbolicOrdering::compute_min_degree`) once at solver initialization;
2. Compute the *numeric complex LU factorization* $(L_k, U_k)$ of $(Amat h - theta_k Imat)$ *once* per pole $k in {1, dots, K/2}$ and reuse all $K/2$ factorizations across every internal constant-$Amat$ CRAM substep $s = 1, dots, M_"sub"$ (reducing factorization cost by $M_"sub" times$, matching OpenMC's `IPFCramSolver`; outer time-varying `CE/LI`/`LE/QI` quadrature substeps re-factorize numerically while reusing $upright(P)_"perm"$) @isotalo2016;
3. Execute independent burnup zones in parallel across `rayon` threads.

#algorithm-box([Substepped CRAM-$K$ (IPF / PFD) Bateman Depletion Step])[
  + Assemble sparse CSR matrix $Amat(phi)$ from Document 1, Eq. (4.2) using self-shielded cross-sections and $h = (Delta t) slash M_"sub"$ ($M_"sub" >= 1$ user-configured integer, default $1$).
  + Reuse cached minimum-degree symbolic ordering $upright(P)_"perm"$ and compute numeric LU factorizations $(L_k, U_k)$ of $(Amat h - theta_k Imat)$ for $k = 1, dots, K slash 2$.
  + $Nvec <- Nvec (t)$
  + *if* `mode == IPF` *then*
    + *for* $s = 1, dots, M_"sub"$ *do*
      + *for* $k = 1, dots, K slash 2$ *do*
        + Triangular solve $(L_k U_k) y_k = Nvec$ in `Complex<f64>` (reusing cached LU).
        + $Nvec <- Nvec + 2 thin RealPart (tilde(alpha)_k y_k)$
      + *end for*
      + $Nvec <- alpha_0 Nvec$
    + *end for*
  + *else* (`PFD`)
    + *for* $s = 1, dots, M_"sub"$ *do*
      + $Nvec <- alpha_0 Nvec + 2 thin RealPart sum_(k=1)^(K slash 2) (L_k U_k)^(-1) (alpha_k Nvec)$
    + *end for*
  + *end if*
  + Clamp minor negative floating-point round-off ($N_k <- max(0, N_k)$), log total clamped density (raising a warning if relative clamped density exceeds $10^(-10)$), verify closed-chain atom balance in non-fission tests, and verify heavy-metal consumption against integrated fission energy ($tilde.op 1.05 thin "g/MWd"$).
] <alg:cram16>

== Flux--Depletion Coupling Schemes <sec:num-dep-coupling>

Because neutron flux spectra $phi(rvec, t)$ evolve as fissile isotopes burn and plutonium breeds across $10$--$50 thin "EFPD"$ depletion steps, constant-flux Euler integration exhibits first-order $O(Delta t)$ burnup drift. Following Isotalo and Aarnio @isotalo2011, *Atome* implements two predictor-corrector schemes on top of CRAM (@tab:burnup-coupling):

#figure(
  table(
    columns: (1.1fr, 1.5fr, 1.4fr),
    [*Scheme*], [*Flux Reconstruction Across $[t_n, t_(n+1)]$*], [*Use Case & Accuracy Order*],
    [Constant Euler], [$Amat(t) = Amat(phi_n)$], [Diagnostic baseline only ($O(Delta t)$)],
    [*CE/LI* (Baseline) @isotalo2011], [Predictor: $Amat(phi_n)$ over $Delta t -> Nvec^"pred"_(n+1)$, solve $phi^"pred"_(n+1)$; Corrector: linear interpolation $Amat(t) = (1 - tau) Amat(phi_n) + tau Amat(phi^"pred"_(n+1))$ via midpoint/substeps], [Production default for SFR 10--50 EFPD cycles ($O(Delta t^2)$, 2 neutronics solves/step)],
    [*LE/QI* (Upgrade) @isotalo2011], [Predictor: linear extrapolation from $(phi_(n-1), phi_n)$ (falling back to *CE/LI* at step $n=0$ and after discontinuous control/power events); Corrector: quadratic Lagrange interpolation across $(phi_(n-1), phi_n, phi^"pred"_(n+1))$], [High-accuracy burnup & strong-poison thermal cycles ($O(Delta t^3)$)],
  ),
  caption: [Flux--depletion predictor-corrector coupling schemes.],
) <tab:burnup-coupling>

When the equilibrium volume-weighted poison absorption fraction ($attach("Xe", tl: 135) + attach("Sm", tl: 149)$ evaluated at equilibrium saturation over the transient window) exceeds $50 thin "pcm"$ (e.g., thermal-spectrum PWR/BWR/CANDU/MSR modes), the macro burnup step automatically triggers event-driven fine $1$--$2 thin "h"$ predictor-corrector substeps inside a bounded transient window at initial start-up, history reset, or power ramps, returning to macro steps once poison approaches equilibrium.
