#import "../common/template.typ": *
#import "../common/notation.typ": *

= Steady-State Eigenvalue & Adjoint Solvers <sec:num-eigen>

This chapter specifies the discrete block-sparse linear system, within-group Krylov solvers, Wielandt-shifted outer eigenvalue acceleration, exact discrete adjoint formulation, and stopping criteria for steady-state criticality calculations.

== Block-Group Matrix Structure & Down-Scattering Exploitation <sec:num-matrix>

Assembling the finite-volume or nodal balance equations (@sec:num-fvm, @sec:num-marshak-elim) across all $N_c$ cells and $G$ energy groups produces the discrete generalized eigenvalue problem corresponding to Document 1, Eq. (2.12):
$ Mmat Phi = 1 / keff Fmat Phi, $ <eq:disc-eigen>
where the global loss-plus-scattering matrix $Mmat = cal(L) - cal(S)$ and fission production matrix $Fmat$ are partitioned into $G times G$ group blocks. Each spatial cell $i$ carries a $2 times 2$ block unknown $(hat(phi)_(0,g,i), phi_(2,g,i))^T$ in `TransportSP3` mode (and a $1 times 1$ scalar unknown $phi_(0,g,i)$ in `DiffusionP1` mode). In the $times 5$-scaled symmetric FVM formulation, every diagonal within-group matrix block $Mmat_(g g) in RR^((2 N_c) times (2 N_c))$ is *symmetric positive-definite (SPD)*:
$ Mmat_(g g) Phi_g = b_g^"src", quad b_g^"src" = sum_(g' != g) cal(S)_(g' -> g) Phi_(g') + 1 / keff Fmat_(g) (Phi), $ <eq:within-group-sys>
where $cal(S)_(g' -> g)$ couples cell $i$'s local moments via $Sigmas(0, g', g) mat(1, -2; -2, 4) V_i$, and excluding $g' = g$ from $b_g^"src"$ replaces $Sigma_(t,g,i)$ inside $Mmat_(g g)$ with $Sigma_(r,g,i) := Sigma_(t,g,i) - Sigmas(0, g, g) > 0$ (preserving SPD per Document 1, Proof P1a).

In fast-reactor spectra (Superphénix, `allow_upscatter = false`), neutron scattering is strictly down-scattering ($Sigmas(0, g', g) = 0$ for $g' > g$). Consequently, $Mmat$ is *block lower-triangular* across groups, so a single forward Gauss--Seidel sweep $g = 1 -> G$ inverts the scattering operator exactly per outer fission-source iteration. When `allow_upscatter = true` (future PWR/BWR/CANDU/MSR modes), thermal groups ($g >= g_"th"$) are enclosed in an inner Gauss--Seidel thermal up-scattering iteration loop converged to $min(eta_"in", thin 10^(-8))$ (or $10^(-13)$ in verification mode) before advancing the outer fission iteration.

== Within-Group Inner Solvers <sec:num-inner>

Each within-group linear system $Mmat_(g g) Phi_g = b_g^"src"$ is solved in CSR (Compressed Sparse Row) block format ($2 times 2$ BSR in #SP3, scalar CSR in #P1) using Krylov subspace methods @saad2003:
- *Default FVM (#SP3 & #P1):* Because FVM with $times 5$-scaled Marshak blocks yields an SPD within-group matrix $Mmat_(g g)$, *Preconditioned Conjugate Gradient (PCG)* with Incomplete Cholesky IC(0) or symmetric Block-Jacobi / Algebraic Multigrid (AMG) preconditioning serves as the default inner solver;
- *Nodal NEM & Non-Symmetric Fallback:* Preconditioned *BiCGSTAB* or *GMRES($m$)* ($m = 20$--$30$ restart) preconditioned by Block-Jacobi / ILU(0) handles non-symmetric nodal (NEM) response couplings or Wielandt-shifted multi-group systems.

Inner solver tolerances follow Eisenstat--Walker adaptive forcing: $norm(Mmat_(g g) Phi_g - b_g^"src")_2 / norm(b_g^"src")_2 <= eta_"in"$ with $eta_"in" = min(10^(-2), thin 0.1 thin norm(r_"outer")_2)$, where $r_"outer" := q^((m)) - q^((m-1))$ is the outer fission-source residual vector (normalized by $norm(q^((m)))_2$), clamped below at $10^(-9)$ (or $10^(-13)$ in verification mode) @knoll2004.

== Outer Eigenvalue Solvers (Wielandt Shift & Krylov--Schur) <sec:num-outer>

Standard Power Iteration converges asymptotically at the *dominance ratio* $rho_d = k_2 / k_1$. Because Superphénix is a large, loosely coupled core ($"diameter" approx 3.7 thin "m"$, two enrichment zones) with $rho_d > 0.95$, unshifted Power Iteration requires hundreds of outer sweeps. *Atome* implements two accelerated outer eigensolvers:

1. *Baseline --- Power Iteration with Adaptive Wielandt Shift (@alg:wielandt):*
   Subtracting $1/k_s Fmat Phi$ from both sides of @eq:disc-eigen shifts the spectrum without changing eigenvectors:
   $ (Mmat - 1/k_s Fmat) Phi^((m+1)) = (1/k^((m)) - 1/k_s) Fmat Phi^((m)). $ <eq:wielandt-eq>
   The new effective dominance ratio drops to $rho_d^"eff" = abs(1/k_1 - 1/k_s) / abs(1/k_2 - 1/k_s) << rho_d$. Because $Fmat$ couples high-energy fission spectra back into fast groups, the shifted operator $Mmat - 1/k_s Fmat$ couples all groups simultaneously and is solved using *matrix-free GMRES($m$) over the full multi-group vector preconditioned by one block-triangular $Mmat^(-1)$ sweep* (retaining full fission feedback inside the Krylov solve). To prevent singularity or $k_s < k_1$ sign flips during early unshifted warmup or supercritical configurations, the shift $k_s = k^((m)) + delta_s$ is initialized with conservative margin (wider $delta_s$ until $k^((m))$ stabilizes), bounded below by $k^((m)) + delta_"min"$ ($delta_"min" = 0.02$), and increased dynamically if $inner(q^((m)), tilde(q)) <= 0$.

2. *Advanced Upgrade --- Krylov--Schur / IRAM & JFNK:*
   For closely spaced harmonics or coupled multiphysics steady-state fixed points, a Krylov--Schur eigensolver @stewart2001 (or Implicitly Restarted Arnoldi @saad2003, operating on the matrix-free action $Mmat^(-1) Fmat$) extracts $(keff, Phi)$ in far fewer outer iterations than unshifted power iteration, with cost governed by the spectral separation and inner $Mmat^(-1)$ solve. Optionally, Jacobian-Free Newton--Krylov (JFNK) @knoll2004 solves the coupled nonlinear neutronics--TH residual directly.

#algorithm-box([Adaptive Wielandt-Shifted Power Iteration for $keff$ and $Phi$])[
  + Initialize $Phi^((0)) > 0$, $k^((0)) = 1.0$, fission source $q^((0)) = Fmat Phi^((0))$, normalize $norm(q^((0)))_2 = 1$.
  + Perform $m_"warm" = 3$ unshifted Power Iterations ($1 slash k_s = 0$) to damp fast spatial transients.
  + *for* $m = m_"warm", m_"warm" + 1, dots, m_"max"$ *do*
    + Set adaptive shift $k_s = k^((m)) + max(delta_"min", thin c_s abs(k^((m)) - k^((m-1))))$ (default $delta_"min" = 0.02$, $c_s = 5$).
    + Solve $(Mmat - (1 slash k_s) Fmat) tilde(Phi) = (1 slash k^((m)) - 1 slash k_s) q^((m))$ via $Mmat^(-1)$-preconditioned matrix-free GMRES($m$) (raising $k_s$ if $inner(q^((m)), Fmat tilde(Phi)) <= 0$).
    + Compute $tilde(q) = Fmat tilde(Phi)$ and Rayleigh/fission-sum eigenvalue update:
    + $display(1 / k^((m+1)) = 1 / k_s + (1 / k^((m)) - 1 / k_s) thin (inner(q^((m)), q^((m)))) / (inner(q^((m)), tilde(q))))$.
    + Normalize $Phi^((m+1)) = tilde(Phi) slash norm(tilde(q))_2$, $q^((m+1)) = tilde(q) slash norm(tilde(q))_2$.
    + *if* $abs(k^((m+1)) - k^((m))) < epsilon_k$ *and* $norm(Phi^((m+1)) - Phi^((m)))_infinity slash norm(Phi^((m+1)))_infinity < epsilon_Phi$ *and* $norm(q^((m+1)) - q^((m)))_2 < epsilon_q$ *then*
      + *break*
    + *end if*
  + *end for*
  + Rescale $Phi$ to match $P_"th"$ via discrete sum of Document 1, Eq. (2.14).
] <alg:wielandt>

== Discrete Adjoint Consistency & Inner Product <sec:num-adjoint>

Because the finite-volume balance @eq:fvm-balance is already volume-integrated (each row is multiplied by cell volume $V_i$), the discrete inner product used throughout *Atome* for kinetics parameters, PCQM projection, and perturbation theory is the *unweighted algebraic Euclidean dot product*:
$ inner(u, v) := u^T v = sum_(i=1)^(N_c) sum_(g=1)^G (u_(0,g,i) v_(0,g,i) + u_(2,g,i) v_(2,g,i)). $ <eq:discrete-inner>
Rather than discretizing the continuous adjoint PDE (Document 1, Eq. (2.16)) separately---which introduces discretization mismatch between forward and adjoint operators---*Atome* forms the *exact discrete algebraic adjoint* directly from the transposed sparse operators:
$ Mmat^T PhiAdj = 1 / keffAdj Fmat^T PhiAdj. $ <eq:disc-adjoint>
Under @eq:discrete-inner, transposing $Mmat$ and $Fmat$ simply reverses the energy-group sweep order ($g = G -> 1$ when down-scattering only) and preserves exact algebraic consistency: (i) $keffAdj = keff$ to solver tolerance, (ii) small adjoint eigenvalue residual $norm((Mmat^T - 1/keff Fmat^T) PhiAdj)_2 / norm(Fmat^T PhiAdj)_2$, and (iii) exact discrete biorthogonality $inner(PhiAdj_m, Fmat Phi_n) = 0$ for distinct eigenmodes $m != n$ @dulla2008.

#proof(title: [Proof P4 (Spectral Equality and Discrete Biorthogonality of @eq:disc-adjoint)])[
  *Eigenvalue equality:* For any real sparse matrices $Mmat, Fmat$ and scalar $lambda = 1/k$, transpose invariance of the determinant gives $det(Mmat^T - lambda Fmat^T) = det((Mmat - lambda Fmat)^T) = det(Mmat - lambda Fmat)$, so @eq:disc-eigen and @eq:disc-adjoint have identical algebraic eigenvalues (in particular $keffAdj = keff$).

  *Biorthogonality:* Let $Mmat Phi_n = (1/k_n) Fmat Phi_n$ and $Mmat^T PhiAdj_m = (1/k_m) Fmat^T PhiAdj_m$ with $k_m != k_n$. Under @eq:discrete-inner,
  $ 1 / k_n inner(PhiAdj_m, Fmat Phi_n) = (PhiAdj_m)^T Mmat Phi_n = (Mmat^T PhiAdj_m)^T Phi_n = 1 / k_m (Fmat^T PhiAdj_m)^T Phi_n = 1 / k_m inner(PhiAdj_m, Fmat Phi_n). $
  Subtracting gives $(1/k_n - 1/k_m) inner(PhiAdj_m, Fmat Phi_n) = 0$; since $k_m != k_n$, it follows that $inner(PhiAdj_m, Fmat Phi_n) = 0$.
]

== Stopping Criteria <sec:num-stopping>

All steady-state criticality and adjoint runs enforce the mandatory convergence tolerances locked in @tab:eigen-tolerances (tightening eigenvalue drift to $10^(-8)$ guarantees $|keffAdj - keff| < 10^(-7)$ between independent forward and adjoint solves when Wielandt shifting keeps the effective dominance ratio small; unshifted power iteration at $rho_d > 0.95$ would require tighter residual checks).

#figure(
  table(
    columns: (1.5fr, 1.1fr, 1.4fr),
    [*Convergence Metric*], [*Target Tolerance*], [*Notes*],
    [Eigenvalue drift $abs(k^((m+1)) - k^((m)))$], [$< 10^(-8)$ ($0.001 thin "pcm"$)], [Forward and adjoint solves],
    [Relative flux norm $norm(Delta Phi)_infinity / norm(Phi)_infinity$], [$< 10^(-6)$], [Checked across all cells and groups],
    [Fission source residual $norm(q^((m+1)) - q^((m)))_2 / norm(q^((m+1)))_2$], [$< 10^(-7)$], [Guards against local power tilt],
    [Within-group inner residual $norm(Mmat_(g g) Phi_g - b_g^"src")_2 / norm(b_g^"src")_2$], [$< 10^(-9)$ (floor)], [Eisenstat--Walker adaptive forcing],
    [Adjoint eigenvalue & residual check], [$abs(keffAdj - keff) < 10^(-7)$; res. $< 10^(-8)$], [Verified on `solve_adjoint` return],
  ),
  caption: [Mandatory stopping criteria for steady-state eigenvalue and adjoint solvers.],
) <tab:eigen-tolerances>
