#import "../common/template.typ": *
#import "../common/notation.typ": *

= Steady-State Eigenvalue & Adjoint Solvers <sec:num-eigen>

This chapter specifies the discrete multigroup eigenproblem, the within-group linear solvers, the outer eigensolvers, the odCMFD acceleration, the discrete adjoint, the stopping rules, and the device-resident and batched execution of these solves. @tab:eigen-paths lists the path each workload takes by default.

#figure(
  table(
    columns: (1.3fr, 1.5fr, 1.15fr, 1.05fr),
    [*Workload*], [*Forward solve*], [*Adjoint solve*], [*Within-group preconditioner*],
    [Library default (`FvmNeutronicsSolver`, `EigenConfig::default`)], [Wielandt (@alg:wielandt)], [Wielandt on $(Mmat^T, Fmat^T)$], [`Auto`: exact Cholesky, else IC(0)],
    [Hex-$Z$ production solves on the CPU (`spx-bench`, eigen demo, M7b Level 1 oracles, M8c)], [1G-odCMFD, one node per hexagon and axial layer (@sec:num-cmfd)], [1G-odCMFD on the transposed problem, warm-started], [block IC(0) (block Jacobi on the M8c 33-group core)],
    [$R$-$Z$ depletion loops (`deplete-demo`, OECD/NEA burnup)], [1G-odCMFD on radial segments of 4--20 cells, at least 5 per row; Wielandt when no segment fits], [---], [`Auto`],
    [CUDA backend: the CMFD solves above, and #SP3 solves with $>= 65,536$ unknowns], [Device-resident 1G-odCMFD (@sec:num-eigen-gpu)], [Device-resident, on transposed matrices], [FP32 block Jacobi on the device],
    [Level 2 NEM (`nem-cmfd-bench`)], [NLI with cell-level 1G CMFD (@sec:num-nem)], [Wielandt on $(Mmat^"NEM")^T$], [IC(0) of the Level 1 operator],
    [Other solves (CMFD benchmark references, sealed CPU oracle, $R$-$Z$ transients)], [Wielandt (on the device for #SP3 references with $>= 65,536$ unknowns on CUDA)], [Wielandt], [as the workload],
  ),
  caption: [Default eigen-solve paths (`atome-cli` backend routing).],
) <tab:eigen-paths>

== Block-Group Matrix Structure & Down-Scattering Exploitation <sec:num-matrix>

Assembling the finite-volume or nodal balance equations (@sec:num-fvm, @sec:num-marshak-elim) across all $N_c$ cells and $G$ energy groups produces the discrete generalized eigenvalue problem corresponding to Document 1, Eq. (2.12):
$ Mmat Phi = 1 / keff Fmat Phi, $ <eq:disc-eigen>
where the global loss-plus-scattering matrix $Mmat = cal(L) - cal(S)$ and fission production matrix $Fmat$ are partitioned into $G times G$ group blocks. Each spatial cell $i$ carries a $2 times 2$ block unknown $(hat(phi)_(0,g,i), phi_(2,g,i))^T$ in `TransportSp3` mode (and a scalar unknown $phi_(0,g,i)$ in `DiffusionP1` mode); vectors are stored group by group. In the $times 5$-scaled formulation every diagonal within-group block $Mmat_(g g) in RR^((2 N_c) times (2 N_c))$ is *symmetric positive-definite (SPD)*:
$ Mmat_(g g) Phi_g = b_g^"src", quad b_g^"src" = sum_(g' != g) cal(S)_(g' -> g) Phi_(g') + 1 / keff Fmat_(g) (Phi), $ <eq:within-group-sys>
where $cal(S)_(g' -> g)$ couples cell $i$'s local moments via $Sigmas(0, g', g) mat(1, -2; -2, 4) V_i$, and excluding $g' = g$ from $b_g^"src"$ replaces $Sigma_(t,g,i)$ inside $Mmat_(g g)$ with $Sigma_(r,g,i) := Sigma_(t,g,i) - Sigmas(0, g, g) > 0$ (preserving SPD per Document 1, Proof P1a). Sources enter the two rows with weights $(1, -2)$ and reaction rates read the scalar flux $phi_0 = hat(phi)_0 - 2 phi_2$ with the same weights, so $cal(S)$ and $Fmat$ have the same moment structure in the forward and adjoint problems.

In fast-reactor spectra (Superphénix, `allow_upscatter = false`), scattering is down-scatter only ($Sigmas(0, g', g) = 0$ for $g' > g$). $Mmat$ is then block lower-triangular, and one forward Gauss--Seidel pass $g = 1 -> G$ applies $Mmat^(-1)$ up to the within-group tolerances. This pass, the _loss sweep_, is the building block of every solver below. With `allow_upscatter = true` the pass is repeated over all groups, at most 300 times, with within-group tolerance $max(0.25 min(eta, 10^(-8)), 10^(-14))$, until $norm(b - Mmat Phi)_2 <= 4 min(eta, 10^(-8)) norm(b)_2$, where $eta$ is the sweep tolerance; the device sweep applies the same rule. An operator that contains up-scatter while `allow_upscatter = false` is rejected.

Implementation: `atome-neutronics::eigen::MultiGroupOperator` (forward parts assembled per group, in parallel on large meshes; adjoint parts built on first use, @sec:num-adjoint).

== Within-Group Inner Solvers <sec:num-inner>

Each within-group system $Mmat_(g g) Phi_g = b_g^"src"$ is stored in compressed sparse row form ($2 times 2$ BSR in #SP3, scalar CSR in #P1) and solved by Krylov methods @saad2003:
- *Level 1 (#SP3 & #P1):* Preconditioned Conjugate Gradients (PCG) on the SPD blocks, stopped at $norm(b - Mmat_(g g) Phi_g)_2 <= eta norm(b)_2$. The #SP3 product stores each off-diagonal block as its two diagonal entries (@sec:num-fvm). `PrecondKind` selects the preconditioner:
  - `Auto` (library default): an exact sparse Cholesky factor $P Mmat_(g g) P^T = L L^T$ when the mesh allows it, which makes PCG converge in one iteration plus its residual check. It is a reverse Cuthill--McKee envelope factor ($N_c <= 16,384$, mean envelope width $<= 64$ blocks) or a nested-dissection multifrontal factor ($N_c <= 65,536$, fronts of at most 512 cells, at most $2 times 10^6$ stored blocks), whichever is estimated cheaper (Creusot `C15`, `C16`, `C22` for the orderings and layouts); otherwise IC(0).
  - `Ic0`: $2 times 2$ block incomplete Cholesky with zero fill. Above 8,192 cells it is factored in $"clamp"(n_"threads" slash 2, 2, 4)$ independent contiguous slabs, with block Jacobi across slab interfaces; a slab whose pivot block fails reverts to block Jacobi.
  - `BlockJacobi`: inverted $2 times 2$ (or scalar) diagonal blocks.
  @tab:eigen-paths lists the CLI's choices. No algebraic multigrid is implemented.
- *Non-symmetric systems:* The Level 2 within-group systems use right-preconditioned BiCGSTAB with an automatic GMRES(25) fallback, preconditioned by the factor of the symmetric Level 1 operator. The coarse CMFD systems use BiCGSTAB with ILU(0) and a GMRES fallback (@sec:num-cmfd). The shifted multigroup system @eq:wielandt-eq uses flexible GMRES (@sec:num-outer).
- *Device:* PCG with an FP32 block-Jacobi preconditioner (@sec:num-eigen-gpu).

The inner tolerance follows an Eisenstat--Walker-type forcing rule @eisenstat1996 @knoll2004, $eta = max(eta_"floor", min(10^(-2), thin 0.1 r_"outer"))$, where $r_"outer" = max(delta_q, delta_Phi)$ measures the previous outer step (@sec:num-stopping). A cold start uses $r_"outer" = 1$; a warm start uses the residual of its guess clamped to $[10^(-6), 1]$. The floor $eta_"floor"$ is the preset value of @tab:eigen-tolerances, lowered to at most $10^(-11)$ for adjoint solves. The rule drives the Wielandt sweeps and shifted solves of Levels 1 and 2 and the coarse CMFD eigensolve; the CMFD fine sweeps and the NLI sweeps follow the schedules of @sec:num-cmfd and @sec:num-nem.

Implementation: `atome-neutronics::{krylov, envelope, ndchol}` (`eisenstat_walker_tol`, `Block2x2Precond`, `ScalarPrecond`).

== Outer Eigenvalue Solvers (Wielandt Shift & Krylov--Schur) <sec:num-outer>

Power iteration converges at the *dominance ratio* $rho_d = k_2 / k_1$, which is close to one in a large, loosely coupled fast core. *Atome* implements two outer eigensolvers on the loss sweep of @sec:num-matrix, selected by `EigenSolverKind`; @sec:num-cmfd accelerates the iteration further.

1. *Default --- Power Iteration with Adaptive Wielandt Shift (@alg:wielandt):*
   Subtracting $1/k_s Fmat Phi$ from both sides of @eq:disc-eigen shifts the spectrum without changing eigenvectors:
   $ (Mmat - 1/k_s Fmat) Phi^((m+1)) = (1/k^((m)) - 1/k_s) Fmat Phi^((m)). $ <eq:wielandt-eq>
   The effective dominance ratio drops to $rho_d^"eff" = abs(1/k_1 - 1/k_s) / abs(1/k_2 - 1/k_s) < rho_d$. Because $Fmat$ couples all groups, @eq:wielandt-eq is solved over the full multigroup vector by matrix-free flexible GMRES(25) (two Gram--Schmidt passes, at most 9 cycles), started from $Phi^((m))$ and right-preconditioned by one loss sweep at a loose tolerance, $"clamp"(0.5 sqrt(eta), 5 times 10^(-3), 2 times 10^(-2))$, or $"clamp"(0.1 eta, 10^(-13), 10^(-5))$ on retries. The shift $k_s = k^((m)) + max(delta_"min", c_s abs(k^((m)) - k^((m-1))))$ with $delta_"min" = 1 slash 50$ and $c_s = 5$ guarantees $k_s > k^((m))$ and $1 slash k^((m)) - 1 slash k_s > 0$ (Creusot `C8`). A failed GMRES solve or a non-positive product $inner(q^((m)), Fmat tilde(Phi))$ raises the shift by $max(delta_"min", k_s - k^((m))) slash 2$; after 8 attempts the step falls back to one unshifted sweep. On the 919-assembly 33-group core (16,542 cells) the solve takes 67 outer iterations and 323 loss sweeps (`docs/results/m7b_validation/m7b_cmfd_bench.csv`).

2. *Option --- Krylov--Schur:*
   `EigenSolverKind::KrylovSchur` runs restarted Arnoldi @stewart2001 on the matrix-free operator $Mmat^(-1) Fmat$, each product costing one loss sweep at $eta_"floor"$, in a subspace of dimension $m_"K" = max(20, n_"modes" + 6)$. After each expansion the Hessenberg matrix is reduced to real Schur form, sorted by decreasing eigenvalue, and truncated to $max(n_"modes", m_"K" slash 2)$ Schur vectors. The $n_"modes"$ dominant eigenpairs are returned once each Ritz residual is below $max(epsilon_q, 10 epsilon_k)$. The solver serves harmonics and the biorthogonality test of @sec:num-adjoint; no production workload selects it. Implicitly restarted Arnoldi and Jacobian-free Newton--Krylov are not implemented; the coupled neutronics--TH steady state is solved by Anderson-accelerated Picard iteration (@alg:anderson-picard).

#algorithm-box([Adaptive Wielandt-Shifted Power Iteration for $keff$ and $Phi$])[
  + *Start.* With a guess $(Phi_0, k_0)$: $Phi^((0)) = Phi_0 slash norm(Fmat Phi_0)_2$, $k^((0)) = k_0$, $r_"outer" = "clamp"(norm(Mmat Phi^((0)) - Fmat Phi^((0)) slash k_0)_2, 10^(-6), 1)$, $m_"warm" = 1$ if that residual is at least $0.05$, else $0$. Without a guess: unit $hat(phi)_0$ and zero $phi_2$ scaled to $norm(Fmat Phi^((0)))_2 = 1$, $k^((0)) = 1$, $r_"outer" = 1$, $m_"warm" = 3$. Set $q^((0)) = Fmat Phi^((0))$.
  + *for* $m = 0, 1, dots, m_"max" - 1$ ($m_"max" = 200$) *do*
    + $eta = max(eta_"floor", min(10^(-2), 0.1 thin r_"outer"))$.
    + *if* $m < m_"warm"$ *then*
      + $tilde(Phi) = Mmat^(-1) q^((m))$ (one loss sweep to $eta$); $k' = inner(q^((m)), Fmat tilde(Phi)) slash inner(q^((m)), q^((m)))$.
    + *else*
      + $k_s = k^((m)) + max(delta_"min", c_s abs(k^((m)) - k^((m-1))))$.
      + Solve $(Mmat - Fmat slash k_s) tilde(Phi) = (1 slash k^((m)) - 1 slash k_s) q^((m))$ to relative residual $eta$ by preconditioned FGMRES(25) from $Phi^((m))$.
      + $display(1 / k' = 1 / k_s + (1 / k^((m)) - 1 / k_s) thin (inner(q^((m)), q^((m)))) / (inner(q^((m)), Fmat tilde(Phi))))$; if FGMRES failed or $inner(q^((m)), Fmat tilde(Phi)) <= 0$, raise $k_s$ and retry (8 attempts), then take one unshifted step.
    + *end if*
    + $Phi^((m+1)) = tilde(Phi) slash norm(Fmat tilde(Phi))_2$, $q^((m+1)) = Fmat Phi^((m+1))$, $k^((m+1)) = k'$, $r_"outer" = max(delta_q, delta_Phi)$.
    + *if* $delta_k < epsilon_k$ *and* $delta_Phi < epsilon_Phi$ *and* $delta_q < epsilon_q$ *and* @eq:eigen-residual-gate holds *then*
      + *return* $(k^((m+1)), Phi^((m+1)))$, signed so that the largest scalar flux is positive.
    + *end if*
  + *end for*
  + Callers rescale $Phi$ to $P_"th"$ with `normalize_power` (discrete sum of Document 1, Eq. (2.14)).
] <alg:wielandt>

Implementation: `atome-neutronics::wielandt_iter` (`wielandt_solve`, written once over the vector primitives of `WielandtLinAlg`: the host backend reproduces the CPU solve of `eigen.rs` bit for bit, the device backend runs it in VRAM), Krylov--Schur in `atome-neutronics::eigen`, the shift clamp in `atome-kernel::wielandt` (`C8`).

== Coarse-Mesh Finite Difference Acceleration (odCMFD) <sec:num-cmfd>

`solve_eigenvalue_cmfd` alternates fine loss sweeps with a nonlinear low-order eigenproblem on coarse nodes and coarse groups, in the optimally diffusive (odCMFD) form @zhu2016. A converged fine eigenpair is a fixed point of the cycle, so the result solves @eq:disc-eigen.

*Coarse mesh and groups:* With `CmfdConfig::spatial_block` $= b$, each node is $b$ consecutive fine cells (Creusot `C27`). $b = 1$ gives the cell-level problem; $b = 6 k^2$ groups the triangles of one hexagon in one axial layer on `Tri(k)` meshes; on $R$-$Z$ meshes the CLI takes radial segments of 4 to 20 cells with at least five nodes per row (`rz_cmfd_block`). The groups collapse to one coarse group (`OneGroup`, the default) or to two (`TwoGroup`, split at a fast-group index; Creusot `C24`).

*Restriction:* Node cross sections are averages of the removal, $D_0$ and $nu Sigma_f$ weighted by the scalar flux $phi_0 = hat(phi)_0 - 2 phi_2$, with $chi$ weighted by the fission rate. The net current $A_f J_f$ through a coarse face is the sum of the fine zeroth-moment currents on it: $tau_(0,g,f) (hat(phi)_(0,i) - hat(phi)_(0,j))$ inside the core (the nodal currents in Level 2), the Marshak $H_(00)$ and $H_(02)$ terms on the boundary.

*Coarse operator:* With node fluxes $phi_I, phi_J$, centroid-to-face distances $h_I, h_J$ and $h_f = h_I + h_J$, a coarse face contributes
$ A_f J_f = (tilde(D)_f - hat(D)_f) phi_I - (tilde(D)_f + hat(D)_f) phi_J, quad tilde(D)_f = A_f / (h_I slash D_I^"od" + h_J slash D_J^"od"), quad hat(D)_f = (tilde(D)_f (phi_I - phi_J) - A_f J_f) / (phi_I + phi_J), $ <eq:cmfd-coupling>
with the damped coefficient $D^"od" = D + theta h_f slash 4$ ($theta = 0.05$, `od_damping`), so that the coarse operator reproduces the restricted current exactly. Where $abs(hat(D)_f) > tilde(D)_f$ the pair is replaced by the upwind pair that carries the same current with non-negative coefficients ($J_f slash phi_I$ or $-J_f slash phi_J$ on the upwind node, zero on the other). Inward boundary currents and negative collapsed removals are clamped to zero. All three corrections are inactive at convergence, and they keep the coarse matrix an M-matrix on every cycle (Creusot `C31`).

*Coarse eigensolve:* One inverse-iteration step when the incoming guess has a residual of at least $0.05$, then Wielandt steps ($delta_"min" = 0.08$ for one coarse group, $0.14$ for two; $c_s = 5$) whose inner solves use BiCGSTAB with a GMRES fallback, preconditioned by ILU(0) of the shifted operator (a symmetric block Gauss--Seidel over per-group factors for two coarse groups). The ILU(0) is factored in independent slabs above 32,768 rows (Creusot `C26`). The coarse tolerance follows the fine iteration: $"clamp"(0.1 r_"outer", tau_"min", 10^(-3))$ with at most 8 to 12 Wielandt steps while $r_"outer" > 10^(-3)$, then $"clamp"(0.05 r_"outer", tau_"min", 10^(-4))$ with at most 100, where $tau_"min" = min(0.05 epsilon_q, 10^(-3))$.

*Prolongation and damping:* Each fine flux (both moments) is multiplied by its node's ratio $rho_I = phi_I^"new" slash phi_I^"old"$, clamped to $[0.1, 10]$ and relaxed to $1 + omega (rho_I - 1)$. The relaxation follows a ladder (Creusot `C28`): $omega = 2^(-ell)$, $ell <- min(ell + 1, 3)$ after a fission-source spike ($delta_q > 2.5 thin delta_q^"prev"$ and $delta_q > 10 epsilon_q$), $ell <- max(ell - 1, 0)$ otherwise, and convergence is accepted only at $ell = 0$.

*Cycle:* A cold start runs three unshifted sweeps. Each cycle then applies the coarse step, recomputes the fission source, runs one fine loss sweep with tolerance $"clamp"(0.05 r_"outer", eta_"min", 5 times 10^(-3))$ while $r_"outer" > 10^(-3)$ and $"clamp"(0.02 r_"outer", eta_"min", 10^(-3))$ afterwards ($eta_"min" = max(min(eta_"floor", 10^(-3)), 10^(-13))$), and evaluates the stopping tests of @sec:num-stopping. The solve hands over to the Wielandt solve, started from the best iterate, after three consecutive spikes, after 12 cycles without a new lowest fission-source change (Creusot `C32`), or after 150 cycles.

*Adjoint:* The Level 1 within-group blocks are symmetric (checked to $10^(-12)$ of each block's largest entry), so $Mmat^T PhiAdj = Fmat^T PhiAdj slash k$ is a forward-form problem with $cal(S)^T$ and the roles of $chi$ and $nu Sigma_f$ exchanged. `solve_adjoint_cmfd` runs the same cycle on it (reverse group order, transposed collapse); an operator that fails the symmetry check goes to the Wielandt adjoint.

*Use and measured effect:* @tab:eigen-paths lists where the aggregated 1G-odCMFD runs; the 2G variant runs only in the M7b CMFD benchmark. On the 919-assembly 33-group core (16,542 cells, cell-level nodes, Apple M2), Wielandt takes 67 outer iterations, 323 sweeps and 16.6 s; 1G-odCMFD takes 37 cycles, 40 sweeps and 2.03 s; 2G-odCMFD takes 37 cycles, 40 sweeps and 4.10 s. The CMFD eigenvalues agree with Wielandt to $1.2 times 10^(-13)$ and the fluxes to a relative $L_2$ difference of $6.8 times 10^(-9)$ (`docs/results/m7b_validation/m7b_cmfd_bench.csv`).

Implementation: `atome-neutronics::cmfd` (`solve_eigenvalue_cmfd`, `solve_adjoint_cmfd`; `agg` for the aggregation, `coarse_iter` for the device-shaped coarse solve), `atome-neutronics::coarse_krylov`; `atome-kernel::{aggregate, slab, damping, coupling, stall}`.

== Discrete Adjoint Consistency & Inner Product <sec:num-adjoint>

Because the finite-volume balance @eq:fvm-balance is already volume-integrated (each row is multiplied by cell volume $V_i$), the discrete inner product used throughout *Atome* for kinetics parameters, PCQM projection, and perturbation theory is the *unweighted algebraic Euclidean dot product*:
$ inner(u, v) := u^T v = sum_(i=1)^(N_c) sum_(g=1)^G (u_(0,g,i) v_(0,g,i) + u_(2,g,i) v_(2,g,i)). $ <eq:discrete-inner>
Rather than discretizing the continuous adjoint PDE (Document 1, Eq. (2.16)) separately---which introduces discretization mismatch between forward and adjoint operators---*Atome* solves the *discrete algebraic adjoint* of the assembled operators:
$ Mmat^T PhiAdj = 1 / keffAdj Fmat^T PhiAdj. $ <eq:disc-adjoint>
The transposed parts are built once, on first use: the within-group transposes (Creusot `C7`; the forward preconditioner is reused when a transpose is bitwise identical to its block), the per-cell transposed scattering $cal(S)^T$, and $Fmat^T$, which exchanges the roles of $chi$ and $nu Sigma_f$. With down-scatter only, the adjoint sweep runs from $g = G$ to $1$. The solvers of the forward problem apply unchanged: Wielandt or Krylov--Schur on $(Mmat^T, Fmat^T)$, odCMFD on the forward-form problem of @sec:num-cmfd, and, for Level 2, Wielandt on the transpose of the converged nodal operator (its $hat(D)$ terms make it non-symmetric). Production drivers warm-start the adjoint from the forward eigenvector. Under @eq:discrete-inner this gives (i) $keffAdj = keff$ to solver tolerance, (ii) a small adjoint residual $norm((Mmat^T - 1/keff Fmat^T) PhiAdj)_2 / norm(Fmat^T PhiAdj)_2$, and (iii) biorthogonality $inner(PhiAdj_m, Fmat Phi_n) = 0$ for distinct eigenmodes $m != n$ @dulla2008.

Every adjoint solve enforces (ii) through its residual gate, and (i) whenever the caller passes the forward eigenvalue (@sec:num-stopping). In Verification Mode, unit tests require $abs(keffAdj - keff) < 10^(-12)$ and, for the first two Krylov--Schur modes, $abs(inner(PhiAdj_m, Fmat Phi_n)) slash (norm(PhiAdj_m)_2 norm(Fmat Phi_n)_2) < 10^(-10)$; the exact-perturbation reactivity built on $PhiAdj$ matches $1 slash k_0 - 1 slash k$ to $10^(-10)$. The committed runs report $abs(keffAdj - keff) = 2.2 times 10^(-10) thin "pcm"$ (Level 1) and $2.3 times 10^(-10) thin "pcm"$ (Level 2) on the 919-assembly core (`docs/results/m7b_validation/m7b_summary.csv`), and $5.9 times 10^(-10) thin "pcm"$ for the 1,323,360-cell `Tri(2)` core solved on the RTX PRO 6000 (`docs/results_gpu/g4/m8b_summary.csv`).

#proof(title: [Proof P4 (Spectral Equality and Discrete Biorthogonality of @eq:disc-adjoint)])[
  *Eigenvalue equality:* For any real sparse matrices $Mmat, Fmat$ and scalar $lambda = 1/k$, transpose invariance of the determinant gives $det(Mmat^T - lambda Fmat^T) = det((Mmat - lambda Fmat)^T) = det(Mmat - lambda Fmat)$, so @eq:disc-eigen and @eq:disc-adjoint have identical algebraic eigenvalues (in particular $keffAdj = keff$).

  *Biorthogonality:* Let $Mmat Phi_n = (1/k_n) Fmat Phi_n$ and $Mmat^T PhiAdj_m = (1/k_m) Fmat^T PhiAdj_m$ with $k_m != k_n$. Under @eq:discrete-inner,
  $ 1 / k_n inner(PhiAdj_m, Fmat Phi_n) = (PhiAdj_m)^T Mmat Phi_n = (Mmat^T PhiAdj_m)^T Phi_n = 1 / k_m (Fmat^T PhiAdj_m)^T Phi_n = 1 / k_m inner(PhiAdj_m, Fmat Phi_n). $
  Subtracting gives $(1/k_n - 1/k_m) inner(PhiAdj_m, Fmat Phi_n) = 0$; since $k_m != k_n$, it follows that $inner(PhiAdj_m, Fmat Phi_n) = 0$.
]

Implementation: `atome-neutronics::eigen` (`solve_adjoint_with_guess`, `compute_kinetics_params`, `exact_perturbation_rho`), `atome-neutronics::cmfd::solve_adjoint_cmfd`, `atome-neutronics::nem` (`TrigonalNemSolver::solve_adjoint`).

== Stopping Criteria <sec:num-stopping>

Each outer step $m -> m + 1$ measures, with $q = Fmat Phi$ normalized to $norm(q)_2 = 1$,
#math.equation(block: true, numbering: none, $ delta_k = abs(k^((m+1)) - k^((m))), quad delta_Phi = norm(Phi^((m+1)) - Phi^((m)))_infinity / norm(Phi^((m+1)))_infinity, quad delta_q = norm(q^((m+1)) - q^((m)))_2. $)
A solve stops only when $delta_k < epsilon_k$, $delta_Phi < epsilon_Phi$, $delta_q < epsilon_q$ *and* the eigen-residual passes the gate
$ norm(Mmat Phi - k^(-1) Fmat Phi)_2 / norm(Fmat Phi)_2 <= max(10 max(epsilon_q, 10^(-12)), thin 64 epsilon_"mach" (norm(abs(Mmat_"wg") abs(Phi))_2 / norm(Fmat Phi)_2 + 1 / k)), $ <eq:eigen-residual-gate>
where $Mmat_"wg"$ is the block-diagonal (within-group) part of $Mmat$ and the second term is a round-off floor of backward-error (Oettli--Prager) type. A step that passes the change tests but fails the gate continues. The solver-specific rules are:
- *Level 2:* the current mismatch of @sec:num-nem must also be below `d_hat_tol` ($10^(-8)$ by default, $10^(-9)$ or $10^(-10)$ in the M7b runs), and the gate is $10 max(epsilon_q, 10^(-12))$ without the round-off term.
- *odCMFD:* the tests run only on full-prolongation cycles ($ell = 0$), $epsilon_Phi$ and $epsilon_q$ are floored at $10^(-12)$, and the gate is $max(epsilon_q, 10^(-11))$, below which the residual of a converged pair is round-off on $10^5$-cell meshes. A failed gate tightens the following fine sweeps tenfold (down to $10^(-3)$ of their schedule) and, when it reaches a new lowest residual, restarts the no-progress count, so the round-off deltas of a near-converged warm start cannot send the solve to the Wielandt fallback; a residual stuck above the gate still does (Creusot `C32`).
- *Adjoint:* solves run with $epsilon_k <- min(epsilon_k, 10^(-9))$, $epsilon_Phi <- min(epsilon_Phi, 10^(-8))$, $epsilon_q <- min(epsilon_q, 10^(-9))$, $eta_"floor" <- min(eta_"floor", 10^(-11))$ (Level 2: $10^(-12)$, $10^(-10)$, $10^(-11)$, $10^(-13)$) and are rejected unless $abs(keffAdj - keff) < min(10 epsilon_k, 10^(-7))$ and, for the Level 1 Wielandt and Krylov--Schur adjoints, the residual is below $min(10 epsilon_q, 10^(-8))$.

@tab:eigen-tolerances lists the tolerances of each preset. The CLI selects a tier with `--precision`, overrides single values with `--k-tol`, `--flux-tol` and `--fiss-tol`, and individual benchmarks clamp them further in `atome-cli`.

#figure(
  table(
    columns: (1.6fr, 0.7fr, 0.7fr, 0.7fr, 0.7fr, 1.5fr),
    [*Preset*], [$epsilon_k$], [$epsilon_Phi$], [$epsilon_q$], [$eta_"floor"$], [*Use*],
    [`EigenTol::production()`], [$10^(-8)$], [$10^(-6)$], [$10^(-7)$], [$10^(-9)$], [Library preset; M10 (Feat 2) target],
    [`EigenTol::verification()`], [$10^(-13)$], [$10^(-12)$], [$10^(-12)$], [$10^(-13)$], [Verification Mode tests],
    [Tier `fast`], [$10^(-8)$], [$10^(-7)$], [$10^(-8)$], [$10^(-9)$], [Smoke runs],
    [Tiers `standard`, `fine`], [$10^(-12)$], [$10^(-11)$], [$10^(-12)$], [$10^(-13)$], [`standard` is the CLI default],
    [Tier `ultra`], [$10^(-13)$], [$10^(-12)$], [$10^(-12)$], [$10^(-14)$], [],
    [Tier `extreme`], [$10^(-14)$], [$10^(-12)$], [$10^(-12)$], [$10^(-14)$], [],
    [33-group flagship core (M8b, M8c S-curve)], [$>= 10^(-10)$], [$>= 10^(-9)$], [$>= 10^(-9)$], [$>= 10^(-11)$], [Tier values, floored],
    [M8c steady BEPU replicas], [$>= 10^(-9)$], [$>= 10^(-8)$], [$>= 10^(-8)$], [$>= 10^(-10)$], [Tier values, floored],
  ),
  caption: [Outer stopping tolerances $(epsilon_k, epsilon_Phi, epsilon_q)$ and inner floor $eta_"floor"$ by preset (`atome-data::EigenTol`, `atome-cli::precision`).],
) <tab:eigen-tolerances>

== GPU-Resident and Batched Execution <sec:num-eigen-gpu>

The CUDA backend (`atome-cuda`, `--features cuda`, kernels compiled at run time by NVRTC) runs the algorithms of this chapter with the fine-mesh vectors kept in device memory. Only #SP3 operators run on the device; #P1 solves stay on the CPU.

*Device data and within-group solve:* Each group matrix is a $2 times 2$ BSR array of FP64 blocks with 32-bit row and column indices, the cuSPARSE layout (index conversion checked by Creusot `C24`). By default (`ATOME_GPU_COMPACT_SP3=0` disables), off-diagonal blocks use Wave 2 `CompactSp3` storage (`CompactSp3View`, `C18`), keeping only their 2 non-zero diagonal entries (`sp3_compact_spmv_f64`, `sp3_compact_spmv_dot_alpha_f64`, and batched `*_lanes_*` variants) to reduce off-diagonal matrix VRAM and SpMV traffic by `512`--`544 MiB` on 33-group cores. All groups stay resident when they fit in 2,560 MiB; otherwise one group at a time is uploaded. For 33-group full-core benchmarks (`effective_spx_grid` / `effective_m8b_grid`), `Tri(>= 2)` requests at `n_groups >= 16` cap to `Tri(1)` $times$ 40 layers so all 33 BSR groups remain resident (`~1.75 GiB`) inside the `6 GiB` single-core budget, and `sp3_cache` is cleared between forward and adjoint solves. The products and reductions are hand-written kernels; no cuSPARSE or cuBLAS routine is called. The within-group solve is PCG preconditioned by the inverse $2 times 2$ diagonal blocks, stored in FP32 and applied in FP64. This preconditioner is the only reduced-precision quantity: matrix, vectors, reductions and every outer quantity are FP64, so the tests of @sec:num-stopping apply unchanged. A PCG iteration takes three kernel launches; its reductions add block partial sums in a fixed order, its stopping test runs on the device, and the host polls it once per batch of iterations (8 at first, 3 on warm starts, then doubling up to 16). The group sweep follows the CPU sweep, up-scatter passes included.

*Resident 1G-odCMFD:* `solve_eigenvalue_cmfd_resident` runs the cycle of @sec:num-cmfd with the iterate and the best iterate in VRAM, while Wave 3 aliases work sweeps onto `cache.cmfd_bufs.d_x_all` (eliminating the separate `phi_w` buffer, saving `111.06 MiB` per lane, and skipping redundant device-to-device warm-start copies; `commit()` copies `d_x_all` into `phi`). Wave 4 further adds direct steady `CompactSp3` assembly on precomputed `C18` slots, `O(n_states)` `StateScatter` deduplication, `SharedResidentGeom` cross-lane geometry sharing, and double-buffered pipelined lane staging, cutting real `JEFF-3.3` `33G` `setup_upload` from `258.7 ms` to `60.1`--`60.9 ms` and total `spx33g_sp3` wall time to `746.8`--`748.5 ms` on Blackwell G4 (`docs/results_gpu/g4/wave4_micro/`, `docs/results_gpu/g4/atg_prod_micro/`; `758.7 ms` in `m8b_summary.csv`). Per cycle the device restricts the flux onto the nodes and the host downloads $7 N_"nodes" + N_"faces"$ values and assembles the node operator. The node eigensolve runs on the device for at least 2,048 nodes: the coarse Wielandt iteration with Jacobi-preconditioned BiCGSTAB (three reductions per iteration), compiled without FMA contraction (`--fmad=false`) so that it equals its host mirror bit for bit. Multi-block coarse dispatch (`ATOME_GPU_COARSE_MULTIBLOCK`) gates the persistent 1-block kernel away from full-core grids to prevent SM starvation. Smaller node systems are solved on the CPU, where they cost less than the blocking reads of a device solve. One prolongation ratio per node goes back to the device, which computes the fission source, deltas and residual. The cycle decisions (damping ladder, residual gate, `C32` record, fallback) are those of the CPU driver. A stalled solve finishes with the device Wielandt solve (@alg:wielandt with every vector resident), which differs from the CPU solve only by its FP32 block-Jacobi preconditioner. The 2G-odCMFD runs on a legacy path (device sweeps, host coarse step, full flux transfers every cycle). The adjoint uses transposed matrices built on the host.

*Batched lockstep (M8c):* `solve_eigenvalue_cmfd_resident_batched` solves $B$ replicas of one mesh in lockstep (forward solves; each lane has its own cross sections, operator and warm start). Each lane keeps its own cycle state, aggregation and CPU node solve, the node solves running in parallel on the host, while the driver issues one restriction, prolongation, sweep and delta-reduction call per cycle for all active lanes, selected by a mask (Creusot `C21`). Converged lanes leave the batch with their flux and stalled lanes finish with the CPU Wielandt fallback. Every lane takes the decisions of the single-lane resident driver operation for operation, so it reproduces that solve bit for bit. On the device, the group set-up and every PCG step of all lanes take one launch each; restriction, prolongation and residual reductions still run lane by lane. @sec:num-uq-batched gives the lane kernels, the lane count and the ensembles built on this driver.

#validity-box([Device Parity and Measured Cost])[
  - *Parity:* in the GPU test suite the resident odCMFD agrees with the CPU odCMFD to $abs(Delta k) <= 1.3 times 10^(-12)$ and flux $3.1 times 10^(-11)$ (A100), the device Wielandt solve with the CPU one to $1.3 times 10^(-12)$ and $6.2 times 10^(-12)$ (L4), and batched lanes equal their single-lane device solves (T4, L4) (`docs/REVIEW.md` §17.3, §18.3, §21.9--21.10); @sec:num-gpu-parity gives the oracle gates.
  - *33-group flagship core* (`Tri(1)` × 40 layers, 220,560 cells, 14,556,960 unknowns): the resident path with the device node solve took the A100 solve from 60.3 s to 3.81 s (`docs/REVIEW.md` §17.4); on the RTX PRO 6000 Blackwell it takes 0.759 s, 31 cycles and 34 sweeps at $1 thin 070.3 thin "GB/s"$ sustained effective algorithmic bandwidth (`2,768.2 MiB` VRAM, `272.71 GiB` device traffic; `docs/results_gpu/g4/m8b_summary.csv`).
  - *Batched S-curve* on that core (21 points, 20 lanes in 2 batches): 24.8 s against 20.7 s for independent device solves (`40.08 GiB` VRAM), $abs(Delta k) <= 1.21 times 10^(-11)$ (`docs/results_gpu/g4/m8c_bench/scurve/scurve_summary.csv`). The batched path does not yet run the node solves or the restriction on the device, which limits its gain.
]

=== Executing FP64 Neutronics on Non-FP64 (1:32 / 1:64) GPUs: Roofline & Trade-offs <sec:num-fp64-gpu>

Nuclear reactor physics requires IEEE-754 `binary64` (`f64`, $epsilon_"mach" approx 2.22 times 10^(-16)$) throughout its outer operators and residuals: reactivity differences of $1 thin "pcm"$ ($10^(-5)$), adjoint $keff$ symmetry to $10^(-10) thin "pcm"$, and stiff Bateman decay ratios spanning $10^(20)$ orders of magnitude cannot be represented safely in `f32`: although single-operation unit roundoff is $epsilon_"f32" approx 1.19 times 10^(-7) approx 0.012 thin "pcm"$, Krylov inner products across ill-conditioned sparse operators ($kappa tilde 10^5$--$10^6$), $10^(-9)$-pcm-class adjoint duality, and $10^(20)$-span Bateman chains amplify `f32` rounding and cancellation well past the $1 thin "pcm"$ reactivity tolerance (and overflow/underflow stiff decay scales). Yet modern inference and workstation GPUs---such as Turing `T4` (`sm_75`, 1:32 FP64:FP32), Ada `L4` (`sm_89`, 1:64), and Blackwell Workstation `RTX PRO 6000` (`sm_120`, 1:64)---intentionally allocate minimal silicon to FP64 ALUs compared with HBM data-center GPUs (`A100` `sm_80` and `H100` `sm_90`, both 1:2). Understanding when FP64 runs at full speed on non-FP64 hardware and where the throttle bites dictates every kernel design choice in `atome-cuda`.

*1. Roofline analysis of sparse #SP3 neutronics.* Under the Roofline model @williams2009_roofline, a kernel of arithmetic intensity $I$ (FP64 FLOPs per byte moved across VRAM) is memory-bandwidth-bound whenever $I < I^*_"FP64" := P_"FP64" slash B_"mem"$ (the hardware FP64 ridge point) and FP64-ALU-bound when $I > I^*_"FP64"$. For *Atome*'s dominant kernel---the within-group $2 times 2$ BSR #SP3 matrix--vector product on a 3D `Tri(1)` extruded prism ($approx 6$ non-zero $2 times 2$ blocks per cell: 3 lateral, 2 axial, 1 diagonal)---one cell row performs $6 times 4 times 2 = 48$ FP64 FLOPs while streaming at least $6 times 4 times 8 = 192 thin "B"$ (`vals`), $6 times 4 = 24 thin "B"$ (`col_idx`), $4 thin "B"$ (`row_ptr`), $16 thin "B"$ (`x`, assuming ideal L2 reuse) and $16 thin "B"$ (`y` write), totaling $>= 252 thin "B"$ per cell:
$ I_"SpMV" = (48 thin "FLOP") / (252 thin "B") approx 0.19 thin "FLOP/B", quad I_"BLAS-1" in [0.08, 0.13] thin "FLOP/B" quad ("axpy", "dot", "scale"). $ <eq:spmv-ai>
Here `16 B` for `x` assumes ideal L2 neighbor reuse; in the worst-case cold-cache limit ($6 times 16 = 96 thin "B"$ for `x`), traffic rises to $332 thin "B/cell"$ and $I_"SpMV" = 48 / 332 approx 0.14 thin "FLOP/B"$, which reinforces the bandwidth-bound regime.

#figure(
  table(
    columns: (1.55fr, 0.65fr, 0.75fr, 0.75fr, 0.85fr, 1.05fr),
    [*GPU Class (Arch)*], [*FP64:FP32*], [*Peak FP64*], [*VRAM BW*], [*Ridge $I^*_"FP64"$*], [*`SpMV` ($0.19$) Regime*],
    [A100-SXM4-80GB (`sm_80`)], [1:2], [$9.7$ TFLOP/s], [$2 thin 039$ GB/s], [$4.8$ FLOP/B], [Bandwidth-bound ($25 times$ below)],
    [H100-SXM5-80GB (`sm_90`)], [1:2], [$34.0$ TFLOP/s], [$3 thin 350$ GB/s], [$10.1$ FLOP/B], [Bandwidth-bound ($53 times$ below)],
    [Tesla T4-16GB (`sm_75`)], [1:32], [$0.25$ TFLOP/s], [$320$ GB/s], [$0.78$ FLOP/B], [Bandwidth-bound ($4.1 times$ below)],
    [NVIDIA L4-24GB (`sm_89`)], [1:64], [$0.47$ TFLOP/s], [$300$ GB/s], [$1.57$ FLOP/B], [Bandwidth-bound ($8.3 times$ below)],
    [RTX PRO 6000 Server (`sm_120`)], [1:64], [$1.88$ TFLOP/s], [$1 thin 597$ GB/s], [$1.18$ FLOP/B], [Bandwidth-bound ($6.2 times$ below)],
  ),
  caption: [Scalar FP64 Roofline ridge points across data-center (1:2) and throttled (1:32 / 1:64) GPUs (Blackwell Server Edition, ECC enabled, 120 TFLOPS FP32). Because $I_"SpMV" approx 0.19 thin "FLOP/B"$ sits well below every GPU's FP64 ridge point, sparse #SP3 sweeps remain strictly memory-bandwidth-bound even under a $64 times$ FP64 ALU throttle.],
) <tab:fp64-roofline>

Because $I_"SpMV" approx 0.19 thin "FLOP/B"$ lies $6.2 times$ below Blackwell `sm_120`'s FP64 ridge point ($1.18 thin "FLOP/B"$), the 1:64 ALU throttle is completely hidden behind GDDR7 memory latency for sparse #SP3 and `odCMFD` sweeps. On the 33-group flagship Superphénix core (14.56M unknowns), the RTX PRO 6000 Blackwell Server Edition achieves $1 thin 070.3 thin "GB/s"$ effective algorithmic throughput across the eigensolve ($67.0 %$ of GDDR7 peak while transferring $20 %$ fewer bytes via `CompactSp3`) and $1 thin 285.9 thin "GB/s"$ across the full M8b suite ($80.5 %$ of peak; computed as `device_bytes / sweep_ns`, inclusive of L2 cache reuse and distinct from raw DRAM pin bytes measured by `ncu`), finishing in $0.759 thin "s"$ (`docs/results_gpu/g4/m8b_summary.csv`). Nsight Compute (`ncu`) hardware DRAM counters on Blackwell `sm_120` (`docs/results_gpu/g4/ncu_spmv/`) directly confirm $1.29 thin "TB/s"$ ($81.0 %$ of GDDR7 pin peak) on standalone 33G SpMV, $1.21 thin "TB/s"$ ($76.0 %$) on fused SpMV+dot, and $2.36 times$ L2 cache amplification on Tier 3 cutouts, while the `f32`/`f64` preconditioner ablation (`docs/results_gpu/g4/precond_ablation/`) confirms `-4.2%` 1G PCG time, `-2.7%` 33G fine PCG time, and `-128.0 MiB` VRAM with `0.0000 pcm` eigenvalue delta. It outperforms the 1:2 HBM A100 while delivering $96 thin "GiB"$ of VRAM for batched BEPU ensembles at workstation cost.

*2. Where the 1:64 FP64 throttle does bind.* Any kernel whose arithmetic intensity crosses $I^*_"FP64" approx 1.18 thin "FLOP/B"$ hits the FP64 ALU ceiling directly on 1:64 GPUs:
- *Dense batched depletion (`cram16_batched.cu`):* per-thread dense $N_"nuc" times N_"nuc"$ complex LU scales as $O(N_"nuc"^3)$ FP64 operations on $O(N_"nuc"^2)$ bytes ($I prop N_"nuc"$; $I approx 4$--$8 thin "FLOP/B"$ at $N_"nuc" = 16$). For 16-nuclide chains (16,384 zones in $25.4 thin "ms"$ on G4) the absolute cost is small, but scaling to full 200-nuclide burnup chains on 1:64 GPUs requires exploiting Bateman sparsity (CSR symbolic LU reuse) rather than dense per-thread elimination.
- *Transcendental thermal-hydraulics (`subchannel_th.cu`):* iterative Newton enthalpy inversion and `exp`/`pow`/`sqrt` calls in the sodium EOS and MOX conductivity correlations execute tens of FP64 operations per loaded cell state ($I > 2 thin "FLOP/B"$), making Tier 2b TH partially FP64-pipe-limited on 1:64 hardware ($0.555 thin "s"$ on G4 for 117,493 pins and 237,318 subchannels, `60` axial layers, `docs/results_gpu/g4/m8b_summary.csv`, $1.56 times$ faster than the pre-Wave-3 $0.865 thin "s"$ baseline). Wave 3 C++20 optimizations (warp-shuffle reductions, `256`-thread launches, hoisted EOS/MOX/Ross--Stoute constants, and 1-division Thomas updates) accelerated the Tier 2b subchannel and TDMA kernels by `1.34x`--`1.65x` on Blackwell `sm_120`, cutting 93-replica Regime A TH from `147.7 s` to `90.5 s` (and `75.5 s` in Wave 4 with active-lane Picard filtering).
- *Future GPU $S_N$ transport sweeps:* dense $4 times 4$ `DGFEM-P1` cell inversions and 16-harmonic $P_3$ angular-to-moment transforms ($48$--$96$ angles) also exceed $I^*_"FP64"$ unless angular sweeps are blocked for memory coalescing and moment transforms are factored cleanly.

*3. Precision, emulation and determinism trade-offs.* @tab:fp64-tradeoffs summarizes the four strategies evaluated for running FP64 physics on throttled GPUs:

#figure(
  table(
    columns: (1.25fr, 1.35fr, 1.35fr, 1.05fr),
    [*Strategy*], [*Strengths*], [*Trade-offs / Failure Modes*], [*Role in Atome*],
    [Strict FP64 throughout], [Machine-precision ($10^(-14)$) $keff$, adjoint, and Bateman conservation; clean IEEE-754 formal proofs], [Full VRAM traffic for matrices & vectors; hits 1:64 ceiling on compute-bound dense kernels], [All SpMV, `odCMFD`, reductions, CRAM, TH],
    [Mixed-precision preconditioning (`diag_inv_f32` + FP64 Krylov) @abdelfattah2021_mixed], [Halves preconditioner traffic ($16$ vs. $32 thin "B/cell"$); preserves full FP64 outer residuals and $10^(-14)$ convergence], [Requires strict normal-range guard ($abs(d) in [2^(-126), 2^(126)]$) so neither $d$ nor $1 slash d$ underflows to `f32` subnormals; fails if applied to stiff matrices with $kappa > 10^6$], [*Active* in within-group #SP3 PCG (`build_diag_inv_f32`)],
    [Pure FP32 solvers], [Full 1:1 ALU rate ($64 times$ faster FP32 pipe) and $2 times$ lower VRAM footprint], [$epsilon_"f32" approx 1.19 times 10^(-7) approx 0.012 thin "pcm"$ single rounding, amplified by $kappa tilde 10^5$--$10^6$ Krylov cancellation past $1 thin "pcm"$ and unable to span $10^(20)$ Bateman scales], [*Rejected* for physics unknowns],
    [Emulated FP64 (`float2` double-single / Ozaki `INT8` Tensor-Core schemes) @ozaki2012 @ootomo2024], [$approx 2$--$4 times$ ALU throughput on 1:64 GPUs for dense compute-bound GEMM/scatter], [Zero speedup on bandwidth-bound SpMV ($I = 0.14$--$0.19$); higher register pressure; requires bounded intra-row dynamic range and dedicated rounding proofs], [Not used on bandwidth-bound #SP3 SpMV ($I = 0.14$--$0.19$); *active* on compute-bound small dense/scatter GEMM (`AtgGemmMode::Auto`, @sec:num-atg-dyadic)],
  ),
  caption: [Engineering trade-offs for FP64 nuclear solvers on 1:32 / 1:64 FP64-throttled GPUs.],
) <tab:fp64-tradeoffs>

To preserve bit-reproducible FP64 semantics across architectures (`T4`, `L4`, `A100`, `G4`), *Atome* avoids hardware-scheduled `atomicAdd` reductions (which introduce $B!$ non-deterministic block accumulation orders) in favor of deterministic two-pass block-partial reductions (Pass 1 writes `blockIdx.x` fixed-tree partials; Pass 2 sums in fixed block order, checked by Creusot `C30`), fuses within-group PCG updates to three launches per step to minimize kernel-launch overhead and memory round-trips, and pins `--fmad=false` on the bit-matched `cmfd_resident` module (with `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` and explicit `__fma_rn` targeted for all verified kernels in the post-M10 CUDA hygiene pass).

Implementation: `atome-neutronics::cmfd::resident` (with `resident::batched`), `atome-neutronics::{cmfd::coarse_iter, wielandt_iter}`; `atome-cuda::sp3_gpu` (`resident`, `coarse`, `wielandt`) and `atome-cuda/kernels/{sp3_bsr_kernels, cmfd_resident}.cu`; launch bounds in `atome-kernel::launch` (`C30`).
