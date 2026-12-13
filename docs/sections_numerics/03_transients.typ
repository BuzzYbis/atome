#import "../common/template.typ": *
#import "../common/notation.typ": *

= Transient Time Integration (Handling Fast-Reactor Stiffness) <sec:num-transients>

This chapter specifies the time integration of the coupled space-time #SP3 / #P1 neutronics, delayed-precursor, and decay-heat equations (Document 1, Eqs. (2.5)--(2.7), (2.10), and (2.15)). One solver, `FvmTransientSolver`, implements both methods of the `TransientSolver` trait: `step_pcqm` takes one adaptive predictor-corrector quasi-static macro-step (@sec:num-pcqm), and `step_direct_bdf` takes one fixed BDF-1 / BDF-2 step of the unfactorized system (@sec:num-direct-bdf). Both run the same inner thermal-hydraulic Picard loop (@sec:num-transient-coupling), and both are rollback-safe: a rejected or failed step returns with `TransientState` unchanged. The time loop runs on the CPU; GPU transients (an M10 workload) are not implemented.

== The SFR Prompt-Kinetics Stiffness Problem <sec:num-stiffness>

In a sodium-cooled MOX fast reactor such as *Superphénix*, the absence of low-mass moderating nuclei keeps the mean neutron spectrum in the $150$--$200 thin "keV"$ range ($vg tilde.op 10^8 #[--] 10^9 thin "cm/s"$), producing a benchmark prompt neutron generation time of
$ LambdaGen = 4.94 times 10^(-7) thin "s" quad ("real core TRIPOLI: " 4.75 times 10^(-7) thin "s", thin beff = 370.7 thin "pcm"), $ <eq:sfr-lambda>
roughly $40 times$ shorter than in a typical pressurized water reactor ($LambdaGen tilde.op 2 times 10^(-5) thin "s"$) @ponomarev2022_p1 @waltar2012. With delayed-precursor decay constants spanning $lambda_i in [0.01246, 3.5546] thin "s"^(-1)$ (the $8$-group JEFF set @spriggs2002 used by the transient drivers), the eigenvalues of the space-time Jacobian are separated by $8$--$10$ orders of magnitude. An explicit scheme would be stability-limited to $Delta t < 10^(-8) thin "s"$, which rules out transients of seconds to minutes.

== Primary Method: Predictor-Corrector Quasi-Static Method (PCQM) <sec:num-pcqm>

The production transient scheme is the *Predictor-Corrector Quasi-Static Method (PCQM)* analyzed by Dulla, Mund, and Ravetto @dulla2008. The Improved Quasi-Static (IQS) method iterates on the shape inside each macro-step until its normalization constraint holds; PCQM instead solves the space-time system once per macro-step (once per thermal-hydraulic Picard iterate when feedback is coupled), takes the amplitude of the predicted flux, and corrects it by point kinetics on a fine time grid.

=== Amplitude--Shape Factorization & Point Kinetics Closure

Let the discrete fission production operator, normalized by $1 / k_0$ with the converged steady eigenvalue $k_0$ so that the critical initial state has $rho(0) = 0$ (the precursor production $S_(d,i)$ carries the same factor), decompose into prompt and delayed-family operators:
$ Fmat(t) := Fmat_p (t) + sum_(i=1)^I Fmat_(d,i)(t), $ <eq:fission-decomp>
where $Fmat_p$ includes the local prompt factor $(1 - beta)/k_0$ and prompt spectrum $chiPg(g)$, while $Fmat_(d,i)$ includes the delayed fraction $beta_i/k_0$ and delayed spectrum $chiDg(i, g)$ (Document 1, Eq. (2.7)). Let $cal(X)_(d,i)$ denote the block-diagonal emission matrix scattering precursor concentrations $C_i$ into the #SP3 source via $mat(1; -2) chiDg(i, g) V_k$.

The space-energy-time flux vector is factorized into a rapidly varying scalar amplitude $p(t) > 0$ ($p(0) = 1$) and a slowly varying space-energy shape $Psi(rvec, t)$:
$ Phi(rvec, t) = p(t) thin Psi(rvec, t), $ <eq:pcqm-factor>
subject to the adjoint-weighted normalization constraint, with the unweighted inner product (@eq:discrete-inner) and the initial steady-state discrete adjoint $PhiAdj0$:
$ c_"norm" := inner(PhiAdj0, Vmat^(-1) Psi(t)) = inner(PhiAdj0, Vmat^(-1) Phi_0) = "const" > 0, $ <eq:pcqm-norm>
where $Vmat^(-1)$ is the volume-integrated block-diagonal inverse-speed matrix whose cell-$k$, group-$g$ block is $Vmat_(g,k)^(-1) := (V_(k,0) / vg) mat(1, -2; -2, 9)$ [$"s" dot.op "cm"^2$] (Document 1, Eq. (2.8)). The reference cell volumes $V_(k,0)$ are frozen at $t = 0$, so $inner(PhiAdj0, Vmat^(-1) dot(Psi)) = 0$ holds under thermal expansion. Setting `include_phi2_time_deriv = false` replaces the lower-right entry $9$ by $4$, which keeps only $partial phi_0 slash partial t$; the default keeps $9$. Projecting the discrete space-time #SP3 system onto $PhiAdj0$ and using @eq:pcqm-norm yields the *Point Reactor Kinetics (PRK)* system on $t in [t_n, t_(n+1)]$:
$ dv(p(t), t) &= (rho(t) - beff (t)) / LambdaGen (t) thin p(t) + sum_(i=1)^I lambda_i thin zeta_i (t) + q_"ext" (t), \
  dv(zeta_i (t), t) &= (beffi(i)(t)) / LambdaGen (t) thin p(t) - lambda_i thin zeta_i (t), quad i = 1, dots, I, $ <eq:prk-odes>
with reduced precursor amplitudes and adjoint-weighted external source
$ zeta_i (t) := (inner(PhiAdj0, cal(X)_(d,i) C_i (t))) / (inner(PhiAdj0, Vmat^(-1) Psi(t))), quad q_"ext" (t) := (inner(PhiAdj0, Q_"ext" (t))) / (inner(PhiAdj0, Vmat^(-1) Psi(t))), $ <eq:pcqm-zeta>
and kinetics parameters evaluated from the discrete operators and the instantaneous shape $Psi(t)$:
$ rho(t) &= (inner(PhiAdj0, (Fmat_p (t) + sum_(i=1)^I Fmat_(d,i)(t) - Mmat(t)) Psi(t))) / (inner(PhiAdj0, Fmat(t) Psi(t))), \
  beffi(i)(t) &= (inner(PhiAdj0, Fmat_(d,i)(t) Psi(t))) / (inner(PhiAdj0, Fmat(t) Psi(t))), \
  LambdaGen (t) &= (inner(PhiAdj0, Vmat^(-1) Psi(t))) / (inner(PhiAdj0, Fmat(t) Psi(t))). $ <eq:pcqm-params>
No reactivity coefficients enter: feedback acts through the operators $(Mmat, Fmat)$ re-evaluated from the thermal-hydraulic state (@sec:num-transient-coupling), and $rho(t)$ is an output of @eq:pcqm-params.

The initial state (`TransientState::from_steady`) has equilibrium precursors $C_i (0) = S_(d,i)(0) slash lambda_i$. The $J = 23$ ANSI/ANS-5.1 decay-heat groups (`DecayHeatMetadata::ans51_default_23`) start from the irradiation history: $H_j (0) = 0$ for a fresh core, $H_j (0) = (alpha_(H,j) slash lambda_(H,j)) (1 - e^(-lambda_(H,j) T_"irr")) q_"decay" (0)$ after $T_"irr"$ at constant power, and $H_j (0) = (alpha_(H,j) slash lambda_(H,j)) q_"decay" (0)$ at equilibrium ($T_"irr" -> infinity$), where $q_"decay"$ is the power density of the decay part of the recoverable fission energy.

=== Macro-Step, Micro-Step, Correction & Adaptive Step Control

Across each macro-step $[t_n, t_(n+1)]$ of size $Delta t_"shape" = t_(n+1) - t_n$:
1. *Predictor (space-time linear solve):* Discretizing the full #SP3 system at $t_(n+1)$ with Backward Euler and integrating the solid-fuel precursors analytically over $[t_n, t_(n+1)]$, with the fission source varying linearly, gives one linear system for the predicted flux $tilde(Phi)^(n+1)$ ($(1 - beta)$ is already in $Fmat_p^(n+1)$):
   $ & (Vmat^(-1) / (Delta t_"shape") + Mmat^(n+1) - [Fmat_p^(n+1) + sum_(i=1)^I w_(i,1) Fmat_(d,i)^(n+1)]) tilde(Phi)^(n+1) \
     & quad = Vmat^(-1) / (Delta t_"shape") Phi^n + sum_(i=1)^I cal(X)_(d,i) (lambda_i e^(-lambda_i Delta t_"shape") C_i^n + w_(i,0) S_(d,i)^n) + Q_"ext"^(n+1), $ <eq:pcqm-predictor>
   where $S_(d,i)^n$ is the delayed precursor production rate at $t_n$ and the exponential-differencing weights for $tau_i = lambda_i Delta t_"shape"$ are
   $ w_(i,0) = (1 - e^(-tau_i)) / tau_i - e^(-tau_i), quad w_(i,1) = 1 - (1 - e^(-tau_i)) / tau_i. $ <eq:exp-weights>
   They are evaluated with `expm1`; for $tau_i < 0.05$ the divided differences $w_(i,1) slash tau_i$ and (for $tau_i < 10^(-2)$) $w_(i,0) slash tau_i$ come from six-term Taylor series, so the source weights $w_(i,0) slash lambda_i$ and $w_(i,1) slash lambda_i$ used for $C_i$ and $H_j$ stay free of cancellation as $lambda_i -> 0$. The operator is applied matrix-free and the system is solved by right-preconditioned restarted GMRES @saad2003 (restart `gmres_restart`, at most `max_gmres_restarts` cycles, relative tolerance `linear_tol`), with a BiCGSTAB fallback. The preconditioner is one forward block Gauss--Seidel sweep over groups of the time-shifted loss operator $Vmat^(-1) slash Delta t_"shape" + Mmat$, with within-group PCG to $min(max(0.1 thin #[`linear_tol`], 10^(-14)), 10^(-8))$; an operator with up-scattering is refused unless `allow_upscatter` is set.
2. *Shape extraction:* Because $tilde(Phi)^(n+1)$ solves the un-normalized space-time equation, its amplitude follows from @eq:pcqm-norm without an inner loop:
   $ p_"pred"^(n+1) = 1 / c_"norm" inner(PhiAdj0, Vmat^(-1) tilde(Phi)^(n+1)), quad Psi^(n+1) = tilde(Phi)^(n+1) / p_"pred"^(n+1). $ <eq:pcqm-shape>
   A non-positive or non-finite $p_"pred"^(n+1)$ rejects the step.
3. *Corrector (stiff PRK integration):* Evaluate @eq:pcqm-params at $t_(n+1)$ with $Psi^(n+1)$, interpolate $(rho, beffi(i), beff, LambdaGen, q_"ext")$ linearly between the values stored at $t_n$ and those at $t_(n+1)$, and integrate @eq:prk-odes from $(p^n, zeta_i^n)$, with $zeta_i^n$ projected from $C_i^n$ by @eq:pcqm-zeta, over $M_"pk" = ceil(Delta t_"shape" slash Delta t_"pk,max")$ uniform micro-steps of the $L$-stable 3-stage, order-5 *Radau IIA* method @hairer1996, the coefficients being interpolated at each stage time. For given coefficients the PRK system is linear in $(p, zeta)$, so each micro-step is one linear solve of its $3(1 + I)$ stage unknowns. Each precursor family couples only to the power stages; block elimination of this arrowhead structure leaves one $3 times 3$ system, $O(I)$ work per micro-step, and the per-family factors $(upright(I)_3 + h lambda_i upright(A))^(-1)$ are formed once per integration. A non-positive corrected amplitude $p_"corr"$ rejects the step. The $A(alpha)$-stable BDF-4 alternative of the original specification is not implemented.
4. *Reconstruction, decay heat & precursors:* $Phi^(n+1) = p_"corr" (t_(n+1)) thin Psi^(n+1)$. The decay-heat groups $H_j^(n+1)$ (Document 1, Eq. (2.15)) advance from $H_j^n$ with @eq:exp-weights (constants $lambda_(H,j)$), the decay source varying linearly between $q_"decay"^n$ and $q_"decay"^(n+1)$ computed from $Phi^(n+1)$; prompt plus decay power drives the thermal-hydraulic step. Once the step is accepted, the spatial precursors $C_i^(n+1)$ advance from $C_i^n$ the same way, with the fission source of the accepted $Phi^(n+1)$.
5. *Adaptive macro-step control:* After the thermal-hydraulic loop, measure the shape distortion $eta_Psi := norm(Psi^(n+1) - Psi^n)_2 slash norm(Psi^(n+1))_2$. If $eta_Psi > eta_"tol"$, or step 2 or 3 rejected the step, halve $Delta t_"shape"$ and retry, at most $64$ times; a halved step below $Delta t_"min"$ returns `MinStepExceeded`. An accepted step returns $Delta t_"next" = "clamp"(0.9 thin Delta t_"shape" min(1.5, thin sqrt(eta_"tol" slash max(eta_Psi, 10^(-8)))), thin Delta t_"min", thin Delta t_"max")$, which the caller may cap further. The clamp, the halving termination, and the denominator guard are Creusot obligation C14 (`atome-kernel::pcqm_ctrl`).

#algorithm-box([PCQM Macro-Step with Inner TH Picard Loop (`step_pcqm`)])[
  + *Input:* immutable state at $t_n$: $(Phi^n, Psi^n, p^n, {C_i^n}, {H_j^n}, "TH"^n, epsilon_z^n, Delta z_"CR,struct"^n)$ and trial $Delta t_"shape"$.
  + *repeat*
    + $"TH"^((0)) <- "TH"^n$, $epsilon_z^((0)) <- epsilon_z^n$
    + *for* $ell = 1, dots, ell_"max"$ *do* ($ell_"max"$ = `max_th_picard`)
      + From $"TH"^((ell-1))$: evaluate $epsilon_r$, deform the mesh by $(epsilon_r, epsilon_z^((ell-1)))$, set $zCReff = zCR + H_0 epsilon_z^((ell-1)) + Delta z_"CR,struct"^n$, evaluate cross sections and assemble $(Mmat, Fmat_p, Fmat_(d,i))^(n+1)$.
      + Solve @eq:pcqm-predictor for $tilde(Phi)^(n+1)$ (GMRES, BiCGSTAB fallback), warm-started from the previous iterate.
      + $p_"pred" = inner(PhiAdj0, Vmat^(-1) tilde(Phi)^(n+1)) slash c_"norm"$; *if* $p_"pred" <= 0$ *then* reject.
      + $Psi^(n+1) = tilde(Phi)^(n+1) slash p_"pred"$; evaluate @eq:pcqm-params at $t_(n+1)$.
      + Integrate @eq:prk-odes by Radau IIA over $M_"pk"$ micro-steps to $p_"corr"$; *if* $p_"corr" <= 0$ *then* reject.
      + $Phi^(n+1) = p_"corr" Psi^(n+1)$; trial $H_j^(n+1)$ from $H_j^n$; prompt + decay power to the TH nodes.
      + $"TH"^((ell)) = $ `step_implicit`$("TH"^n, P^(n+1), Delta t_"shape")$; $epsilon_z^((ell))$ from $"TH"^((ell))$.
      + *if* $max abs(Teff^((ell)) - Teff^((ell-1))) <$ `th_picard_tol_k` *and* $abs(epsilon_z^((ell)) - epsilon_z^((ell-1))) < 10^(-12)$ *then break* *end if*
    + *end for* (the iterate at $ell_"max"$ is kept even if unconverged)
    + $eta_Psi = norm(Psi^(n+1) - Psi^n)_2 slash norm(Psi^(n+1))_2$
    + *if* rejected *or* $eta_Psi > eta_"tol"$ *then* $Delta t_"shape" <- 0.5 thin Delta t_"shape"$; *if* $Delta t_"shape" < Delta t_"min"$ *or* 64 rejections *then return* `Err(MinStepExceeded)` *end if* *end if*
  + *until* accepted
  + Commit $(Phi^(n+1), Psi^(n+1), p_"corr", H_j^(n+1), "TH"^(n+1), epsilon_z^(n+1))$; advance $C_i^(n+1)$ from $C_i^n$ with the accepted fission source; advance the diagrid, driveline, and vessel lag temperatures one implicit step and recompute $(epsilon_r, Delta z_"CR,struct")$.
  + Return $Delta t_"next" = "clamp"(0.9 thin Delta t_"shape" min(1.5, thin sqrt(eta_"tol" slash max(eta_Psi, 10^(-8)))), thin Delta t_"min", thin Delta t_"max")$.
] <alg:pcqm>

#figure(
  table(
    columns: (1.7fr, 1fr, 1fr),
    [*`TransientConfig` setting*], [*`production()`*], [*`verification()`*],
    [Shape tolerance $eta_"tol"$ (`eta_tol`)], [$10^(-2)$], [$5 times 10^(-3)$],
    [$Delta t_"min"$ / $Delta t_"max"$], [$10^(-7)$ / $2 thin "s"$], [$10^(-8)$ / $2 thin "s"$],
    [Radau IIA micro-step cap $Delta t_"pk,max"$], [$5 times 10^(-5) thin "s"$], [$2 times 10^(-5) thin "s"$],
    [TH Picard: `max_th_picard` / `th_picard_tol_k`], [$8$ / $0.05 thin "K"$], [$12$ / $10^(-6) thin "K"$],
    [Space-time linear tolerance `linear_tol`], [$10^(-10)$], [$10^(-13)$],
    [GMRES restart / maximum restarts], [$25$ / $8$], [$30$ / $10$],
  ),
  caption: [Transient solver presets. Both set `couple_th = true`, `allow_upscatter = false`, and `include_phi2_time_deriv = true`; the drivers set `expansion` and `cell_to_th_node`.],
) <tab:transient-config>

The drivers adjust these presets. Outside the `fast` tier, the `transient-demo` rod ejection uses `linear_tol` $= 10^(-12)$, a TH tolerance of $10^(-6) thin "K"$, $eta_"tol" = 10^(-4)$, and $Delta t_"pk,max" = 2 times 10^(-6) thin "s"$. The Phénix control-rod-withdrawal fixture of M7a and M8c uses $Delta t_"min" = 10^(-4) thin "s"$, $Delta t_"max" = 0.10 thin "s"$, and $Delta t_"pk,max" = 5 times 10^(-4) thin "s"$ ($0.25 thin "s"$ and $2 times 10^(-3) thin "s"$ at `fast`); @sec:num-transient-coupling gives the M8c replica settings.

_Implementation:_ `atome-neutronics::transient` (`solver`: `FvmTransientSolver`; `kinetics`: weights, ANS-5.1 groups, Radau IIA; `state`: `TransientState`, `TransientConfig`, @eq:pcqm-params); `atome-kernel::pcqm_ctrl`.

== Verification Fallback: Direct Implicit BDF-1 / BDF-2 <sec:num-direct-bdf>

`step_direct_bdf(order)` marches the full space-time #SP3 system without amplitude--shape factorization; it is the reference against which PCQM is checked (@sec:num-crosschecks). It reuses the PCQM machinery: precursors are integrated by exponential differencing (@eq:exp-weights), and the space-time solve and the thermal-hydraulic Picard loop are the same. Only the flux time derivative changes, to Backward Euler (`order = 1`, and the first step of `order = 2`, when no $Phi^(n-1)$ exists) or to the variable-step BDF-2 formula
$ & Vmat^(-1) (alpha_0 Phi^(n+1) + alpha_1 Phi^n + alpha_2 Phi^(n-1)) / (Delta t_n) + Mmat^(n+1) Phi^(n+1) \
  & quad = [Fmat_p^(n+1) + sum_(i=1)^I w_(i,1) Fmat_(d,i)^(n+1)] Phi^(n+1) + sum_(i=1)^I cal(X)_(d,i) (lambda_i e^(-lambda_i Delta t_n) C_i^n + w_(i,0) S_(d,i)^n) + Q_"ext"^(n+1), $ <eq:direct-bdf2>
with $alpha_0 = (1 + 2 r)/(1 + r)$, $alpha_1 = -(1 + r)$, and $alpha_2 = r^2 / (1 + r)$ for the step ratio $r = Delta t_n slash Delta t_(n-1) <= 2 < 1 + sqrt(2)$ (zero stability); a larger ratio is an input error. The caller fixes $Delta t_n$: there is no error control and no rejection. The amplitude and shape are still extracted with @eq:pcqm-shape, so @eq:pcqm-params reports $rho(t)$.

*Null transient.* In verification mode (@tab:transient-config, TH at `ThModelConfig::verification()`, a steady state converged with `EigenTol::verification()` ($k$ to $10^(-13)$), equilibrium decay heat), the `transient-demo` gate runs $100$ steps of $0.05 thin "s"$ at $rho = 0$ with each scheme and requires $max_t abs(p(t) - 1) < 10^(-10)$ for PCQM and $max_t abs(P(t) slash P(0) - 1) < 10^(-10)$ for BDF-2. At the `extreme` tier the drifts are $5.6 times 10^(-13)$ (PCQM) and $4.3 times 10^(-13)$ (BDF-2) (`docs/results/transient_demo/transient_summary.csv`). On the calibrated $1.15 thin beff$ rod ejection that follows, PCQM (1,402 accepted steps, $5$ rejections) reproduces the BDF-2 peak power (4,800 steps) to $0.0012 thin %$ (`docs/results/transient_demo/transient_summary.csv`).
