#import "../common/template.typ": *
#import "../common/notation.typ": *

= Transient Time Integration (Handling Fast-Reactor Stiffness) <sec:num-transients>

This chapter formulates the time-stepping schemes solving the coupled space-time #SP3 / #P1 neutronics, delayed-precursor, and transient decay-heat equations (Document 1, Eqs. (2.5)--(2.7), (2.10), and (2.15)).

== The SFR Prompt-Kinetics Stiffness Problem <sec:num-stiffness>

In a sodium-cooled MOX fast reactor such as *Superphénix*, the absence of low-mass moderating nuclei keeps the mean neutron spectrum in the $150$--$200 thin "keV"$ range ($vg tilde.op 10^8 #[--] 10^9 thin "cm/s"$), producing a benchmark prompt neutron lifetime/generation time of
$ LambdaGen = 4.94 times 10^(-7) thin "s" quad ("real core TRIPOLI: " 4.75 times 10^(-7) thin "s", thin beff = 370.7 thin "pcm"), $ <eq:sfr-lambda>
roughly $40 times$ shorter than a typical pressurized water reactor ($LambdaGen tilde.op 2 times 10^(-5) thin "s"$) @ponomarev2022_p1 @waltar2012. Coupled with delayed-precursor decay constants spanning $lambda_i in [0.01246, 3.5546] thin "s"^(-1)$ ($8$-group JEFF set @spriggs2002), the full space-time neutronics Jacobian spans eigenvalues separated by $8$--$10$ orders of magnitude. Any explicit time integration scheme would be stability-restricted to $Delta t < 10^(-8) thin "s"$, making multi-second or multi-minute transients computationally intractable.

== Primary Method: Predictor-Corrector Quasi-Static Method (PCQM) <sec:num-pcqm>

To achieve both sub-percent accuracy on rapid reactivity transients and high efficiency across thermal-hydraulic timescales, *Atome* uses the *Predictor-Corrector Quasi-Static Method (PCQM)* as analyzed and assessed by Dulla, Mund, and Ravetto @dulla2008 as its primary transient solver. Unlike the legacy Improved Quasi-Static (IQS) method---which iterates nonlinearly inside each macro-step to satisfy a shape normalization constraint---PCQM decouples prediction and correction into a single linear solve per macro-step.

=== Amplitude--Shape Factorization & Point Kinetics Closure

Let the discrete fission production operator (normalized by $1 / k_0$ at transient initialization $t = 0$ from the converged steady eigenvalue $k_0$ so the critical start state satisfies $rho(0) = 0$ identically, scaling $S_(d,i)$ identically) decompose explicitly into prompt and delayed-family operators:
$ Fmat(t) := Fmat_p (t) + sum_(i=1)^I Fmat_(d,i)(t), $ <eq:fission-decomp>
where $Fmat_p$ includes the local prompt factor $(1 - beta)/k_0$ and prompt spectrum $chiPg(g)$, while $Fmat_(d,i)$ includes delayed fraction $beta_i/k_0$ and delayed spectrum $chiDg(i, g)$ (matching Document 1, Eq. (2.7)). Let $cal(X)_(d,i)$ denote the block-diagonal emission matrix scattering precursor concentrations $C_i$ into the #SP3 source via $mat(1; -2) chiDg(i, g) V_k$.

The space-energy-time flux vector is factorized into a rapidly varying scalar amplitude function $p(t) > 0$ ($p(0) = 1$) and a slowly varying space-energy shape function $Psi(rvec, t)$:
$ Phi(rvec, t) = p(t) thin Psi(rvec, t), $ <eq:pcqm-factor>
subject to the reference adjoint-weighted normalization constraint using the unweighted inner product (@eq:discrete-inner) and initial steady-state discrete adjoint $PhiAdj0$:
$ c_"norm" := inner(PhiAdj0, Vmat^(-1) Psi(t)) = inner(PhiAdj0, Vmat^(-1) Phi_0) = "const" > 0, $ <eq:pcqm-norm>
where $Vmat^(-1)$ is the volume-integrated block-diagonal inverse-speed matrix whose cell-$k$, group-$g$ block is $Vmat_(g,k)^(-1) := (V_(k,0) / vg) mat(1, -2; -2, 9)$ [$"s" dot.op "cm"^2$] (freezing reference cell volumes $V_(k,0)$ in $c_"norm"$ under thermal expansion so $inner(PhiAdj0, Vmat^(-1) dot(Psi)) = 0$ holds strictly; Document 1, Eq. (2.8)). Projecting the discrete space-time #SP3 system onto $PhiAdj0$ and invoking @eq:pcqm-norm yields the exact *Point Reactor Kinetics (PRK)* ODE system on micro-steps $t in [t_n, t_(n+1)]$:
$ dv(p(t), t) &= (rho(t) - beff (t)) / LambdaGen (t) thin p(t) + sum_(i=1)^I lambda_i thin zeta_i (t) + q_"ext" (t), \
  dv(zeta_i (t), t) &= (beffi(i)(t)) / LambdaGen (t) thin p(t) - lambda_i thin zeta_i (t), quad i = 1, dots, I, $ <eq:prk-odes>
with reduced precursor amplitudes and adjoint-weighted external source defined by:
$ zeta_i (t) := (inner(PhiAdj0, cal(X)_(d,i) C_i (t))) / (inner(PhiAdj0, Vmat^(-1) Psi(t))), quad q_"ext" (t) := (inner(PhiAdj0, Q_"ext" (t))) / (inner(PhiAdj0, Vmat^(-1) Psi(t))), $ <eq:pcqm-zeta>
and dynamic kinetics parameters evaluated directly from the discrete operators and instantaneous shape $Psi(t)$:
$ rho(t) &= (inner(PhiAdj0, (Fmat_p (t) + sum_(i=1)^I Fmat_(d,i)(t) - Mmat(t)) Psi(t))) / (inner(PhiAdj0, Fmat(t) Psi(t))), \
  beffi(i)(t) &= (inner(PhiAdj0, Fmat_(d,i)(t) Psi(t))) / (inner(PhiAdj0, Fmat(t) Psi(t))), \
  LambdaGen (t) &= (inner(PhiAdj0, Vmat^(-1) Psi(t))) / (inner(PhiAdj0, Fmat(t) Psi(t))). $ <eq:pcqm-params>

=== Macro-Step, Micro-Step, Correction & Adaptive Step Control

Across each macro-step $[t_n, t_(n+1)]$ of size $Delta t_"shape" = t_(n+1) - t_n$:
1. *Predictor (Full Space-Time Linear Solve):* Discretizing the full #SP3 system at $t_(n+1)$ with Backward Euler and analytically integrating the solid-fuel precursors over $[t_n, t_(n+1)]$ assuming linear variation of the fission source gives a single linear system for the predicted flux $tilde(Phi)^(n+1)$ (using $Fmat_p^(n+1)$ directly, since $(1 - beta)$ is already embedded in $Fmat_p$):
   $ & (Vmat^(-1) / (Delta t_"shape") + Mmat^(n+1) - [Fmat_p^(n+1) + sum_(i=1)^I w_(i,1) Fmat_(d,i)^(n+1)]) tilde(Phi)^(n+1) \
     & quad = Vmat^(-1) / (Delta t_"shape") Phi^n + sum_(i=1)^I cal(X)_(d,i) (lambda_i e^(-lambda_i Delta t_"shape") C_i^n + w_(i,0) S_(d,i)^n) + Q_"ext"^(n+1), $ <eq:pcqm-predictor>
   where $S_(d,i)^n$ is the delayed precursor production rate at $t_n$ and the exponential-differencing precursor weights for $tau_i = lambda_i Delta t_"shape"$ (evaluated using `expm1` or two-term Taylor expansion $w_(i,0) approx tau_i / 2 - tau_i^2 / 3$, $w_(i,1) approx tau_i / 2 - tau_i^2 / 6$ when $tau_i < 10^(-4)$ to avoid subtractive cancellation) are:
   $ w_(i,0) = (1 - e^(-tau_i)) / tau_i - e^(-tau_i), quad w_(i,1) = 1 - (1 - e^(-tau_i)) / tau_i. $ <eq:exp-weights>
2. *Shape Extraction:* Because $tilde(Phi)^(n+1)$ solves the un-normalized space-time equation, its predicted amplitude is extracted directly via the inner product @eq:pcqm-norm without any inner loop:
   $ p_"pred"^(n+1) = 1 / c_"norm" inner(PhiAdj0, Vmat^(-1) tilde(Phi)^(n+1)), quad Psi^(n+1) = tilde(Phi)^(n+1) / p_"pred"^(n+1). $ <eq:pcqm-shape>
3. *Micro-Step Corrector (Stiff PRK Integration):* Evaluate @eq:pcqm-params at $t_(n+1)$ using $Psi^(n+1)$ and interpolate $(rho(t), beffi(i)(t), LambdaGen (t))$ linearly over $t in [t_n, t_(n+1)]$. Integrate @eq:prk-odes across $M_"pk"$ micro-steps ($Delta t_"pk" << Delta t_"shape"$, e.g., $10^(-5)$--$10^(-4) thin "s"$) using an $L$-stable 3-stage 5th-order implicit Runge--Kutta solver (*Radau IIA* @hairer1996)---or an $A(alpha)$-stable BDF-4 integrator ($alpha approx 73 degree$)---to obtain the corrected amplitude $p_"corr" (t_(n+1))$.
4. *Reconstruction, Precursors & Decay-Heat Update:* Reconstruct $Phi^(n+1) = p_"corr" (t_(n+1)) thin Psi^(n+1)$ and advance both the spatial delayed precursors $C_i^(n+1)$ and the $J$-group ANSI/ANS-5.1 decay-heat precursors $H_j^(n+1)$ (Document 1, Eq. (2.15)) analytically using the corrected fission source and weights @eq:exp-weights.
5. *Adaptive Macro-Step Controller:* Measure shape distortion $eta_Psi := norm(Psi^(n+1) - Psi^n)_2 / norm(Psi^(n+1))_2$. If $eta_Psi > eta_"tol"$ (default $10^(-2)$), reject the step and halve $Delta t_"shape"$; otherwise accept and update $Delta t_"shape" <- min(Delta t_"max", thin 0.9 thin Delta t_"shape" min(1.5, thin sqrt(eta_"tol" / max(eta_Psi, 10^(-8)))))$ consistently across both solver and controller.

#algorithm-box([Predictor-Corrector Quasi-Static Method (PCQM) Macro-Step with TH Loop])[
  + *Input:* $(Phi^n, {C_i^n}, {H_j^n}, p^n, Psi^n)$ at $t_n$ and macro-step $Delta t_"shape"$.
  + *repeat*
    + *for* $ell_"th" = 1, dots, 4$ *do* (inner implicit TH + prompt axial expansion Picard loop)
      + Update state cross-sections $(Mmat^(n+1), Fmat_p^(n+1), Fmat_(d,i)^(n+1))$ from $(Teff, Tcool, rhoNa, epsilon_z, H_0 epsilon_z)$ and lagged $(epsilon_r, Delta z_"CR,struct")$.
      + Solve linear space-time predictor @eq:pcqm-predictor for $tilde(Phi)^(n+1)$ using GMRES/BiCGSTAB.
      + Compute $p_"pred"^(n+1) = inner(PhiAdj0, Vmat^(-1) tilde(Phi)^(n+1)) slash c_"norm"$ and shape $Psi^(n+1) = tilde(Phi)^(n+1) slash p_"pred"^(n+1)$.
      + Compute dynamic PRK parameters $(rho^(n+1), beffi(i)^(n+1), LambdaGen^(n+1))$ from @eq:pcqm-params.
      + Integrate stiff PRK ODEs @eq:prk-odes from $t_n$ to $t_(n+1)$ with Radau IIA over micro-steps $Delta t_"pk"$ to obtain $p_"corr" (t_(n+1))$.
      + Reconstruct $Phi^(n+1) = p_"corr" (t_(n+1)) thin Psi^(n+1)$, compute trial decay heat $tilde(H)_j^(n+1)$ purely from immutable $H_j^n$ via @eq:exp-weights (no $t_n$ mutation), compute $qtriple^(n+1)$, and solve rollback-safe implicit TH + prompt $epsilon_z$ from immutable `prev` $t_n$ state (updating $zCReff = zCR + H_0 epsilon_z + Delta z_"CR,struct"$).
      + *if* $max abs(Delta Teff) < 0.05 thin "K"$ *then break* *end if*
    + *end for*
    + Compute shape distortion $eta_Psi = norm(Psi^(n+1) - Psi^n)_2 slash norm(Psi^(n+1))_2$.
    + *if* $eta_Psi > eta_"tol"$ *then* $Delta t_"shape" <- 0.5 thin Delta t_"shape"$; *if* $Delta t_"shape" < Delta t_"min"$ *then return* `Err(MinStepExceeded)` *end if* *end if*
  + *until* $eta_Psi <= eta_"tol"$
  + Commit accepted $(H_j^(n+1), "TH"^(n+1))$, finalize delayed precursors $C_i^(n+1)$ analytically from $C_i^n$ with corrected fission source, and update explicit structural strains $(epsilon_r, Delta z_"CR,struct")$.
  + Update $Delta t_"shape" <- min(Delta t_"max", thin 0.9 thin Delta t_"shape" min(1.5, thin sqrt(eta_"tol" slash max(eta_Psi, 10^(-8)))))$ and advance to $t_(n+1)$.
] <alg:pcqm>

== Verification Fallback: Direct Implicit BDF-1 / BDF-2 <sec:num-direct-bdf>

To independently verify PCQM approximations during super-prompt-critical rod-ejection or rapid voiding transients---and to pass a mandatory *null-transient check* (run in verification mode from a $10^(-13)$-converged steady state normalized by $1/k_0$ with $|rho_0| << 10^(-12)$ and $T_"irr" -> infinity$ equilibrium decay heat or fixed TH, preserving flat power to $< 10^(-10)$ in both $p(t)$ and total power $P(t)/P(0)$ over $100$ steps at steady $rho = 0$)---*Atome* provides a `TransientSolver::DirectImplicit` mode that marches the full space-time #SP3 system directly without amplitude--shape factorization. Precursors $C_i$ are still integrated analytically across $[t_n, t_(n+1)]$ via exponential differencing @eq:exp-weights, while the flux equation employs Backward Euler (BDF-1 startup at $n = 0$) or the two-step variable-step Backward Differentiation Formula (BDF-2 with step ratio $r = (Delta t_n) / (Delta t_(n-1)) <= 2.0 < 1 + sqrt(2)$ for zero-stability):
$ & Vmat^(-1) (alpha_0 Phi^(n+1) + alpha_1 Phi^n + alpha_2 Phi^(n-1)) / (Delta t_n) + Mmat^(n+1) Phi^(n+1) \
  & quad = [Fmat_p^(n+1) + sum_(i=1)^I w_(i,1) Fmat_(d,i)^(n+1)] Phi^(n+1) + sum_(i=1)^I cal(X)_(d,i) (lambda_i e^(-lambda_i Delta t_n) C_i^n + w_(i,0) S_(d,i)^n) + Q_"ext"^(n+1), $ <eq:direct-bdf2>
with $alpha_0 = (1 + 2 r)/(1 + r)$, $alpha_1 = -(1 + r)$, and $alpha_2 = r^2 / (1 + r)$.
