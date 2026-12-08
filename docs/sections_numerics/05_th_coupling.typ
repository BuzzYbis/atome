#import "../common/template.typ": *
#import "../common/notation.typ": *

= Thermal-Hydraulics Discretization & Multiphysics Coupling <sec:num-th>

This chapter translates the multi-channel liquid-sodium and fuel-pin equations (Document 1, Chapter 5) and multiphysics reactivity feedbacks (Document 1, Chapter 6) into discrete solvers and specifies the Anderson-accelerated multiphysics coupling loop.

== Radial Fuel Pin Discretization (Tridiagonal TDMA) <sec:num-pin>

At each axial node $z_j$ of channel $c$, the radial domain $[R_"in", R_"fo"] union [R_"ci", R_"co"]$ (Document 1, Section 5.2, Eqs. (5.1)--(5.14)) is partitioned into $N_r = N_"r,fuel" + N_"r,clad"$ concentric annular finite-volume shells ($N_"r,fuel" approx 10$--$20$, $N_"r,clad" approx 3$--$5$), optionally geometrically clustered toward the pellet outer rim $R_"fo"$ to resolve high-burnup conductivity gradients and rim power peaking.

Integrating Document 1, Eq. (5.1) over radial shell $[r_(k-1/2), r_(k+1/2)]$ of area $A_k = pi (r_(k+1/2)^2 - r_(k-1/2)^2)$ with Crank--Nicolson ($theta_"th" = 0.5$) or Backward Euler ($theta_"th" = 1.0$) time stepping yields a strictly diagonally dominant $O(N_r)$ tridiagonal system for cell-center temperatures ${T_k^(n+1)}_(k=1)^(N_r)$:
$ a_k T_(k-1)^(n+1) + b_k T_k^(n+1) + c_k T_(k+1)^(n+1) = d_k, $ <eq:tdma-system>
where the inter-shell radial thermal conductance $G_(k+1/2)$ handles solid--solid interfaces by harmonic conductivity weighting and bridges the fuel--cladding gas gap ($k = N_"r,fuel"$) directly via the Ross--Stoute conductance $hgap$ (Document 1, Eq. (5.12)):
$ G_"gap" = (2 pi R_"fo" hgap) / (1 + hgap ((Delta r_"fo") / (2 kMOX) + (R_"fo" / R_"ci") (Delta r_"ci") / (2 k_"clad"))). $ <eq:tdma-gap>
System @eq:tdma-system is solved in $O(N_r)$ operations per axial node using the *Thomas Algorithm (TDMA)* wrapped inside $2$--$4$ inner Picard iterations until $max_k abs(Delta T_k) < 10^(-3) thin "K"$ to converge temperature-dependent $kMOX (T)$ (Document 1, Eqs. (5.4)--(5.7)), $c_(p,"MOX")(T)$ (Eqs. (5.8)--(5.10)), and $k_"clad" (T)$ (Eq. (5.13)).

#proof(title: [Proof P5a (Zero-Pivot-Free Elimination for @eq:tdma-system)])[
  For shell $k in {1, dots, N_r}$, positive inter-shell conductances $G_(k plus.minus 1/2) > 0$ and time weight $theta_"th" in (0, 1]$ yield off-diagonals $a_k = -theta_"th" G_(k-1/2) <= 0$ ($a_1 = 0$ by the adiabatic inner BC, $a_k < 0$ for $k >= 2$) and $c_k = -theta_"th" G_(k+1/2) <= 0$ ($c_k < 0$ for $k < N_r$, $c_(N_r) = 0$). Incorporating the outer cladding half-cell conduction resistance gives the series convective conductance $G_"conv" := (2 pi R_"co" hconv) / (1 + hconv thin (Delta r_(N_r)) / (2 k_"clad")) > 0$ (reconstructing outer wall temperature $T_"co"$ via flux continuity $qdouble_w = (G_"conv" / (2 pi R_"co"))(T_(N_r) - Tcool) = hconv (T_"co" - Tcool)$ for full $O(Delta r^2)$ accuracy), and diagonal
  $ b_k = (rho_k c_(p,k) A_k) / (Delta t) + abs(a_k) + abs(c_k) + delta_(k, N_r) thin theta_"th" G_"conv". $
  Because $(rho_k c_(p,k) A_k)/(Delta t) >= 0$ and $G_"conv" > 0$, the tridiagonal system is irreducibly weakly diagonally dominant in steady state ($b_1 = abs(c_1) > 0$) and strictly diagonally dominant at $k = N_r$ ($b_(N_r) > abs(a_(N_r))$). By induction on the Thomas forward elimination, $b_1' = b_1 >= abs(c_1) > 0$; for $2 <= k <= N_r - 1$, $abs(c_(k-1)) / b_(k-1)' <= 1$ yields $b_k' = b_k - abs(a_k) (abs(c_(k-1)) / b_(k-1)') >= b_k - abs(a_k) >= abs(c_k) > 0$; and at the outer clad surface $b_(N_r)' >= b_(N_r) - abs(a_(N_r)) >= theta_"th" G_"conv" > 0$. Thus every pivot satisfies $b_k' > 0$ without row pivoting in both transient and steady-state solves.
]

== Axial Sodium Channel Energy, Momentum & Pressure Discretization <sec:num-channel>

Each subassembly channel $c$ ($z in [0, H_"tot"]$) is divided into $N_z$ axial finite volumes matching the 3D neutronic axial planes (or refined sub-planes).

=== Conservative Enthalpy Energy Equation

Discretizing the 1D energy equation (Document 1, Eq. (5.16)) in *strictly conservative enthalpy form* (using first-order upwind advection in forced convection $mdot_c > 0$, flipping upwind direction automatically if local flow reversal $mdot_c < 0$ occurs, plus central-differenced axial sodium conduction and explicit inter-wrapper coupling $qdouble_"IWF"$) gives:
$ & rho_("Na",j)^(n+1) A_c Delta z_j (h_j^(n+1) - h_j^n) / (Delta t) + mdot_c (h_j^(n+1) - h_(j-1)^(n+1)) \
  & quad = P_h Delta z_j qdouble_(w,j)^(n+1) - P_"hex" Delta z_j qdouble_("IWF",j)^n + D_("ax", j+1/2) (T_("Na",j+1)^(n+1) - T_("Na",j)^(n+1)) - D_("ax", j-1/2) (T_("Na",j)^(n+1) - T_("Na",j-1)^(n+1)), $ <eq:na-fvm>
where the axial diffusive conductance between nodes $j$ and $j+1$ is $D_("ax", j+1/2) := A_c (2 k_("Na",j) k_("Na",j+1)) / (k_("Na",j) Delta z_(j+1) + k_("Na",j+1) Delta z_j)$ (with $h(Tcool)$ integrated consistently from Eq. (5.26) of Document 1, perimeter-averaged $P_"hex" qdouble_"IWF" = sum_(c' in cal(N)(c)) s_"in" U_"IWF" (Tcool_(,c) - Tcool_(,c'))$, and $2$--$3$ inner channel Picard/Newton iterations converging sodium EOS $(Tcool(h), rhoNa, kNa)$ so steady global energy conservation $sum_c mdot_c (h_("out",c) - h_("in",c)) = P_"th"$ holds to machine/solver tolerance). When inter-wrapper heat transfer is enabled ($qdouble_"IWF" != 0$), the neighbor channel temperatures in $qdouble_("IWF",j)$ are lagged at the previous Picard/step iterate so that every channel solve remains independent and trivially parallel across `rayon` threads.

#proof(title: [Proof P5b (Exact Steady Global Energy Balance of @eq:na-fvm)])[
  At steady state ($h_j^(n+1) = h_j^n$, $mdot_c > 0$) with insulated inlet/outlet axial ends ($D_("ax", 1/2) = D_("ax", N_z + 1/2) = 0$), summing @eq:na-fvm over $j = 1, dots, N_z$ telescopes the upwind enthalpy differences to $mdot_c (h_(N_z,c) - h_(0,c)) = mdot_c (h_("out",c) - h_("in",c))$ and cancels every interior axial conduction pair $plus.minus D_("ax", j+1/2) (T_("Na",j+1) - T_("Na",j))$ identically. Summing across all channels $c = 1, dots, N_"ch"$ cancels pairwise skew-symmetric inter-wrapper exchanges ($sum_c P_"hex" Delta z_j qdouble_("IWF",j,c) = 0$ under an adiabatic core barrel), yielding $sum_c mdot_c (h_("out",c) - h_("in",c)) = sum_(c,j) P_h Delta z_j qdouble_(w,j,c) = P_"th"$.
]

=== 1D Axial Momentum & Common-Plenum Flow-Split Closure

To close the continuous momentum equation (Document 1, Eq. (5.17)) and provide local channel pressure $P_j$ for the sodium boiling alarm, each channel $c$ integrates axial inertial, friction, grid form-loss, buoyancy, inlet orifice, and acceleration pressure drops from outlet plenum $P_"out"$ downward:
$ Delta P_c (mdot_c) &= sum_(j=1)^(N_z) [ (Delta z_j) / A_c (mdot_c^(n+1) - mdot_c^n) / (Delta t) + rho_("Na",j) g_0 thin Delta z_j + ((f_(b,j) Delta z_j) / D_h + K_("grid",j)) (mdot_c abs(mdot_c)) / (2 rho_("Na",j) A_c^2) ] \
  & quad + K_("orif",c) (mdot_c abs(mdot_c)) / (2 rho_("Na,in") A_c^2) + (mdot_c^2 / (rho_("Na,out") A_c^2) - mdot_c^2 / (rho_("Na,in") A_c^2)), $ <eq:na-momentum-disc>
where $K_("grid",j) = 0$ in wire-wrapped Superphénix bundles and $K_("orif",c)$ acts once at the channel inlet; $f_(b,j)$ is evaluated from Cheng--Todreas (Document 1, Eqs. (5.18)--(5.20)) and $NuNum$ / $hconv$ from Schad-Modified or Mikityuk (Eqs. (5.21)--(5.22)). At each TH update, a 1D Newton solve determines the common core plenum pressure drop $Delta P_"core"$ such that $sum_(c=1)^(N_"ch") mdot_c (Delta P_"core") = mdot_"core" (t)$ (unique while each channel's $Delta P_c (mdot_c)$ curve remains monotonic under forced flow, though buoyancy can break monotonicity at very low flow; if orifice-zone flows are prescribed directly instead, $Delta P_c$ simply reconstructs $P_j = P_"out" + sum_(l=j)^(N_z) Delta P_l$). Local saturation temperature $Tsat (P_j)$ from Document 1, Eq. (5.29) is checked at every node against $Tsat (P_j) - Delta T_"margin"$.

== Neutronics $arrow.l.r$ Thermal-Hydraulics Coupling <sec:num-coupling>

=== Neutronics $arrow.r$ TH Spatial Mapping

In `HexZ` and `RZ` modes, each assembly/ring TH channel $c$ maps one-to-one onto an axial stack of neutronic cells ${Omega_(c,j)}_(j=1)^(N_z)$ (if a hexagon is radially subdivided into $6$ or $24$ FVM triangles, nodal powers are summed over the sub-cells in channel $c$ at plane $j$, while the converged channel $(Teff_(,c,j), Tcool_(,c,j), rho_("Na",c,j))$ is broadcast back uniformly; in `Hex2D`, channel axial power profiles are reconstructed using a prescribed axial cosine/reference shape $f_"ax" (z)$ and collapsed back onto the slice per Document 1, Section 1.2).

=== Steady-State: Anderson-Accelerated Fixed-Point Picard (@alg:anderson-picard)

Let $x := (Teff, thin Tcool) in RR^(2 N_"th")$ denote the coupled thermal-hydraulic feedback state vector across all TH nodes (normalized by diagonal scaling weights $upright(W)_"scale" = op("diag")(1/T_("eff,ref"), 1/T_("Na,ref"))$, since $rhoNa (Tcool)$ is uniquely determined by `CoolantEos` in v1), and let $G(x)$ denote one full sequential sweep through cross-section/expansion update, #SP3/#P1 eigenvalue solve (@alg:wielandt), and parallel TH channel + TDMA solves. *Atome* accelerates Picard fixed-point iteration using *Anderson Acceleration (AA)* @walker2011 with history depth $m_"AA" in [3, 6]$.

#algorithm-box([Anderson-Accelerated Coupled Neutronics--TH Steady-State Solver])[
  + Initialize $x^((0)) = (T_("eff",0), T_("Na",0))$, history depth $m_"AA" = 4$, damping $beta_"AA" = 1.0$.
  + *for* $k = 0, 1, 2, dots, k_"max"$ *do*
    + Update state cross-sections and geometry expansions from $x^((k))$.
    + Solve #SP3/#P1 eigenvalue problem (@alg:wielandt, warm-started from $Phi^((k-1))$ for $k >= 1$) for $(keffIter((k)), Phi^((k)))$ and $qtriple^((k))$ normalized to $P_"th"$.
    + Solve multi-channel momentum flow-split (@eq:na-momentum-disc), axial sodium enthalpy (@eq:na-fvm), and radial TDMA pins (@eq:tdma-system) to obtain $G(x^((k)))$.
    + Form scaled fixed-point residual $f^((k)) = upright(W)_"scale" (G(x^((k))) - x^((k)))$ (with temperature residuals $Delta Teff, Delta Tcool$ from $G(x^((k))) - x^((k))$).
    + *if* $k >= 1$ *and* $abs(keffIter((k)) - keffIter((k-1))) < 10^(-8)$ *and* $norm(qtriple^((k)) - qtriple^((k-1)))_2 slash norm(qtriple^((k)))_2 < 10^(-6)$ *and* $max abs(Delta Teff) < 0.01 thin "K"$ *and* $max abs(Delta Tcool) < 0.01 thin "K"$ *then*
      + *break*
    + *end if*
    + Let $m_k = min(k, m_"AA")$; form tall $n times m_k$ residual-difference matrix $upright(F)_k = [Delta f^((k-m_k)), dots, Delta f^((k-1))]$ and step matrix $upright(X)_k$.
    + Solve thin QR factorization of $upright(F)_k$ (with $m_k times m_k$ triangular factor $upright(R)_k$) for least-squares weights $c^((k)) = op("arg min")_c thin norm(f^((k)) - upright(F)_k c)_2$ (with Tikhonov safeguard if condition number $> 10^8$).
    + Update $x^((k+1)) = x^((k)) + upright(W)_"scale"^(-1) (beta_"AA" f^((k)) - (upright(X)_k + beta_"AA" upright(F)_k) c^((k)))$.
  + *end for*
] <alg:anderson-picard>

=== Transient Multiphysics Coupling

Within each PCQM macro-step $[t_n, t_(n+1)]$ (@alg:pcqm), *Atome* executes $2$--$4$ tightly coupled implicit Picard iterations exchanging updated power $qtriple (rvec, t_(n+1))$ (including ANS-5.1 decay heat) to the implicit TH solver and updating $(Teff, Tcool, rhoNa)$, prompt axial fuel strain $epsilon_z$, and its prompt rod-shift component $+H_0 epsilon_z$ inside the loop until $max abs(Delta Teff) < 0.05 thin "K"$. Slow thermal-lag structural strains $(epsilon_r, Delta z_"CR,struct")$ driven by plenum/vessel inertia ($tau_"DL", tau_"diagrid" tilde.op 5$--$20 thin "s"$) are updated explicitly once per converged macro-step.
