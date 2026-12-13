#import "../common/template.typ": *
#import "../common/notation.typ": *

= Spatial Discretization (Unified 2D $R$-$Z$, 2D Hex & 3D Hex-$Z$) <sec:num-disc>

This chapter translates the continuous spatial domain abstractions (Document 1, Section 1.2) and the unified #SP3 / #P1 differential operators (Document 1, Section 2.2) into discrete algebraic systems. Every supported geometry produces the same cell-face graph, so assembly, eigenvalue, adjoint and transient solvers share one code path. Level 1 (cell-centered finite volumes, @sec:num-fvm) is the discretization of every production solve; Level 2 (nodal current corrections, @sec:num-nem) is the high-accuracy upgrade used for validation.

== Unified Polyhedral Finite Volume Mesh Topology <sec:num-mesh>

Let $Omega subset RR^d$ be partitioned into $N_c$ non-overlapping control volumes (cells) ${Omega_i}_(i=1)^(N_c)$ connected across $N_f$ oriented faces ${Gamma_f}_(f=1)^(N_f)$. Every geometry implements one trait, `GeometryEngine`, which exposes:
- *Cell arrays* of length $N_c$: volumes $V_i$ ($"cm"^3$ in 3D; area per unit height, $"cm"^2$, in 2D), centroids $rvec_i$ and material region indices;
- *Faces* `FaceDescriptor { owner, kind, area_cm2, d_owner_cm, center_cm }` carrying $A_f$ (an edge length in 2D), the owner centroid-to-face distance $d_(i,f)$ and the face centroid. `kind` is either `FaceKind::Interior { neighbor, d_neighbor_cm }` (with $d_(j,f)$) or `FaceKind::Boundary(BoundaryCond)`, where `BoundaryCond` is `Albedo` (per-group albedos $alpha_g$, closed by the Marshak elimination of @sec:num-marshak-elim), `DirichletZero`, or `MmsFlux` (prescribed boundary values for manufactured-solution verification).

Each mesh is validated when built: indices in range, owner $!=$ neighbor, no duplicated interior pair, and a consistent cell-to-face index (Creusot `C4`). Thermal expansion (`apply_expansion`, radial strain $epsilon_r$ and axial strains $epsilon_z$, one per layer or one for all) recomputes $V_i$, $A_f$ and the distances from the immutable cold reference geometry and checks that the connectivity is unchanged.

The geometric realizations populate $(V_i, A_f, d_(i,f))$ as follows:
1. *2D $R$-$Z$ rings (`RzMesh`):* Cell $(i_r, i_z)$, numbered $i_z N_r + i_r$, has annular volume $V_i = pi (r_(i_r+1/2)^2 - r_(i_r-1/2)^2) Delta z_(i_z)$ (Document 1, Eq. (1.1)) and its centroid at the radial midpoint. Radial faces have $A_f = 2 pi r_f Delta z_(i_z)$, axial faces $A_f = pi (r_(i_r+1/2)^2 - r_(i_r-1/2)^2)$, and $d_(i,f) = Delta r_(i_r) slash 2$ or $Delta z_(i_z) slash 2$. When the first radial edge is $r = 0$ no face is created on the axis, so no current crosses it; a positive inner radius gets a boundary face. Radial couplings use the planar two-point form of @eq:harmonic-trans; no logarithmic cylindrical weighting is implemented.
2. *2D hexagonal lattice (`Hex2dMesh`):* Flat-topped hexagons on axial coordinates $(q, r)$ with flat-to-flat pitch $PSA$. `HexSubdivision::Hex1` keeps whole hexagons: $V_i = (sqrt(3)/2) PSA^2$, six faces of length $PSA / sqrt(3)$, $d_(i,f) = PSA / 2$. `HexSubdivision::Tri(k)` splits each hexagon into $6 k^2$ equilateral triangles ($6$ for $k = 1$, $24$ for $k = 2$) of side $s = PSA / (sqrt(3) k)$, with $V_i = (sqrt(3)/4) s^2$ and $d_(i,f) = s / (2 sqrt(3)) = PSA / (6 k)$, the inradius. An optional transverse buckling $BzSq$ adds $D0g(g) BzSq V_i$ to the $m = 0$ diagonal block and $5 thin D2g(g) BzSq V_i$ to the $times 5$-scaled $m = 2$ diagonal block.
3. *3D Hexagonal-$Z$ (`HexZMesh`):* Extrusion of a `Hex2dMesh` over axial edges $z_k$: $V_i = A_"2D" Delta z_k$, lateral faces $A_f = s_"edge" Delta z_k$ with the 2D distances, axial faces $A_f = A_"2D"$ with $d_(i,f) = Delta z_k slash 2$, and no buckling term. Region indices may change from layer to layer (axial blankets, plena, absorber columns); the Superphénix stack distributes its $N_z$ layers over five zones of $20 slash 30 slash 100 slash 30 slash 20 thin "cm"$ (Creusot `C25`).
4. *$120 degree$ rotational sector:* A `Hex2dMesh` (`Hex1` or `Tri(k)`) built on the fundamental sector (307 of the 919 Superphénix assemblies, `CoreMap::to_sector_120`; Creusot `C17`, `C23`) receives rotational-periodic couplings from `apply_sector120_symmetry_bcs` before extrusion. Each face on a sector cut becomes an interior face to the cell its $120 degree$ rotation maps onto; the central hexagon keeps one third of its volume and of its face areas; faces leaving the core are vacuum ($alpha_g = 0$).

A 3D Cartesian geometry is not implemented, and no milestone schedules one.

Implementation: `atome-mesh::{rz, hex}`; index maps and their invariants in `atome-kernel::{graph, hexgeom, hexsym, axial}`.

== Level 1 (Baseline): Cell-Centered Finite Volume Method (#SP3 & #P1) <sec:num-fvm>

Integrating the $times 5$-scaled continuous #SP3 system (Document 1, Section 2.2 and Section 2.5, Eq. (2.13)) over control volume $Omega_i$ and applying Gauss's divergence theorem yields the finite-volume balance for cell unknowns $(hat(phi)_(0,g,i), phi_(2,g,i))$:
$ sum_(f in partial Omega_i) A_f J_(0,g,f) + V_i Sigma_(t,g,i) (hat(phi)_(0,g,i) - 2 phi_(2,g,i)) &= V_i Q_(0,g,i), \
  5 sum_(f in partial Omega_i) A_f J_(2,g,f) + V_i [ (4 Sigma_(t,g,i) + 5 Sigma_(t 2,g,i)) phi_(2,g,i) - 2 Sigma_(t,g,i) hat(phi)_(0,g,i) ] &= -2 V_i Q_(0,g,i), $ <eq:fvm-balance>
where $J_(m,g,f) := nhat_f dot.op Jvec_(m,g)$ ($m in {0, 2}$) is the outward normal current density on face $f$. Let $tilde(phi)_(0,g) := hat(phi)_(0,g)$ and $tilde(phi)_(2,g) := phi_(2,g)$ denote the continuous #SP3 moment unknowns. Across an interior face $f$ separating heterogeneous cells $i$ (owner) and $j$ (neighbor) with normal distances $d_(i,f)$ and $d_(j,f)$ from cell centroids to the face, enforcing continuity of both $tilde(phi)_(m,g,f)$ and normal current $J_(m,g,f)$ gives:
$ J_(m,g,f) = D_(m,g,i) (tilde(phi)_(m,g,i) - tilde(phi)_(m,g,f)) / d_(i,f) = D_(m,g,j) (tilde(phi)_(m,g,f) - tilde(phi)_(m,g,j)) / d_(j,f). $ <eq:face-continuity>
Eliminating the interface scalar $tilde(phi)_(m,g,f)$ yields the *harmonic diffusion transmissibility* $tau_(m,g,f)$:
$ A_f J_(m,g,f) = tau_(m,g,f) (tilde(phi)_(m,g,i) - tilde(phi)_(m,g,j)), quad tau_(m,g,f) := A_f (D_(m,g,i) D_(m,g,j)) / (d_(i,f) D_(m,g,j) + d_(j,f) D_(m,g,i)) quad (m in {0, 2}). $ <eq:harmonic-trans>

Because $tau_(m,g,f) > 0$ is symmetric in $(i, j)$, each interior face adds $+tau$ to both diagonals and $-tau$ to both off-diagonal entries, keeping flux and current continuous across sharp MOX/blanket/reflector/absorber interfaces. Off-diagonal $2 times 2$ blocks are therefore diagonal, $op("diag")(-tau_(0,g,f), -5 tau_(2,g,f))$: the two moments couple only inside the cell blocks and at boundaries. With the symmetric boundary term of @sec:num-marshak-elim the within-group matrices are symmetric positive-definite (Document 1, Proof P1a). The two-point flux measures distances along the face normal, which is consistent on the meshes of @sec:num-mesh because the segment joining two neighboring centroids is normal to their shared face. Faces with $A_f = 0$ are skipped. When `TransportMode::DiffusionP1` is active at runtime, the second equation in @eq:fvm-balance is omitted, $phi_(2,g,i) equiv 0$, and $tau_(0,g,f)$ builds the standard #P1 finite-volume stiffness matrix directly.

Implementation: `atome-neutronics::sp3` (2×2 BSR for #SP3, scalar CSR for #P1), assembled on a `MeshSparsityPattern` built once per mesh and shared by all groups; the pattern's symmetry and transpose map are checked (Creusot `C5`, `C7`).

== Level 2 (High-Accuracy Upgrade): Trigonal-$Z$ Nodal Expansion Method <sec:num-nem>

Level 2 keeps the Level 1 unknowns and sparsity pattern and corrects every face current with a one-dimensional analytic #SP3 solution, in the nonlinear iteration (NLI) form of nodal methods. It follows the trigonal-$Z$ nodal #SP3 approach of Duerigen and Fridman @duerigen2012 (extending the Cartesian DYN3D-#SP3 formulation of Beckert and Grundmann @beckert2008), but runs on the generic cell-face graph: the nodes are the `Tri(k)` triangular prisms (or the `Hex1` hexagonal prisms) of @sec:num-mesh, and each face is treated along its own normal.

1. *Two-node problem:* For each face and group, the owner and neighbor nodes are 1D slabs $xi in [-d, d]$ ($d = d_(i,f)$: $Delta z slash 2$ axially, the inradius laterally) with node-averaged moments $(hat(phi)_0, phi_2)$. The $2 times 2$ 1D #SP3 operator, with rows $(Sigma_r slash D_0, -2 Sigma_r slash D_0)$ and $(-2 Sigma_r slash (5 D_2), (4 Sigma_r slash 5 + Sigma_(t 2)) slash D_2)$, is diagonalized analytically into two modes with roots $lambda_("NEM",0)^2, lambda_("NEM",2)^2 > 0$ (Creusot `C24`). Each mode combines the hyperbolic homogeneous solutions ($cosh(lambda_("NEM",m) xi)$, $sinh(lambda_("NEM",m) xi)$) with the particular solution for a quadratic (Legendre $P_0$--$P_2$) source and transverse leakage. Matching the node averages and imposing continuity of $(hat(phi)_0, phi_2)$ and of $(J_0, J_2)$ at the face leaves a $2 times 2$ system for the face moments, which gives the nodal currents $J_(0,f)^"NEM"$ and $J_(2,f)^"NEM"$. Boundary faces are closed by the Marshak condition (@eq:marshak-matrices) or zero flux.
2. *Sources and transverse leakage:* Fission and in-scatter sources are fitted as quadratics along the face normal from the node and its neighbors (the collinear neighbors axially and on `Hex1`; on triangles, the neighbor across the face and the average of the neighbors behind the node). The transverse leakage is quadratic on axial faces (a three-node fit weighted by material similarity) and flat on lateral faces; `TransverseLeakageOrder::Flat` makes it flat everywhere.
3. *Current correction:* The face term of @eq:harmonic-trans becomes
   #math.equation(block: true, numbering: none, $ A_f J_(0,f) = (tau_(0,f) + delta tau_(0,f) - hat(D)_(0,f)) hat(phi)_(0,i) - (tau_(0,f) + delta tau_(0,f) + hat(D)_(0,f)) hat(phi)_(0,j), \
   A_f J_(2,f) = (tau_(2,f) + delta tau_(2,f) - hat(D)_(2,f)) phi_(2,i) - (tau_(2,f) + delta tau_(2,f) + hat(D)_(2,f)) phi_(2,j) - hat(D)_(20,f) (hat(phi)_(0,i) + hat(phi)_(0,j)), $)
   with the corrections chosen so that $A_f J_(m,f)$ equals $A_f J_(m,f)^"NEM"$ at the current iterate; boundary faces receive diagonal corrections. During the first half of the nodal updates $abs(hat(D)_(0,f)) <= r (tau_(0,f) + delta tau_(0,f))$ with $r = 0.95$, which keeps both coefficients positive (Creusot `C24`); where that bound cannot reproduce the nodal current, $delta tau_(0,f) in [0, 10 tau_(0,f)]$ is raised instead. Updates are under-relaxed with $omega = 0.5$ until the current mismatch $max_f abs(A_f J_f^"NEM" - A_f J_f) slash max_f abs(A_f J_f^"NEM")$ falls below $10^(-3)$, then applied with $omega = 1$. The resulting $Mmat_(g g)^"NEM"$ is not symmetric.
4. *Iteration:* After two unshifted Level 1 sweeps (cold starts only), each NLI cycle updates the corrections on all faces and groups, runs one multigroup sweep on $Mmat^"NEM"$ (within-group BiCGSTAB, @sec:num-inner, to $"clamp"(0.05 r_"outer", eta_"floor", 5 times 10^(-3))$, then $"clamp"(0.02 r_"outer", eta_"floor", 10^(-3))$ once $r_"outer" <= 10^(-3)$), refreshes the face currents, and applies a cell-level 1-group CMFD step (@sec:num-cmfd) whose prolongation relaxation is halved on a fission-source spike (floor $1 slash 8$) and not restored. The corrections freeze once converged or after 80 updates. `NodalAxisMode::AxialOnly` and `RadialOnly` restrict them to axial or lateral faces. With `use_cmfd_accel = false`, Wielandt steps (@alg:wielandt) replace the CMFD steps and the corrections are updated every second outer iteration.

Convergence requires a current mismatch below `d_hat_tol` ($10^(-8)$ by default) in addition to the outer tests of @sec:num-stopping; the nodal adjoint transposes the converged $Mmat^"NEM"$ (@sec:num-adjoint). Production solves (M7a to M8c, every CMFD and GPU path) use Level 1. Level 2 runs in the M7b validation suite (`m7b-bench`) on the CPU; CUDA builds offload its 1-group CMFD eigensolves to the device for meshes of at least 32,768 cells.

Implementation: `atome-neutronics::nem` (`TrigonalNemSolver`, defaults in `TrigonalNemConfig::default`); prism-face slots, intra-hexagon adjacency and the correction bounds in `atome-kernel::nodal` (Creusot `C24`).

#validity-box([Level 2 Accuracy and Known Limit])[
  - *Measured gain:* on the full 919-assembly core (`Conf1`), against a `Tri(2)` Level 1 reference on the same 40-layer axial mesh (882,240 cells), the reactivity error and the RMS fueled-assembly power error are $+664.3 thin "pcm"$ and $3.08 %$ for `Hex1` FVM, $-46.7 thin "pcm"$ and $0.28 %$ for `Hex1` NEM, $+93.3 thin "pcm"$ and $0.39 %$ for `Tri(1)` FVM, $-37.2 thin "pcm"$ and $0.12 %$ for `Tri(1)` NEM (`docs/results/m7b_validation/m7b_summary.csv`).
  - *33-group full core:* the NLI does not converge at production tolerances. Its current mismatch stalls at $4.9 times 10^(-4)$ (`Hex1`, 18 planes) and $1.73 times 10^(-3)$ (`Tri(1)`, 18 planes, after 80 updates), set by faces next to the sodium plenum and the B#sub[4]C columns where the upwind moment is not positive or the flux ratio is tiny (`docs/REVIEW.md` §19.3). Clamps and exclusions do not fix it; per-face adaptive damping and a positivity-preserving (partial-current) coupling are required. Not implemented; this is the critical path of M10 (Feat 2).
]

== Discrete Elimination of Marshak #SP3 Boundary Conditions <sec:num-marshak-elim>

Consider a boundary cell $i$ adjacent to an external boundary face $f = b$ with area $A_b$, centroid-to-boundary normal distance $d_(i,b)$, group albedo $alpha_g in [0, 1]$, and $gamma_g = (1 - alpha_g)/(1 + alpha_g)$. On face $b$, interior diffusive current continuity and the continuous Marshak #SP3 boundary condition (Document 1, Section 2.6, Eq. (2.20)) hold simultaneously:
$ vec(J_(0,g,b), J_(2,g,b)) = Dmat_(g,i) / d_(i,b) vec(hat(phi)_(0,g,i) - hat(phi)_(0,g,b), phi_(2,g,i) - phi_(2,g,b)) = Bmat_g vec(hat(phi)_(0,g,b), phi_(2,g,b)), $ <eq:marshak-discrete-eq>
where the diagonal diffusion matrix and $2 times 2$ Marshak boundary coupling matrix are
$ Dmat_(g,i) := mat(D_(0,g,i), 0; 0, D_(2,g,i)), quad Bmat_g := gamma_g mat(1/2, -3/8; -3/40, 21/40). $ <eq:marshak-matrices>

Solving @eq:marshak-discrete-eq algebraically for the boundary surface flux vector $(hat(phi)_(0,g,b), phi_(2,g,b))^T$ and substituting back yields the closed-form cell-centered boundary elimination:
$ vec(J_(0,g,b), J_(2,g,b)) = Hmat_(g,i,b) vec(hat(phi)_(0,g,i), phi_(2,g,i)), quad Hmat_(g,i,b) := Bmat_g (Imat + d_(i,b) Dmat_(g,i)^(-1) Bmat_g)^(-1). $ <eq:marshak-elim>

Explicitly inverting the $2 times 2$ matrix $Kmat := Imat + d_(i,b) Dmat_(g,i)^(-1) Bmat_g$ gives closed-form boundary entries with no linear-algebra call:
$ Kmat = mat(1 + (gamma_g d_(i,b))/(2 D_(0,g,i)), -(3 gamma_g d_(i,b))/(8 D_(0,g,i)); -(3 gamma_g d_(i,b))/(40 D_(2,g,i)), 1 + (21 gamma_g d_(i,b))/(40 D_(2,g,i))), quad det(Kmat) = K_(11) K_(22) - K_(12) K_(21) > 0, $ <eq:marshak-2x2-inv>
$ Hmat_(g,i,b) = 1 / det(Kmat) Bmat_g mat(K_(22), -K_(12); -K_(21), K_(11)). $ <eq:marshak-H>
Multiplying the second row of $Hmat_(g,i,b)$ by $5$ inside @eq:fvm-balance yields a *symmetric* $2 times 2$ boundary contribution $Wmat thin Hmat_(g,i,b) A_b$ (with $Wmat := op("diag")(1, 5)$) added directly to cell $i$'s diagonal $2 times 2$ matrix block. The other two boundary kinds are Dirichlet conditions: `BoundaryCond::DirichletZero` adds $A_b Wmat Dmat_(g,i) / d_(i,b)$ to the diagonal, i.e. $A_b D_(0,g,i)/d_(i,b)$ in row 1 and $5 A_b D_(2,g,i)/d_(i,b)$ in row 2, and `BoundaryCond::MmsFlux` adds the same diagonal term together with $A_b Wmat (Dmat_(g,i) / d_(i,b)) g_"MMS"$ on the right-hand side, where $g_"MMS"$ holds the prescribed boundary values of both moments (or of $hat(phi)_0$ alone, with zero for $phi_2$).

Implementation: `atome-kernel::marshak` (Creusot `C6`: $gamma_g in [0, 1]$, $det(Kmat) >= 1$, $Wmat Hmat_(g,i,b)$ symmetric positive semi-definite, and the #P1 limit). The `f64` builder evaluates the equivalent form $(Imat + d_(i,b) Bmat_g Dmat_(g,i)^(-1))^(-1) Bmat_g$ (push-through identity, same $Hmat_(g,i,b)$), with its determinant rescaled by $(1 + gamma_g d_(i,b) slash D_(0,g,i))(1 + gamma_g d_(i,b) slash D_(2,g,i))$ into $[15/64, 1]$ so that thick cells cannot overflow; `atome-neutronics::sp3` adds the blocks.

#theorem-box([Exact Discrete Boundary Limits of $Hmat_(g,i,b)$])[
  1. *Reflective / Symmetry ($alpha_g = 1 => gamma_g = 0$):* $Bmat_g = 0 => Hmat_(g,i,b) = 0$ identically (zero boundary leakage contribution).
  2. *Diffusion (#P1) Mode ($phi2g(g) equiv 0$):* Setting $B_(12) = B_(21) = B_(22) = 0$ reduces the $(1, 1)$ entry of @eq:marshak-H to the exact scalar Robin boundary transmissibility:
     $ H_(00) = (gamma_g / 2) / (1 + (gamma_g d_(i,b)) / (2 D_(0,g,i))). $ <eq:p1-robin-discrete>
]

#proof(title: [Proof P3 (Invertibility of $Kmat$ and Symmetry/PSD of $Wmat Hmat_(g,i,b)$)])[
  For physical diffusion coefficients $D_(0,g,i), D_(2,g,i) > 0$, boundary distance $d_(i,b) > 0$, and albedo $alpha_g in [0, 1]$, we have $gamma_g = (1 - alpha_g)/(1 + alpha_g) in [0, 1]$. Expanding @eq:marshak-2x2-inv directly yields
  $ det(Kmat) = 1 + gamma_g d_(i,b) (1 / (2 D_(0,g,i)) + 21 / (40 D_(2,g,i))) + 15 / 64 (gamma_g^2 d_(i,b)^2) / (D_(0,g,i) D_(2,g,i)) >= 1 > 0, $
  because $(1/2)(21/40) - (-3/8)(-3/40) = 75/320 = 15/64 > 0$; thus $Kmat$ is strictly non-singular across every mesh cell and group.

  With $Wmat := op("diag")(1, 5)$, when $gamma_g = 0$, $Bmat_g = 0$ and $Wmat Hmat_(g,i,b) = 0$ is trivially symmetric PSD. For $gamma_g > 0$, both
  $ Wmat Bmat_g = gamma_g mat(1/2, -3/8; -3/8, 21/8), quad Wmat Dmat_(g,i) = op("diag")(D_(0,g,i), 5 D_(2,g,i)) $
  are symmetric positive-definite ($Delta_1 (Wmat Bmat_g) = gamma_g / 2 > 0$ and $det(Wmat Bmat_g) = (75/64) gamma_g^2 > 0$). Factoring $Wmat Bmat_g$ out of @eq:marshak-elim gives
  $ Wmat Hmat_(g,i,b) = Wmat Bmat_g (Imat + d_(i,b) Dmat_(g,i)^(-1) Wmat^(-1) (Wmat Bmat_g))^(-1) = ((Wmat Bmat_g)^(-1) + d_(i,b) (Wmat Dmat_(g,i))^(-1))^(-1), $
  which expresses $Wmat Hmat_(g,i,b)$ as the inverse of the sum of two SPD matrices, proving that $Wmat Hmat_(g,i,b)$ is SPD for all $gamma_g in (0, 1]$.
]

== Partially Rodded Nodes (Rod-Cusping Mitigation) <sec:num-rod-cusping>

When a control-rod tip lies inside an axial layer, snapping the tip to a layer boundary gives a stair-stepped worth curve, and volume-weighting the tip layer overstates the absorption because the flux is depressed in its rodded part (rod cusping). For a top-down insertion, `build_core_rod_weights_3d` gives every cell of a rodded assembly its absorber fraction $eta in [0, 1]$: $1$ in fully rodded layers, the exact overlap in the single tip layer (Creusot `C24`), $0$ below. `blend_partial_rod_macro_xs` then mixes the unrodded ($u$) and rodded ($r$) macroscopic data of each tip cell with flux--adjoint weights,
#math.equation(block: true, numbering: none, $ Sigma_(x,g) = (1 - w_g) Sigma_(x,g)^u + w_g Sigma_(x,g)^r, quad w_g = (integral_"rodded" phi_g phi_g^dagger dif z) / (integral_"node" phi_g phi_g^dagger dif z), $)
where $phi_g$ and $phi_g^dagger$ come from one-group 1D diffusion solves (forward with down-scatter and the node's fission source, and adjoint) on 16 axial subcells of the tip node (8 unrodded, 8 rodded), with the reference fluxes of the cells below and above as boundary values. Scattering uses one weight per $(g', g)$ pair, built from $phi_(g')$ and $phi_g^dagger$; delayed-neutron data use the group-averaged weight. Without reference fluxes the weights fall back to $eta$; $eta = 0$ and $eta = 1$ select the pure data exactly, and the weights stay in $[0, 1]$ (Creusot `C24`). The blend acts on cross sections, so it serves Level 1 and Level 2 solves alike; the M7b S-curve applies it to Level 1 solves. On the 21-SCP bank S-curve (101 points in $1 %$ steps), the layer-snapped curve departs from the blended one by up to $203.9 thin "pcm"$ (at $54 %$ insertion); the blended curve is monotone and coincides with the snapped one at the 11 whole-layer insertions (`docs/results/m7b_validation/m7b_cusping_scurve.csv`).

Implementation: `atome-mesh::hex::build_core_rod_weights_3d`, `atome-neutronics::nem::blend_partial_rod_macro_xs`.
