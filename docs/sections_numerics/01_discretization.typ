#import "../common/template.typ": *
#import "../common/notation.typ": *

= Spatial Discretization (Unified 2D $R$-$Z$, 2D Hex & 3D Hex-$Z$) <sec:num-disc>

This chapter translates the continuous spatial domain abstractions (Document 1, Section 1.2) and the unified #SP3 / #P1 differential operators (Document 1, Section 2.2) into discrete algebraic systems. A single topology-agnostic cell-face graph unifies all supported core geometries so that linear-system assembly, eigenvalue solvers, and transient operators share one codebase.

== Unified Polyhedral Finite Volume Mesh Topology <sec:num-mesh>

Let $Omega subset RR^d$ be partitioned into $N_c$ non-overlapping control volumes (cells) ${Omega_i}_(i=1)^(N_c)$ connected across $N_f$ oriented faces ${Gamma_f}_(f=1)^(N_f)$. Every geometry backend constructs the same topological cell-face connectivity graph (whose connectivity is immutable, while geometric metric fields `volume`, `area`, and centroid distances update cleanly under thermal expansion):
- *Cell descriptor:* `Cell { id, volume, centroid, region_id, faces }` (carrying $V_i$ and cell center $rvec_i$);
- *Face descriptor:* `FaceDescriptor { owner, kind: FaceKind::Interior { neighbor, d_neighbor_cm } | Boundary(BoundaryCond), area_cm2, d_owner_cm }` (carrying $A_f$, $d_(i,f)$, $d_(j,f)$, and mutually exclusive interior neighbor vs. boundary condition `BoundaryCond::Albedo` holding per-group albedos $alpha_g$, or inhomogeneous verification forcing).

The four geometric realizations populate $(V_i, A_f, d_(i,f))$ as follows:
1. *2D $R$-$Z$ Rings (`RZ`):* Cell $(i_r, i_z)$ has annular volume $V_i = pi (r_(i_r+1/2)^2 - r_(i_r-1/2)^2) Delta z_(i_z)$ (Document 1, Eq. (1.1)), radial outer face area $A_f = 2 pi r_(i_r+1/2) Delta z_(i_z)$, axial face area $A_f = pi (r_(i_r+1/2)^2 - r_(i_r-1/2)^2)$, and centerline face $r = 0$ assigned area $A_f = 0$ (enforcing zero radial flux naturally). Radial face transmissibility defaults to the standard finite-volume planar-area form $A_f / d$ in @eq:harmonic-trans (second-order accurate; exact cylindrical logarithmic weighting $2 pi Delta z thin D / abs(ln(r_f / r_i))$ combined harmonically across heterogeneous interfaces is an optional `RZ` metric switch).
2. *2D Planar Hexagonal (`Hex2D`):* Each regular hexagonal prism of flat-to-flat pitch $PSA$ and unit thickness has $V_i = (sqrt(3)/2) PSA^2$, six lateral faces with $A_f = PSA / sqrt(3)$ and centroid distance $d_(i,f) = PSA / 2$. For sub-assembly refinement in FVM mode, each hexagon may be subdivided into $6$ equilateral triangles of side $s = PSA / sqrt(3)$, area $A_"tri" = V_i / 6$, and triangle-center-to-face normal distance $d_"tri" = s / (2 sqrt(3)) = PSA / 6$ (or recursively $24$ triangles via $1$-to-$4$ refinement). Transverse axial leakage adds $D0g(g) BzSq V_i$ to the $m = 0$ diagonal block and $5 thin D2g(g) BzSq V_i$ to the $times 5$-scaled $m = 2$ diagonal block.
3. *3D Hexagonal-$Z$ (`HexZ`):* Axial extrusion of `Hex2D` (whole hexagons or $6$-/$24$-triangle sub-meshes) with layer thickness $Delta z_k$, volume $V_i = A_"2D" Delta z_k$, lateral face areas $A_f = s_"edge" Delta z_k$, and top/bottom face areas $A_f = A_"2D"$.
4. *Future 3D Cartesian (`Cartesian3D`):* Rectangular bricks $Delta x times Delta y times Delta z$ map directly onto the identical orthogonal face-graph without touching any solver routine.

== Level 1 (Baseline): Cell-Centered Finite Volume Method (#SP3 & #P1) <sec:num-fvm>

Integrating the $times 5$-scaled continuous #SP3 system (Document 1, Section 2.2 and Section 2.5, Eq. (2.13)) over control volume $Omega_i$ and applying Gauss's divergence theorem yields the exact finite-volume balance for cell unknowns $(hat(phi)_(0,g,i), phi_(2,g,i))$:
$ sum_(f in partial Omega_i) A_f J_(0,g,f) + V_i Sigma_(t,g,i) (hat(phi)_(0,g,i) - 2 phi_(2,g,i)) &= V_i Q_(0,g,i), \
  5 sum_(f in partial Omega_i) A_f J_(2,g,f) + V_i [ (4 Sigma_(t,g,i) + 5 Sigma_(t 2,g,i)) phi_(2,g,i) - 2 Sigma_(t,g,i) hat(phi)_(0,g,i) ] &= -2 V_i Q_(0,g,i), $ <eq:fvm-balance>
where $J_(m,g,f) := nhat_f dot.op Jvec_(m,g)$ ($m in {0, 2}$) is the outward normal current density on face $f$. Let $tilde(phi)_(0,g) := hat(phi)_(0,g)$ and $tilde(phi)_(2,g) := phi_(2,g)$ denote the continuous #SP3 moment unknowns. Across an interior face $f$ separating heterogeneous cells $i$ (owner) and $j$ (neighbor) with normal distances $d_(i,f)$ and $d_(j,f)$ from cell centroids to the face, enforcing continuity of both $tilde(phi)_(m,g,f)$ and normal current $J_(m,g,f)$ gives:
$ J_(m,g,f) = D_(m,g,i) (tilde(phi)_(m,g,i) - tilde(phi)_(m,g,f)) / d_(i,f) = D_(m,g,j) (tilde(phi)_(m,g,f) - tilde(phi)_(m,g,j)) / d_(j,f). $ <eq:face-continuity>
Eliminating the interface scalar $tilde(phi)_(m,g,f)$ yields the *harmonic diffusion transmissibility* $tau_(m,g,f)$:
$ A_f J_(m,g,f) = tau_(m,g,f) (tilde(phi)_(m,g,i) - tilde(phi)_(m,g,j)), quad tau_(m,g,f) := A_f (D_(m,g,i) D_(m,g,j)) / (d_(i,f) D_(m,g,j) + d_(j,f) D_(m,g,i)) quad (m in {0, 2}). $ <eq:harmonic-trans>

Because $tau_(m,g,f) > 0$ depends only on scalar cell geometry and diffusion coefficients, it preserves flux and current continuity at sharp MOX/blanket/reflector/absorber interfaces while guaranteeing symmetric positive-definite within-group diffusion stencils. When `TransportMode::DiffusionP1` is active at runtime, the second equation in @eq:fvm-balance is omitted, $phi_(2,g,i) equiv 0$, and $tau_(0,g,f)$ builds the standard #P1 finite-volume stiffness matrix directly.

== Level 2 (High-Accuracy Upgrade): Trigonal-$Z$ Nodal Expansion Method <sec:num-nem>

To suppress spatial discretization error across steep MOX/blanket/control-rod gradients without resorting to $24$-triangle FVM sub-meshing, *Atome* specifies a Level 2 *Trigonal-$Z$ Nodal #SP3* solver following Duerigen and Fridman @duerigen2012 (extending the Cartesian DYN3D-#SP3 formulation of Beckert and Grundmann @beckert2008) directly atop the $6$-equilateral-triangle-per-hexagon subdivision of Level 1:

1. *Trigonal Transverse Integration:* Each hexagonal subassembly is partitioned into $6$ equilateral triangular prisms; within every triangular node, the 3D #SP3 PDEs are transverse-integrated onto the axial coordinate $z$ and the three triangle side-face normal directions (oriented at $120 degree$, integrating transversely along the orthogonal face-parallel coordinate) @duerigen2012.
2. *Basis Functions & Transverse Leakage:* Along each direction, the 1D transverse-integrated moments $(hat(phi)_(0,g)(xi), phi_(2,g)(xi))$ are expanded using quadratic polynomials plus analytical hyperbolic solutions ($cosh(lambda_("NEM",m) xi), sinh(lambda_("NEM",m) xi)$) corresponding to the homogeneous 1D #SP3 Helmholtz roots $lambda_("NEM",0)^2, lambda_("NEM",2)^2$, closed with quadratic (or flat baseline) transverse-leakage fitting across neighboring triangles and axial planes @beckert2008 @duerigen2012.
3. *Interface Coupling:* Node-averaged fluxes and incoming/outgoing partial currents $j_(m,g)^plus.minus$ on the lateral and axial faces are coupled via analytical response matrices, eliminating internal interface degrees of freedom while preserving exact Marshak #SP3 boundary conditions at core outer surfaces.

== Discrete Elimination of Marshak #SP3 Boundary Conditions <sec:num-marshak-elim>

Consider a boundary cell $i$ adjacent to an external boundary face $f = b$ with area $A_b$, centroid-to-boundary normal distance $d_(i,b)$, group albedo $alpha_g in [0, 1]$, and $gamma_g = (1 - alpha_g)/(1 + alpha_g)$. On face $b$, interior diffusive current continuity and the continuous Marshak #SP3 boundary condition (Document 1, Section 2.6, Eq. (2.20)) hold simultaneously:
$ vec(J_(0,g,b), J_(2,g,b)) = Dmat_(g,i) / d_(i,b) vec(hat(phi)_(0,g,i) - hat(phi)_(0,g,b), phi_(2,g,i) - phi_(2,g,b)) = Bmat_g vec(hat(phi)_(0,g,b), phi_(2,g,b)), $ <eq:marshak-discrete-eq>
where the diagonal diffusion matrix and $2 times 2$ Marshak boundary coupling matrix are
$ Dmat_(g,i) := mat(D_(0,g,i), 0; 0, D_(2,g,i)), quad Bmat_g := gamma_g mat(1/2, -3/8; -3/40, 21/40). $ <eq:marshak-matrices>

Solving @eq:marshak-discrete-eq algebraically for the boundary surface flux vector $(hat(phi)_(0,g,b), phi_(2,g,b))^T$ and substituting back yields the exact cell-centered boundary flux elimination:
$ vec(J_(0,g,b), J_(2,g,b)) = Hmat_(g,i,b) vec(hat(phi)_(0,g,i), phi_(2,g,i)), quad Hmat_(g,i,b) := Bmat_g (Imat + d_(i,b) Dmat_(g,i)^(-1) Bmat_g)^(-1). $ <eq:marshak-elim>

Explicitly inverting the $2 times 2$ matrix $Kmat := Imat + d_(i,b) Dmat_(g,i)^(-1) Bmat_g$ gives closed-form boundary entries with zero linear-algebra overhead:
$ Kmat = mat(1 + (gamma_g d_(i,b))/(2 D_(0,g,i)), -(3 gamma_g d_(i,b))/(8 D_(0,g,i)); -(3 gamma_g d_(i,b))/(40 D_(2,g,i)), 1 + (21 gamma_g d_(i,b))/(40 D_(2,g,i))), quad det(Kmat) = K_(11) K_(22) - K_(12) K_(21) > 0, $ <eq:marshak-2x2-inv>
$ Hmat_(g,i,b) = 1 / det(Kmat) Bmat_g mat(K_(22), -K_(12); -K_(21), K_(11)). $ <eq:marshak-H>
Multiplying the second row of $Hmat_(g,i,b)$ by $5$ inside @eq:fvm-balance yields a *symmetric* $2 times 2$ boundary contribution $Wmat thin Hmat_(g,i,b) A_b$ (with $Wmat := op("diag")(1, 5)$) added directly to cell $i$'s diagonal $2 times 2$ matrix block. (For analytical Dirichlet verification with boundary value $g_"MMS"$, `BoundaryCond::MmsFlux` adds $A_b Wmat Dmat_(g,i) / d_(i,b)$ to the diagonal---i.e., $A_b D_(0,g,i)/d_(i,b)$ in row 1 and $5 A_b D_(2,g,i)/d_(i,b)$ in row 2---and $A_b Wmat (Dmat_(g,i) / d_(i,b)) g_"MMS"$ to the right-hand side; pure MMS surface flux forcing enters the $times 5$-scaled RHS as $A_b Wmat g_"MMS"$.)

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
