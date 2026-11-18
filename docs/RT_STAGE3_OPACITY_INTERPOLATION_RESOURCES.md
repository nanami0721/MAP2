# Read-only interpolation/resource comparison

Status:2026-11-19 engineering evidence only. The approved production method
remains positive log-bilinear until the user explicitly approves a change.
No bicubic production table, loader or large generation is implemented here.
All comparisons use the identical frozen continuum/EOS model and numerical
budgets; no new physical data are generated for this analysis.

## Actual difficult-cell evidence

The Pmax prototype covers one original64×96 base cell,
rho1e-18–1.6681005372e-18g/cm3,T4799.7871–4897.0115K. It reached256isotropic
leaves and stopped because the next complete mesh would exceed the256unique-T
budget. It used162distinctT bases,220actual basis builds and3058direct states
in793s, peakRSS4.69GB. All256leaves remained derivative failures; none was
hidden by physical masks. Means passed with maximum5.72e-5 error.

Separate maximum derivative-budget ratios (1 means pass) are:

| Mean | dlnκ/dlnrho | dlnκ/dlnT |
|---|---:|---:|
| Planck | .326 | 82.78 |
| Rosseland | .319 | 78.26 |

Observed diagonal log-curvature maxima are .156/.154 in density and192/188
in temperature. The1Dsecant estimate h<=2*budget/curvature gives log-density
step about.098 and log-temperature step1.5e-5 near the zero derivative.
A uniform isotropic refinement would therefore have about4.19million leaves
in this **single** base cell; a directional tensor estimate is about8016cells.
These are heuristic cost estimates, not proofs of sufficient mixed/seam
accuracy. An anisotropic C0 proposal must still prove constraints, coverage,
seam continuity and both one-sided direct derivative budgets.

## Existing-data Hermite diagnostic

Let x=lnrho,y=lnT and F=lnκ. A tensor bicubic Hermite cell uses shared vertex
jets (F,Fx,Fy,Fxy). Its basis is H0=2t3-3t2+1,H1=-2t3+3t2,
K0=t3-2t2+t,K1=t3-t2. With cell widths hx,hy,

    F(u,v)=sum_ab [ Ha(u)Hb(v)Fab
                   +hx Ka(u)Hb(v)Fx,ab
                   +hy Ha(u)Kb(v)Fy,ab
                   +hx*hy Ka(u)Kb(v)Fxy,ab ].

Taking exp guarantees positive κ. Analytic derivatives come from this same
polynomial. On conforming shared edges both F and the normal derivative use
the same shared Hermite data, giving C1; it must still be checked numerically.
Positive log interpolation does not by itself prevent overshoot, so direct
error/derivative qualification and source masks remain mandatory.

`compare_interpolants.py` only reads the pilot source cache. It distinguishes
**stored vertices** from **all source states used to estimate mixed jets**:

| Diagnostic | Stored vertices | Source training states | Held-out states | Maximum mean error | Max D budget ratio | Failures |
|---|---:|---:|---:|---:|---:|---:|
| Bilinear4cells | 9 | 9 | 3049 | .003235 | 698.5 | 3049D |
| C1, own3×3 mixed FD | 9 | 9 | 3049 | 2.434e-6 | .572 | 0 |
| C1, auxiliary17×17 mixed FD | 9 | **289** | 2769 | 1.253e-6 | .332 | 0 |
| C1, own5×5 mixed FD | 25 | 25 | 3033 | 8.90e-8 | .0391 | 0 |

The auxiliary result does not mean only9physical states were computed: its
mixed derivatives used289training states, all excluded from holdout testing.
The own-grid comparison estimates mixed derivatives from that grid's own
shared first derivatives, with no auxiliary physical states. The parent
independently reproduced the own3×3 outcome (D ratio.572). Mixed derivative
estimates are not yet independently certified second KKT responses, and this
is one difficult cell, not global acceptance of a changed algorithm.

## Offline and online engineering costs

Bilinear stores two log means per vertex (16bytes), while shared C1 jets
store four numbers per mean (64bytes). C1 thus costs4times more per vertex;
it may need far fewer vertices. For the local4cell diagnostic the stored
C1 data are576bytes. The projected8016cell directional bilinear grid would
have about9360vertices/150KB, but it has not actually passed qualification.
A full4.19millioncell isotropic tensor would use about67MB of value data,
before tree/search/qualification evidence. Those projections must not be
presented as measured accepted data or generalized to the full target domain.

Reliable production mixed jets could be obtained from direct KKT derivative
responses at h and h/2 displaced coordinates, with actual convergence checks.
A temperature-column implementation can share the displaced T spectra across
density nodes. A two-sided h/h2 method requires up to5temperature locations
per nominal T column (base,±h,±h/2), plus their equilibrium/response work.
These auxiliary states and spectral builds must be counted. Using a coarse
self-grid FD is cheaper but must demonstrate global mixed-jet convergence and
all final mean/derivative budgets; the local diagnostic cannot substitute.

Online conforming tensor C1 keeps the same coordinate search and unit/status
contract. A selected mean reads16shared jet values instead of4bilinear
values and evaluates a4×4polynomial and its derivatives instead of4corner
weights. Arithmetic/data access per query rises by a modest constant factor;
actual CPU/Kokkos/device costs require measurement. A smaller total table may
improve cache behavior, but no speedup is claimed without a native benchmark.
The existing EOS already uses related shared Hermite representations; reuse
would still require dedicated opacity tests and an explicitly versioned
format/identity. CPU acceptance remains separate from later GPU platforms.

Any changed production interpolant requires the user's decision, a revised
frozen numerical specification, immutable table identity, full global and
seam/direct qualification, rollback/restart integration and parent holdouts.
This report authorizes none of those changes.
