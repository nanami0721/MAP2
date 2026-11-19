# Finite cutoff validation: formulas for independent review

This proposal changes neither the physical source nor its accepted cutoff
budget. It measures the finite extensions `[1e-10,1e-8]` and `[100,150]` using
saved populations. The 4-state pilot requires a separate release after the
original large source job and parent source audit finish.

Let `x=hν/(kT)`, `CP=π⁴/15`, `CR=4CP`. The unrenormalized weights are

\[
w_P(x)=\frac{x^3e^{-x}}{C_P(1-e^{-x})},\qquad
w_R(x)=\frac{x^4e^{-x}}{C_R(1-e^{-x})^2}.
\]

For each saved state the tail calculation returns

\[
\delta P=\int_{\rm two\ bands}w_P\kappa_\nu\,dx,\quad
\delta I=\int_{\rm two\ bands}\frac{w_R}{\kappa_\nu}\,dx.
\]

With the original order-4 means `P0,R0`, use

\[
P_{\rm ext}=P_0+\delta P,\quad
q=R_0\delta I,\quad R_{\rm ext}=\frac{R_0}{1+q},\quad
\epsilon_P=\frac{\delta P}{P_0},\quad
\epsilon_R=\frac{q}{1+q}.
\]

Both errors must be at most `1e-4`. Directly computing the ratios avoids
subtracting almost equal means. The proposed internal tail-quadrature checks
are `|δP4−δP2|/P0 <= 1e-6` and `R0|δI4−δI2| <= 1e-6`.

## Positive source coefficients

Use the existing accepted `DerivativeSpectrum.coefficients(...,variable=None)`
on saved `_n,ne`. In its exact order the coefficients are

\[
c_i=\frac{n_i}{\rho},\quad
c_1=\frac{n_e(n_{\rm H^+}+n_{\rm He^+})}{\rho},\quad
c_2=\frac{4n_en_{\rm He^{++}}}{\rho},\quad
c_-=\frac{n_{\rm H^-}}{\rho},\quad
c_J=\frac{n_{\rm H,ground}n_ekT}{\rho}.
\]

No equilibrium solve, KKT response or ideal H-minus reconstruction occurs.
Define

\[
C_{\rm ff}(T)=C_{\rm RL}T^{-1/2}(kT/h)^{-3}.
\]

The ion free-free opacity is exactly

\[
\kappa_{\rm ff}=C_{\rm ff}x^{-3}(1-e^{-x})
 [c_1g_1(T,x)+c_2g_2(T,x)].
\]

`g_z^-` and `g_z^+` are the actual cubic Gaunt interpolant's minimum and
maximum on a finite band. Contract the four gamma weights first, then find
the extrema of each resulting cubic in `log10(x)` at endpoints and derivative
roots, using the actual shifted source stencil. No source smoothing occurs.

## Low band: `a=1e-10`, `b=1e-8`

Source-only preflight verifies that this band has no bound-free absorption:
its highest photon energy is `8.6863e-9 eV`, while the lowest translated
bound-free threshold is `0.0084990 eV`. The runner checks this again at each T.

With `λT=hc/(kT)` in microns, John's long-wave coefficient can be written

\[
J(T,x)=\sum_j A_j(T)\lambda_T^{p_j}x^{-p_j},
\qquad p_j=(2,0,-1,-2,-3,-4).
\]

Set `d_j=2−p_j` and `B_j=A_j λT^{p_j}`, so

\[
Q(x)=x^2J(T,x)=\sum_j B_jx^{d_j},\qquad
Q^- = B_0-\sum_{j>0}|B_j|b^{d_j}>0.
\]

The low-band Planck envelope follows from
`wP κff = Cff exp(−x)(c1 g1+c2 g2)/CP` and `wP<=x²/CP`:

\[
\delta P_L\le
\frac{C_{\rm ff}(c_1g_1^++c_2g_2^+)(b-a)}{C_P}
+\frac{c_J}{C_P}\sum_j
 |B_j|\frac{b^{d_j+1}-a^{d_j+1}}{d_j+1}.
\]

A positive opacity lower envelope is

\[
K_L^- = C_{\rm ff}b^{-3}(1-e^{-a})(c_1g_1^-+c_2g_2^-)
+c_JQ^-/b^2.
\]

Because `wR<=x²/CR`,

\[
\delta I_L\le\frac{b^3-a^3}{3C_RK_L^-}.
\]

## High band: `A=100`, `B=150`

All wavelengths here are below John's UV join. The declared `p2` extension
has `J ∝ x⁻²`, so `J(B)` and `J(A)` are lower and upper unit bounds. Every
bound-free curve is bounded above by its global source cross-section maximum
divided by its declared scaling factor; stimulation is at most one. Write
their population-weighted sum, including H-minus, as `Sbf`.

\[
K_H^- = C_{\rm ff}B^{-3}(1-e^{-A})(c_1g_1^-+c_2g_2^-)+c_JJ(B),
\]
\[
K_H^+ = S_{\rm bf}+C_{\rm ff}A^{-3}(c_1g_1^++c_2g_2^+)+c_JJ(A).
\]

Ignoring the nonnegative bound-free terms in the lower bound is conservative.
The weight-only integrals satisfy

\[
W_P^+ =\frac{e^{-A}(A^3+3A^2+6A+6)}{C_P(1-e^{-A})},
\]
\[
W_R^+ =\frac{e^{-A}(A^4+4A^3+12A^2+24A+24)}{C_R(1-e^{-A})^2}.
\]

Therefore `δPH <= KH+ WP+` and `δIH <= WR+/KH−`. Using the analytic weight
integrals to infinity bounds the finite band; it does **not** evaluate or
assume an opacity beyond `x=150`. The highest extended photon energy is
`130.2941 eV`, below the complete source coverage `135.9104 eV`; H-minus
coverage is also checked separately by the runner.

The implemented floating envelopes pad Gaunt extrema outward by `1e-10`
times their scale, the John polynomial lower bound by `64 eps`, and the
weight bounds by a relative `1e-12`. They are independently checkable function
bounds with floating-root padding, not interval arithmetic or atomic-data
uncertainty bounds. An unresolved nonpositive lower envelope stops the job.

## Separate monolithic check and scope

The bulk job computes only the new bands. At 24 separately frozen training
points, a `separate_monolithic_same_backend` `[1e-10,150]` order-2/order-4 calculation at the same saved
populations uses the same accepted `PreparedSpectrum`/contraction backend and checks the
tail-additive result and its altered quadrature
partition. Six columns nearest the nominal temperatures
`1500,2000,4000,6000,8000,10080 K` each select four distinct densities: physical
low/high endpoints, largest remaining absolute Planck temperature derivative,
then largest remaining absolute Rosseland temperature derivative. Selection
uses existing raw derivatives, never new integrals or held-out errors.

This is not an independent implementation. The parent separately recomputes
the four pilot points using its own components/quadrature implementation.

The first pilot uses only the four physical endpoint combinations at the
lowest/highest T, with every point receiving the monolithic check. The bulk
job's 24 monolithic checks are the explicitly budgeted main-band recomputation;
the remaining bulk states do not repeat it. These checks qualify two mean
cutoffs. No first-derivative cutoff result is labelled passed without an
explicit calculation, and no continuous-domain atomic-uncertainty theorem is
claimed. Later off-grid cutoff checks can reuse separately authorized saved
holdout populations without resampling them.


## Resource preflight

A source-knot-only count (no integrals) gives329,388 full-extension intervals
at the largest selected T, hence1,317,552 order-4 nodes. The unchunked
means-only basis is2.087 GB. Explicit constructor locals contribute0.0606 GB;
John's36-entry table per node and expression temporaries contribute0.519 GB.
Measured source-process memory plus a256 MiB allocator/HDF reserve contributes
0.635 GB, for a3.302 GB predicted peak. This accounting applies to the4pilot
and six full-control T columns; it does not infer memory from the tail basis.

The implementation streams a **single original full-grid knot list** in at
most32,768 intervals per chunk, so the reference's GL nodes and weights are
unchanged. Only storage and positive summation are partitioned. The same
live-array model predicts0.900 GB for this streamed full-extension check and
1.903 GB for the largest tail constructor. These are estimates, to be checked
against the pilot's actual peak RSS. Both pilot and bulk retain the4 GB hard
cap; the pilot also retains120 seconds and four states. No core source helper
was modified to achieve this memory bound.
