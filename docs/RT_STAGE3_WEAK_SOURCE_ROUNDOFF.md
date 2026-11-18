# Weak-source coupled-wave energy arithmetic allowance

This appendix proposes an explicit branch for the frozen small-amplitude coupled
wave cases only. It does not change the thermal source-only criterion, raw RHS
checks, local SSPRK2 checks, or wave amplitude/phase checks. Original source-scaled
residuals must remain reported.

For each cell the actual coupled implementation executes, in order,

\[
 H_1=\operatorname{fl}(0 E_0+1(E_0+\Delta t R_0)),\quad
 E_1=\operatorname{fl}(H_1+\Delta t Q_0),
\]
\[
 H_2=\operatorname{fl}(\tfrac12 E_0+
                \tfrac12(E_1+\Delta t R_1)),\quad
 E_2=\operatorname{fl}(H_2+\tfrac12\Delta t Q_1).
\]

Here R is the stored finite-volume fluid energy RHS and Q is the independently
stored radiation RHS, in solver units. The factors one and one half are exact in
binary arithmetic. The first hydro expression includes an exact zero product;
the code nevertheless uses the common update expression. There are two hydro
updates and two subsequent source additions; the source is not combined with R
before the hydro update. Flux differences, divisions, and the formation of R are
separately covered by the raw fluid-RHS check.

With unit roundoff u=epsilon/2, the standard local error bound for an addition is
u(|a|+|b|), and for multiplication is u|ab|. Counting the hydro additions,
source additions, and timestep products gives, to first order in u,

\[
 |e_1|\le u(|E_0|+2|\Delta t R_0|+|H_1|+2|\Delta t Q_0|),
\]
\[
 |e_2|\le \tfrac12|e_1|+
 u[\tfrac12|E_1|+|\Delta t R_1|+|H_2|+
       |\Delta t Q_1|+|E_2|].
\]

An FMA may reduce these errors. These expressions expose the actual operation
count; they are not bounds on the physics, EOS inversion, or SC discretization.
For the weak waves all E are positive, dt R and dt Q are perturbations to E,
and the generous envelope 8 epsilon (|E0|+|E1|+|E2|) covers these update terms.
It is a qualification allowance restricted to these weak-source cases, not an
unconditional theorem for arbitrary shocks or cancelling negative energies.
A formal run must retain the raw states and verify this weak-update regime.

The proposed per-step acceptance is

\[
 |\Delta E+\mathcal F_{fluid}-\mathcal S_{rad}|
 \le10^{-10}(\mathcal A_{rad}+\mathcal A_{fluid})+
 8\epsilon\sum_i V_i(|E_{0i}|+|E_{1i}|+|E_{2i}|).
\]

All quantities use one consistent cgs energy unit for active dimension D.
Delta E is computed from actual committed endpoints, cell by cell, never from
the predicted RHS or by subtracting two large global totals. A_rad is the
SSPRK2 time integral of absolute local heating; A_fluid is the absolute physical
boundary energy flux integral. The cumulative test sums the per-step right-hand
sides. Per-cell subtraction and global summation errors must also be included
in the independent arithmetic audit; this envelope must not be presented as an
arbitrary-size MPI reduction theorem.

Parent independent development evidence is
`DEVELOPMENT_MHD_WEAK_SOURCE_ROUNDOFF.json` with `weak_energy_budget.py`:
the maximum original no-floor source-relative discrepancy is
2.775674348e-9, while the maximum discrepancy divided by the proposed arithmetic
allowance is 0.01197. These results are development evidence and do not establish
final source/data/binary qualification. Parent approval is required before this
branch is frozen in the qualification contract.
