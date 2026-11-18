# Computable explicit radiation timestep proposal

Gate proposal, 2026-11-18. This bounds response magnitude; qualification also
checks finite-tau eigenspectra and SSPRK2 time integration against independent
semidiscrete ODE solutions. No universal assertion of physical thermal
stability is made for temperature-dependent opacity.

Use cgs material energy density E and fixed rho,momentum,B for a radiation
source variation. C_j=rho_j cv_j>0, dT_j/dE_j=1/C_j. Every derivative column j
is divided by C_j, never receiver C_i. Include stage boundary states in the
maxima below; a fixed imposed intensity has zero material derivative.

For the SC formal solution define a=exp(-t), f=(1-a)/t, u=f-a, d=1-f.
All coefficients are nonnegative and sum to one. At t=0 use their analytic
limits. Derivatives with respect to ln t are

    da/dln t=-t*a, du/dln t=t*a-u, dd/dln t=u.

Since 0<=t*a<=1-a and 0<=u<=1-a,

    |da/dln t|+|du/dln t|+|dd/dln t|
      =2*max(t*a,u) <= 2*(1-a).

Convex interpolation of chi on either end, then trapezoidal optical depth,
implies sum_j |d ln t / dE_j| <= G, where

    G=max_j |d ln chi_j/dT_j|/C_j
     =max_j |d ln kappa_j/d ln T_j|/(T_j*C_j).
    S=max_j [(4*sigma_SB*T_j^3/pi)/C_j].

The maximum includes every actual node of each formal stencil and material
boundary. If boundary material is a convex average before EOS evaluation,
its E-column derivative bound is computed through that average and EOS,
rather than assumed equal to a center value. Prescribed incoming I contributes
to Imax but its derivative is zero unless it depends on that boundary material.
Let Imax=max(all B,all prescribed incoming I), including every angular value.
For each row, the absolute-column sum sensitivity of center intensity obeys

    Z <= a*interp(Z) + (1-a)*S + 2*(1-a)*Imax*G.

Thus Zmax=S+2*Imax*G is an invariant upper bound. Open sweeps inherit it from
their incident values. The anchored periodic solution inherits the same bound
by nonnegative iteration/closure; the already rejected unanchored closed
vacuum class cannot be used to claim this response bound. The same proof
applies to shared faces, including oblique upstream interpolation.

For W_d=sum_q w_q*|n_qd| and cell widths h_d, a conservative finite-tau row
norm for Qface is

    Lface = 2*Zmax*sum_d(W_d/h_d).

The two factors per axis are its plus and minus faces. This bound counts their
absolute sensitivities before cancellation, so it remains valid when the
actual stencil has signed offdiagonals. At fixed opacity, it bounds the
Jacobian of the actual finite-tau face evaluation, not a continuum surrogate.
In the thick uniform limit the diffusion response has

    D_T=16*sigma_SB*T^3/(3*chi*C),
    |lambda|max <=4*sum_d(D_T/h_d^2),
    dt_FE <=1/[2*sum_d(D_T/h_d^2)].

The all-tau Lface streaming bound is deliberately more conservative at large
chi*h. Its cost will be measured, never presented as an optimized diffusion
bound. It removes reliance on Q magnitudes near equilibrium.

The local absorption response row bound is

    b_i=4*sigma_SB*T_i^3/pi,
    G_i=|d ln kappa_i/d ln T_i|/(T_i*C_i),
    Labs_i=4*pi*chi_i*(Zmax+b_i/C_i+|J_i-B_i|*G_i).

Set x_i=(chi_i*hmax/.1)^2, w_i=exp(-x_i), beta_i=-expm1(-x_i).
The mixing derivative contributes |Qabs-Qface|*2*x*w*G_i, giving

    Lrad_i=w_i*Labs_i+beta_i*Lface+|Qabs_i-Qface_i|*2*x_i*w_i*G_i.

Evaluate x*exp(-x) as zero for infinite x (its analytic limit), avoiding 0*inf.
At chi=0 Qrad is exactly zero and the source response rate is zero, provided
the controlled zero-opacity branch has identically zero derivative.

Take MPI-global minima of hydro CFL/event time, default .1*C*T/|Qrad| and
.1/max_i Lrad_i. The latter is finite at Qrad=0 whenever the radiation
response is nonzero. True inert vacuum permits infinity. Convert times from
cgs through the same unit adapter. Reevaluate bounds at each RHS; stage2
violation rejects the whole attempt and halves dt. Stage2 accepted budgets
retain dt/2 weight for each stage only on final transaction commit.

The .1 factor is a conservative explicit response step scale. A row norm
alone is not an absolute-stability theorem for all nonnormal or physically
unstable systems. Freeze matrix cases (constant/variable chi, actual opacity
slopes, thin/intermediate/thick, low/near-Nyquist/Nyquist), compare spectra and
SSPRK2 updates at this bound and its refinements, and require independent ODE
agreement and temporal order. Physical growing modes must converge with dt.
