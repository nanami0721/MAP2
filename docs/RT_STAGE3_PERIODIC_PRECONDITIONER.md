# Constant-mode scaling of periodic closure

The physical seam equation remains A x=b, A=I-T, with the same short-characteristic
transport, eight initial fixed-point steps, restarted GMRES40, two-pass
orthogonalization,1000 total operator-call cap,1e-10 relative-to-I AND
relative-to-RHS true residual criteria, and independent final physical-seam
closure check. Signed Krylov vectors are unchanged.

The stable loss sweep computes l=A 1 directly from positive attenuation losses;
it does not subtract nearly equal full intensities. For the global seam mean
M and finite positive mean loss m=M(l), apply only a right preconditioner

    P v = v-M(v)+M(v)/m,
    A P v = A(v-M(v)) + M(v) l/m.

The production expression forms l/m first, avoiding an unnecessary potentially
large intermediate M(v)/m in the Arnoldi operator. Krylov basis vectors retain
their ordinary zero-mean fluctuation component; their constant contribution to
the physical solution is updated by y*M(v)/m. That physical constant must remain
finite. The actual solution, all true residuals and final returned intensities
use the original A. No source, intensity, face flux, or heating correction is
introduced. Nonpositive/nonfinite global m is an explicit failure. Genuine
vacuum/nonuniqueness checks remain before preconditioning.

The preconditioner identity is `constant_mode_right_mean_loss_v1`; per-direction
mean losses, true dual residuals and operator counts are stored in raw audit
metadata and standalone RT output. Typed periodic failures preserve complete
Krylov history (warm, Arnoldi L2 estimate, true max residual, final), operator
counts and scales; normal failures also preserve exact owned T/chi/rho/internalE
for static replay. `replay_failed_medium.py` copies T and chi by global IDs.

Original failure retained at
`build/rt-stage3-mhd-wave-ladder-development/wave-ideal_mhd-uct_hll-constant-N128-rad`.
Diagnostic-only snapshot9ff2ace reproduces direction8 call1000, true RHS residual
.935018 atcall993 (far above an arithmetic floor). Parent independently assembled
the512node SC system and131seam system; the production seam A/b/l agreed within
4e-16 and had mean loss3.5387094077123e-5. This establishes a constant-mode scale
problem rather than an altered or nonunique transport equation.

Initial normal-state development after preconditioning, at
`build/rt-stage3-periodic-diagnostic/normal-N128-preconditioned`, gives direction8
297operator calls, residual/I1.70188e-15 and residual/RHS4.73176e-11;
all-direction worst residual/RHS6.81396e-11. Parent's independent matrix/right-
preconditioner experiment also converges without changing the equation or gates.
Full coupled-run, MPI, old Stage2 thin/thick/nonuniform/vacuum and dense-reference
regressions remain required before final acceptance. These are development
results, not a final source/data/binary freeze.
