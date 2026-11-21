# Stage 4A.1 CPU short-characteristics qualification

The opt-in `bezier2` formal solution uses a bounded quadratic Bézier interpolant for extinction in geometric distance and for the Planck source in optical depth. The current and upstream endpoints delimit each segment. A third, downstream material sample provides the nonuniform centered derivative at the current endpoint. The Bézier control is clipped to the segment endpoint range and the derivative is zeroed at an extremum. An outgoing endpoint with no downstream material sample uses the linear segment. For a segment of length $h$, the integrated extinction is $h(\chi_u+\chi_c+\chi_o)/3$. The forward optical depth used for the source derivative uses the same centered extinction derivative, with its control clipped to the forward endpoint range. An exactly transparent segment transmits its upstream intensity unchanged.

Transverse material and intensity stencils retain linear interpolation in each transverse axis. Downstream links carry material only. The periodic intensity operator uses the same links and seam variables as the linear baseline, with the revised attenuation. Shared faces use the same formal integration and bounded quadratic material interpolation between adjacent centers along the face normal. Physical faces use their supplied endpoint material. The heating blend and shared face flux ownership remain those of Stage 3.

## Numerical gates fixed before execution

- At optical depths zero and from \(10^{-14}\) to \(10^6\), including the thin-series transition, require nonnegative Bernstein weights, each within \(5\times10^{-13}\) relative error of independent high-precision integration where nonzero. Require weight normalization within \(5\times10^{-15}\) absolute error, exact zero-depth transmission, and the thick-limit approach to the local source.
- In a smooth monotone stratification with curved extinction in geometric distance and a source quadratic in the analytic optical depth, use 16, 32, 64 and 128 cells and the same rays and boundary data for both schemes. Against independent ray integrals, face moments and flux divergence, require fine-grid mean absolute Bézier error below half the linear error for center intensity, shared face flux and absorption heating, with order at least 2.3 over the final refinement. For the mixed heating require improvement over linear and order at least 2.0. Normalize errors by the maximum magnitude of each corresponding reference field.
- Require exact numeric output parity for default and explicit `linear`, and normalized differences at most \(10^{-12}\) for the same opt-in case across CPU MPI decompositions. Exercise both ray orientations, physical and periodic boundaries, zero and thick extinction, equilibrium and center/face positivity.
- Exercise the coupled CPU entry point and restart with the existing bounds for energy accounting, periodic convergence, and admissibility. Existing gray linear checkpoints must still be readable.

The stratified fixture uses $x\in[0,1]$ cm, `tau(x) = 0.7*x + 0.45*x^2 + 0.2*x^3`, `chi(x) = d(tau)/dx`, and `B(x) = 1e10*(1.1 + 0.7*tau + 0.45*tau^2)`. The two rays have x projectors 0.8 and -0.6, equal weights $2\pi$, and respective incoming intensities $0.4\times10^{10}$ and $2.4\times10^{10}$. The reference for mixed heating uses the exact ray flux on each face, its finite-volume difference, and the prescribed discrete blend. The test integrates along each ray with 64-point Gauss–Legendre quadrature in geometric space. The additional static fixtures use exactly zero extinction, uniform thick emission, a discontinuous medium, and periodic equilibrium and sinusoidal material.

The supplementary smooth holdout adds `0.03*x^4` to optical depth and
`1e10*(0.3*tau^3 + 0.08*tau^4)` to the source. It measures the final-refinement
order separately for each center ray and face ray, face flux, absorption
heating, and mixed heating. The original exactly quadratic fixture retains its
measured errors and nominal rates even when the center fields reach roundoff.

## Runtime selection

Set `formal_scheme` to `bezier2` in static RT JSON v1 or v2. Static v2 with
`shared_face_heating=true` produces the directly swept face intensities.
Static v1 retains its original flux-divergence diagnostic.
Set `radiation_formal_scheme=bezier2` and a positive `radiation_fixed_dt` in
a fluid input for radiation feedback, in either coupled or thermal-only mode.
The time step is capped by this prescribed value and is also subject to
the hydrodynamic limit, event clipping, fractional heating and cooling limit,
and state admissibility. The scheme's clipped derivative has signed
dependencies, so the linear Stage 3 Jacobian response bound is inapplicable.
The fixed-step checks qualify the tested time-step choices. They do not
establish an automatic response bound for Bézier transport.

## Reproduction

Build D1V1, D2V3 and D3V3 with the CPU release preset. Use the unchanged Stage 3
D1V1 executables to check numeric parity and checkpoint compatibility.

```sh
python3 solver/tests/rt/bezier_stage4a1.py D1/map_rt static-output \
  --baseline STAGE3/map_rt --d2 D2/map_rt --d3 D3/map_rt
python3 solver/tests/rt/bezier_stage4a1_coupled.py coupled-output \
  --baseline STAGE3/map_solver
```

Set `PYTHONPATH` to the installed validation Python packages and
`MAP_DEPENDENCY_ROOT` to the matching dependency tree if they are installed
outside this worktree. The coupled test invokes `scripts/run` and
`scripts/validate` with the standard D1V1 release location.
