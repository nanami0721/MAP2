# Stage 4A.2 and 4A.3 upstream interpolation and periodic closure

Static JSON selects `upstream_scheme=linear|limited_quadratic` independently of
`formal_scheme=linear|bezier2`. The fluid input adds
`radiation_upstream_scheme=limited_quadratic`. The original defaults remain
linear. Either high-order feedback option requires a positive fixed radiation
step cap, with the fractional heating/cooling bound and existing acceptance
and rollback rules.

For an intersected upstream coordinate plane, each fractional transverse
coordinate uses the two original bracketing nodes. The third point extends
the bracket in the upstream direction so it remains causally ready.
Quadratic interpolation on this nonuniform three-point stencil applies only
when both secants have the same strict sign and the interpolated value remains
strictly between the bracketing values. Otherwise use the original linear
bracket. To make transitions continuous, let $r$ be the positive ratio of
the outer to inner secant slopes, $x$ the linear interpolation fraction, and
$x_q$ its effective quadratic value. Apply the correction $x_q-x$ multiplied
by the frozen factor
$\min[1,4\min(r,1/r),2\min(x_q/x,(1-x_q)/(1-x))]$ on the valid branch.
This yields the unmodified quadratic in the smooth interior of the allowed
ranges, tends continuously to the linear rule near inactive branches, and
retains strictly positive coefficient support. An exact node uses that node only. Apply the operation in increasing
coordinate-axis order in 3D. At a tangent shared-face interpolation coordinate
with no projected direction, choose the lower-index outer support. Record
attempts, applications and separate missing-support, extremum and bound
fallbacks per ray for the final geometry-unique physical sweep. Discrete
transparency, formal positivity and unique face ownership are unchanged.

The limited quadratic sample is representable as a pair of strictly positive
bracket weights. Its outer support affects the weight update but carries no
weight in the frozen solve. Periodic closure alternates updating weights using
a physical sweep of the full limited operator and solving the resulting
linear seam equations with frozen weights. Refresh all weights simultaneously
from the complete frozen solution after exchanging its halo and seam donors.
If two consecutive source-scaled residuals each decline by less than 20%
while above tolerance, halve the update fraction from 1 to 1/2, and then to
1/4 if stagnation persists. Separate halvings by at least four outer steps.
This affects only the convergence procedure, and terminal residuals always
use the full current limiter. The internal opt-in targets are one tenth of
the configured tolerance for the full residual, and one hundredth for the
inner frozen solve, to leave margin for near-canceling flux moments. Validate returned seam and center states with a separate full causal sweep and
scratch weights. The latter cannot change the next frozen iterate. The direct residual uses an intensity scale,
and its cancellation-free reconstruction with the just-updated weights
checks the original intensity and affine source scales in thin rings.
Preserve nonlinear residuals, solver work counts, and diagnostics on bounded
failure, and let the existing fluid driver handle rollback. The periodic
linear operator and its original floating point reduction sequence remain
the default.

## New gates proposed before formal execution

- On the independently supplied vacuum oblique Gaussian beam at each of
  64 and 128 cells along the long ray, the upgraded scheme must reduce the
  positive excess RMS width relative to the exact beam by at least 20% for
  each ray. Require an exit-profile relative L1 error at most 95% of the
  linear-interpolation error. Bound centroid error by two transverse cell
  widths, and report peak retention. Exercise axial and near-tangent
  directions separately, require no distribution to exceed its incident
  range by (10^{-12}) of its peak, and require axial transport equality to
  within (10^{-13}) of incident peak. Test an illumination step for negative
  intensity and overshoot using the same (10^{-12}) peak scaling.
- Compare the two upstream schemes at fixed formal solution in an irradiated
  2D constant source / constant opacity slab, using the analytic geometric
  intensity for both rays and its independently differenced face fluxes.
  Use resolutions 16, 32 and 64 along the ray. Require the normalized global
  heating/physical-boundary imbalance to decline on refinement and be below
  1% on the finest grid. Require N64 center intensity, shared-face intensity
  and mixed heating L1 errors to improve over the corresponding linear
  interpolation at the same resolution. Normalize field L1 errors by each
  analytic field's maximum absolute value.
- Exercise every transverse axis, both orientations, missing support, local
  extrema, bound rejection, cross-block/MPI donors and empty ranks. Compare
  assembled fields using a relative maximum difference of (10^{-9}) per
  nonzero field scale. Require exact parity for implicit and explicit linear
  options and compare to the frozen 4A.1 build. Check both static formats,
  separate and combined options, manifest validation, and old checkpoints.
- Small 2D positive-opacity periodic problems at moderate and thin optical
  depths use an independent whole-domain fixed-point iteration or direct
  matrix solve per limiter update. Require no greater than (2\times10^{-8})
  maximum intensity difference normalized by the reference maximum, and true
  residuals at most (10^{-10}) on both solver scales. Verify the physical
  seam/field identity independently. Confirm rejection of a disconnected
  vacuum class and exhaustion of an explicitly tiny outer budget. Static
  failures must publish no success record. Controlled fluid failures must
  preserve the accepted state or reach the normal coordinated terminal failure.
- The coupled and 128² trajectory campaigns retain the Stage 3 admissibility,
  energy audit and restart gates, including (10^{-12}) normalized magnetic
  divergence and (10^{-9}) MPI-layout comparison. Report center and face
  heating, amplitudes, phase, per-step wall/core time, MPI wait and solver work
  separately. The full wave and idle CPU timing comparison runs on AMAX.

## Vanishing forward extinction

When the downstream geometric support exists and its forward optical depth
is exactly zero, use the one-sided limit of the bounded optical-depth
control with fixed source samples. For strict same-sign source secants this
limit is the upstream endpoint. For a local extremum or equal source on
either secant it is the current endpoint. This removes the jump to a linear
source for fixed samples as the forward extinction vanishes. An outgoing
endpoint that lacks geometric support still uses the linear segment.
The joint limit in which the forward optical depth and the forward source
difference both vanish can depend on their ratio. This qualification does
not supply an automatic response bound through that limit.

## Reproduction

Run the CPU D2V3 and D3V3 release executables with the shared validation
Python packages. The optional D3 binary exercises fixed axis ordering in
three dimensions and the optional D2 baseline verifies exact linear parity.

```sh
python3 solver/tests/rt/upstream_stage4a23.py D2/map_rt output   --d3 D3/map_rt --baseline STAGE4A1/map_rt
```
