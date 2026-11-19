#pragma once
#include <Kokkos_Core.hpp>

namespace map::nd {
// Same SSPRK2 convex combination, with one state addition for the combined
// fluid and radiation energy increment. No global or cellwise energy fixup.
KOKKOS_INLINE_FUNCTION double coupled_energy_update(double initial, double stage_value,
                                                   double dt, double fluid_rhs,
                                                   double radiation_rhs, int stage) {
  const double a = stage ? .5 : 0., b = stage ? .5 : 1.;
  return a * initial + b * (stage_value + dt * (fluid_rhs + radiation_rhs));
}
} // namespace map::nd
