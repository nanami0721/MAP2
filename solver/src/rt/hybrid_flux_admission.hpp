#pragma once
#include <Kokkos_Core.hpp>

namespace map::rt::distributed {
inline constexpr char overlap_flux_admission[] = "local_tangent_flux_and_cell_heating_v1";
inline constexpr double weak_flux_fraction = 1e-3;
inline constexpr double weak_jump_fraction = 1e-4;
inline constexpr double weak_heating_floor_fraction = 1e-3;
inline constexpr double weak_heating_fraction = .01;

KOKKOS_INLINE_FUNCTION double relative_overlap_jump(double sc, double diffusion, double floor) {
  const double scale = Kokkos::fmax(Kokkos::abs(sc), Kokkos::abs(diffusion));
  return scale > floor ? Kokkos::abs(sc-diffusion) / scale : 0.;
}
}
