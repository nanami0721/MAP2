#pragma once
#include <Kokkos_Core.hpp>
namespace map {
struct CgsUnitAdapter {
  double density = 1, length = 1, velocity = 1;
  KOKKOS_INLINE_FUNCTION double specific_energy() const {
    return velocity * velocity;
  }
  KOKKOS_INLINE_FUNCTION double pressure() const {
    return density * specific_energy();
  }
  KOKKOS_INLINE_FUNCTION double time() const { return length / velocity; }
  KOKKOS_INLINE_FUNCTION double acceleration() const {
    return specific_energy() / length;
  }
  KOKKOS_INLINE_FUNCTION double energy_flux() const {
    return pressure() * velocity;
  }
  KOKKOS_INLINE_FUNCTION double volumetric_heating() const {
    return pressure() / time();
  }
  KOKKOS_INLINE_FUNCTION double magnetic_field_gauss() const {
    return Kokkos::sqrt(4 * 3.14159265358979323846 * density) * velocity;
  }
};
} // namespace map
