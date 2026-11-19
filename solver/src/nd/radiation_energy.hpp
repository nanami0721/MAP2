#pragma once
#include <Kokkos_Core.hpp>
#include <stdexcept>

namespace map::nd {
KOKKOS_INLINE_FUNCTION double coupled_energy_predictor(double initial, double dt,
                                                      double combined_rhs) {
  return initial + dt * combined_rhs;
}
// Butcher form of the same SSPRK2 method. Stage1 is still evaluated from the
// rounded predictor. Retaining RHS0 avoids propagating its state-addition
// roundoff into the final convex combination; this is not an energy fixup.
KOKKOS_INLINE_FUNCTION double coupled_energy_corrector(double initial, double dt,
                                                      double first_rhs,
                                                      double second_rhs) {
  return initial + (.5 * dt) * (first_rhs + second_rhs);
}

// Owned by run(), not by the physical state or the RT output/cache. One double
// per local RT node; non-center entries are allocated but never consumed.
struct CoupledEnergyWorkspace {
  Kokkos::View<double *> first_rhs;
  long long state_version = -1;
  int attempt = -1;
  bool ready = false;
  CoupledEnergyWorkspace() = default;
  explicit CoupledEnergyWorkspace(size_t nodes)
      : first_rhs("coupled_energy_first_RHS", nodes) {}
  size_t bytes() const { return first_rhs.size() * sizeof(double); }
  void invalidate() { ready = false; state_version = -1; attempt = -1; }
  void begin(long long version, int current_attempt, size_t nodes) {
    invalidate();
    if (version < 0 || current_attempt < 0 || nodes != first_rhs.extent(0))
      throw std::runtime_error("coupled energy workspace shape mismatch");
    state_version = version; attempt = current_attempt;
  }
  void require(long long version, int current_attempt, size_t nodes) const {
    if (!ready || version != state_version || current_attempt != attempt ||
        nodes != first_rhs.extent(0))
      throw std::runtime_error("stale coupled first-stage energy RHS");
  }
};
} // namespace map::nd
