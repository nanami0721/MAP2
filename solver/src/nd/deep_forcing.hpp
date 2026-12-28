#pragma once

#include "nd/state.hpp"
#include <cmath>

namespace map::nd {

inline void initialize_deep_forcing(Mesh &m) {
  const auto &g = m.g;
  constexpr int z = Grid::vertical;
  const int nz = g.global[z];
  const double dz = g.dx[z], depth = dz * nz;
  const double width = m.c.deep_dcool;
  const double fstar = m.c.deep_mstar * m.c.deep_mstar * m.c.deep_mstar;
  const auto cells =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, g.solar_cells);
  const auto faces =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, g.solar_faces);
  const double top_pressure = faces(nz).pressure;
  double heating_norm = 0.;
  for (int k = 0; k < nz; ++k)
    heating_norm += (cells(k).pressure - top_pressure) * dz;
  const double cooling_norm = -std::expm1(-std::pow(depth / width, 2)) * dz;
  if (!(heating_norm > 0. && cooling_norm > 0.))
    throw std::runtime_error("invalid deep heating/cooling column normalization");

  const bool heat = m.c.deep_forcing == "heat" || m.c.deep_forcing == "both";
  const bool cool = m.c.deep_forcing == "cool" || m.c.deep_forcing == "both";
  if ((heat || cool) && !(fstar > 0.))
    throw std::runtime_error("deep forcing flux scale underflow");
  Kokkos::View<double *[2]> rates("deep_heating_cooling", nz);
  auto host = Kokkos::create_mirror_view(rates);
  for (int k = 0; k < nz; ++k) {
    const double below = (nz - k) * dz;
    const double above = (nz - k - 1) * dz;
    // Factor out the upper-face exponential to retain small Gaussian differences.
    const double gaussian_difference = -std::exp(-std::pow(above / width, 2)) *
        std::expm1(-((below + above) / width) * (dz / width));
    host(k, 0) = heat ? fstar * (cells(k).pressure - top_pressure) / heating_norm : 0.;
    host(k, 1) = cool ? -fstar * gaussian_difference / cooling_norm : 0.;
    if (!finite(host(k, 0)) || !finite(host(k, 1)) || host(k, 0) < 0. || host(k, 1) > 0.)
      throw std::runtime_error("invalid deep layer heat rates");
  }
  Kokkos::deep_copy(rates, host);
  m.g.deep_heat_rates = rates;
}

KOKKOS_INLINE_FUNCTION double deep_heat_rate(const Grid &g, const DevicePack &p,
                                             int block, const int *x) {
  constexpr int z = Grid::vertical;
  const int k = p.starts(block, z) + x[z];
  return g.deep_heat_rates(k, 0) + g.deep_heat_rates(k, 1);
}
} // namespace map::nd
