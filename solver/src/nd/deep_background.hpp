#pragma once

#include "nd/state.hpp"

namespace map::nd {

inline Kokkos::View<const SolarCell *, Kokkos::HostSpace>
initialize_deep_reference(Mesh &m) {
  auto &g = m.g;
  constexpr int z = Grid::vertical;
  constexpr double temperature_scale = Config::deep_temperature_scale;
  const int nz = g.global[z];
  const double dz = g.dx[z];
  Kokkos::View<SolarCell *> cells("deep_reference_cells", nz + 2 * G);
  Kokkos::View<SolarFace *> faces("deep_reference_faces", nz + 1);
  auto hc = Kokkos::create_mirror_view(cells);
  auto hf = Kokkos::create_mirror_view(faces);
  std::vector<double> theta(nz + 1);
  for (int f = 0; f <= nz; ++f) {
    const double t = 1. - (f * dz) / temperature_scale;
    theta[f] = t;
    const double rho = t * std::sqrt(t);
    hf(f) = {rho, rho * t, std::sqrt(g.gamma * t)};
  }
  const double gamma_minus_one = g.gamma - 1.;
  for (int i = 0; i < nz; ++i) {
    // Integrate -dp/dz for density and p for the thermal energy density.
    const double rho = (hf(i).pressure - hf(i + 1).pressure) / dz;
    const double pressure = temperature_scale / ((temperature_scale + 1.) * dz) *
        (theta[i] * hf(i).pressure - theta[i + 1] * hf(i + 1).pressure);
    const double thermal = pressure / gamma_minus_one;
    // Match recover() at zero velocity and field, including roundoff.
    hc(i) = {rho, gamma_minus_one * thermal, thermal};
  }
  for (int layer = 0; layer < G; ++layer) {
    // The reflecting wall copies thermodynamic perturbations from these
    // same donor cells. Only physical faces take the analytic face states.
    hc(g.solar_cell_index(-1 - layer)) = hc(layer);
    hc(g.solar_cell_index(nz + layer)) = hc(nz - 1 - layer);
  }
  Kokkos::deep_copy(cells, hc);
  Kokkos::deep_copy(faces, hf);
  g.solar_cells = cells;
  g.solar_faces = faces;
  return hc;
}

struct DeepPerturbation {
  enum class Mode { none, velocity, bubble };
  Mode mode = Mode::none;
  double mean = 0., scale = 0.;

  static double pattern(const Grid &g, int i, int j) {
    constexpr double two_pi = 6.28318530717958647692;
    const double x = two_pi * (i + .5) / g.global[0];
    const double y = two_pi * (j + .5) / g.global[1];
    return .42 * std::sin(x + .17) + .29 * std::sin(y + 1.11) +
           .18 * std::sin(x + y + 2.37) + .11 * std::sin(x - y + .53);
  }

  static double envelope(const Grid &g, int k) {
    constexpr double pi = 3.14159265358979323846;
    const double s = std::sin(pi * (k + .5) / g.global[2]);
    return s * s;
  }

  DeepPerturbation(const Grid &g, const Config &c) {
    if (!g.deep)
      return;
    if (c.deep_perturbation == "bubble") {
      mode = Mode::bubble;
      scale = c.deep_amplitude;
    }
    if (c.deep_perturbation != "velocity")
      return;
    mode = Mode::velocity;
    long double plane_sum = 0., plane_square_sum = 0., vertical_square_sum = 0.;
    const double plane_cells = double(g.global[0]) * g.global[1];
    for (int j = 0; j < g.global[1]; ++j)
      for (int i = 0; i < g.global[0]; ++i) {
        const long double v = pattern(g, i, j);
        plane_sum += v;
        plane_square_sum += v * v;
      }
    // The reference density is constant within each layer. Subtracting
    // this global plane mean removes the mass flux on every layer.
    mean = double(plane_sum / plane_cells);
    const double variance = double(plane_square_sum / plane_cells) - mean * mean;
    for (int k = 0; k < g.global[2]; ++k) {
      const long double w = envelope(g, k);
      vertical_square_sum += w * w;
    }
    const double rms = std::sqrt(variance * double(vertical_square_sum / g.global[2]));
    scale = c.deep_amplitude * c.deep_mstar / rms;
    if (!(rms > 0.) || !std::isfinite(scale) || scale == 0.)
      throw std::runtime_error("invalid deep_convection velocity normalization");
  }

  Q initial_cell(const Grid &g, SolarCell ref, const int *cell) const {
    Q u;
    u[RHO] = ref.rho;
    u[EN] = ref.thermal;
    if (mode == Mode::velocity) {
      const double w = scale * (pattern(g, cell[0], cell[1]) - mean) * envelope(g, cell[2]);
      u[MOM + Grid::vertical] = u[RHO] * w;
      const double recovered_w = u[MOM + Grid::vertical] / u[RHO];
      u[EN] += .5 * u[RHO] * (recovered_w * recovered_w);
    } else if (mode == Mode::bubble) {
      double radius2 = 0.;
      for (int a = 0; a < D; ++a) {
        const double x = (cell[a] + .5 - .5 * g.global[a]) * g.dx[a];
        radius2 += x * x;
      }
      constexpr double r = Config::deep_bubble_radius;
      const double shape = std::max(0., 1. - radius2 / (r * r));
      // At fixed pressure the ideal-gas internal energy density is fixed,
      // and delta(s/cp) = -log(rho/rho_ref).
      u[RHO] *= std::exp(-scale * shape * shape * shape);
    }
    if (!(u[RHO] > 1.e-12) || !std::isfinite(u[RHO]) || !std::isfinite(u[EN]))
      throw std::runtime_error("invalid deep_convection perturbed state");
    return u;
  }
};

} // namespace map::nd
