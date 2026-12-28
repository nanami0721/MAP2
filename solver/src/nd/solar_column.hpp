#pragma once

#include "io/sha256.hpp"
#include "nd/state.hpp"
#include <sstream>

namespace map::nd {
template <class MemorySpace>
KOKKOS_INLINE_FUNCTION double solar_entropy(const GeneralEosIn<MemorySpace> &eos,
                                            double rho, double temperature) {
  const auto a = sample_free_energy(eos.potential, rho * eos.unit_density,
                                    temperature);
  return a.status == FreeEnergySample::ok ? -a.fy / temperature : NAN;
}

inline Kokkos::View<const SolarCell *, Kokkos::HostSpace>
initialize_solar_reference(Mesh &m, const HostGeneralEos &eos) {
  if (m.c.problem != "solar_column")
    return {};
  auto &g = m.g;
  const auto &c = m.c;
  constexpr int z = Grid::vertical;
  const int nz = g.global[z];
  const double dz = g.dx[z];
  g.gravity = Config::solar_gravity_cgs / eos.units().acceleration();
  g.uniform_lower_pressure = c.solar_uniform_lower_pressure;
  g.lower_pressure_target = c.solar_lower_mean_pressure_cgs / eos.units().pressure();
  g.relative_hydrostatic = c.solar_relative_reconstruction;
  g.upper_local_open = c.solar_upper == "local_open";
  g.lower_closed = c.solar_lower == "closed";
  g.upper_closed = c.solar_upper == "closed";
  g.hydrostatic_reference = c.solar_initial_profile == "hydrostatic";
  std::vector<std::pair<double, double>> table;
  if (!c.solar_temperature_table.empty()) {
    if (hash_file(c.solar_temperature_table) != c.solar_temperature_table_sha256)
      throw std::runtime_error("solar temperature table SHA256 mismatch");
    std::ifstream in(c.solar_temperature_table);
    for (std::string line; std::getline(in, line);) {
      line = trim(line.substr(0, line.find('#')));
      if (line.empty())
        continue;
      std::istringstream row(line);
      double h = 0, t = 0;
      std::string trailing;
      if (!(row >> h >> t) || (row >> trailing) || !finite(h) || !finite(t) ||
          t <= 0 || (!table.empty() && h <= table.back().first))
        throw std::runtime_error("invalid solar temperature table record");
      table.emplace_back(h, t);
    }
    const double lower = g.lo[z] * c.unit_length;
    const double upper = (g.lo[z] + nz * dz) * c.unit_length;
    if (table.size() < 2 || table.front().first > lower || table.back().first < upper)
      throw std::runtime_error("solar temperature table must cover all vertical faces");
  }
  auto temperature = [&](double i) {
    if (!g.hydrostatic_reference)
      return c.solar_bottom_temperature;
    if (table.empty())
      return c.solar_bottom_temperature +
             i / nz * (c.solar_top_temperature - c.solar_bottom_temperature);
    const double height = (g.lo[z] + i * dz) * c.unit_length;
    auto right = std::lower_bound(table.begin(), table.end(), height,
                                  [](const auto &point, double z) { return point.first < z; });
    if (right == table.begin() || right == table.end() || right->first == height)
      return right == table.end() ? table.back().second : right->second;
    auto left = right - 1;
    return left->second + (right->second - left->second) *
                              (height - left->first) / (right->first - left->first);
  };
  g.lower_temperature = temperature(0);
  g.upper_temperature = temperature(nz);
  const double midthickness_g = g.hydrostatic_reference ? .5 * dz * g.gravity : 0.;
  g.lower_entropy = c.solar_inflow_entropy == 0
      ? solar_entropy(eos, c.solar_bottom_density, g.lower_temperature)
      : c.solar_inflow_entropy;
  if (!finite(g.lower_entropy))
    throw std::runtime_error("solar_column invalid bottom entropy");
  Kokkos::View<SolarCell *> cells("solar_reference_cells", nz);
  Kokkos::View<SolarFace *> faces("solar_reference_faces", nz + 1);
  auto hc = Kokkos::create_mirror_view(cells);
  auto hf = Kokkos::create_mirror_view(faces);
  auto residual_state = [&](double temperature, double pressure,
                            double gravity_distance, double &rho) {
    const auto &axis = eos.potential.logrho;
    const double xmin = axis(0), xmax = axis(axis.extent(0) - 1);
    double left = 0, right = 0;
    bool found_left = false, bracketed = false;
    // The EOS admission mask can restrict each temperature slice. Search
    // admitted nodes for the pressure root and fail if it crosses a gap.
    for (int i = 0; i < int(axis.extent(0)); ++i) {
      const double x = axis(i);
      const double r = std::exp(x) / eos.unit_density;
      const auto a = eos.from_rho_T(r, temperature);
      if (a.status != GeneralStatus::ok) {
        found_left = false;
        continue;
      }
      const double residual = a.p - gravity_distance * r - pressure;
      if (residual == 0) {
        rho = r;
        return a;
      }
      if (residual < 0) {
        found_left = true;
        left = x;
      } else if (found_left) {
        bracketed = true;
        right = x;
        break;
      }
    }
    if (!bracketed)
      throw std::runtime_error("solar_column pressure root outside admitted EOS domain at T=" +
                               std::to_string(temperature) + " K, p=" +
                               std::to_string(pressure) + ", ln(rho) range=" +
                               std::to_string(xmin) + ".." + std::to_string(xmax));
    for (int i = 0; i < 60; ++i) {
      const double x = .5 * (left + right);
      const double r = std::exp(x) / eos.unit_density;
      const auto a = eos.from_rho_T(r, temperature);
      if (a.status != GeneralStatus::ok)
        throw std::runtime_error("solar_column pressure root crossed invalid EOS region");
      if (a.p - gravity_distance * r < pressure)
        left = x;
      else
        right = x;
    }
    rho = std::exp(.5 * (left + right)) / eos.unit_density;
    return eos.from_rho_T(rho, temperature);
  };
  const auto base = eos.from_rho_T(c.solar_bottom_density, g.lower_temperature);
  if (base.status != GeneralStatus::ok)
    throw std::runtime_error("solar_column bottom rho/T outside admitted EOS domain");
  double p = base.p;
  for (int i = 0; i <= nz; ++i) {
    double rho = 0;
    const auto face = residual_state(temperature(i), p, 0, rho);
    hf(i) = {rho, p, std::sqrt(face.cs2)};
    if (i == nz)
      break;
    const auto cell = residual_state(temperature(i + .5), p, midthickness_g, rho);
    const double thermal = rho * cell.e;
    // Match the pressure recovered from the stored conserved reference,
    // including the roundoff of the same EOS inverse used in reconstruction.
    const auto recovered = eos.from_rho_e(rho, thermal / rho);
    if (recovered.status != GeneralStatus::ok)
      throw std::runtime_error("solar_column reference EOS inverse failure at cell " +
                               std::to_string(i));
    hc(i) = {rho, recovered.p, thermal};
    p += 2 * midthickness_g * rho;
  }
  Kokkos::deep_copy(cells, hc);
  Kokkos::deep_copy(faces, hf);
  g.solar_cells = cells;
  g.solar_faces = faces;
  return hc;
}

KOKKOS_INLINE_FUNCTION double solar_gravity_work_density(const Grid &g,
    const DevicePack &p, int b, const int *x) {
  constexpr int z = Grid::vertical;
  int y[3] = {x[0], x[1], x[2]};
  ++y[z];
  // For a fixed linear potential this is the conservative gravitational
  // work associated with the same face mass flux used to update density.
  return .5 * g.gravity *
         (raw(p.f[z], b, RHO, x) + raw(p.f[z], b, RHO, y));
}

KOKKOS_INLINE_FUNCTION double entropy_inflow_density(double pressure,
                                                    double guess,
                                                    const Grid &g) {
  const auto &eos = g.eos;
  const auto &axis = eos.potential.logrho;
  const double lo = axis(0), hi = axis(axis.extent(0) - 1);
  double x = Kokkos::log(guess * eos.unit_density);
  for (int i = 0; i < 24; ++i) {
    const double rho = Kokkos::exp(x) / eos.unit_density;
    const auto a = eos.from_rho_p(rho, pressure);
    if (a.status != GeneralStatus::ok)
      return NAN;
    const double ds = solar_entropy(eos, rho, a.T) - g.lower_entropy;
    if (absd(ds) <= 1e-10 * maxd(1., absd(g.lower_entropy)))
      return rho;
    // T ds = de - p/rho² d rho, evaluated along p=constant.
    const double derivative = (rho * (a.e_rho - a.cv * a.p_rho / a.p_T) -
                               pressure / rho) *
                              eos.units().specific_energy() / a.T;
    if (!finite(derivative) || derivative >= 0)
      return NAN;
    x -= maxd(-.2, mind(.2, ds / derivative));
    if (x < lo || x > hi)
      return NAN;
  }
  return NAN;
}
} // namespace map::nd
