#pragma once

#include "nd/io.hpp"
#include <Kokkos_Array.hpp>

namespace map::nd {
using SolarBudget = Kokkos::Array<double, 16>;
enum SolarBudgetTerm {
  solar_mass_lower, solar_mass_upper, solar_energy_lower, solar_energy_upper,
  solar_kinetic_lower, solar_kinetic_upper, solar_enthalpy_lower, solar_enthalpy_upper,
  solar_potential_lower,
  solar_potential_upper, solar_gravity_work, solar_gravity_force,
  solar_radiation_lower, solar_radiation_upper, solar_radiation_heating, solar_entropy_error_integral
};
inline constexpr const char *solar_budget_names[] = {
  "mass_lower", "mass_upper", "gas_energy_lower", "gas_energy_upper",
  "advected_kinetic_lower", "advected_kinetic_upper", "advected_enthalpy_lower",
  "advected_enthalpy_upper", "potential_lower",
  "potential_upper", "gravity_work", "gravity_force",
  "radiation_lower", "radiation_upper", "radiation_heating", "lower_inflow_entropy_error_area"
};
KOKKOS_INLINE_FUNCTION double solar_potential(double distance, const Grid &g) {
  return -g.gravity * distance;
}

struct SolarStageReduction {
  using value_type = SolarBudget;
  DevicePack p;
  Grid g;
  int state;

  KOKKOS_INLINE_FUNCTION void init(SolarBudget &result) const { result = {}; }
  KOKKOS_INLINE_FUNCTION void join(SolarBudget &a, const SolarBudget &b) const {
    for (size_t term = 0; term < a.size(); ++term)
      a[term] += b[term];
  }
  KOKKOS_INLINE_FUNCTION void operator()(int t, SolarBudget &out) const {
    constexpr int z = Grid::vertical;
    const int b = t / g.cells();
    int x[3];
    coord(t % g.cells(), g.n, x);
    const int i = p.starts(b, z) + x[z];
    const double volume = g.volume();
    out[solar_gravity_work] += volume * solar_gravity_work_density(g, p, b, x);
    out[solar_gravity_force] += volume * g.gravity * at(p.u[state], b, RHO, x);

    if (i != 0 && i != g.global[z] - 1)
      return;
    const int upper = i > 0;
    int face[3] = {x[0], x[1], x[2]};
    int slot[3] = {x[0], x[1], x[2]};
    face[z] += upper;
    slot[z] = upper;
    const double area = (upper ? 1 : -1) * volume / g.dx[z];
    const double mass_flux = area * raw(p.f[z], b, RHO, face);
    out[solar_mass_lower + upper] += mass_flux;
    out[solar_energy_lower + upper] += area * raw(p.f[z], b, EN, face);
    out[solar_kinetic_lower + upper] += area * raw(p.solar_boundary, b, 1, slot);
    out[solar_enthalpy_lower + upper] += area * raw(p.solar_boundary, b, 0, slot);
    out[solar_potential_lower + upper] +=
        mass_flux * solar_potential(upper * g.global[z] * g.dx[z], g);
    if (!upper)
      out[solar_entropy_error_integral] += absd(area) * raw(p.solar_boundary, b, 2, slot);
  }
};

inline SolarBudget solar_stage_budget(Mesh &m, int state) {
  SolarBudget result{};
  for (const auto &pack : m.packs) {
    SolarBudget local{};
    const SolarStageReduction reduction{pack.d, m.g, state};
    Kokkos::parallel_reduce("solar_stage_fluid_budget", pack.d.count * m.g.cells(),
                            reduction, local);
    reduction.join(result, local);
  }
  MPI_Allreduce(MPI_IN_PLACE, result.data(), result.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return result;
}

inline Json solar_budget_record(const SolarBudget &budget) {
  Json out = Json::object();
  for (size_t i = 0; i < budget.size(); ++i)
    out[solar_budget_names[i]] = budget[i];
  out["numerical_energy_flux_residual_lower"] =
      budget[solar_energy_lower] - budget[solar_kinetic_lower] - budget[solar_enthalpy_lower];
  out["numerical_energy_flux_residual_upper"] =
      budget[solar_energy_upper] - budget[solar_kinetic_upper] - budget[solar_enthalpy_upper];
  return out;
}

inline std::array<double, 2> solar_state_measure(Mesh &m) {
  const auto g = m.g;
  constexpr int z = Grid::vertical;
  std::array<double, 2> result{};
  for (const auto &pack : m.packs) {
    const auto p = pack.d;
    double potential = 0, max_velocity = 0;
    Kokkos::parallel_reduce("solar_potential_integral", p.count * g.cells(),
      KOKKOS_LAMBDA(int t, double &sum) {
        const int b = t / g.cells();
        int x[3];
        coord(t % g.cells(), g.n, x);
        const double z_center = (p.starts(b, z) + x[z] + .5) * g.dx[z];
        sum += g.volume() * at(p.u[0], b, RHO, x) * solar_potential(z_center, g);
      }, potential);
    Kokkos::parallel_reduce("solar_max_vertical_velocity", p.count * g.cells(),
      KOKKOS_LAMBDA(int t, double &v) {
        const int b = t / g.cells();
        int x[3];
        coord(t % g.cells(), g.n, x);
        const double velocity = absd(at(p.u[0], b, MOM + z, x) / at(p.u[0], b, RHO, x));
        if (velocity > v)
          v = velocity;
      }, Kokkos::Max<double>(max_velocity));
    result[0] += potential;
    if (p.count)
      result[1] = std::max(result[1], max_velocity);
  }
  MPI_Allreduce(MPI_IN_PLACE, &result[0], 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &result[1], 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return result;
}

inline void write_solar_profile(Mesh &m, const fs::path &directory, long long step) {
  if constexpr (D != 1)
    return;
  const auto &g = m.g;
  const auto eos = m.host_eos();
  const auto units = eos.units();
  constexpr int count = 6;
  std::vector<double> profile(g.global[0] * count, 0.);
  for (size_t k = 0; k < m.packs.size(); ++k) {
    const auto &p = m.packs[k];
    const auto u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.d.u[0]);
    Array::HostMirror rt, normal_field;
    if (g.magnetic)
      normal_field = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.d.b[0][0]);
    if (m.c.radiation)
      rt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, m.radiation_diagnostics[k]);
    for (const auto &b : p.blocks)
      for (int i = 0; i < g.n[0]; ++i) {
        const double rho = u(b.slot, RHO, 0, 0, i + G);
        const double v = u(b.slot, MOM, 0, 0, i + G) / rho;
        double speed2 = 0.;
        for (int a = 0; a < V; ++a) {
          const double component = u(b.slot, MOM + a, 0, 0, i + G) / rho;
          speed2 += component * component;
        }
        double field2 = 0.;
        if (g.magnetic) {
          const double normal = .5 * (normal_field(b.slot, 0, 0, 0, i + G) +
                                      normal_field(b.slot, 0, 0, 0, i + G + 1));
          field2 = normal * normal;
          for (int a = 1; a < V; ++a) {
            const double field = u(b.slot, CB + a - D, 0, 0, i + G);
            field2 += field * field;
          }
        }
        const auto th = eos.from_rho_e(rho, u(b.slot, EN, 0, 0, i + G) / rho -
                                            .5 * (speed2 + field2 / rho));
        auto *row = profile.data() + count * (b.start[0] + i);
        row[0] = rho * units.density;
        row[1] = th.p * units.pressure();
        row[2] = v * units.velocity;
        row[3] = th.T;
        if (m.c.radiation) {
          row[4] = rt(b.slot, 1, 0, 0, i);
          row[5] = rt(b.slot, 6, 0, 0, i);
        }
      }
  }
  MPI_Allreduce(MPI_IN_PLACE, profile.data(), profile.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  std::string error;
  if (m.rank == 0) try {
    double tau = 0.;
    std::vector<Json> rows(g.global[0]);
    for (int i = g.global[0] - 1; i >= 0; --i) {
      const auto *v = profile.data() + count * i;
      const auto z = (g.lo[0] + (i + .5) * g.dx[0]) * units.length;
      const double dtau = v[4] * g.dx[0] * units.length;
      rows[i] = {z, v[0], v[1], v[2], v[3], v[4], tau + .5 * dtau, v[5]};
      tau += dtau;
    }
    write_json(directory / ("solar_column_step_" + std::to_string(step) + ".json"),
      {{"accepted_step", step}, {"radiation_on", m.c.radiation},
       {"opacity_mean", m.c.radiation ? m.c.opacity_mean : "off"},
       {"grey_tau_bottom", tau},
       {"columns", {"height_cm", "rho_cgs", "pressure_cgs", "vertical_velocity_cm_s",
                    "temperature_K", "grey_chi_cm_inverse", "grey_tau_from_top",
                    "volumetric_gas_heating_cgs"}},
       {"data", rows}});
  } catch (const std::exception &e) { error = e.what(); }
  int failed = !error.empty();
  MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (failed)
    throw std::runtime_error(error.empty() ? "solar profile output failed" : error);
}
} // namespace map::nd
