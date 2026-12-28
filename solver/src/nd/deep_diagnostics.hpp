#pragma once

#include "nd/deep_forcing.hpp"
#include "nd/deep_magnetic_diagnostics.hpp"
#include "nd/exchange.hpp"
#include "nd/io.hpp"
#include "nd/solar_column.hpp"
#include "rt/distributed.hpp"
#include <iomanip>
#include <numeric>

namespace map::nd {

struct DeepBudget {
  std::vector<double> mass_flux, energy_flux, heat, cool;
  double gravity_work = 0., gravity_force = 0.;

  explicit DeepBudget(int nz)
      : mass_flux(nz + 1), energy_flux(nz + 1), heat(nz), cool(nz) {}

  Json record() const {
    return {{"mass_flux_integral", mass_flux}, {"energy_flux_integral", energy_flux},
            {"heating_integral", heat}, {"cooling_integral", cool},
            {"gravity_work_integral", gravity_work}, {"gravity_force_integral", gravity_force}};
  }

  void restore(const Json &j) {
    const auto load = [&](std::vector<double> &v, const char *key, int sign) {
      auto values = j.at(key).get<std::vector<double>>();
      if (values.size() != v.size())
        throw std::runtime_error(std::string("invalid deep checkpoint shape: ") + key);
      for (double value : values)
        if (!finite(value) || value * sign < 0.)
          throw std::runtime_error(std::string("invalid deep checkpoint value: ") + key);
      v = std::move(values);
    };
    load(mass_flux, "mass_flux_integral", 0);
    load(energy_flux, "energy_flux_integral", 0);
    load(heat, "heating_integral", 1);
    load(cool, "cooling_integral", -1);
    gravity_work = j.at("gravity_work_integral");
    gravity_force = j.at("gravity_force_integral");
    if (!finite(gravity_work) || !finite(gravity_force))
      throw std::runtime_error("nonfinite deep checkpoint gravity budget");
  }

  DeepBudget since(const DeepBudget &before) const {
    DeepBudget delta = *this;
    for (size_t k = 0; k < mass_flux.size(); ++k) {
      delta.mass_flux[k] -= before.mass_flux[k];
      delta.energy_flux[k] -= before.energy_flux[k];
    }
    for (size_t k = 0; k < heat.size(); ++k) {
      delta.heat[k] -= before.heat[k];
      delta.cool[k] -= before.cool[k];
    }
    delta.gravity_work -= before.gravity_work;
    delta.gravity_force -= before.gravity_force;
    return delta;
  }
};

enum DeepMoment {
  deep_mass, deep_energy, deep_mass_flux, deep_vertical_kinetic, deep_kinetic,
  deep_vz2, deep_speed2, deep_mach2, deep_density_diff, deep_density_diff2,
  deep_entropy_diff, deep_entropy_diff2, deep_enthalpy_diff,
  deep_enthalpy_diff_flux, deep_kinetic_flux, deep_moment_count
};

struct DeepProfile {
  std::vector<double> mass, energy, potential;
  Json diagnostics;

  explicit DeepProfile(int nz) : mass(nz), energy(nz), potential(nz) {}
};

class DeepDiagnostics {
  using Column = Kokkos::View<double *[2]>;
  using Moments = Kokkos::View<double *[deep_moment_count], Kokkos::LayoutRight>;
  Mesh &m;
  int nz;
  double dz, area;
  fs::path dir;
  static constexpr int hydro_trial_columns = 4;
  Column::HostMirror rates;
  Kokkos::View<double *> trial;
  Kokkos::View<double *>::HostMirror trial_host;
  Moments moments;
  Moments::HostMirror moments_host;
  DeepBudget accepted, starting_budget;
  DeepProfile starting_profile;
  std::ofstream history;
  std::unique_ptr<DeepMagneticDiagnostics> magnetic;

  template <class F> void output(F write) {
    std::string error;
    if (m.rank == 0) try {
      write();
    } catch (const std::exception &e) { error = e.what(); }
    rt::distributed::coordinated(MPI_COMM_WORLD, error);
  }

public:
  DeepDiagnostics(Mesh &mesh, const Clock &r, const fs::path &directory)
      : m(mesh), nz(m.g.global[Grid::vertical]), dz(m.g.dx[Grid::vertical]),
        area(m.g.volume() / dz * (D >= 2 ? m.g.global[0] : 1) *
             (D == 3 ? m.g.global[1] : 1)), dir(directory),
        rates("deep_source_rates_host", nz), trial("deep_trial_fluxes", (hydro_trial_columns +
          (r.deep_seed.is_null() ? 0 : static_cast<int>(deep_mag_integral_count))) * (nz + 1)),
        trial_host("deep_trial_fluxes_host", trial.extent(0)), moments("deep_moments", nz),
        moments_host("deep_moments_host", nz), accepted(nz), starting_budget(nz),
        starting_profile(nz) {
    Kokkos::deep_copy(rates, m.g.deep_heat_rates);
    if (!r.deep_budget.is_null())
      accepted.restore(r.deep_budget);
    starting_budget = accepted;
    if (!r.deep_seed.is_null())
      magnetic = std::make_unique<DeepMagneticDiagnostics>(
          m, r, dir, hydro_trial_columns * (nz + 1));
    else if (!r.deep_magnetic_budget.is_null())
      throw std::runtime_error("deep magnetic budget without an applied seed");
    output([&] {
      auto path = dir / "deep_forcing.csv";
      std::ofstream forcing(path);
      forcing << "layer,z_lower,z_upper,Q_heat,Q_cool_signed,F_target_lower,F_target_upper\n"
              << std::setprecision(17);
      double target = 0.;
      for (int k = 0; k < nz; ++k) {
        const double next = target + dz * (rates(k, 0) + rates(k, 1));
        forcing << k << ',' << k * dz << ',' << (k + 1) * dz << ',' << rates(k, 0)
                << ',' << rates(k, 1) << ',' << target << ',' << next << '\n';
        target = next;
      }
      forcing.close();
      history.open(dir / "deep_history.jsonl");
      if (!forcing || !history)
        throw std::runtime_error("cannot open deep forcing or history diagnostics");
    });
  }

  Json clock_record() const { return accepted.record(); }

  Json magnetic_clock_record() const {
    return magnetic ? magnetic->clock_record() : Json(nullptr);
  }

  void begin_attempt() { Kokkos::deep_copy(trial, 0.); }

  // Count the lower face of every layer and the upper face of the global
  // last layer. Fluxes have already been reconciled on shared block faces.
  void measure_stage(int state, double weight) {
    if (magnetic)
      magnetic->measure_stage(state, weight, trial);
    const auto g = m.g;
    const auto row = trial;
    constexpr int z = Grid::vertical;
    const int nfaces = nz + 1;
    const double volume = g.volume(), face_area = volume / dz;
    // Deep convection is a three-dimensional problem.
    if constexpr (D == 3) for (const auto &pack : m.packs) {
      const auto p = pack.d;
      const int slots = g.n[2] + 1;
      Kokkos::parallel_for("deep_stage_vertical_flux", p.count * slots * g.n[1],
        KOKKOS_LAMBDA(int t) {
          const int j = t % g.n[1], k = (t / g.n[1]) % slots;
          const int b = t / (g.n[1] * slots);
          const int global_k = p.starts(b, z) + k;
          if (k == g.n[2] && global_k != nfaces - 1)
            return;
          const double phi = -g.gravity * global_k * g.dx[z];
          double mass = 0., energy = 0., work = 0., force = 0.;
          for (int i = 0; i < g.n[0]; ++i) {
            int x[3] = {i, j, k};
            const double mass_flux = raw(p.f[z], b, RHO, x);
            mass += mass_flux;
            energy += raw(p.f[z], b, EN, x) + phi * mass_flux;
            if (k < g.n[2]) {
              work += solar_gravity_work_density(g, p, b, x);
              force += g.gravity * at(p.u[state], b, RHO, x);
            }
          }
          Kokkos::atomic_add(&row(global_k), weight * face_area * mass);
          Kokkos::atomic_add(&row(nfaces + global_k), weight * face_area * energy);
          if (k < g.n[2]) {
            Kokkos::atomic_add(&row(2 * nfaces + global_k), weight * volume * work);
            Kokkos::atomic_add(&row(3 * nfaces + global_k), weight * volume * force);
          }
        });
    }
  }

  void accept_attempt(double dt) {
    if (magnetic)
      magnetic->measure_change(trial);
    Kokkos::deep_copy(trial_host, trial);
    MPI_Allreduce(MPI_IN_PLACE, trial_host.data(), trial_host.extent(0),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for (size_t i = 0; i < trial_host.extent(0); ++i)
      if (!finite(trial_host(i)))
        throw std::runtime_error("nonfinite deep stage budget; accepted state unchanged");
    if (magnetic)
      magnetic->accept_attempt(trial_host);
    const int nfaces = nz + 1;
    for (int k = 0; k < nfaces; ++k) {
      accepted.mass_flux[k] += trial_host(k);
      accepted.energy_flux[k] += trial_host(nfaces + k);
    }
    for (int k = 0; k < nz; ++k) {
      // The fixed Eulerian source has the same rate at each SSPRK2 stage.
      accepted.heat[k] += dt * area * dz * rates(k, 0);
      accepted.cool[k] += dt * area * dz * rates(k, 1);
      accepted.gravity_work += trial_host(2 * nfaces + k);
      accepted.gravity_force += trial_host(3 * nfaces + k);
    }
  }

  DeepProfile measure_profile() {
    Kokkos::deep_copy(moments, 0.);
    const auto g = m.g;
    const auto row = moments;
    constexpr int z = Grid::vertical;
    if constexpr (D == 3) for (const auto &pack : m.packs) {
      const auto p = pack.d;
      Kokkos::parallel_for("deep_layer_moments", p.count * g.n[2] * g.n[1],
        KOKKOS_LAMBDA(int t) {
          const int j = t % g.n[1], k = (t / g.n[1]) % g.n[2];
          const int b = t / (g.n[1] * g.n[2]), global_k = p.starts(b, z) + k;
          const auto ref = g.solar_cells(global_k);
          double sum[deep_moment_count]{};
          for (int i = 0; i < g.n[0]; ++i) {
            int x[3] = {i, j, k};
            const auto q = recover(p, 0, b, x, g);
            const double rho = q[RHO], vz = q[MOM + z], pressure = q[EN];
            double speed2 = 0.;
            for (int a = 0; a < D; ++a)
              speed2 += q[MOM + a] * q[MOM + a];
            const double kinetic = .5 * rho * speed2;
            const double dr = rho - ref.rho;
            const double ds = Kokkos::log(pressure / ref.pressure) / g.gamma -
                              Kokkos::log(rho / ref.rho);
            const double dh = g.gamma / (g.gamma - 1.) *
                (pressure - rho * (ref.pressure / ref.rho)) / rho;
            sum[deep_mass] += rho;
            sum[deep_energy] += at(p.u[0], b, EN, x);
            sum[deep_mass_flux] += rho * vz;
            sum[deep_vertical_kinetic] += .5 * rho * vz * vz;
            sum[deep_kinetic] += kinetic;
            sum[deep_vz2] += vz * vz;
            sum[deep_speed2] += speed2;
            sum[deep_mach2] += rho * speed2 / (g.gamma * pressure);
            sum[deep_density_diff] += dr;
            sum[deep_density_diff2] += dr * dr;
            sum[deep_entropy_diff] += ds;
            sum[deep_entropy_diff2] += ds * ds;
            sum[deep_enthalpy_diff] += rho * dh;
            sum[deep_enthalpy_diff_flux] += rho * vz * dh;
            sum[deep_kinetic_flux] += kinetic * vz;
          }
          for (int q = 0; q < deep_moment_count; ++q)
            Kokkos::atomic_add(&row(global_k, q), sum[q]);
        });
    }
    Kokkos::deep_copy(moments_host, moments);
    MPI_Allreduce(MPI_IN_PLACE, moments_host.data(), moments_host.size(),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double inv_samples = m.g.volume() / dz / area;
    const auto ref =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, m.g.solar_cells);
    DeepProfile profile(nz);
    auto rows = Json::array();
    for (int k = 0; k < nz; ++k) {
      const auto mean = [&](int term) { return moments_host(k, term) * inv_samples; };
      const double phi = -g.gravity * (k + .5) * dz;
      const double rho = mean(deep_mass), mass_flux = mean(deep_mass_flux);
      const double d_rho = mean(deep_density_diff), d_entropy = mean(deep_entropy_diff);
      const double h_ref = g.gamma / (g.gamma - 1.) * ref(k).pressure / ref(k).rho;
      const double h_flux = mean(deep_enthalpy_diff_flux) + h_ref * mass_flux;
      const double convective_flux = mean(deep_enthalpy_diff_flux) -
          mass_flux * mean(deep_enthalpy_diff) / rho;
      profile.mass[k] = moments_host(k, deep_mass) * g.volume();
      profile.potential[k] = phi * profile.mass[k];
      profile.energy[k] = moments_host(k, deep_energy) * g.volume() + profile.potential[k];
      rows.push_back({{"z", (k + .5) * dz}, {"rho_mean", rho},
        {"rho_fluctuation_rms", std::sqrt(std::max(0., mean(deep_density_diff2) - d_rho * d_rho))},
        {"delta_entropy_over_cp_mean", d_entropy},
        {"entropy_over_cp_fluctuation_rms",
          std::sqrt(std::max(0., mean(deep_entropy_diff2) - d_entropy * d_entropy))},
        {"vertical_speed_rms", std::sqrt(mean(deep_vz2))},
        {"speed_rms", std::sqrt(mean(deep_speed2))}, {"mach_rms", std::sqrt(mean(deep_mach2))},
        {"kinetic_energy_density", mean(deep_kinetic)},
        {"vertical_fluctuation_kinetic_energy_density",
          std::max(0., mean(deep_vertical_kinetic) - .5 * mass_flux * mass_flux / rho)},
        {"advected_enthalpy_flux", h_flux}, {"fluctuation_enthalpy_flux", convective_flux},
        {"advected_kinetic_flux", mean(deep_kinetic_flux)},
        {"advected_potential_flux", phi * mass_flux}});
    }
    profile.diagnostics = std::move(rows);
    return profile;
  }

  void record(const Clock &r, bool first) {
    if (magnetic) {
      const bool event = r.next > 0 && near(r.time, m.c.outputs[r.next - 1]);
      const bool endpoint = r.step == m.c.steps || near(r.time, m.c.end);
      magnetic->record(r, first, first || event || endpoint);
    }
    auto profile = measure_profile();
    output([&] {
      history << Json({{"step", r.step}, {"time", r.time}, {"dt", r.dt},
                       {"rejected", r.rejected}, {"mass", profile.mass},
                       {"energy_plus_potential", profile.energy},
                       {"potential", profile.potential}, {"cumulative", accepted.record()},
                       {"profile", profile.diagnostics}}).dump() << '\n';
      history.flush();
      if (!history)
        throw std::runtime_error("deep diagnostics history write failed");
    });
    if (first)
      starting_profile = std::move(profile);
  }

  void finish(std::vector<double> &residual, const Clock &r) {
    if (magnetic)
      magnetic->finish(dir);
    const auto profile = measure_profile();
    const auto delta = accepted.since(starting_budget);
    std::vector<double> mass_error(nz), energy_error(nz);
    double total_energy_change = 0., potential_change = 0.;
    for (int k = 0; k < nz; ++k) {
      const double energy_change = profile.energy[k] - starting_profile.energy[k];
      total_energy_change += energy_change;
      potential_change += profile.potential[k] - starting_profile.potential[k];
      mass_error[k] = profile.mass[k] - starting_profile.mass[k] +
                      delta.mass_flux[k + 1] - delta.mass_flux[k];
      energy_error[k] = energy_change + delta.energy_flux[k + 1] - delta.energy_flux[k] -
                        delta.heat[k] - delta.cool[k];
    }
    const double mass_error_total = std::accumulate(mass_error.begin(), mass_error.end(), 0.);
    const double energy_error_total = std::accumulate(energy_error.begin(), energy_error.end(), 0.);
    const double potential_boundary = -m.g.gravity * nz * dz * delta.mass_flux.back();
    residual[EN] = energy_error_total - potential_change - potential_boundary - delta.gravity_work;
    residual[MOM + Grid::vertical] -= delta.gravity_force;
    output([&] {
      write_json(dir / "deep_budget.json",
        {{"area", area}, {"dz", dz}, {"Fstar", std::pow(m.c.deep_mstar, 3)},
         {"time", r.time}, {"accepted_steps", r.step}, {"rejected_attempts", r.rejected},
         {"segment", delta.record()}, {"cumulative", accepted.record()},
         {"energy_plus_potential_change", total_energy_change},
         {"potential_change", potential_change}, {"mass_error", mass_error_total},
         {"energy_error", energy_error_total}, {"mass_error_by_layer", mass_error},
         {"energy_error_by_layer", energy_error}});
    });
  }
};

} // namespace map::nd
