#pragma once

#include "nd/exchange.hpp"
#include "nd/io.hpp"
#include "rt/distributed.hpp"
#include <numeric>

namespace map::nd {

enum DeepMagneticIntegral {
  deep_mag_delta, deep_mag_ct_rate, deep_mag_lorentz, deep_mag_ideal_flux,
  deep_mag_ct_flux, deep_mag_integral_count
};
enum DeepMagneticMoment {
  deep_mag_bx, deep_mag_by, deep_mag_bz, deep_mag_energy,
  deep_mag_rho, deep_mag_mx, deep_mag_my, deep_mag_mz, deep_mag_kinetic,
  deep_mag_signed_x, deep_mag_unsigned_x, deep_mag_signed_y, deep_mag_unsigned_y,
  deep_mag_signed_z, deep_mag_unsigned_z, deep_mag_moment_count
};

KOKKOS_INLINE_FUNCTION double deep_magnetic_cell(const DevicePack &p, int s,
                                                int b, int d, const int *x) {
  int y[3] = {x[0], x[1], x[2]};
  ++y[d];
  return .5 * (at(p.b[s][d], b, 0, x) + at(p.b[s][d], b, 0, y));
}

// CT evolves each normal face. Averaging the two contributing edge values
// along d gives the EMF entering the same curl for B_cell[d].
KOKKOS_INLINE_FUNCTION double deep_magnetic_emf(const DevicePack &p, int b,
                                               int d, int e, const int *x) {
  int y[3] = {x[0], x[1], x[2]};
  ++y[d];
  return .5 * (raw(p.e[e], b, 0, x) + raw(p.e[e], b, 0, y));
}

class DeepMagneticDiagnostics {
  using Moments = Kokkos::View<double *[deep_mag_moment_count], Kokkos::LayoutRight>;
  using Integral = std::array<std::vector<double>, deep_mag_integral_count>;
  static constexpr const char *integral_names[deep_mag_integral_count] = {
      "energy_change", "ct_rk_energy_change", "lorentz_work_integral",
      "ideal_poynting_integral", "ct_poynting_integral"};
  static constexpr int z = 2;

  Mesh &m;
  int nz, nfaces, offset;
  double volume, dz, area;
  Moments moments;
  Moments::HostMirror host;
  Integral accepted, starting;
  std::vector<double> initial_energy;
  Json endpoint;
  std::ofstream history;

  template <class F> void output(F write) {
    std::string error;
    if (m.rank == 0) try {
      write();
    } catch (const std::exception &e) { error = e.what(); }
    rt::distributed::coordinated(MPI_COMM_WORLD, error);
  }

  static double total(const std::vector<double> &values) {
    return std::accumulate(values.begin(), values.end(), 0.);
  }

  static Json serialize(const Integral &terms) {
    Json out = Json::object();
    for (int term = 0; term < deep_mag_integral_count; ++term)
      out[integral_names[term]] = terms[term];
    return out;
  }

  static Json balance(const Integral &terms, bool layers) {
    const auto &actual = terms[deep_mag_delta];
    const auto &rk = terms[deep_mag_ct_rate];
    const auto &work = terms[deep_mag_lorentz];
    const auto &ideal = terms[deep_mag_ideal_flux], &ct = terms[deep_mag_ct_flux];
    std::vector<double> rk_residual(actual.size()), ideal_residual(actual.size()),
        ct_transfer(actual.size()), transfer_difference(actual.size()),
        transport_difference(actual.size());
    for (size_t k = 0; k < actual.size(); ++k) {
      rk_residual[k] = actual[k] - rk[k];
      const double ideal_out = ideal[k + 1] - ideal[k], ct_out = ct[k + 1] - ct[k];
      ideal_residual[k] = actual[k] + ideal_out + work[k];
      ct_transfer[k] = rk[k] + ct_out;
      transfer_difference[k] = ct_transfer[k] + work[k];
      transport_difference[k] = ideal_out - ct_out;
    }
    Json out = {{"energy_change", total(actual)}, {"ct_rk_energy_change", total(rk)},
        {"lorentz_work_integral", total(work)},
        {"ideal_poynting_at_walls", {ideal.front(), ideal.back()}},
        {"ct_poynting_at_walls", {ct.front(), ct.back()}},
        {"rk_residual", total(rk_residual)}, {"ideal_residual", total(ideal_residual)},
        {"ct_to_magnetic_integral", total(ct_transfer)},
        {"transfer_difference", total(transfer_difference)},
        {"transport_difference", total(transport_difference)}};
    if (layers) {
      out["layers"] = serialize(terms);
      out["layers"]["rk_residual"] = rk_residual;
      out["layers"]["ideal_residual"] = ideal_residual;
      out["layers"]["ct_to_magnetic_integral"] = ct_transfer;
      out["layers"]["transfer_difference"] = transfer_difference;
      out["layers"]["transport_difference"] = transport_difference;
    }
    return out;
  }

  Integral segment() const {
    Integral delta = accepted;
    for (int term = 0; term < deep_mag_integral_count; ++term)
      for (size_t k = 0; k < delta[term].size(); ++k)
        delta[term][k] -= starting[term][k];
    return delta;
  }

public:
  DeepMagneticDiagnostics(Mesh &mesh, const Clock &clock, const fs::path &directory,
                          int flux_offset)
      : m(mesh), nz(m.g.global[z]), nfaces(nz + 1), offset(flux_offset),
        volume(m.g.volume()), dz(m.g.dx[z]), area(m.g.global[0] * m.g.global[1] * volume / dz),
        moments("deep_magnetic_moments", nfaces),
        host("deep_magnetic_host_moments", nfaces) {
    if (D != 3 || V != 3 || !m.g.magnetic || !clock.deep_seed.at("applied").get<bool>())
      throw std::runtime_error("invalid deep magnetic diagnostic state");
    for (int term = 0; term < deep_mag_integral_count; ++term)
      accepted[term].resize(term < deep_mag_ideal_flux ? nz : nfaces);
    if (!clock.deep_magnetic_budget.is_null()) {
      if (clock.deep_magnetic_budget.at("schema") != 1)
        throw std::runtime_error("unknown deep magnetic budget schema");
      for (int term = 0; term < deep_mag_integral_count; ++term) {
        auto values = clock.deep_magnetic_budget.at(integral_names[term]).get<std::vector<double>>();
        if (values.size() != accepted[term].size() ||
            !std::all_of(values.begin(), values.end(), [](double x) { return finite(x); }))
          throw std::runtime_error("invalid deep magnetic checkpoint budget");
        accepted[term] = std::move(values);
      }
    } else if (clock.step != clock.deep_seed.at("parent_step").get<long long>()) {
      throw std::runtime_error("missing deep magnetic checkpoint budget after seed step");
    }
    starting = accepted;
    output([&] {
      history.open(directory / "deep_magnetic_history.jsonl");
      if (!history)
        throw std::runtime_error("cannot open deep magnetic history");
    });
  }

  Json clock_record() const {
    auto out = serialize(accepted);
    out["schema"] = 1;
    return out;
  }

  void measure_stage(int state, double weight, const Kokkos::View<double *> &row) {
    const auto g = m.g;
    const int nfaces_ = nfaces, offset_ = offset;
    const double cell_weight = weight * volume, face_weight = weight * volume / dz;
    if constexpr (D == 3) for (const auto &pack : m.packs) {
      const auto p = pack.d;
      const int slots = g.n[z] + 1;
      Kokkos::parallel_for("deep_magnetic_stage_budget", p.count * slots * g.n[1],
        KOKKOS_LAMBDA(int t) {
          const int j = t % g.n[1], k = (t / g.n[1]) % slots;
          const int b = t / (g.n[1] * slots), global_k = p.starts(b, z) + k;
          const bool cell = k < g.n[z];
          if (!cell && global_k != nfaces_ - 1)
            return;
          double rk_total = 0., lorentz_total = 0., ideal_total = 0., ct_total = 0.;
          for (int i = 0; i < g.n[0]; ++i) {
            const int x[3] = {i, j, k}, down[3] = {i, j, k - 1};
            double center[3]{}, lower[3]{}, face_b[3]{}, u[3]{}, face_u[3]{};
            const double rho = at(p.u[state], b, RHO, x);
            const double rho_down = at(p.u[state], b, RHO, down);
            for (int d = 0; d < 3; ++d) {
              center[d] = deep_magnetic_cell(p, state, b, d, x);
              lower[d] = deep_magnetic_cell(p, state, b, d, down);
              u[d] = at(p.u[state], b, MOM + d, x) / rho;
              face_u[d] = .5 * (u[d] + at(p.u[state], b, MOM + d, down) / rho_down);
              face_b[d] = .5 * (center[d] + lower[d]);
            }
            // Both walls have ideal S_z = 0 from the wall traces. Avoid
            // reporting an artificial boundary flux from ghost interpolation.
            if (global_k > 0 && global_k < nfaces_ - 1) {
              const double bn = at(p.b[state][z], b, 0, x);
              for (int d = 0; d < z; ++d)
                ideal_total += face_b[d] * (face_b[d] * face_u[z] - face_u[d] * bn);
            }
            double current[3]{};
            for (int d = 0; d < 3; ++d) {
              double rhs = 0.;
              for (int deriv = 0; deriv < 3; ++deriv) {
                if (d == deriv || (!cell && deriv != z))
                  continue;
                const int e = 3 - d - deriv;
                const double orientation = eps(d, deriv, e);
                const double emf_lo = deep_magnetic_emf(p, b, d, e, x);
                if (deriv == z)
                  ct_total += orientation * face_b[d] * emf_lo;
                if (cell) {
                  int hi[3] = {i, j, k}, lo[3] = {i, j, k};
                  ++hi[deriv];
                  --lo[deriv];
                  const double db = deep_magnetic_cell(p, state, b, d, hi) -
                      (deriv == z ? lower[d] : deep_magnetic_cell(p, state, b, d, lo));
                  current[e] -= orientation * db / (2. * g.dx[deriv]);
                  rhs -= orientation * (deep_magnetic_emf(p, b, d, e, hi) - emf_lo) /
                         g.dx[deriv];
                }
              }
              if (cell)
                rk_total += center[d] * rhs;
            }
            if (cell)
              for (int d = 0; d < 3; ++d) {
                const int a = (d + 1) % 3, c = (d + 2) % 3;
                lorentz_total += u[d] * (current[a] * center[c] - current[c] * center[a]);
              }
          }
          if (cell) {
            Kokkos::atomic_add(&row(offset_ + deep_mag_ct_rate * nfaces_ + global_k),
                               cell_weight * rk_total);
            Kokkos::atomic_add(&row(offset_ + deep_mag_lorentz * nfaces_ + global_k),
                               cell_weight * lorentz_total);
          }
          Kokkos::atomic_add(&row(offset_ + deep_mag_ideal_flux * nfaces_ + global_k),
                             face_weight * ideal_total);
          Kokkos::atomic_add(&row(offset_ + deep_mag_ct_flux * nfaces_ + global_k),
                             face_weight * ct_total);
        });
    }
  }

  // The candidate has passed all checks. Using the endpoint sum and
  // difference avoids subtracting two almost equal layer-wide stocks.
  void measure_change(const Kokkos::View<double *> &row) {
    const auto g = m.g;
    const int offset_ = offset;
    const double cell_volume = volume;
    if constexpr (D == 3) for (const auto &pack : m.packs) {
      const auto p = pack.d;
      Kokkos::parallel_for("deep_magnetic_accepted_change", p.count * g.n[z] * g.n[1],
        KOKKOS_LAMBDA(int t) {
          const int j = t % g.n[1], k = (t / g.n[1]) % g.n[z];
          const int b = t / (g.n[1] * g.n[z]), global_k = p.starts(b, z) + k;
          double delta = 0.;
          for (int i = 0; i < g.n[0]; ++i) {
            const int x[3] = {i, j, k};
            for (int d = 0; d < 3; ++d) {
              const double before = deep_magnetic_cell(p, 0, b, d, x);
              const double after = deep_magnetic_cell(p, 2, b, d, x);
              delta += .5 * (after + before) * (after - before);
            }
          }
          Kokkos::atomic_add(&row(offset_ + global_k), cell_volume * delta);
        });
    }
  }

  void accept_attempt(const Kokkos::View<double *>::HostMirror &row) {
    for (int term = 0; term < deep_mag_integral_count; ++term)
      for (size_t k = 0; k < accepted[term].size(); ++k)
        accepted[term][k] += row(offset + term * nfaces + k);
  }

  void record(const Clock &clock, bool first, bool layers) {
    Kokkos::deep_copy(moments, 0.);
    const auto g = m.g;
    const auto row = moments;
    if constexpr (D == 3) for (const auto &pack : m.packs) {
      const auto p = pack.d;
      const int slots = g.n[z] + 1;
      Kokkos::parallel_for("deep_magnetic_layer_moments", p.count * slots * g.n[1],
        KOKKOS_LAMBDA(int t) {
          const int j = t % g.n[1], k = (t / g.n[1]) % slots;
          const int b = t / (g.n[1] * slots), global_k = p.starts(b, z) + k;
          const bool cell = k < g.n[z];
          if (!cell && global_k != g.global[z])
            return;
          double sum[deep_mag_moment_count]{};
          for (int i = 0; i < g.n[0]; ++i) {
            const int x[3] = {i, j, k};
            const double bz = at(p.b[0][z], b, 0, x);
            sum[deep_mag_signed_z] += bz;
            sum[deep_mag_unsigned_z] += absd(bz);
            if (!cell)
              continue;
            const double rho = at(p.u[0], b, RHO, x);
            sum[deep_mag_rho] += rho;
            for (int d = 0; d < 3; ++d) {
              const double field = deep_magnetic_cell(p, 0, b, d, x);
              const double momentum = at(p.u[0], b, MOM + d, x);
              sum[deep_mag_bx + d] += field;
              sum[deep_mag_mx + d] += momentum;
              sum[deep_mag_energy] += .5 * field * field;
              sum[deep_mag_kinetic] += .5 * momentum * momentum / rho;
            }
            if (p.starts(b, 0) + i == 0) {
              const double bx = at(p.b[0][0], b, 0, x);
              sum[deep_mag_signed_x] += bx;
              sum[deep_mag_unsigned_x] += absd(bx);
            }
            if (p.starts(b, 1) + j == 0) {
              const double by = at(p.b[0][1], b, 0, x);
              sum[deep_mag_signed_y] += by;
              sum[deep_mag_unsigned_y] += absd(by);
            }
          }
          for (int term = 0; term < deep_mag_moment_count; ++term)
            Kokkos::atomic_add(&row(global_k, term), sum[term]);
        });
    }
    Kokkos::deep_copy(host, moments);
    MPI_Allreduce(MPI_IN_PLACE, host.data(), host.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    output([&] {
      std::vector<double> energy(nz), mean_energy(nz), fluctuation_energy(nz), kinetic(nz),
          fluctuation_kinetic(nz), signed_z(nfaces), unsigned_z(nfaces),
          signed_x(nz), unsigned_x(nz), signed_y(nz), unsigned_y(nz);
      std::vector<std::array<double, 3>> mean_field(nz), favre_velocity(nz);
      const double count = area * dz / volume;
      const double ax = volume / g.dx[0], ay = volume / g.dx[1], az = volume / dz;
      for (int k = 0; k < nz; ++k) {
        const double rho_sum = host(k, deep_mag_rho);
        double b2 = 0., kinetic_mean = 0.;
        for (int d = 0; d < 3; ++d) {
          const double field = host(k, deep_mag_bx + d) / count;
          const double momentum = host(k, deep_mag_mx + d);
          mean_field[k][d] = field;
          favre_velocity[k][d] = momentum / rho_sum;
          b2 += field * field;
          kinetic_mean += .5 * momentum * favre_velocity[k][d] * volume;
        }
        energy[k] = host(k, deep_mag_energy) * volume;
        mean_energy[k] = .5 * area * dz * b2;
        fluctuation_energy[k] = std::max(0., energy[k] - mean_energy[k]);
        kinetic[k] = host(k, deep_mag_kinetic) * volume;
        fluctuation_kinetic[k] = std::max(0., kinetic[k] - kinetic_mean);
        signed_x[k] = ax * host(k, deep_mag_signed_x);
        unsigned_x[k] = ax * host(k, deep_mag_unsigned_x);
        signed_y[k] = ay * host(k, deep_mag_signed_y);
        unsigned_y[k] = ay * host(k, deep_mag_unsigned_y);
      }
      for (int k = 0; k < nfaces; ++k) {
        signed_z[k] = az * host(k, deep_mag_signed_z);
        unsigned_z[k] = az * host(k, deep_mag_unsigned_z);
      }
      if (first)
        initial_energy = energy;
      Json profile = {
          {"magnetic_energy_total", total(energy)},
          {"magnetic_energy_mean_field", total(mean_energy)},
          {"magnetic_energy_fluctuation", total(fluctuation_energy)},
          {"kinetic_energy_total", total(kinetic)},
          {"kinetic_energy_fluctuation", total(fluctuation_kinetic)},
          {"signed_flux", {total(signed_x), total(signed_y), signed_z.back()}},
          {"unsigned_flux", {total(unsigned_x), total(unsigned_y), unsigned_z.back()}},
          {"z_wall_signed_flux", {signed_z.front(), signed_z.back()}},
          {"z_wall_unsigned_flux", {unsigned_z.front(), unsigned_z.back()}}};
      Json layer_profile = {{"magnetic_energy_total", energy},
          {"magnetic_energy_mean_field", mean_energy},
          {"magnetic_energy_fluctuation", fluctuation_energy}, {"mean_field", mean_field},
          {"kinetic_energy_total", kinetic}, {"kinetic_energy_fluctuation", fluctuation_kinetic},
          {"favre_velocity", favre_velocity}, {"signed_x_flux_at_x0", signed_x},
          {"unsigned_x_flux_at_x0", unsigned_x}, {"signed_y_flux_at_y0", signed_y},
          {"unsigned_y_flux_at_y0", unsigned_y}, {"signed_z_flux", signed_z},
          {"unsigned_z_flux", unsigned_z}};
      const auto delta = segment();
      std::vector<double> closure(nz);
      for (int k = 0; k < nz; ++k)
        closure[k] = (energy[k] - initial_energy[k]) - delta[deep_mag_delta][k];
      endpoint = {{"schema", 1}, {"step", clock.step}, {"time", clock.time},
          {"dt", clock.dt}, {"rejected", clock.rejected}, {"area", area}, {"dz", dz}, {"nz", nz},
          {"profile", profile}, {"segment", balance(delta, layers)},
          {"inventory_closure", total(closure)}};
      if (layers) {
        endpoint["profile"]["layers"] = std::move(layer_profile);
        endpoint["inventory_closure_by_layer"] = closure;
      }
      history << endpoint.dump() << '\n';
      history.flush();
      if (!history)
        throw std::runtime_error("deep magnetic diagnostics history write failed");
    });
  }

  void finish(const fs::path &dir) {
    output([&] {
      endpoint["cumulative"] = balance(accepted, true);
      write_json(dir / "deep_magnetic_budget.json", endpoint);
    });
  }
};

} // namespace map::nd
