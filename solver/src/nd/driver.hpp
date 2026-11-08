#pragma once
#include "nd/exchange.hpp"
#include "nd/initialize.hpp"
#include "nd/io.hpp"
#include <iomanip>
#include <iostream>
namespace map {
struct RunOptions {
  std::string input, dir, restart, binary;
  std::vector<std::string> command;
  int inject_rank = -1, mhd_inject_stage = 2;
  std::string mhd_inject_field = "Bx";
  bool inject_persistent = false, no_vtk = false, no_output = false,
       control_retry = false, profile = false, inject_reconstruction = false,
       inject_eos_inversion = false, inject_eos_nonconverged = false,
       benchmark_quiet = false, event_diagnostics = true;
};
} // namespace map
namespace map::nd {
inline void run(const RunOptions &request) {
  RunOptions o = request;
  double launch = MPI_Wtime();
  Mesh m(read_config(o.input));
  if (!m.g.magnetic)
    o.mhd_inject_field = "E";
  if (o.inject_eos_inversion)
    o.mhd_inject_field = "E";
  if ((o.inject_eos_inversion || o.inject_eos_nonconverged) &&
      m.g.eos.kind == 0)
    throw std::runtime_error("EOS inversion injection requires physical EOS");
  m.binary_sha256 = digest(o.binary);
  m.input_sha256 = digest(o.input);
  if (m.rank == 0) {
    if (fs::exists(o.dir)) {
      for (const auto &ent : fs::directory_iterator(o.dir))
        if (!ent.is_regular_file() || ent.path().extension() != ".ini")
          throw std::runtime_error("run directory contains existing products");
    }
    fs::create_directories(o.dir);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  initialize(m);
  Clock r;
  if (!o.restart.empty())
    r = restore(m, o.restart);
  Exchange halo(m, true), shared(m, false);
  halo.fill(0);
  Stats stats = statistics(m, 0);
  if (!valid(stats, m.g))
    throw std::runtime_error("illegal initial/restored state or divB");
  Stats initial = stats;
  if (o.inject_rank >= 0) {
    bool found = false;
    for (auto b : m.all)
      found |= b.owner == o.inject_rank;
    if (!found)
      throw std::runtime_error("injection rank has no target block");
    if (o.mhd_inject_field != "E") {
      int a = o.mhd_inject_field == "Bx"   ? 0
              : o.mhd_inject_field == "By" ? 1
                                           : 2;
      if (a >= V || !m.g.magnetic)
        throw std::runtime_error("injection field is disabled");
    }
  }
  Kokkos::View<long long *> flags("flux_flags", 6);
  long long reconstruction = 0;
  std::array<long long, 4> fallback_causes{};
  bool injected = false;
  double initial_seconds = MPI_Wtime() - launch, start = MPI_Wtime(),
         compute = 0, output_seconds = 0;
  long long startstep = r.step, lastsample = -1;
  std::array<double, NU> budget{};
  std::ofstream csv;
  if (m.rank == 0 && !o.benchmark_quiet) {
    csv.open(o.dir + "/diagnostics_online.csv");
    csv << "nstep,time,dt";
    for (const auto &f : fields(m.g.magnetic))
      if (f.at("centering") == "Cell")
        csv << "," << std::string(f.at("name")) + "_integral";
    if (m.g.magnetic)
      for (int a = 0; a < D; ++a)
        csv << ",B" << "xyz"[a] << "_integral";
    if (m.g.magnetic)
      csv << ",magnetic_energy";
    csv << ",min_rho,min_p,lambda_max,max_thermal_condition,"
           "divB_Linf,boundary_divB_Linf,divB_normalized,rejected_attempts_"
           "total,retry_count_total,energy_correction_count\n"
        << std::setprecision(17);
  }
  auto record = [&]() {
    if (m.rank == 0 && !o.benchmark_quiet) {
      csv << r.step << ',' << r.time << ',' << r.dt;
      for (int v = 0; v < (m.g.magnetic ? NU : NE); ++v)
        csv << ',' << stats.sum[v];
      if (m.g.magnetic) {
        for (int v = 0; v < D; ++v)
          csv << ',' << stats.sum[NU + v];
        csv << ',' << stats.sum[NU + V];
      }
      csv << ',' << stats.rho << ',' << stats.p << ',' << stats.lambda << ','
          << stats.chi << ',' << stats.div << ',' << stats.boundary_div << ','
          << normalized_div(stats, m.g) << ',' << r.rejected << ',' << r.retries
          << ",0\n";
      csv.flush();
    }
    lastsample = r.step;
  };

  if (o.restart.empty() && r.next < int(m.c.outputs.size()) &&
      near(m.c.outputs[r.next], r.time)) {
    int ev = r.next++;
    if (!o.no_output)
      publish(m, o.dir, ev, r, !o.no_vtk);
  }
  record();
  while (r.time < m.c.end && !near(r.time, m.c.end) &&
         (m.c.steps < 0 || r.step < m.c.steps)) {
    if (o.profile && r.step - startstep == 20) {
      Kokkos::fence();
      MPI_Barrier(MPI_COMM_WORLD);
      start = MPI_Wtime();
      compute = output_seconds = 0;
      halo.seconds = shared.seconds = 0;
    }
    double dt = std::min(m.c.cfl / stats.lambda, m.c.end - r.time);
    if (r.next < int(m.c.outputs.size()))
      dt = std::min(dt, m.c.outputs[r.next] - r.time);
    if (!finite(dt) || dt <= 0)
      throw std::runtime_error("invalid clipped timestep");
    int retry = o.control_retry && r.step == 0 ? 1 : 0;
    if (retry)
      dt *= .5;
    std::string before;
    if (o.inject_rank >= 0)
      before = accepted_hash(m);
    double begun = MPI_Wtime();
    for (;;) {
      Kokkos::deep_copy(flags, 0LL);
      bool failed = false;
      Stats check;
      std::array<double, NU> attempt_budget{};
      for (int stage = 0; stage < 2; ++stage) {
        for (auto &p : m.packs) {
          reconstruct(p.d, stage, m.g, retry > 0);
          face_flux(p.d, stage, m.g, retry > 0, flags,
                    o.inject_reconstruction && r.step == 0 && stage == 0 &&
                        m.rank == 0);
          edges(p.d, stage, m.g, retry > 0, flags);
        }
        shared.fill(stage);
        auto flux = physical_flux(m);
        for (int v = 0; v < NU; ++v)
          attempt_budget[v] += .5 * dt * flux[v];
        for (auto &p : m.packs)
          update(p.d, stage, m.g, dt);
        bool inject = o.inject_rank >= 0 && stage + 1 == o.mhd_inject_stage &&
                      (!injected || o.inject_persistent);
        if (inject) {
          if (o.inject_eos_nonconverged && m.rank == o.inject_rank)
            m.g.eos.inverse_max_iterations = 0;
          if (!o.inject_eos_nonconverged && m.rank == o.inject_rank) {
            for (auto &p : m.packs)
              if (!p.blocks.empty()) {
                auto v = p.d;
                int a = o.mhd_inject_field == "Bx"   ? 0
                        : o.mhd_inject_field == "By" ? 1
                                                     : 2;
                bool en = o.mhd_inject_field == "E";
                bool eos_inverse_failure = o.inject_eos_inversion;
                Kokkos::parallel_for(
                    "actual_candidate_corruption", 1, KOKKOS_LAMBDA(int) {
                      int x[3] = {0, 0, 0};
                      if (en)
                        at(v.u[stage + 1], 0, EN, x) =
                            eos_inverse_failure ? 1e100 : NAN;
                      else if (a < D)
                        at(v.b[stage + 1][a], 0, 0, x) = NAN;
                      else
                        at(v.u[stage + 1], 0, CB + a - D, x) = NAN;
                    });
                if (o.inject_eos_inversion) {
                  Kokkos::View<double *> audit("injected_candidate_audit",
                                               1 + V);
                  bool magnetic = m.g.magnetic;
                  Kokkos::parallel_for(
                      "audit_finite_E_and_B", 1, KOKKOS_LAMBDA(int) {
                        int x[3] = {0, 0, 0};
                        audit(0) = at(v.u[stage + 1], 0, EN, x);
                        for (int component = 0; component < V; ++component) {
                          double field = 0;
                          if (magnetic)
                            field = component < D
                                        ? at(v.b[stage + 1][component], 0, 0, x)
                                        : at(v.u[stage + 1], 0,
                                             CB + component - D, x);
                          audit(1 + component) = field;
                        }
                      });
                  auto host = Kokkos::create_mirror_view_and_copy(
                      Kokkos::HostSpace{}, audit);
                  bool b_finite = true;
                  for (int component = 0; component < V; ++component)
                    b_finite &= finite(host(1 + component));
                  write_json(fs::path(o.dir) /
                                 ("injected_candidate_rank_" +
                                  std::to_string(m.rank) + ".json"),
                             {{"stage", stage + 1},
                              {"rank", m.rank},
                              {"target", "E"},
                              {"candidate_E", host(0)},
                              {"candidate_E_finite", finite(host(0))},
                              {"candidate_B_all_finite", b_finite}});
                }
                break;
              }
          }
          injected = true;
        }
        halo.fill(stage + 1);
        check = statistics(m, stage + 1, stage == 1,
                           stage == 1 && !o.benchmark_quiet);
        if (o.inject_eos_nonconverged)
          m.g.eos.inverse_max_iterations = 96;
        auto h =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flags);
        long long bad = h(1);
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_LONG_LONG, MPI_SUM,
                      MPI_COMM_WORLD);
        if (!valid(check, m.g, stage == 1) || bad) {
          failed = true;
          if (m.rank == 0)
            write_json(fs::path(o.dir) /
                           ("failure_step_" + std::to_string(r.step) +
                            "_attempt_" + std::to_string(retry) + ".json"),
                       {{"stage", stage + 1},
                        {"attempt", retry},
                        {"dt", dt},
                        {"invalid_count", check.invalid},
                        {"flux_failure_count", bad},
                        {"divB_Linf", check.div},
                        {"failure_kind",
                         inject ? (o.inject_eos_nonconverged
                                       ? "forced_EOS_iteration_exhaustion"
                                   : o.inject_eos_inversion
                                       ? "finite_EOS_inverse_out_of_range"
                                       : "actual_candidate_field_corruption")
                                : "illegal_state_flux_or_divB"}});
          break;
        }
      }
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flags);
      std::array<long long, 5> counts{h(0), h(2), h(3), h(4), h(5)};
      MPI_Allreduce(MPI_IN_PLACE, counts.data(), 5, MPI_LONG_LONG, MPI_SUM,
                    MPI_COMM_WORLD);
      reconstruction += counts[0];
      for (int k = 0; k < 4; ++k)
        fallback_causes[k] += counts[1 + k];
      if (!failed) {
        m.commit();
        for (int v = 0; v < NU; ++v)
          budget[v] += attempt_budget[v];
        stats = check;
        break;
      }
      if (o.inject_rank >= 0) {
        auto after = accepted_hash(m);
        int changed = before != after;
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        auto proof = gather({{"rank", m.rank},
                             {"before_sha256", before},
                             {"after_sha256", after},
                             {"changed_global", changed},
                             {"fields", fields(m.g.magnetic)}},
                            m.size);
        if (m.rank == 0)
          write_json(fs::path(o.dir) /
                         ("rollback_step_" + std::to_string(r.step) +
                          "_attempt_" + std::to_string(retry) + ".json"),
                     proof);
        if (changed)
          throw std::runtime_error("accepted state changed on rejection");
      }
      ++r.rejected;
      if (retry >= 8)
        throw std::runtime_error(
            "global retry limit exceeded (8); accepted U/B unchanged");
      ++retry;
      ++r.retries;
      dt *= .5;
    }
    Kokkos::fence();
    compute += MPI_Wtime() - begun;
    r.time += dt;
    r.dt = dt;
    ++r.step;
    int event = -1;
    if (r.next < int(m.c.outputs.size()) && near(r.time, m.c.outputs[r.next])) {
      r.time = m.c.outputs[r.next];
      event = r.next++;
    }
    if (!o.benchmark_quiet && (!o.event_diagnostics || event >= 0 ||
                               r.step == m.c.steps || near(r.time, m.c.end)))
      record();
    if (event >= 0 && !o.no_output) {
      double t = MPI_Wtime();
      publish(m, o.dir, event, r, !o.no_vtk);
      output_seconds += MPI_Wtime() - t;
    }
  }
  if (m.c.steps >= 0 && r.step == m.c.steps && !near(r.time, m.c.end) &&
      !o.no_output)
    publish(m, o.dir, -1, r, !o.no_vtk);
  if (o.profile && r.step - startstep <= 20)
    throw std::runtime_error("profile requires >20 newly accepted steps");
  Kokkos::fence();
  double elapsed = MPI_Wtime() - start;
  stats = statistics(m, 0);
  if (!valid(stats, m.g))
    throw std::runtime_error("invalid endpoint");
  if (lastsample != r.step)
    record();
  double times[3] = {elapsed, compute, output_seconds};
  MPI_Allreduce(MPI_IN_PLACE, times, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  std::vector<double> residual(m.g.magnetic ? NU : NE);
  for (size_t v = 0; v < residual.size(); ++v)
    residual[v] = stats.sum[v] - initial.sum[v] + budget[v];
  size_t resident = 0;
  for (const auto &p : m.packs) {
    for (const auto &a : p.owners)
      resident += a.span() * sizeof(double);
    resident += p.starts.span() * sizeof(int);
  }
  size_t maps = (halo.local.size() + shared.local.size()) * sizeof(Copy) +
                (halo.smap.size() + halo.rmap.size() + shared.smap.size() +
                 shared.rmap.size()) *
                    sizeof(Point);
  // Count owning Views for either table backend. The unmanaged EOS views
  // alias these allocations and must not be counted a second time.
  size_t eos_table_bytes =
      (m.table_owner.rho_owner.span() + m.table_owner.temperature_owner.span() +
       m.table_owner.fields_owner.span() + m.potential_owner.rho_owner.span() +
       m.potential_owner.temperature_owner.span() +
       m.potential_owner.jets_owner.span() +
       m.potential_owner.electrons_owner.span()) *
          sizeof(double) +
      (m.table_owner.valid_owner.span() +
       m.potential_owner.valid_owner.span()) *
          sizeof(unsigned char) +
      (m.table_owner.ranges_owner.span() +
       m.potential_owner.ranges_owner.span()) *
          sizeof(int);
  Json memory = gather(
      {{"rank", m.rank},
       {"resident_view_bytes", resident},
       {"eos_table_view_bytes", eos_table_bytes},
       {"device_indexmap_bytes", maps},
       {"device_pack_handle_bytes", m.device.span() * sizeof(DevicePack)},
       {"host_boundary_buffer_bytes", (halo.hs.size() + halo.hr.size() +
                                       shared.hs.size() + shared.hr.size()) *
                                          sizeof(double)},
       {"remote_d2h_bytes", halo.d2h + shared.d2h},
       {"remote_h2d_bytes", halo.h2d + shared.h2d},
       {"boundary_seconds", halo.seconds + shared.seconds},
       {"packs", m.c.packs}},
      m.size);
  if (m.rank == 0) {
    write_json(
        fs::path(o.dir) / "run_summary.json",
        {{"schema_version", 4},
         {"build", build_record()},
         {"build_identity_sha256", hash_text(build_record().dump())},
         {"binary_sha256", m.binary_sha256},
         {"input_sha256", m.input_sha256},
         {"command", o.command},
         {"ndim", D},
         {"ncomp", V},
         {"physics", m.c.physics},
         {"ct", m.c.ct},
         {"source_sha256", MAP_SOURCE_HASH},
         {"dependency_sha256", MAP_DEPENDENCY_HASH},
         {"backend", Kokkos::DefaultExecutionSpace::name()},
         {"config", config_record(m)},
         {"eos_table_locator",
          m.c.eos_table.empty() ? Json(nullptr) : Json(m.c.eos_table)},
         {"fields", fields(m.g.magnetic)},
         {"nstep", r.step},
         {"time", r.time},
         {"new_accepted_steps", r.step - startstep},
         {"timed_steps", r.step - startstep - (o.profile ? 20 : 0)},
         {"initialization_seconds", initial_seconds},
         {"loop_seconds", times[0]},
         {"compute_seconds", times[1]},
         {"io_seconds", times[2]},
         {"min_rho", stats.rho},
         {"min_p", stats.p},
         {"initial_divB_Linf", initial.div},
         {"final_divB_Linf", stats.div},
         {"boundary_divB_Linf", stats.boundary_div},
         {"max_thermal_condition", stats.chi},
         {"thermal_condition_definition",
          "(kinetic+magnetic energy density)*abs(dp/d(rho_e)|rho)/p"},
         {"boundary_flux_budget", budget},
         {"divB_normalized", normalized_div(stats, m.g)},
         {"integral_names", integral_names(m.g.magnetic)},
         {"initial_integrals",
          std::vector<double>(initial.sum,
                              initial.sum + (m.g.magnetic ? NU + V + 1 : NE))},
         {"final_integrals",
          std::vector<double>(stats.sum,
                              stats.sum + (m.g.magnetic ? NU + V + 1 : NE))},
         {"conservation_residual", residual},
         {"rejected_attempts", r.rejected},
         {"retry_count", r.retries},
         {"reconstruction_fallback_count", reconstruction},
         {"eos_riemann_fallback_counts",
          {{"inadmissible_PVRS_estimate", fallback_causes[0]},
           {"HLLD_star_or_degeneracy", fallback_causes[1]},
           {"HLLC_star_or_degeneracy", fallback_causes[2]},
           {"first_order_retry_HLLE", fallback_causes[3]}}},
         {"energy_correction_count", 0},
         {"memory", memory},
         {"origin", r.origin},
         {"restart_parent", r.restart_parent}});
    std::cout << D << "D" << V << "V RUN FINISHED steps=" << r.step
              << " time=" << r.time << " min_p=" << stats.p
              << " divB=" << stats.div << "\n";
  }
}
} // namespace map::nd
