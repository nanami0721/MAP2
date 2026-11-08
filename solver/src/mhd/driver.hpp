#pragma once
#include "driver/rk2.hpp"
#include "mhd/initialize.hpp"
#include "mhd/io.hpp"
namespace map::mhd {
inline void run(const RunOptions &o) {
  double launch = MPI_Wtime();
  Config c = read_config(o.input);
  MMesh m(c);
  initialize(m);
  IO io(m, o.dir, !o.no_vtk);
  Restart r;
  if (!o.restart.empty())
    r = restore(m, io, o.restart);
  if (o.inject_rank >= m.size || o.inject_rank >= int(m.topology.all.size()))
    throw std::runtime_error("MHD injection rank has no target block");
  Exchange halo(m, true), shared(m, false);
  halo.fill(0);
  Stats stats = statistics(m, 0, true);
  double initial_div = stats.div;
  if (!valid_cfl_statistics(stats, c))
    throw std::runtime_error("illegal MHD initial/restored state or divB");
  Stats initial_stats = stats;
  long long reconstruction = 0;
  bool injected = false;
  std::array<double, NU> budget{};
  Kokkos::View<long long *> flags("MHD_flux_flags", 2);
  std::ofstream csv;
  if (m.rank == 0 && !o.benchmark_quiet) {
    csv.open(o.dir + "/diagnostics_online.csv");
    csv << "nstep,time,dt,mass,mx,my,mz,total_energy,Bz_integral,magnetic_"
           "energy,Bx_integral,By_integral,min_rho,min_p,lambda_max,max_"
           "thermal_condition,divB_Linf,boundary_divB_Linf,divB_normalized,"
           "reconstruction_fallback_count_total,rejected_attempts_total,retry_"
           "count_total,energy_correction_count\n"
        << std::setprecision(17);
  }
  auto record = [&]() {
    if (m.rank == 0 && !o.benchmark_quiet) {
      csv << r.step << "," << r.time << "," << r.dt;
      for (double x : stats.sums)
        csv << "," << x;
      csv << "," << stats.rho << "," << stats.p << "," << stats.lambda << ","
          << stats.chi << "," << stats.div << "," << stats.boundary_div << ","
          << stats.div * std::min(c.dx(), c.dy()) / std::max(1., stats.bmax)
          << "," << reconstruction << "," << r.rejected << "," << r.retries
          << ",0\n";
      csv.flush();
    }
  };
  if (o.restart.empty() && r.next < int(c.outputs.size()) &&
      near(c.outputs[r.next], r.time)) {
    int event = r.next++;
    if (!o.no_output)
      io.publish(event, r);
  }
  record();
  double init_seconds = MPI_Wtime() - launch, start = MPI_Wtime(), compute = 0,
         io_seconds = 0, diag_seconds = 0, min_dt = 1e300;
  long long startstep = r.step, lastsample = r.step;
  double measured_start = r.time;
  while (r.time < c.end && !near(r.time, c.end) &&
         (c.steps < 0 || r.step < c.steps)) {
    if (o.profile && r.step - startstep == 20) {
      Kokkos::fence();
      MPI_Barrier(MPI_COMM_WORLD);
      start = MPI_Wtime();
      compute = io_seconds = diag_seconds = 0;
      measured_start = r.time;
      min_dt = 1e300;
      for (Exchange *x : {&halo, &shared}) {
        x->pack_seconds = x->copy_out_seconds = x->mpi_seconds =
            x->copy_in_seconds = x->unpack_seconds = 0;
        x->d2h = x->h2d = x->messages = 0;
      }
    }
    double dt = std::min(c.cfl / stats.lambda, c.end - r.time);
    if (r.next < int(c.outputs.size()))
      dt = std::min(dt, c.outputs[r.next] - r.time);
    if (!finite(dt) || !(dt > 0))
      throw std::runtime_error("MHD invalid clipped timestep");
    int retry = o.control_retry && r.step == 0 ? 1 : 0;
    if (retry)
      dt *= .5;
    bool capture_proof =
        o.inject_rank >= 0 && (!injected || o.inject_persistent);
    Image before;
    if (capture_proof)
      before = snapshot(m);
    double t = MPI_Wtime();
    bool accepted = false;
    while (!accepted) {
      Kokkos::deep_copy(flags, 0LL);
      std::array<double, NU> attempt_budget{};
      int failed = -1;
      Stats check;
      for (int stage = 0; stage < 2; ++stage) {
        // Stage input ghosts are already current from initial fill or prior
        // update.
        for (auto &p : m.packs) {
          reconstruct(p, stage, c.bx, c.by, c.gamma, retry > 0);
          face_flux<0>(p, stage, c.bx, c.by, c.gamma, flags, c.ct == "uct_contact");
          face_flux<1>(p, stage, c.bx, c.by, c.gamma, flags, c.ct == "uct_contact");
          if (c.ct == "uct_contact")
            contact_emf(p, c.bx, c.by, flags);
          else
            corner_emf(p, stage, c.bx, c.by, c.gamma, retry > 0, flags);
        }
        shared.fill(stage);
        auto b = physical_flux(m);
        for (int v = 0; v < NU; ++v)
          attempt_budget[v] += .5 * dt * b[v];
        for (auto &p : m.packs)
          update(p, stage, c.bx, c.by, c.dx(), c.dy(), dt);
        bool inject = o.inject_rank >= 0 && (o.mhd_inject_stage == stage + 1) &&
                      (o.inject_persistent || !injected);
        if (inject) {
          if (m.rank == o.inject_rank) {
            auto target =
                std::find_if(m.topology.all.begin(), m.topology.all.end(),
                             [&](const Block &b) { return b.owner == m.rank; });
            auto &p = m.packs[target->pack];
            A field{o.mhd_inject_field == "Bx"   ? p.bx[stage + 1]
                    : o.mhd_inject_field == "By" ? p.by[stage + 1]
                                                 : p.u[stage + 1]};
            int slot = target->slot,
                v = o.mhd_inject_field == "Bz"  ? 5
                    : o.mhd_inject_field == "E" ? 4
                                                : 0,
                ii = o.mhd_inject_field == "Bx" ? 1 : 0,
                jj = o.mhd_inject_field == "By" ? 1 : 0;
            Kokkos::parallel_for(
                "MHD_real_candidate_corruption", 1,
                KOKKOS_LAMBDA(int) { field(slot, v, jj, ii) = NAN; });
          }
          injected = true;
        }
        halo.fill(stage + 1);
        // Both RK stages use this attempt's dt. Only the final stage computes
        // the estimate used to select the next complete step.
        check = stage == 0
                    ? statistics<StatsMode::state_only>(m, 1, false)
                    : statistics(m, 2, false);
        auto h =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flags);
        long long badflux = h(1);
        MPI_Allreduce(MPI_IN_PLACE, &badflux, 1, MPI_LONG_LONG, MPI_SUM,
                      MPI_COMM_WORLD);
        if (!(stage == 0 ? valid_state_statistics(check, c)
                         : valid_cfl_statistics(check, c)) || badflux) {
          failed = stage;
          if (m.rank == 0) {
            Json j = {{"time", r.time},
                      {"nstep", r.step},
                      {"stage", stage + 1},
                      {"attempt", retry},
                      {"dt", dt},
                      {"min_rho", check.rho},
                      {"min_p", check.p},
                      {"invalid_count", check.invalid},
                      {"flux_failure_count", badflux},
                      {"divB_Linf", check.div},
                      {"injected_rank", inject ? o.inject_rank : -1},
                      {"injected_field", inject ? o.mhd_inject_field : ""},
                      {"failure_kind", inject
                                           ? "actual_candidate_field_corruption"
                                           : "illegal_state_flux_or_divB"}};
            std::ofstream f(o.dir + "/failure_step_" + std::to_string(r.step) +
                            "_attempt_" + std::to_string(retry) + ".json");
            f << j.dump(2) << "\n";
          }
          break;
        }
      }
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flags);
      long long rec = h(0);
      MPI_Allreduce(MPI_IN_PLACE, &rec, 1, MPI_LONG_LONG, MPI_SUM,
                    MPI_COMM_WORLD);
      reconstruction += rec;
      if (failed < 0) {
        accepted = true;
        for (int v = 0; v < NU; ++v)
          budget[v] += attempt_budget[v];
        for (auto &p : m.packs) {
          std::swap(p.u[0], p.u[2]);
          std::swap(p.bx[0], p.bx[2]);
          std::swap(p.by[0], p.by[2]);
        }
        stats = check;
      } else {
        if (capture_proof) {
          auto after = snapshot(m);
          std::string b = image_hash(before), a = image_hash(after);
          int changed = a != b;
          MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX,
                        MPI_COMM_WORLD);
          auto proof = gather_json({{"rank", m.rank},
                                    {"before_sha256", b},
                                    {"after_sha256", a},
                                    {"fields", {"U6", "BxFace", "ByFace"}},
                                    {"changed_global", changed}},
                                   m.size);
          if (m.rank == 0) {
            std::ofstream f(o.dir + "/rollback_step_" + std::to_string(r.step) +
                            "_attempt_" + std::to_string(retry) + ".json");
            f << Json(proof).dump(2) << "\n";
          }
          if (changed)
            throw std::runtime_error(
                "MHD accepted magnetic/cell state changed in rejected attempt");
        }
        ++r.rejected;
        if (retry >= 8)
          throw std::runtime_error(
              "MHD global retry limit exceeded (8); accepted U/B unchanged");
        ++retry;
        ++r.retries;
        dt *= .5;
      }
    }
    Kokkos::fence();
    compute += MPI_Wtime() - t;
    min_dt = std::min(min_dt, dt);
    r.dt = dt;
    r.time += dt;
    ++r.step;
    int event = -1;
    if (r.next < int(c.outputs.size()) && near(r.time, c.outputs[r.next])) {
      r.time = c.outputs[r.next];
      event = r.next++;
    }
    bool sample = !o.benchmark_quiet &&
                  (!o.event_diagnostics || event >= 0 ||
                   (c.steps > 0 && r.step == c.steps) || near(r.time, c.end));
    if (sample) {
      t = MPI_Wtime();
      stats = statistics(m, 0, true);
      diag_seconds += MPI_Wtime() - t;
      record();
      lastsample = r.step;
    }
    if (event >= 0 && !o.no_output) {
      t = MPI_Wtime();
      io.publish(event, r);
      io_seconds += MPI_Wtime() - t;
    }
  }
  if (c.steps > 0 && r.step == c.steps && !o.no_output && !near(r.time, c.end))
    io.publish(-1, r);
  if (o.profile && r.step - startstep <= 20)
    throw std::runtime_error("MHD profile requires >20 newly accepted steps");
  Kokkos::fence();
  double total = MPI_Wtime() - start;
  stats = statistics(m, 0, true);
  if (!valid_cfl_statistics(stats, c))
    throw std::runtime_error("MHD invalid endpoint");
  if (lastsample != r.step)
    record();
  uint64_t views = 0,
           maps = halo.device_map_bytes() + shared.device_map_bytes();
  for (auto &p : m.packs) {
    for (auto v : p.u)
      views += v.size() * sizeof(double);
    for (auto v : p.bx)
      views += v.size() * sizeof(double);
    for (auto v : p.by)
      views += v.size() * sizeof(double);
    for (auto v : {p.q, p.sx, p.sy, p.fx, p.fy, p.ez, p.ctx, p.cty})
      views += v.size() * sizeof(double);
    views += p.starts.size() * sizeof(int);
  }
  Json transport = Json::array();
  for (Exchange *x : {&halo, &shared})
    transport.push_back(
        {{"device_buffer_bytes",
          (x->send.size() + x->recv.size()) * sizeof(double)},
         {"host_buffer_bytes", (x->hs.size() + x->hr.size()) * sizeof(double)},
         {"remote_d2h_bytes", x->d2h},
         {"remote_h2d_bytes", x->h2d},
         {"remote_messages", x->messages},
         {"pack_seconds", x->pack_seconds},
         {"copy_out_seconds", x->copy_out_seconds},
         {"mpi_seconds", x->mpi_seconds},
         {"copy_in_seconds", x->copy_in_seconds},
         {"unpack_seconds", x->unpack_seconds}});
  auto memory = gather_json({{"rank", m.rank},
                             {"resident_view_bytes", views},
                             {"device_indexmap_bytes", maps},
                             {"transport", transport}},
                            m.size);
  double times[4] = {total, compute, diag_seconds, io_seconds};
  MPI_Allreduce(MPI_IN_PLACE, times, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  std::array<double, NU> residual{};
  for (int v = 0; v < NU; ++v)
    residual[v] = stats.sums[v] - initial_stats.sums[v] + budget[v];
  long long timed_steps = r.step - startstep - (o.profile ? 20 : 0);
  if (m.rank == 0) {
    Json j = {
        {"schema_version", 2},
        {"physics", "ideal_mhd"},
        {"ct", c.ct},
        {"cfl_rule", "sum_direction_rates"},
        {"cfl", c.cfl},
        {"source_sha256", MAP_SOURCE_HASH},
        {"dependency_sha256", MAP_DEPENDENCY_HASH},
        {"backend", Kokkos::DefaultExecutionSpace::name()},
        {"nstep", r.step},
        {"new_accepted_steps", r.step - startstep},
        {"timed_steps", timed_steps},
        {"time", r.time},
        {"measurement_start_time", measured_start},
        {"initialization_seconds", init_seconds},
        {"loop_seconds", times[0]},
        {"compute_seconds", times[1]},
        {"diagnostic_seconds", times[2]},
        {"io_seconds", times[3]},
        {"cell_updates_per_second", timed_steps * c.nx * c.ny / times[0]},
        {"minimum_accepted_dt", min_dt},
        {"rejected_attempts", r.rejected},
        {"retry_count", r.retries},
        {"reconstruction_fallback_count", reconstruction},
        {"riemann", "HLLE for every MHD face"},
        {"energy_correction_count", 0},
        {"initial_integrals",
         std::vector<double>(initial_stats.sums, initial_stats.sums + 9)},
        {"final_integrals", std::vector<double>(stats.sums, stats.sums + 9)},
        {"boundary_flux_budget", budget},
        {"conservation_residual", residual},
        {"initial_divB_Linf", initial_div},
        {"final_divB_Linf", stats.div},
        {"boundary_divB_Linf", stats.boundary_div},
        {"divB_normalized",
         stats.div * std::min(c.dx(), c.dy()) / std::max(1., stats.bmax)},
        {"min_rho", stats.rho},
        {"min_p", stats.p},
        {"max_thermal_condition", stats.chi},
        {"memory", memory},
        {"config", config_record(c)}};
    std::ofstream f(o.dir + "/run_summary.json");
    f << j.dump(2) << "\n";
    std::cout << "MHD RUN FINISHED steps=" << r.step << " time=" << r.time
              << " min_p=" << stats.p << " divB=" << stats.div
              << " backend=" << Kokkos::DefaultExecutionSpace::name() << "\n";
  }
}
} // namespace map::mhd
