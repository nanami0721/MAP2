#pragma once
#include "boundary/host_staging.hpp"
#include "driver/diagnostics.hpp"
#include "hydro/flux.hpp"
#include "io/restart.hpp"
#include "problems/initialize.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
namespace map {
struct RunOptions {
  std::string input, dir, restart;
  int inject_rank = -1, mhd_inject_stage = 2;
  std::string mhd_inject_field = "Bx";
  bool inject_persistent = false, no_vtk = false, no_output = false,
       control_retry = false, profile = false, inject_reconstruction = false,
       benchmark_quiet = false, event_diagnostics = true;
};
inline void run_solver(const RunOptions &options) {
  double run_start = MPI_Wtime();
  Config c = read_config(options.input);
  if (options.profile && c.steps >= 0 && c.steps <= 20)
    throw std::runtime_error("profile requires more than 20 accepted steps");
  Mesh mesh(c);
  if (options.inject_rank >= mesh.size)
    throw std::runtime_error("injection rank outside communicator");
  if (options.inject_rank >= 0 && options.inject_rank >= int(mesh.all.size()))
    throw std::runtime_error("injection rank has no target cell");
  Block injection_target{};
  if (options.inject_rank >= 0) {
    auto target =
        std::find_if(mesh.all.begin(), mesh.all.end(), [&](const Block &b) {
          return b.owner == options.inject_rank;
        });
    if (target == mesh.all.end())
      throw std::runtime_error("no injection target block");
    injection_target = *target;
  }
  initialize(mesh);
  Output output(mesh, options.dir);
  output.vtk = !options.no_vtk;
  RestartState r;
  if (!options.restart.empty())
    r = restore(mesh, output, options.restart);
  Boundary boundary(mesh);
  auto stats = diagnose(mesh, 0, true);
  if (stats.invalid)
    throw std::runtime_error("illegal initial/restored state");
  if (!(stats.lambda > 0) && c.problem != "diagnostic_field")
    throw std::runtime_error("invalid CFL rate");
  std::ofstream csv;
  if (mesh.rank == 0 && !options.benchmark_quiet) {
    csv.open(options.dir + "/diagnostics_online.csv");
    if (!csv)
      throw std::runtime_error("cannot open diagnostics");
    csv << "schema_version,run_id,nstep,time,sample_kind,output_event_id,mass,"
           "mx,my,mz,total_energy,Ky,C,S,A_mode,min_rho,min_p,lambda_max,"
           "accepted_dt,reconstruction_fallback_count,hlle_count,rejected_"
           "attempts,retry_count,nan_count,reconstruction_fallback_count_total,"
           "hlle_count_total,rejected_attempts_total,retry_count_total\n"
        << std::setprecision(17);
  }
  long long reconstruction_total = 0, hlle_total = 0;
  auto record = [&](int event, long long rec, long long hlle,
                    long long rejected, int retry) {
    if (mesh.rank == 0 && !options.benchmark_quiet) {
      auto &v = stats.integrals;
      double mode =
          2 * std::sqrt(v[6] * v[6] + v[7] * v[7]) / std::max(v[8], 1e-300);
      csv << 1 << "," << output.run_id << "," << r.step << "," << r.time
          << ",accepted_step," << event;
      for (int k = 0; k < 8; ++k)
        csv << "," << v[k];
      csv << "," << mode << "," << stats.rho << "," << stats.p << ","
          << stats.lambda << "," << r.dt << "," << rec << "," << hlle << ","
          << rejected << "," << retry << "," << stats.invalid << ","
          << reconstruction_total << "," << hlle_total << "," << r.rejected
          << "," << r.retries << "\n";
      csv.flush();
    }
  };
  int initial_event = -1;
  if (options.restart.empty() && r.next < int(c.outputs.size()) &&
      near(c.outputs[r.next], r.time)) {
    initial_event = r.next++;
    if (!options.no_output)
      output.publish(initial_event, r.time, r.step, r.dt, r.next, r.rejected,
                     r.retries);
  }
  record(initial_event, 0, 0, 0, 0);
  Kokkos::View<long long *> counts("flux_flags", 3);
  IdealGas eos{c.gamma};
  bool injected = false;
  std::array<double, 5> budget{};
  double compute = 0, diagnostic = 0, io = 0, total_start = MPI_Wtime();
  double initialization_seconds = MPI_Wtime() - run_start;
  double measurement_start_time = r.time, minimum_accepted_dt = 1e300;
  long long initial_step = r.step, last_sample_step = r.step;
  while (r.time < c.end && !near(r.time, c.end) &&
         (c.steps < 0 || r.step < c.steps)) {
    if (options.profile && r.step - initial_step == 20) {
      Kokkos::fence("profile warmup boundary");
      MPI_Barrier(MPI_COMM_WORLD);
      total_start = MPI_Wtime();
      measurement_start_time = r.time;
      minimum_accepted_dt = 1e300;
      compute = diagnostic = io = 0;
      boundary.pack_seconds = boundary.send_copy_seconds =
          boundary.receive_copy_seconds = boundary.mpi_seconds =
              boundary.unpack_seconds = 0;
    }
    if (!(stats.lambda > 0) || !std::isfinite(stats.lambda))
      throw std::runtime_error("nonpositive/nonfinite CFL rate");
    double cfl_dt = c.cfl / stats.lambda, dt = std::min(cfl_dt, c.end - r.time);
    if (r.next < int(c.outputs.size()))
      dt = std::min(dt, c.outputs[r.next] - r.time);
    if (!(dt > 0) || !std::isfinite(dt))
      throw std::runtime_error("invalid clipped timestep");
    int retry = options.control_retry && r.step == 0 ? 1 : 0;
    if (retry)
      dt *= .5;
    std::vector<double> accepted_before;
    if (options.inject_rank >= 0 && (!injected || options.inject_persistent))
      accepted_before = snapshot(mesh);
    long long rejected_step = 0, rec_step = 0, hlle_step = 0;
    bool accepted = false;
    Scalars accepted_stats;
    auto begin = MPI_Wtime();
    while (!accepted) {
      std::array<double, 5> attempt_budget{};
      Kokkos::deep_copy(counts, 0LL);
      int failed_stage = -1;
      for (int stage = 0; stage < 2; ++stage) {
        boundary.fill(stage, stage);
        for (auto &p : mesh.packs) {
          Cell u = stage == 0 ? p.un : p.us;
          convert(p, u, c.bx, c.by, eos, true);
          compute_flux(p, c.bx, c.by, eos, retry > 0, counts,
                       options.inject_reconstruction && r.step == 0 &&
                           stage == 0 && mesh.rank == 0 &&
                           &p == &mesh.packs[0]);
          rk_update(p, c.bx, c.by, c.dx(), c.dy(), dt, stage);
        }
        auto flux_budget = boundary_flux(mesh);
        for (int v = 0; v < 5; ++v)
          attempt_budget[v] += .5 * dt * flux_budget[v];
        auto check = diagnose(mesh, stage == 0 ? 1 : 2, false, stage == 1);
        // Failure is raised by a real execution-space kernel flag, then
        // propagated globally.
        int inject = options.inject_rank >= 0 && stage == 1 &&
                     (options.inject_persistent || !injected);
        if (inject) {
          Kokkos::View<int> flag("candidate_injected_flag");
          int owns = mesh.rank == injection_target.owner;
          Kokkos::parallel_for(
              "candidate_failure_injection", 1,
              KOKKOS_LAMBDA(int) { flag() = owns; });
          auto hf =
              Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flag);
          int local = hf(), global = 0;
          MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
          check.invalid += global;
          injected = true;
        }
        auto h =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, counts);
        long long flux_failed = h(2);
        MPI_Allreduce(MPI_IN_PLACE, &flux_failed, 1, MPI_LONG_LONG, MPI_SUM,
                      MPI_COMM_WORLD);
        if (check.invalid || flux_failed) {
          long long bad_cell = std::numeric_limits<long long>::max();
          auto candidate_host = snapshot(mesh, stage == 0 ? 1 : 2);
          size_t block_offset = 0;
          for (auto &pk : mesh.packs)
            for (auto &block : pk.blocks) {
              for (int j = 0; j < c.by; ++j)
                for (int i = 0; i < c.bx; ++i) {
                  State a;
                  for (int v = 0; v < 5; ++v)
                    a[v] = candidate_host[block_offset +
                                          ((v * c.by + j) * c.bx + i)];
                  if (!valid(primitive(a, eos)))
                    bad_cell = std::min(
                        bad_cell, (long long)(block.iy * c.by + j) * c.nx +
                                      block.ix * c.bx + i);
                }
              block_offset += 5 * c.bx * c.by;
            }
          MPI_Allreduce(MPI_IN_PLACE, &bad_cell, 1, MPI_LONG_LONG, MPI_MIN,
                        MPI_COMM_WORLD);
          if (mesh.rank == 0) {
            Json failure = {
                {"time", r.time},
                {"nstep", r.step},
                {"attempt", retry},
                {"stage", stage + 1},
                {"min_rho", check.rho},
                {"min_p", check.p},
                {"invalid_count", check.invalid},
                {"flux_failure_count", flux_failed},
                {"first_invalid_global_cell",
                 bad_cell == std::numeric_limits<long long>::max() ? -1
                                                                   : bad_cell},
                {"injected_rank", inject ? options.inject_rank : -1},
                {"failure_kind",
                 inject ? "injected_validation_flag" : "illegal_state_or_flux"},
                {"injected_global_block",
                 inject ? static_cast<long long>(injection_target.id) : -1LL},
                {"injected_cell_local", {0, 0, 0}},
                {"injected_cell_global",
                 {injection_target.ix * c.bx, injection_target.iy * c.by, 0}},
                {"accepted_dt_attempt", dt}};
            std::ofstream failure_file(options.dir + "/failure_step_" +
                                       std::to_string(r.step) + "_attempt_" +
                                       std::to_string(retry) + ".json");
            failure_file << failure.dump(2) << "\n";
          }
          failed_stage = stage;
          break;
        }
        // Only the successfully checked final candidate may become accepted.
        if (stage == 1)
          accepted_stats = check;
      }
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, counts);
      long long cc[2] = {h(0), h(1)};
      MPI_Allreduce(MPI_IN_PLACE, cc, 2, MPI_LONG_LONG, MPI_SUM,
                    MPI_COMM_WORLD);
      rec_step += cc[0];
      hlle_step += cc[1];
      if (failed_stage < 0) {
        for (int v = 0; v < 5; ++v)
          budget[v] += attempt_budget[v];
        accepted = true;
        for (auto &p : mesh.packs)
          std::swap(p.un, p.uc);
      } else {
        if (options.inject_rank >= 0) {
          auto after = snapshot(mesh);
          int changed = after.size() != accepted_before.size() ||
                        std::memcmp(after.data(), accepted_before.data(),
                                    after.size() * sizeof(double)) != 0;
          int any_changed = 0;
          MPI_Allreduce(&changed, &any_changed, 1, MPI_INT, MPI_MAX,
                        MPI_COMM_WORLD);
          std::string before_bytes(
              reinterpret_cast<const char *>(accepted_before.data()),
              accepted_before.size() * sizeof(double)),
              after_bytes(reinterpret_cast<const char *>(after.data()),
                          after.size() * sizeof(double));
          std::cout << "ROLLBACK_PROOF rank=" << mesh.rank
                    << " before_sha256=" << hash_text(before_bytes)
                    << " after_sha256=" << hash_text(after_bytes)
                    << " changed_global=" << any_changed << "\n";
          if (any_changed)
            throw std::runtime_error(
                "accepted interior changed during rejected step");
        }
        ++rejected_step;
        ++r.rejected;
        if (retry >= 8)
          throw std::runtime_error(
              "global retry limit exceeded (8); accepted state unchanged");
        ++retry;
        ++r.retries;
        dt *= .5;
        if (mesh.rank == 0)
          std::cout << "REJECT step=" << r.step << " stage=" << failed_stage + 1
                    << " retry=" << retry << " dt=" << std::setprecision(17)
                    << dt << " mode=pc_hlle accepted_state_unchanged=true\n";
      }
    }
    Kokkos::fence("accepted step timing");
    compute += MPI_Wtime() - begin;
    minimum_accepted_dt = std::min(minimum_accepted_dt, dt);
    r.dt = dt;
    r.time += dt;
    ++r.step;
    int event = -1;
    if (r.next < int(c.outputs.size()) && near(r.time, c.outputs[r.next])) {
      r.time = c.outputs[r.next];
      event = r.next++;
    }
    auto diag_start = MPI_Wtime();
    stats = accepted_stats;
    bool sample = !options.benchmark_quiet &&
                  (!options.event_diagnostics || event >= 0 ||
                   (c.steps > 0 && r.step == c.steps) || near(r.time, c.end));
    if (sample) {
      // Optional integrals are computed only at requested samples. The accepted
      // safety/CFL values above refer to the exact same (swapped) state.
      auto measured = diagnose(mesh, 0, true, false, false);
      for (int v = 0; v < 9; ++v)
        stats.integrals[v] = measured.integrals[v];
      last_sample_step = r.step;
    }
    diagnostic += MPI_Wtime() - diag_start;
    reconstruction_total += rec_step;
    hlle_total += hlle_step;
    if (sample)
      record(event, rec_step, hlle_step, rejected_step, retry);
    if (event >= 0 && !options.no_output) {
      double start = MPI_Wtime();
      output.publish(event, r.time, r.step, dt, r.next, r.rejected, r.retries);
      io += MPI_Wtime() - start;
    }
  }
  // Fixed-step diagnostic endpoint is a snapshot only, never a checkpoint.
  if (c.steps > 0 && r.step == c.steps && !options.no_output &&
      !near(r.time, c.end))
    output.publish(-1, r.time, r.step, r.dt, r.next, r.rejected, r.retries);
  Kokkos::fence();
  double total = MPI_Wtime() - total_start;
  if (options.profile && r.step - initial_step <= 20)
    throw std::runtime_error("profile ended before any timed accepted steps");
  if (options.benchmark_quiet || last_sample_step != r.step) {
    stats = diagnose(mesh, 0, true);
    if (stats.invalid || !(minimum_accepted_dt > 0))
      throw std::runtime_error("benchmark endpoint/accepted dt invalid");
  }
  double times[4] = {compute, diagnostic, io, total};
  MPI_Allreduce(MPI_IN_PLACE, times, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  double phases[5] = {boundary.pack_seconds, boundary.send_copy_seconds,
                      boundary.receive_copy_seconds, boundary.mpi_seconds,
                      boundary.unpack_seconds};
  MPI_Allreduce(MPI_IN_PLACE, phases, 5, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  uint64_t fields = 0, geometry = 0, indexmaps = 0, snapshot_peak = 0,
           local_blocks = 0;
  for (size_t p = 0; p < mesh.packs.size(); ++p) {
    auto &pack = mesh.packs[p];
    local_blocks += pack.blocks.size();
    fields +=
        (pack.un.size() + pack.us.size() + pack.uc.size() + pack.w.size() +
         pack.fx.size() + pack.fy.size() + pack.slopes.size()) *
        sizeof(double);
    geometry += pack.starts.size() * sizeof(int);
    indexmaps += (boundary.packmap[p].size() + boundary.unpackmap[p].size() +
                  boundary.physical[p].size()) *
                 sizeof(int);
    snapshot_peak =
        std::max(snapshot_peak, uint64_t(pack.blocks.size() * 5 * c.bx * c.by *
                                         sizeof(double)));
  }
  Json memory = {
      {"field_views_bytes", fields},
      {"geometry_views_bytes", geometry},
      {"scalar_indexmaps_device_bytes", indexmaps},
      {"scalar_indexmaps_host_construction_peak_bytes", indexmaps},
      {"transport_device_bytes",
       (boundary.send.size() + boundary.recv.size()) * sizeof(double)},
      {"transport_host_bytes",
       (boundary.hs.size() + boundary.hr.size()) * sizeof(double)},
      {"snapshot_device_peak_bytes", snapshot_peak},
      {"snapshot_host_rank_vector_bytes",
       local_blocks * 5 * c.bx * c.by * sizeof(double)},
      {"snapshot_host_pack_mirror_peak_bytes", snapshot_peak},
      {"restart_global_U_host_bytes",
       uint64_t(5) * c.nx * c.ny * sizeof(double)},
      {"restart_coverage_host_bytes", uint64_t(c.nx) * c.ny},
      {"notes", "Explicit View payloads per rank; Kokkos/CUDA/MPI/HDF5 "
                "internal allocations excluded and measured separately."}};
  std::ofstream memory_file(options.dir + "/memory_rank_" +
                            std::to_string(mesh.rank) + ".json");
  memory_file << memory.dump(2) << "\n";
  Json summary = {
      {"schema_version", 1},
      {"run_id", output.run_id},
      {"input_sha256", hash_file(c.input)},
      {"code_sha256", output.code_hash},
      {"dependency_sha256", output.dependency_hash},
      {"backend", Kokkos::DefaultExecutionSpace::name()},
      {"precision", "fp64"},
      {"ranks", mesh.size},
      {"config", config_json(c)},
      {"time", r.time},
      {"nstep", r.step},
      {"retry_count_total", r.retries},
      {"rejected_attempts_total", r.rejected},
      {"reconstruction_fallback_count_total", reconstruction_total},
      {"hlle_count_total", hlle_total},
      {"min_rho", stats.rho},
      {"min_p", stats.p},
      {"nan_count", stats.invalid},
      {"compute_including_boundary_seconds", times[0]},
      {"diagnostics_seconds", times[1]},
      {"io_seconds", times[2]},
      {"wall_seconds", times[3]},
      {"measurement_start_time", measurement_start_time},
      {"measurement_end_time", r.time},
      {"minimum_accepted_dt", minimum_accepted_dt},
      {"benchmark_quiet", options.benchmark_quiet},
      {"event_diagnostics", options.event_diagnostics},
      {"diagnostics_mode", options.benchmark_quiet     ? "off"
                           : options.event_diagnostics ? "events"
                                                       : "every-step"},
      {"endpoint_integrals", stats.integrals},
      {"initialization_seconds", initialization_seconds},
      {"end_to_end_seconds", MPI_Wtime() - run_start},
      {"boundary_pack_seconds", phases[0]},
      {"send_staging_including_local_copy_seconds", phases[1]},
      {"receive_staging_seconds", phases[2]},
      {"mpi_wait_and_send_seconds", phases[3]},
      {"boundary_unpack_seconds", phases[4]},
      {"profile_warmup_steps", options.profile ? 20 : 0},
      {"profile_measured_steps",
       options.profile ? r.step - initial_step - 20 : r.step - initial_step},
      {"transport", "host-staging"},
      {"boundary_flux_integral", budget}};
  std::cout << "TRANSPORT rank=" << mesh.rank
            << " d2h_bytes=" << boundary.d2h_bytes
            << " h2d_bytes=" << boundary.h2d_bytes
            << " messages=" << boundary.messages << "\n";
  if (mesh.rank == 0) {
    std::ofstream f(options.dir + "/summary.json");
    f << summary.dump(2) << "\n";
    std::cout << "RUN FINISHED steps=" << r.step
              << " time=" << std::setprecision(17) << r.time
              << " backend=" << Kokkos::DefaultExecutionSpace::name()
              << " retry=" << r.retries << " min_rho=" << stats.rho
              << " min_p=" << stats.p << " wall_seconds=" << times[3] << "\n";
  }
}
} // namespace map
