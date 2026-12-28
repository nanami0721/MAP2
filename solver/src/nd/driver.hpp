#pragma once
#include "nd/deep_diagnostics.hpp"
#include "nd/deep_seed.hpp"
#include "nd/exchange.hpp"
#include "nd/initialize.hpp"
#include "nd/io.hpp"
#include "nd/radiation.hpp"
#include "nd/solar_diagnostics.hpp"
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>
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
struct TimedPhase {
  Kokkos::Profiling::ScopedRegion region;
  double &seconds;
  double start = MPI_Wtime();

  TimedPhase(const char *label, double &total) : region(label), seconds(total) {}
  ~TimedPhase() { seconds += MPI_Wtime() - start; }
};

inline void run(const RunOptions &request) {
  RunOptions o = request;
  double launch = MPI_Wtime();
  Mesh m(read_config(o.input));
  const bool derive_seed = m.c.deep_seed_ratio > 0;
  if (derive_seed && (o.restart.empty() || o.no_output))
    throw std::runtime_error("deep_seed_ratio requires --restart and enabled checkpoint output");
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
  if (m.g.deep)
    initialize_deep_forcing(m);
  Clock r;
  if (!o.restart.empty())
    r = restore(m, o.restart);
  Exchange halo(m, true), shared(m, false);
  halo.fill(0);
  Stats stats = statistics(m, 0);
  if (!valid(stats, m.g))
    throw std::runtime_error("illegal initial/restored state or divB");
  if constexpr (D == 3 && V == 3) {
    if (derive_seed) {
      r.deep_seed = derive_deep_seed(m, halo, r);
      stats = statistics(m, 0);
      const double brms = std::sqrt(2. * r.deep_seed.at("magnetic_energy_mean").get<double>());
      const double scaled_div = stats.div * std::min({m.g.dx[0], m.g.dx[1], m.g.dx[2]}) / brms;
      if (!valid(stats, m.g) || !finite(scaled_div) || scaled_div > 1e-12)
        throw std::runtime_error("illegal magnetic seed state or divB");
      r.deep_seed["divB_Linf"] = stats.div;
      r.deep_seed["divB_Linf_dx_min_over_B_rms"] = scaled_div;
      std::array<double, 3> net_flux{};
      for (int a = 0; a < 3; ++a)
        net_flux[a] = stats.sum[NU + a] / (m.g.dx[a] * m.g.global[a]);
      r.deep_seed["mean_cross_section_flux"] = net_flux;
    }
  }
  Stats initial = stats;
  const bool solar = m.g.gravity != 0 && !m.g.deep;
  std::unique_ptr<DeepDiagnostics> deep;
  if (m.g.deep) {
    deep = std::make_unique<DeepDiagnostics>(m, r, o.dir);
    r.deep_budget = deep->clock_record();
    r.deep_magnetic_budget = deep->magnetic_clock_record();
  }
  SolarBudget solar_budget{}, initial_solar_budget{};
  std::array<double, 2> solar_initial{};
  std::ofstream solar_steps;
  if (solar) {
    solar_initial = solar_state_measure(m);
    if (!r.solar_budget.is_null()) {
      for (size_t i = 0; i < solar_budget.size(); ++i) {
        const double value = r.solar_budget.at(solar_budget_names[i]);
        if (!finite(value))
          throw std::runtime_error("nonfinite solar checkpoint budget");
        solar_budget[i] = value;
      }
    }
    initial_solar_budget = solar_budget;
    r.solar_budget = solar_budget_record(solar_budget);
    int failed = 0;
    if (m.rank == 0) {
      solar_steps.open(o.dir + "/solar_steps.jsonl");
      failed = !solar_steps;
    }
    MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (failed)
      throw std::runtime_error("cannot open solar stage ledger");
  }
  std::unique_ptr<RadiationDriver> radiation;
  if(m.c.radiation)radiation=std::make_unique<RadiationDriver>(m,o.dir);
  bool thermal_only=m.c.radiation && m.c.radiation_mode=="thermal_only";
  CoupledEnergyWorkspace radiation_energy;
  if(radiation)
    radiation_energy=CoupledEnergyWorkspace(radiation->energy_workspace_extent());
  double radiation_source_budget=0,radiation_boundary_budget=0,
         radiation_absolute_source_budget=0,radiation_absolute_boundary_budget=0;
  if(radiation) {
    if(!r.radiation_budget.is_null()) {
      radiation_source_budget=r.radiation_budget.at("source_cgs");
      radiation_absolute_source_budget=r.radiation_budget.at("absolute_source_cgs");
      radiation_boundary_budget=r.radiation_budget.at("boundary_cgs");
      radiation_absolute_boundary_budget=r.radiation_budget.at("absolute_boundary_cgs");
    } else r.radiation_budget={{"source_cgs",0.},{"absolute_source_cgs",0.},
                              {"boundary_cgs",0.},{"absolute_boundary_cgs",0.}};
  }
  const bool hybrid_radiation = m.c.radiation_hybrid_cut_cells > 0;
  double sc_defect_integral = 0, absolute_sc_defect_integral = 0;
  if (hybrid_radiation) {
    sc_defect_integral = r.radiation_budget.value("sc_defect_cgs", 0.);
    absolute_sc_defect_integral = r.radiation_budget.value("absolute_sc_defect_cgs", 0.);
    r.radiation_budget["sc_defect_cgs"] = sc_defect_integral;
    r.radiation_budget["absolute_sc_defect_cgs"] = absolute_sc_defect_integral;
  }
  const double initial_sc_defect_integral = sc_defect_integral;
  double initial_radiation_source_budget=radiation_source_budget;
  bool audit_radiation_rollback=std::getenv("MAP_RT_AUDIT_ROLLBACK")!=nullptr;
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
  Kokkos::View<long long *> flags("flux_flags", 7);
  long long reconstruction = 0, pure_radiation_timestep_rejections=0,
            other_step_rejections=0, accepted_fluid_safety_steps=0;
  std::array<long long, 4> fallback_causes{};
  long long hlld_pressure_rejections = 0;
  bool injected = false;
  // Record host dispatch time and existing synchronizations without inserting
  // fences. Device kernel and copy durations come from the backend timeline.
  struct {
    double radiation_evaluate = 0, radiation_apply = 0, fluid_flux_ct = 0,
           fluid_update = 0, state_checks = 0;
  } phases;
  double initial_seconds = MPI_Wtime() - launch, start = MPI_Wtime(),
         compute = 0, output_seconds = 0, accepted_attempt_seconds=0, rejected_attempt_seconds=0;
  long long startstep = r.step, lastsample = -1;
  std::array<double, NU> budget{};
  std::ofstream radiation_steps;
  bool scalar_radiation_trace=!o.benchmark_quiet;
  if(radiation) {
    int bad=0;
    if(m.rank==0&&scalar_radiation_trace) {
      radiation_steps.open(o.dir+"/radiation_steps.jsonl");bad=!radiation_steps;
    }
    MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if(bad)throw std::runtime_error("fatal coordinated radiation ledger open failure");
  }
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
           "total,retry_count_total,energy_correction_count";
    if (!r.deep_seed.is_null())
      csv << ",B_face_max,divB_weak_normalized";
    csv << '\n' << std::setprecision(17);
  }
  auto record = [&]() {
    if (deep)
      deep->record(r, lastsample < 0);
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
          << ",0";
      if (!r.deep_seed.is_null())
        csv << ',' << stats.bface_max << ',' << normalized_weak_field_div(stats, m.g);
      csv << '\n';
      csv.flush();
    }
    lastsample = r.step;
  };

  // An event and the max_steps snapshot can publish the same accepted state.
  // Share its diagnostics and exclusive audit across both output directories.
  long long last_radiation_output_step = -1, last_solar_profile_step = -1;
  auto publish_state = [&](int event) {
    const Kokkos::Profiling::ScopedRegion region("MAP endpoint diagnostics and I/O");
    if (radiation && last_radiation_output_step != r.step) {
      radiation->refresh_output(r.step);
      last_radiation_output_step = r.step;
    }
    if (solar && last_solar_profile_step != r.step) {
      write_solar_profile(m, fs::path(o.dir), r.step);
      last_solar_profile_step = r.step;
    }
    publish(m, o.dir, event, r, !o.no_vtk);
  };

  if (o.restart.empty() && r.next < int(m.c.outputs.size()) &&
      near(m.c.outputs[r.next], r.time)) {
    int ev = r.next++;
    if (!o.no_output) {
      publish_state(ev);
    }
  }
  if (derive_seed)
    publish_state(r.next - 1);
  record();
  while (r.time < m.c.end && !near(r.time, m.c.end) &&
         (m.c.steps < 0 || r.step < m.c.steps)) {
    if (o.profile && r.step - startstep == 20) {
      Kokkos::fence();
      MPI_Barrier(MPI_COMM_WORLD);
      start = MPI_Wtime();
      compute = output_seconds = accepted_attempt_seconds = rejected_attempt_seconds = 0;
      phases = {};
      halo.seconds = shared.seconds = 0;
      if(radiation)radiation->reset_performance();
    }
    double dt = std::min(thermal_only?INFINITY:m.c.cfl / stats.lambda, m.c.end - r.time);
    if(m.c.radiation_fixed_dt>0)dt=std::min(dt,m.c.radiation_fixed_dt);
    if (r.next < int(m.c.outputs.size()))
      dt = std::min(dt, m.c.outputs[r.next] - r.time);
    if (!finite(dt) || dt <= 0)
      throw std::runtime_error("invalid clipped timestep");
    int retry = o.control_retry && r.step == 0 ? 1 : 0;
    if (retry)
      dt *= .5;
    bool fluid_safety_retry=retry>0;
    std::string before;
    if (o.inject_rank >= 0 || (radiation && audit_radiation_rollback))
      before = accepted_hash(m);
    auto write_rollback_proof = [&](const std::string &prefix) {
      std::string after = accepted_hash(m);
      int changed = before != after;
      MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      auto proof = gather({{"rank", m.rank}, {"before_sha256", before},
                           {"after_sha256", after}, {"changed_global", changed},
                           {"fields", fields(m.g.magnetic)},
                           {"accepted_step",r.step},{"accepted_time",r.time},
                           {"radiation_cumulative_budget",r.radiation_budget},
                           {"solar_cumulative_budget",r.solar_budget},
                           {"deep_cumulative_budget",r.deep_budget},
                           {"deep_magnetic_budget",r.deep_magnetic_budget}},m.size);
      std::string error;
      if(m.rank==0)try {
        write_json(fs::path(o.dir)/(prefix+"_step_"+std::to_string(r.step)+
                   "_attempt_"+std::to_string(retry)+".json"),proof);
      }catch(const std::exception &e){error=e.what();}
      rt::distributed::coordinated(MPI_COMM_WORLD,error);
      if(changed)throw std::runtime_error("accepted state changed on rejection");
    };
    double begun = MPI_Wtime();
    for (;;) {
      radiation_energy.invalidate(); // No prior step/rejected attempt may leak.
      if (deep)
        deep->begin_attempt();
      double attempt_begun=MPI_Wtime();
      Kokkos::deep_copy(flags, 0LL);
      bool failed = false, timestep_only_rejection=false;
      Stats check;
      std::array<double, NU> attempt_budget{};
      double attempt_radiation[6]{};
      SolarBudget attempt_solar{};
      Json solar_stages = Json::array();
      Json radiation_stages=Json::array();
      for (int stage = 0; stage < 2; ++stage) {
        RadiationRhs radiation_rhs;
        if(radiation) {
          std::string radiation_error;
          bool local_timestep_only=false;
          try {
            const TimedPhase phase("MAP radiation evaluate", phases.radiation_evaluate);
            radiation_rhs=radiation->evaluate(stage,r.step,retry,stage);
            if (stage == 0) {
              const double guard = solar && m.c.radiation_fixed_dt == 0.
                  ? Config::solar_radiation_predictor_headroom : 1.;
              dt = std::min(dt, guard * radiation_rhs.timestep);
            }
            else if(dt>radiation_rhs.timestep*(1+1e-12)) {
              radiation_error="radiation_stage2_timestep_violation";
              local_timestep_only=true;
            }
          } catch(const std::exception &error) {radiation_error=error.what();}
          // Class 2 dominates class 1 across all ranks: only a globally pure
          // stage-2 bound rejection can preserve the high-order fluid path.
          int radiation_failure_class=radiation_error.empty()?0:
            local_timestep_only?1:2;
          MPI_Allreduce(MPI_IN_PLACE,&radiation_failure_class,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
          if(radiation_failure_class) {
            failed=true;timestep_only_rejection=radiation_failure_class==1;
            if(m.rank==0)write_json(fs::path(o.dir)/("radiation_failure_step_"+std::to_string(r.step)+
              "_attempt_"+std::to_string(retry)+".json"),{{"stage",stage},{"attempt",retry},
              {"global_rejection_class",timestep_only_rejection?"pure_radiation_stage2_timestep":"requires_safety_retry"},
              {"fluid_safety_retry_before_rejection",fluid_safety_retry},
              {"dt",dt},{"recomputed_timestep_limit_solver",std::isfinite(radiation_rhs.timestep)?Json(radiation_rhs.timestep):Json(nullptr)},
              {"error",radiation_error.empty()?"failure_on_other_rank":radiation_error},
              {"injection_rank",std::getenv("MAP_RADIATION_FAIL_RANK")?std::getenv("MAP_RADIATION_FAIL_RANK"):"none"},
              {"injection_kind",std::getenv("MAP_RADIATION_FAIL_KIND")?std::getenv("MAP_RADIATION_FAIL_KIND"):"none"}});
            break;
          }
          radiation_stages.push_back({{"stage",stage},{"state_version",radiation_rhs.state_version},
            {"attempt",retry},{"timestep_limit_solver",std::isfinite(radiation_rhs.timestep)?Json(radiation_rhs.timestep):Json(nullptr)},
            {"volume_source_cgs",radiation_rhs.volume_source},{"absolute_source_cgs",radiation_rhs.absolute_source},
            {"boundary_flux_cgs",radiation_rhs.boundary_flux},{"absolute_boundary_flux_cgs",radiation_rhs.absolute_boundary_flux}});
          if (radiation_rhs.hybrid)
            radiation_stages.back()["hybrid"] = radiation_rhs.hybrid_budget();
          double weight=.5*dt*m.g.eos.units().time();
          attempt_radiation[0]+=weight*radiation_rhs.volume_source;
          attempt_radiation[1]+=weight*radiation_rhs.absolute_source;
          attempt_radiation[2]+=weight*radiation_rhs.boundary_flux;
          attempt_radiation[3]+=weight*radiation_rhs.absolute_boundary_flux;
          if (radiation_rhs.hybrid) {
            attempt_radiation[4] += weight * radiation_rhs.hybrid->correction_source;
            attempt_radiation[5] += weight * radiation_rhs.hybrid->absolute_correction;
          }
        }
        const bool shift_lower_pressure = m.g.lower_pressure_target > 0. && !m.g.uniform_lower_pressure;
        if (!thermal_only) {
          const TimedPhase phase("MAP fluid reconstruction, flux and CT EMF", phases.fluid_flux_ct);
          if (shift_lower_pressure) {
            for (auto &p : m.packs)
              reconstruct(p.d, stage, m.g, fluid_safety_retry);
            m.g.lower_pressure_shift = lower_pressure_shift(m, stage);
          }
          for (auto &p : m.packs) {
            if (!shift_lower_pressure)
              reconstruct(p.d, stage, m.g, fluid_safety_retry);
            face_flux(p.d, stage, m.g, fluid_safety_retry, flags,
                      o.inject_reconstruction && r.step == 0 && stage == 0 &&
                          m.rank == 0);
            edges(p.d, stage, m.g, fluid_safety_retry, flags);
          }
        }
        if(!thermal_only)shared.fill(stage);
        if (deep)
          deep->measure_stage(stage, .5 * dt);
        auto flux = thermal_only?std::array<double,NU>{}:physical_flux(m);
        if (solar) {
          auto current = solar_stage_budget(m, stage);
          const double power = m.g.eos.units().volumetric_heating() *
                               std::pow(m.c.unit_length, D);
          current[solar_radiation_lower] = radiation_rhs.lower_boundary_flux / power;
          current[solar_radiation_upper] = radiation_rhs.upper_boundary_flux / power;
          current[solar_radiation_heating] = radiation_rhs.volume_source / power;
          auto row = solar_budget_record(current);
          row["stage"] = stage;
          solar_stages.push_back(row);
          for (size_t i = 0; i < current.size(); ++i)
            attempt_solar[i] += .5 * dt * current[i];
        }
        if(radiation) {
          radiation_stages.back()["fluid_boundary_flux_solver"]=flux[EN];
          try {radiation->write_fluid_audit(stage,r.step,retry,thermal_only,fluid_safety_retry);}
          catch(const std::exception &error) {
            failed=true;
            if(m.rank==0)write_json(fs::path(o.dir)/("radiation_fluid_output_failure_step_"+std::to_string(r.step)+
               "_attempt_"+std::to_string(retry)+".json"),{{"stage",stage},{"attempt",retry},{"error",error.what()}});
            break;
          }
        }
        for (int v = 0; v < NU; ++v)
          attempt_budget[v] += .5 * dt * flux[v];
        if (!thermal_only) {
          const TimedPhase phase("MAP fluid and CT update", phases.fluid_update);
          for (auto &p : m.packs)
            update(p.d, stage, m.g, dt);
        }
        if (radiation) {
          const TimedPhase phase("MAP radiation apply", phases.radiation_apply);
          radiation->apply(radiation_rhs, stage, dt, thermal_only, radiation_energy);
        }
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
        {
          const TimedPhase phase("MAP fluid EOS and state checks", phases.state_checks);
          check = statistics(m, stage + 1, stage == 1,
                             stage == 1 && !o.benchmark_quiet);
        }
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
      std::array<long long, 6> counts{h(0), h(2), h(3), h(4), h(5), h(6)};
      MPI_Allreduce(MPI_IN_PLACE, counts.data(), counts.size(), MPI_LONG_LONG, MPI_SUM,
                    MPI_COMM_WORLD);
      reconstruction += counts[0];
      for (int k = 0; k < 4; ++k)
        fallback_causes[k] += counts[1 + k];
      hlld_pressure_rejections += counts[5];
      if(radiation&&failed)radiation->finalize_attempt(r.step,retry,false);
      if (!failed) {
        double actual_energy_change=0;
        if(radiation&&scalar_radiation_trace) {
          for(auto &pack:m.packs) {
            auto p=pack.d;auto grid=m.g;double change=0;
            Kokkos::parallel_reduce("actual_candidate_minus_accepted_energy",p.count*grid.cells(),
              KOKKOS_LAMBDA(int t,double &sum) {
                int b=t/grid.cells(),x[3];coord(t%grid.cells(),grid.n,x);
                sum+=(at(p.u[2],b,EN,x)-at(p.u[0],b,EN,x))*grid.volume();
              },change);
            actual_energy_change+=change;
          }
          MPI_Allreduce(MPI_IN_PLACE,&actual_energy_change,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        }
        int ledger_failure=0;
        if(radiation && scalar_radiation_trace && m.rank==0) {
          double scale=m.g.eos.units().pressure()*std::pow(m.c.unit_length,D);
          Json step_record={{"step",r.step+1},{"time_start",r.time},{"time_end",r.time+dt},
            {"dt_solver",dt},{"dt_seconds",dt*m.g.eos.units().time()},
            {"requested_fixed_dt",m.c.radiation_fixed_dt},{"attempt",retry},
            {"fluid_reconstruction_mode",thermal_only?"not_applicable_thermal":fluid_safety_retry?"first_order_safety_retry":"mc_plm"},
            {"gas_delta_cgs",actual_energy_change*scale},
            {"fluid_boundary_integral_solver",attempt_budget[EN]},
            {"source_integral_cgs",attempt_radiation[0]},
            {"boundary_integral_cgs",attempt_radiation[2]},
            {"stages",radiation_stages}};
          if (hybrid_radiation) {
            step_record["sc_defect_integral_cgs"] = attempt_radiation[4];
            step_record["absolute_sc_defect_integral_cgs"] = attempt_radiation[5];
            step_record["merged_flux_closure_cgs"] =
                attempt_radiation[0] + attempt_radiation[2] - attempt_radiation[4];
          }
          radiation_steps<<step_record.dump()<<'\n';
          if(const char *fail=std::getenv("MAP_RADIATION_FAIL_STEP_LOG"))
            if(r.step==std::atoll(fail))radiation_steps.setstate(std::ios::badbit);
          radiation_steps.flush();ledger_failure=!radiation_steps;
        }
        if(radiation&&scalar_radiation_trace) {
          MPI_Allreduce(MPI_IN_PLACE,&ledger_failure,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
          if(ledger_failure) {
            radiation->finalize_attempt(r.step,retry,false);
            if(o.inject_rank>=0||audit_radiation_rollback)
              write_rollback_proof("fatal_ledger_rollback");
            throw std::runtime_error("fatal coordinated radiation step ledger write/flush failure; accepted state not committed");
          }
        }
        if (solar) {
          if (m.rank == 0) {
            solar_steps << Json({{"step", r.step + 1}, {"time_start", r.time},
              {"dt_solver", dt}, {"attempt", retry}, {"rate_units", "solver"},
              {"stages", solar_stages}, {"integrals", solar_budget_record(attempt_solar)}}).dump()
              << '\n';
            solar_steps.flush();
            ledger_failure = !solar_steps;
          }
          MPI_Bcast(&ledger_failure, 1, MPI_INT, 0, MPI_COMM_WORLD);
          if (ledger_failure) {
            if (radiation)
              radiation->finalize_attempt(r.step, retry, false);
            if (!before.empty())
              write_rollback_proof("fatal_solar_ledger_rollback");
            throw std::runtime_error("solar stage ledger write failed; accepted state unchanged");
          }
        }
        if(radiation)radiation->finalize_attempt(r.step,retry,true);
        if (deep) {
          deep->accept_attempt(dt);
          r.deep_budget = deep->clock_record();
          r.deep_magnetic_budget = deep->magnetic_clock_record();
        }
        m.commit();
        if (solar) {
          for (size_t i = 0; i < solar_budget.size(); ++i)
            solar_budget[i] += attempt_solar[i];
          r.solar_budget = solar_budget_record(solar_budget);
        }
        accepted_attempt_seconds+=MPI_Wtime()-attempt_begun;
        if(!thermal_only&&fluid_safety_retry)++accepted_fluid_safety_steps;
        for (int v = 0; v < NU; ++v)budget[v] += attempt_budget[v];
        stats = check;
        radiation_source_budget+=attempt_radiation[0];
        radiation_absolute_source_budget+=attempt_radiation[1];
        radiation_boundary_budget+=attempt_radiation[2];
        radiation_absolute_boundary_budget+=attempt_radiation[3];
        if(radiation)r.radiation_budget={{"source_cgs",radiation_source_budget},
          {"absolute_source_cgs",radiation_absolute_source_budget},
          {"boundary_cgs",radiation_boundary_budget},
          {"absolute_boundary_cgs",radiation_absolute_boundary_budget}};
        if (hybrid_radiation) {
          sc_defect_integral += attempt_radiation[4];
          absolute_sc_defect_integral += attempt_radiation[5];
          r.radiation_budget["sc_defect_cgs"] = sc_defect_integral;
          r.radiation_budget["absolute_sc_defect_cgs"] = absolute_sc_defect_integral;
        }
        break;
      }
      if (o.inject_rank >= 0 || (radiation && audit_radiation_rollback))
        write_rollback_proof("rollback");
      rejected_attempt_seconds+=MPI_Wtime()-attempt_begun;
      if(timestep_only_rejection)++pure_radiation_timestep_rejections;
      else {++other_step_rejections;fluid_safety_retry=true;}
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
      publish_state(event);
      output_seconds += MPI_Wtime() - t;
    }
  }
  if (m.c.steps >= 0 && r.step == m.c.steps && !near(r.time, m.c.end) &&
      !o.no_output) {
    publish_state(-1);
  }
  if (o.profile && r.step - startstep <= 20)
    throw std::runtime_error("profile requires >20 newly accepted steps");
  Kokkos::fence();
  if(radiation && m.rank==0) {
    Json radiation_summary={{"source_cgs",radiation_source_budget},{"boundary_cgs",radiation_boundary_budget},
     {"absolute_source_cgs",radiation_absolute_source_budget},
     {"absolute_boundary_cgs",radiation_absolute_boundary_budget},
     {"physical_defect_cgs",radiation_source_budget+radiation_boundary_budget},
     {"energy_units",D==1?"erg cm^-2":D==2?"erg cm^-1":"erg"},
     {"time",r.time},{"accepted_steps",r.step},{"rejected_attempts",r.rejected}};
    if (hybrid_radiation) {
      radiation_summary["sc_defect_cgs"] = sc_defect_integral;
      radiation_summary["absolute_sc_defect_cgs"] = absolute_sc_defect_integral;
      radiation_summary["merged_flux_closure_cgs"] =
          radiation_source_budget + radiation_boundary_budget - sc_defect_integral;
    }
    write_json(fs::path(o.dir)/"radiation_budget.json", radiation_summary);
  }
  double elapsed = MPI_Wtime() - start;
  stats = statistics(m, 0);
  if (!valid(stats, m.g))
    throw std::runtime_error("invalid endpoint");
  if (lastsample != r.step)
    record();
  double times[5] = {elapsed, compute, output_seconds,accepted_attempt_seconds,rejected_attempt_seconds};
  MPI_Allreduce(MPI_IN_PLACE, times, 5, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  std::vector<double> residual(m.g.magnetic ? NU : NE);
  for (size_t v = 0; v < residual.size(); ++v)
    residual[v] = stats.sum[v] - initial.sum[v] + budget[v];
  double radiation_source_solver=(radiation_source_budget-initial_radiation_source_budget)/
    (m.g.eos.units().pressure()*std::pow(m.c.unit_length,D));
  if(radiation)residual[EN]-=radiation_source_solver;
  if (deep)
    deep->finish(residual, r);
  if (solar) {
    const auto final = solar_state_measure(m);
    SolarBudget segment{};
    for (size_t i = 0; i < segment.size(); ++i)
      segment[i] = solar_budget[i] - initial_solar_budget[i];
    const double gas_change = stats.sum[EN] - initial.sum[EN];
    const double potential_change = final[0] - solar_initial[0];
    const double fluid_boundary = segment[solar_energy_lower] + segment[solar_energy_upper];
    const double potential_boundary = segment[solar_potential_lower] + segment[solar_potential_upper];
    const double radiative_boundary = segment[solar_radiation_lower] + segment[solar_radiation_upper];
    const double heating = segment[solar_radiation_heating];
    const double gas_residual = gas_change + fluid_boundary - heating - segment[solar_gravity_work];
    const double potential_residual = potential_change + potential_boundary + segment[solar_gravity_work];
    residual[EN] = gas_residual;
    residual[MOM + Grid::vertical] -= segment[solar_gravity_force];
    std::string error;
    if (m.rank == 0) try {
      Json solar_summary={{"budget_units", "solver"}, {"segment", solar_budget_record(segment)},
         {"cumulative", r.solar_budget}, {"gas_energy_change", gas_change},
         {"potential_energy_change", potential_change},
         {"max_vertical_velocity_cm_s", final[1] * m.c.unit_velocity},
         {"mass_residual", residual[RHO]}, {"gas_energy_residual", gas_residual},
         {"potential_residual", potential_residual},
         {"gas_plus_potential_source_residual", gas_residual + potential_residual},
         {"radiation_heating_plus_boundary", heating + radiative_boundary},
         {"gas_plus_potential_boundary_residual",
          gas_change + potential_change + fluid_boundary + potential_boundary + radiative_boundary}};
      if (hybrid_radiation) {
        const double energy_scale = m.g.eos.units().pressure()*std::pow(m.c.unit_length,D);
        const double correction = (sc_defect_integral - initial_sc_defect_integral) / energy_scale;
        solar_summary["hybrid_sc_defect"] = correction;
        solar_summary["gas_plus_potential_boundary_after_sc_defect"] =
            gas_change + potential_change + fluid_boundary + potential_boundary + radiative_boundary - correction;
      }
      write_json(fs::path(o.dir) / "solar_budget.json", solar_summary);
    } catch (const std::exception &e) { error = e.what(); }
    rt::distributed::coordinated(MPI_COMM_WORLD, error);
  }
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
  Json radiation_performance=radiation?gather(radiation->performance_record(),m.size):Json(nullptr);
  const Json timings = gather({{"rank", m.rank},
      {"radiation_evaluate", phases.radiation_evaluate},
      {"radiation_apply", phases.radiation_apply},
      {"fluid_reconstruction_flux_ct", phases.fluid_flux_ct},
      {"fluid_ct_update", phases.fluid_update},
      {"state_checks", phases.state_checks}}, m.size);
  struct rusage usage{};
  getrusage(RUSAGE_SELF,&usage);
  long long peak_bytes=usage.ru_maxrss;
#ifndef __APPLE__
  peak_bytes*=1024;
#endif
  Json peak_memory=gather({{"rank",m.rank},{"peak_process_memory_bytes",peak_bytes}},m.size);
  if (m.rank == 0) {
    Json summary = {{"schema_version", m.g.deep ? 6 : m.c.radiation ? 5 : 4},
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
         {"opacity_table_locator",m.c.opacity_table.empty()?Json(nullptr):Json(m.c.opacity_table)},
         {"fields", fields(m.g.magnetic)},
         {"nstep", r.step},
         {"time", r.time},
         {"new_accepted_steps", r.step - startstep},
         {"timed_steps", r.step - startstep - (o.profile ? 20 : 0)},
         {"initialization_seconds", initial_seconds},
         {"loop_seconds", times[0]},
         {"compute_seconds", times[1]},
         {"accepted_attempt_seconds",times[3]},{"rejected_attempt_seconds",times[4]},
         {"rejected_attempt_time_fraction",(times[3]+times[4])>0?times[4]/(times[3]+times[4]):0.},
         {"io_seconds", times[2]},
         {"host_phase_seconds_by_rank", timings},
         {"radiation_performance_by_rank",radiation_performance},
         {"radiation_energy_workspace",{{"owner","driver run()"},
           {"bytes_local_rank",radiation_energy.bytes()},
           {"lifetime","run-local; overwritten every first-stage/retry; invalidated after corrector"},
           {"checkpointed",false},{"physical_state",false}}},
         {"peak_process_memory_by_rank",peak_memory},
         {"min_rho", stats.rho},
         {"min_p", stats.p},
         {"initial_divB_Linf", initial.div},
         {"final_divB_Linf", stats.div},
         {"boundary_divB_Linf", stats.boundary_div},
         {"max_thermal_condition", stats.chi},
         {"thermal_condition_definition",
          "(kinetic+magnetic energy density)*abs(dp/d(rho_e)|rho)/p"},
         {"boundary_flux_budget", budget},
         {"radiation_source_budget_solver",radiation_source_solver},
         {"radiation_cumulative_budget",r.radiation_budget},
         {"radiation_audit_mode",m.c.radiation_audit},
         {"radiation_scalar_trace",scalar_radiation_trace?"accepted_steps":"off_benchmark_quiet"},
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
         {"pure_radiation_timestep_rejections",pure_radiation_timestep_rejections},
         {"other_step_rejections",other_step_rejections},
         {"accepted_fluid_safety_steps",accepted_fluid_safety_steps},
         {"retry_count", r.retries},
         {"reconstruction_fallback_count", reconstruction},
         {"eos_riemann_fallback_counts",
          {{"inadmissible_PVRS_estimate", fallback_causes[0]},
           {"HLLD_star_or_degeneracy", fallback_causes[1]},
           {"HLLC_star_or_degeneracy", fallback_causes[2]},
           {"first_order_retry_HLLE", fallback_causes[3]}}},
         {"hlld_star_pressure_rejections", hlld_pressure_rejections},
         {"energy_correction_count", 0},
         {"memory", memory},
         {"origin", r.origin},
         {"restart_parent", r.restart_parent}};
    if (!r.deep_seed.is_null()) {
      summary["deep_seed"] = r.deep_seed;
      summary["initial_divB_weak_normalized"] = normalized_weak_field_div(initial, m.g);
      summary["final_divB_weak_normalized"] = normalized_weak_field_div(stats, m.g);
    }
    write_json(fs::path(o.dir) / "run_summary.json", summary);
    std::cout << D << "D" << V << "V RUN FINISHED steps=" << r.step
              << " time=" << r.time << " min_p=" << stats.p
              << " divB=" << stats.div << "\n";
  }
}
} // namespace map::nd
