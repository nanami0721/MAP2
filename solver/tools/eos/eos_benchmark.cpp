#include "eos/load_table.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "table SHA256 required\n";
    return 2;
  }
  Kokkos::initialize();
  int result = 0;
  try {
    auto owner = map::load_solar_table(argv[1], argv[2]);
    map::GeneralEos eos;
    eos.kind = 2;
    eos.table = owner.views;
    constexpr int n = 512, repeats = 2048;
    Kokkos::View<double *[3]> samples("benchmark_samples", n);
    auto host = Kokkos::create_mirror_view(samples);
    // Deterministic equal-index strata over all admitted Cartesian cells.
    // Invalid physical states are excluded by the frozen mask, not timed as
    // cheap failed queries or silently substituted after timing starts.
    auto valid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                     owner.views.valid);
    auto logrho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                      owner.views.logrho);
    auto logT = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                    owner.views.logT);
    size_t total = 0;
    for (size_t i = 0; i + 1 < valid.extent(0); ++i)
      for (size_t j = 0; j + 1 < valid.extent(1); ++j)
        total += valid(i, j) && valid(i + 1, j) && valid(i, j + 1) &&
                 valid(i + 1, j + 1);
    if (total < n)
      throw std::runtime_error("benchmark requires 512 valid cells");
    size_t ordinal = 0;
    int sample = 0;
    for (size_t ir = 0; ir + 1 < valid.extent(0) && sample < n; ++ir)
      for (size_t jt = 0; jt + 1 < valid.extent(1) && sample < n; ++jt) {
        if (!(valid(ir, jt) && valid(ir + 1, jt) && valid(ir, jt + 1) &&
              valid(ir + 1, jt + 1)))
          continue;
        size_t target = (size_t(2 * sample + 1) * total) / (2 * n);
        if (ordinal++ != target)
          continue;
        int i = sample++;
        double fraction = .13 + .74 * (i % 17) / 16.;
        double rho = std::exp((1 - fraction) * logrho(ir) +
                              fraction * logrho(ir + 1)),
               T = std::exp(fraction * logT(jt) +
                            (1 - fraction) * logT(jt + 1));
        auto q = eos.from_rho_T(rho, T);
        if (q.status != map::GeneralStatus::ok)
          throw std::runtime_error(
              "benchmark sample outside validated table domain");
        host(i, 0) = rho;
        host(i, 1) = q.e;
        host(i, 2) = q.p;
      }
    Kokkos::deep_copy(samples, host);
    Kokkos::View<long long *> histogram("inverse_iterations", 97),
        failures("query_failures", 1);
    Kokkos::deep_copy(histogram, 0LL);
    Kokkos::deep_copy(failures, 0LL);
    Kokkos::fence();
    auto start = std::chrono::steady_clock::now();
    Kokkos::parallel_for(
        "EOS_rho_e_p_throughput", n * repeats, KOKKOS_LAMBDA(int index) {
          int i = index % n;
          auto q = index % 2 ? eos.from_rho_e(samples(i, 0), samples(i, 1))
                             : eos.from_rho_p(samples(i, 0), samples(i, 2));
          if (q.status != map::GeneralStatus::ok)
            Kokkos::atomic_add(&failures(0), 1LL);
          else
            Kokkos::atomic_add(&histogram(q.iterations), 1LL);
        });
    Kokkos::fence();
    double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    auto hist =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, histogram);
    auto fail =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, failures);
    nlohmann::json distribution = nlohmann::json::object();
    for (int i = 0; i < 97; ++i)
      if (hist(i))
        distribution[std::to_string(i)] = hist(i);
    std::cout
        << nlohmann::json{{"queries", n * repeats},
                          {"seconds", seconds},
                          {"queries_per_second", n * repeats / seconds},
                          {"iteration_histogram", distribution},
                          {"failures", fail(0)},
                          {"backend", Kokkos::DefaultExecutionSpace::name()},
                          {"sampling", "512 offcenter strata over all valid "
                                       "cells in rho-major order"},
                          {"valid_cells", total},
                          {"table_sha256", argv[2]},
                          {"timing_includes",
                           "Kokkosdispatch,fence,oneatomiccounterperquery; "
                           "excludesload/initialization"}}
               .dump(2)
        << '\n';
    result = fail(0) ? 1 : 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    result = 2;
  }
  Kokkos::finalize();
  return result;
}
