#include "driver/diagnostics.hpp"
#include "problems/initialize.hpp"
#include <iostream>
#include <limits>
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    map::Config c; c.nx = c.ny = c.bx = c.by = 4; c.packs = 3;
    map::Mesh m(c); map::initialize(m);
    auto clean = map::diagnose(m, 0, false);
    bad += clean.invalid != 0 || !(clean.rho > 0) || !(clean.p > 0) || !(clean.lambda > 0);
    auto stage1 = map::diagnose(m, 0, false, false);
    bad += stage1.invalid != 0 || stage1.lambda != 0;
    for (int mode = 0; mode < 5; ++mode) {
      map::initialize(m);
      for (auto &pack : m.packs) {
        if (pack.blocks.empty()) continue;
        map::Accessor u{pack.un};
        double nan = std::numeric_limits<double>::quiet_NaN();
        double inf = std::numeric_limits<double>::infinity();
        Kokkos::parallel_for("corrupt_test_state", 1, KOKKOS_LAMBDA(int) {
          if (mode == 0) u(0, 0, 0, 0) = nan;
          if (mode == 1) u(0, 1, 0, 0) = inf;
          if (mode == 2) u(0, 4, 0, 0) = -1;
          if (mode == 3) u(0, 0, 0, 0) = -1;
          if (mode == 4) { u(0, 0, 0, 0) = 1e-10; u(0, 1, 0, 0) = 0;
            u(0, 2, 0, 0) = 0; u(0, 3, 0, 0) = 0; u(0, 4, 0, 0) = 1e308; }
        });
      }
      auto d = map::diagnose(m, 0, false);
      if (mode < 4) bad += d.invalid != 1;
      else bad += d.invalid != 0 || std::isfinite(d.lambda);
      if (mode == 2) bad += !(d.p < 0);
      if (mode == 3) bad += d.rho != -1;
    }
  }
  int total = 0; MPI_Allreduce(&bad, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == 0) std::cout << "STATISTICS_TEST " << (total ? "FAIL" : "PASS")
    << " bad=" << total << " (NaN/Inf/negative/CFL overflow/empty rank/empty Pack)\n";
  Kokkos::finalize(); MPI_Finalize(); return total ? 1 : 0;
}
