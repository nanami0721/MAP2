#include "mhd/numerics.hpp"
#include "mhd/initialize.hpp"
#include <iostream>
using namespace map;
using namespace map::mhd;
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int bad = 0, rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  {
    Config c;
    c.physics = "ideal_mhd"; c.problem = "mhd_uniform";
    c.nx = c.ny = c.bx = c.by = 4; c.packs = 3;
    MMesh m(c);
    Exchange halo(m, true);
    for (int mode = 0; mode < 9; ++mode) {
      initialize(m); halo.fill(0);
      // Only rank 0 owns the single block; other ranks/packs are empty.
      for (auto &p : m.packs) {
        if (p.blocks.empty()) continue;
        A u{p.u[0]}, bx{p.bx[0]};
        Kokkos::parallel_for("MHD_statistics_boundary_input", 1,
            KOKKOS_LAMBDA(int) {
          if (mode == 1) u(0, 4, 0, 0) = NAN;
          if (mode == 2) u(0, 0, 0, 0) = -1;
          if (mode == 3) u(0, 4, 0, 0) = -1;
          if (mode == 4) bx(0, 0, 0, 1) += 1;
          if (mode == 5) u(0, 5, 0, 0) = INFINITY;
          // All conservative/recovered values finite, fast discriminant
          // overflows. Formerly rejected by stage-1 CFL arithmetic.
          if (mode == 6 || mode == 7) {
            u(0, 0, 0, 0) = mode == 6 ? 1 : 1e-10;
            for (int v = 1; v < 4; ++v) u(0, v, 0, 0) = 0;
            u(0, 4, 0, 0) = mode == 6 ? 1e200 : 1e308;
          }
        });
      }
      // A finite wave speed but direction-rate overflow: no invalid state,
      // no new step may be accepted without the final CFL check.
      m.c.xmax = mode == 8 ? 4e-309 : 1;
      auto state = statistics<StatsMode::state_only>(m, 0, false);
      auto full = statistics(m, 0, false);
      bool state_ok = valid_state_statistics(state, m.c);
      bool full_ok = valid_cfl_statistics(full, m.c);
      bad += state.lambda != 0;
      if (mode == 0) {
        bad += !state_ok || !full_ok || !(full.lambda > 0);
        bad += state.rho != full.rho || state.p != full.p ||
               state.chi != full.chi || state.div != full.div ||
               state.bmax != full.bmax || state.boundary_div != full.boundary_div;
        // The no-CFL result is never valid for timestep selection.
        bad += valid_cfl_statistics(state, m.c);
      } else if (mode < 6) {
        bad += state_ok || full_ok;
      } else {
        bad += !state_ok || full_ok || full.invalid == 0;
        if (mode < 8) {
          Kokkos::View<long long *> flags("boundary_flux_flags", 2);
          Kokkos::deep_copy(flags, 0LL);
          halo.fill(0);
          for (auto &p : m.packs) {
            reconstruct(p, 0, c.bx, c.by, c.gamma, false);
            face_flux<0>(p, 0, c.bx, c.by, c.gamma, flags);
            face_flux<1>(p, 0, c.bx, c.by, c.gamma, flags);
          }
          auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flags);
          long long failures = h(1);
          MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_LONG_LONG, MPI_SUM,
                        MPI_COMM_WORLD);
          // Some nonfinite fast arguments are clipped inside the existing
          // HLLE branches. Do not assume every arithmetic overflow is flagged
          // immediately: exercise the update and mandatory final CFL check.
          for (auto &p : m.packs) {
            corner_emf(p, 0, c.bx, c.by, c.gamma, false, flags);
            update(p, 0, c.bx, c.by, m.c.dx(), m.c.dy(), 1e-3);
          }
          halo.fill(1);
          auto endpoint = statistics(m, 1, false);
          bad += failures == 0 && valid_cfl_statistics(endpoint, m.c);
        }
      }
      if (rank == 0)
        std::cout << "mode=" << mode << " state_ok=" << state_ok
                  << " cfl_ok=" << full_ok << " state_invalid=" << state.invalid
                  << " cfl_invalid=" << full.invalid << " chi=" << state.chi << '\n';
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) std::cout << "MHD_STATISTICS_TEST " << (bad ? "FAIL" : "PASS")
                         << " bad=" << bad << '\n';
  Kokkos::finalize(); MPI_Finalize(); return bad ? 1 : 0;
}
