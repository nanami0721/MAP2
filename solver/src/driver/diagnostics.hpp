#pragma once
#include "eos/ideal_gas.hpp"
#include "mesh/topology.hpp"
#include <fstream>
namespace map {
struct Scalars {
  double integrals[9] = {}, rho = 1e300, p = 1e300, lambda = 0;
  long long invalid = 0;
};
// One traversal produces all mandatory stage statistics. Invalidity is an
// independent integer sum so NaN/Inf cannot disappear through min/max.
struct StageStats {
  double rho, p, lambda;
  long long invalid;
};
struct StageReduction {
  using value_type = StageStats;
  Accessor u;
  int nx, ny;
  IdealGas eos;
  double dx, dy;
  bool cfl;
  KOKKOS_INLINE_FUNCTION void init(value_type &s) const {
    s.rho = s.p = 1e300;
    s.lambda = 0;
    s.invalid = 0;
  }
  KOKKOS_INLINE_FUNCTION void join(value_type &a, const value_type &b) const {
    a.rho = mind(a.rho, b.rho);
    a.p = mind(a.p, b.p);
    a.lambda = maxd(a.lambda, b.lambda);
    a.invalid += b.invalid;
  }
  KOKKOS_INLINE_FUNCTION void operator()(int z, value_type &s) const {
    int i = z % nx, j = (z / nx) % ny, b = z / (nx * ny);
    State a;
    for (int v = 0; v < 5; ++v) a[v] = u(b, v, j, i);
    auto q = primitive(a, eos);
    bool legal = valid(q);
    s.invalid += !legal;
    if (finite(q[0])) s.rho = mind(s.rho, q[0]);
    if (finite(q[4])) s.p = mind(s.p, q[4]);
    if (cfl && legal) {
      double c = Kokkos::sqrt(eos.gamma * q[4] / q[0]);
      s.lambda = maxd(s.lambda,
          (absd(q[1]) + c) / dx + (absd(q[2]) + c) / dy);
    }
  }
};
inline Scalars diagnose(Mesh &m, int state, bool integrals, bool cfl = true, bool mandatory = true) {
  Scalars d;
  int nx = m.c.bx, ny = m.c.by;
  double dx = m.c.dx(), dy = m.c.dy(), sigma = m.c.sigma, kx = m.c.kx,
         xmin = m.c.xmin, ymin = m.c.ymin;
  IdealGas eos{m.c.gamma};
  for (auto &pack : m.packs) {
    Accessor u{state == 0 ? pack.un : state == 1 ? pack.us : pack.uc};
    int n = pack.blocks.size();
    auto starts = pack.starts;
    if (n == 0) continue; // preserve the empty-rank neutral values
    if (mandatory) {
    StageStats pack_stats;
    Kokkos::parallel_reduce("state_statistics", n * nx * ny,
        StageReduction{u, nx, ny, eos, dx, dy, cfl}, pack_stats);
    d.invalid += pack_stats.invalid;
    d.rho = std::min(d.rho, pack_stats.rho);
    d.p = std::min(d.p, pack_stats.p);
    d.lambda = std::max(d.lambda, pack_stats.lambda);
    }
    if (integrals)
      for (int v = 0; v < 9; ++v) {
        double value = 0;
        Kokkos::parallel_reduce(
            "accepted_integral", n * nx * ny,
            KOKKOS_LAMBDA(int z, double &s) {
              int i = z % nx, j = (z / nx) % ny, b = z / (nx * ny);
              if (v < 5) {
                s += u(b, v, j, i);
                return;
              }
              double rho = u(b, 0, j, i), vx = u(b, 1, j, i) / rho,
                     vy = u(b, 2, j, i) / rho;
              double x = xmin + (starts(b, 0) + i + .5) * dx,
                     y = ymin + (starts(b, 1) + j + .5) * dy;
              double cy = Kokkos::cos(6.283185307179586 * y) /
                          (6.283185307179586 * sigma),
                     w = Kokkos::exp(-cy * cy);
              if (v == 5)
                s += .5 * rho * vy * vy;
              else if (v == 6)
                s += vy * w * Kokkos::cos(kx * x);
              else if (v == 7)
                s += vy * w * Kokkos::sin(kx * x);
              else
                s += w;
            },
            value);
        d.integrals[v] += value * dx * dy;
      }
  }
  if (mandatory) {
  MPI_Allreduce(MPI_IN_PLACE, &d.invalid, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  double minima[2] = {d.rho, d.p};
  MPI_Allreduce(MPI_IN_PLACE, minima, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  d.rho = minima[0]; d.p = minima[1];
  if (cfl)
    MPI_Allreduce(MPI_IN_PLACE, &d.lambda, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
  }
  if (integrals)
    MPI_Allreduce(MPI_IN_PLACE, d.integrals, 9, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
  return d;
}
} // namespace map
