#pragma once
#include "eos/ideal_gas.hpp"
#include "mesh/topology.hpp"
namespace map {
inline int problem_id(const std::string &s) {
  if (s == "uniform")
    return 0;
  if (s == "smooth_advection")
    return 1;
  if (s == "sod")
    return 2;
  if (s == "khi_periodic_smooth_v1")
    return 3;
  if (s == "diagnostic_field")
    return 4;
  if (s == "boundary_sentinel")
    return 5;
  if (s == "sod_y")
    return 6;
  throw std::runtime_error("unknown problem");
}
inline void initialize(Mesh &m) {
  auto c = m.c;
  int problem = problem_id(c.problem), nx = c.bx, ny = c.by;
  double dx = c.dx(), dy = c.dy(), xmin = c.xmin, ymin = c.ymin, a = c.a,
         sigma = c.sigma, amp = c.amp, kx = c.kx;
  IdealGas eos{c.gamma};
  for (auto &p : m.packs) {
    Kokkos::deep_copy(p.un, std::numeric_limits<double>::quiet_NaN());
    Accessor u{p.un};
    auto starts = p.starts;
    int n = p.blocks.size();
    Kokkos::parallel_for(
        "problem_initialize", n * nx * ny, KOKKOS_LAMBDA(int z) {
          int i = z % nx, j = (z / nx) % ny, b = z / (nx * ny),
              gi = starts(b, 0) + i, gj = starts(b, 1) + j;
          double x = xmin + (gi + .5) * dx, y = ymin + (gj + .5) * dy;
          State total{};
          if (problem == 5) {
            for (int v = 0; v < 5; ++v)
              total[v] = double(v) * 1e9 + gj * 1e4 + gi;
          } else if (problem == 3) {
            const double nodes[4] = {-.8611363115940526, -.3399810435848563,
                                     .3399810435848563, .8611363115940526},
                         weights[4] = {.3478548451374538, .6521451548625461,
                                       .6521451548625461, .3478548451374538};
            for (int iy = 0; iy < 4; ++iy)
              for (int ix = 0; ix < 4; ++ix) {
                double xx = x + .5 * dx * nodes[ix],
                       yy = y + .5 * dy * nodes[iy];
                double f = .5 *
                           (1 + Kokkos::tanh(
                                    Kokkos::cos(6.283185307179586 * (yy - .5)) /
                                    (6.283185307179586 * a))),
                       cy = Kokkos::cos(6.283185307179586 * yy) /
                            (6.283185307179586 * sigma),
                       w = Kokkos::exp(-cy * cy);
                State q{
                    {1 + f, f - .5, amp * Kokkos::sin(kx * xx) * w, 0, 2.5}};
                auto v = conservative(q, eos);
                for (int k = 0; k < 5; ++k)
                  total[k] += .25 * weights[ix] * weights[iy] * v[k];
              }
          } else {
            State q{{1, .3, -.2, .1, 1}};
            if (problem == 1) {
              double sx = Kokkos::sin(3.141592653589793 * dx) /
                          (3.141592653589793 * dx),
                     sy = Kokkos::sin(3.141592653589793 * dy) /
                          (3.141592653589793 * dy);
              q = State{
                  {1 + .2 * sx * sy * Kokkos::sin(6.283185307179586 * (x + y)),
                   .7, .3, .2, 1}};
            }
            if (problem == 2 || problem == 6) {
              bool left = (problem == 2 ? x : y) < .5;
              q = State{{left ? 1. : .125, 0, 0, 0, left ? 1. : .1}};
            }
            if (problem == 4)
              q = State{{1, Kokkos::sin(6.283185307179586 * y),
                         Kokkos::sin(12.566370614359172 * x), 0, 2.5}};
            total = conservative(q, eos);
          }
          for (int v = 0; v < 5; ++v)
            u(b, v, j, i) = total[v];
        });
  }
  Kokkos::fence("initial state ready");
}
} // namespace map
