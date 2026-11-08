#pragma once
#include "boundary/host_staging.hpp"
#include "problems/initialize.hpp"
#include <iostream>
namespace map {
inline void boundary_test(Mesh &m, bool wrong_key) {
  initialize(m);
  Boundary boundary(m, wrong_key);
  boundary.fill(0, 0);
  long long failures = 0, checked = 0;
  for (auto &p : m.packs) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.un);
    for (size_t b = 0; b < p.blocks.size(); ++b)
      for (int j = -NG; j < m.c.by + NG; ++j)
        for (int i = -NG; i < m.c.bx + NG; ++i)
          for (int v = 0; v < NV; ++v) {
            bool outx = i < 0 || i >= m.c.bx, outy = j < 0 || j >= m.c.by;
            if (outx && outy) {
              if (!std::isnan(h(b, v, 0, j + NG, i + NG)))
                ++failures;
              continue;
            }
            int gi = p.blocks[b].ix * m.c.bx + i,
                gj = p.blocks[b].iy * m.c.by + j;
            int sign = 1;
            auto map_index = [&](int &g, int n, std::string bc, int axis) {
              if (g >= 0 && g < n)
                return;
              if (bc == "periodic")
                g = (g + n) % n;
              else if (bc == "outflow")
                g = g < 0 ? 0 : n - 1;
              else {
                g = g < 0 ? -g - 1 : 2 * n - 1 - g;
                if (v == axis + 1)
                  sign = -sign;
              }
            };
            map_index(gi, m.c.nx, m.c.bcx, 0);
            map_index(gj, m.c.ny, m.c.bcy, 1);
            double expected = sign * (double(v) * 1e9 + gj * 1e4 + gi);
            if (h(b, v, 0, j + NG, i + NG) != expected)
              ++failures;
            ++checked;
          }
  }
  long long total = 0, count = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&checked, &count, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (total)
    throw std::runtime_error("S2-BND failed " + std::to_string(total) +
                             " scalar positions");
  if (m.rank == 0)
    std::cout << "S2-BND PASS checked=" << count
              << " packs_per_rank=" << m.c.packs << " ranks=" << m.size
              << " corners=NaN transport=host-staging\n";
  std::cout << "BOUNDARY_COUNTER rank=" << m.rank
            << " d2h_bytes=" << boundary.d2h_bytes
            << " h2d_bytes=" << boundary.h2d_bytes
            << " messages=" << boundary.messages << "\n";
}
} // namespace map
