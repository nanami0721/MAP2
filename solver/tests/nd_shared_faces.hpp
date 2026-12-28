#pragma once
#include "nd/state.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace map::nd::test {

// Independently match the two active copies of each interblock face. For a
// periodic seam the upper domain endpoint is the same face as the lower one.
inline double shared_face_gap(const Mesh &mesh, int state) {
  const auto &g = mesh.g;
  double error = 0.;
  for (int axis = 0; axis < D; ++axis) {
    int size[3] = {g.global[0], g.global[1], g.global[2]};
    size[axis] += g.bc[axis] != 0;
    const int entries = size[0] * size[1] * size[2];
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> lower(entries, infinity), upper(entries, -infinity);
    std::vector<int> copies(entries, 0);
    for (const auto &pack : mesh.packs) {
      const auto values = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, pack.d.b[state][axis]);
      const int plane = g.cells() / g.n[axis];
      int tangential[3] = {g.n[0], g.n[1], g.n[2]};
      tangential[axis] = 1;
      for (const auto &block : pack.blocks)
        for (const int side : {0, g.n[axis]})
          for (int n = 0; n < plane; ++n) {
            int x[3], w[3];
            coord(n, tangential, x);
            x[axis] = side;
            for (int d = 0; d < D; ++d)
              w[d] = block.start[d] + x[d];
            if (g.bc[axis] == 0)
              w[axis] %= g.global[axis];
            const int key = w[0] + size[0] * (w[1] + size[1] * w[2]);
            const double value = values(block.slot, 0, x[2] + ghost(2), x[1] + ghost(1), x[0] + G);
            if (!std::isfinite(value))
              error = infinity;
            lower[key] = std::min(lower[key], value);
            upper[key] = std::max(upper[key], value);
            ++copies[key];
          }
    }
    MPI_Allreduce(MPI_IN_PLACE, lower.data(), entries, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, upper.data(), entries, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, copies.data(), entries, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    for (int key = 0; key < entries; ++key) {
      int w[3];
      coord(key, size, w);
      const bool wall = g.bc[axis] != 0 && (w[axis] == 0 || w[axis] == g.global[axis]);
      const int expected = wall ? 1 : (w[axis] % g.n[axis] == 0 ? 2 : 0);
      if (copies[key] != expected)
        error = infinity;
      if (copies[key] == 2)
        error = std::max(error, upper[key] - lower[key]);
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return error;
}
} // namespace map::nd::test
