#include "rt/distributed.hpp"
#include <iostream>

using namespace map::rt;
using namespace map::rt::distributed;
static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
static void geometry_test(bool periodic) {
  distributed::Options options;
  std::vector<int> shape(dimensions, 8), block(dimensions, 4);
  std::vector<double> lo(dimensions, 0), hi(dimensions, 1);
  // The shortest tangential distance can be much less than normal half width.
  for (int d = 0; d < dimensions; ++d)
    hi[d] = std::pow(.125, d);
  distributed::Geometry g(shape, block, lo, hi,
                           std::vector<bool>(dimensions, periodic), options,
                           MPI_COMM_WORLD);
  auto angles = make_angles();
  auto dirs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), angles.direction);
  int oblique_other_plane = 0;
  for (auto id : g.ids)
    for (int d = 0; d < dimensions; ++d) {
      if (!face_anchor(g, id, d))
        continue;
      for (int q = 0; q < angles.size(); ++q) {
        std::array<double, 3> n{dirs(q, 0), dirs(q, 1), dirs(q, 2)};
        auto f = make_face_geometry(g, id, d, n);
        if (f.incoming)
          continue;
        require(f.upstream.ds > 0, "nonpositive face distance");
        require(f.upstream.count >= 1 && f.upstream.count <= (1 << (dimensions - 1)),
                "wrong face stencil size");
        double sum = 0;
        for (int k = 0; k < f.upstream.count; ++k) {
          auto link = f.upstream.links[k];
          require(link.weight > 0, "nonpositive face weight");
          sum += link.weight;
        }
        require(std::abs(sum - 1) < 2e-15, "nonconvex face weights");
        double closest = 1e99;
        int closest_axis = -1;
        // Independent exhaustive unwrapped planes, including endpoints.
        for (int axis = 0; axis < dimensions; ++axis)
          for (int p = periodic ? -g.n[axis] : 0;
               p < (periodic ? 2 * g.n[axis] : g.n[axis]); ++p) {
            double x = periodic ? g.lower[axis] + (p + .5) * g.dx[axis]
                                : g.coordinate(axis, p);
            double s = (f.position[axis] - x) / n[axis];
            if (s > 0 && s < closest) {
              closest = s;
              closest_axis = axis;
            }
          }
        require(std::abs(f.upstream.ds - closest) < 1e-14 * closest,
                "face did not select closest upstream plane");
        require(f.upstream_axis == closest_axis, "face tie rule differs");
        if (f.upstream_axis != d)
          ++oblique_other_plane;
        // Affine interpolation is exact inside physical boundaries.
        if (!periodic) {
          double value = 0, exact = 1;
          for (int axis = 0; axis < dimensions; ++axis)
            exact += (axis + 1) *
                     (f.position[axis] - f.upstream.ds * n[axis]);
          for (int k = 0; k < f.upstream.count; ++k) {
            auto link = f.upstream.links[k];
            auto v = g.coord(link.id);
            double at_node = 1;
            for (int axis = 0; axis < dimensions; ++axis)
              at_node += (axis + 1) * g.coordinate(axis, v[axis]);
            value += link.weight * at_node;
          }
          require(std::abs(value - exact) < 2e-14, "face affine interpolation failed");
        }
      }
    }
  int count = 0;
  MPI_Allreduce(&oblique_other_plane, &count, 1, MPI_INT, MPI_SUM, g.comm);
  if (dimensions > 1)
    require(count > 0, "aspect-ratio fixture did not select tangential plane");
}
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int status = 0, rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
    geometry_test(false);
    geometry_test(true);
    for (double tau : {0., 1e-12, 1e-6, .01, 1., 10., 1e4}) {
      double constant = face_formal_solution(3, 3, tau, 3, tau, 1);
      require(std::abs(constant - 3) < 1e-14, "formal face equilibrium failed");
      double vacuum = face_formal_solution(7, 2, 0, 9, 0, 1);
      require(vacuum == 7, "vacuum face not exact");
    }
    require(mixed_heating(123, 456, 0, 1) == 0, "vacuum mixed heating not exact");
    require(std::abs(mixed_heating(3, 7, 1e-12, 1) - 3) < 1e-14,
            "thin mixed heating failed");
    require(std::abs(mixed_heating(0, 1e20, 1e-11, 1) - 1) < 1e-14,
            "small mixing weight lost to subtraction");
    require(mixed_heating(3, 7, 100, 1) == 7, "thick mixed heating failed");
    if (rank == 0)
      std::cout << "face geometry/formal/mixing tests passed D" << dimensions << '\n';
  } catch (const std::exception &e) {
    std::cerr << "rank " << rank << ": " << e.what() << '\n';
    status = 1;
  }
  int global = 0;
  MPI_Allreduce(&status, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  Kokkos::finalize();
  MPI_Finalize();
  return global;
}
