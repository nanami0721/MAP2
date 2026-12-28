#include "rt/distributed.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>

using namespace map::rt;
using namespace map::rt::distributed;
static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
static void geometry_test(bool periodic, bool translated = false) {
  distributed::Options options;
  std::vector<int> shape(dimensions, 8), block(dimensions, 4);
  std::vector<double> lo(dimensions, 0), hi(dimensions, 1);
  // The shortest tangential distance can be much less than normal half width.
  for (int d = 0; d < dimensions; ++d)
    hi[d] = std::pow(.125, d);
  if (translated)
    for (int d = 0; d < dimensions; ++d) {
      lo[d] = -13.1 + 3.7 * d;
      hi[d] = lo[d] + .7 * hi[d];
    }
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
          double affine_scale = std::max(1., std::abs(exact));
          if (!(std::abs(value - exact) <= 8*std::numeric_limits<double>::epsilon()*affine_scale)) {
            std::ostringstream message;
            message << std::setprecision(17) << "face affine interpolation failed value="
                    << value << " exact=" << exact << " error=" << value-exact
                    << " anchor=" << id << " normal=" << d << " angle=" << q
                    << " translated=" << translated;
            throw std::runtime_error(message.str());
          }
        }
      }
    }
  int count = 0;
  MPI_Allreduce(&oblique_other_plane, &count, 1, MPI_INT, MPI_SUM, g.comm);
  if (dimensions > 1)
    require(count > 0, "aspect-ratio fixture did not select tangential plane");
}
static void heating_test() {
  distributed::Options options;
  options.shared_face_heating = true;
  options.angle_batch_size = 3;
  options.packs_per_rank = 2;
  std::vector<int> shape(dimensions, 4), block(dimensions, 2);
  std::vector<double> lo(dimensions, 0), hi(dimensions, 1);
  distributed::Geometry g(shape, block, lo, hi,
                         std::vector<bool>(dimensions, true), options,
                         MPI_COMM_WORLD);
  auto angles = make_angles();
  distributed::Medium medium(g);
  distributed::Boundary boundary(g, angles.size());
  Kokkos::deep_copy(boundary.incoming, 0);
  distributed::PlanCache cache(g);
  auto host_T = Kokkos::create_mirror_view(medium.temperature);
  auto host_chi = Kokkos::create_mirror_view(medium.chi);
  const double B0 = 1e10;
  for (double tau : {.01, .1, 1., 100.}) {
    for (size_t i = 0; i < g.ids.size(); ++i) {
      auto v = g.coord(g.ids[i]);
      double B = B0 * (1 + .01 * (v[0] % 2 ? -1 : 1));
      at(host_T, g, i) = std::pow(pi * B / sigma_sb, .25);
      at(host_chi, g, i) = tau / g.dx[0];
    }
    Kokkos::deep_copy(medium.temperature, host_T);
    Kokkos::deep_copy(medium.chi, host_chi);
    auto r = distributed::solve(g, medium, angles, boundary, &cache);
    const auto host_Qrad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.Qrad);
    const auto host_Qface = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.Qface);
    const auto host_Qdiv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.Qdiv);
    const auto host_Qabs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.Qabs);
    double sums[5]{};
    for (size_t i = 0; i < g.ids.size(); ++i) {
      double sign = g.coord(g.ids[i])[0] % 2 ? -1 : 1;
      double q = get(host_Qrad, g, i);
      require(q * sign < 0, "Nyquist temperature perturbation did not damp");
      sums[0] += get(host_Qface, g, i);
      sums[1] += std::abs(get(host_Qface, g, i));
      sums[2] += std::abs(get(host_Qdiv, g, i));
      sums[3] += std::abs(get(host_Qabs, g, i));
      sums[4] += std::abs(q);
    }
    double all[5]{};
    MPI_Allreduce(sums, all, 5, MPI_DOUBLE, MPI_SUM, g.comm);
    require(std::abs(all[0]) < std::max(all[1], B0) * 1e-12,
            "periodic shared faces did not telescope");
    require(all[1] > 1e-5 * B0, "Nyquist shared-face response vanished");
    require(all[2] < all[1] * 1e-9, "old center-F Nyquist blind-mode fixture changed");
    if (tau == 100)
      require(all[3] > 10 * all[1], "old Qabs thick non-AP fixture changed");
    auto again = distributed::solve(g, medium, angles, boundary, &cache);
    const auto again_Qrad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), again.Qrad);
    for (size_t i = 0; i < g.ids.size(); ++i)
      require(std::abs(get(host_Qrad, g, i)-get(again_Qrad, g, i)) < B0*1e-12,
              "face cache repeat changed heating");
  }
  // Isolated vacuum cells keep Qface diagnostics but no material exchange.
  for (size_t i = 0; i < g.ids.size(); ++i)
    if (g.coord(g.ids[i])[0] == 0)
      at(host_chi, g, i) = 0;
  Kokkos::deep_copy(medium.chi, host_chi);
  auto vacuum = distributed::solve(g, medium, angles, boundary, &cache);
  const auto vacuum_Qrad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), vacuum.Qrad);
  for (size_t i = 0; i < g.ids.size(); ++i)
    if (get(host_chi, g, i) == 0)
      require(get(vacuum_Qrad, g, i) == 0, "vacuum cell exchanged material energy");
}
// The top half-cell and every overlying cell contribute, including those
// owned by another rank. The transverse variation distinguishes columns.
static void column_heating_test() {
  constexpr int z = dimensions-1;
  distributed::Options options;
  options.shared_face_heating = true;
  std::vector<int> shape(dimensions,4), block(dimensions,2);
  std::vector<double> lo(dimensions,0.), hi(dimensions,5.);
  hi[z]=1.;
  std::vector<bool> periodic(dimensions,false);
  distributed::Geometry g(shape,block,lo,hi,periodic,options,MPI_COMM_WORLD);
  auto angles=make_angles();
  distributed::Medium m(g);
  distributed::Boundary boundary(g,angles.size());
  Kokkos::deep_copy(boundary.incoming,0.);
  auto host_T = Kokkos::create_mirror_view(m.temperature);
  auto host_chi = Kokkos::create_mirror_view(m.chi);
  for (size_t i=0;i<g.ids.size();++i) {
    const auto v=g.coord(g.ids[i]);
    at(host_T,g,i)=6000.;
    at(host_chi,g,i)=.01*(1+v[z])*(z==0 ? 1 : 1+v[0]);
  }
  Kokkos::deep_copy(m.temperature, host_T);
  Kokkos::deep_copy(m.chi, host_chi);
  const auto r=distributed::solve(g,m,angles,boundary);
  const auto host_mix = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.mixing_w);
  for (size_t i=0;i<g.ids.size();++i) {
    const auto v=g.coord(g.ids[i]);
    if (!material_center(g,v)) continue;
    double sum=.5*(1+v[z]);
    for (int j=v[z]+1;j<=shape[z];++j) sum+=1+j;
    const double depth=sum*.01*(z==0 ? 1 : 1+v[0])*g.dx[z];
    require(std::abs(get(host_mix,g,i)-std::exp(-100*depth*depth))<2e-14,
            "column heating depth disagrees with independent sum");
  }
}
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int status = 0, rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
    geometry_test(false);
    geometry_test(true);
    geometry_test(false, true);
    geometry_test(true, true);
    heating_test();
    column_heating_test();
    for (double tau : {0., 1e-12, 1e-6, .01, 1., 10., 1e4}) {
      double constant = face_formal_solution(3, 3, tau, 3, tau, 1);
      require(std::abs(constant - 3) < 1e-14, "formal face equilibrium failed");
      double vacuum = face_formal_solution(7, 2, 0, 9, 0, 1);
      require(vacuum == 7, "vacuum face not exact");
    }
    require(mixed_heating(123, 456, 0, 1) == 0, "vacuum mixed heating not exact");
    require(std::abs(mixed_heating(3, 7, 1e-12, 1e-12) - 3) < 1e-14,
            "thin mixed heating failed");
    require(std::abs(mixed_heating(0, 1e20, 1e-11, 1e-11) - 1) < 1e-14,
            "small mixing weight lost to subtraction");
    require(mixed_heating(3, 7, 100, 100) == 7, "thick mixed heating failed");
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
