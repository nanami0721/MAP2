#include "rt/distributed.hpp"
#include <iostream>
#include <limits>
namespace d = map::rt::distributed;
namespace rt = map::rt;
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int status = 0;
  {
    int worldrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldrank);
    MPI_Comm split;
    MPI_Comm_split(MPI_COMM_WORLD, worldrank % 2, worldrank, &split);
    try {
      std::vector<int> shape(rt::dimensions, 2), blocks(rt::dimensions, 2);
      std::vector<double> lower(rt::dimensions, 0), upper(rt::dimensions, 1e8);
      std::vector<bool> periodic(rt::dimensions, true);
      d::Options options;
      options.packs_per_rank = 4;
      options.angle_batch_size = 3;
      d::Geometry geometry(shape, blocks, lower, upper, periodic, options,
                           split);
      d::Medium medium(geometry);
      auto angles = rt::make_angles();
      d::Boundary boundary(geometry, angles.size());
      auto host_temperature = Kokkos::create_mirror_view(medium.temperature);
      auto host_chi = Kokkos::create_mirror_view(medium.chi);
      auto host_boundary = Kokkos::create_mirror_view(boundary.incoming);
      double temperature = 6000 + 1000 * (worldrank % 2);
      d::PlanCache cache(geometry);
      for (int iteration = 0; iteration < 2; ++iteration) {
        temperature += 250;
        const double B = rt::sigma_sb / rt::pi * std::pow(temperature, 4);
        for (size_t i = 0; i < geometry.ids.size(); ++i) {
          d::at(host_temperature, geometry, i) = temperature;
          d::at(host_chi, geometry, i) = (iteration + 1) * 1e-14;
          auto a = geometry.address[i];
          for (int q = 0; q < angles.size(); ++q)
            host_boundary(q, a[0], a[1], a[2]) = B;
        }
        Kokkos::deep_copy(medium.temperature, host_temperature);
        Kokkos::deep_copy(medium.chi, host_chi);
        Kokkos::deep_copy(boundary.incoming, host_boundary);
        auto result = d::solve(geometry, medium, angles, boundary, &cache);
        const auto host_J = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.J);
        for (size_t i = 0; i < geometry.ids.size(); ++i) {
          if (std::abs(d::get(host_J, geometry, i) / B - 1) > 1e-9)
            throw std::runtime_error("split communicator equilibrium mismatch");
        }
        auto uncached = d::solve(geometry, medium, angles, boundary);
        const auto uncached_J = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), uncached.J);
        for (size_t i = 0; i < geometry.ids.size(); ++i)
          if (std::abs(d::get(host_J, geometry, i) -
                       d::get(uncached_J, geometry, i)) /
                  B >
              1e-12)
            throw std::runtime_error("cache medium refresh mismatch");
        if (result.messages != uncached.messages)
          throw std::runtime_error("cache message counts were cumulative");
        if (cache.plans.size() != size_t(angles.size()))
          throw std::runtime_error("plan cache did not retain directions");
      }
      auto original_chi = medium.chi;
      if (geometry.rank == 0)
        medium.chi = d::Field("malformed", 1, 1, 0);
      bool shape_rejected = false;
      try {
        auto rejected = d::solve(geometry, medium, angles, boundary, &cache);
      } catch (const std::exception &e) {
        shape_rejected = true;
      }
      medium.chi = original_chi;
      if (!shape_rejected)
        throw std::runtime_error("malformed View accepted");
      bool cache_rejected = false;
      try {
        auto rejected = d::solve(geometry, medium, angles, boundary,
                                 geometry.rank == 0 ? &cache : nullptr);
      } catch (const std::exception &e) {
        cache_rejected = true;
      }
      int groupsize;
      MPI_Comm_size(split, &groupsize);
      if (groupsize > 1 && !cache_rejected)
        throw std::runtime_error("inconsistent cache use accepted");
      auto invalid = blocks;
      invalid[0] = 0;
      bool rejected = false;
      try {
        d::Geometry bad(shape, invalid, lower, upper, periodic, options, split);
      } catch (const std::exception &e) {
        rejected = true;
      }
      if (!rejected)
        throw std::runtime_error("zero block_shape accepted");
      auto nan = options;
      nan.periodic_relative_tolerance =
          std::numeric_limits<double>::quiet_NaN();
      rejected = false;
      try {
        d::Geometry bad(shape, blocks, lower, upper, periodic, nan, split);
      } catch (const std::exception &e) {
        rejected = true;
      }
      if (!rejected)
        throw std::runtime_error("NaN tolerance accepted");
      for (int width : {0, 81}) {
        auto invalid_restart = options;
        invalid_restart.periodic_krylov_restart = width;
        rejected = false;
        try {
          d::Geometry bad(shape, blocks, lower, upper, periodic,
                          invalid_restart, split);
        } catch (const std::exception &) {
          rejected = true;
        }
        if (!rejected)
          throw std::runtime_error("invalid Krylov restart accepted");
      }
      auto enormous = shape;
      enormous[0] = std::numeric_limits<int>::max() - 1;
      bool overflow_rejected = false;
      try {
        d::Geometry bad(enormous, blocks, lower, upper,
                        std::vector<bool>(rt::dimensions, false), options,
                        split);
      } catch (const std::exception &e) {
        overflow_rejected = true;
      }
      if (!overflow_rejected)
        throw std::runtime_error("overflowing augmented shape accepted");
      auto far_lower = lower, far_upper = upper;
      far_lower[0] = -std::numeric_limits<double>::max();
      far_upper[0] = std::numeric_limits<double>::max();
      bool spacing_rejected = false;
      try {
        d::Geometry bad(shape, blocks, far_lower, far_upper, periodic, options,
                        split);
      } catch (const std::exception &e) {
        spacing_rejected = true;
      }
      if (!spacing_rejected)
        throw std::runtime_error("nonfinite length accepted");
      if (worldrank == 0)
        std::cout << "distributed RT API, cached plans, split communicators, "
                     "empty ranks and input rejection passed\n";
    } catch (const std::exception &e) {
      std::cerr << "rank " << worldrank << ": " << e.what() << '\n';
      status = 2;
    }
    MPI_Comm_free(&split);
  }
  int global;
  MPI_Allreduce(&status, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  Kokkos::finalize();
  MPI_Finalize();
  return global;
}
