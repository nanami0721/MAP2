#include "nd/numerics.hpp"
#include <iostream>
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    using namespace map;
    using namespace map::nd;
    if constexpr (D >= 2) {
      Config c;
      c.physics = "ideal_mhd";
      c.ct = "uct_hll";
      c.nx = c.bx = 4;
      c.ny = c.by = 4;
      c.nz = c.bz = D == 3 ? 4 : 1;
      Mesh mesh(c);
      auto g = mesh.g;
      g.eos.kind = 2;
      g.eos.unit_density = 1e7;
      g.eos.unit_velocity = 1e6;
      Kokkos::View<double *> rho("rho", 2), T("T", 3);
      Kokkos::View<double ***, Kokkos::LayoutRight> fields("fields", 2, 3, 3);
      Kokkos::View<unsigned char **, Kokkos::LayoutRight> valid("valid", 2, 3);
      auto rh = Kokkos::create_mirror_view(rho),
           th = Kokkos::create_mirror_view(T);
      auto fh = Kokkos::create_mirror_view(fields);
      auto vh = Kokkos::create_mirror_view(valid);
      rh(0) = std::log(.5e-10);
      rh(1) = std::log(2e-10);
      for (int j = 0; j < 3; ++j)
        th(j) = std::log(1000. * (1 << j));
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j) {
          double r = std::exp(rh(i)), t = std::exp(th(j));
          fh(i, j, 0) = std::log(r * 1e8 * t);
          fh(i, j, 1) = std::log(1.5e8 * t);
          fh(i, j, 2) = std::log(r / 1e-24);
          vh(i, j) = j < 2;
        }
      Kokkos::deep_copy(rho, rh);
      Kokkos::deep_copy(T, th);
      Kokkos::deep_copy(fields, fh);
      Kokkos::deep_copy(valid, vh);
      g.eos.table = {rho, T, fields, valid};
      const auto eos = g.eos;
      Kokkos::View<GeneralThermo> base_device("base_thermodynamic_state");
      Kokkos::parallel_for(
          "physical_edges_base_state", Kokkos::RangePolicy<>(0, 1),
          KOKKOS_LAMBDA(int) { base_device() = eos.from_rho_T(1e-17, 1500); });
      const auto base = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace{}, base_device)();
      bad += base.status != GeneralStatus::ok;
      for (int masked = 0; masked < 2; ++masked) {
        Kokkos::View<long long *> flags("flags", 6);
        Kokkos::deep_copy(flags, 0LL);
        for (auto &p : mesh.packs) {
          auto q = Kokkos::create_mirror_view(p.d.q);
          Kokkos::deep_copy(q, 0.);
          for (size_t b = 0; b < q.extent(0); ++b)
            for (size_t k = 0; k < q.extent(2); ++k)
              for (size_t j = 0; j < q.extent(3); ++j)
                for (size_t i = 0; i < q.extent(4); ++i) {
                  q(b, 0, k, j, i) = 1e-17;
                  q(b, EN, k, j, i) = base.p;
                }
          Kokkos::deep_copy(p.d.q, q);
          for (int a = 0; a < D; ++a) {
            Kokkos::deep_copy(p.d.b[0][a], 0.);
            auto s = Kokkos::create_mirror_view(p.d.slope[a]);
            Kokkos::deep_copy(s, 0.);
            if (masked)
              for (size_t b = 0; b < s.extent(0); ++b)
                for (size_t k = 0; k < s.extent(2); ++k)
                  for (size_t j = 0; j < s.extent(3); ++j)
                    for (size_t i = 0; i < s.extent(4); ++i)
                      s(b, EN, k, j, i) = 1.5 * base.p;
            Kokkos::deep_copy(p.d.slope[a], s);
          }
          edges_impl<false>(p.d, 0, g, false, flags);
        }
        auto f =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flags);
        bad += f(1) != 0 || (masked ? f(0) == 0 : f(0) != 0);
        std::cout << "physical_edges masked=" << masked << " fallback=" << f(0)
                  << " invalid=" << f(1) << '\n';
      }
    }
  }
  Kokkos::finalize();
  MPI_Finalize();
  return bad ? 1 : 0;
}
