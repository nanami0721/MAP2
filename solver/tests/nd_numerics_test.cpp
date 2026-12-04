#include "nd/numerics.hpp"
#include <iostream>
#include <mpi.h>
using namespace map;
using namespace map::nd;
// Each physical bottom face is counted once, including after the slope fallback.
static bool check_lower_mean_pressure() {
  constexpr int z = Grid::vertical;
  Config c;
  c.physics = "euler";
  c.nx = 8; c.bx = 4;
  c.ny = D >= 2 ? 8 : 1; c.by = D >= 2 ? 4 : 1;
  c.nz = D == 3 ? 8 : 1; c.bz = D == 3 ? 4 : 1;
  Mesh mesh(c);
  auto &g = mesh.g;
  g.gravity = -1.;
  g.lower_pressure_target = 5.;
  Kokkos::View<SolarFace *> face("test_reference_face", 1);
  Kokkos::deep_copy(face, SolarFace{1., 2., 1.});
  g.solar_faces = face;
  const int columns = g.cells() / g.n[z];
  for (auto &pack : mesh.packs) {
    auto p = pack.d;
    Kokkos::deep_copy(p.q, 0.);
    Kokkos::deep_copy(p.slope[z], 0.);
    Kokkos::parallel_for("test_interior_pressure", p.count * columns,
      KOKKOS_LAMBDA(int t) {
        int x[3]; coord(t % columns, g.n, x);
        int b = t / columns, column = D > 1 ? p.starts(b,0) + x[0] : 0;
        at(p.q,b,EN,x) = column;
        at(p.slope[z],b,EN,x) = column == 0 ? 8. : 1.;
      });
  }
  const int width = D > 1 ? g.global[0] : 1;
  const double expected = 5. - (2. + .5 * (width-1) - .5 * (width-1)/width);
  return std::abs(lower_pressure_shift(mesh, 0) - expected) < 1e-13;
}
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int result = 0;
  {
    Config c;
    c.nx = c.bx = 4;
    c.ny = c.by = D >= 2 ? 4 : 1;
    c.nz = c.bz = D == 3 ? 4 : 1;
    c.physics = "ideal_mhd";
    c.packs = 2;
    Mesh m(c);
    auto g = m.g;
    // Manufactured E=(y+2z,3z+4x,5x+6y). -curl(E)=(-3,+3,-3).
    // In 2D its active restriction gives (-6,+5); in 1D curl is zero.
    for (auto &p : m.packs) {
      Kokkos::deep_copy(p.d.u[0], 0.);
      for (int a = 0; a < D; ++a) {
        Kokkos::deep_copy(p.d.b[0][a], 1.);
        Kokkos::deep_copy(p.d.f[a], 0.);
      }
      for (int e = 0; e < 3; ++e)
        if (edge_active(e)) {
          auto view = p.d.e[e];
          auto h = Kokkos::create_mirror_view(view);
          int n[3] = {g.n[0], g.n[1], g.n[2]};
          for (int a = 0; a < D; ++a)
            n[a] += (a != e);
          for (int b = 0; b < p.d.count; ++b)
            for (int t = 0; t < n[0] * n[1] * n[2]; ++t) {
              int x[3];
              coord(t, n, x);
              double px = x[0] * g.dx[0], py = x[1] * g.dx[1],
                     pz = x[2] * g.dx[2];
              h(b, 0, x[2], x[1], x[0]) = e == 0   ? py + 2 * pz
                                          : e == 1 ? 3 * pz + 4 * px
                                                   : 5 * px + 6 * py;
            }
          Kokkos::deep_copy(view, h);
        }
      update(p.d, 0, g, .01);
    }
    double error = 0;
    for (auto &p : m.packs)
      for (int a = 0; a < D; ++a) {
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                     p.d.b[1][a]);
        int n[3] = {g.n[0], g.n[1], g.n[2]};
        ++n[a];
        double rhs = D == 1   ? 0
                     : D == 2 ? (a == 0 ? -6 : 5)
                              : (a == 1 ? 3 : -3);
        for (int b = 0; b < p.d.count; ++b)
          for (int t = 0; t < n[0] * n[1] * n[2]; ++t) {
            int x[3];
            coord(t, n, x);
            error = std::max(error, std::abs(h(b, 0, x[2] + ghost(2),
                                               x[1] + ghost(1), x[0] + G) -
                                             (1 + .01 * rhs)));
          }
      }
    std::cout << D << "D" << V
              << "V manufactured full-edge curl error=" << error << "\n";
    result = error > 3e-15;
    const bool pressure_ok = check_lower_mean_pressure();
    std::cout << "bottom pressure mean and slope fallback: " << pressure_ok << "\n";
    result |= !pressure_ok;
    int bad_ties = 0;
    Kokkos::parallel_reduce(
        "contact_tie_units_and_resolvable_flows", 8,
        KOKKOS_LAMBDA(int n, int &bad) {
          if (n < 3) {
            double unit = n == 0 ? 1 : n == 1 ? 1e-120 : 1e120;
            double l = -1e-5 * unit,
                   r = 1e-5 * unit * (1 + 4 * 2.2204460492503131e-16);
            bad += contact_velocity(l, r, 2 * unit) != 0;
          }
          if (n == 3) {
            double l = 1e-100, r = 2e-100;
            bad += contact_velocity(l, r, 1) != .5 * (l + r);
          }
          if (n == 4)
            bad += contact_velocity(-1, 1.25, 2) != .125;
          if (n == 5)
            bad += map::finite(contact_velocity(INFINITY, -INFINITY, 1));
          if (n == 6) {
            double r = 1 + 4 * 2.2204460492503131e-16;
            bad += contact_velocity(-1, r, INFINITY) != .5 * (-1 + r);
          }
          if (n == 7)
            bad += map::finite(contact_velocity(1.7976931348623157e308,
                                                1.7976931348623157e308, 1));
        },
        bad_ties);
    std::cout << "contact tie unit/same-sign tiny/resolved/nonfinite failures="
              << bad_ties << "\n";
    result |= bad_ties != 0;
  }
  Kokkos::finalize();
  MPI_Finalize();
  return result;
}
