#include "mhd/numerics.hpp"
#include "mhd/initialize.hpp"
#include <iomanip>
#include <iostream>
using namespace map;
using namespace map::mhd;
#include "contact_test.hpp"
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int result = 0, rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  try {
    std::string mode = argc > 1 ? argv[1] : "hll";
    if (mode == "contact") {
      result = contact_formula_test(rank);
    } else if (mode == "contact-face-dump") {
      result = contact_face_dump_test(rank);
    } else if (mode == "contact-dump") {
      result = contact_dump_test(rank);
    } else if (mode == "hll") {
      int bad = 0;
      double maxerr = 0;
      Kokkos::parallel_reduce(
          "HLL_UCT_1D_actual_flux_consistency", 2000,
          KOKKOS_LAMBDA(int n, double &err) {
            int d = n % 2;
            Q l, r;
            l[0] = .5 + .001 * (n % 100);
            r[0] = .3 + .003 * (n % 70);
            l[4] = .2 + .01 * (n % 20);
            r[4] = .1 + .01 * (n % 30);
            for (int a = 0; a < 3; ++a) {
              l[a + 1] = .1 * (a + 1) + .01 * (n % 20);
              r[a + 1] = -.2 * (a + 1) + .01 * (n % 50);
              l[a + 5] = .3 * (a + 1);
              r[a + 5] = -.1 * (a + 1);
            }
            if (n % 5 == 0) {
              l[d + 1] += 10;
              r[d + 1] += 12;
            }
            if (n % 5 == 1) {
              l[d + 1] -= 10;
              r[d + 1] -= 12;
            }
            r[5 + d] = l[5 + d];
            Q q[4];
            if (d == 0) {
              q[0] = q[2] = l;
              q[1] = q[3] = r;
            } else {
              q[0] = q[1] = l;
              q[2] = q[3] = r;
            }
            double e = uct_hll(q, l[5], r[5], l[6], r[6], 5. / 3),
                   f = hll(l, r, d, 5. / 3)[d == 0 ? 6 : 5];
            if (d == 0)
              f = -f;
            err = maxd(err, absd(e - f) / maxd(1., absd(f)));
          },
          Kokkos::Max<double>(maxerr));
      bad = maxerr >= 5e-14;
      if (rank == 0)
        std::cout << "HLL_UCT_1D max_relative=" << std::setprecision(17)
                  << maxerr << " bad=" << bad << "\n";
      if (bad)
        result = 1;
    } else {
      Config c;
      c.physics = "ideal_mhd";
      c.nx = argc > 2 ? std::stoi(argv[2]) : 32;
      c.ny = c.nx;
      c.bx = argc > 3 ? std::stoi(argv[3]) : 8;
      c.by = c.bx;
      c.packs = 2;
      MMesh m(c);
      bool wrong = mode == "wrong-key";
      Exchange halo(m, true, wrong), shared(m, false);
      if (mode == "state-mismatch") {
        halo.fill(rank % 2);
        throw std::logic_error(
            "UNEXPECTED_SUCCESS state mismatch was not rejected");
      }
      for (auto &p : m.packs)
        for (int f = 0; f < 6; ++f) {
          auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                       p.field(f, 0));
          Shape s = shape(f, c, false);
          int g = f < 3 ? NG : 0;
          for (size_t b = 0; b < p.blocks.size(); ++b)
            for (int j = 0; j < s.y; ++j)
              for (int i = 0; i < s.x; ++i)
                for (int v = 0; v < s.nv; ++v) {
                  int gx = (p.blocks[b].ix * c.bx + i) % c.nx,
                      gy = (p.blocks[b].iy * c.by + j) % c.ny;
                  a(b, v, 0, j + g, i + g) =
                      f * 1e7 + v * 1e6 + gy * 1000 + gx +
                      (f >= 3 ? double(p.blocks[b].id) * 1e9 : 0);
                }
          Kokkos::deep_copy(p.field(f, 0), a);
        }
      halo.fill(0);
      shared.fill(0);
      long long bad = 0;
      for (auto &p : m.packs)
        for (int f = 0; f < 6; ++f) {
          auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                       p.field(f, 0));
          Shape s = shape(f, c, f < 3);
          int g = f < 3 ? NG : 0;
          for (size_t b = 0; b < p.blocks.size(); ++b)
            for (int j = -s.g; j < s.y + s.g; ++j)
              for (int i = -s.g; i < s.x + s.g; ++i)
                for (int v = 0; v < s.nv; ++v) {
                  int gx = (p.blocks[b].ix * c.bx + i + c.nx) % c.nx,
                      gy = (p.blocks[b].iy * c.by + j + c.ny) % c.ny;
                  auto src = source(m, gx, gy, s.stx, s.sty);
                  double expected = f * 1e7 + v * 1e6 + gy * 1000 + gx +
                                    (f >= 3 ? double(src.b.id) * 1e9 : 0);
                  bad += a(b, v, 0, j + g, i + g) != expected;
                }
        }
      MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_LONG_LONG, MPI_SUM,
                    MPI_COMM_WORLD);
      uint64_t traffic = halo.d2h + halo.h2d + shared.d2h + shared.h2d;
      if (m.size == 1 && traffic)
        ++bad;
      if (rank == 0)
        std::cout << "MHD_HALO_SHARED bad=" << bad
                  << " single_rank_host_bytes=" << traffic << "\n";
      if (bad)
        result = 1;
      // div(curl E)=0 using production update, arbitrary initial solenoidal B.
      for (auto &p : m.packs) {
        auto bx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                      p.bx[0]),
             by = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                      p.by[0]);
        auto e = Kokkos::create_mirror_view(p.ez);
        auto az = [](double x, double y) {
          return std::sin(6.283185307179586 * x) *
                 std::sin(6.283185307179586 * y);
        };
        for (size_t b = 0; b < p.blocks.size(); ++b) {
          auto block = p.blocks[b];
          for (int j = 0; j <= c.by; ++j)
            for (int i = 0; i <= c.bx; ++i) {
              double x = (block.ix * c.bx + i) * c.dx(),
                     y = (block.iy * c.by + j) * c.dy();
              e(b, 0, 0, j, i) = std::cos(6.283185307179586 * (x + 2 * y));
              if (j < c.by)
                bx(b, 0, 0, j + NG, i + NG) =
                    (az(x, y + c.dy()) - az(x, y)) / c.dy();
              if (i < c.bx)
                by(b, 0, 0, j + NG, i + NG) =
                    -(az(x + c.dx(), y) - az(x, y)) / c.dx();
            }
        }
        Kokkos::deep_copy(p.bx[0], bx);
        Kokkos::deep_copy(p.by[0], by);
        Kokkos::deep_copy(p.ez, e);
      }
      shared.fill(0);
      for (auto &p : m.packs)
        update(p, 0, c.bx, c.by, c.dx(), c.dy(), .013);
      halo.fill(1);
      double maxdiv = 0;
      for (auto &p : m.packs) {
        A bx{p.bx[1]}, by{p.by[1]};
        int nx = c.bx, ny = c.by;
        double dx = c.dx(), dy = c.dy(), value = 0;
        Kokkos::parallel_reduce(
            "CT_curl_div_identity", p.blocks.size() * nx * ny,
            KOKKOS_LAMBDA(int n, double &v) {
              int i = n % nx, j = (n / nx) % ny, b = n / (nx * ny);
              v = maxd(v, absd((bx(b, 0, j, i + 1) - bx(b, 0, j, i)) / dx +
                               (by(b, 0, j + 1, i) - by(b, 0, j, i)) / dy));
            },
            Kokkos::Max<double>(value));
        maxdiv = std::max(maxdiv, value);
      }
      MPI_Allreduce(MPI_IN_PLACE, &maxdiv, 1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD);
      if (rank == 0)
        std::cout << "CT_CURL_DIV normalized=" << maxdiv * c.dx() / 10 << "\n";
      if (maxdiv * c.dx() / 10 >= 2e-13)
        result = 1;
    }
  } catch (const std::logic_error &e) {
    std::cerr << "MHD_TEST_UNEXPECTED_SUCCESS " << e.what() << "\n";
    result = 3;
  } catch (const std::exception &e) {
    std::cerr << "MHD_TEST_ERROR rank=" << rank << " " << e.what() << "\n";
    result = 2;
  }
  MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  Kokkos::finalize();
  MPI_Finalize();
  return result;
}
