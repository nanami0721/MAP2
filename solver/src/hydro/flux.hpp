#pragma once
#include "field/store.hpp"
#include "hydro/riemann_hllc.hpp"
namespace map {
KOKKOS_INLINE_FUNCTION double mc(double a, double b) {
  if (a * b <= 0)
    return 0;
  double x = mind(2 * absd(a), mind(.5 * absd(a + b), 2 * absd(b)));
  return a > 0 ? x : -x;
}
inline void convert(Pack &p, Cell u, int nx, int ny, IdealGas eos,
                    bool ghosts) {
  Accessor src{u}, dst{p.w};
  int n = p.blocks.size(), sx = nx + 2 * NG, sy = ny + 2 * NG;
  Kokkos::parallel_for(
      "con_to_prim", n * sx * sy, KOKKOS_LAMBDA(int q) {
        int i = q % sx - NG, j = (q / sx) % sy - NG, b = q / (sx * sy);
        bool interior = i >= 0 && i < nx && j >= 0 && j < ny;
        bool face = (i >= 0 && i < nx) || (j >= 0 && j < ny);
        if (!(interior || (ghosts && face)))
          return;
        State a;
        for (int v = 0; v < 5; ++v)
          a[v] = src(b, v, j, i);
        auto w = primitive(a, eos);
        for (int v = 0; v < 5; ++v)
          dst(b, v, j, i) = w[v];
      });
}
template <int axis>
inline void compute_flux_axis(Pack &p, int nx, int ny, IdealGas eos, bool retry,
                         Kokkos::View<long long *> counts,
                         bool inject_reconstruction = false) {
  Accessor w{p.w}, slopes{p.slopes};
  // Cell-centered MC slopes are shared by adjacent faces. The scratch View
  // remains resident and is reused for the next direction after its flux.
  if (!retry) {
    int si = nx + 2 * (axis == 0), sj = ny + 2 * (axis == 1);
    int blocks = p.blocks.size();
    Kokkos::parallel_for(axis == 0 ? "mc_slopes_x" : "mc_slopes_y",
      blocks * si * sj, KOKKOS_LAMBDA(int z) {
        int i = z % si - (axis == 0), j = (z / si) % sj - (axis == 1);
        int b = z / (si * sj);
        for (int v = 0; v < 5; ++v) {
          double q = w(b, v, j, i);
          slopes(b, v, j, i) = mc(
            q - w(b, v, j - (axis == 1), i - (axis == 0)),
            w(b, v, j + (axis == 1), i + (axis == 0)) - q);
        }
      });
  }
  static_assert(axis == 0 || axis == 1, "2D direction");
  {
    auto flux = axis == 0 ? p.fx : p.fy;
    int ni = nx + (axis == 0), nj = ny + (axis == 1), n = p.blocks.size();
    Kokkos::parallel_for(
        axis == 0 ? "mc_hllc_flux_x" : "mc_hllc_flux_y", n * ni * nj, KOKKOS_LAMBDA(int f) {
          int i = f % ni, j = (f / ni) % nj, b = f / (ni * nj);
          int il = i - (axis == 0), jl = j - (axis == 1);
          State ql, qr, l0, r0;
          for (int v = 0; v < 5; ++v) {
            l0[v] = w(b, v, jl, il);
            r0[v] = w(b, v, j, i);
            double sl = 0, sr = 0;
            if (!retry) {
              sl = slopes(b, v, jl, il);
              sr = slopes(b, v, j, i);
            }
            ql[v] = l0[v] + .5 * sl;
            qr[v] = r0[v] - .5 * sr;
          }
          if (inject_reconstruction && axis == 0 && f == 1)
            ql[4] = -1;
          int rec = 0, hlle = 0, failed = 0;
          if (!valid(ql) || !valid(qr)) {
            ql = l0;
            qr = r0;
            rec = 1;
          }
          if (!valid(ql) || !valid(qr))
            failed = 1;
          auto result = riemann<axis>(ql, qr, eos, retry, hlle, failed);
          for (int v = 0; v < 5; ++v)
            flux(b, v, 0, j, i) = result[v];
          if (rec)
            Kokkos::atomic_add(&counts(0), 1LL);
          if (hlle)
            Kokkos::atomic_add(&counts(1), 1LL);
          if (failed)
            Kokkos::atomic_add(&counts(2), 1LL);
        });
  }
}
inline void compute_flux(Pack &p, int nx, int ny, IdealGas eos, bool retry,
                         Kokkos::View<long long *> counts,
                         bool inject_reconstruction = false) {
  compute_flux_axis<0>(p, nx, ny, eos, retry, counts, inject_reconstruction);
  compute_flux_axis<1>(p, nx, ny, eos, retry, counts, inject_reconstruction);
}
inline void rk_update(Pack &p, int nx, int ny, double dx, double dy, double dt,
                      int stage) {
  Accessor un{p.un}, us{p.us}, dest{stage == 0 ? p.us : p.uc};
  auto fx = p.fx, fy = p.fy;
  int n = p.blocks.size();
  Kokkos::parallel_for(
      "ssprk2_update", n * nx * ny, KOKKOS_LAMBDA(int q) {
        int i = q % nx, j = (q / nx) % ny, b = q / (nx * ny);
        for (int v = 0; v < 5; ++v) {
          double rhs = -(fx(b, v, 0, j, i + 1) - fx(b, v, 0, j, i)) / dx -
                       (fy(b, v, 0, j + 1, i) - fy(b, v, 0, j, i)) / dy;
          if (stage == 0)
            dest(b, v, j, i) = un(b, v, j, i) + dt * rhs;
          else
            dest(b, v, j, i) =
                .5 * un(b, v, j, i) + .5 * (us(b, v, j, i) + dt * rhs);
        }
      });
}
} // namespace map
namespace map {
inline std::array<double, 5> boundary_flux(Mesh &m) {
  std::array<double, 5> result{};
  int nx = m.c.bx, ny = m.c.by, nbx = m.nbx, nby = m.nby;
  bool xp = m.c.bcx == "periodic", yp = m.c.bcy == "periodic";
  double dx = m.c.dx(), dy = m.c.dy();
  if (xp && yp)
    return result;
  for (auto &p : m.packs) {
    auto starts = p.starts;
    auto fx = p.fx, fy = p.fy;
    int blocks = p.blocks.size();
    for (int v = 0; v < 5; ++v) {
      double value = 0;
      Kokkos::parallel_reduce(
          "physical_boundary_flux", blocks * (nx + ny),
          KOKKOS_LAMBDA(int z, double &s) {
            int b = z / (nx + ny), t = z % (nx + ny);
            if (t < ny && !xp) {
              if (starts(b, 0) == 0)
                s -= dy * fx(b, v, 0, t, 0);
              if (starts(b, 0) == (nbx - 1) * nx)
                s += dy * fx(b, v, 0, t, nx);
            }
            if (t >= ny && !yp) {
              int i = t - ny;
              if (starts(b, 1) == 0)
                s -= dx * fy(b, v, 0, 0, i);
              if (starts(b, 1) == (nby - 1) * ny)
                s += dx * fy(b, v, 0, ny, i);
            }
          },
          value);
      result[v] += value;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, result.data(), 5, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  return result;
}
} // namespace map
