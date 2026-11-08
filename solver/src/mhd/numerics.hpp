#pragma once
#include "mhd/exchange.hpp"
#include <type_traits>
namespace map::mhd {
KOKKOS_INLINE_FUNCTION double mc_slope(double a, double b) {
  if (a * b <= 0)
    return 0;
  double x = .5 * (a + b);
  return (x < 0 ? -1. : 1.) * mind(absd(x), mind(2 * absd(a), 2 * absd(b)));
}
// CPU traversal decodes block/row once and visits contiguous i indices.
// Device execution retains one work item per cell.
template <class F>
inline void reconstruction_cells(const char *label, int nb, int ni, int nj, F f) {
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace,
                               Kokkos::DefaultHostExecutionSpace>) {
    Kokkos::parallel_for(label, nb * nj, KOKKOS_LAMBDA(int row) {
      int b = row / nj, j = row % nj;
      for (int i = 0; i < ni; ++i) f(b, j, i);
    });
  } else {
    Kokkos::parallel_for(label, nb * ni * nj, KOKKOS_LAMBDA(int n) {
      f(n / (ni * nj), (n / ni) % nj, n % ni);
    });
  }
}
inline void reconstruct(MPack &p, int state, int nx, int ny, double gamma,
                        bool first) {
  A u{p.u[state]}, bx{p.bx[state]}, by{p.by[state]}, q{p.q}, sx{p.sx}, sy{p.sy};
  int nb = p.blocks.size();
  int ni = nx + 2 * NG, nj = ny + 2 * NG;
  reconstruction_cells(
      "MHD_primitive", nb, ni, nj, KOKKOS_LAMBDA(int b, int j, int i) {
        i -= NG; j -= NG;
        Q w = recover(u, bx, by, b, j, i, gamma);
        for (int v = 0; v < NQ; ++v)
          q(b, v, j, i) = w[v];
      });
  ni = nx + 2;
  nj = ny + 2;
  reconstruction_cells(
      "MHD_MC_xy", nb, ni, nj, KOKKOS_LAMBDA(int b, int j, int i) {
        --i; --j;
        for (int v = 0; v < NQ; ++v) {
          double a = q(b, v, j, i);
          sx(b, v, j, i) =
              first ? 0
                    : mc_slope(a - q(b, v, j, i - 1), q(b, v, j, i + 1) - a);
          sy(b, v, j, i) =
              first ? 0
                    : mc_slope(a - q(b, v, j - 1, i), q(b, v, j + 1, i) - a);
        }
      });
}
template <int d>
inline void face_flux(MPack &p, int state, int nx, int ny, double gamma,
                      Kokkos::View<long long *> flags, bool contact = false) {
  A q{p.q}, s{d == 0 ? p.sx : p.sy}, bn{d == 0 ? p.bx[state] : p.by[state]},
      f{d == 0 ? p.fx : p.fy, 0};
  A aux{d == 0 ? p.ctx : p.cty, 1};
  int ni = nx + (d == 0) + (contact && d == 1 ? 2 : 0),
      nj = ny + (d == 1) + (contact && d == 0 ? 2 : 0), nb = p.blocks.size();
  reconstruction_cells(
      d == 0 ? "MHD_HLLE_x" : "MHD_HLLE_y", nb, ni, nj, KOKKOS_LAMBDA(int b, int j, int i) {
        i -= (contact && d == 1); j -= (contact && d == 0);
        int il = i - (d == 0),
            jl = j - (d == 1);
        Q l, r;
        for (int v = 0; v < NQ; ++v) {
          l[v] = q(b, v, jl, il) + .5 * s(b, v, jl, il);
          r[v] = q(b, v, j, i) - .5 * s(b, v, j, i);
        }
        const bool fallback = !legal(l) || !legal(r);
        if (fallback) {
          for (int v = 0; v < NQ; ++v) {
            l[v] = q(b, v, jl, il);
            r[v] = q(b, v, j, i);
          }
          Kokkos::atomic_add(&flags(0), 1LL);
        }
        l[5 + d] = r[5 + d] = bn(b, 0, j, i);
        // Without reconstruction fallback, only the overwritten normal field
        // can invalidate the already checked pair. Fallback averages have not
        // been checked, so retain their complete post-overwrite validation.
        if (fallback ? (!legal(l) || !legal(r)) : !finite(bn(b, 0, j, i)))
          Kokkos::atomic_add(&flags(1), 1LL);
        Q h = hll(l, r, d, gamma);
        if (contact) {
          double ez = d == 0 ? -h[6] : h[5];
          double vn = .5 * (l[1 + d] + r[1 + d]);
          aux(b, 0, j, i) = ez;
          aux(b, 1, j, i) = vn;
          if (!finite(ez) || !finite(vn))
            Kokkos::atomic_add(&flags(1), 1LL);
        }
        // Extended transverse fluxes serve CT only; physical FV storage and
        // owner exchange retain their original extents.
        if (i < 0 || i >= nx + (d == 0) || j < 0 || j >= ny + (d == 1))
          return;
        for (int v = 0; v < NU; ++v) {
          double x = h[v < 5 ? v : 7];
          f(b, v, j, i) = x;
          if (!finite(x))
            Kokkos::atomic_add(&flags(1), 1LL);
        }
      });
}
// Source-informed adaptation of MPI-AMRVAC GPLv3 contact CT, commit
// 9b88501a53ed08b30b5063daf018e30cf32e6231, mod_mhd_phys.t:8332-8490.
// Gardiner & Stone (2005), Eq.41/50. See ALGORITHM_SOURCES.md.
KOKKOS_INLINE_FUNCTION double contact_upwind(double v, double left, double right) {
  return v > 0 ? left : (v < 0 ? right : .5 * (left + right));
}
// xface={south,north}, yface={west,east}, cell={SW,SE,NW,NE}.
// Speeds are reconstructed arithmetic means, NOT mass-flux signs.
KOKKOS_INLINE_FUNCTION double uct_contact(const double *xface,
    const double *yface, const double *vx, const double *vy, const double *cell) {
  double e = .25 * (yface[0] + yface[1] + xface[0] + xface[1]);
  e += .25 * (contact_upwind(vx[0], yface[0] - cell[0], yface[1] - cell[1]) +
              contact_upwind(vx[1], yface[0] - cell[2], yface[1] - cell[3]));
  e += .25 * (contact_upwind(vy[0], xface[0] - cell[0], xface[1] - cell[2]) +
              contact_upwind(vy[1], xface[0] - cell[1], xface[1] - cell[3]));
  return e;
}
inline void contact_emf(MPack &p, int nx, int ny,
                        Kokkos::View<long long *> flags) {
  A q{p.q}, x{p.ctx, 1}, y{p.cty, 1}, e{p.ez, 0};
  int ni = nx + 1, nj = ny + 1, nb = p.blocks.size();
  Kokkos::parallel_for("MHD_UCT_contact_EdgeZ", nb * ni * nj,
      KOKKOS_LAMBDA(int n) {
        int i = n % ni, j = (n / ni) % nj, b = n / (ni * nj);
        double xf[2] = {x(b, 0, j - 1, i), x(b, 0, j, i)},
               yf[2] = {y(b, 0, j, i - 1), y(b, 0, j, i)},
               vx[2] = {x(b, 1, j - 1, i), x(b, 1, j, i)},
               vy[2] = {y(b, 1, j, i - 1), y(b, 1, j, i)}, cc[4];
        for (int k = 0; k < 4; ++k) {
          int ic = i - 1 + k % 2, jc = j - 1 + k / 2;
          cc[k] = q(b, 2, jc, ic) * q(b, 5, jc, ic) -
                  q(b, 1, jc, ic) * q(b, 6, jc, ic);
        }
        double ez = uct_contact(xf, yf, vx, vy, cc);
        e(b, 0, j, i) = ez;
        if (!finite(ez)) Kokkos::atomic_add(&flags(1), 1LL);
      });
}
inline void corner_emf(MPack &p, int state, int nx, int ny, double gamma,
                       bool first, Kokkos::View<long long *> flags) {
  A q{p.q}, sx{p.sx}, sy{p.sy}, bx{p.bx[state]}, by{p.by[state]}, e{p.ez, 0};
  int ni = nx + 1, nj = ny + 1, nb = p.blocks.size();
  Kokkos::parallel_for(
      "MHD_HLL_UCT_EdgeZ", nb * ni * nj, KOKKOS_LAMBDA(int n) {
        int i = n % ni, j = (n / ni) % nj, b = n / (ni * nj);
        double xx[2], yy[2];
        Q w[4];
        for (int s = 0; s < 2; ++s) {
          int jy = j - 1 + s, ix = i - 1 + s;
          xx[s] = bx(b, 0, jy, i) +
                  (first ? 0
                         : (s ? -.5 : .5) *
                               mc_slope(bx(b, 0, jy, i) - bx(b, 0, jy - 1, i),
                                        bx(b, 0, jy + 1, i) - bx(b, 0, jy, i)));
          yy[s] = by(b, 0, j, ix) +
                  (first ? 0
                         : (s ? -.5 : .5) *
                               mc_slope(by(b, 0, j, ix) - by(b, 0, j, ix - 1),
                                        by(b, 0, j, ix + 1) - by(b, 0, j, ix)));
        }
        for (int t = 0; t < 4; ++t) {
          int x = t % 2, y = t / 2, ic = i - 1 + x, jc = j - 1 + y;
          for (int v = 0; v < NQ; ++v)
            w[t][v] = q(b, v, jc, ic) + (x ? -.5 : .5) * sx(b, v, jc, ic) +
                      (y ? -.5 : .5) * sy(b, v, jc, ic);
          if (!legal(w[t])) {
            for (int v = 0; v < NQ; ++v)
              w[t][v] = q(b, v, jc, ic);
            Kokkos::atomic_add(&flags(0), 1LL);
          }
          w[t][5] = xx[y];
          w[t][6] = yy[x];
          if (!legal(w[t]))
            Kokkos::atomic_add(&flags(1), 1LL);
        }
        double ez = uct_hll(w, xx[0], xx[1], yy[0], yy[1], gamma);
        e(b, 0, j, i) = ez;
        if (!finite(ez))
          Kokkos::atomic_add(&flags(1), 1LL);
      });
}
inline void update(MPack &p, int stage, int nx, int ny, double dx, double dy,
                   double dt) {
  A un{p.u[0]}, us{p.u[stage]}, dest{p.u[stage + 1]}, fx{p.fx, 0}, fy{p.fy, 0},
      ez{p.ez, 0};
  int nb = p.blocks.size();
  double a = stage ? .5 : 0, b = stage ? .5 : 1;
  Kokkos::parallel_for(
      "MHD_SSPRK2_cell", nb * nx * ny, KOKKOS_LAMBDA(int n) {
        int i = n % nx, j = (n / nx) % ny, k = n / (nx * ny);
        for (int v = 0; v < NU; ++v)
          dest(k, v, j, i) =
              a * un(k, v, j, i) +
              b * (us(k, v, j, i) -
                   dt * ((fx(k, v, j, i + 1) - fx(k, v, j, i)) / dx +
                         (fy(k, v, j + 1, i) - fy(k, v, j, i)) / dy));
      });
  for (int d = 0; d < 2; ++d) {
    A bn{d == 0 ? p.bx[0] : p.by[0]}, bs{d == 0 ? p.bx[stage] : p.by[stage]},
        bd{d == 0 ? p.bx[stage + 1] : p.by[stage + 1]};
    int ni = nx + (d == 0), nj = ny + (d == 1);
    Kokkos::parallel_for(
        "MHD_SSPRK2_face_curl", nb * ni * nj, KOKKOS_LAMBDA(int n) {
          int i = n % ni, j = (n / ni) % nj, k = n / (ni * nj);
          double rhs = d == 0 ? -(ez(k, 0, j + 1, i) - ez(k, 0, j, i)) / dy
                              : (ez(k, 0, j, i + 1) - ez(k, 0, j, i)) / dx;
          bd(k, 0, j, i) = a * bn(k, 0, j, i) + b * (bs(k, 0, j, i) + dt * rhs);
        });
  }
}
struct Stats {
  double sums[9]{};
  double rho = 1e300, p = 1e300, lambda = 0, chi = 0, div = 0, bmax = 0,
         boundary_div = 0;
  long long invalid = 0;
};
// State checks never provide a timestep estimate. Only with_cfl statistics may
// be used to select the next complete SSPRK2 step.
enum class StatsMode { state_only, with_cfl };

inline bool valid_state_statistics(const Stats &s, const Config &c) {
  return s.invalid == 0 &&
         s.div * std::min(c.dx(), c.dy()) / std::max(1., s.bmax) < 1e-12;
}
inline bool valid_cfl_statistics(const Stats &s, const Config &c) {
  return valid_state_statistics(s, c) && finite(s.lambda) && s.lambda > 0;
}

template <StatsMode Mode> struct StatsKernel {
  using value_type = Stats;
  A u, bx, by;
  Kokkos::View<int **> starts;
  int nx, ny, gx, gy;
  double gamma, dx, dy;
  bool sums;
  KOKKOS_INLINE_FUNCTION void init(Stats &s) const { s = Stats{}; }
  KOKKOS_INLINE_FUNCTION void join(Stats &a, const Stats &b) const {
    for (int v = 0; v < 9; ++v)
      a.sums[v] += b.sums[v];
    a.rho = mind(a.rho, b.rho);
    a.p = mind(a.p, b.p);
    a.lambda = maxd(a.lambda, b.lambda);
    a.chi = maxd(a.chi, b.chi);
    a.div = maxd(a.div, b.div);
    a.bmax = maxd(a.bmax, b.bmax);
    a.boundary_div = maxd(a.boundary_div, b.boundary_div);
    a.invalid += b.invalid;
  }
  KOKKOS_INLINE_FUNCTION void operator()(int n, Stats &s) const {
    int i = n % nx, j = (n / nx) % ny, b = n / (nx * ny);
    Q q = recover(u, bx, by, b, j, i, gamma);
    double D = (bx(b, 0, j, i + 1) - bx(b, 0, j, i)) / dx +
               (by(b, 0, j + 1, i) - by(b, 0, j, i)) / dy;
    bool ok = legal(q) && finite(D);
    s.invalid += !ok;
    s.rho = mind(s.rho, q[0]);
    s.p = mind(s.p, q[4]);
    s.div = maxd(s.div, absd(D));
    if (starts(b, 0) + i == 0 || starts(b, 0) + i == gx - 1 ||
        starts(b, 1) + j == 0 || starts(b, 1) + j == gy - 1)
      s.boundary_div = maxd(s.boundary_div, absd(D));
    for (int d = 0; d < 3; ++d)
      s.bmax = maxd(s.bmax, absd(q[5 + d]));
    if (ok) {
      if constexpr (Mode == StatsMode::with_cfl) {
        double rate = (absd(q[1]) + fast(q, 0, gamma)) / dx +
                      (absd(q[2]) + fast(q, 1, gamma)) / dy;
        s.lambda = maxd(s.lambda, rate);
        if (!finite(rate))
          ++s.invalid;
      }
      // A finite recovered state can still overflow fast()/rate. On an
      // intermediate stage that arithmetic is checked by the next face-flux
      // evaluation (and its global flags), then by final with_cfl statistics.
      // It must not supply a new dt or become an accepted state here.
      double km = .5 * q[0] * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) +
                  .5 * (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]);
      s.chi = maxd(s.chi, km / (q[4] / (gamma - 1)));
    }
    if (sums) {
      double vol = dx * dy;
      for (int v = 0; v < NU; ++v)
        s.sums[v] += u(b, v, j, i) * vol;
      s.sums[6] += .5 * (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]) * vol;
      s.sums[7] += q[5] * vol;
      s.sums[8] += q[6] * vol;
    }
  }
};
template <StatsMode Mode = StatsMode::with_cfl>
inline Stats statistics(MMesh &m, int state, bool integrals) {
  Stats total;
  StatsKernel<Mode> join;
  for (auto &p : m.packs) {
    Stats s;
    StatsKernel<Mode> f{A{p.u[state]}, A{p.bx[state]}, A{p.by[state]}, p.starts,
                  m.c.bx,        m.c.by,         m.c.nx,         m.c.ny,
                  m.c.gamma,     m.c.dx(),       m.c.dy(),       integrals};
    Kokkos::parallel_reduce(Mode == StatsMode::with_cfl
                                ? "MHD_statistics_with_CFL"
                                : "MHD_state_checks_without_CFL",
                            p.blocks.size() * m.c.bx * m.c.by, f, s);
    join.join(total, s);
  }
  MPI_Allreduce(MPI_IN_PLACE, total.sums, 9, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  double mins[2] = {total.rho, total.p};
  MPI_Allreduce(MPI_IN_PLACE, mins, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  total.rho = mins[0];
  total.p = mins[1];
  double maxes[5] = {total.lambda, total.chi, total.div, total.bmax,
                     total.boundary_div};
  MPI_Allreduce(MPI_IN_PLACE, maxes, 5, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  total.lambda = maxes[0];
  total.chi = maxes[1];
  total.div = maxes[2];
  total.bmax = maxes[3];
  total.boundary_div = maxes[4];
  MPI_Allreduce(MPI_IN_PLACE, &total.invalid, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  return total;
}
inline std::array<double, NU> physical_flux(MMesh &m) {
  std::array<double, NU> a{};
  if (m.c.bcx == "periodic" && m.c.bcy == "periodic")
    return a;
  for (auto &p : m.packs) {
    auto st = p.starts;
    A fx{p.fx, 0}, fy{p.fy, 0};
    int nx = m.c.bx, ny = m.c.by, gx = m.c.nx, gy = m.c.ny;
    double dx = m.c.dx(), dy = m.c.dy();
    bool xp = m.c.bcx == "periodic", yp = m.c.bcy == "periodic";
    for (int v = 0; v < NU; ++v) {
      double x = 0;
      Kokkos::parallel_reduce(
          "MHD_physical_flux_budget", p.blocks.size() * (nx + ny),
          KOKKOS_LAMBDA(int n, double &s) {
            int t = n % (nx + ny), b = n / (nx + ny);
            if (t < ny && !xp) {
              if (st(b, 0) == 0)
                s -= dy * fx(b, v, t, 0);
              if (st(b, 0) + nx == gx)
                s += dy * fx(b, v, t, nx);
            }
            if (t >= ny && !yp) {
              int i = t - ny;
              if (st(b, 1) == 0)
                s -= dx * fy(b, v, 0, i);
              if (st(b, 1) + ny == gy)
                s += dx * fy(b, v, ny, i);
            }
          },
          x);
      a[v] += x;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, a.data(), NU, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  return a;
}
} // namespace map::mhd
