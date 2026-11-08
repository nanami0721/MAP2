#pragma once
#include "eos/ideal_gas.hpp"
#include "mesh/topology.hpp"
#include <array>
namespace map::mhd {
constexpr int NU = 6, NQ = 8;
// q=(rho,vx,vy,vz,p,Bx,By,Bz); U=(rho,mx,my,mz,E,Bz).
struct Q {
  double a[NQ]{};
  KOKKOS_INLINE_FUNCTION double &operator[](int i) { return a[i]; }
  KOKKOS_INLINE_FUNCTION double operator[](int i) const { return a[i]; }
};
KOKKOS_INLINE_FUNCTION bool legal(const Q &q) {
  for (int v = 0; v < NQ; ++v)
    if (!finite(q[v]))
      return false;
  return q[0] > 1e-12 && q[4] > 1e-12;
}
KOKKOS_INLINE_FUNCTION double fast(const Q &q, int d, double gamma) {
  double a = gamma * q[4] / q[0],
         b = (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]) / q[0];
  double disc = (a + b) * (a + b) - 4 * a * q[5 + d] * q[5 + d] / q[0];
  return Kokkos::sqrt(.5 * (a + b + Kokkos::sqrt(maxd(0., disc))));
}
KOKKOS_INLINE_FUNCTION Q conserved(const Q &q, double gamma) {
  Q u;
  u[0] = q[0];
  double k = 0, m = 0;
  for (int d = 0; d < 3; ++d) {
    u[d + 1] = q[0] * q[d + 1];
    k += q[d + 1] * q[d + 1];
    m += q[d + 5] * q[d + 5];
    u[d + 5] = q[d + 5];
  }
  u[4] = q[4] / (gamma - 1) + .5 * q[0] * k + .5 * m;
  return u;
}
KOKKOS_INLINE_FUNCTION Q flux(const Q &q, int d, double gamma) {
  Q u = conserved(q, gamma), f;
  double bs = 0, vdotb = 0;
  for (int a = 0; a < 3; ++a) {
    bs += q[5 + a] * q[5 + a];
    vdotb += q[1 + a] * q[5 + a];
  }
  double pt = q[4] + .5 * bs;
  f[0] = q[0] * q[1 + d];
  for (int a = 0; a < 3; ++a) {
    f[1 + a] =
        q[0] * q[1 + a] * q[1 + d] + (a == d ? pt : 0) - q[5 + a] * q[5 + d];
    f[5 + a] = q[1 + d] * q[5 + a] - q[1 + a] * q[5 + d];
  }
  f[4] = (u[4] + pt) * q[1 + d] - q[5 + d] * vdotb;
  return f;
}
KOKKOS_INLINE_FUNCTION Q hll(const Q &l, const Q &r, int d, double gamma) {
  double ap = maxd(
      0., maxd(l[1 + d] + fast(l, d, gamma), r[1 + d] + fast(r, d, gamma)));
  double am = maxd(
      0., maxd(-l[1 + d] + fast(l, d, gamma), -r[1 + d] + fast(r, d, gamma)));
  Q fl = flux(l, d, gamma), fr = flux(r, d, gamma), ul = conserved(l, gamma),
    ur = conserved(r, gamma), f;
  for (int v = 0; v < NQ; ++v)
    f[v] =
        (ap + am > 0)
            ? (ap * fl[v] + am * fr[v] - ap * am * (ur[v] - ul[v])) / (ap + am)
            : .5 * (fl[v] + fr[v]);
  return f;
}
// Geometrical source quadrants SW,SE,NW,NE; electric field E=-v cross B.
KOKKOS_INLINE_FUNCTION double uct_hll(const Q *q, double bxD, double bxU,
                                      double byL, double byR, double gamma) {
  double ap = 0, am = 0, bp = 0, bm = 0, e[4];
  for (int a = 0; a < 4; ++a) {
    ap = maxd(ap, q[a][1] + fast(q[a], 0, gamma));
    am = maxd(am, -q[a][1] + fast(q[a], 0, gamma));
    bp = maxd(bp, q[a][2] + fast(q[a], 1, gamma));
    bm = maxd(bm, -q[a][2] + fast(q[a], 1, gamma));
    e[a] = q[a][2] * q[a][5] - q[a][1] * q[a][6];
  }
  double sx = ap + am, sy = bp + bm;
  double wp = sx > 0 ? ap / sx : .5, wm = sx > 0 ? am / sx : .5;
  double zp = sy > 0 ? bp / sy : .5, zm = sy > 0 ? bm / sy : .5;
  return wp * zp * e[0] + wm * zp * e[1] + wp * zm * e[2] + wm * zm * e[3] +
         (sx > 0 ? ap * am / sx : 0) * (byR - byL) -
         (sy > 0 ? bp * bm / sy : 0) * (bxU - bxD);
}
struct A {
  Cell v;
  int g = NG;
  KOKKOS_INLINE_FUNCTION double &operator()(int b, int n, int j, int i) const {
    return v(b, n, 0, j + g, i + g);
  }
};
struct MPack {
  std::vector<Block> blocks;
  std::array<Cell, 3> u, bx, by;
  Cell q, sx, sy, fx, fy, ez, ctx, cty;
  Kokkos::View<int **> starts;
  MPack(std::vector<Block> bs, int nx, int ny, bool contact = false) : blocks(std::move(bs)) {
    int nb = blocks.size();
    for (int s = 0; s < 3; ++s) {
      u[s] = Cell("MHD_U", nb, NU, 1, ny + 2 * NG, nx + 2 * NG);
      bx[s] = Cell("MHD_BxFace", nb, 1, 1, ny + 2 * NG, nx + 1 + 2 * NG);
      by[s] = Cell("MHD_ByFace", nb, 1, 1, ny + 1 + 2 * NG, nx + 2 * NG);
      Kokkos::deep_copy(u[s], std::numeric_limits<double>::quiet_NaN());
      Kokkos::deep_copy(bx[s], std::numeric_limits<double>::quiet_NaN());
      Kokkos::deep_copy(by[s], std::numeric_limits<double>::quiet_NaN());
    }
    q = Cell("MHD_primitive", nb, NQ, 1, ny + 2 * NG, nx + 2 * NG);
    sx = Cell("MHD_MC_x", nb, NQ, 1, ny + 2 * NG, nx + 2 * NG);
    sy = Cell("MHD_MC_y", nb, NQ, 1, ny + 2 * NG, nx + 2 * NG);
    fx = Cell("MHD_Fx", nb, NU, 1, ny, nx + 1);
    fy = Cell("MHD_Fy", nb, NU, 1, ny + 1, nx);
    ez = Cell("MHD_EdgeZ_E", nb, 1, 1, ny + 1, nx + 1);
    if (contact) {
      // One transverse face layer; A{view,1}: x i=0..nx,j=-1..ny;
      // y i=-1..nx,j=0..ny. Variable0=instantaneous Ez, variable1=vnorm.
      ctx = Cell("MHD_contact_x_Ez_vnorm", nb, 2, 1, ny + 2, nx + 3);
      cty = Cell("MHD_contact_y_Ez_vnorm", nb, 2, 1, ny + 3, nx + 2);
    }
    starts = Kokkos::View<int **>("MHD_global_start", nb, 2);
    auto h = Kokkos::create_mirror_view(starts);
    for (int b = 0; b < nb; ++b) {
      h(b, 0) = blocks[b].ix * nx;
      h(b, 1) = blocks[b].iy * ny;
    }
    Kokkos::deep_copy(starts, h);
  }
  Cell field(int id, int s) {
    return id == 0   ? u[s]
           : id == 1 ? bx[s]
           : id == 2 ? by[s]
           : id == 3 ? fx
           : id == 4 ? fy
                     : ez;
  }
};
struct MMesh {
  Mesh topology;
  Config c;
  int rank, size, nbx, nby;
  std::vector<MPack> packs;
  explicit MMesh(Config cfg)
      : topology(cfg, false), c(std::move(cfg)), rank(topology.rank),
        size(topology.size), nbx(topology.nbx), nby(topology.nby) {
    std::vector<std::vector<Block>> g(c.packs);
    for (auto b : topology.all)
      if (b.owner == rank)
        g[b.pack].push_back(b);
    for (auto &b : g)
      packs.emplace_back(b, c.bx, c.by, c.ct == "uct_contact");
  }
};
KOKKOS_INLINE_FUNCTION Q recover(A u, A bx, A by, int b, int j, int i,
                                 double gamma) {
  Q q;
  q[0] = u(b, 0, j, i);
  double k = 0, m = 0;
  for (int d = 0; d < 3; ++d) {
    q[d + 1] = u(b, d + 1, j, i) / q[0];
    k += q[d + 1] * q[d + 1];
  }
  q[5] = .5 * (bx(b, 0, j, i) + bx(b, 0, j, i + 1));
  q[6] = .5 * (by(b, 0, j, i) + by(b, 0, j + 1, i));
  q[7] = u(b, 5, j, i);
  for (int d = 0; d < 3; ++d)
    m += q[5 + d] * q[5 + d];
  q[4] = (gamma - 1) * ((u(b, 4, j, i) - .5 * q[0] * k) - .5 * m);
  return q;
}
} // namespace map::mhd
