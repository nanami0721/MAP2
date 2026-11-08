#pragma once
#include "mhd/state.hpp"
#include "problems/initialize.hpp"
namespace map::mhd {
inline Q initial(double x, double y, const Config &c, double time = 0) {
  constexpr double pi = 3.14159265358979323846;
  Q q;
  q[0] = 1;
  q[4] = c.pressure;
  q[1] = c.velocity_x;
  q[2] = c.velocity_y;
  q[3] = c.velocity_z;
  q[5] = c.magnetic_x;
  q[6] = c.magnetic_y;
  q[7] = c.magnetic_z;
  if (c.problem == "alfven") {
    double nx = c.wave_direction == "y"          ? 0
                : c.wave_direction == "diagonal" ? 1 / std::sqrt(2.)
                                                 : 1;
    double ny = c.wave_direction == "x"          ? 0
                : c.wave_direction == "diagonal" ? 1 / std::sqrt(2.)
                                                 : 1;
    double kx = c.wave_direction == "y" ? 0 : 2 * pi,
           ky = c.wave_direction == "x" ? 0 : 2 * pi;
    double theta = kx * x + ky * y - std::sqrt(kx * kx + ky * ky) * time;
    double s = .1 * std::sin(theta), t = .1 * std::cos(theta);
    q[4] = .1;
    q[5] = nx - ny * s;
    q[6] = ny + nx * s;
    q[7] = t;
    q[1] = ny * s;
    q[2] = -nx * s;
    q[3] = -t;
  } else if (c.problem == "brio_wu") {
    q[0] = x < .5 ? 1 : .125;
    q[4] = x < .5 ? 1 : .1;
    q[1] = q[2] = q[3] = 0;
    q[5] = .75;
    q[6] = x < .5 ? 1 : -1;
    q[7] = 0;
  } else if (c.problem == "orszag_tang") {
    q[0] = 25 / (36 * pi);
    q[4] = 5 / (12 * pi);
    q[1] = -std::sin(2 * pi * y);
    q[2] = std::sin(2 * pi * x);
    q[3] = 0;
    q[5] = -std::sin(2 * pi * y) / std::sqrt(4 * pi);
    q[6] = std::sin(4 * pi * x) / std::sqrt(4 * pi);
    q[7] = 0;
  } else if (c.problem == "field_loop") {
    q[0] = q[4] = 1;
    q[1] = 2;
    q[2] = 1;
    q[3] = q[5] = q[6] = q[7] = 0;
  } else if (c.problem == "mhd_khi") {
    double f =
        .5 * (1 + std::tanh(std::cos(2 * pi * (y - .5)) / (2 * pi * c.a)));
    double cy = std::cos(2 * pi * y) / (2 * pi * c.sigma),
           w = std::exp(-cy * cy);
    q[0] = 1 + f;
    q[1] = f - .5;
    q[2] = c.amp * std::sin(c.kx * x) * w;
    q[3] = 0;
    q[4] = 2.5;
  } else if (c.problem == "mhd_entropy") {
    q[0] =
        1 +
        .01 * std::sin(2 * pi *
                       ((x - c.velocity_x * time) + (y - c.velocity_y * time)));
  }
  return q;
}
inline double potential(double x, double y, const Config &c) {
  if (c.problem == "field_loop")
    return .001 * std::max(.3 - std::sqrt(x * x + y * y), 0.);
  throw std::runtime_error("potential unavailable");
}
inline void initialize(MMesh &m) {
  static constexpr double z[4] = {-.8611363115940526, -.3399810435848563,
                                  .3399810435848563, .8611363115940526};
  static constexpr double w[4] = {.3478548451374538, .6521451548625461,
                                  .6521451548625461, .3478548451374538};
  auto &c = m.c;
  for (auto &p : m.packs) {
    auto u = Kokkos::create_mirror_view(p.u[0]),
         bx = Kokkos::create_mirror_view(p.bx[0]),
         by = Kokkos::create_mirror_view(p.by[0]);
    std::fill(u.data(), u.data() + u.size(),
              std::numeric_limits<double>::quiet_NaN());
    std::fill(bx.data(), bx.data() + bx.size(),
              std::numeric_limits<double>::quiet_NaN());
    std::fill(by.data(), by.data() + by.size(),
              std::numeric_limits<double>::quiet_NaN());
    for (size_t b = 0; b < p.blocks.size(); ++b) {
      auto block = p.blocks[b];
      for (int j = 0; j < c.by; ++j)
        for (int i = 0; i <= c.bx; ++i) {
          double x = c.xmin + (block.ix * c.bx + i) * c.dx(),
                 y = c.ymin + (block.iy * c.by + j) * c.dy(), v = 0;
          if (c.problem == "field_loop")
            v = (potential(x, y + c.dy(), c) - potential(x, y, c)) / c.dy();
          else
            for (int t = 0; t < 4; ++t)
              v += .5 * w[t] * initial(x, y + .5 * (1 + z[t]) * c.dy(), c)[5];
          bx(b, 0, 0, j + NG, i + NG) = v;
        }
      for (int j = 0; j <= c.by; ++j)
        for (int i = 0; i < c.bx; ++i) {
          double x = c.xmin + (block.ix * c.bx + i) * c.dx(),
                 y = c.ymin + (block.iy * c.by + j) * c.dy(), v = 0;
          if (c.problem == "field_loop")
            v = -(potential(x + c.dx(), y, c) - potential(x, y, c)) / c.dx();
          else
            for (int t = 0; t < 4; ++t)
              v += .5 * w[t] * initial(x + .5 * (1 + z[t]) * c.dx(), y, c)[6];
          by(b, 0, 0, j + NG, i + NG) = v;
        }
      for (int j = 0; j < c.by; ++j)
        for (int i = 0; i < c.bx; ++i) {
          double x = c.xmin + (block.ix * c.bx + i) * c.dx(),
                 y = c.ymin + (block.iy * c.by + j) * c.dy();
          Q avg;
          for (int a = 0; a < 4; ++a)
            for (int bq = 0; bq < 4; ++bq) {
              Q q = initial(x + .5 * (1 + z[a]) * c.dx(),
                            y + .5 * (1 + z[bq]) * c.dy(), c);
              Q zc = conserved(q, c.gamma);
              for (int v = 0; v < NQ; ++v)
                avg[v] += .25 * w[a] * w[bq] * zc[v];
            }
          if (c.problem == "field_loop") {
            double bxc = .5 * (bx(b, 0, 0, j + NG, i + NG) +
                               bx(b, 0, 0, j + NG, i + 1 + NG));
            double byc = .5 * (by(b, 0, 0, j + NG, i + NG) +
                               by(b, 0, 0, j + 1 + NG, i + NG));
            avg[4] += .5 * (bxc * bxc + byc * byc);
          }
          for (int v = 0; v < NU; ++v)
            u(b, v, 0, j + NG, i + NG) = avg[v < 5 ? v : 7];
        }
    }
    Kokkos::deep_copy(p.u[0], u);
    Kokkos::deep_copy(p.bx[0], bx);
    Kokkos::deep_copy(p.by[0], by);
  }
}
} // namespace map::mhd
