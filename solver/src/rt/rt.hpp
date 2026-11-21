#pragma once
#include "formal.hpp"
#include "upstream.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace map::rt {
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double sigma_sb = 5.670374419e-5;
constexpr int dimensions = MAP_NDIM;
using Scalar = Kokkos::View<double **, Kokkos::LayoutRight>; // [block=1,node]
using Intensity =
    Kokkos::View<double ***, Kokkos::LayoutRight>; // [angle,block=1,node]
using Vectors = Kokkos::View<double **, Kokkos::LayoutRight>;
struct Geometry {
  int n[3] = {1, 1, 1};
  double lower[3] = {0, 0, 0}, upper[3] = {1, 1, 1};
  Vectors
      coordinates; // [axis,max(n)] owns coordinate storage on execution space
  int nodes() const { return n[0] * n[1] * n[2]; }
  int index(int x, int y, int z) const { return (z * n[1] + y) * n[0] + x; }
  Geometry(const std::vector<int> &shape, const std::vector<double> &lo,
           const std::vector<double> &hi) {
    if (shape.size() != dimensions || lo.size() != dimensions ||
        hi.size() != dimensions)
      throw std::runtime_error("geometry dimension mismatch");
    int maxn = 1;
    long long count = 1;
    for (int d = 0; d < dimensions; ++d) {
      if (shape[d] < 1 || shape[d] > 100000 || !std::isfinite(lo[d]) ||
          !std::isfinite(hi[d]) || !(hi[d] > lo[d]))
        throw std::runtime_error("invalid geometry");
      n[d] = shape[d] + 2;
      lower[d] = lo[d];
      upper[d] = hi[d];
      maxn = std::max(maxn, n[d]);
      count *= n[d];
    }
    if (count > std::numeric_limits<int>::max())
      throw std::runtime_error("geometry too large");
    coordinates = Vectors("rt_coordinates", 3, maxn);
    auto h = Kokkos::create_mirror_view(coordinates);
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < n[d]; ++i)
        h(d, i) = d < dimensions
                      ? (i == 0 ? lower[d]
                         : i == n[d] - 1
                             ? upper[d]
                             : lower[d] + (i - .5) * (upper[d] - lower[d]) /
                                              (n[d] - 2))
                      : 0;
    Kokkos::deep_copy(coordinates, h);
  }
};
struct Medium {
  Scalar temperature, chi, source;
  explicit Medium(int nodes)
      : temperature("rt_T", 1, nodes), chi("rt_chi", 1, nodes),
        source("rt_B", 1, nodes) {}
};
struct Angles {
  Vectors direction;
  Kokkos::View<double *> weight;
  int size() const { return weight.extent_int(0); }
};
struct Boundary {
  Intensity incoming;
  Boundary(int angles, int nodes) : incoming("rt_boundary", angles, 1, nodes) {}
};
struct Results {
  Intensity intensity;
  std::vector<InterpolationCounts> upstream_interpolation;
  Scalar J, Qabs, Qdiv;
  Vectors F;
  double initialization_seconds = 0, sweep_seconds = 0, moment_seconds = 0,
         validation_seconds = 0;
  Results(int angles, int nodes)
      : intensity("rt_I", angles, 1, nodes), J("rt_J", 1, nodes),
        Qabs("rt_Qabs", 1, nodes), Qdiv("rt_Qdiv", 1, nodes),
        F("rt_F", nodes, 3) {}
};
// A4 was historically misnamed: retain its exact nodes as a compatibility alias.
inline std::string canonical_rule(const std::string &rule) {
  if (rule == "A4")
    return "LSE_S4";
  if (rule == "LSE_S4" || rule == "Carlson_A4" || rule == "GL" || rule == "custom")
    return rule;
  throw std::runtime_error("unknown quadrature: " + rule);
}
inline Angles make_angles(const std::string &requested_rule = "LSE_S4", int polar = 4) {
  const auto rule = canonical_rule(requested_rule);
  std::vector<std::array<double, 3>> dirs;
  std::vector<double> w;
  if (rule == "LSE_S4" || rule == "Carlson_A4") {
    const double a = rule == "Carlson_A4" ? 1.0 / 3 : sqrt((5 - sqrt(10.0)) / 15);
    const double b = rule == "Carlson_A4" ? sqrt(7.0) / 3 : sqrt((5 + 2 * sqrt(10.0)) / 15);
    for (int big = 0; big < 3; ++big)
      for (int mask = 0; mask < 8; ++mask) {
        std::array<double, 3> v{};
        for (int d = 0; d < 3; ++d)
          v[d] = ((mask >> d) & 1 ? 1 : -1) * (d == big ? b : a);
        dirs.push_back(v);
        w.push_back(4 * pi / 24);
      }
  } else if (rule == "GL") {
    if (polar < 4 || polar > 32 || polar % 2)
      throw std::runtime_error("GL polar must be even in [4,32]");
    for (int i = 0; i < polar; ++i) {
      double x = cos(pi * (i + .75) / (polar + .5)), dp = 0;
      for (int it = 0; it < 100; ++it) {
        double p = 1, pm = 0;
        for (int k = 1; k <= polar; ++k) {
          double q = ((2 * k - 1) * x * p - (k - 1) * pm) / k;
          pm = p;
          p = q;
        }
        dp = polar * (x * p - pm) / (x * x - 1);
        double next = x - p / dp;
        if (std::abs(next - x) < 2e-16) {
          x = next;
          break;
        }
        x = next;
      }
      double p = 1, pm = 0;
      for (int k = 1; k <= polar; ++k) {
        double q = ((2 * k - 1) * x * p - (k - 1) * pm) / k;
        pm = p;
        p = q;
      }
      dp = polar * (x * p - pm) / (x * x - 1);
      double wt = 2 / ((1 - x * x) * dp * dp) * 2 * pi / (2 * polar);
      // Polar axis x: all low-dimensional rays have nonzero active projection.
      for (int j = 0; j < 2 * polar; ++j) {
        double phi = 2 * pi * (j + .5) / (2 * polar), r = sqrt(1 - x * x);
        dirs.push_back({x, r * cos(phi), r * sin(phi)});
        w.push_back(wt);
      }
    }
  } else
    throw std::runtime_error("unknown quadrature");
  Angles a{Vectors("rt_angles", dirs.size(), 3),
           Kokkos::View<double *>("rt_weights", w.size())};
  auto hd = Kokkos::create_mirror_view(a.direction);
  auto hw = Kokkos::create_mirror_view(a.weight);
  for (size_t i = 0; i < w.size(); ++i) {
    for (int d = 0; d < 3; ++d)
      hd(i, d) = dirs[i][d];
    hw(i) = w[i];
  }
  Kokkos::deep_copy(a.direction, hd);
  Kokkos::deep_copy(a.weight, hw);
  return a;
}
inline void validate_angles(const Angles &a) {
  auto n =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.direction);
  auto w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.weight);
  double sum = 0;
  for (int q = 0; q < a.size(); ++q) {
    double norm = 0, proj = 0;
    for (int d = 0; d < 3; ++d) {
      if (!std::isfinite(n(q, d)))
        throw std::runtime_error("nonfinite ray");
      norm += n(q, d) * n(q, d);
      if (d < dimensions)
        proj += n(q, d) * n(q, d);
    }
    if (std::abs(norm - 1) > 5e-14 || proj == 0 || !std::isfinite(w(q)) ||
        w(q) <= 0)
      throw std::runtime_error("invalid unit ray or weight");
    sum += w(q);
  }
  if (std::abs(sum - 4 * pi) > 5e-12)
    throw std::runtime_error("weights must sum to 4pi");
}
inline void validate_medium(Medium &m) {
  auto t =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.temperature);
  auto c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.chi);
  auto b = Kokkos::create_mirror_view(m.source);
  for (size_t p = 0; p < t.extent(1); ++p) {
    if (!std::isfinite(t(0, p)) || t(0, p) <= 0 || !std::isfinite(c(0, p)) ||
        c(0, p) < 0)
      throw std::runtime_error(
          "T must be positive finite; chi nonnegative finite");
    b(0, p) = sigma_sb / pi * std::pow(t(0, p), 4);
    if (!std::isfinite(b(0, p)))
      throw std::runtime_error("Planck source overflow");
  }
  Kokkos::deep_copy(m.source, b);
}
inline void sweep_direction(const Geometry &g, const Medium &m, const Angles &a,
                            const Boundary &boundary, int q, Results &r,
                            FormalScheme scheme = FormalScheme::linear,
                            UpstreamScheme upstream_scheme = UpstreamScheme::linear) {
  auto hn =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.direction);
  int sign[3] = {1, 1, 1};
  for (int d = 0; d < dimensions; ++d)
    sign[d] = hn(q, d) < 0 ? -1 : 1;
  const int nx = g.n[0], ny = g.n[1], nz = g.n[2], levels = nx + ny + nz - 2;
  std::vector<std::vector<int>> waves(levels);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        int v[3] = {i, j, k}, level = 0;
        for (int d = 0; d < dimensions; ++d)
          level += sign[d] > 0 ? v[d] : g.n[d] - 1 - v[d];
        waves[level].push_back(g.index(i, j, k));
      }
  Kokkos::View<int *> ids("rt_wavefront_nodes", g.nodes());
  auto hi = Kokkos::create_mirror_view(ids);
  int count = 0;
  std::vector<int> offsets{0};
  for (const auto &v : waves) {
    for (int p : v)
      hi(count++) = p;
    offsets.push_back(count);
  }
  Kokkos::deep_copy(ids, hi);
  Kokkos::View<int *> errors("rt_sweep_errors", 1);
  Kokkos::deep_copy(errors, 0);
  const bool quadratic = upstream_scheme == UpstreamScheme::limited_quadratic;
  Kokkos::View<InterpolationCounts *> interpolation_counts;
  if (quadratic)
    interpolation_counts = decltype(interpolation_counts)("rt_upstream_counts", g.nodes());
  auto coords = g.coordinates;
  auto chi = m.chi;
  auto B = m.source;
  auto I = r.intensity;
  auto incoming = boundary.incoming;
  auto n = a.direction;
  for (int level = 0; level < levels; ++level) {
    int start = offsets[level], end = offsets[level + 1];
    Kokkos::parallel_for(
        "rt_sc_wavefront", Kokkos::RangePolicy<>(start, end),
        KOKKOS_LAMBDA(int item) {
          int p = ids(item), idx[3] = {p % nx, (p / nx) % ny, p / (nx * ny)},
              nn[3] = {nx, ny, nz}, sgn[3] = {1, 1, 1};
          bool inflow = false;
          for (int d = 0; d < dimensions; ++d) {
            sgn[d] = n(q, d) < 0 ? -1 : 1;
            if (n(q, d) != 0 && idx[d] == (sgn[d] > 0 ? 0 : nn[d] - 1))
              inflow = true;
          }
          if (inflow) {
            I(q, 0, p) = incoming(q, 0, p);
            return;
          }
          double ds = 1.7976931348623157e308;
          int plane = -1;
          for (int d = 0; d < dimensions; ++d)
            if (n(q, d) != 0) {
              double step =
                  (coords(d, idx[d]) - coords(d, idx[d] - sgn[d])) / n(q, d);
              if (step < ds) {
                ds = step;
                plane = d;
              }
            }
          int base[3] = {idx[0], idx[1], idx[2]};
          double frac[3] = {0, 0, 0};
          for (int d = 0; d < dimensions; ++d)
            if (n(q, d) != 0) {
              if (d == plane) {
                base[d] = idx[d] - sgn[d];
              } else {
                double h = coords(d, idx[d]) - coords(d, idx[d] - sgn[d]);
                frac[d] = n(q, d) * ds / h;
                if (frac[d] < -1e-12 || frac[d] > 1 + 1e-12) {
                  Kokkos::atomic_inc(&errors(0));
                  return;
                } /* Clamp roundoff only after checking convexity. */
                if (frac[d] < 0)
                  frac[d] = 0;
                if (frac[d] > 1)
                  frac[d] = 1;
              }
            }
          double iu = 0, bu = 0, cu = 0;
          for (int mask = 0; mask < (1 << dimensions); ++mask) {
            double wt = 1;
            int v[3] = {base[0], base[1], base[2]};
            for (int d = 0; d < dimensions; ++d) {
              if (d == plane || n(q, d) == 0) {
                if (mask & (1 << d))
                  wt = 0;
              } else if (mask & (1 << d)) {
                v[d] -= sgn[d];
                wt *= frac[d];
              } else
                wt *= 1 - frac[d];
            }
            if (wt == 0)
              continue;
            int up = (v[2] * ny + v[1]) * nx + v[0];
            if (!quadratic)
              iu += wt * I(q, 0, up);
            bu += wt * B(0, up);
            cu += wt * chi(0, up);
          }
          if (quadratic) {
            TransverseShape shape;
            int donor[3][3]{};
            int transverse[2] = {-1, -1}, count = 0;
            for (int d = 0; d < dimensions; ++d) {
              donor[d][0] = base[d];
              if (d == plane)
                continue;
              transverse[count] = d;
              auto &axis = shape.axis[count++];
              if (frac[d] <= 0)
                continue;
              donor[d][0] = idx[d] - sgn[d];
              if (frac[d] >= 1)
                continue;
              donor[d][1] = idx[d];
              axis = {2, 1-frac[d], 0};
              const int outer = donor[d][0] - sgn[d];
              if (outer < 0 || outer >= nn[d])
                continue;
              donor[d][2] = outer;
              const double h = coords(d, donor[d][1]) - coords(d, donor[d][0]);
              const double extension = coords(d, donor[d][0]) - coords(d, outer);
              axis = {3, axis.fraction, extension / h};
            }
            double sample[9]{};
            for (int j = 0; j < shape.axis[1].size; ++j)
              for (int i = 0; i < shape.axis[0].size; ++i) {
                int v[3]{};
                for (int d = 0; d < dimensions; ++d)
                  v[d] = donor[d][d == transverse[0] ? i : (d == transverse[1] ? j : 0)];
                const int up = (v[2] * ny + v[1]) * nx + v[0];
                sample[3*j+i] = I(q, 0, up);
              }
            InterpolationCounts counts;
            iu = transverse_value(sample, limited_transverse_weights(sample, shape, counts));
            interpolation_counts(p) = counts;
          }
          if (scheme == FormalScheme::bezier2) {
            double forward = std::numeric_limits<double>::max();
            int next_plane = -1;
            for (int d = 0; d < dimensions; ++d) {
              if (n(q, d) == 0)
                continue;
              const int next = idx[d] + sgn[d];
              if (next < 0 || next >= nn[d]) {
                next_plane = -1;
                break;
              }
              const double step = (coords(d, next) - coords(d, idx[d])) / n(q, d);
              if (step < forward) {
                forward = step;
                next_plane = d;
              }
            }
            RayMaterial after;
            if (next_plane < 0)
              forward = 0;
            else {
              for (int d = 0; d < dimensions; ++d) {
                frac[d] = n(q, d) == 0 ? 0 :
                    Kokkos::min(1., n(q, d) * forward /
                        (coords(d, idx[d] + sgn[d]) - coords(d, idx[d])));
              }
              for (int mask = 0; mask < (1 << dimensions); ++mask) {
                double weight = 1;
                int v[3] = {idx[0], idx[1], idx[2]};
                for (int d = 0; d < dimensions; ++d) {
                  if (d == next_plane) {
                    if (mask & (1 << d))
                      weight = 0;
                    v[d] += sgn[d];
                  } else if (mask & (1 << d)) {
                    weight *= frac[d];
                    v[d] += sgn[d];
                  } else
                    weight *= 1 - frac[d];
                }
                if (weight > 0) {
                  const int down = (v[2] * ny + v[1]) * nx + v[0];
                  after.source += weight * B(0, down);
                  after.chi += weight * chi(0, down);
                }
              }
            }
            auto segment = bezier_segment({bu, cu}, {B(0, p), chi(0, p)}, after, ds, forward);
            if (!Kokkos::isfinite(segment.depth) || segment.depth < 0) {
              Kokkos::atomic_inc(&errors(0));
              return;
            }
            I(q, 0, p) = segment.propagate(iu);
            return;
          }
          double tau = (0.5 * cu + 0.5 * chi(0, p)) * ds;
          if (!Kokkos::isfinite(tau) || tau < 0) {
            Kokkos::atomic_inc(&errors(0));
            return;
          }
          auto c = coefficients(tau);
          I(q, 0, p) = tau == 0 ? iu
                                : c.attenuation * iu + c.upstream * bu +
                                      c.downstream * B(0, p);
        });
    Kokkos::fence();
  }
  auto he = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), errors);
  if (he(0))
    throw std::runtime_error("invalid SC geometry, convexity or optical depth");
  if (quadratic) {
    r.upstream_interpolation.resize(a.size());
    r.upstream_interpolation[q] = sum_interpolation_counts(interpolation_counts);
  }
}
inline void moments(const Geometry &g, const Medium &m, const Angles &a,
                    Results &r) {
  auto I = r.intensity;
  auto w = a.weight;
  auto n = a.direction;
  auto J = r.J;
  auto F = r.F;
  auto Q = r.Qabs;
  auto B = m.source;
  auto chi = m.chi;
  int na = a.size();
  Kokkos::parallel_for(
      "rt_moments", g.nodes(), KOKKOS_LAMBDA(int p) {
        double j = 0, f[3] = {0, 0, 0};
        for (int q = 0; q < na; ++q) {
          double wi = w(q) * I(q, 0, p);
          j += wi;
          for (int d = 0; d < 3; ++d)
            f[d] += wi * n(q, d);
        }
        J(0, p) = j / (4 * pi);
        Q(0, p) = chi(0, p) * (j - 4 * pi * B(0, p));
        for (int d = 0; d < 3; ++d)
          F(p, d) = f[d];
      });
  Kokkos::fence();
  auto coords = g.coordinates;
  auto Qdiv = r.Qdiv;
  const int nx = g.n[0], ny = g.n[1], nz = g.n[2];
  Kokkos::parallel_for(
      "rt_flux_divergence", g.nodes(), KOKKOS_LAMBDA(int p) {
        int v[3] = {p % nx, (p / nx) % ny, p / (nx * ny)}, nn[3] = {nx, ny, nz},
            stride[3] = {1, nx, nx * ny};
        double div = 0;
        bool interior = true;
        for (int d = 0; d < dimensions; ++d)
          if (v[d] == 0 || v[d] == nn[d] - 1)
            interior = false;
        if (interior)
          for (int d = 0; d < dimensions; ++d) {
            double fm = v[d] == 1 ? F(p - stride[d], d)
                                  : .5 * (F(p, d) + F(p - stride[d], d));
            double fp = v[d] == nn[d] - 2
                            ? F(p + stride[d], d)
                            : .5 * (F(p, d) + F(p + stride[d], d));
            double dx = (coords(d, nn[d] - 1) - coords(d, 0)) / (nn[d] - 2);
            div += (fp - fm) / dx;
          }
        Qdiv(0, p) = interior ? -div : 0;
      });
  Kokkos::fence();
}
inline Results solve(const Geometry &g, Medium &m, const Angles &a,
                     const Boundary &boundary,
                     FormalScheme scheme = FormalScheme::linear,
                     UpstreamScheme upstream_scheme = UpstreamScheme::linear) {
  Kokkos::Timer initialization_timer;
  if (a.direction.extent(0) != a.weight.extent(0) ||
      a.direction.extent(1) != 3 || a.size() < 1)
    throw std::runtime_error("angle View shape mismatch");
  if (m.temperature.extent(0) != 1 ||
      m.temperature.extent(1) != static_cast<size_t>(g.nodes()) ||
      m.chi.extent(0) != 1 ||
      m.chi.extent(1) != static_cast<size_t>(g.nodes()) ||
      m.source.extent(0) != 1 ||
      m.source.extent(1) != static_cast<size_t>(g.nodes()))
    throw std::runtime_error("medium View shape mismatch");
  if (boundary.incoming.extent(0) != static_cast<size_t>(a.size()) ||
      boundary.incoming.extent(1) != 1 ||
      boundary.incoming.extent(2) != static_cast<size_t>(g.nodes()))
    throw std::runtime_error("boundary View shape mismatch");
  auto gx =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g.coordinates);
  for (int d = 0; d < 3; ++d) {
    if (g.n[d] < (d < dimensions ? 3 : 1) || g.coordinates.extent(0) != 3 ||
        g.coordinates.extent(1) < static_cast<size_t>(g.n[d]))
      throw std::runtime_error("coordinate View shape mismatch");
    for (int i = 0; i < g.n[d]; ++i)
      if (!std::isfinite(gx(d, i)) || (i > 0 && !(gx(d, i) > gx(d, i - 1))))
        throw std::runtime_error("nonmonotone coordinates");
  }
  validate_angles(a);
  validate_medium(m);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                boundary.incoming);
  for (size_t q = 0; q < hb.extent(0); ++q)
    for (int p = 0; p < g.nodes(); ++p)
      if (!std::isfinite(hb(q, 0, p)) || hb(q, 0, p) < 0)
        throw std::runtime_error(
            "boundary intensity must be finite nonnegative");
  Results r(a.size(), g.nodes());
  r.initialization_seconds = initialization_timer.seconds();
  Kokkos::Timer timer;
  for (int q = 0; q < a.size(); ++q)
    sweep_direction(g, m, a, boundary, q, r, scheme, upstream_scheme);
  r.sweep_seconds = timer.seconds();
  timer.reset();
  moments(g, m, a, r);
  r.moment_seconds = timer.seconds();
  timer.reset();
  auto hI =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.intensity);
  for (size_t i = 0; i < hI.size(); ++i)
    if (!std::isfinite(hI.data()[i]) || hI.data()[i] < 0)
      throw std::runtime_error("nonfinite or negative formal solution");
  for (auto view : {r.J, r.Qabs, r.Qdiv}) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
    for (size_t i = 0; i < h.size(); ++i)
      if (!std::isfinite(h.data()[i]))
        throw std::runtime_error("nonfinite moment");
  }
  auto hF = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.F);
  for (size_t i = 0; i < hF.size(); ++i)
    if (!std::isfinite(hF.data()[i]))
      throw std::runtime_error("nonfinite flux");
  r.validation_seconds = timer.seconds();
  return r;
}
} // namespace map::rt
