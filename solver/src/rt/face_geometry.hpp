#pragma once
#include "rt.hpp"

namespace map::rt::distributed {
// Global face identity is (normal,anchor). Interior anchors identify their
// positive face. Lower physical endpoints identify the exterior lower face.
struct FaceGeometry {
  int normal = 0, upstream_axis = -1;
  Id anchor = -1;
  std::array<double, 3> position{};
  Stencil upstream;
  std::array<Link, 2> target{};
  int target_count = 0;
  bool incoming = false;
};
inline bool material_center(const Geometry &g, const std::array<int, 3> &v) {
  for (int d = 0; d < dimensions; ++d)
    if (!g.periodic[d] && (v[d] == 0 || v[d] == g.n[d] - 1))
      return false;
  return true;
}
inline bool face_anchor(const Geometry &g, Id id, int normal) {
  auto v = g.coord(id);
  for (int d = 0; d < dimensions; ++d) {
    if (g.periodic[d])
      continue;
    if (v[d] == g.n[d] - 1 || (v[d] == 0 && d != normal))
      return false;
  }
  return true;
}
struct FaceBracket {
  int low = 0, high = 0;
  double upper_weight = 0;
};
inline int wrap_face_index(int i, int n) { return (i % n + n) % n; }
inline FaceBracket face_bracket(const Geometry &g, int d, double x) {
  if (d >= dimensions)
    return {};
  if (g.periodic[d]) {
    double u = (x - g.lower[d]) / g.dx[d] - .5;
    int low = int(std::floor(u));
    double f = u - low;
    if (f == 0)
      return {wrap_face_index(low, g.n[d]), wrap_face_index(low, g.n[d]), 0};
    return {wrap_face_index(low, g.n[d]), wrap_face_index(low + 1, g.n[d]), f};
  }
  if (x < g.lower[d] || x > g.upper[d]) {
    // Roundoff at an endpoint must be bounded, never broad extrapolation.
    double scale = std::max({1.0, std::abs(g.lower[d]), std::abs(g.upper[d])});
    if (x < g.lower[d] - 8 * std::numeric_limits<double>::epsilon() * scale ||
        x > g.upper[d] + 8 * std::numeric_limits<double>::epsilon() * scale)
      throw std::runtime_error("face interpolation outside physical domain");
    x = std::max(g.lower[d], std::min(g.upper[d], x));
  }
  int lo = 0, hi = g.n[d] - 1;
  while (hi - lo > 1) {
    int mid = (lo + hi) / 2;
    if (g.coordinate(d, mid) <= x)
      lo = mid;
    else
      hi = mid;
  }
  if (x == g.coordinate(d, lo))
    return {lo, lo, 0};
  if (x == g.coordinate(d, hi))
    return {hi, hi, 0};
  return {lo, hi, (x - g.coordinate(d, lo)) /
                      (g.coordinate(d, hi) - g.coordinate(d, lo))};
}
inline FaceGeometry make_face_geometry(const Geometry &g, Id anchor, int normal,
                                       const std::array<double, 3> &direction) {
  if (normal < 0 || normal >= dimensions || !face_anchor(g, anchor, normal))
    throw std::runtime_error("invalid shared face anchor");
  FaceGeometry f;
  f.anchor = anchor;
  f.normal = normal;
  auto v = g.coord(anchor);
  for (int d = 0; d < dimensions; ++d)
    f.position[d] = g.coordinate(d, v[d]);
  bool lower = !g.periodic[normal] && v[normal] == 0;
  bool upper = !g.periodic[normal] && v[normal] == g.n[normal] - 2;
  if (lower || upper) {
    f.position[normal] = lower ? g.lower[normal] : g.upper[normal];
    auto endpoint = v;
    endpoint[normal] = lower ? 0 : g.n[normal] - 1;
    f.target[0] = {g.index(endpoint), 1, false};
    f.target_count = 1;
    f.incoming = lower ? direction[normal] > 0 : direction[normal] < 0;
    if (f.incoming)
      return f;
  } else {
    f.position[normal] += .5 * g.dx[normal];
    auto next = v;
    next[normal] = (next[normal] + 1) % g.n[normal];
    f.target[0] = {anchor, .5, false};
    f.target[1] = {g.index(next), .5, next[normal] < v[normal]};
    f.target_count = 2;
  }
  // A tangent ray has zero normal flux but still has well-defined geometry.
  double distance = std::numeric_limits<double>::infinity();
  int plane_index = 0;
  for (int d = 0; d < dimensions; ++d) {
    double nd = direction[d];
    if (nd == 0)
      continue;
    double plane = 0;
    int candidate = 0;
    if (g.periodic[d]) {
      double u = (f.position[d] - g.lower[d]) / g.dx[d] - .5;
      candidate = nd > 0 ? int(std::ceil(u)) - 1 : int(std::floor(u)) + 1;
      plane = g.lower[d] + (candidate + .5) * g.dx[d];
      while (nd > 0 ? plane >= f.position[d] : plane <= f.position[d]) {
        candidate += nd > 0 ? -1 : 1;
        plane = g.lower[d] + (candidate + .5) * g.dx[d];
      }
    } else {
      // Strict upstream search deliberately skips any coincident plane.
      int lo = 0, hi = g.n[d];
      while (lo < hi) {
        int mid = (lo + hi) / 2;
        bool before = nd > 0 ? g.coordinate(d, mid) < f.position[d]
                             : g.coordinate(d, mid) <= f.position[d];
        if (before)
          lo = mid + 1;
        else
          hi = mid;
      }
      candidate = nd > 0 ? lo - 1 : lo;
      if (candidate < 0 || candidate >= g.n[d])
        continue;
      plane = g.coordinate(d, candidate);
    }
    double s = (f.position[d] - plane) / nd;
    if (!(s > 0) || !std::isfinite(s))
      throw std::runtime_error("invalid strictly upstream face distance");
    // Increasing axes and strict comparison freeze exact ties to lowest d.
    if (s < distance) {
      distance = s;
      f.upstream_axis = d;
      plane_index = candidate;
    }
  }
  if (f.upstream_axis < 0)
    throw std::runtime_error("face has no active upstream plane");
  f.upstream.ds = distance;
  std::array<FaceBracket, 3> brackets{};
  for (int d = 0; d < dimensions; ++d) {
    if (d == f.upstream_axis) {
      int id = g.periodic[d] ? wrap_face_index(plane_index, g.n[d]) : plane_index;
      brackets[d] = {id, id, 0};
    } else
      brackets[d] = face_bracket(g, d, f.position[d] - distance * direction[d]);
  }
  // Enumerate only genuinely nonzero interpolation links, at most 2^(D-1).
  for (int mask = 0; mask < (1 << dimensions); ++mask) {
    std::array<int, 3> u{};
    double weight = 1;
    for (int d = 0; d < dimensions; ++d) {
      bool high = (mask >> d) & 1;
      u[d] = high ? brackets[d].high : brackets[d].low;
      weight *= high ? brackets[d].upper_weight : 1 - brackets[d].upper_weight;
    }
    if (weight > 0) {
      if (f.upstream.count >= int(f.upstream.links.size()))
        throw std::runtime_error("face stencil overflow");
      f.upstream.links[f.upstream.count++] = {g.index(u), weight, false};
    }
  }
  double sum = 0;
  for (int k = 0; k < f.upstream.count; ++k)
    sum += f.upstream.links[k].weight;
  if (std::abs(sum - 1) > 8 * std::numeric_limits<double>::epsilon())
    throw std::runtime_error("nonconvex shared face stencil");
  return f;
}
KOKKOS_INLINE_FUNCTION double face_formal_solution(double intensity_up,
                                                  double source_up,
                                                  double chi_up,
                                                  double source_face,
                                                  double chi_face,
                                                  double distance) {
  auto c = coefficients(.5 * (chi_up + chi_face) * distance);
  return c.attenuation * intensity_up + c.upstream * source_up +
         c.downstream * source_face;
}
KOKKOS_INLINE_FUNCTION double mixed_heating(double qabs, double qface,
                                           double chi, double hmax) {
  if (chi == 0)
    return 0;
  double tau = chi * hmax / .1;
  double w = Kokkos::exp(-tau * tau);
  return w * qabs + (-Kokkos::expm1(-tau * tau)) * qface;
}
} // namespace map::rt::distributed
