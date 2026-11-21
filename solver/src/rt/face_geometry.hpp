#pragma once
#include "rt.hpp"

namespace map::rt::distributed {
// Global face identity is (normal,anchor). Interior anchors identify their
// positive face. Lower physical endpoints identify the exterior lower face.
struct FaceGeometry {
  int normal = 0, upstream_axis = -1;
  Id anchor = -1;
  std::array<double, 3> position{};
  Stencil upstream, downstream;
  UpstreamInterpolation upstream_intensity;
  std::array<Id, 2> outer_target{};
  double target_span = 0;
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
    // Target coordinates are known topologically: normal is a face, all
    // tangential coordinates are centers. Avoid recovering integer coincidence
    // from floating division on translated/non-binary meshes.
    if (d != normal)
      candidate = v[d] + (nd > 0 ? -1 : 1);
    else if (lower)
      candidate = 1; // the only non-tangent case here is outgoing
    else if (upper)
      candidate = g.n[d] - 2;
    else
      candidate = v[d] + (nd > 0 ? 0 : 1);
    if (g.periodic[d])
      plane = g.lower[d] + (candidate + .5) * g.dx[d];
    else {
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
  if (g.options.formal_scheme == FormalScheme::bezier2) {
    auto next = v;
    for (int d = 0; d < dimensions; ++d)
      next[d] += direction[d] < 0 ? -1 : 1;
    if (direction[normal] != 0) {
      if (lower)
        next[normal] = -1;
      else if (upper)
        next[normal] = g.n[normal];
      else
        next[normal] = v[normal] + (direction[normal] > 0 ? 1 : 0);
    }
    f.downstream = downstream_material_stencil(g, f.position, next, direction);
    if (f.target_count == 2 && (!g.periodic[normal] || g.n[normal] >= 3)) {
      auto outer = v;
      outer[normal] = g.periodic[normal] ? wrap_face_index(v[normal] - 1, g.n[normal])
                                        : v[normal] - 1;
      f.outer_target[0] = g.index(outer);
      outer[normal] = g.periodic[normal] ? wrap_face_index(v[normal] + 2, g.n[normal])
                                        : v[normal] + 2;
      f.outer_target[1] = g.index(outer);
      f.target_span = g.dx[normal];

    }
  }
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
  if (g.options.upstream_scheme == UpstreamScheme::limited_quadratic) {
    std::array<TransverseIndex, 3> choice{};
    for (int d = 0; d < dimensions; ++d) {
      const auto bracket = brackets[d];
      choice[d].index[0] = bracket.low;
      if (d == f.upstream_axis || bracket.low == bracket.high)
        continue;
      const int sign = direction[d] < 0 ? -1 : 1;
      choice[d] = sign > 0
          ? transverse_index(g, d, bracket.low, bracket.high, bracket.upper_weight, sign)
          : transverse_index(g, d, bracket.high, bracket.low, 1 - bracket.upper_weight, sign);
    }
    f.upstream_intensity = transverse_stencil(g, choice, f.upstream_axis);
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
