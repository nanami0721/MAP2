#pragma once

#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>

namespace map::rt {
struct Coefficients {
  double attenuation, upstream, downstream;
};
KOKKOS_INLINE_FUNCTION Coefficients coefficients(double t) {
  if (t == 0)
    return {1, 0, 0};
  const double e = Kokkos::exp(-t);
  double u, d;
  if (t < 0.01) {
    // Alternating Taylor sums avoid cancellation of O(t) source weights.
    u = t *
        (0.5 +
         t * (-1.0 / 3 +
              t * (1.0 / 8 +
                   t * (-1.0 / 30 +
                        t * (1.0 / 144 +
                             t * (-1.0 / 840 +
                                  t * (1.0 / 5760 + t * (-1.0 / 45360))))))));
    d = t *
        (0.5 +
         t * (-1.0 / 6 +
              t * (1.0 / 24 +
                   t * (-1.0 / 120 +
                        t * (1.0 / 720 +
                             t * (-1.0 / 5040 +
                                  t * (1.0 / 40320 + t * (-1.0 / 362880))))))));
  } else {
    const double f = -Kokkos::expm1(-t) / t;
    u = f - e;
    d = 1 - f;
  }
  return {e, u, d};
}

enum class FormalScheme { linear, bezier2 };

inline FormalScheme parse_formal_scheme(const std::string &name) {
  if (name == "linear")
    return FormalScheme::linear;
  if (name == "bezier2")
    return FormalScheme::bezier2;
  throw std::runtime_error("unknown RT formal scheme: " + name);
}

struct BezierWeights {
  double attenuation, upstream, control, downstream;
};

KOKKOS_INLINE_FUNCTION BezierWeights bezier_weights(double depth) {
  const double attenuation = Kokkos::exp(-depth);
  if (depth <= 1) {
    // Integrate the Taylor expansion of exp(-depth*x) against each Bernstein
    // basis function. x is normalized depth measured back from the target.
    double u = depth / 3, c = u, d = u;
    double du = u, dc = c, dd = d;
    for (int k = 0; k < 18; ++k) {
      const double factor = -depth / ((k + 1) * (k + 4));
      du *= factor * (k + 3);
      dc *= factor * (k + 2);
      dd *= factor * (k + 1);
      u += du;
      c += dc;
      d += dd;
    }
    return {attenuation, u, c, d};
  }
  const double loss = -Kokkos::expm1(-depth);
  const double first = loss / depth - attenuation;
  const double second = 2 * (first / depth) - attenuation;
  return {attenuation, second, 2 * (first - second), loss - 2 * first + second};
}

struct RayMaterial {
  double source = 0, chi = 0;
};

// Control at the middle endpoint of the segment, viewed from either
// direction. Taking the weighted combination of the two secants is exact for
// a quadratic on a nonuniform stencil. Clip its excursion before subtraction.
KOKKOS_INLINE_FUNCTION double bounded_control(double previous, double middle,
                                              double next, double back,
                                              double forward) {
  const double left = middle - previous, right = next - middle;
  if ((left > 0 && right <= 0) || (left < 0 && right >= 0) || left == 0)
    return middle;
  // Same-sign secants take the clipped one-sided limit at zero forward
  // optical depth. With fixed endpoint sources this matches forward > 0.
  if (forward == 0)
    return previous;
  const double ratio = back / forward;
  const double forward_share = ratio <= 1 ? ratio / (1 + ratio)
                                           : 1 / (1 + forward / back);
  const double backward_share = 1 - forward_share;
  const double first = 0.5 * backward_share * Kokkos::abs(left);
  const double second = (0.5 * forward_share * Kokkos::abs(right)) * ratio;
  const double span = Kokkos::abs(left);
  if (!(second < span - first))
    return previous;
  const double excursion = first + second;
  return left > 0 ? Kokkos::max(previous, middle - excursion)
                  : Kokkos::min(previous, middle + excursion);
}

KOKKOS_INLINE_FUNCTION double bezier_depth(double up, double control,
                                           double here, double distance) {
  const double largest = Kokkos::max(up, Kokkos::max(control, here));
  const double mean = largest -
      ((largest - up) / 3 + (largest - control) / 3 + (largest - here) / 3);
  return mean * distance;
}

struct FormalSegment {
  double depth, attenuation, emission;
  KOKKOS_INLINE_FUNCTION double propagate(double incoming) const {
    return depth == 0 ? incoming : attenuation * incoming + emission;
  }
};

KOKKOS_INLINE_FUNCTION FormalSegment linear_segment(RayMaterial up,
                                                     RayMaterial here,
                                                     double distance) {
  const double smaller = Kokkos::min(up.chi, here.chi);
  const double depth = (smaller + .5 * Kokkos::abs(here.chi - up.chi)) * distance;
  auto c = coefficients(depth);
  return {depth, c.attenuation, c.upstream * up.source + c.downstream * here.source};
}

KOKKOS_INLINE_FUNCTION FormalSegment bezier_segment(RayMaterial up,
                                                     RayMaterial here,
                                                     RayMaterial down,
                                                     double distance,
                                                     double forward) {
  if (forward <= 0)
    return linear_segment(up, here, distance);
  const double control_chi = bounded_control(up.chi, here.chi, down.chi,
                                             distance, forward);
  const double depth = bezier_depth(up.chi, control_chi, here.chi, distance);
  if (depth == 0)
    return {0, 1, 0};
  const double forward_control = bounded_control(down.chi, here.chi, up.chi,
                                                 forward, distance);
  const double forward_depth = bezier_depth(here.chi, forward_control, down.chi,
                                            forward);
  if (!Kokkos::isfinite(forward_depth)) {
    auto c = coefficients(depth);
    return {depth, c.attenuation, c.upstream * up.source + c.downstream * here.source};
  }
  const double control_source = bounded_control(up.source, here.source, down.source,
                                                depth, forward_depth);
  auto c = bezier_weights(depth);
  return {depth, c.attenuation, c.upstream * up.source + c.control * control_source +
                                   c.downstream * here.source};
}

KOKKOS_INLINE_FUNCTION double midpoint_from_neighbors(double lower, double upper,
                                                       double outside_lower,
                                                       double outside_upper,
                                                       double lower_spacing,
                                                       double upper_spacing,
                                                       double span) {
  const double left = bounded_control(upper, lower, outside_lower, span, lower_spacing);
  const double right = bounded_control(lower, upper, outside_upper, span, upper_spacing);
  return .25 * lower + .25 * left + .25 * right + .25 * upper;
}
} // namespace map::rt
