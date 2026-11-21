#pragma once

#include <Kokkos_Core.hpp>
#include <array>
#include <vector>
#include <stdexcept>
#include <string>

namespace map::rt {
enum class UpstreamScheme { linear, limited_quadratic };

inline UpstreamScheme parse_upstream_scheme(const std::string &name) {
  if (name == "linear")
    return UpstreamScheme::linear;
  if (name == "limited_quadratic")
    return UpstreamScheme::limited_quadratic;
  throw std::runtime_error("unknown RT upstream scheme: " + name);
}

struct TransverseAxis {
  int size = 1;
  double fraction = 0, outer_ratio = 0;
};

struct TransverseShape {
  // The first axis is the first to be interpolated. It is contiguous in the
  // 3-by-3 donor tile. Each axis has 1 exact, 2 bracketing, or 3 support nodes.
  TransverseAxis axis[2];
};

struct TransverseWeights {
  double x[2]{}, y = 0;
};

struct InterpolationCounts {
  long long applied = 0, missing = 0, extrema = 0, bounds = 0;
};

inline std::vector<std::array<long long, 4>>
interpolation_record(const std::vector<InterpolationCounts> &counts) {
  std::vector<std::array<long long, 4>> record;
  record.reserve(counts.size());
  for (const auto &count : counts)
    record.push_back({count.applied, count.missing, count.extrema, count.bounds});
  return record;
}

inline InterpolationCounts sum_interpolation_counts(Kokkos::View<InterpolationCounts *> counts) {
  InterpolationCounts result;
  Kokkos::parallel_reduce("rt_count_upstream_interpolation", int(counts.extent(0)),
      KOKKOS_LAMBDA(int i, long long &applied, long long &missing,
                   long long &extrema, long long &bounds) {
        auto row = counts(i);
        applied += row.applied;
        missing += row.missing;
        extrema += row.extrema;
        bounds += row.bounds;
      }, Kokkos::Sum<long long>(result.applied), Kokkos::Sum<long long>(result.missing),
         Kokkos::Sum<long long>(result.extrema), Kokkos::Sum<long long>(result.bounds));
  return result;
}

KOKKOS_INLINE_FUNCTION double limited_fraction(const double *value,
                                                TransverseAxis axis,
                                                InterpolationCounts &counts) {
  const double theta = axis.fraction;
  if (axis.size == 1)
    return 0;
  if (axis.size == 2) {
    ++counts.missing;
    return theta;
  }
  const double inner = value[1] - value[0];
  const double outer = value[0] - value[2];
  if (!((inner > 0 && outer > 0) || (inner < 0 && outer < 0))) {
    ++counts.extrema;
    return theta;
  }
  // Nonuniform quadratic through the upwind outer point and the bracket.
  // Divide by the inner secant to obtain an effective convex weight.
  const double ratio = (outer / inner) / axis.outer_ratio;
  const double quadratic = theta +
      (theta * (theta - 1) / (1 + axis.outer_ratio)) * (1 - ratio);
  if (!(quadratic > 0 && quadratic < 1)) {
    ++counts.bounds;
    return theta;
  }
  // Approach both inactive branches continuously. Keep the full quadratic
  // away from extrema or the bracketing bounds, and preserve positive support.
  const double slope_margin = 4 * Kokkos::min(ratio, 1/ratio);
  const double range_margin = 2 * Kokkos::min(quadratic/theta,
                                            (1-quadratic)/(1-theta));
  const double correction = Kokkos::min(1., Kokkos::min(slope_margin, range_margin));
  ++counts.applied;
  return theta + correction*(quadratic-theta);
}

KOKKOS_INLINE_FUNCTION TransverseWeights linear_transverse_weights(TransverseShape shape) {
  const double x = shape.axis[0].fraction, y = shape.axis[1].fraction;
  return {{x, x}, y};
}

KOKKOS_INLINE_FUNCTION TransverseWeights limited_transverse_weights(
    const double *value, TransverseShape shape, InterpolationCounts &counts) {
  double line[3]{}, theta[3]{};
  for (int j = 0; j < shape.axis[1].size; ++j) {
    const double *row = value + 3*j;
    theta[j] = limited_fraction(row, shape.axis[0], counts);
    line[j] = theta[j] == 0 ? row[0] : row[0] + theta[j]*(row[1]-row[0]);
  }
  const double y = limited_fraction(line, shape.axis[1], counts);
  return {{theta[0], theta[1]}, y};
}

KOKKOS_INLINE_FUNCTION double transverse_value(const double *value,
                                                TransverseWeights weights) {
  const double lower = weights.x[0] == 0 ? value[0]
      : value[0] + weights.x[0]*(value[1]-value[0]);
  if (weights.y == 0)
    return lower;
  const double upper = weights.x[1] == 0 ? value[3]
      : value[3] + weights.x[1]*(value[4]-value[3]);
  return lower + weights.y*(upper-lower);
}
} // namespace map::rt
