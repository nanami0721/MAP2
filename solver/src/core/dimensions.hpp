#pragma once
#include <Kokkos_Core.hpp>
namespace map {
#ifndef MAP_NDIM
#define MAP_NDIM 2
#endif
template <int D> struct Dimensions {
  static_assert(D >= 1 && D <= 3, "NDIM must be 1,2,3");
  static constexpr int ndim = D;
  KOKKOS_INLINE_FUNCTION static constexpr bool active(int axis) {
    return axis < D;
  }
  KOKKOS_INLINE_FUNCTION static constexpr int extent(int axis, int interior,
                                                     int ghosts) {
    return active(axis) ? interior + 2 * ghosts : 1;
  }
};
using Dim = Dimensions<MAP_NDIM>;
enum class Centering { Cell, FaceX, FaceY, FaceZ, EdgeX, EdgeY, EdgeZ };
struct FieldDescriptor {
  const char *name;
  int component;
  Centering centering;
  const char *units;
  int ghost;
  bool persistent;
};
inline constexpr FieldDescriptor euler_fields[5] = {
    {"rho", 0, Centering::Cell, "rho0", 2, true},
    {"mx", 1, Centering::Cell, "rho0*v0", 2, true},
    {"my", 2, Centering::Cell, "rho0*v0", 2, true},
    {"mz", 3, Centering::Cell, "rho0*v0", 2, true},
    {"E", 4, Centering::Cell, "rho0*v0^2", 2, true}};
struct Geometry {
  int start[3], n[3];
  double lower[3], dx[3];
  KOKKOS_INLINE_FUNCTION double volume() const {
    double v = 1;
    for (int d = 0; d < Dim::ndim; ++d)
      v *= dx[d];
    return v;
  }
  KOKKOS_INLINE_FUNCTION double area(int axis) const {
    return volume() / dx[axis];
  }
};
} // namespace map
