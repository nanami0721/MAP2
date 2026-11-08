#pragma once
#include <Kokkos_Core.hpp>
#ifndef MAP_NDIM
#define MAP_NDIM 2
#endif
#ifndef MAP_NCOMP
#define MAP_NCOMP 3
#endif
namespace map::nd {
constexpr int D = MAP_NDIM, V = MAP_NCOMP, G = 2;
static_assert((D == 1 && V >= 1 && V <= 3) || (D == 2 && (V == 2 || V == 3)) ||
                  (D == 3 && V == 3),
              "illegal D,V pair");
// State indices are the sole authoritative naming contract.
constexpr int RHO = 0, MOM = 1, EN = 1 + V, CB = 2 + V, QB = 2 + V;
constexpr int CT_NVAR = D, CT_VN = D - 1;
KOKKOS_INLINE_FUNCTION constexpr int ct_slot(int normal, int transverse) {
  return transverse < normal ? transverse : transverse - 1;
}
constexpr int NU = 2 + 2 * V - D, NE = 2 + V, NQ = 2 + 2 * V;
KOKKOS_INLINE_FUNCTION constexpr int ext(int a, int n, int g = 0) {
  return a < D ? n + 2 * g : 1;
}
KOKKOS_INLINE_FUNCTION constexpr int ghost(int a) { return a < D ? G : 0; }
KOKKOS_INLINE_FUNCTION constexpr int eps(int a, int b, int e) {
  return (a == b || a == e || b == e) ? 0 : ((a + 1) % 3 == b ? 1 : -1);
}
// Edge e exists when its two transverse axes are active, including Ez for 2D2V.
KOKKOS_INLINE_FUNCTION constexpr bool edge_active(int e) {
  return (e + 1) % 3 < D && (e + 2) % 3 < D;
}
} // namespace map::nd
