#pragma once
#include "eos/ideal_gas.hpp"
namespace map {
// f and every source derivative are specific Helmholtz energy in cgs.
// Node jet index is d_x*3+d_y, x=ln rho_cgs, y=ln T.
template <class MemorySpace> struct FreeEnergyTableViews {
  Kokkos::View<const double *, MemorySpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>> logrho,
      logT;
  Kokkos::View<const double ***, Kokkos::LayoutRight, MemorySpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      jets, electrons;
  Kokkos::View<const unsigned char **, Kokkos::LayoutRight, MemorySpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      valid;
  Kokkos::View<const int **, Kokkos::LayoutRight, MemorySpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ranges;
};
struct FreeEnergySample {
  enum Code { ok, invalid, out_of_range, nonfinite, unavailable };
  Code status = ok;
  double f = 0, fx = 0, fy = 0, fxx = 0, fxy = 0, fyy = 0, ne = 0;
};
KOKKOS_INLINE_FUNCTION bool potential_coordinate(double &v, double lo,
                                                 double hi) {
  const double tol = 8 * 2.2204460492503131e-16;
  if (v < lo) {
    if (lo - v > tol * maxd(1., absd(lo)))
      return false;
    v = lo;
  }
  if (v > hi) {
    if (v - hi > tol * maxd(1., absd(hi)))
      return false;
    v = hi;
  }
  return true;
}
KOKKOS_INLINE_FUNCTION bool potential_near(double x, double node) {
  return absd(x - node) <= 8 * 2.2204460492503131e-16 * maxd(1., absd(node));
}
template <class Axis>
KOKKOS_INLINE_FUNCTION int potential_interval(double x, const Axis &axis) {
  int lo = 0, hi = axis.extent(0) - 1;
  while (hi - lo > 1) {
    int mid = (lo + hi) / 2;
    if (axis(mid) <= x)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}
KOKKOS_INLINE_FUNCTION void quintic_weights(double x, double h,
                                            double out[3][6]) {
  const double c[6][6] = {{1, 0, 0, -10, 15, -6},     {0, 1, 0, -6, 8, -3},
                          {0, 0, .5, -1.5, 1.5, -.5}, {0, 0, 0, 10, -15, 6},
                          {0, 0, 0, -4, 7, -3},       {0, 0, 0, .5, -1, .5}};
  for (int source = 0; source < 6; ++source)
    for (int derivative = 0; derivative < 3; ++derivative) {
      double v = 0;
      for (int power = 5; power >= derivative; --power) {
        double factor = 1;
        for (int k = 0; k < derivative; ++k)
          factor *= power - k;
        v = v * x + c[source][power] * factor;
      }
      int exponent = source % 3 - derivative;
      if (exponent == 1)
        v *= h;
      else if (exponent == 2)
        v *= h * h;
      else if (exponent == -1)
        v /= h;
      else if (exponent == -2)
        v /= h * h;
      out[derivative][source] = v;
    }
}
KOKKOS_INLINE_FUNCTION void cubic_weights(double x, double h, double out[4]) {
  double x2 = x * x, x3 = x2 * x;
  out[0] = 1 - 3 * x2 + 2 * x3;
  out[1] = (x - 2 * x2 + x3) * h;
  out[2] = 3 * x2 - 2 * x3;
  out[3] = (-x2 + x3) * h;
}
template <class MemorySpace>
KOKKOS_INLINE_FUNCTION FreeEnergySample
sample_free_energy(const FreeEnergyTableViews<MemorySpace> &v, double rho,
                   double T, int fixed_i = -1, int fixed_j = -1) {
  FreeEnergySample a;
  if (!finite(rho) || !finite(T)) {
    a.status = FreeEnergySample::nonfinite;
    return a;
  }
  if (!(rho > 0) || !(T > 0)) {
    a.status = FreeEnergySample::invalid;
    return a;
  }
  int nr = v.logrho.extent(0), nt = v.logT.extent(0);
  if (nr < 2 || nt < 2) {
    a.status = FreeEnergySample::unavailable;
    return a;
  }
  double x = Kokkos::log(rho), y = Kokkos::log(T);
  if (!potential_coordinate(x, v.logrho(0), v.logrho(nr - 1)) ||
      !potential_coordinate(y, v.logT(0), v.logT(nt - 1))) {
    a.status = FreeEnergySample::out_of_range;
    return a;
  }
  int i = potential_interval(x, v.logrho), j = potential_interval(y, v.logT);
  if (i + 1 < nr - 1 && potential_near(x, v.logrho(i + 1))) {
    x = v.logrho(i + 1);
    ++i;
  } else if (potential_near(x, v.logrho(i)))
    x = v.logrho(i);
  if (j + 1 < nt - 1 && potential_near(y, v.logT(j + 1))) {
    y = v.logT(j + 1);
    ++j;
  } else if (potential_near(y, v.logT(j)))
    y = v.logT(j);
  if (fixed_i >= 0)
    i = fixed_i;
  if (fixed_j >= 0)
    j = fixed_j;
  int chosen_i = -1, chosen_j = -1;
  for (int di = 0; di < 2; ++di)
    for (int dj = 0; dj < 2; ++dj) {
      if (di && (fixed_i >= 0 || i == 0 || !potential_near(x, v.logrho(i))))
        continue;
      if (dj && (fixed_j >= 0 || j == 0 || !potential_near(y, v.logT(j))))
        continue;
      int ii = i - di, jj = j - dj;
      bool valid = true;
      for (int u = 0; u < 2; ++u)
        for (int w = 0; w < 2; ++w)
          valid &= v.valid(ii + u, jj + w) != 0;
      if (valid && chosen_i < 0) {
        chosen_i = ii;
        chosen_j = jj;
      }
    }
  if (chosen_i < 0) {
    a.status = FreeEnergySample::invalid;
    return a;
  }
  i = chosen_i;
  j = chosen_j;
  double hx = v.logrho(i + 1) - v.logrho(i), hy = v.logT(j + 1) - v.logT(j),
         u = (x - v.logrho(i)) / hx, w = (y - v.logT(j)) / hy;
  double wx[3][6], wy[3][6];
  quintic_weights(u, hx, wx);
  quintic_weights(w, hy, wy);
  for (int s = 0; s < 6; ++s)
    for (int t = 0; t < 6; ++t) {
      double f = v.jets(i + s / 3, j + t / 3, (s % 3) * 3 + t % 3);
      a.f += f * wx[0][s] * wy[0][t];
      a.fx += f * wx[1][s] * wy[0][t];
      a.fy += f * wx[0][s] * wy[1][t];
      a.fxx += f * wx[2][s] * wy[0][t];
      a.fxy += f * wx[1][s] * wy[1][t];
      a.fyy += f * wx[0][s] * wy[2][t];
    }
  double ex[4], ey[4], lnne = 0;
  cubic_weights(u, hx, ex);
  cubic_weights(w, hy, ey);
  for (int s = 0; s < 4; ++s)
    for (int t = 0; t < 4; ++t)
      lnne += v.electrons(i + s / 2, j + t / 2, (s % 2) * 2 + t % 2) * ex[s] *
              ey[t];
  a.ne = Kokkos::exp(lnne);
  if (!finite(a.f) || !finite(a.fx) || !finite(a.fy) || !finite(a.fxx) ||
      !finite(a.fxy) || !finite(a.fyy) || !finite(a.ne))
    a.status = FreeEnergySample::nonfinite;
  return a;
}
} // namespace map
