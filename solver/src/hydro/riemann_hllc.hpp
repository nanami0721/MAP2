#pragma once
#include "eos/ideal_gas.hpp"
namespace map {
template <int axis>
KOKKOS_INLINE_FUNCTION State physical_flux(const State &q, const State &u) {
  State f;
  double vn = q[axis + 1];
  for (int n = 0; n < 5; ++n)
    f[n] = u[n] * vn;
  f[axis + 1] += q[4];
  f[4] += q[4] * vn;
  return f;
}
KOKKOS_INLINE_FUNCTION bool small_den(double d, double scale) {
  return absd(d) <= 64 * 2.2204460492503131e-16 * maxd(scale, 1e-300);
}
template <int axis>
KOKKOS_INLINE_FUNCTION State riemann(const State &l, const State &r,
                                     IdealGas eos, bool force_hlle,
                                     int &hlle, int &failure) {
  State ul = conservative(l, eos), ur = conservative(r, eos),
        fl = physical_flux<axis>(l, ul), fr = physical_flux<axis>(r, ur);
  double vl = l[axis + 1], vr = r[axis + 1],
         cl = Kokkos::sqrt(eos.gamma * l[4] / l[0]),
         cr = Kokkos::sqrt(eos.gamma * r[4] / r[0]);
  double sl = mind(vl - cl, vr - cr), sr = maxd(vl + cl, vr + cr);
  if (sl >= 0)
    return fl;
  if (sr <= 0)
    return fr;
  bool fallback = force_hlle;
  double dl = l[0] * (sl - vl), dr = r[0] * (sr - vr), den = dl - dr, sm = 0;
  if (!fallback) {
    if (small_den(den, absd(dl) + absd(dr)))
      fallback = true;
    else {
      sm = (r[4] - l[4] + dl * vl - dr * vr) / den;
      if (!finite(sm) || sm < sl || sm > sr)
        fallback = true;
    }
  }
  if (!fallback) {
    const State &q = sm >= 0 ? l : r;
    const State &u = sm >= 0 ? ul : ur;
    const State &f = sm >= 0 ? fl : fr;
    double sk = sm >= 0 ? sl : sr, v = q[axis + 1], d = sk - sm;
    State star;
    if (small_den(d, absd(sk) + absd(sm)))
      fallback = true;
    else {
      star[0] = q[0] * (sk - v) / d;
      double ps = q[4] + q[0] * (sk - v) * (sm - v);
      for (int n = 1; n < 4; ++n)
        star[n] = star[0] * (n == axis + 1 ? sm : q[n]);
      star[4] = ((sk - v) * u[4] - q[4] * v + ps * sm) / d;
      if (!finite(ps) || ps <= 1e-12 || !valid(primitive(star, eos)))
        fallback = true;
      else {
        State result;
        for (int n = 0; n < 5; ++n) {
          result[n] = f[n] + sk * (star[n] - u[n]);
          if (!finite(result[n]))
            failure = 1;
        }
        return result;
      }
    }
  }
  ++hlle;
  double a = mind(sl, 0), b = maxd(sr, 0), d = b - a;
  State result{};
  if (small_den(d, absd(a) + absd(b))) {
    failure = 1;
    return result;
  }
  for (int n = 0; n < 5; ++n) {
    result[n] = (b * fl[n] - a * fr[n] + a * b * (ur[n] - ul[n])) / d;
    if (!finite(result[n]))
      failure = 1;
  }
  return result;
}
} // namespace map
