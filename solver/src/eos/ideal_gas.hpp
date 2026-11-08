#pragma once
#include <Kokkos_Core.hpp>
namespace map {
KOKKOS_INLINE_FUNCTION double absd(double x) { return x < 0 ? -x : x; }
KOKKOS_INLINE_FUNCTION double mind(double x, double y) { return x < y ? x : y; }
KOKKOS_INLINE_FUNCTION double maxd(double x, double y) { return x > y ? x : y; }
KOKKOS_INLINE_FUNCTION bool finite(double x) {
  return x == x && absd(x) <= 1.7976931348623157e308;
}
struct State {
  double x[5];
  KOKKOS_INLINE_FUNCTION double &operator[](int n) { return x[n]; }
  KOKKOS_INLINE_FUNCTION double operator[](int n) const { return x[n]; }
};
enum class EosStatus { ok, out_of_range, nonfinite };
struct Thermo {
  double p, e, c2;
  EosStatus status;
};
struct IdealGas {
  double gamma;
  KOKKOS_INLINE_FUNCTION Thermo from_rho_e(double rho, double e) const {
    Thermo t{(gamma - 1) * rho * e, e, gamma * (gamma - 1) * e, EosStatus::ok};
    if (!finite(rho) || !finite(e))
      t.status = EosStatus::nonfinite;
    else if (rho <= 1e-12 || t.p <= 1e-12)
      t.status = EosStatus::out_of_range;
    return t;
  }
  KOKKOS_INLINE_FUNCTION Thermo from_rho_p(double rho, double p) const {
    Thermo t{p, p / ((gamma - 1) * rho), gamma * p / rho, EosStatus::ok};
    if (!finite(rho) || !finite(p))
      t.status = EosStatus::nonfinite;
    else if (rho <= 1e-12 || p <= 1e-12)
      t.status = EosStatus::out_of_range;
    return t;
  }
};
KOKKOS_INLINE_FUNCTION State conservative(const State &q, IdealGas eos) {
  State u;
  u[0] = q[0];
  double vv = 0;
  for (int d = 1; d < 4; ++d) {
    u[d] = q[0] * q[d];
    vv += q[d] * q[d];
  }
  u[4] = q[4] / (eos.gamma - 1) + .5 * q[0] * vv;
  return u;
}
KOKKOS_INLINE_FUNCTION State primitive(const State &u, IdealGas eos) {
  State q;
  q[0] = u[0];
  double vv = 0;
  for (int d = 1; d < 4; ++d) {
    q[d] = u[d] / u[0];
    vv += q[d] * q[d];
  }
  q[4] = (eos.gamma - 1) * (u[4] - .5 * u[0] * vv);
  return q;
}
KOKKOS_INLINE_FUNCTION bool valid(const State &q) {
  for (int n = 0; n < 5; ++n)
    if (!finite(q[n]))
      return false;
  return q[0] > 1e-12 && q[4] > 1e-12;
}
} // namespace map
