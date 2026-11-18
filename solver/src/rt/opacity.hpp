#pragma once
#include <Kokkos_Core.hpp>
#include <cmath>
#include <limits>
namespace map::rt {
enum class OpacityStatus : int { ok, invalid, nonfinite, out_of_domain, invalid_cell, unavailable };
enum class OpacityKind : int { constant, power_law, continuum_table };
enum class OpacityMean : int { planck, rosseland };
struct OpacityResult {
  double kappa = 0, chi = 0, dlogk_dlogrho = 0, dlogk_dlogT = 0;
  OpacityStatus status = OpacityStatus::ok;
};
// Inputs and outputs are cgs: rho [g cm^-3], T [K], kappa [cm^2 g^-1],
// chi [cm^-1]. Derivatives belong to the selected mean/interpolant.
struct Opacity {
  OpacityKind kind = OpacityKind::constant;
  OpacityMean mean = OpacityMean::planck;
  double constant_kappa = 1, rho_ref = 1, T_ref = 1,
         rho_power = 0, T_power = 0;
  Kokkos::View<const double *> logrho, logT;
  Kokkos::View<const double ***, Kokkos::LayoutRight> logkappa; // [mean,rho,T]
  Kokkos::View<const unsigned char **, Kokkos::LayoutRight> valid_cell;
  KOKKOS_INLINE_FUNCTION OpacityResult query(double rho, double T) const {
    OpacityResult r;
    if (!Kokkos::isfinite(rho) || !Kokkos::isfinite(T)) {
      r.status = OpacityStatus::nonfinite;
      return r;
    }
    if (!(rho > 0) || !(T > 0)) {
      r.status = OpacityStatus::invalid;
      return r;
    }
    double logk = 0;
    if (kind == OpacityKind::constant) {
      r.kappa = constant_kappa;
      if (!Kokkos::isfinite(r.kappa))
        r.status = OpacityStatus::nonfinite;
      else if (r.kappa < 0)
        r.status = OpacityStatus::invalid;
    } else if (kind == OpacityKind::power_law) {
      if (!(constant_kappa > 0) || !(rho_ref > 0) || !(T_ref > 0)) {
        r.status = OpacityStatus::invalid;
        return r;
      }
      logk = Kokkos::log(constant_kappa) + rho_power*Kokkos::log(rho/rho_ref)
             + T_power*Kokkos::log(T/T_ref);
      r.kappa = Kokkos::exp(logk);
      r.dlogk_dlogrho = rho_power;
      r.dlogk_dlogT = T_power;
    } else if (kind == OpacityKind::continuum_table) {
      if (mean != OpacityMean::planck && mean != OpacityMean::rosseland) {
        r.status = OpacityStatus::invalid;
        return r;
      }
      int nr = logrho.extent_int(0), nt = logT.extent_int(0);
      if (nr < 2 || nt < 2 || logkappa.extent_int(0) != 2 ||
          logkappa.extent_int(1) != nr || logkappa.extent_int(2) != nt ||
          valid_cell.extent_int(0) != nr-1 || valid_cell.extent_int(1) != nt-1) {
        r.status = OpacityStatus::unavailable;
        return r;
      }
      double x = Kokkos::log(rho), y = Kokkos::log(T);
      if (x < logrho(0) || x > logrho(nr-1) || y < logT(0) || y > logT(nt-1)) {
        r.status = OpacityStatus::out_of_domain;
        return r;
      }
      int i = 0, j = 0, hi = nr-1;
      while (hi-i > 1) {
        int m = (i+hi)/2;
        if (logrho(m) <= x) i = m; else hi = m;
      }
      hi = nt-1;
      while (hi-j > 1) {
        int m = (j+hi)/2;
        if (logT(m) <= y) j = m; else hi = m;
      }
      // Exact knots may use an adjacent valid cell, in fixed right-first order.
      int ci = -1, cj = -1;
      for (int di = 0; di < 2; ++di)
        for (int dj = 0; dj < 2; ++dj) {
          if ((di && (i == 0 || x != logrho(i))) ||
              (dj && (j == 0 || y != logT(j))))
            continue;
          if (valid_cell(i-di, j-dj) && ci < 0) {
            ci = i-di;
            cj = j-dj;
          }
        }
      if (ci < 0) {
        r.status = OpacityStatus::invalid_cell;
        return r;
      }
      i = ci; j = cj;
      double hx = logrho(i+1)-logrho(i), hy = logT(j+1)-logT(j);
      double u = (x-logrho(i))/hx, v = (y-logT(j))/hy;
      int m = int(mean);
      double a = logkappa(m,i,j), b = logkappa(m,i+1,j),
             c = logkappa(m,i,j+1), d = logkappa(m,i+1,j+1);
      logk = (1-u)*(1-v)*a + u*(1-v)*b + (1-u)*v*c + u*v*d;
      r.kappa = Kokkos::exp(logk);
      r.dlogk_dlogrho = ((1-v)*(b-a)+v*(d-c))/hx;
      r.dlogk_dlogT = ((1-u)*(c-a)+u*(d-b))/hy;
    } else {
      r.status = OpacityStatus::unavailable;
      return r;
    }
    if (kind != OpacityKind::constant && !(r.kappa > 0)) {
      r.status = OpacityStatus::invalid; // exponent underflow is never vacuum
      return r;
    }
    r.chi = rho * r.kappa;
    if (r.kappa > 0 && r.chi == 0) {
      r.status = OpacityStatus::invalid; // product underflow is not physical vacuum
      return r;
    }
    if (!Kokkos::isfinite(r.kappa) || !Kokkos::isfinite(r.chi) ||
        !Kokkos::isfinite(r.dlogk_dlogrho) || !Kokkos::isfinite(r.dlogk_dlogT))
      r.status = OpacityStatus::nonfinite;
    return r;
  }
};
} // namespace map::rt
