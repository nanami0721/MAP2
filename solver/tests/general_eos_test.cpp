#include "eos/general.hpp"
#include <algorithm>
#include <iostream>
#include <random>
int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    map::GeneralEos eos;
    eos.kind = 1;
    eos.unit_density = 1e-7;
    eos.unit_velocity = 1e6;
    std::mt19937_64 rng(20261107);
    std::uniform_real_distribution<double> un(0, 1);
    double maxround = 0, maxmaxwell = 0, maxderiv = 0;
    int maxit = 0;
    for (int i = 0; i < 4096; ++i) {
      double rho = std::pow(10., -10.99 + 13.98 * un(rng)),
             T = std::pow(10., std::log10(1501.) +
                                   std::log10(9999999. / 1501.) * un(rng));
      auto a = eos.from_rho_T(rho, T), b = eos.from_rho_e(rho, a.e),
           c = eos.from_rho_p(rho, a.p);
      if (a.status != map::GeneralStatus::ok ||
          b.status != map::GeneralStatus::ok ||
          c.status != map::GeneralStatus::ok) {
        std::cout << "failed sample " << i << " rho " << rho << " T " << T
                  << " statuses " << int(a.status) << "," << int(b.status)
                  << "," << int(c.status) << " iterations " << b.iterations
                  << "," << c.iterations << "\n";
        ++bad;
        continue;
      }
      maxround =
          std::max({maxround, std::abs(b.e / a.e - 1), std::abs(c.p / a.p - 1),
                    std::abs(b.T / T - 1), std::abs(c.T / T - 1)});
      maxit = std::max({maxit, b.iterations, c.iterations});
      double er = (a.p - T * a.p_T) / (rho * rho),
             scale = (a.e + a.p / rho) / rho;
      maxmaxwell = std::max(maxmaxwell, std::abs(a.e_rho - er) / scale);
      double eps = 1e-5;
      auto l = eos.from_rho_T(rho * (1 - eps), T),
           r = eos.from_rho_T(rho * (1 + eps), T),
           d = eos.from_rho_T(rho, T * (1 - eps)),
           u = eos.from_rho_T(rho, T * (1 + eps));
      double pr = (r.p - l.p) / (2 * eps * rho),
             pt = (u.p - d.p) / (2 * eps * T), cv = (u.e - d.e) / (2 * eps * T);
      maxderiv = std::max({maxderiv, std::abs(pr / a.p_rho - 1),
                           std::abs(pt / a.p_T - 1), std::abs(cv / a.cv - 1)});
      if (a.cv <= 0 || a.cs2 <= 0 || a.p_rho <= 0)
        ++bad;
    }
    // Unit-rescaled identical physical states, including rho below legacy1e-12.
    for (double r : {1e-18, 1e-12, 1e-7, 1e-4}) {
      auto one = eos.from_rho_T(r / eos.unit_density, 8000);
      auto other = eos;
      other.unit_density = 1;
      other.unit_velocity = 1;
      auto two = other.from_rho_T(r, 8000);
      bad += two.status != map::GeneralStatus::ok;
      bad += std::abs(one.p * eos.unit_density * eos.unit_velocity *
                          eos.unit_velocity / two.p -
                      1) > 1e-12;
      bad += std::abs(one.e * eos.unit_velocity * eos.unit_velocity / two.e -
                      1) > 1e-12;
    }
    for (double endpoint : {1., 1e9}) {
      auto endpoint_state = eos.from_rho_T(1., endpoint);
      auto endpoint_e = eos.from_rho_e(1., endpoint_state.e),
           endpoint_p = eos.from_rho_p(1., endpoint_state.p);
      bad += endpoint_e.status != map::GeneralStatus::ok ||
             endpoint_p.status != map::GeneralStatus::ok;
    }
    auto warm = eos.from_rho_T(1., 9000);
    eos.inverse_max_iterations = 0;
    bad +=
        eos.from_rho_e(1., warm.e).status != map::GeneralStatus::nonconverged;
    eos.inverse_max_iterations = 96;
    auto a = eos.from_rho_T(1., .5);
    bad += a.status != map::GeneralStatus::out_of_range;
    a = eos.from_rho_e(1., -1);
    bad += a.status != map::GeneralStatus::invalid;
    a = eos.from_rho_p(1., NAN);
    bad += a.status != map::GeneralStatus::nonfinite;
    std::cout << "samples=4096 seed=20261107 roundtrip=" << maxround
              << " Maxwell=" << maxmaxwell << " derivative_FD=" << maxderiv
              << " max_iterations=" << maxit << " failures=" << bad << "\n";
    bad += maxround > 1e-10 || maxmaxwell > 1e-12 || maxderiv > 1e-7;
  }
  Kokkos::finalize();
  return bad ? 1 : 0;
}
