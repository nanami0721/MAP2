#include "nd/state.hpp"
#include <iostream>
#include <random>
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    map::GeneralEos eos;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(0, 1);
    double worst = 0;
    int compared = 0;
    for (int i = 0; i < 1000; ++i) {
      map::nd::Q l, r;
      l[0] = .1 + u(rng);
      r[0] = .1 + u(rng);
      l[map::nd::EN] = .1 + u(rng);
      r[map::nd::EN] = .1 + u(rng);
      l[1] = 2 * u(rng) - 1;
      r[1] = 2 * u(rng) - 1;
      long long fb = 0, fail = 0;
      auto hllc = map::nd::riemann(l, r, 0, eos, false, false, fb, fail);
      long long before = fb;
      auto hlld =
          map::nd::riemann(l, r, 0, eos, true, false, fb, fail, nullptr, true);
      if (fb != before || before)
        continue;
      ++compared;
      for (int n = 0; n < map::nd::NE; ++n)
        worst = std::max(worst, std::abs(hllc[n] - hlld[n]) /
                                    std::max(1., std::abs(hllc[n])));
    }
    std::cout << "B0 HLLD/HLLC maxflux_difference=" << worst
              << " compared=" << compared << "\n";
    bad += worst > 1e-12 || compared < 500;
    map::nd::Q uniform;
    uniform[0] = 1;
    uniform[1] = .3;
    uniform[map::nd::EN] = .7;
    uniform[map::nd::QB] = .4;
    long long fb = 0, fail = 0;
    auto exact = map::nd::riemann(uniform, uniform, 0, eos, true, false, fb,
                                  fail, nullptr, true);
    bad += std::abs(exact[0] - .3) > 1e-12 ||
           std::abs(exact[1] - .71) > 1e-12 ||
           std::abs(exact[map::nd::EN] - .5385) > 1e-12 || fb || fail;
    long long reasons[4]{};
    fb = fail = 0;
    map::nd::riemann(uniform, uniform, 0, eos, true, true, fb, fail, nullptr,
                     true, reasons);
    bad += fb != 1 || fail || reasons[3] != 1 || reasons[0] || reasons[1] ||
           reasons[2];
    fb = fail = 0;
    for (auto &reason : reasons)
      reason = 0;
    map::nd::riemann(uniform, uniform, 0, eos, false, false, fb, fail, nullptr,
                     false, reasons, true);
    bad += fb || fail || reasons[0] || reasons[1] || reasons[2] || reasons[3];
  }
  Kokkos::finalize();
  MPI_Finalize();
  return bad;
}
