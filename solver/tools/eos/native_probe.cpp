#include "native_chemistry.hpp"
#include <iomanip>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  try {
    map::offline::NativeMixture m(map::offline::read_json(argv[1]));
    std::cout << std::setprecision(17);
    double rho, T;
    while (std::cin >> rho >> T) {
      auto q = m.thermo(rho, T);
      std::cout << q.p << ' ' << q.e << ' ' << q.ne << ' ' << q.cv << ' '
                << q.cs2 << ' ' << q.Maxwell << ' ' << q.element_residual << ' '
                << q.charge_residual << ' ' << q.iterations << '\n';
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
