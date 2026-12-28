#include "eos/load_free_energy.hpp"
#include "eos/load_table.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
int main(int argc, char **argv) {
  bool potential =
      (argc == 4 || argc == 6) && std::string(argv[1]) == "--potential";
  bool hydrogen = argc == 4 && std::string(argv[1]) == "--hydrogen";
  if (argc != 3 && !hydrogen && !potential) {
    std::cerr << "table path SHA256, --potential path SHA256 [rho0 v0], or "
                 "--hydrogen rho0 v0 required\n";
    return 2;
  }
  Kokkos::initialize();
  int code = 0;
  try {
    map::LoadedSolarTable owner;
    map::LoadedFreeEnergyTable potential_owner;
    map::HostGeneralEos eos;
    if (potential) {
      potential_owner = map::load_free_energy_table(argv[2], argv[3]);
      eos.kind = 3;
      eos.potential = potential_owner.host_views;
      if (argc == 6) {
        eos.unit_density = std::stod(argv[4]);
        eos.unit_velocity = std::stod(argv[5]);
        if (!(eos.unit_density > 0) || !(eos.unit_velocity > 0) ||
            !std::isfinite(eos.unit_density) ||
            !std::isfinite(eos.unit_velocity))
          throw std::invalid_argument(
              "positive finite potential units required");
      }
    } else if (hydrogen) {
      eos.kind = 1;
      eos.unit_density = std::stod(argv[2]);
      eos.unit_velocity = std::stod(argv[3]);
    } else {
      owner = map::load_solar_table(argv[1], argv[2]);
      eos.kind = 2;
      eos.table = owner.host_views;
    }
    std::cout << std::setprecision(17);
    char mode;
    double rho, value;
    while (std::cin >> mode >> rho >> value) {
      auto q = mode == 'T'   ? eos.from_rho_T(rho, value)
               : mode == 'e' ? eos.from_rho_e(rho, value)
                             : eos.from_rho_p(rho, value);
      std::cout << int(q.status) << ' ' << q.p << ' ' << q.e << ' ' << q.T
                << ' ' << q.ne << ' ' << q.cs2 << ' ' << q.cv << ' ' << q.p_rho
                << ' ' << q.p_T << ' ' << q.e_rho << ' ' << q.iterations
                << '\n';
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    code = 2;
  }
  Kokkos::finalize();
  return code;
}
