#include "eos/load_table.hpp"
#include <iostream>
// A spatially homogeneous material parcel: de/dt=(p/rho)*d(log rho)/dt.
// This tests production EOS work coupling separately from spatial MHD errors.
int main(int argc, char **argv) {
  if (argc != 7) {
    std::cerr << "table sha rho T log_density_amplitude steps\n";
    return 2;
  }
  Kokkos::initialize();
  int result = 0;
  try {
    auto owner = map::load_solar_table(argv[1], argv[2]);
    map::HostGeneralEos eos;
    eos.kind = 2;
    eos.table = owner.host_views;
    double rho0 = std::stod(argv[3]), T0 = std::stod(argv[4]),
           amp = std::stod(argv[5]);
    int steps = std::stoi(argv[6]);
    if (steps < 4)
      throw std::runtime_error("steps>=4 required");
    constexpr double pi = 3.14159265358979323846;
    auto initial = eos.from_rho_T(rho0, T0);
    if (initial.status != map::GeneralStatus::ok)
      throw std::runtime_error("invalid initial parcel");
    auto density = [&](double t) {
      return rho0 * std::exp(amp * std::sin(2 * pi * t));
    };
    auto rhs = [&](double t, double e) {
      double rho = density(t);
      auto q = eos.from_rho_e(rho, e);
      if (q.status != map::GeneralStatus::ok)
        throw std::runtime_error("adiabat query failed");
      return q.p / rho * amp * 2 * pi * std::cos(2 * pi * t);
    };
    double e = initial.e, h = 1. / steps;
    nlohmann::json path = nlohmann::json::array();
    for (int i = 0; i <= steps; ++i) {
      double t = i * h, rho = density(t);
      auto q = eos.from_rho_e(rho, e);
      if (q.status != map::GeneralStatus::ok)
        throw std::runtime_error("adiabat state failed");
      if (true)
        path.push_back(
            {{"t", t}, {"rho", rho}, {"e", e}, {"T", q.T}, {"p", q.p}});
      if (i == steps)
        break;
      double k1 = rhs(t, e), k2 = rhs(t + h / 2, e + h * k1 / 2),
             k3 = rhs(t + h / 2, e + h * k2 / 2), k4 = rhs(t + h, e + h * k3);
      e += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6;
    }
    std::cout << nlohmann::json{{"role", "homogeneous material parcel work "
                                         "coupling; not spatial MHD"},
                                {"steps", steps},
                                {"log_density_amplitude", amp},
                                {"energy_cycle_relative",
                                 std::abs(e / initial.e - 1)},
                                {"temperature_cycle_relative",
                                 std::abs(eos.from_rho_e(rho0, e).T / T0 - 1)},
                                {"path", path}}
                     .dump(2)
              << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    result = 2;
  }
  Kokkos::finalize();
  return result;
}
