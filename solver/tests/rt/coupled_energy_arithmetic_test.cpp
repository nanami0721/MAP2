#include "nd/radiation_energy.hpp"
#include "nlohmann/json.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
using Json = nlohmann::json;
int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  int status = 0;
  try {
    std::ifstream input(MAP_RT_ENERGY_ARITHMETIC_FIXTURE);
    Json fixture; input >> fixture;
    for (const auto &row : fixture.at("rows")) {
      const auto e0 = row.at("E0").get<std::vector<double>>();
      const auto hi = row.at("reference_hi").get<std::vector<double>>();
      const auto lo = row.at("reference_lo").get<std::vector<double>>();
      const int count = e0.size();
      Kokkos::View<double *[5]> data("saved_energy_RHS", count);
      auto host = Kokkos::create_mirror_view(data);
      const char *names[] = {"E0", "R0", "Q0", "R1", "Q1"};
      for (int j = 0; j < 5; ++j) {
        const auto values = row.at(names[j]).get<std::vector<double>>();
        if (values.size() != e0.size()) throw std::runtime_error("fixture shape mismatch");
        for (int i = 0; i < count; ++i) host(i,j) = values[i];
      }
      Kokkos::deep_copy(data, host);
      Kokkos::View<double *[2]> results("energy_arithmetic_results", count);
      const double dt = row.at("dt");
      Kokkos::parallel_for("saved_coupled_energy_regression", count, KOKKOS_LAMBDA(int i) {
        const double initial = data(i,0);
        double old_predictor = initial + dt * data(i,1);
        old_predictor += dt * data(i,2);
        double old_final = .5 * initial + .5 * (old_predictor + dt * data(i,3));
        old_final += .5 * dt * data(i,4);
        const double predictor = map::nd::coupled_energy_update(initial, initial, dt, data(i,1), data(i,2), 0);
        results(i,0) = map::nd::coupled_energy_update(initial, predictor, dt, data(i,3), data(i,4), 1);
        results(i,1) = old_final;
      });
      auto values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), results);
      double fused_error = 0, split_error = 0;
      for (int i = 0; i < count; ++i) {
        if (!std::isfinite(values(i,0))) throw std::runtime_error("nonfinite energy update");
        fused_error += (values(i,0) - hi.at(i)) - lo.at(i);
        split_error += (values(i,1) - hi.at(i)) - lo.at(i);
      }
      const double scale = row.at("volume_energy_scale"), limit = row.at("original_limit_cgs");
      fused_error *= scale; split_error *= scale;
      // Historical split residual is diagnostic: another compiler/backend may
      // round it more accurately (for example through contraction).
      if (std::abs(fused_error) > limit) throw std::runtime_error("fused energy update fails original saved-step budget");
      std::cout << "step=" << row.at("step") << " split_error_cgs=" << split_error
                << " fused_error_cgs=" << fused_error << " unchanged_limit=" << limit << '\n';
    }
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; status = 2; }
  Kokkos::finalize();
  return status;
}
