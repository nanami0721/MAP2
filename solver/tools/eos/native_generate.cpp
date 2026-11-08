#include "eos/table_file.hpp"
#include "io/sha256.hpp"
#include "native_chemistry.hpp"
#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <thread>
using namespace map::offline;
int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "data manifest output [threads]\n";
    return 2;
  }
  try {
    auto started = std::chrono::steady_clock::now();
    Json manifest = read_json(argv[2]);
    if (manifest.at("status") != "parent_approved_for_formal_generation" ||
        manifest.at("data_sha256") != map::hash_file(argv[1]))
      throw std::runtime_error("native generation manifest/data identity");
    std::vector<std::pair<std::string, Json>> definitions;
    definitions.push_back({"baseline", read_json(argv[1])});
    for (auto it = manifest.at("sensitivity_data").begin();
         it != manifest.at("sensitivity_data").end(); ++it) {
      std::filesystem::path path = it.value().at("path").get<std::string>();
      if (path.is_relative())
        path = std::filesystem::path(argv[1]).parent_path() / path;
      if (map::hash_file(path.string()) != it.value().at("sha256"))
        throw std::runtime_error("native sensitivity data identity");
      definitions.push_back({it.key(), read_json(path.string())});
    }
    for (auto [name, factor] : std::vector<std::pair<std::string, double>>{
             {"molecular_partition_low", .01},
             {"molecular_partition_high", 100}}) {
      auto variant = definitions.front().second;
      for (auto key : {"H2", "H2plus"}) {
        variant[key]["partition"]["low_extension_excited_factor"] = factor;
        variant[key]["partition"]["high_extension_partition_factor"] = factor;
      }
      definitions.push_back({name, std::move(variant)});
    }
    NativeMixture prototype(definitions.front().second);
    int nr = manifest.at("shape").at(0), nt = manifest.at("shape").at(1);
    std::vector<double> lr, lt;
    for (int i = 0; i < nr; ++i)
      lr.push_back(std::log(10.) * (-18 + 14. * i / (nr - 1)));
    for (int j = 0; j < nt; ++j)
      lt.push_back(std::log(1500.) +
                   (std::log(1e7) - std::log(1500.)) * j / (nt - 1));
    for (double T : prototype.knots)
      if (T > 1500 && T < 1e7)
        lt.push_back(std::log(T));
    if (manifest.contains("logrho_axis"))
      lr = manifest.at("logrho_axis").get<std::vector<double>>();
    if (manifest.contains("logT_axis"))
      lt = manifest.at("logT_axis").get<std::vector<double>>();
    // Canonical physical envelope endpoints, independent of interpolation-grid
    // arithmetic. No input state is clipped or extrapolated.
    lr.front() = std::log(1e-18);
    lr.back() = std::log(1e-4);
    std::sort(lt.begin(), lt.end());
    lt.erase(std::unique(lt.begin(), lt.end()), lt.end());
    lt.front() = std::log(1500.);
    lt.back() = std::log(1e7);
    nr = lr.size();
    nt = lt.size();
    size_t count = size_t(nr) * nt;
    std::vector<double> fields(count * 3);
    std::vector<unsigned char> valid(count);
    std::vector<unsigned short> mask_codes(count);
    const std::vector<std::string> reason_names = {
        "nonpositive_thermodynamic_derivative",
        "Maxwell_residual",
        "electron_degeneracy",
        "electron_Coulomb",
        "Debye_lowering",
        "neutral_ground_packing",
        "sensitivity_cut0.03",
        "sensitivity_cut0.3",
        "sensitivity_explicit_feni",
        "sensitivity_molecular_partition_low",
        "sensitivity_molecular_partition_high",
        "direct_solver_exception"};
    std::map<size_t, std::string> exception_examples;
    std::vector<std::array<double, 5>> sensitivity_max(definitions.size() - 1);
    std::atomic<int> next{0}, completed{0}, maxit{0};
    std::mutex output_mutex;
    int threads = argc > 4 ? std::stoi(argv[4]) : 4;
    threads = std::max(1, std::min(threads, 16));
    auto worker = [&]() {
      std::vector<std::array<double, 5>> local_sensitivity(definitions.size() -
                                                           1);
      std::vector<NativeMixture> models;
      for (const auto &d : definitions)
        models.emplace_back(d.second);
      for (;;) {
        int j = next.fetch_add(1);
        if (j >= nt)
          break;
        double T = std::exp(lt[j]);
        for (auto &m : models)
          m.cache.clear();
        for (int i = 0; i < nr; ++i) {
          size_t cell = size_t(i) * nt + j;
          double rho = std::exp(lr[i]);
          std::vector<std::string> reasons;

          try {
            auto q = models[0].thermo(rho, T);
            int current = maxit.load();
            while (q.iterations > current &&
                   !maxit.compare_exchange_weak(current, q.iterations)) {
            }
            if (!(q.p > 0 && q.e > 0 && q.ne > 0 && q.cv > 0 && q.pr > 0 &&
                  q.cs2 > 0))
              reasons.push_back("nonpositive_thermodynamic_derivative");
            if (std::abs(q.Maxwell) >
                double(manifest.at("max_Maxwell_residual")))
              reasons.push_back("Maxwell_residual");
            if (q.degeneracy > double(manifest.at("max_electron_degeneracy")))
              reasons.push_back("electron_degeneracy");
            if (q.gamma_e > double(manifest.at("max_electron_coulomb_gamma")))
              reasons.push_back("electron_Coulomb");
            if (q.debye_eV * ev / (kb * T) >
                double(manifest.at("max_debye_lowering_over_kT")))
              reasons.push_back("Debye_lowering");
            if (q.packing > double(manifest.at("max_neutral_ground_packing")))
              reasons.push_back("neutral_ground_packing");
            if (reasons.empty()) {
              double nuclei = 0;
              for (const auto &e : models[0].elements)
                nuclei += rho * e.number_per_rho;
              for (size_t m = 1; m < models.size(); ++m) {
                auto v = models[m].thermo(rho, T);
                std::array<double, 5> err = {
                    std::abs(v.p / q.p - 1), std::abs(v.e / q.e - 1),
                    std::abs(v.ne - q.ne) / std::max(q.ne, 1e-10 * nuclei),
                    std::abs(v.cs2 / q.cs2 - 1), std::abs(v.cv / q.cv - 1)};
                double largest = 0;
                for (int k = 0; k < 5; ++k) {
                  largest = std::max(largest, err[k]);
                  local_sensitivity[m - 1][k] =
                      std::max(local_sensitivity[m - 1][k], err[k]);
                }
                if (largest > double(manifest.at("max_physical_sensitivity")))
                  reasons.push_back("sensitivity_" + definitions[m].first);
              }
            }
            if (!(q.p > 0 && q.e > 0 && q.ne > 0))
              throw std::runtime_error("native nonpositive log quantity");
            fields[3 * cell] = std::log(q.p);
            fields[3 * cell + 1] = std::log(q.e);
            fields[3 * cell + 2] = std::log(q.ne);
            valid[cell] = reasons.empty();
          } catch (const std::exception &e) {
            reasons = {"direct_solver_exception"};
            std::lock_guard<std::mutex> guard(output_mutex);
            exception_examples[cell] = e.what();
            if (exception_examples.size() > 64)
              exception_examples.erase(std::prev(exception_examples.end()));
            valid[cell] = 0;
          }
          for (const auto &reason : reasons) {
            auto found =
                std::find(reason_names.begin(), reason_names.end(), reason);
            if (found == reason_names.end())
              throw std::runtime_error("unknown mask reason");
            mask_codes[cell] |= static_cast<unsigned short>(
                1u << (found - reason_names.begin()));
          }
        }
        int done = completed.fetch_add(1) + 1;
        if (done % 32 == 0 || done == nt) {
          std::lock_guard<std::mutex> lock(output_mutex);
          std::cout << Json{{"columns", done},
                            {"total", nt},
                            {"seconds",
                             std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - started)
                                 .count()}}
                           .dump()
                    << std::endl;
        }
      }
      std::lock_guard<std::mutex> guard(output_mutex);
      for (size_t m = 0; m < local_sensitivity.size(); ++m)
        for (int k = 0; k < 5; ++k)
          sensitivity_max[m][k] =
              std::max(sensitivity_max[m][k], local_sensitivity[m][k]);
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i)
      pool.emplace_back(worker);
    for (auto &t : pool)
      t.join();
    Json retained = Json::array(), reasons = Json::object(),
         reason_bits = Json::object(), max_sensitivity = Json::object();
    for (size_t reason = 0; reason < reason_names.size(); ++reason) {
      unsigned short bit = 1u << reason;
      reason_bits[reason_names[reason]] = bit;
      size_t total = 0, examples = 0;
      for (size_t cell = 0; cell < count; ++cell)
        if (mask_codes[cell] & bit) {
          ++total;
          if (examples++ < 8)
            retained.push_back({{"i", cell / nt},
                                {"j", cell % nt},
                                {"rho", std::exp(lr[cell / nt])},
                                {"T", std::exp(lt[cell % nt])},
                                {"reason", reason_names[reason]}});
        }
      if (total)
        reasons[reason_names[reason]] = total;
    }
    const char *observable[5] = {"p", "e", "ne", "cs2", "cv"};
    for (size_t m = 0; m < sensitivity_max.size(); ++m)
      for (int k = 0; k < 5; ++k)
        max_sensitivity[definitions[m + 1].first][observable[k]] =
            sensitivity_max[m][k];
    double seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - started)
                         .count();
    unsigned hmajor = 0, hminor = 0, hpatch = 0;
    H5get_libversion(&hmajor, &hminor, &hpatch);
    Json out = {{"generator_source_sha256", MAP_SOURCE_HASH},
                {"generator_dependency_sha256", MAP_DEPENDENCY_HASH},
                {"compiler", __VERSION__},
                {"cplusplus", __cplusplus},
                {"HDF5_version", std::to_string(hmajor) + "." +
                                     std::to_string(hminor) + "." +
                                     std::to_string(hpatch)},
                {"format", "map_solar_lte_log_bilinear_v1"},
                {"shape", {nr, nt}},

                {"identity", manifest.at("identity")},
                {"data_sha256", manifest.at("data_sha256")},
                {"generation_manifest", manifest},
                {"mask_examples", retained},
                {"mask_reason_bits", reason_bits},
                {"maximum_physical_sensitivity", max_sensitivity},
                {"exception_examples", exception_examples},
                {"mask_reasons", reasons},
                {"iteration_max", maxit.load()},
                {"generator_binary_sha256", map::hash_file(argv[0])}};
    std::string destination = argv[3];
    if (std::filesystem::path(destination).extension() == ".h5" ||
        std::filesystem::path(destination).extension() == ".hdf5")
      map::table_file::write_table(destination, out, lr, lt, fields, valid,
                                   mask_codes);
    else {
      out["logrho"] = lr;
      out["logT"] = lt;
      out["logfields"] = fields;
      out["valid"] = valid;
      out["mask_reason_flags"] = mask_codes;
      std::ofstream file(destination);
      if (!file)
        throw std::runtime_error("cannot write native table");
      file << out.dump() << '\n';
    }
    std::cout << Json{{"finished", true},
                      {"shape", {nr, nt}},
                      {"seconds", seconds},
                      {"valid_nodes",
                       std::count(valid.begin(), valid.end(), 1)},
                      {"mask_reasons", reasons}}
                     .dump()
              << std::endl;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
