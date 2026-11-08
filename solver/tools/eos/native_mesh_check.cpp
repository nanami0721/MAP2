#include "eos/table_file.hpp"
#include "io/sha256.hpp"
#include "native_chemistry.hpp"
#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <thread>
using namespace map::offline;
int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "table data report [threads]\n";
    return 2;
  }
  try {
    auto started = std::chrono::steady_clock::now();
    auto arrays = map::table_file::read_arrays(argv[1]);
    auto data = read_json(argv[2]);
    int nr = arrays.rho.size(), nt = arrays.T.size();
    auto rr = std::move(arrays.rho), tt = std::move(arrays.T),
         field = std::move(arrays.fields);
    auto mask = std::move(arrays.valid);
    const std::array<double, 6> tolerance = {.001, .001, .005,
                                             .005, .005, .005};
    const char *names[6] = {"p", "e", "ne", "cs2", "cv", "Maxwell"};
    std::array<double, 6> maxima{};
    std::array<Json, 6> worst;
    std::vector<unsigned char> badR(nr - 1), badT(nt - 1);
    std::atomic<int> next{0}, done{0};
    std::atomic<long long> checked{0}, failed{0};
    std::mutex lock;
    std::exception_ptr worker_error;
    std::atomic<bool> stop{false};
    auto at = [&](int i, int j, int f) {
      return field[(size_t(i) * nt + j) * 3 + f];
    };
    auto work = [&]() {
      try {
        NativeMixture model(data);
        std::array<double, 6> localmax{};
        std::array<Json, 6> localworst;
        for (;;) {
          if (stop.load())
            break;
          int j = next.fetch_add(1);
          if (j >= nt - 1)
            break;
          model.cache.clear();
          std::vector<int> badrows;
          bool badcolumn = false;
          for (int i = 0; i < nr - 1; ++i) {
            if (!(mask[size_t(i) * nt + j] && mask[size_t(i + 1) * nt + j] &&
                  mask[size_t(i) * nt + j + 1] &&
                  mask[size_t(i + 1) * nt + j + 1]))
              continue;
            bool failcell = false, failrho = false;
            double maxcv[3] = {0, 0, 0};
            for (int yi = 0; yi < 3; ++yi) {
              double y = yi == 0   ? .01
                         : yi == 1 ? .5
                                   : .99,
                     T = std::exp(tt[j] + y * (tt[j + 1] - tt[j]));
              for (int xi = 0; xi < 3; ++xi) {
                double x = xi == 0   ? .01
                           : xi == 1 ? .5
                                     : .99,
                       rho = std::exp(rr[i] + x * (rr[i + 1] - rr[i]));
                auto direct = model.thermo(rho, T);
                double values[3], rd[3], td[3];
                for (int f = 0; f < 3; ++f) {
                  double a = at(i, j, f), b = at(i, j + 1, f),
                         c = at(i + 1, j, f), d = at(i + 1, j + 1, f);
                  values[f] = std::exp((1 - x) * ((1 - y) * a + y * b) +
                                       x * ((1 - y) * c + y * d));
                  rd[f] = values[f] * ((1 - y) * (c - a) + y * (d - b)) /
                          (rr[i + 1] - rr[i]) / rho;
                  td[f] = values[f] * ((1 - x) * (b - a) + x * (d - c)) /
                          (tt[j + 1] - tt[j]) / T;
                }
                double cs = rd[0] +
                            td[0] * (values[0] / (rho * rho) - rd[1]) / td[1],
                       nuclei = 0;
                for (const auto &e : model.elements)
                  nuclei += rho * e.number_per_rho;
                std::array<double, 6> err = {
                    std::abs(values[0] / direct.p - 1),
                    std::abs(values[1] / direct.e - 1),
                    std::abs(values[2] - direct.ne) /
                        std::max(direct.ne, nuclei * 1e-10),
                    std::abs(cs / direct.cs2 - 1),
                    std::abs(td[1] / direct.cv - 1),
                    std::abs(rd[1] - (values[0] - T * td[0]) / (rho * rho)) /
                        ((values[1] + values[0] / rho) / rho)};
                maxcv[xi] = std::max(maxcv[xi], err[4]);
                for (int k = 0; k < 6; ++k) {
                  if (!std::isfinite(err[k]))
                    throw std::runtime_error("nonfinite mesh accuracy error");
                  if (err[k] > tolerance[k] * .5) {
                    failcell = true;
                    if (k != 3 && k != 4)
                      failrho = true;
                  }
                }
                for (int k = 0; k < 6; ++k)
                  if (err[k] > localmax[k]) {
                    localmax[k] = err[k];
                    localworst[k] = {{"rho", rho},
                                     {"T", T},
                                     {"cell", {i, j}},
                                     {"fraction", {x, y}}};
                  }
              }
            }
            checked.fetch_add(1);
            if (failcell) {
              failed.fetch_add(1);
              badcolumn = true;
              if (failrho || maxcv[1] > 2 * std::max(maxcv[0], maxcv[2]))
                badrows.push_back(i);
            }
          }
          {
            std::lock_guard<std::mutex> guard(lock);
            for (int k = 0; k < 6; ++k)
              if (localmax[k] > maxima[k]) {
                maxima[k] = localmax[k];
                worst[k] = localworst[k];
              }
            if (badcolumn)
              badT[j] = 1;
            for (int i : badrows)
              badR[i] = 1;
          }
          int count = done.fetch_add(1) + 1;
          if (count % 128 == 0 || count == nt - 1) {
            std::lock_guard<std::mutex> guard(lock);
            std::cout << Json{{"columns", count},
                              {"total", nt - 1},
                              {"seconds",
                               std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - started)
                                   .count()}}
                             .dump()
                      << std::endl;
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> guard(lock);
        if (!worker_error)
          worker_error = std::current_exception();
        stop.store(true);
      }
    };
    int threads = argc > 4 ? std::stoi(argv[4]) : 4;
    if (threads < 1)
      throw std::runtime_error("mesh checker threads must be positive");
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i)
      pool.emplace_back(work);
    for (auto &t : pool)
      t.join();
    if (worker_error)
      std::rethrow_exception(worker_error);
    Json max = Json::object(), locations = Json::object();
    bool pass = checked.load() > 0;
    for (int k = 0; k < 6; ++k) {
      max[names[k]] = maxima[k];
      locations[names[k]] = worst[k];
      pass &= maxima[k] <= tolerance[k];
    }
    std::vector<int> ri, ti;
    for (int i = 0; i < nr - 1; ++i)
      if (badR[i])
        ri.push_back(i);
    for (int j = 0; j < nt - 1; ++j)
      if (badT[j])
        ti.push_back(j);
    Json out = {
        {"status", pass ? "mesh_check_pass" : "fail"},
        {"role",
         "native source-model mesh-wide refinement guide; actual production "
         "C++/independent Python qualification remains mandatory"},
        {"table_sha256", map::hash_file(argv[1])},
        {"data_sha256", map::hash_file(argv[2])},
        {"shape", {nr, nt}},
        {"fraction_samples", {.01, .5, .99}},
        {"checked_valid_cells", checked.load()},
        {"sample_count", 9 * checked.load()},
        {"cells_exceeding_half_tolerance", failed.load()},
        {"maxima", max},
        {"worst", locations},
        {"refine_rho_intervals", ri},
        {"refine_T_intervals", ti},
        {"seconds", std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - started)
                        .count()},
        {"binary_sha256", map::hash_file(argv[0])}};
    std::ofstream f(argv[3]);
    f << out.dump(2) << '\n';
    std::cout << out.dump() << std::endl;
    return pass ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
