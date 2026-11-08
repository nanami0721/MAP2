#include "nd/driver.hpp"
#include "nd/sentinel.hpp"
#include "platform/binding.hpp"
#include <Kokkos_Core.hpp>
#include <iomanip>
#include <iostream>
#include <mpi.h>
int main(int argc, char **argv) {
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                      &node);
  try {
    if (provided < MPI_THREAD_FUNNELED)
      throw std::runtime_error("MPI_THREAD_FUNNELED unavailable");
    auto strict_int = [](const std::string &s) {
      size_t used;
      int value = std::stoi(s, &used);
      if (used != s.size())
        throw std::runtime_error("invalid integer argument");
      return value;
    };
    int device = -1;
    std::string mode = "auto", input, device_map;
    map::RunOptions options;
    options.binary = std::filesystem::absolute(argv[0]).string();
    for (int i = 0; i < argc; ++i)
      options.command.emplace_back(argv[i]);
    bool boundary_test = false, wrong_key = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--device-id" && i + 1 < argc) {
        device = strict_int(argv[++i]);
        if (device < 0)
          throw std::runtime_error("negative explicit device ordinal");
      } else if (a == "--binding-mode" && i + 1 < argc)
        mode = argv[++i];
      else if (a == "--device-map" && i + 1 < argc)
        device_map = argv[++i];
      else if (a == "--input" && i + 1 < argc)
        input = argv[++i];
      else if (a == "--run-dir" && i + 1 < argc)
        options.dir = argv[++i];
      else if (a == "--restart" && i + 1 < argc)
        options.restart = argv[++i];
      else if (a == "--inject-rank" && i + 1 < argc)
        options.inject_rank = strict_int(argv[++i]);
      else if (a == "--mhd-inject-stage" && i + 1 < argc) {
        options.mhd_inject_stage = strict_int(argv[++i]);
        if (options.mhd_inject_stage != 1 && options.mhd_inject_stage != 2)
          throw std::runtime_error("MHD injection stage must be 1 or 2");
      } else if (a == "--mhd-inject-field" && i + 1 < argc) {
        options.mhd_inject_field = argv[++i];
        if (options.mhd_inject_field != "Bx" &&
            options.mhd_inject_field != "By" &&
            options.mhd_inject_field != "Bz" && options.mhd_inject_field != "E")
          throw std::runtime_error("unknown MHD injection field");
      } else if (a == "--inject-persistent")
        options.inject_persistent = true;
      else if (a == "--control-retry")
        options.control_retry = true;
      else if (a == "--inject-eos-inversion" ||
               a == "--inject-eos-nonconverged") {
        options.inject_eos_inversion = a == "--inject-eos-inversion";
        options.inject_eos_nonconverged = a == "--inject-eos-nonconverged";
        if (options.inject_rank < 0)
          options.inject_rank = 0;
      } else if (a == "--inject-reconstruction")
        options.inject_reconstruction = true;
      else if (a == "--diagnostics" && i + 1 < argc) {
        std::string value = argv[++i];
        if (value != "every-step" && value != "events" && value != "off")
          throw std::runtime_error("diagnostics must be every-step/events/off");
        options.benchmark_quiet = value == "off";
        options.event_diagnostics = value == "events";
      } else if (a == "--benchmark-quiet") {
        options.benchmark_quiet = true;
        options.event_diagnostics = false;
      } else if (a == "--event-diagnostics") {
        options.benchmark_quiet = false;
        options.event_diagnostics = true;
      } else if (a == "--profile")
        options.profile = true;
      else if (a == "--no-vtk")
        options.no_vtk = true;
      else if (a == "--no-output")
        options.no_output = true;
      else if (a == "--boundary-test")
        boundary_test = true;
      else if (a == "--wrong-key")
        wrong_key = true;
      else if (a != "--smoke")
        throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    if (wrong_key && !boundary_test)
      throw std::runtime_error("--wrong-key requires --boundary-test");
    if (!device_map.empty()) {
      if (device >= 0)
        throw std::runtime_error("conflicting --device-map and --device-id");
      int local;
      MPI_Comm_rank(node, &local);
      std::stringstream entries(device_map);
      std::string entry;
      std::set<int> seen;
      while (std::getline(entries, entry, ',')) {
        auto colon = entry.find(':');
        if (colon == std::string::npos)
          throw std::runtime_error("invalid device map");
        int r = strict_int(entry.substr(0, colon)),
            d = strict_int(entry.substr(colon + 1));
        if (r < 0 || d < 0 || !seen.insert(r).second)
          throw std::runtime_error("invalid device map entry");
        if (r == local)
          device = d;
      }
      if (device < 0)
        throw std::runtime_error("device map missing local rank");
    }
    if (mode != "auto" && mode != "explicit" && mode != "isolated" &&
        mode != "shared-visible")
      throw std::runtime_error("unknown binding mode");
    auto binding = map::bind(node, device, mode);
    Kokkos::InitializationSettings init;
    if (binding.ordinal >= 0)
      init.set_device_id(binding.ordinal);
    Kokkos::initialize(init);
#ifdef MAP_DEVICE_CUDA
    int actual = -1;
    int bad =
            cudaGetDevice(&actual) != cudaSuccess || actual != binding.ordinal,
        any = 0;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any)
      throw std::runtime_error("actual execution ordinal mismatch");
#endif
    std::cout << "BINDING rank=" << rank << " local_rank=" << binding.local_rank
              << " ordinal=" << binding.ordinal
              << " physical=" << binding.physical
              << " visible=" << binding.visible << " pci=" << binding.pci
              << " mode=" << binding.mode
              << " backend=" << Kokkos::DefaultExecutionSpace::name() << "\n";
    {
      if (boundary_test) {
        if (input.empty())
          throw std::runtime_error("--input required");
        auto c = map::read_config(input);
        if (c.problem != "boundary_sentinel")
          throw std::runtime_error("sentinel input required");
        map::nd::Mesh mesh(c);
        map::nd::sentinel(mesh, options.dir, wrong_key);
      } else if (!input.empty()) {
        if (options.dir.empty())
          throw std::runtime_error("--run-dir required");
        options.input = input;
        map::nd::run(options);
      } else {
        Kokkos::View<double *> a("smoke", 4096);
        Kokkos::parallel_for(
            "initialize", 4096, KOKKOS_LAMBDA(int i) { a(i) = double(i) + 1; });
        double sum = 0;
        Kokkos::parallel_reduce(
            "sum", 4096, KOKKOS_LAMBDA(int i, double &s) { s += a(i); }, sum);
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
        int fail = sum != 8390656.0 || h(4095) != 4096.0;
        int any;
        MPI_Allreduce(&fail, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (any)
          throw std::runtime_error(
              "View/parallel/reduce/deep_copy smoke failed");
        std::cout << "SMOKE PASS rank=" << rank
                  << " local_rank=" << binding.local_rank
                  << " backend=" << Kokkos::DefaultExecutionSpace::name()
                  << " ordinal=" << binding.ordinal
                  << " physical=" << binding.physical
                  << " visible=" << binding.visible << " pci=" << binding.pci
                  << " mode=" << binding.mode
                  << " sum=" << std::setprecision(17) << sum
                  << " sizeof_double=" << sizeof(double) << "\n";
      }
    }
    Kokkos::finalize();
    MPI_Comm_free(&node);
    MPI_Finalize();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "ERROR rank=" << rank << " " << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
}
