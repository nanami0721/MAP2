#include "io/sha256.hpp"
#include "rt.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <hdf5.h>
#include <iostream>
#include <mpi.h>
#include <nlohmann/json.hpp>
using json = nlohmann::json;
namespace fs = std::filesystem;
namespace rt = map::rt;

namespace {
struct H5File {
  hid_t id;
  H5File(const fs::path &p, bool write)
      : id(write ? H5Fcreate(p.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT)
                 : H5Fopen(p.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)) {
    if (id < 0)
      throw std::runtime_error("HDF5 open failed: " + p.string());
  }
  H5File(const H5File &) = delete;
  H5File &operator=(const H5File &) = delete;
  ~H5File() {
    if (id >= 0)
      H5Fclose(id);
  }
  void close() {
    if (id >= 0) {
      auto status = H5Fclose(id);
      id = -1;
      if (status < 0)
        throw std::runtime_error("HDF5 close failure");
    }
  }
};
std::vector<double> read(hid_t f, const char *name,
                         const std::vector<hsize_t> &shape) {
  hid_t d = H5Dopen2(f, name, H5P_DEFAULT);
  if (d < 0)
    throw std::runtime_error(std::string("missing HDF5 dataset ") + name);
  hid_t s = H5Dget_space(d);
  int rank = H5Sget_simple_extent_ndims(s);
  std::vector<hsize_t> actual(rank);
  H5Sget_simple_extent_dims(s, actual.data(), nullptr);
  if (actual != shape) {
    H5Sclose(s);
    H5Dclose(d);
    throw std::runtime_error(std::string("wrong shape for ") + name);
  }
  size_t count = 1;
  for (auto n : shape)
    count *= n;
  std::vector<double> v(count);
  auto status =
      H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
  H5Sclose(s);
  H5Dclose(d);
  if (status < 0)
    throw std::runtime_error("HDF5 read failure");
  return v;
}
void write(hid_t f, const char *name, const std::vector<hsize_t> &shape,
           const double *data) {
  hid_t s = H5Screate_simple(shape.size(), shape.data(), nullptr);
  hid_t d = H5Dcreate2(f, name, H5T_IEEE_F64LE, s, H5P_DEFAULT, H5P_DEFAULT,
                       H5P_DEFAULT);
  if (d < 0 ||
      H5Dwrite(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0)
    throw std::runtime_error("HDF5 output failed");
  H5Dclose(d);
  H5Sclose(s);
}
std::string hash_bytes(const double *p, size_t n) {
  map::Sha256 h;
  h.update(reinterpret_cast<const char *>(p), n * sizeof(double));
  return h.finish();
}
void dump_json(const fs::path &p, const json &j) {
  std::ofstream f(p);
  f << j.dump(2) << '\n';
  if (!f)
    throw std::runtime_error("JSON output failed");
}
int execute(int argc, char **argv) {
  json command = json::array();
  for (int i = 0; i < argc; ++i)
    command.push_back(argv[i]);
  char mpi_version[MPI_MAX_LIBRARY_VERSION_STRING];
  int mpi_length;
  MPI_Get_library_version(mpi_version, &mpi_length);
  int ranks = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  if (ranks != 1)
    throw std::runtime_error(
        "RT Stage1 requires exactly one MPI rank; MPI decomposition is Stage2");
  fs::path input, dir;
  bool coeff = false;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    if (s == "--coefficients")
      coeff = true;
    else if (s == "--input" && i + 1 < argc)
      input = argv[++i];
    else if (s == "--run-dir" && i + 1 < argc)
      dir = argv[++i];
    else
      throw std::runtime_error("unknown or incomplete argument: " + s);
  }
  if (coeff) {
    std::cout.precision(17);
    double t;
    while (std::cin >> t) {
      if (!std::isfinite(t) || t < 0)
        throw std::runtime_error("invalid optical depth");
      auto c = rt::coefficients(t);
      std::cout << t << ' ' << c.attenuation << ' ' << c.upstream << ' '
                << c.downstream << '\n';
    }
    return 0;
  }
  if (input.empty() || dir.empty())
    throw std::runtime_error("--input and --run-dir required");
  if (fs::exists(dir))
    throw std::runtime_error("run directory already exists");
  Kokkos::Timer init;
  json c;
  {
    std::ifstream f(input);
    if (!f)
      throw std::runtime_error("cannot read input");
    f >> c;
  }
  if (c.at("format") != "map.rt.input.v1")
    throw std::runtime_error("wrong RT input format");
  if (c.contains("ncomp") && c.at("ncomp").get<int>() != MAP_NCOMP)
    throw std::runtime_error("input V does not match compiled V");
  if (c.at("ndim").get<int>() != rt::dimensions)
    throw std::runtime_error("input D does not match compiled D");
  if (c.value("periodic", false))
    throw std::runtime_error("periodic transfer is not implemented in Stage1");
  if (c.value("blocks", 1) != 1)
    throw std::runtime_error("Stage1 requires single block");
  rt::Geometry g(c.at("shape").get<std::vector<int>>(),
                 c.at("lower_cm").get<std::vector<double>>(),
                 c.at("upper_cm").get<std::vector<double>>());
  rt::Angles a;
  const auto requested_rule = c.at("quadrature").value("rule", "LSE_S4");
  const auto rule = rt::canonical_rule(requested_rule);
  if (requested_rule == "A4")
    std::cerr << "Deprecated quadrature rule 'A4': using LSE_S4 (historical nodes); "
                 "select 'LSE_S4' explicitly, or 'Carlson_A4' for Carlson's rule.\n";
  if (rule != "custom")
    a = rt::make_angles(rule, c.at("quadrature").value("polar", 4));
  else {
    int count = c.at("quadrature").at("count");
    if (count < 1 || count > 100000)
      throw std::runtime_error("invalid angle count");
    a = {rt::Vectors("rt_angles", count, 3),
         Kokkos::View<double *>("rt_weights", count)};
  }
  fs::path medium = c.at("medium_h5").get<std::string>();
  if (medium.is_relative())
    medium = input.parent_path() / medium;
  rt::Medium m(g.nodes());
  rt::Boundary b(a.size(), g.nodes());
  std::vector<hsize_t> shape{1, (hsize_t)g.n[2], (hsize_t)g.n[1],
                             (hsize_t)g.n[0]};
  {
    H5File f(medium, false);
    if (rule == "custom") {
      auto dirs = read(f.id, "angles", {(hsize_t)a.size(), 3});
      auto weights = read(f.id, "weights", {(hsize_t)a.size()});
      auto hn = Kokkos::create_mirror_view(a.direction);
      auto hw = Kokkos::create_mirror_view(a.weight);
      std::copy(dirs.begin(), dirs.end(), hn.data());
      std::copy(weights.begin(), weights.end(), hw.data());
      Kokkos::deep_copy(a.direction, hn);
      Kokkos::deep_copy(a.weight, hw);
    }
    auto t = read(f.id, "T", shape), chi = read(f.id, "chi", shape);
    auto sb = shape;
    sb.insert(sb.begin(), a.size());
    auto bc = read(f.id, "boundary", sb);
    auto ht = Kokkos::create_mirror_view(m.temperature),
         hc = Kokkos::create_mirror_view(m.chi);
    auto hb = Kokkos::create_mirror_view(b.incoming);
    std::copy(t.begin(), t.end(), ht.data());
    std::copy(chi.begin(), chi.end(), hc.data());
    std::copy(bc.begin(), bc.end(), hb.data());
    Kokkos::deep_copy(m.temperature, ht);
    Kokkos::deep_copy(m.chi, hc);
    Kokkos::deep_copy(b.incoming, hb);
  }
  const double initialization = init.seconds();
  auto r = rt::solve(g, m, a, b);
  Kokkos::Timer io;
  auto hi =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.intensity);
  auto hj = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.J);
  auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.F);
  auto hq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.Qabs);
  auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.Qdiv);
  for (size_t z = 0; z < hi.size(); ++z)
    if (!std::isfinite(hi.data()[z]) || hi.data()[z] < 0)
      throw std::runtime_error("nonfinite or negative formal solution");
  for (int p = 0; p < g.nodes(); ++p) {
    if (!std::isfinite(hj(0, p)) || !std::isfinite(hq(0, p)) ||
        !std::isfinite(hd(0, p)))
      throw std::runtime_error("nonfinite moments");
    for (int d = 0; d < 3; ++d)
      if (!std::isfinite(hf(p, d)))
        throw std::runtime_error("nonfinite flux");
  }
  double volume = 1;
  for (int d = 0; d < rt::dimensions; ++d)
    volume *= (g.upper[d] - g.lower[d]) / (g.n[d] - 2);
  double vq = 0, vaq = 0, bflux = 0, babs = 0, qdifference = 0;
  for (int k = 0; k < g.n[2]; ++k)
    for (int j = 0; j < g.n[1]; ++j)
      for (int i = 0; i < g.n[0]; ++i) {
        int v[3] = {i, j, k}, p = g.index(i, j, k);
        bool interior = true;
        for (int d = 0; d < rt::dimensions; ++d)
          if (v[d] == 0 || v[d] == g.n[d] - 1)
            interior = false;
        if (interior) {
          vq += volume * hq(0, p);
          vaq += volume * std::abs(hq(0, p));
          qdifference += volume * std::abs(hq(0, p) - hd(0, p));
        }
        for (int d = 0; d < rt::dimensions; ++d) {
          bool face = v[d] == 0 || v[d] == g.n[d] - 1;
          for (int e = 0; e < rt::dimensions; ++e)
            if (e != d && (v[e] == 0 || v[e] == g.n[e] - 1))
              face = false;
          if (face) {
            double dx = (g.upper[d] - g.lower[d]) / (g.n[d] - 2),
                   f = volume / dx * hf(p, d) * (v[d] == 0 ? -1 : 1);
            bflux += f;
            babs += std::abs(f);
          }
        }
      }
  // No artifacts are created until input validation and the entire solve
  // succeed.
  if (!fs::create_directories(dir))
    throw std::runtime_error("cannot reserve unique run directory");
  try {
    {
      H5File f(dir / "rt.h5", true);
      auto si = shape;
      si.insert(si.begin(), a.size());
      write(f.id, "I", si, hi.data());
      write(f.id, "J", shape, hj.data());
      write(f.id, "Qabs", shape, hq.data());
      write(f.id, "Qdiv", shape, hd.data());
      auto sf = shape;
      sf.push_back(3);
      write(f.id, "F", sf, hf.data());
      auto ht = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                    m.temperature),
           hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.chi),
           hB = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                    m.source);
      write(f.id, "T", shape, ht.data());
      write(f.id, "chi", shape, hc.data());
      write(f.id, "B", shape, hB.data());
      auto hn =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.direction);
      auto hw =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.weight);
      write(f.id, "angles", {(hsize_t)a.size(), 3}, hn.data());
      write(f.id, "weights", {(hsize_t)a.size()}, hw.data());
      auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                    g.coordinates);
      for (int d = 0; d < 3; ++d) {
        std::vector<double> x(g.n[d]);
        for (int i = 0; i < g.n[d]; ++i)
          x[i] = hx(d, i);
        write(f.id, ("coordinate_" + std::to_string(d)).c_str(),
              {(hsize_t)g.n[d]}, x.data());
      }
      auto hb =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b.incoming);
      write(f.id, "boundary", si, hb.data());
      f.close();
    }
    size_t viewbytes =
        8 * (g.coordinates.span() + a.direction.span() + a.weight.span() +
             m.temperature.span() + m.chi.span() + m.source.span() +
             b.incoming.span() + r.intensity.span() + r.J.span() +
             r.Qabs.span() + r.Qdiv.span() + r.F.span());
    unsigned hdf_major, hdf_minor, hdf_release;
    H5get_libversion(&hdf_major, &hdf_minor, &hdf_release);
    json summary = {
        {"format", "map.rt.output.v1"},
        {"status", "success"},
        {"ndim", rt::dimensions},
        {"ncomp", MAP_NCOMP},
        {"ranks", ranks},
        {"blocks", 1},
        {"quadrature", {{"rule", rule}, {"requested_rule", requested_rule},
                        {"count", a.size()},
                        {"polar", rule == "GL" ? json(c.at("quadrature").value("polar", 4)) : json(nullptr)}}},
        {"centering", "interior cell centers plus actual boundary endpoints"},
        {"sigmaSB_cgs", rt::sigma_sb},
        {"chi_units", "cm^-1"},
        {"intensity_units", "erg cm^-2 s^-1 sr^-1 frequency integrated"},
        {"Q_positive", "heating"},
        {"source_sha256", MAP_SOURCE_HASH},
        {"dependency_sha256", MAP_DEPENDENCY_HASH},
        {"binary_sha256", map::hash_file(fs::canonical(argv[0]).string())},
        {"config_sha256", map::hash_file(input.string())},
        {"medium_sha256", map::hash_file(medium.string())},
        {"boundary_sha256",
         [&]() {
           auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                         b.incoming);
           return hash_bytes(hb.data(), hb.size());
         }()},
        {"output_sha256", map::hash_file((dir / "rt.h5").string())},
        {"volume_Qabs", vq},
        {"volume_abs_Qabs", vaq},
        {"outward_boundary_flux", bflux},
        {"absolute_boundary_flux", babs},
        {"energy_residual",
         vaq + babs > 0 ? std::abs(vq + bflux) / (vaq + babs) : 0},
        {"volume_abs_Qabs_minus_Qdiv", qdifference},
        {"actual_view_bytes", viewbytes},
        {"persistent_view_bytes", viewbytes},
        {"peak_scratch_view_bytes", g.nodes() * sizeof(int) + sizeof(int)},
        {"view_storage",
         "Kokkos DefaultExecutionSpace; Serial HostSpace; mirrors host; "
         "wavefront scratch released after each direction"},
        {"execution_space", Kokkos::DefaultExecutionSpace::name()},
        {"Kokkos_version", KOKKOS_VERSION},
        {"HDF5_version", std::to_string(hdf_major) + "." +
                             std::to_string(hdf_minor) + "." +
                             std::to_string(hdf_release)},
        {"compiler", __VERSION__},
        {"MPI_library", std::string(mpi_version, mpi_length)},
        {"command", command},
        {"precision", "IEEE float64"},
        {"interior_cell_directions_per_second",
         double(g.n[0] - 2) * (rt::dimensions > 1 ? g.n[1] - 2 : 1) *
             (rt::dimensions > 2 ? g.n[2] - 2 : 1) * a.size() /
             r.sweep_seconds},
        {"timing_seconds",
         {{"initialization", initialization + r.initialization_seconds},
          {"sweep", r.sweep_seconds},
          {"moments", r.moment_seconds},
          {"terminal_validation", r.validation_seconds},
          {"io", io.seconds()}}},
        {"cell_directions_per_second",
         double(g.nodes()) * a.size() / r.sweep_seconds}};
    fs::copy_file(input, dir / "input.json");
    dump_json(dir / "summary.pending.json", summary);
    fs::rename(dir / "summary.pending.json", dir / "summary.json");
    std::cout << summary.dump() << '\n';
  } catch (...) {
    dump_json(dir / "failure.json",
              {{"status", "failure"}, {"reason", "output publication failed"}});
    throw;
  }
  return 0;
}
} // namespace
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  int code = 0;
  try {
    code = execute(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "RT failure: " << e.what() << '\n';
    code = 2;
  }
  Kokkos::finalize();
  MPI_Finalize();
  return code;
}
