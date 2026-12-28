#include "distributed.hpp"
#include "io/sha256.hpp"
#include "rt.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <hdf5.h>
#include <iostream>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <sys/resource.h>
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
void validate_json_finite(const json &j) {
  if (j.is_number_float() && !std::isfinite(j.get<double>()))
    throw std::runtime_error("nonfinite_output_diagnostics");
  if (j.is_structured())
    for (const auto &value : j)
      validate_json_finite(value);
}
void dump_json(const fs::path &p, const json &j) {
  validate_json_finite(j);
  std::ofstream f(p);
  f << j.dump(2) << '\n';
  if (!f)
    throw std::runtime_error("JSON output failed");
}
std::vector<double> read_slab(hid_t f, const char *name,
                              const std::vector<hsize_t> &full,
                              const std::vector<hsize_t> &start,
                              const std::vector<hsize_t> &count) {
  hid_t d = H5Dopen2(f, name, H5P_DEFAULT);
  if (d < 0)
    throw std::runtime_error(std::string("missing HDF5 dataset ") + name);
  hid_t s = H5Dget_space(d);
  int rank = H5Sget_simple_extent_ndims(s);
  std::vector<hsize_t> actual(rank);
  H5Sget_simple_extent_dims(s, actual.data(), nullptr);
  if (actual != full) {
    H5Sclose(s);
    H5Dclose(d);
    throw std::runtime_error(std::string("wrong shape for ") + name);
  }
  size_t n = 1;
  for (auto x : count)
    n *= x;
  std::vector<double> out(n);
  hid_t mem = H5Screate_simple(count.size(), count.data(), nullptr);
  herr_t status = H5Sselect_hyperslab(s, H5S_SELECT_SET, start.data(), nullptr,
                                      count.data(), nullptr);
  if (status >= 0)
    status = H5Dread(d, H5T_NATIVE_DOUBLE, mem, s, H5P_DEFAULT, out.data());
  H5Sclose(mem);
  H5Sclose(s);
  H5Dclose(d);
  if (status < 0)
    throw std::runtime_error("HDF5 hyperslab read failure");
  return out;
}
void write_ids(hid_t f, const char *name, const std::vector<long long> &ids) {
  hsize_t n = ids.size();
  hid_t s = H5Screate_simple(1, &n, nullptr);
  hid_t d = H5Dcreate2(f, name, H5T_STD_I64LE, s, H5P_DEFAULT, H5P_DEFAULT,
                       H5P_DEFAULT);
  if (d < 0 || H5Dwrite(d, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                        ids.data()) < 0)
    throw std::runtime_error("HDF5 ID output failed");
  H5Dclose(d);
  H5Sclose(s);
}
int execute_v2(const json &c, const fs::path &input, const fs::path &dir,
               const json &command) {
  namespace dist = rt::distributed;
  dist::Options options;
  options.formal_scheme = rt::parse_formal_scheme(c.value("formal_scheme", "linear"));
  options.upstream_scheme = rt::parse_upstream_scheme(c.value("upstream_scheme", "linear"));
  options.periodic_max_limiter_updates =
      c.value("periodic_max_limiter_updates", options.periodic_max_limiter_updates);
  options.packs_per_rank = c.value("packs_per_rank", 4);
  options.angle_batch_size = c.value("angle_batch_size", 4);
  options.output_intensity = c.value("output_intensity", true);
  options.shared_face_heating = c.value("shared_face_heating", false);
  options.periodic_max_matvec = c.value("periodic_max_matvec", 1000);
  options.periodic_krylov_restart =
      c.value("periodic_krylov_restart", options.periodic_krylov_restart);
  options.periodic_relative_tolerance =
      c.value("periodic_relative_tolerance", 1e-10);
  if (c.at("ndim").get<int>() != rt::dimensions ||
      (c.contains("ncomp") && c.at("ncomp").get<int>() != MAP_NCOMP))
    throw std::runtime_error("input D/V mismatch");
  Kokkos::Timer init;
  dist::Geometry g(
      c.at("shape").get<std::vector<int>>(),
      c.at("block_shape").get<std::vector<int>>(),
      c.at("lower_cm").get<std::vector<double>>(),
      c.at("upper_cm").get<std::vector<double>>(),
      c.value("periodic_axes", std::vector<bool>(rt::dimensions, false)),
      options, MPI_COMM_WORLD);
  std::string error;
  if (fs::exists(dir))
    error = "run directory already exists";
  dist::coordinated(g.comm, error);
  const auto requested = c.at("quadrature").value("rule", "LSE_S4"),
             rule = rt::canonical_rule(requested);
  if (requested == "A4" && g.rank == 0)
    std::cerr << "Deprecated quadrature A4: using historical LSE_S4\n";
  rt::Angles angles;
  if (rule == "custom") {
    int count = c.at("quadrature").at("count");
    if (count < 1 || count > 100000)
      throw std::runtime_error("invalid angle count");
    angles = {rt::Vectors("rt_angles", count, 3),
              Kokkos::View<double *>("rt_weights", count)};
  } else
    angles = rt::make_angles(rule, c.at("quadrature").value("polar", 4));
  dist::Medium medium(g);
  dist::Boundary boundary(g, angles.size());
  auto input_temperature = Kokkos::create_mirror_view(medium.temperature);
  auto input_chi = Kokkos::create_mirror_view(medium.chi);
  auto input_boundary = Kokkos::create_mirror_view(boundary.incoming);
  fs::path path = c.at("medium_h5").get<std::string>();
  if (path.is_relative())
    path = input.parent_path() / path;
  try {
    if (const char *inject = std::getenv("MAP_RT_FAIL_READ_RANK"))
      if (g.rank == std::atoi(inject))
        throw std::runtime_error("injected_ranklocal_read");
    H5File f(path, false);
    if (rule == "custom") {
      auto n = read(f.id, "angles", {(hsize_t)angles.size(), 3}),
           w = read(f.id, "weights", {(hsize_t)angles.size()});
      auto hn = Kokkos::create_mirror_view(angles.direction);
      auto hw = Kokkos::create_mirror_view(angles.weight);
      std::copy(n.begin(), n.end(), hn.data());
      std::copy(w.begin(), w.end(), hw.data());
      Kokkos::deep_copy(angles.direction, hn);
      Kokkos::deep_copy(angles.weight, hw);
    }
    std::vector<hsize_t> full{1, (hsize_t)g.n[2], (hsize_t)g.n[1],
                              (hsize_t)g.n[0]};
    auto bf = full;
    bf.insert(bf.begin(), angles.size());
    for (int id : g.local_blocks) {
      const auto &b = g.blocks[id];
      std::vector<hsize_t> start{0, (hsize_t)b.begin[2], (hsize_t)b.begin[1],
                                 (hsize_t)b.begin[0]},
          count{1, (hsize_t)(b.end[2] - b.begin[2]),
                (hsize_t)(b.end[1] - b.begin[1]),
                (hsize_t)(b.end[0] - b.begin[0])};
      auto t = read_slab(f.id, "T", full, start, count),
           chi = read_slab(f.id, "chi", full, start, count);
      auto bs = start, bc = count;
      bs.insert(bs.begin(), 0);
      bc.insert(bc.begin(), angles.size());
      auto incoming = read_slab(f.id, "boundary", bf, bs, bc);
      for (size_t p = 0; p < b.ids.size(); ++p) {
        input_temperature(b.pack, b.slot, p) = t[p];
        input_chi(b.pack, b.slot, p) = chi[p];
        for (int q = 0; q < angles.size(); ++q)
          input_boundary(q, b.pack, b.slot, p) =
              incoming[q * b.ids.size() + p];
      }
    }
    f.close();
  } catch (const std::exception &e) {
    error = e.what();
  }
  dist::coordinated(g.comm, error);
  if (const char *inject = std::getenv("MAP_RT_INVALID_RANK"))
    if (g.rank == std::atoi(inject) && !g.ids.empty())
      dist::at(input_chi, g, 0) = -1;
  Kokkos::deep_copy(medium.temperature, input_temperature);
  Kokkos::deep_copy(medium.chi, input_chi);
  Kokkos::deep_copy(boundary.incoming, input_boundary);
  const double initialization = init.seconds();
  auto result = [&]() {
    try {
      return dist::solve(g, medium, angles, boundary);
    } catch (const dist::PeriodicFailure &failure) {
      if (g.rank == 0 && options.upstream_scheme == rt::UpstreamScheme::limited_quadratic)
        std::cerr << json{{"status", "failure"}, {"reason", failure.what()},
                          {"periodic_matvecs", failure.matvecs},
                          {"frozen_history", failure.history},
                          {"limiter_history", failure.limiter_history}}.dump() << '\n';
      throw;
    }
  }();
  const auto out_qabs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.Qabs);
  const auto out_qdiv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.Qdiv);
  const auto out_flux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.F);
  double local_energy[6] = {}, global_energy[6] = {};
  double volume = 1;
  for (int d = 0; d < rt::dimensions; ++d)
    volume *= g.dx[d];
  for (size_t i = 0; i < g.ids.size(); ++i) {
    auto v = g.coord(g.ids[i]);
    auto a = g.address[i];
    bool interior = true;
    for (int d = 0; d < rt::dimensions; ++d)
      if (!g.periodic[d] && (v[d] == 0 || v[d] == g.n[d] - 1))
        interior = false;
    if (interior) {
      double q = dist::get(out_qabs, g, i),
             qd = dist::get(out_qdiv, g, i);
      local_energy[0] += q * volume;
      local_energy[1] += qd * volume;
      local_energy[4] += std::abs(q) * volume;
      local_energy[5] += std::abs(q - qd) * volume;
    }
    for (int d = 0; d < rt::dimensions; ++d)
      if (!g.periodic[d] && (v[d] == 0 || v[d] == g.n[d] - 1)) {
        bool face = true;
        for (int e = 0; e < rt::dimensions; ++e)
          if (e != d && !g.periodic[e] && (v[e] == 0 || v[e] == g.n[e] - 1))
            face = false;
        if (face) {
          double flux = out_flux(a[0], a[1], a[2], d) * (v[d] == 0 ? -1 : 1) *
                        volume / g.dx[d];
          local_energy[2] += flux;
          local_energy[3] += std::abs(flux);
        }
      }
  }
  Kokkos::Timer reduce_timer;
  dist::checkmpi(MPI_Allreduce(local_energy, global_energy, 6, MPI_DOUBLE,
                               MPI_SUM, g.comm),
                 g.comm);
  result.reduce_seconds += reduce_timer.seconds();
  error.clear();
  for (double value : global_energy)
    if (!std::isfinite(value))
      error = "nonfinite_global_energy_diagnostics";
  dist::coordinated(g.comm, error);
  json energy = {{"volume_Qabs", global_energy[0]},
                 {"volume_Qdiv", global_energy[1]},
                 {"outward_boundary_flux", global_energy[2]},
                 {"absolute_boundary_flux", global_energy[3]},
                 {"volume_absolute_Qabs", global_energy[4]},
                 {"volume_absolute_Qabs_minus_Qdiv", global_energy[5]},
                 {"relative_residual",
                  std::abs(global_energy[0] + global_energy[2]) /
                      std::max(global_energy[4] + global_energy[3], 1e-300)},
                 {"Qdiv_flux_residual", global_energy[1] + global_energy[2]}};
  Kokkos::Timer io;
  error.clear();
  try {
    if (g.rank == 0 && !fs::create_directories(dir))
      throw std::runtime_error("cannot reserve run directory");
  } catch (const std::exception &e) {
    error = e.what();
  }
  dist::coordinated(g.comm, error);
  dist::checkmpi(MPI_Barrier(g.comm), g.comm);
  json metadata;
  error.clear();
  try {
    const std::string filename = "rank-" + std::to_string(g.rank) + ".h5";
    if (const char *inject = std::getenv("MAP_RT_FAIL_WRITE_RANK"))
      if (g.rank == std::atoi(inject))
        throw std::runtime_error("injected_ranklocal_write");
    H5File f(dir / filename, true);
    hsize_t count = g.ids.size();
    std::vector<double> t(count), chi(count), B(count), J(count), Q(count),
        Qd(count), F(count * 3), coords(count * 3), indices(count * 3),
        owned(count * 3), bc(count * angles.size()),
        I(options.output_intensity ? count * angles.size() : 0);
    const auto out_source = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), medium.source);
    const auto out_J = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.J);
    dist::Rays::HostMirror out_intensity;
    if (options.output_intensity)
      out_intensity = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.intensity);
    std::vector<long long> blockids(count), owners(count, g.rank);
    for (size_t i = 0; i < count; ++i) {
      auto a = g.address[i];
      t[i] = dist::get(input_temperature, g, i);
      chi[i] = dist::get(input_chi, g, i);
      B[i] = dist::get(out_source, g, i);
      J[i] = dist::get(out_J, g, i);
      Q[i] = dist::get(out_qabs, g, i);
      Qd[i] = dist::get(out_qdiv, g, i);
      auto v = g.coord(g.ids[i]);
      blockids[i] = g.block_of(g.ids[i]);
      for (int d = 0; d < 3; ++d) {
        F[i * 3 + d] = out_flux(a[0], a[1], a[2], d);
        coords[i * 3 + d] = g.coordinate(d, v[d]);
        indices[i * 3 + d] = v[d];
        owned[i * 3 + d] = a[d];
      }
      for (int q = 0; q < angles.size(); ++q) {
        bc[q * count + i] = input_boundary(q, a[0], a[1], a[2]);
        if (options.output_intensity)
          I[q * count + i] = out_intensity(q, a[0], a[1], a[2]);
      }
    }
    std::vector<long long> seam_offsets{0}, seam_ids;
    std::vector<double> seam_fluctuation;
    for (int q = 0; q < angles.size(); ++q) {
      seam_ids.insert(seam_ids.end(), result.seam_ids[q].begin(),
                      result.seam_ids[q].end());
      seam_fluctuation.insert(seam_fluctuation.end(),
                              result.seam_fluctuations[q].begin(),
                              result.seam_fluctuations[q].end());
      seam_offsets.push_back(seam_ids.size());
    }
    write_ids(f.id, "periodic_seam_offsets", seam_offsets);
    write_ids(f.id, "periodic_seam_global_ids", seam_ids);
    write(f.id, "periodic_seam_fluctuation", {(hsize_t)seam_fluctuation.size()},
          seam_fluctuation.data());
    write(f.id, "periodic_seam_constant", {(hsize_t)angles.size()},
          result.seam_constants.data());
    write_ids(f.id, "global_node_ids", g.ids);
    write_ids(f.id, "global_block_ids", blockids);
    write_ids(f.id, "owners", owners);
    write(f.id, "global_indices", {count, 3}, indices.data());
    write(f.id, "pack_slot_node", {count, 3}, owned.data());
    write(f.id, "coordinates_cm", {count, 3}, coords.data());
    for (auto item :
         std::vector<std::pair<const char *, const std::vector<double> *>>{
             {"T", &t},
             {"chi", &chi},
             {"B", &B},
             {"J", &J},
             {"Qabs", &Q},
             {"Qdiv", &Qd}})
      write(f.id, item.first, {count}, item.second->data());
    if (options.shared_face_heating) {
      const auto out_qface = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.Qface);
      const auto out_weight = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.mixing_w);
      const auto out_qrad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.Qrad);
      std::vector<double> qface(count), wrad(count), qrad(count), valid(count);
      for (size_t i = 0; i < count; ++i) {
        qface[i] = dist::get(out_qface, g, i);
        wrad[i] = dist::get(out_weight, g, i);
        qrad[i] = dist::get(out_qrad, g, i);
        valid[i] = dist::material_center(g, g.coord(g.ids[i]));
      }
      write(f.id, "Qface", {count}, qface.data());
      write(f.id, "mixing_w", {count}, wrad.data());
      write(f.id, "Qrad", {count}, qrad.data());
      write(f.id, "material_center_valid", {count}, valid.data());
      write_ids(f.id, "face_id", result.face_ids);
      write_ids(f.id, "face_anchor_global_id", result.face_anchors);
      std::vector<long long> normals(result.face_normals.begin(), result.face_normals.end());
      std::vector<long long> face_owners(normals.size(), g.rank);
      write_ids(f.id, "face_normal", normals);
      write_ids(f.id, "face_owner_rank", face_owners);
      hsize_t nf = result.face_ids.size();
      write(f.id, "face_position_cm", {nf, 3}, result.face_positions.data());
      auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.Fface);
      write(f.id, "Fface", {nf}, hf.data());
      if (options.output_intensity) {
        auto hi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result.Iface);
        write(f.id, "Iface", {(hsize_t)angles.size(), nf}, hi.data());
      }
    }
    write(f.id, "F", {count, 3}, F.data());
    if (options.output_intensity)
      write(f.id, "I", {(hsize_t)angles.size(), count}, I.data());
    write(f.id, "boundary", {(hsize_t)angles.size(), count}, bc.data());
    auto hn = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                  angles.direction);
    auto hw =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), angles.weight);
    write(f.id, "angles", {(hsize_t)angles.size(), 3}, hn.data());
    write(f.id, "weights", {(hsize_t)angles.size()}, hw.data());
    f.close();
    if (const char *inject = std::getenv("MAP_RT_REMOVE_SHARD_RANK"))
      if (g.rank == std::atoi(inject))
        fs::remove(dir / filename);
    if (!fs::is_regular_file(dir / filename))
      throw std::runtime_error("missing_output_shard");
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    long long peak_bytes = usage.ru_maxrss;
#ifndef __APPLE__
    peak_bytes *= 1024;
#endif
    metadata = {
        {"peak_process_memory_bytes", peak_bytes},
        {"periodic_seam_diagnostic_bytes",
         (seam_ids.size() + seam_offsets.size()) * sizeof(long long) +
             (seam_fluctuation.size() + result.seam_constants.size()) *
                 sizeof(double)},
        {"input_boundary_bytes", boundary.incoming.size() * sizeof(double)},
        {"periodic_preconditioner",result.periodic_preconditioner},
        {"periodic_mean_losses",result.periodic_mean_losses},
        {"periodic_residual_history", result.residual_history},
        {"residual_history_columns",
         {"operator_calls",
          "kind:0warmup,1GMRES_L2_estimate,2true_max,3final_true_max",
          "I_scale_normalized", "rhs_scale_normalized"}},
        {"direction_sweep_counts", result.direction_sweeps},
        {"sweep_count_columns",
         {"physical_including_source_and_final", "homogeneous_operator",
          "transmission_deficit", "reserved"}},
        {"rank", g.rank},
        {"file", filename},
        {"sha256", map::hash_file((dir / filename).string())},
        {"owned_nodes", count},
        {"shared_face_heating", options.shared_face_heating},
        {"heating_depth_rule", g.periodic[map::rt::dimensions-1] ? "local_cell" : "top_column"},
        {"owned_faces", result.face_ids.size()},
        {"owned_blocks", g.local_blocks},
        {"periodic_residual_I", result.residual_I},
        {"periodic_residual_rhs", result.residual_rhs},
        {"periodic_matvecs", result.matvecs},
        {"messages", result.messages},
        {"working_intensity_bytes", result.working_intensity_bytes},
        {"timing_seconds",
         {{"initialization", initialization + result.initialization_seconds},
          {"medium_exchange", result.medium_exchange_seconds},
          {"sweep_inclusive", result.sweep_seconds},
          {"faces_inclusive", result.face_seconds},
          {"sweep_kernel_exclusive", result.kernel_seconds},
          {"transport_inclusive", result.transport_seconds},
          {"closure", result.closure_seconds},
          {"wait", result.wait_seconds},
          {"reduce", result.reduce_seconds},
          {"io", io.seconds()}}}};
    if (options.upstream_scheme == rt::UpstreamScheme::limited_quadratic) {
      metadata["upstream_interpolation_columns"] = {"applied", "missing", "extrema", "bounds"};
      metadata["center_upstream_interpolation"] = rt::interpolation_record(result.center_interpolation);
      metadata["face_upstream_interpolation"] = rt::interpolation_record(result.face_interpolation);
      metadata["periodic_limiter_history_columns"] = {"outer", "direct_over_I", "residual_over_I",
                                                        "residual_over_rhs"};
      metadata["periodic_limiter_history"] = result.limiter_history;
    }
    validate_json_finite(metadata);
  } catch (const std::exception &e) {
    error = e.what();
  }
  dist::coordinated(g.comm, error);
  std::string text = metadata.dump();
  int length = text.size();
  std::vector<int> counts(g.size), disps(g.size);
  dist::checkmpi(
      MPI_Gather(&length, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, g.comm),
      g.comm);
  int total = 0;
  if (g.rank == 0)
    for (int r = 0; r < g.size; ++r) {
      disps[r] = total;
      total += counts[r];
    }
  std::vector<char> buffer(total);
  dist::checkmpi(MPI_Gatherv(text.data(), length, MPI_CHAR, buffer.data(),
                             counts.data(), disps.data(), MPI_CHAR, 0, g.comm),
                 g.comm);
  error.clear();
  if (g.rank == 0)
    try {
      json shards = json::array();
      for (int r = 0; r < g.size; ++r)
        shards.push_back(
            json::parse(std::string(buffer.data() + disps[r], counts[r])));
      char mpi_version[MPI_MAX_LIBRARY_VERSION_STRING];
      int mpi_length = 0;
      dist::checkmpi(MPI_Get_library_version(mpi_version, &mpi_length), g.comm);
      unsigned hdf_major, hdf_minor, hdf_release;
      H5get_libversion(&hdf_major, &hdf_minor, &hdf_release);
      json manifest = {
          {"energy", energy},
          {"timing_semantics",
           "sweep_inclusive includes plan construction, medium exchange, "
           "transport, closure and reductions; closure includes "
           "transport/reductions; transport includes kernel/halo staging/wait; "
           "kernel is exclusive; rank io excludes metadata publication"},
          {"MPI_library", std::string(mpi_version, mpi_length)},
          {"HDF5_version", std::to_string(hdf_major) + "." +
                               std::to_string(hdf_minor) + "." +
                               std::to_string(hdf_release)},
          {"format", "map.rt.output.v2"},
          {"status", "success"},
          {"ndim", rt::dimensions},
          {"ncomp", MAP_NCOMP},
          {"shape", c.at("shape")},
          {"block_shape", c.at("block_shape")},
          {"augmented_shape", g.n},
          {"periodic_axes", g.periodic},
          {"lower_cm", g.lower},
          {"upper_cm", g.upper},
          {"ranks", g.size},
          {"packs_per_rank", options.packs_per_rank},
          {"angle_batch_size", options.angle_batch_size},
          {"output_intensity", options.output_intensity},
          {"formal_scheme", c.value("formal_scheme", "linear")},
          {"upstream_scheme", c.value("upstream_scheme", "linear")},
          {"periodic_max_limiter_updates", options.periodic_max_limiter_updates},
          {"shared_face_heating", options.shared_face_heating},
        {"heating_depth_rule", g.periodic[map::rt::dimensions-1] ? "local_cell" : "top_column"},
          {"periodic_relative_tolerance", options.periodic_relative_tolerance},
          {"periodic_max_matvec", options.periodic_max_matvec},
          {"periodic_krylov_restart", options.periodic_krylov_restart},
          {"precision", "IEEE float64"},
          {"Kokkos_execution_space", Kokkos::DefaultExecutionSpace::name()},
          {"global_node_order", "x-fast: (z*ny+y)*nx+x"},
          {"periodic_seam_representation",
           "Each direction owns CSR offsets into unique owned wrap-link donor "
           "global IDs; seam=constant[direction]+fluctuation. Present in full "
           "and moments-only outputs."},
          {"shards", shards},
          {"source_sha256", MAP_SOURCE_HASH},
          {"dependency_sha256", MAP_DEPENDENCY_HASH},
          {"binary_sha256",
           map::hash_file(
               fs::canonical(command.at(0).get<std::string>()).string())},
          {"config_sha256", map::hash_file(input.string())},
          {"input_medium_sha256", map::hash_file(path.string())},
          {"quadrature",
           {{"rule", rule},
            {"requested_rule", requested},
            {"count", angles.size()},
            {"polar", rule == "GL" ? json(c.at("quadrature").value("polar", 4))
                                   : json(nullptr)}}},
          {"command", command},
          {"compiler", __VERSION__},
          {"Kokkos_version", KOKKOS_VERSION}};
      fs::copy_file(input, dir / "input.json");
      dump_json(dir / "summary.pending.json", manifest);
      fs::rename(dir / "summary.pending.json", dir / "summary.json");
      std::cout << manifest.dump() << '\n';
    } catch (const std::exception &e) {
      error = e.what();
    }
  dist::coordinated(g.comm, error);
  return 0;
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

  fs::path input, dir;
  bool coeff = false, bezier_coeff = false;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    if (s == "--coefficients")
      coeff = true;
    else if (s == "--bezier-coefficients")
      bezier_coeff = true;
    else if (s == "--input" && i + 1 < argc)
      input = argv[++i];
    else if (s == "--run-dir" && i + 1 < argc)
      dir = argv[++i];
    else
      throw std::runtime_error("unknown or incomplete argument: " + s);
  }
  if (coeff || bezier_coeff) {
    std::cout.precision(17);
    double t;
    while (std::cin >> t) {
      if (!std::isfinite(t) || t < 0)
        throw std::runtime_error("invalid optical depth");
      if (bezier_coeff) {
        auto c = rt::bezier_weights(t);
        std::cout << t << ' ' << c.attenuation << ' ' << c.upstream << ' '
                  << c.control << ' ' << c.downstream << '\n';
      } else {
        auto c = rt::coefficients(t);
        std::cout << t << ' ' << c.attenuation << ' ' << c.upstream << ' '
                  << c.downstream << '\n';
      }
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
  if (c.at("format") == "map.rt.input.v2")
    return execute_v2(c, input, dir, command);
  if (ranks != 1)
    throw std::runtime_error("v1 requires exactly one MPI rank");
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
    std::cerr
        << "Deprecated quadrature rule 'A4': using LSE_S4 (historical nodes); "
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
  const auto formal_name = c.value("formal_scheme", "linear");
  const auto upstream_name = c.value("upstream_scheme", "linear");
  const auto upstream_scheme = rt::parse_upstream_scheme(upstream_name);
  auto r = rt::solve(g, m, a, b, rt::parse_formal_scheme(formal_name), upstream_scheme);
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
        {"formal_scheme", formal_name},
        {"upstream_scheme", upstream_name},
        {"quadrature",
         {{"rule", rule},
          {"requested_rule", requested_rule},
          {"count", a.size()},
          {"polar", rule == "GL" ? json(c.at("quadrature").value("polar", 4))
                                 : json(nullptr)}}},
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
    if (upstream_scheme == rt::UpstreamScheme::limited_quadratic) {
      summary["upstream_interpolation_columns"] = {"applied", "missing", "extrema", "bounds"};
      summary["center_upstream_interpolation"] = rt::interpolation_record(r.upstream_interpolation);
    }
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
