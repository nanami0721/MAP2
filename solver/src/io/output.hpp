#pragma once
#include "io/sha256.hpp"
#include "mesh/topology.hpp"
#include <filesystem>
#include <fstream>
#include <hdf5.h>
#include <nlohmann/json.hpp>
namespace map {
using Json = nlohmann::json;
namespace fs = std::filesystem;
inline void hcheck(herr_t x) {
  if (x < 0)
    throw std::runtime_error("HDF5 operation failed");
}
inline void dataset(hid_t f, const char *name, const std::vector<hsize_t> &dims,
                    hid_t disk, hid_t mem, const void *data) {
  hid_t space = H5Screate_simple(dims.size(), dims.data(), nullptr);
  if (space < 0)
    throw std::runtime_error("HDF5 dataspace failed");
  hid_t d =
      H5Dcreate2(f, name, disk, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  if (d < 0) {
    H5Sclose(space);
    throw std::runtime_error("HDF5 dataset create failed");
  }
  if (data)
    hcheck(H5Dwrite(d, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, data));
  hcheck(H5Dclose(d));
  hcheck(H5Sclose(space));
}
inline void text_dataset(hid_t f, const char *name, const std::string &s) {
  dataset(f, name, {s.size()}, H5T_STD_U8LE, H5T_NATIVE_UCHAR, s.data());
}
inline Json config_json(const Config &c) {
  return Json{{"schema_version", 1},
              {"ndim", 2},
              {"active_axes", {0, 1}},
              {"global_shape", {c.nx, c.ny, 1}},
              {"bounds", {c.xmin, c.xmax, c.ymin, c.ymax, 0., 1.}},
              {"block_shape", {c.bx, c.by, 1}},
              {"problem", c.problem},
              {"gamma", c.gamma},
              {"shear_a", c.a},
              {"perturb_sigma", c.sigma},
              {"perturb_amplitude", c.amp},
              {"perturb_kx", c.kx},
              {"boundary_x", c.bcx},
              {"boundary_y", c.bcy},
              {"rho0", 1.},
              {"L0", 1.},
              {"v0", 1.},
              {"variables", {"rho", "mx", "my", "mz", "E"}},
              {"units", {"rho0", "rho0*v0", "rho0*v0", "rho0*v0", "rho0*v0^2"}},
              {"precision", "fp64"},
              {"reconstruction", "mc_plm"},
              {"riemann", "hllc_ideal"},
              {"time_integrator", "ssprk2"},
              {"cfl", c.cfl},
              {"rho_min", 1e-12},
              {"p_min", 1e-12},
              {"max_retry", 8},
              {"output_times", c.outputs},
              {"checkpoint_times", c.checkpoints},
              {"t_end", c.end},
              {"packs_per_rank", c.packs}};
}
inline std::vector<double> snapshot(Mesh &m, int state = 0) {
  size_t nb = 0;
  for (auto &p : m.packs)
    nb += p.blocks.size();
  std::vector<double> host(nb * NV * m.c.bx * m.c.by);
  size_t offset = 0;
  int nx = m.c.bx, ny = m.c.by;
  for (auto &p : m.packs) {
    int n = p.blocks.size();
    Cell packed("snapshot_interiors", n, NV, 1, ny, nx);
    Accessor u{state == 0 ? p.un : state == 1 ? p.us : p.uc};
    Kokkos::parallel_for(
        "snapshot_pack", n * nx * ny, KOKKOS_LAMBDA(int z) {
          int i = z % nx, j = (z / nx) % ny, b = z / (nx * ny);
          for (int v = 0; v < NV; ++v)
            packed(b, v, 0, j, i) = u(b, v, j, i);
        });
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, packed);
    std::copy(h.data(), h.data() + h.size(), host.data() + offset);
    offset += h.size();
  }
  return host;
}
inline void write_vtk(const std::string &dir, const Block &b, const Config &c,
                      const double *u) {
  std::string path = dir + "/block_" + std::to_string(b.id) + ".vti";
  std::ofstream f(path);
  if (!f)
    throw std::runtime_error("VTK open failed");
  f << std::setprecision(17)
    << "<?xml version=\"1.0\"?><VTKFile type=\"ImageData\" version=\"1.0\" "
       "byte_order=\"LittleEndian\"><ImageData WholeExtent=\"0 "
    << c.bx << " 0 " << c.by << " 0 0\" Origin=\""
    << c.xmin + b.ix * c.bx * c.dx() << " " << c.ymin + b.iy * c.by * c.dy()
    << " 0\" Spacing=\"" << c.dx() << " " << c.dy() << " 1\"><Piece Extent=\"0 "
    << c.bx << " 0 " << c.by << " 0 0\"><CellData>\n";
  int cells = c.bx * c.by;
  for (auto name : {"rho", "vx", "vy", "vz", "p", "E"}) {
    f << "<DataArray type=\"Float64\" Name=\"" << name
      << "\" format=\"ascii\">\n";
    for (int q = 0; q < cells; ++q) {
      double rho = u[q], value = rho;
      if (std::string(name) == "vx")
        value = u[cells + q] / rho;
      else if (std::string(name) == "vy")
        value = u[2 * cells + q] / rho;
      else if (std::string(name) == "vz")
        value = u[3 * cells + q] / rho;
      else if (std::string(name) == "p")
        value = (c.gamma - 1) *
                (u[4 * cells + q] - .5 *
                                        (u[cells + q] * u[cells + q] +
                                         u[2 * cells + q] * u[2 * cells + q] +
                                         u[3 * cells + q] * u[3 * cells + q]) /
                                        rho);
      else if (std::string(name) == "E")
        value = u[4 * cells + q];
      f << value << " ";
    }
    f << "\n</DataArray>\n";
  }
  f << "</CellData></Piece></ImageData></VTKFile>\n";
  f.close();
  if (!f)
    throw std::runtime_error("VTK write failed");
}
struct Output {
  Mesh &m;
  std::string dir, run_id, origin_input, restart_input, parent_manifest,
      restart_id, code_hash, dependency_hash;
  Json origin_config, source_chain = Json::array();
  bool vtk = true;
  Output(Mesh &mesh, std::string path) : m(mesh), dir(std::move(path)) {
    run_id = fs::path(dir).filename().string();
    origin_input = hash_file(m.c.input);
    origin_config = config_json(m.c);
#ifdef MAP_SOURCE_HASH
    code_hash = MAP_SOURCE_HASH;
#else
    code_hash = "unrecorded";
#endif
#ifdef MAP_DEPENDENCY_HASH
    dependency_hash = MAP_DEPENDENCY_HASH;
#else
    dependency_hash = "unrecorded";
#endif
    int bad = 0;
    try {
      if (fs::exists(dir))
        for (const auto &entry : fs::directory_iterator(dir)) {
          if (!entry.is_regular_file() || entry.path().extension() != ".ini")
            throw std::runtime_error("run directory already contains non-input "
                                     "artifacts; use a fresh directory");
        }
      fs::create_directories(dir);
    } catch (...) {
      bad = 1;
    }
    int any;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any)
      throw std::runtime_error("cannot create output directory");
  }
  std::string publish(int event, double time, long long nstep, double dt,
                      int next_event, long long rejected, long long retries) {
    bool checkpoint = false;
    for (double t : m.c.checkpoints)
      checkpoint |= event >= 0 && near(t, time);
    std::ostringstream en;
    en << "event_" << std::setw(4) << std::setfill('0') << event;
    std::string eventdir =
        dir + "/" + (event < 0 ? "terminal_snapshot" : en.str());
    int bad = 0;
    std::string error, hash;
    uint64_t bytes = 0;
    Json meta = {
        {"schema_version", 1},
        {"run_id", run_id},
        {"config", config_json(m.c)},
        {"origin_config", origin_config},
        {"origin_input_sha256", origin_input},
        {"restart_input_sha256", restart_input},
        {"parent_checkpoint_manifest_sha256", parent_manifest},
        {"restart_id", restart_id},
        {"source_chain", source_chain},
        {"time", time},
        {"nstep", nstep},
        {"last_accepted_dt", dt},
        {"next_output_index", next_event},
        {"processed_output_prefix",
         std::vector<double>(m.c.outputs.begin(),
                             m.c.outputs.begin() + next_event)},
        {"output_event_id", event},
        {"snapshot_role", event < 0 ? "terminal" : "scheduled"},
        {"retry_count_total", retries},
        {"rejected_attempts_total", rejected},
        {"code_sha256", code_hash},
        {"dependency_sha256", dependency_hash},
        {"backend", Kokkos::DefaultExecutionSpace::name()},
        {"transport", "host-staging"},
        {"topology_epoch", m.epoch},
        {"topology_sha256",
         hash_text(std::to_string(m.c.nx) + "," + std::to_string(m.c.ny) + "," +
                   std::to_string(m.c.bx) + "," + std::to_string(m.c.by))}};
    std::string shard = "rank_" + std::to_string(m.rank) + ".h5",
                tmp = eventdir + "/" + shard + ".tmp",
                final = eventdir + "/" + shard;
    hid_t file = -1;
    try {
      fs::create_directories(eventdir);
      if (fs::exists(eventdir + "/manifest.json"))
        throw std::runtime_error(
            "refusing to overwrite committed output event");
      auto data = snapshot(m);
      size_t n = 0;
      for (auto &p : m.packs)
        n += p.blocks.size();
      std::vector<uint64_t> ids;
      std::vector<int32_t> levels(n, 0), shape;
      std::vector<int64_t> logical, starts;
      std::vector<double> lower, upper, dx;
      size_t b = 0;
      for (auto &p : m.packs)
        for (auto &block : p.blocks) {
          ids.push_back(block.id);
          logical.insert(logical.end(), {block.ix, block.iy, 0});
          starts.insert(starts.end(),
                        {block.ix * m.c.bx, block.iy * m.c.by, 0});
          shape.insert(shape.end(), {m.c.bx, m.c.by, 1});
          lower.insert(lower.end(),
                       {m.c.xmin + block.ix * m.c.bx * m.c.dx(),
                        m.c.ymin + block.iy * m.c.by * m.c.dy(), 0});
          upper.insert(upper.end(),
                       {m.c.xmin + (block.ix + 1) * m.c.bx * m.c.dx(),
                        m.c.ymin + (block.iy + 1) * m.c.by * m.c.dy(), 1});
          dx.insert(dx.end(), {m.c.dx(), m.c.dy(), 1});
          if (vtk)
            write_vtk(eventdir, block, m.c,
                      data.data() + b * NV * m.c.bx * m.c.by);
          ++b;
        }
      file = H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
      if (file < 0)
        throw std::runtime_error("HDF5 create failed");
      for (auto group : {"/blocks", "/fields", "/metadata"}) {
        auto g = H5Gcreate2(file, group, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g < 0)
          throw std::runtime_error("HDF5 group failed");
        H5Gclose(g);
      }
      dataset(file, "/blocks/id", {n}, H5T_STD_U64LE, H5T_NATIVE_UINT64,
              ids.data());
      dataset(file, "/blocks/level", {n}, H5T_STD_I32LE, H5T_NATIVE_INT32,
              levels.data());
      dataset(file, "/blocks/logical", {n, 3}, H5T_STD_I64LE, H5T_NATIVE_INT64,
              logical.data());
      dataset(file, "/blocks/global_cell_start", {n, 3}, H5T_STD_I64LE,
              H5T_NATIVE_INT64, starts.data());
      dataset(file, "/blocks/shape", {n, 3}, H5T_STD_I32LE, H5T_NATIVE_INT32,
              shape.data());
      dataset(file, "/blocks/lower", {n, 3}, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
              lower.data());
      dataset(file, "/blocks/upper", {n, 3}, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
              upper.data());
      dataset(file, "/blocks/dx", {n, 3}, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
              dx.data());
      dataset(file, "/fields/U", {n, 5, 1, hsize_t(m.c.by), hsize_t(m.c.bx)},
              H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, data.data());
      int64_t global[3] = {m.c.nx, m.c.ny, 1};
      dataset(file, "/metadata/global_shape", {3}, H5T_STD_I64LE,
              H5T_NATIVE_INT64, global);
      text_dataset(file, "/metadata/json", meta.dump());
      text_dataset(
          file, "/fields/descriptor_json",
          Json{
              {"names", {"rho", "mx", "my", "mz", "E"}},
              {"centering", "Cell"},
              {"units", {"rho0", "rho0*v0", "rho0*v0", "rho0*v0", "rho0*v0^2"}}}
              .dump());
      hcheck(H5Fflush(file, H5F_SCOPE_GLOBAL));
      hcheck(H5Fclose(file));
      file = -1;
      hash = hash_file(tmp);
      bytes = fs::file_size(tmp);
    } catch (const std::exception &e) {
      if (file >= 0)
        H5Fclose(file);
      bad = 1;
      error = e.what();
    }
    int any;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any)
      throw std::runtime_error("output prepare failed: " + error);
    char hs[65] = {};
    std::copy(hash.begin(), hash.end(), hs);
    std::vector<char> hashes(m.size * 65);
    std::vector<uint64_t> sizes(m.size);
    MPI_Gather(hs, 65, MPI_CHAR, hashes.data(), 65, MPI_CHAR, 0,
               MPI_COMM_WORLD);
    MPI_Gather(&bytes, 1, MPI_UINT64_T, sizes.data(), 1, MPI_UINT64_T, 0,
               MPI_COMM_WORLD);
    try {
      fs::rename(tmp, final);
    } catch (...) {
      bad = 1;
    }
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any)
      throw std::runtime_error("output shard commit failed");
    if (m.rank == 0)
      try {
        Json manifest = {{"schema_version", 1},
                         {"kind", checkpoint ? "checkpoint" : "snapshot"},
                         {"metadata", meta},
                         {"metadata_sha256", hash_text(meta.dump())},
                         {"global_block_count", m.all.size()},
                         {"output_event_id", event},
                         {"time", time},
                         {"nstep", nstep},
                         {"shards", Json::array()}};
        for (int r = 0; r < m.size; ++r)
          manifest["shards"].push_back(
              {{"path", "rank_" + std::to_string(r) + ".h5"},
               {"bytes", sizes[r]},
               {"sha256", std::string(hashes.data() + 65 * r)}});
        std::ofstream f(eventdir + "/manifest.json.tmp");
        f << manifest.dump(2) << "\n";
        f.close();
        if (!f)
          throw std::runtime_error("manifest write failed");
        fs::rename(eventdir + "/manifest.json.tmp",
                   eventdir + "/manifest.json");
        if (vtk) {
          std::ofstream v(eventdir + "/blocks.vtm");
          v << "<VTKFile type=\"vtkMultiBlockDataSet\" "
               "version=\"1.0\"><vtkMultiBlockDataSet>";
          for (auto &b : m.all)
            v << "<DataSet index=\"" << b.id << "\" file=\"block_" << b.id
              << ".vti\"/>";
          v << "</vtkMultiBlockDataSet></VTKFile>";
        }
      } catch (const std::exception &e) {
        bad = 1;
        error = e.what();
      }
    MPI_Bcast(&bad, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (bad)
      throw std::runtime_error("manifest commit failed: " + error);
    return eventdir + "/manifest.json";
  }
};
} // namespace map
