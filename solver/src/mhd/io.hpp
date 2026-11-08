#pragma once
#include "io/output.hpp"
#include "mhd/numerics.hpp"
namespace map::mhd {
struct Image {
  std::vector<uint64_t> ids;
  std::array<std::vector<double>, 3> a;
};
inline Image snapshot(MMesh &m, int state = 0) {
  Image h;
  for (auto &p : m.packs) {
    for (auto b : p.blocks)
      h.ids.push_back(b.id);
    for (int f = 0; f < 3; ++f) {
      Shape s = shape(f, m.c, false);
      Cell v("MHD_IO_interior_pack", p.blocks.size(), s.nv, 1, s.y, s.x);
      A in{p.field(f, state)}, out{v, 0};
      int ni = s.x, nj = s.y, nv = s.nv;
      Kokkos::parallel_for(
          "MHD_IO_pack", p.blocks.size() * ni * nj, KOKKOS_LAMBDA(int n) {
            int i = n % ni, j = (n / ni) % nj, b = n / (ni * nj);
            for (int v = 0; v < nv; ++v)
              out(b, v, j, i) = in(b, v, j, i);
          });
      auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, v);
      h.a[f].insert(h.a[f].end(), a.data(), a.data() + a.size());
    }
  }
  return h;
}
inline std::string image_hash(const Image &h) {
  std::string s;
  for (auto &a : h.a)
    s.append(reinterpret_cast<const char *>(a.data()),
             a.size() * sizeof(double));
  return hash_text(s);
}
inline Json config_record(const Config &c) {
  Json j = config_json(c);
  j["schema_version"] = 2;
  j["physics"] = "ideal_mhd";
  j["vector_components"] = 3;
  j["mu0"] = 1.;
  j["variables"] = {"rho", "mx", "my", "mz", "E", "Bz"};
  j["units"] = {"rho0",    "rho0*v0",   "rho0*v0",
                "rho0*v0", "rho0*v0^2", "sqrt(rho0)*v0"};
  j["riemann"] = "hlle_mhd";
  j["ct"] = c.ct;
  j["energy_definition"] = "E=p/(gamma-1)+rho*v^2/2+Bcell^2/2";
  j["cell_B_definition"] = "Bx=(BxL+BxR)/2; By=(ByD+ByU)/2; Bz=U[5]";
  j["centering"] = {{"U", "Cell"},
                    {"BxFace", "FaceX"},
                    {"ByFace", "FaceY"},
                    {"Ez", "EdgeZ scratch"}};
  j["owner_rule"] =
      "normalized periodic global coordinate; minimum containing BlockId";
  j["ghost_depth"] = NG;
  j["cfl_definition"] = "cfl/max_cells(sum_d((abs(vd)+cf_d)/dx_d))";
  j["wave_direction"] = c.wave_direction;
  j["magnetic_initial"] = {c.magnetic_x, c.magnetic_y, c.magnetic_z};
  j["velocity_initial"] = {c.velocity_x, c.velocity_y, c.velocity_z};
  j["pressure_initial"] = c.pressure;
  return j;
}
inline std::vector<Json> gather_json(Json j, int size) {
  std::string s = j.dump();
  int n = s.size();
  std::vector<int> ns(size), ds(size);
  MPI_Allgather(&n, 1, MPI_INT, ns.data(), 1, MPI_INT, MPI_COMM_WORLD);
  int total = 0;
  for (int i = 0; i < size; ++i) {
    ds[i] = total;
    total += ns[i];
  }
  std::string all(total, ' ');
  MPI_Allgatherv(s.data(), n, MPI_CHAR, all.data(), ns.data(), ds.data(),
                 MPI_CHAR, MPI_COMM_WORLD);
  std::vector<Json> out;
  for (int i = 0; i < size; ++i)
    out.push_back(Json::parse(all.substr(ds[i], ns[i])));
  return out;
}
inline Json read_json(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("MHD metadata missing");
  Json j;
  f >> j;
  return j;
}
struct Restart {
  double time = 0, dt = 0;
  long long step = 0, rejected = 0, retries = 0;
  int next = 0;
};
struct IO {
  MMesh &m;
  std::string dir, parent, origin;
  bool vtk;
  Json source_chain = Json::array(), origin_config;
  explicit IO(MMesh &mesh, std::string path, bool v)
      : m(mesh), dir(std::move(path)), origin(hash_file(m.c.input)), vtk(v) {
    origin_config = config_record(m.c);
    int bad = 0;
    try {
      if (fs::exists(dir)) {
        for (auto &e : fs::directory_iterator(dir))
          if (e.path().extension() != ".ini")
            throw std::runtime_error("MHD run directory not fresh");
      }
      fs::create_directories(dir);
    } catch (...) {
      bad = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (bad)
      throw std::runtime_error("MHD fresh run directory required");
  }
  std::string publish(int event, const Restart &r) {
    std::ostringstream name;
    name << (event < 0 ? "terminal_snapshot" : "event_");
    if (event >= 0)
      name << std::setw(4) << std::setfill('0') << event;
    std::string ed = dir + "/" + name.str();
    int bad = 0;
    Json shard;
    bool checkpoint = false;
    for (double t : m.c.checkpoints)
      checkpoint |= event >= 0 && near(t, r.time);
    Json meta = {
        {"schema_version", 2},
        {"kind", checkpoint ? "checkpoint" : "snapshot"},
        {"event", event},
        {"time", r.time},
        {"nstep", r.step},
        {"dt", r.dt},
        {"next_event", r.next},
        {"rejected", r.rejected},
        {"retries", r.retries},
        {"config", config_record(m.c)},
        {"source_sha256", MAP_SOURCE_HASH},
        {"dependency_sha256", MAP_DEPENDENCY_HASH},
        {"backend", Kokkos::DefaultExecutionSpace::name()},
        {"transport", "remote HostSpace staging; local device copy"},
        {"parent_manifest_sha256", parent},
        {"origin_input_sha256", origin},
        {"origin_config", origin_config},
        {"source_chain", source_chain},
        {"processed_output_prefix",
         std::vector<double>(m.c.outputs.begin(),
                             m.c.outputs.begin() + r.next)},
        {"writer_ranks", m.size},
        {"topology_epoch", m.topology.epoch},
        {"topology_sha256",
         hash_text(std::to_string(m.c.nx) + "," + std::to_string(m.c.ny) + "," +
                   std::to_string(m.c.bx) + "," + std::to_string(m.c.by))}};
    try {
      fs::create_directories(ed);
      if (fs::exists(ed + "/manifest.json"))
        throw std::runtime_error("MHD refusing to overwrite committed output");
      auto h = snapshot(m);
      std::string file = "rank_" + std::to_string(m.rank) + ".h5",
                  tmp = ed + "/" + file + ".tmp", path = ed + "/" + file;
      hid_t f = H5Fcreate(tmp.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
      if (f < 0)
        throw std::runtime_error("MHD HDF5 create failed");
      dataset(f, "BlockId", {h.ids.size()}, H5T_STD_U64LE, H5T_NATIVE_UINT64,
              h.ids.data());
      const char *names[3] = {"U", "BxFace", "ByFace"};
      for (int id = 0; id < 3; ++id) {
        Shape s = shape(id, m.c, false);
        dataset(f, names[id],
                {h.ids.size(), size_t(s.nv), size_t(s.y), size_t(s.x)},
                H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, h.a[id].data());
      }
      std::vector<double> bcell(h.ids.size() * 3 * m.c.bx * m.c.by),
          pressure(h.ids.size() * m.c.bx * m.c.by);
      size_t cells = m.c.bx * m.c.by;
      for (size_t b = 0; b < h.ids.size(); ++b)
        for (int j = 0; j < m.c.by; ++j)
          for (int i = 0; i < m.c.bx; ++i) {
            size_t n = j * m.c.bx + i;
            double x =
                .5 *
                (h.a[1][b * m.c.by * (m.c.bx + 1) + j * (m.c.bx + 1) + i] +
                 h.a[1][b * m.c.by * (m.c.bx + 1) + j * (m.c.bx + 1) + i + 1]);
            double y =
                .5 * (h.a[2][b * (m.c.by + 1) * m.c.bx + j * m.c.bx + i] +
                      h.a[2][b * (m.c.by + 1) * m.c.bx + (j + 1) * m.c.bx + i]);
            double z = h.a[0][(b * NU + 5) * cells + n],
                   rho = h.a[0][b * NU * cells + n], kin = 0;
            for (int d = 0; d < 3; ++d) {
              double mom = h.a[0][(b * NU + d + 1) * cells + n];
              kin += mom * mom / rho;
            }
            bcell[(b * 3) * cells + n] = x;
            bcell[(b * 3 + 1) * cells + n] = y;
            bcell[(b * 3 + 2) * cells + n] = z;
            pressure[b * cells + n] =
                (m.c.gamma - 1) *
                ((h.a[0][(b * NU + 4) * cells + n] - .5 * kin) -
                 .5 * (x * x + y * y + z * z));
          }
      dataset(f, "Bcell_derived",
              {h.ids.size(), 3, size_t(m.c.by), size_t(m.c.bx)}, H5T_IEEE_F64LE,
              H5T_NATIVE_DOUBLE, bcell.data());
      dataset(f, "pressure_derived",
              {h.ids.size(), size_t(m.c.by), size_t(m.c.bx)}, H5T_IEEE_F64LE,
              H5T_NATIVE_DOUBLE, pressure.data());
      text_dataset(f, "metadata_json", meta.dump());
      hcheck(H5Fclose(f));
      fs::rename(tmp, path);
      if (vtk)
        for (size_t b = 0; b < h.ids.size(); ++b) {
          auto block = m.topology.all[h.ids[b]];
          std::ofstream o(ed + "/block_" + std::to_string(block.id) + ".vti");
          o << std::setprecision(17)
            << "<?xml version=\"1.0\"?><VTKFile type=\"ImageData\" "
               "version=\"1.0\" byte_order=\"LittleEndian\"><ImageData "
               "WholeExtent=\"0 "
            << m.c.bx << " 0 " << m.c.by << " 0 0\" Origin=\""
            << m.c.xmin + block.ix * m.c.bx * m.c.dx() << " "
            << m.c.ymin + block.iy * m.c.by * m.c.dy() << " 0\" Spacing=\""
            << m.c.dx() << " " << m.c.dy() << " 1\"><Piece Extent=\"0 "
            << m.c.bx << " 0 " << m.c.by << " 0 0\"><CellData>";
          for (int v = 0; v < 10; ++v) {
            const char *namesv[10] = {
                "rho", "mx",         "my",         "mz",         "E",
                "Bz",  "Bx_derived", "By_derived", "Bz_derived", "p_derived"};
            o << "<DataArray type=\"Float64\" Name=\"" << namesv[v]
              << "\" format=\"ascii\">";
            for (size_t n = 0; n < cells; ++n)
              o << (v < 6   ? h.a[0][(b * NU + v) * cells + n]
                    : v < 9 ? bcell[(b * 3 + v - 6) * cells + n]
                            : pressure[b * cells + n])
                << " ";
            o << "</DataArray>";
          }
          o << "</CellData></Piece></ImageData></VTKFile>\n";
          if (!o)
            throw std::runtime_error("MHD VTK failed");
        }
      shard = {{"rank", m.rank},
               {"file", file},
               {"sha256", hash_file(path)},
               {"bytes", fs::file_size(path)},
               {"blocks", h.ids}};
    } catch (const std::exception &e) {
      std::cerr << "MHD output rank " << m.rank << ": " << e.what() << "\n";
      bad = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (bad)
      throw std::runtime_error("MHD output shard failed");
    auto shards = gather_json(shard, m.size);
    std::string manifest = ed + "/manifest.json";
    if (m.rank == 0)
      try {
        Json j = meta;
        j["metadata"] = meta;
        j["metadata_sha256"] = hash_text(meta.dump());
        j["shards"] = shards;
        std::ofstream o(manifest + ".tmp");
        o << j.dump(2) << "\n";
        o.close();
        if (!o)
          throw std::runtime_error("MHD manifest write failed");
        fs::rename(manifest + ".tmp", manifest);
      } catch (...) {
        bad = 1;
      }
    MPI_Bcast(&bad, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (bad)
      throw std::runtime_error("MHD manifest commit failed");
    MPI_Barrier(MPI_COMM_WORLD);
    return manifest;
  }
};
template <class T>
inline std::vector<T> read_dataset(hid_t f, const char *name,
                                   std::vector<hsize_t> dims, hid_t type) {
  hid_t d = H5Dopen2(f, name, H5P_DEFAULT);
  if (d < 0)
    throw std::runtime_error(std::string("MHD missing dataset ") + name);
  hid_t s = H5Dget_space(d);
  int n = H5Sget_simple_extent_ndims(s);
  std::vector<hsize_t> actual(n);
  H5Sget_simple_extent_dims(s, actual.data(), nullptr);
  if (actual != dims) {
    H5Sclose(s);
    H5Dclose(d);
    throw std::runtime_error("MHD dataset shape/centering mismatch");
  }
  size_t count = 1;
  for (auto a : dims)
    count *= a;
  std::vector<T> a(count);
  if (count)
    hcheck(H5Dread(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, a.data()));
  hcheck(H5Sclose(s));
  hcheck(H5Dclose(d));
  return a;
}
inline Restart restore(MMesh &m, IO &io, std::string path) {
  if (fs::is_directory(path))
    path += "/manifest.json";
  Restart r;
  int bad = 0;
  std::string error;
  try {
    Json j = read_json(path);
    if (j.at("schema_version") != 2 || j.at("kind") != "checkpoint")
      throw std::runtime_error("MHD restart requires schema2 checkpoint");
    Json meta = j.at("metadata");
    if (hash_text(meta.dump()) != j.at("metadata_sha256"))
      throw std::runtime_error("MHD metadata hash mismatch");
    for (auto it = meta.begin(); it != meta.end(); ++it)
      if (j.at(it.key()) != it.value())
        throw std::runtime_error("MHD manifest metadata mismatch");
    Json old = meta.at("config"), now = config_record(m.c);
    Json oi = old, ni = now;
    // Normalize only the comparison copy after validating original hashes.
    // Preserve original metadata and provenance; a CT algorithm change still fails.
    oi["ct"] = canonical_ct(oi.at("ct").get<std::string>());
    for (auto key : {"block_shape", "packs_per_rank", "output_times",
                     "checkpoint_times", "t_end"}) {
      oi.erase(key);
      ni.erase(key);
    }
    if (oi != ni)
      throw std::runtime_error(
          "MHD restart physical/numerical invariant mismatch");
    r.time = meta.at("time");
    r.dt = meta.at("dt");
    r.step = meta.at("nstep");
    r.next = meta.at("next_event");
    r.rejected = meta.at("rejected");
    r.retries = meta.at("retries");
    int event = meta.at("event");
    auto oo = old.at("output_times").get<std::vector<double>>(),
         oc = old.at("checkpoint_times").get<std::vector<double>>();
    if (!finite(r.time) || !finite(r.dt) || r.time < 0 || r.dt < 0 ||
        r.step < 0 || r.rejected < 0 || r.retries < 0 || event < 0 ||
        event >= int(oo.size()) || !near(r.time, oo[event]) ||
        r.next != event + 1 || r.time > m.c.end ||
        old.at("t_end").get<double>() > m.c.end)
      throw std::runtime_error("MHD checkpoint time/event mismatch");
    bool iscp = false;
    for (double x : oc)
      iscp |= near(x, r.time);
    if (!iscp)
      throw std::runtime_error("MHD kind not in checkpoint schedule");
    if (meta.at("processed_output_prefix") !=
        Json(std::vector<double>(oo.begin(), oo.begin() + r.next)))
      throw std::runtime_error("MHD checkpoint cursor prefix mismatch");
    auto preserved = [&](const std::vector<double> &before,
                         const std::vector<double> &after) {
      for (double x : before) {
        int n = 0;
        for (double y : after)
          n += near(x, y);
        if (n != 1)
          throw std::runtime_error("MHD restart deleted/changed old event");
      }
      for (double y : after) {
        bool has = false;
        for (double x : before)
          has |= near(x, y);
        if (!has && (y < r.time || near(y, r.time)))
          throw std::runtime_error("MHD restart inserted past/current event");
      }
    };
    preserved(oo, m.c.outputs);
    preserved(oc, m.c.checkpoints);
    auto bs = old.at("block_shape").get<std::vector<int>>();
    if (bs.size() != 3 || bs[0] < 2 || bs[1] < 2 || bs[2] != 1 ||
        bs[0] > m.c.nx || bs[1] > m.c.ny || m.c.nx % bs[0] || m.c.ny % bs[1])
      throw std::runtime_error("MHD old block shape invalid");
    int obx = bs[0], oby = bs[1], onbx = m.c.nx / obx;
    std::array<std::vector<double>, 3> global;
    global[0].assign(NU * m.c.nx * m.c.ny,
                     std::numeric_limits<double>::quiet_NaN());
    global[1].assign((m.c.nx + 1) * m.c.ny,
                     std::numeric_limits<double>::quiet_NaN());
    global[2].assign(m.c.nx * (m.c.ny + 1),
                     std::numeric_limits<double>::quiet_NaN());
    std::vector<int> seen((m.c.nx / obx) * (m.c.ny / oby), 0);
    int writer = meta.at("writer_ranks");
    if (writer < 1 || writer > 1000000 ||
        j.at("shards").size() != size_t(writer))
      throw std::runtime_error("MHD writer/shard count mismatch");
    std::set<int> ranks;
    std::set<std::string> files;
    for (auto sh : j.at("shards")) {
      int rank = sh.at("rank");
      fs::path rel = sh.at("file").get<std::string>();
      if (rank < 0 || rank >= writer || !ranks.insert(rank).second ||
          rel.is_absolute() || rel.string().find("..") != std::string::npos ||
          !files.insert(rel.string()).second)
        throw std::runtime_error("MHD illegal/repeated shard path or rank");
      std::string file = (fs::path(path).parent_path() / rel).string();
      if (fs::is_symlink(file) || !fs::exists(file) ||
          fs::file_size(file) != sh.at("bytes").get<uint64_t>() ||
          hash_file(file) != sh.at("sha256"))
        throw std::runtime_error("MHD shard bytes/hash mismatch");
      auto ids = sh.at("blocks").get<std::vector<uint64_t>>();
      hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
      if (f < 0)
        throw std::runtime_error("MHD restart HDF open failed");
      auto md = map::dimensions(f, "metadata_json");
      if (md.size() != 1)
        throw std::runtime_error("MHD shard metadata shape mismatch");
      auto text = read_dataset<char>(f, "metadata_json", md, H5T_NATIVE_UCHAR);
      if (Json::parse(text.begin(), text.end()) != meta)
        throw std::runtime_error("MHD shard time/metadata inconsistency");
      auto storedids =
          read_dataset<uint64_t>(f, "BlockId", {ids.size()}, H5T_NATIVE_UINT64);
      if (storedids != ids)
        throw std::runtime_error("MHD block IDs mismatch");
      for (int id = 0; id < 3; ++id) {
        int nx = obx + (id == 1), ny = oby + (id == 2), nv = id == 0 ? NU : 1;
        const char *names[3] = {"U", "BxFace", "ByFace"};
        auto a = read_dataset<double>(
            f, names[id], {ids.size(), size_t(nv), size_t(ny), size_t(nx)},
            H5T_NATIVE_DOUBLE);
        for (size_t b = 0; b < ids.size(); ++b) {
          if (ids[b] >= seen.size())
            throw std::runtime_error("MHD illegal block ID");
          if (id == 0 && seen[ids[b]]++)
            throw std::runtime_error("MHD repeated cell block");
          int x = (ids[b] % onbx) * obx, y = (ids[b] / onbx) * oby;
          for (int v = 0; v < nv; ++v)
            for (int j1 = 0; j1 < ny; ++j1)
              for (int i1 = 0; i1 < nx; ++i1) {
                int gn = m.c.nx + (id == 1), gm = m.c.ny + (id == 2);
                size_t target = (v * gm + y + j1) * gn + x + i1;
                double value = a[((b * nv + v) * ny + j1) * nx + i1];
                if (!finite(value))
                  throw std::runtime_error("MHD nonfinite checkpoint");
                if (finite(global[id][target]) && global[id][target] != value)
                  throw std::runtime_error("MHD duplicate face disagreement");
                global[id][target] = value;
              }
        }
      }
      hcheck(H5Fclose(f));
    }
    for (int n : seen)
      if (n != 1)
        throw std::runtime_error("MHD missing block coverage");
    for (auto &a : global)
      for (double x : a)
        if (!finite(x))
          throw std::runtime_error("MHD incomplete field coverage");
    if (m.c.bcx == "periodic")
      for (int y = 0; y < m.c.ny; ++y)
        if (global[1][y * (m.c.nx + 1)] != global[1][y * (m.c.nx + 1) + m.c.nx])
          throw std::runtime_error("MHD periodic Bx face disagreement");
    if (m.c.bcy == "periodic")
      for (int x = 0; x < m.c.nx; ++x)
        if (global[2][x] != global[2][m.c.ny * m.c.nx + x])
          throw std::runtime_error("MHD periodic By face disagreement");
    for (auto &p : m.packs)
      for (int id = 0; id < 3; ++id) {
        auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                     p.field(id, 0));
        Shape s = shape(id, m.c, false);
        int gn = m.c.nx + (id == 1), gm = m.c.ny + (id == 2);
        for (size_t b = 0; b < p.blocks.size(); ++b) {
          auto block = p.blocks[b];
          for (int v = 0; v < s.nv; ++v)
            for (int y = 0; y < s.y; ++y)
              for (int x = 0; x < s.x; ++x)
                a(b, v, 0, y + NG, x + NG) =
                    global[id][(v * gm + block.iy * m.c.by + y) * gn +
                               block.ix * m.c.bx + x];
        }
        Kokkos::deep_copy(p.field(id, 0), a);
      }
    r.next = 0;
    while (r.next < int(m.c.outputs.size()) &&
           (m.c.outputs[r.next] < r.time || near(m.c.outputs[r.next], r.time)))
      ++r.next;
    io.parent = hash_file(path);
    io.origin = meta.at("origin_input_sha256");
    io.origin_config = meta.at("origin_config");
    io.source_chain = meta.at("source_chain");
    if (!io.source_chain.is_array())
      throw std::runtime_error("MHD invalid source chain");
    io.source_chain.push_back(
        {{"manifest_sha256", io.parent},
         {"source_sha256", meta.at("source_sha256")},
         {"dependency_sha256", meta.at("dependency_sha256")},
         {"time", r.time},
         {"nstep", r.step}});
  } catch (const std::exception &e) {
    bad = 1;
    error = e.what();
  }
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (bad)
    throw std::runtime_error("MHD restart rejected: " + error);
  return r;
}
} // namespace map::mhd
