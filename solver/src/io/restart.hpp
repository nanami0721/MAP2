#pragma once
#include "io/output.hpp"
#include <cstring>
#include <iostream>
namespace map {
inline std::vector<hsize_t> dimensions(hid_t f, const char *name) {
  hid_t d = H5Dopen2(f, name, H5P_DEFAULT);
  if (d < 0)
    throw std::runtime_error("missing HDF5 dataset");
  hid_t s = H5Dget_space(d);
  int n = H5Sget_simple_extent_ndims(s);
  std::vector<hsize_t> dims(n);
  H5Sget_simple_extent_dims(s, dims.data(), nullptr);
  H5Sclose(s);
  H5Dclose(d);
  return dims;
}
template <class T>
inline std::vector<T> read_dataset(hid_t f, const char *name, hid_t type,
                                   const std::vector<hsize_t> &expected = {}) {
  auto dims = dimensions(f, name);
  if (!expected.empty() && dims != expected)
    throw std::runtime_error("HDF5 shape mismatch: " + std::string(name));
  size_t n = 1;
  for (auto d : dims)
    n *= d;
  std::vector<T> v(n);
  hid_t d = H5Dopen2(f, name, H5P_DEFAULT);
  if (n)
    hcheck(H5Dread(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()));
  H5Dclose(d);
  return v;
}
struct RestartState {
  double time = 0, dt = 0;
  long long step = 0, rejected = 0, retries = 0;
  int next = 0;
};
inline RestartState restore(Mesh &m, Output &output, const std::string &path) {
  std::ifstream mf(path);
  if (!mf)
    throw std::runtime_error("checkpoint requires committed manifest");
  Json manifest;
  mf >> manifest;
  if (manifest.at("schema_version") != 1 || manifest.at("kind") != "checkpoint")
    throw std::runtime_error("unknown schema or snapshot is not checkpoint");
  auto meta = manifest.at("metadata");
  for (auto key : {"time", "nstep", "output_event_id"})
    if (manifest.at(key) != meta.at(key))
      throw std::runtime_error("manifest top-level metadata mismatch");
  if (hash_text(meta.dump()) != manifest.at("metadata_sha256"))
    throw std::runtime_error("metadata hash mismatch");
  auto old = meta.at("config"), now = config_json(m.c);
  Json invariants_old = old, invariants_new = now;
  for (auto key : {"block_shape", "packs_per_rank", "output_times",
                   "checkpoint_times", "t_end"}) {
    invariants_old.erase(key);
    invariants_new.erase(key);
  }
  if (invariants_old != invariants_new)
    throw std::runtime_error("restart physical/numerical invariant changed");
  RestartState r{meta.at("time"),
                 meta.at("last_accepted_dt"),
                 meta.at("nstep"),
                 meta.at("rejected_attempts_total"),
                 meta.at("retry_count_total"),
                 meta.at("next_output_index")};
  std::vector<double> oo = old.at("output_times"),
                      oc = old.at("checkpoint_times");
  if (m.c.end < old.at("t_end").get<double>())
    throw std::runtime_error("restart cannot shorten t_end");
  auto preserved = [&](const std::vector<double> &before,
                       const std::vector<double> &after) {
    for (double t : before) {
      int count = 0;
      for (double a : after)
        count += near(t, a);
      if (count != 1)
        throw std::runtime_error("restart deleted/changed old event");
    }
    for (double a : after) {
      bool exists = false;
      for (double t : before)
        exists |= near(a, t);
      if (!exists && (a < r.time || near(a, r.time)))
        throw std::runtime_error("restart added past/current event");
    }
  };
  preserved(oo, m.c.outputs);
  preserved(oc, m.c.checkpoints);
  int oldnext = 0;
  while (oldnext < int(oo.size()) &&
         (oo[oldnext] < r.time || near(oo[oldnext], r.time)))
    ++oldnext;
  if (oldnext != r.next ||
      meta.at("processed_output_prefix") !=
          Json(std::vector<double>(oo.begin(), oo.begin() + oldnext)))
    throw std::runtime_error("invalid post-event checkpoint cursor");
  r.next = 0;
  while (r.next < int(m.c.outputs.size()) &&
         (m.c.outputs[r.next] < r.time || near(m.c.outputs[r.next], r.time)))
    ++r.next;
  int nx = m.c.nx, ny = m.c.ny;
  std::vector<double> global(size_t(NV) * nx * ny);
  std::vector<unsigned char> covered(size_t(nx) * ny, 0);
  std::set<uint64_t> ids;
  int oldbx = old.at("block_shape")[0], oldby = old.at("block_shape")[1];
  fs::path base = fs::path(path).parent_path();
  int blocks = 0;
  for (auto &shard : manifest.at("shards")) {
    fs::path rel = shard.at("path").get<std::string>();
    if (rel.is_absolute() || rel.string().find("..") != std::string::npos)
      throw std::runtime_error("invalid shard path");
    auto file = base / rel;
    if (!fs::exists(file) ||
        fs::file_size(file) != shard.at("bytes").get<uint64_t>() ||
        hash_file(file.string()) != shard.at("sha256"))
      throw std::runtime_error("missing/corrupt checkpoint shard");
    hid_t h = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (h < 0)
      throw std::runtime_error("cannot open checkpoint shard");
    try {
      auto text = read_dataset<char>(h, "/metadata/json", H5T_NATIVE_UCHAR);
      if (Json::parse(text.begin(), text.end()) != meta)
        throw std::runtime_error("shard time/metadata inconsistency");
      auto id = read_dataset<uint64_t>(h, "/blocks/id", H5T_NATIVE_UINT64);
      size_t nb = id.size();
      auto shape =
          read_dataset<int32_t>(h, "/blocks/shape", H5T_NATIVE_INT32, {nb, 3});
      auto starts = read_dataset<int64_t>(h, "/blocks/global_cell_start",
                                          H5T_NATIVE_INT64, {nb, 3}),
           logical = read_dataset<int64_t>(h, "/blocks/logical",
                                           H5T_NATIVE_INT64, {nb, 3});
      auto levels =
          read_dataset<int32_t>(h, "/blocks/level", H5T_NATIVE_INT32, {nb});
      auto u = read_dataset<double>(h, "/fields/U", H5T_NATIVE_DOUBLE,
                                    {nb, 5, 1, hsize_t(oldby), hsize_t(oldbx)});
      auto gs = read_dataset<int64_t>(h, "/metadata/global_shape",
                                      H5T_NATIVE_INT64, {3});
      if (gs != std::vector<int64_t>{nx, ny, 1})
        throw std::runtime_error("global shape mismatch");
      for (size_t b = 0; b < nb; ++b) {
        if (!ids.insert(id[b]).second || levels[b] != 0 ||
            shape[3 * b] != oldbx || shape[3 * b + 1] != oldby ||
            shape[3 * b + 2] != 1 || starts[3 * b + 2] != 0 ||
            logical[3 * b + 2] != 0 ||
            starts[3 * b] != logical[3 * b] * oldbx ||
            starts[3 * b + 1] != logical[3 * b + 1] * oldby ||
            id[b] !=
                uint64_t(logical[3 * b] + (nx / oldbx) * logical[3 * b + 1]))
          throw std::runtime_error("invalid source topology metadata");
        for (int j = 0; j < oldby; ++j)
          for (int i = 0; i < oldbx; ++i) {
            int64_t gi = starts[3 * b] + i, gj = starts[3 * b + 1] + j;
            if (gi < 0 || gi >= nx || gj < 0 || gj >= ny)
              throw std::runtime_error("checkpoint cell outside grid");
            size_t g = gj * nx + gi;
            if (covered[g]++)
              throw std::runtime_error("duplicate checkpoint cell");
            for (int v = 0; v < NV; ++v)
              global[v * size_t(nx) * ny + g] =
                  u[((b * NV + v) * oldby + j) * oldbx + i];
          }
        ++blocks;
      }
      H5Fclose(h);
    } catch (...) {
      H5Fclose(h);
      throw;
    }
  }
  if (blocks != manifest.at("global_block_count").get<int>() ||
      std::find(covered.begin(), covered.end(), 0) != covered.end())
    throw std::runtime_error("incomplete checkpoint coverage");
  for (auto &p : m.packs) {
    int n = p.blocks.size(), bx = m.c.bx, by = m.c.by;
    Cell packed("restart_packed", n, NV, 1, by, bx);
    auto host = Kokkos::create_mirror_view(packed);
    for (int b = 0; b < n; ++b)
      for (int v = 0; v < NV; ++v)
        for (int j = 0; j < by; ++j)
          for (int i = 0; i < bx; ++i) {
            int gi = p.blocks[b].ix * bx + i, gj = p.blocks[b].iy * by + j;
            host(b, v, 0, j, i) = global[v * size_t(nx) * ny + gj * nx + gi];
          }
    Kokkos::deep_copy(packed, host);
    Accessor dest{p.un};
    Kokkos::parallel_for(
        "restart_integer_scatter", n * bx * by, KOKKOS_LAMBDA(int z) {
          int i = z % bx, j = (z / bx) % by, b = z / (bx * by);
          for (int v = 0; v < NV; ++v)
            dest(b, v, j, i) = packed(b, v, 0, j, i);
        });
    // The transient packed View must outlive its asynchronous scatter.
    Kokkos::fence("restart scatter before transient release");
  }
  Kokkos::fence("restored interiors ready");
  auto restored_host = snapshot(m);
  size_t cursor = 0;
  long long bit_mismatches = 0, checked = 0;
  for (auto &pk : m.packs)
    for (auto &block : pk.blocks) {
      for (int v = 0; v < 5; ++v)
        for (int j = 0; j < m.c.by; ++j)
          for (int i = 0; i < m.c.bx; ++i) {
            int gi = block.ix * m.c.bx + i, gj = block.iy * m.c.by + j;
            double expected = global[v * size_t(nx) * ny + gj * nx + gi];
            double actual = restored_host[cursor++];
            bit_mismatches +=
                std::memcmp(&expected, &actual, sizeof(double)) != 0;
            ++checked;
          }
    }
  MPI_Allreduce(MPI_IN_PLACE, &bit_mismatches, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  if (bit_mismatches)
    throw std::runtime_error("restart integer mapping is not bitwise lossless");
  if (m.rank == 0) {
    std::ofstream verification(output.dir + "/restart_verification.json");
    verification << Json{{"status", "pass"},
                         {"checked_values", checked},
                         {"bitwise_mismatches", bit_mismatches},
                         {"source_manifest_sha256", hash_file(path)},
                         {"source_global_state_sha256",
                          hash_text(std::string(
                              reinterpret_cast<const char *>(global.data()),
                              global.size() * sizeof(double)))},
                         {"source_block_shape", old.at("block_shape")},
                         {"new_block_shape",
                          config_json(m.c).at("block_shape")},
                         {"next_output_index", r.next},
                         {"time", r.time}}
                        .dump(2)
                 << "\n";
  }
  output.origin_input = meta.at("origin_input_sha256");
  output.origin_config = meta.at("origin_config");
  output.restart_input = hash_file(m.c.input);
  output.parent_manifest = hash_file(path);
  output.restart_id = output.run_id;
  output.source_chain = meta.at("source_chain");
  output.source_chain.push_back(
      {{"manifest_sha256", output.parent_manifest},
       {"source_topology_sha256", meta.at("topology_sha256")},
       {"new_topology_sha256",
        hash_text(std::to_string(nx) + "," + std::to_string(ny) + "," +
                  std::to_string(m.c.bx) + "," + std::to_string(m.c.by))},
       {"cell_mapping",
        "global_cell_start + integer i,j,k; no interpolation"}});
  m.epoch = meta.at("topology_epoch").get<uint64_t>() + 1;
  for (auto &p : m.packs)
    p.epoch = m.epoch;
  return r;
}
} // namespace map
