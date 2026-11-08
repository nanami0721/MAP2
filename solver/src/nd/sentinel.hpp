#pragma once
#include "nd/io.hpp"
namespace map::nd {
inline double sentinel_value(int field, int var, const int *x,
                             int source_block) {
  return source_block * 1e8 + field * 1e12 + var * 1e9 + x[2] * 1e6 +
         x[1] * 1e3 + x[0];
}
inline void sentinel(Mesh &m, const std::string &dir, bool wrong_key) {
  auto g = m.g;
  for (auto &p : m.packs)
    for (int f = 0; f < 1 + (g.magnetic ? D : 0); ++f) {
      auto a = field(p.d, f, 0);
      auto h = Kokkos::create_mirror_view(a);
      int n[3] = {g.n[0], g.n[1], g.n[2]};
      if (f)
        ++n[f - 1];
      int nv = f ? 1 : (g.magnetic ? NU : NE);
      for (int b = 0; b < p.d.count; ++b)
        for (int v = 0; v < nv; ++v)
          for (int t = 0; t < n[0] * n[1] * n[2]; ++t) {
            int x[3], global[3];
            coord(t, n, x);
            for (int d = 0; d < 3; ++d)
              global[d] = p.blocks[b].start[d] + x[d];
            h(b, v, x[2] + ghost(2), x[1] + ghost(1), x[0] + G) =
                sentinel_value(f, v, global, p.blocks[b].id);
          }
      Kokkos::deep_copy(a, h);
    }
  Exchange halo(m, true, wrong_key);
  halo.fill(0);
  long long checked = 0, bad = 0;
  for (auto &p : m.packs)
    for (int f = 0; f < 1 + (g.magnetic ? D : 0); ++f) {
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                   field(p.d, f, 0));
      int n[3] = {ext(0, g.n[0], G), ext(1, g.n[1], G), ext(2, g.n[2], G)};
      if (f)
        ++n[f - 1];
      int nv = f ? 1 : (g.magnetic ? NU : NE);
      for (int b = 0; b < p.d.count; ++b)
        for (int v = 0; v < nv; ++v)
          for (int t = 0; t < n[0] * n[1] * n[2]; ++t) {
            int x[3], global[3], reflection[3] = {0, 0, 0};
            coord(t, n, x);
            for (int d = 0; d < 3; ++d) {
              global[d] = p.blocks[b].start[d] + x[d] - ghost(d);
              if (d >= D)
                continue;
              int total = g.global[d], face = f == d + 1;
              if (g.bc[d] == 0)
                global[d] = (global[d] % total + total) % total;
              else if (g.bc[d] == 1)
                global[d] = std::max(0, std::min(total - 1 + face, global[d]));
              else
                while (global[d] < 0 || global[d] >= total) {
                  global[d] = global[d] < 0 ? -global[d] - 1
                                            : 2 * total - global[d] - 1;
                  reflection[d] ^= 1;
                }
            }
            int canonical[3];
            for (int d = 0; d < 3; ++d)
              canonical[d] = std::min(global[d] / g.n[d], g.nb[d] - 1);
            int owner_id = canonical[0] +
                           g.nb[0] * (canonical[1] + g.nb[1] * canonical[2]);
            double expected = sentinel_value(f, v, global, owner_id);
            for (int d = 0; d < D; ++d)
              if (f == 0 && v == d + 1 && reflection[d])
                expected = -expected;
            double actual = h(b, v, x[2], x[1], x[0]);
            bad += actual != expected;
            ++checked;
          }
    }
  // Face flux and edge synchronization uses the same independent geometric
  // oracle.
  for (auto &p : m.packs)
    for (int f = 10; f < 23; ++f) {
      if ((f < 20 && f >= 10 + D) ||
          (f >= 20 && (!g.magnetic || !edge_active(f - 20))))
        continue;
      auto a = field(p.d, f, 0);
      auto h = Kokkos::create_mirror_view(a);
      int n[3] = {g.n[0], g.n[1], g.n[2]};
      for (int d = 0; d < D; ++d)
        n[d] += (f < 20 ? d == f - 10 : d != f - 20);
      int nv = f < 20 ? (g.magnetic ? NU : NE) : 1;
      for (int b = 0; b < p.d.count; ++b)
        for (int v = 0; v < nv; ++v)
          for (int t = 0; t < n[0] * n[1] * n[2]; ++t) {
            int x[3], global[3];
            coord(t, n, x);
            for (int d = 0; d < 3; ++d)
              global[d] = p.blocks[b].start[d] + x[d];
            h(b, v, x[2], x[1], x[0]) =
                sentinel_value(f, v, global, p.blocks[b].id);
          }
      Kokkos::deep_copy(a, h);
    }
  Exchange shared(m, false);
  shared.fill(0);
  for (auto &p : m.packs)
    for (int f = 10; f < 23; ++f) {
      if ((f < 20 && f >= 10 + D) ||
          (f >= 20 && (!g.magnetic || !edge_active(f - 20))))
        continue;
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                   field(p.d, f, 0));
      int n[3] = {g.n[0], g.n[1], g.n[2]};
      for (int d = 0; d < D; ++d)
        n[d] += (f < 20 ? d == f - 10 : d != f - 20);
      int nv = f < 20 ? (g.magnetic ? NU : NE) : 1;
      for (int b = 0; b < p.d.count; ++b)
        for (int v = 0; v < nv; ++v)
          for (int t = 0; t < n[0] * n[1] * n[2]; ++t) {
            int x[3], global[3];
            coord(t, n, x);
            for (int d = 0; d < 3; ++d) {
              global[d] = p.blocks[b].start[d] + x[d];
              if (d < D && g.bc[d] == 0)
                global[d] %= g.global[d];
            }
            int canonical[3];
            for (int d = 0; d < 3; ++d)
              canonical[d] = std::min(global[d] / g.n[d], g.nb[d] - 1);
            int owner_id = canonical[0] +
                           g.nb[0] * (canonical[1] + g.nb[1] * canonical[2]);
            bad += h(b, v, x[2], x[1], x[0]) !=
                   sentinel_value(f, v, global, owner_id);
            ++checked;
          }
    }
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  if (bad)
    throw std::runtime_error("halo/shared sentinel failed: " +
                             std::to_string(bad));
  if (m.rank == 0) {
    fs::create_directories(dir);
    write_json(fs::path(dir) / "boundary_sentinel.json",
               {{"ndim", D},
                {"ncomp", V},
                {"ranks", m.size},
                {"packs", m.c.packs},
                {"checked_values", checked},
                {"mismatches", bad},
                {"full_edges_corners", true},
                {"conflicting_internal_replicas", true},
                {"owner_rule", "normalized coordinate; upper/right containing "
                               "block, domain upper face uses last block"},
                {"source_sha256", MAP_SOURCE_HASH}});
    std::cout << "BOUNDARY SENTINEL PASS checked=" << checked << "\n";
  }
}
} // namespace map::nd
