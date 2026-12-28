#pragma once
#include "io/sha256.hpp"
#include "nd/state.hpp"
namespace map::nd {
struct Point {
  int pack, block, field, var, x[3];
  double sign = 1;
};
KOKKOS_INLINE_FUNCTION const Handle &field(const DevicePack &p, int f, int s) {
  if (f == 0)
    return p.u[s];
  if (f < 10)
    return p.b[s][f - 1];
  if (f < 20)
    return p.f[f - 10];
  return p.e[f - 20];
}
KOKKOS_INLINE_FUNCTION double &value(const Kokkos::View<DevicePack *> &p,
                                     Point a, int s) {
  const auto &f = field(p(a.pack), a.field, s);
  return a.field < 10 ? at(f, a.block, a.var, a.x)
                      : raw(f, a.block, a.var, a.x);
}
struct Copy {
  Point src, dst;
};
struct Exchange {
  Mesh &m;
  Kokkos::View<Copy *> local;
  Kokkos::View<Point *> smap, rmap;
  Kokkos::View<double *> send, recv;
  Kokkos::View<double *, Kokkos::HostSpace> hs, hr;
  std::vector<int> sc, rc, sd, rd;
  long long d2h = 0, h2d = 0;
  double seconds = 0;
  long long epoch = 0;
  Kokkos::View<double *> local_values;
  Exchange(Mesh &mesh, bool halo, bool wrong_key = false)
      : m(mesh), sc(m.size), rc(m.size), sd(m.size), rd(m.size) {
    std::vector<Copy> loc;
    std::vector<std::vector<Point>> ss(m.size), rr(m.size);
    std::vector<std::string> sk(m.size), rk(m.size);
    Grid g = m.g;
    std::vector<int> fields;
    if (halo) {
      fields.push_back(0);
      if (g.magnetic)
        for (int d = 0; d < D; ++d)
          fields.push_back(1 + d);
    } else {
      for (int d = 0; d < D; ++d)
        fields.push_back(10 + d);
      if (g.magnetic)
        for (int e = 0; e < 3; ++e)
          if (edge_active(e))
            fields.push_back(20 + e);
    }
    for (const auto &dst : m.all)
      for (int f : fields) {
        int face[3] = {0, 0, 0};
        if (f >= 1 && f < 10)
          face[f - 1] = 1;
        if (f >= 10 && f < 20)
          face[f - 10] = 1;
        if (f >= 20)
          for (int a = 0; a < D; ++a)
            face[a] = (a != f - 20);
        int dims[3], lo[3];
        for (int a = 0; a < 3; ++a) {
          lo[a] = halo ? -ghost(a) : 0;
          dims[a] = g.n[a] + face[a] + (halo ? 2 * ghost(a) : 0);
        }
        int nv = f == 0 || f >= 10 && f < 20 ? (g.magnetic ? NU : NE) : 1;
        for (int t = 0; t < dims[0] * dims[1] * dims[2]; ++t) {
          int x[3];
          coord(t, dims, x);
          bool interior = true;
          int glob[3], source_axis[3], sx[3];
          int refl[3] = {0, 0, 0};
          bool vertical_reflected = false, horizontal_field_wall = false;
          for (int a = 0; a < 3; ++a) {
            x[a] += lo[a];
            interior &= x[a] >= 0 && x[a] < g.n[a] + face[a];
            glob[a] = dst.start[a] + x[a];
            if (a >= D) {
              source_axis[a] = 0;
              sx[a] = 0;
              continue;
            }
            int n = g.global[a];
            const bool deep_axis = g.deep && a == Grid::vertical;
            const bool vertical_halo = halo && a == Grid::vertical &&
                (g.deep || (g.gravity != 0 && g.magnetic));
            if (vertical_halo && (glob[a] < 0 || glob[a] >= n + face[a])) {
              const bool lower = glob[a] < 0;
              const int stagger = face[a] ? 0 : 1;
              glob[a] = lower ? -glob[a] - stagger : 2 * n - glob[a] - stagger;
              vertical_reflected = true;
              horizontal_field_wall = deep_axis && lower;
              if (lower ? g.lower_closed : g.upper_closed)
                refl[a] = 1;
            } else if (deep_axis) {
              // The physical wall face and its edges keep their own owners.
            } else if (g.bc[a] == 0)
              glob[a] = (glob[a] % n + n) % n;
            else if (g.bc[a] == 1)
              glob[a] = std::max(0, std::min(n - 1 + face[a], glob[a]));
            else {
              while (glob[a] < 0 || glob[a] >= n) {
                if (glob[a] < 0)
                  glob[a] = -glob[a] - 1;
                else
                  glob[a] = 2 * n - glob[a] - 1;
                refl[a] ^= 1;
              }
            }
            source_axis[a] = std::min(glob[a] / g.n[a], g.nb[a] - 1);
            sx[a] = glob[a] - source_axis[a] * g.n[a];
          }
          int source_id = source_axis[0] +
                          g.nb[0] * (source_axis[1] + g.nb[1] * source_axis[2]);
          auto src = m.all[source_id];
          bool same = source_id == dst.id;
          for (int a = 0; a < 3; ++a)
            same &= sx[a] == x[a];
          if (same)
            continue;
          // Interior cells never move; duplicated faces/edges are synchronized
          // even in halo mode.
          if (interior && f == 0)
            continue;
          if (src.owner != m.rank && dst.owner != m.rank)
            continue;
          for (int v = 0; v < nv; ++v) {
            Point a{src.pack, src.slot, f, v, {sx[0], sx[1], sx[2]}, 1},
                b{dst.pack, dst.slot, f, v, {x[0], x[1], x[2]}, 1};
            for (int d = 0; d < D; ++d)
              if (refl[d] && v == 1 + d && f == 0)
                b.sign = -b.sign;
            if (vertical_reflected) {
              const bool normal_b = f == 1 + Grid::vertical;
              const bool tangential_b = (f > 0 && f < 10 && !normal_b) ||
                                        (f == 0 && v >= CB);
              if (horizontal_field_wall ? normal_b : tangential_b)
                b.sign = -b.sign;
            }
            if (src.owner == m.rank && dst.owner == m.rank)
              loc.push_back({a, b});
            else {
              std::string key = std::to_string(src.id) + ":" +
                                std::to_string(dst.id) + ":" +
                                std::to_string(f) + ":" + std::to_string(v);
              for (int axis = 0; axis < 3; ++axis)
                key += ":" + std::to_string(sx[axis]) + ":" +
                       std::to_string(x[axis]);
              key += ";";
              if (src.owner == m.rank) {
                ss[dst.owner].push_back(a);
                sk[dst.owner] += key;
              }
              if (dst.owner == m.rank) {
                rr[src.owner].push_back(b);
                rk[src.owner] += key;
              }
            }
          }
        }
      }
    std::vector<Point> sa, ra;
    for (int r = 0; r < m.size; ++r) {
      sc[r] = ss[r].size();
      rc[r] = rr[r].size();
      sd[r] = sa.size();
      rd[r] = ra.size();
      sa.insert(sa.end(), ss[r].begin(), ss[r].end());
      ra.insert(ra.end(), rr[r].begin(), rr[r].end());
    }
    auto upload = [](auto &dst, const auto &vec, const char *name) {
      dst = std::decay_t<decltype(dst)>(std::string(name), vec.size());
      auto h = Kokkos::create_mirror_view(dst);
      for (size_t n = 0; n < vec.size(); ++n)
        h(n) = vec[n];
      Kokkos::deep_copy(dst, h);
    };
    upload(local, loc, "local_boundary_map");
    upload(smap, sa, "send_boundary_map");
    upload(rmap, ra, "recv_boundary_map");
    send = Kokkos::View<double *>("boundary_send", sa.size());
    recv = Kokkos::View<double *>("boundary_recv", ra.size());
    hs = decltype(hs)("host_send", sa.size());
    hr = decltype(hr)("host_recv", ra.size());
    std::vector<int> expected(m.size);
    MPI_Alltoall(sc.data(), 1, MPI_INT, expected.data(), 1, MPI_INT,
                 MPI_COMM_WORLD);
    if (wrong_key && m.rank == 0)
      sk[0] += "deliberate-wrong-key";
    int mismatch = expected != rc;
    std::string sent, received(m.size * 64, '0');
    for (auto key : sk)
      sent += hash_text(key);
    MPI_Alltoall(sent.data(), 64, MPI_CHAR, received.data(), 64, MPI_CHAR,
                 MPI_COMM_WORLD);
    for (int peer = 0; peer < m.size; ++peer)
      mismatch |= received.substr(peer * 64, 64) != hash_text(rk[peer]);
    MPI_Allreduce(MPI_IN_PLACE, &mismatch, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (mismatch)
      throw std::runtime_error("ordered boundary descriptor/count mismatch");
    local_values = Kokkos::View<double *>("local_copy_snapshot", loc.size());
  }
  void fill(int s) {
    double start = MPI_Wtime();
    long long stamp = epoch++ * 3 + s, low = stamp, high = stamp;
    MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_LONG_LONG, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_LONG_LONG, MPI_MAX,
                  MPI_COMM_WORLD);
    if (low != high)
      throw std::runtime_error("boundary exchange epoch/state mismatch");
    auto p = m.device;
    auto lc = local;
    auto lv = local_values;
    Kokkos::parallel_for(
        "pack_local_boundary_snapshot", lc.extent(0),
        KOKKOS_LAMBDA(int n) { lv(n) = value(p, lc(n).src, s); });
    Kokkos::parallel_for(
        "unpack_local_boundary_snapshot", lc.extent(0), KOKKOS_LAMBDA(int n) {
          auto c = lc(n);
          value(p, c.dst, s) = c.dst.sign * lv(n);
        });
    auto sm = smap;
    auto buf = send;
    Kokkos::parallel_for(
        "pack_remote_boundary", sm.extent(0),
        KOKKOS_LAMBDA(int n) { buf(n) = value(p, sm(n), s); });
    Kokkos::deep_copy(hs, send);
    d2h += send.size() * 8;
    MPI_Alltoallv(hs.data(), sc.data(), sd.data(), MPI_DOUBLE, hr.data(),
                  rc.data(), rd.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    Kokkos::deep_copy(recv, hr);
    h2d += recv.size() * 8;
    auto rm = rmap;
    auto rb = recv;
    Kokkos::parallel_for(
        "unpack_remote_boundary", rm.extent(0), KOKKOS_LAMBDA(int n) {
          auto a = rm(n);
          value(p, a, s) = a.sign * rb(n);
        });
    Kokkos::fence();
    seconds += MPI_Wtime() - start;
  }
};
} // namespace map::nd
