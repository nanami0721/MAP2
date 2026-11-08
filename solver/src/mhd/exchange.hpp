#pragma once
#include "mhd/state.hpp"
#include <climits>
namespace map::mhd {
using Map = Kokkos::View<int **>;
struct Shape {
  int x, y, nv, g, stx, sty;
};
inline Shape shape(int field, const Config &c, bool ghosts) {
  int stx = field == 1 || field == 3 || field == 5,
      sty = field == 2 || field == 4 || field == 5;
  return {c.bx + stx,
          c.by + sty,
          field == 0 || field == 3 || field == 4 ? NU : 1,
          ghosts ? NG : 0,
          stx,
          sty};
}
struct Source {
  Block b;
  int i, j;
};
inline Source source(MMesh &m, int gx, int gy, int stx, int sty) {
  auto coordinate = [](int x, int n, bool periodic, int st) {
    if (periodic) {
      x %= n;
      if (x < 0)
        x += n;
      return x;
    }
    return std::max(0, std::min(n - 1 + st, x));
  };
  gx = coordinate(gx, m.c.nx, m.c.bcx == "periodic", stx);
  gy = coordinate(gy, m.c.ny, m.c.bcy == "periodic", sty);
  auto candidates = [](int x, int n, int bs, bool periodic, int st) {
    std::vector<int> r;
    int k = x / bs;
    if (k < n / bs)
      r.push_back(k);
    if (st && x % bs == 0) {
      int l = k - 1;
      if (l < 0 && periodic)
        l = n / bs - 1;
      if (l >= 0)
        r.push_back(l);
    }
    return r;
  };
  auto xs = candidates(gx, m.c.nx, m.c.bx, m.c.bcx == "periodic", stx);
  auto ys = candidates(gy, m.c.ny, m.c.by, m.c.bcy == "periodic", sty);
  int id = INT_MAX;
  for (int y : ys)
    for (int x : xs)
      id = std::min(id, x + m.nbx * y);
  if (id == INT_MAX)
    throw std::runtime_error("MHD source outside valid domain");
  Block b = m.topology.all[id];
  int i = gx - b.ix * m.c.bx, j = gy - b.iy * m.c.by;
  if (i < 0)
    i += m.c.nx;
  if (j < 0)
    j += m.c.ny;
  return {b, i, j};
}
struct Exchange {
  MMesh &m;
  MPI_Comm comm;
  std::array<std::vector<Map>, 6> sendmaps, recvmaps;
  Kokkos::View<double *> send, recv;
  Kokkos::View<double *, Kokkos::HostSpace> hs, hr;
  std::vector<int> sc, rc, sd, rd;
  uint64_t d2h = 0, h2d = 0, messages = 0;
  double pack_seconds = 0, copy_out_seconds = 0, mpi_seconds = 0,
         copy_in_seconds = 0, unpack_seconds = 0;
  // halo=true: complete cell and face ghost rectangles plus duplicate primary
  // faces. halo=false: only duplicate flux faces and EMF edges; never gather a
  // field.
  explicit Exchange(MMesh &mesh, bool halo, bool wrong_key = false)
      : m(mesh), sc(m.size), rc(m.size), sd(m.size), rd(m.size) {
    MPI_Comm_dup(MPI_COMM_WORLD, &comm);
    using Entry = std::array<int, 6>; // pack,field,slot,j,i,var
    std::vector<std::vector<Entry>> out(m.size), in(m.size);
    std::vector<std::vector<uint64_t>> outkeys(m.size), inkeys(m.size);
    int f0 = halo ? 0 : 3, f1 = halo ? 3 : 6;
    for (auto &d : m.topology.all)
      for (int f = f0; f < f1; ++f) {
        Shape t = shape(f, m.c, halo);
        for (int j = -t.g; j < t.y + t.g; ++j)
          for (int i = -t.g; i < t.x + t.g; ++i) {
            if (f == 0 && i >= 0 && i < t.x && j >= 0 && j < t.y)
              continue;
            Source s =
                source(m, d.ix * m.c.bx + i, d.iy * m.c.by + j, t.stx, t.sty);
            if (s.b.id == d.id && s.i == i && s.j == j)
              continue;
            for (int v = 0; v < t.nv; ++v) {
              std::array<uint64_t, 11> key = {s.b.id,
                                              d.id,
                                              uint64_t(f),
                                              uint64_t(t.stx),
                                              uint64_t(t.sty),
                                              uint64_t(int64_t(s.i)),
                                              uint64_t(int64_t(s.j)),
                                              uint64_t(int64_t(i)),
                                              uint64_t(int64_t(j)),
                                              uint64_t(v),
                                              m.topology.epoch};
              if (s.b.owner == m.rank) {
                out[d.owner].push_back({s.b.pack, f, s.b.slot, s.j, s.i, v});
                outkeys[d.owner].insert(outkeys[d.owner].end(), key.begin(),
                                        key.end());
              }
              if (d.owner == m.rank) {
                in[s.b.owner].push_back({d.pack, f, d.slot, j, i, v});
                inkeys[s.b.owner].insert(inkeys[s.b.owner].end(), key.begin(),
                                         key.end());
              }
            }
          }
      }
    size_t ns = 0, nr = 0;
    for (int r = 0; r < m.size; ++r) {
      if (out[r].size() > INT_MAX || in[r].size() > INT_MAX ||
          ns + out[r].size() > INT_MAX || nr + in[r].size() > INT_MAX)
        throw std::runtime_error("MHD MPI count overflow");
      sd[r] = ns;
      rd[r] = nr;
      sc[r] = out[r].size();
      rc[r] = in[r].size();
      ns += sc[r];
      nr += rc[r];
    }
    std::vector<int> actual(m.size);
    MPI_Alltoall(sc.data(), 1, MPI_INT, actual.data(), 1, MPI_INT, comm);
    int mismatch = actual != rc;
    if (wrong_key && m.rank == 0)
      for (auto &k : inkeys)
        if (!k.empty()) {
          k[2] ^= 1;
          break;
        }
    for (int r = 0; r < m.size; ++r) {
      if (outkeys[r].size() > INT_MAX || inkeys[r].size() > INT_MAX)
        throw std::runtime_error("MHD descriptor MPI count overflow");
      int n = outkeys[r].size(), rn = 0;
      MPI_Sendrecv(&n, 1, MPI_INT, r, 11, &rn, 1, MPI_INT, r, 11, comm,
                   MPI_STATUS_IGNORE);
      std::vector<uint64_t> keys(rn);
      MPI_Sendrecv(outkeys[r].data(), n, MPI_UINT64_T, r, 12, keys.data(), rn,
                   MPI_UINT64_T, r, 12, comm, MPI_STATUS_IGNORE);
      if (keys != inkeys[r])
        mismatch = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &mismatch, 1, MPI_INT, MPI_MAX, comm);
    if (mismatch)
      throw std::runtime_error(
          "MHD ordered directed boundary descriptor mismatch");
    send = decltype(send)("MHD_boundary_device_send", ns);
    recv = decltype(recv)("MHD_boundary_device_recv", nr);
    hs = decltype(hs)("MHD_boundary_host_send", ns);
    hr = decltype(hr)("MHD_boundary_host_recv", nr);
    using Ind = std::array<int, 5>;
    std::array<std::vector<std::vector<Ind>>, 6> sm, rm;
    for (int f = 0; f < 6; ++f) {
      sm[f].resize(m.packs.size());
      rm[f].resize(m.packs.size());
    }
    for (int r = 0; r < m.size; ++r) {
      for (size_t n = 0; n < out[r].size(); ++n) {
        auto a = out[r][n];
        sm[a[1]][a[0]].push_back({a[2], a[5], a[3], a[4], int(sd[r] + n)});
      }
      for (size_t n = 0; n < in[r].size(); ++n) {
        auto a = in[r][n];
        rm[a[1]][a[0]].push_back({a[2], a[5], a[3], a[4], int(rd[r] + n)});
      }
    }
    auto create = [](const std::vector<Ind> &a) {
      Map v("MHD_boundary_index_map", a.size(), 5);
      auto h = Kokkos::create_mirror_view(v);
      for (size_t n = 0; n < a.size(); ++n)
        for (int k = 0; k < 5; ++k)
          h(n, k) = a[n][k];
      Kokkos::deep_copy(v, h);
      return v;
    };
    for (int f = 0; f < 6; ++f)
      for (size_t p = 0; p < m.packs.size(); ++p) {
        sendmaps[f].push_back(create(sm[f][p]));
        recvmaps[f].push_back(create(rm[f][p]));
      }
  }
  ~Exchange() { MPI_Comm_free(&comm); }
  Exchange(const Exchange &) = delete;
  void fill(int state) {
    int lo = state, hi = state;
    MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPI_INT, MPI_MAX, comm);
    if (lo != hi || state < 0 || state > 2 || m.topology.epoch != 1)
      throw std::runtime_error("MHD static exchange state/epoch mismatch");
    double t = MPI_Wtime();
    auto sb = send, rb = recv;
    for (int f = 0; f < 6; ++f)
      for (size_t p = 0; p < m.packs.size(); ++p) {
        auto map = sendmaps[f][p];
        A a{m.packs[p].field(f, state), f < 3 ? NG : 0};
        Kokkos::parallel_for(
            "MHD_boundary_pack", map.extent(0), KOKKOS_LAMBDA(int n) {
              sb(map(n, 4)) = a(map(n, 0), map(n, 1), map(n, 2), map(n, 3));
            });
      }
    Kokkos::fence("MHD boundary pack complete");
    pack_seconds += MPI_Wtime() - t;
    t = MPI_Wtime();
    // Self boundaries never visit HostSpace, including periodic self-neighbors.
    Kokkos::deep_copy(
        Kokkos::subview(recv, std::make_pair(size_t(rd[m.rank]),
                                             size_t(rd[m.rank] + rc[m.rank]))),
        Kokkos::subview(send, std::make_pair(size_t(sd[m.rank]),
                                             size_t(sd[m.rank] + sc[m.rank]))));
    for (int r = 0; r < m.size; ++r)
      if (r != m.rank && sc[r])
        Kokkos::deep_copy(
            Kokkos::subview(
                hs, std::make_pair(size_t(sd[r]), size_t(sd[r] + sc[r]))),
            Kokkos::subview(
                send, std::make_pair(size_t(sd[r]), size_t(sd[r] + sc[r]))));
    copy_out_seconds += MPI_Wtime() - t;
    t = MPI_Wtime();
    auto remote_sc = sc, remote_rc = rc;
    remote_sc[m.rank] = remote_rc[m.rank] = 0;
    MPI_Alltoallv(hs.data(), remote_sc.data(), sd.data(), MPI_DOUBLE, hr.data(),
                  remote_rc.data(), rd.data(), MPI_DOUBLE, comm);
    mpi_seconds += MPI_Wtime() - t;
    t = MPI_Wtime();
    for (int r = 0; r < m.size; ++r)
      if (r != m.rank && rc[r])
        Kokkos::deep_copy(
            Kokkos::subview(
                recv, std::make_pair(size_t(rd[r]), size_t(rd[r] + rc[r]))),
            Kokkos::subview(
                hr, std::make_pair(size_t(rd[r]), size_t(rd[r] + rc[r]))));
    copy_in_seconds += MPI_Wtime() - t;
    t = MPI_Wtime();
    for (int f = 0; f < 6; ++f)
      for (size_t p = 0; p < m.packs.size(); ++p) {
        auto map = recvmaps[f][p];
        A a{m.packs[p].field(f, state), f < 3 ? NG : 0};
        Kokkos::parallel_for(
            "MHD_boundary_unpack", map.extent(0), KOKKOS_LAMBDA(int n) {
              a(map(n, 0), map(n, 1), map(n, 2), map(n, 3)) = rb(map(n, 4));
            });
      }
    Kokkos::fence("MHD boundary unpack complete");
    unpack_seconds += MPI_Wtime() - t;
    for (int r = 0; r < m.size; ++r)
      if (r != m.rank) {
        d2h += sc[r] * sizeof(double);
        h2d += rc[r] * sizeof(double);
        if (sc[r])
          ++messages;
      }
  }
  uint64_t device_map_bytes() const {
    uint64_t n = 0;
    for (int f = 0; f < 6; ++f)
      for (auto a : sendmaps[f])
        n += a.size() * sizeof(int);
    for (int f = 0; f < 6; ++f)
      for (auto a : recvmaps[f])
        n += a.size() * sizeof(int);
    return n;
  }
};
} // namespace map::mhd
