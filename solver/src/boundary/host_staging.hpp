#pragma once
#include "mesh/topology.hpp"
#include <array>
#include <climits>
#include <tuple>
namespace map {
struct Face {
  uint64_t src, dst;
  int axis, side, field = 0, segment = 0;
  size_t count = 0, offset = 0;
  bool operator<(const Face &b) const {
    return std::tie(src, dst, axis, side, field, segment) <
           std::tie(b.src, b.dst, b.axis, b.side, b.field, b.segment);
  }
};
using IndexMap = Kokkos::View<int **>;
inline IndexMap device_indices(const std::vector<std::array<int, 5>> &v,
                               const std::string &name) {
  IndexMap d(name, v.size(), 5);
  auto h = Kokkos::create_mirror_view(d);
  for (size_t q = 0; q < v.size(); ++q)
    for (int a = 0; a < 5; ++a)
      h(q, a) = v[q][a];
  Kokkos::deep_copy(d, h);
  return d;
}
struct Boundary {
  Mesh &m;
  MPI_Comm comm;
  std::vector<std::vector<Face>> out, in;
  std::vector<size_t> send_start, recv_start, send_count, recv_count;
  std::vector<IndexMap> packmap, unpackmap, physical;
  Kokkos::View<double *> send, recv;
  Kokkos::View<double *, Kokkos::HostSpace> hs, hr;
  uint64_t epoch;
  uint64_t d2h_bytes = 0, h2d_bytes = 0, messages = 0;
  double pack_seconds = 0, send_copy_seconds = 0, receive_copy_seconds = 0,
         mpi_seconds = 0, unpack_seconds = 0;
  explicit Boundary(Mesh &mesh, bool wrong_key = false)
      : m(mesh), out(m.size), in(m.size), send_start(m.size),
        recv_start(m.size), send_count(m.size), recv_count(m.size),
        epoch(m.epoch) {
    MPI_Comm_dup(MPI_COMM_WORLD, &comm);
    for (auto &s : m.all)
      for (int a = 0; a < 2; ++a)
        for (int side = 0; side < 2; ++side) {
          int nb = m.neighbor(s, a, side);
          if (nb < 0)
            continue;
          const auto &d = m.all[nb];
          Face f{s.id,
                 d.id,
                 a,
                 side,
                 0,
                 0,
                 size_t(NG * NV * (a == 0 ? m.c.by : m.c.bx)),
                 0};
          if (s.owner == m.rank)
            out[d.owner].push_back(f);
          if (d.owner == m.rank)
            in[s.owner].push_back(f);
        }
    size_t ns = 0, nr = 0;
    for (int r = 0; r < m.size; ++r) {
      std::sort(out[r].begin(), out[r].end());
      std::sort(in[r].begin(), in[r].end());
      send_start[r] = ns;
      recv_start[r] = nr;
      for (auto &f : out[r]) {
        f.offset = ns;
        ns += f.count;
      }
      for (auto &f : in[r]) {
        f.offset = nr;
        nr += f.count;
      }
      send_count[r] = ns - send_start[r];
      recv_count[r] = nr - recv_start[r];
      if (send_count[r] > INT_MAX || recv_count[r] > INT_MAX || ns > INT_MAX ||
          nr > INT_MAX)
        throw std::runtime_error("MPI boundary count overflow");
    }
    int bad = 0;
    for (int peer = 0; peer < m.size; ++peer) {
      auto metadata = [](const std::vector<Face> &fs, size_t start) {
        std::vector<uint64_t> v;
        for (auto &f : fs) {
          for (uint64_t x :
               {f.src, f.dst, uint64_t(f.axis), uint64_t(f.side),
                uint64_t(f.field), uint64_t(f.segment), uint64_t(f.count),
                uint64_t(f.offset - start), uint64_t(1 - f.side)})
            v.push_back(x);
        }
        return v;
      };
      auto so = metadata(out[peer], send_start[peer]),
           ri = metadata(in[peer], recv_start[peer]);
      if (wrong_key && m.rank == 0 && !ri.empty())
        ri[3] ^= 1;
      int sc = so.size(), rc = 0;
      MPI_Sendrecv(&sc, 1, MPI_INT, peer, 90, &rc, 1, MPI_INT, peer, 90, comm,
                   MPI_STATUS_IGNORE);
      std::vector<uint64_t> actual(rc);
      MPI_Sendrecv(so.data(), sc, MPI_UINT64_T, peer, 91, actual.data(), rc,
                   MPI_UINT64_T, peer, 91, comm, MPI_STATUS_IGNORE);
      if (actual != ri)
        bad = 1;
    }
    int any;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, comm);
    if (any)
      throw std::runtime_error(
          "directed face descriptor mismatch before exchange");
    send = Kokkos::View<double *>("boundary_device_send", ns);
    recv = Kokkos::View<double *>("boundary_device_recv", nr);
    hs = decltype(hs)("boundary_host_send", ns);
    hr = decltype(hr)("boundary_host_recv", nr);
    std::vector<std::vector<std::array<int, 5>>> pm(m.packs.size()),
        um(m.packs.size()), ph(m.packs.size());
    for (int r = 0; r < m.size; ++r) {
      for (auto &f : out[r]) {
        const auto &s = m.all[f.src];
        int nt = f.axis == 0 ? m.c.by : m.c.bx;
        for (int l = 0; l < NG; ++l)
          for (int t = 0; t < nt; ++t)
            for (int v = 0; v < NV; ++v) {
              int normal = f.side ? (f.axis == 0 ? m.c.bx : m.c.by) - 1 - l : l;
              int i = f.axis == 0 ? normal : t, j = f.axis == 0 ? t : normal;
              pm[s.pack].push_back(
                  {s.slot, v, j, i, int(f.offset + (l * nt + t) * NV + v)});
            }
      }
      for (auto &f : in[r]) {
        const auto &d = m.all[f.dst];
        int nt = f.axis == 0 ? m.c.by : m.c.bx;
        for (int l = 0; l < NG; ++l)
          for (int t = 0; t < nt; ++t)
            for (int v = 0; v < NV; ++v) {
              int normal =
                  f.side ? -1 - l : (f.axis == 0 ? m.c.bx : m.c.by) + l;
              int i = f.axis == 0 ? normal : t, j = f.axis == 0 ? t : normal;
              um[d.pack].push_back(
                  {d.slot, v, j, i, int(f.offset + (l * nt + t) * NV + v)});
            }
      }
    }
    // Physical maps encode source normal plus reflected sign in fifth integer.
    for (auto &d : m.all)
      if (d.owner == m.rank)
        for (int a = 0; a < 2; ++a)
          for (int side = 0; side < 2; ++side)
            if (m.neighbor(d, a, side) < 0) {
              int nt = a == 0 ? m.c.by : m.c.bx, n = a == 0 ? m.c.bx : m.c.by;
              bool reflect = (a == 0 ? m.c.bcx : m.c.bcy) == "reflecting";
              for (int l = 0; l < NG; ++l)
                for (int t = 0; t < nt; ++t)
                  for (int v = 0; v < NV; ++v) {
                    int dest = side ? n + l : -1 - l,
                        src = reflect ? (side ? n - 1 - l : l)
                                      : (side ? n - 1 : 0);
                    int i = a == 0 ? dest : t, j = a == 0 ? t : dest;
                    int si = a == 0 ? src : t, sj = a == 0 ? t : src;
                    int code = (sj + NG) * (m.c.bx + 2 * NG) + si + NG;
                    if (reflect && v == a + 1)
                      code = -code - 1;
                    ph[d.pack].push_back({d.slot, v, j, i, code});
                  }
            }
    for (size_t p = 0; p < m.packs.size(); ++p) {
      packmap.push_back(device_indices(pm[p], "pack_map"));
      unpackmap.push_back(device_indices(um[p], "unpack_map"));
      physical.push_back(device_indices(ph[p], "physical_map"));
    }
  }
  ~Boundary() { MPI_Comm_free(&comm); }
  Boundary(const Boundary &) = delete;
  Cell field(int p, int state) {
    return state == 0   ? m.packs[p].un
           : state == 1 ? m.packs[p].us
                        : m.packs[p].uc;
  }
  void fill(int state, int stage) {
    if (epoch != m.epoch)
      throw std::runtime_error("stale boundary epoch");
    std::vector<MPI_Request> req;
    req.reserve(2 * m.size);
    for (int r = 0; r < m.size; ++r)
      if (r != m.rank && recv_count[r]) {
        MPI_Request q;
        MPI_Irecv(hr.data() + recv_start[r], int(recv_count[r]), MPI_DOUBLE, r,
                  stage, comm, &q);
        req.push_back(q);
      }
    double tick = MPI_Wtime();
    auto sb = send, rb = recv;
    for (size_t p = 0; p < m.packs.size(); ++p) {
      Accessor u{field(p, state)};
      auto ids = packmap[p];
      Kokkos::parallel_for(
          "boundary_pack", ids.extent(0), KOKKOS_LAMBDA(int q) {
            sb(ids(q, 4)) = u(ids(q, 0), ids(q, 1), ids(q, 2), ids(q, 3));
          });
    }
    Kokkos::fence("pack before host staging");
    pack_seconds += MPI_Wtime() - tick;
    tick = MPI_Wtime();
    for (int r = 0; r < m.size; ++r) {
      if (r == m.rank) {
        auto src = Kokkos::subview(
            send, std::make_pair(send_start[r], send_start[r] + send_count[r]));
        auto dst = Kokkos::subview(
            recv, std::make_pair(recv_start[r], recv_start[r] + recv_count[r]));
        Kokkos::deep_copy(dst, src);
      } else if (send_count[r]) {
        Kokkos::deep_copy(
            Kokkos::subview(hs, std::make_pair(send_start[r],
                                               send_start[r] + send_count[r])),
            Kokkos::subview(
                send,
                std::make_pair(send_start[r], send_start[r] + send_count[r])));
        d2h_bytes += send_count[r] * sizeof(double);
      }
    }
    Kokkos::fence("host send ready");
    send_copy_seconds += MPI_Wtime() - tick;
    tick = MPI_Wtime();
    for (int r = 0; r < m.size; ++r)
      if (r != m.rank && send_count[r]) {
        MPI_Request q;
        MPI_Isend(hs.data() + send_start[r], int(send_count[r]), MPI_DOUBLE, r,
                  stage, comm, &q);
        req.push_back(q);
        ++messages;
      }
    MPI_Waitall(req.size(), req.data(), MPI_STATUSES_IGNORE);
    mpi_seconds += MPI_Wtime() - tick;
    tick = MPI_Wtime();
    for (int r = 0; r < m.size; ++r)
      if (r != m.rank && recv_count[r]) {
        Kokkos::deep_copy(
            Kokkos::subview(
                recv,
                std::make_pair(recv_start[r], recv_start[r] + recv_count[r])),
            Kokkos::subview(hr, std::make_pair(recv_start[r],
                                               recv_start[r] + recv_count[r])));
        h2d_bytes += recv_count[r] * sizeof(double);
      }
    Kokkos::fence("received staging complete");
    receive_copy_seconds += MPI_Wtime() - tick;
    tick = MPI_Wtime();
    for (size_t p = 0; p < m.packs.size(); ++p) {
      Accessor u{field(p, state)};
      auto ids = unpackmap[p];
      Kokkos::parallel_for(
          "boundary_unpack", ids.extent(0), KOKKOS_LAMBDA(int q) {
            u(ids(q, 0), ids(q, 1), ids(q, 2), ids(q, 3)) = rb(ids(q, 4));
          });
      auto phys = physical[p];
      int row = m.c.bx + 2 * NG;
      Kokkos::parallel_for(
          "physical_fill", phys.extent(0), KOKKOS_LAMBDA(int q) {
            int code = phys(q, 4), sign = 1;
            if (code < 0) {
              code = -code - 1;
              sign = -1;
            }
            int si = code % row - NG, sj = code / row - NG;
            int i = phys(q, 3), j = phys(q, 2);
            double v = u(phys(q, 0), phys(q, 1), sj, si);
            u(phys(q, 0), phys(q, 1), j, i) = sign * v;
          });
    }
    Kokkos::fence("ghost token ready");
    unpack_seconds += MPI_Wtime() - tick;
  }
};
} // namespace map
