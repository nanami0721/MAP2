#pragma once
#include "rt.hpp"
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <set>
namespace map::rt::distributed {
using Id = long long;
struct Options {
  int packs_per_rank = 4, angle_batch_size = 4, periodic_max_matvec = 1000;
  // Stage3's saved thin periodic flow state stagnated with restart40.
  // A larger subspace converges under the same call budget and true gates;
  // explicit40/60 remain available for regression comparisons.
  int periodic_krylov_restart = 80;
  bool output_intensity = true, shared_face_heating = false;
  double periodic_relative_tolerance = 1e-10;
  FormalScheme formal_scheme = FormalScheme::linear;
  UpstreamScheme upstream_scheme = UpstreamScheme::linear;
  int periodic_max_limiter_updates = 32;
};
inline void checkmpi(int error, MPI_Comm communicator) {
  if (error != MPI_SUCCESS) {
    MPI_Abort(communicator, error);
    throw std::runtime_error("fatal MPI communication error");
  }
}
inline void coordinated(MPI_Comm comm, const std::string &error) {
  int bad = !error.empty(), any = 0;
  checkmpi(MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, comm), comm);
  if (any)
    throw std::runtime_error(error.empty() ? "failure on another MPI rank"
                                           : error);
}
inline unsigned long long mix(unsigned long long hash, double value) {
  unsigned long long bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return (hash ^ bits) * 1099511628211ULL;
}
inline void consistent(MPI_Comm comm, unsigned long long hash,
                       const std::string &name) {
  unsigned long long lo, hi;
  checkmpi(MPI_Allreduce(&hash, &lo, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm),
           comm);
  checkmpi(MPI_Allreduce(&hash, &hi, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm),
           comm);
  coordinated(comm, lo == hi ? "" : name + " differs across communicator");
}
struct Block {
  int id, owner, pack, slot;
  std::array<int, 3> begin{}, end{};
  std::vector<Id> ids;
};
struct Geometry {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0, size = 1;
  Options options;
  std::array<int, 3> shape{1, 1, 1}, block_shape{1, 1, 1}, n{1, 1, 1},
      nb{1, 1, 1};
  std::array<double, 3> lower{0, 0, 0}, upper{1, 1, 1}, dx{1, 1, 1};
  std::array<bool, 3> periodic{false, false, false};
  std::vector<Block> blocks;
  std::vector<int> local_blocks;
  std::vector<Id> ids;
  std::map<Id, int> local_index;
  std::vector<std::array<int, 3>> address;
  int slots = 0, capacity = 0;
  Geometry(const std::vector<int> &s, const std::vector<int> &bs,
           const std::vector<double> &lo, const std::vector<double> &hi,
           const std::vector<bool> &p, Options op, MPI_Comm caller,
           const std::vector<int> &block_owners = {})
      : options(op) {
    checkmpi(MPI_Comm_dup(caller, &comm), caller);
    try {
      checkmpi(MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN), comm);
      checkmpi(MPI_Comm_rank(comm, &rank), comm);
      checkmpi(MPI_Comm_size(comm, &size), comm);
      std::string error;
      if (s.size() != dimensions || bs.size() != dimensions ||
          lo.size() != dimensions || hi.size() != dimensions ||
          p.size() != dimensions || op.packs_per_rank < 1 ||
          op.angle_batch_size < 1 || op.periodic_max_matvec < 1 ||
          op.periodic_max_limiter_updates < 1 ||
          op.periodic_krylov_restart < 1 || op.periodic_krylov_restart > 80 ||
          !std::isfinite(op.periodic_relative_tolerance) ||
          op.periodic_relative_tolerance <= 0)
        error = "invalid distributed geometry/options";
      coordinated(comm, error);
      long long nodes = 1;
      for (int d = 0; d < dimensions; ++d) {
        if (s[d] < 1 || bs[d] < 1 || s[d] % bs[d] || !std::isfinite(lo[d]) ||
            !std::isfinite(hi[d]) || hi[d] <= lo[d])
          error = "shape must be divisible by block_shape; invalid bounds";
        if (s[d] > std::numeric_limits<int>::max() - (p[d] ? 0 : 2))
          error = "distributed grid too large";
        const double length = hi[d] - lo[d];
        if (!std::isfinite(length) || length <= 0 ||
            !std::isfinite(length / s[d]) || length / s[d] <= 0)
          error = "invalid finite cell spacing";
        coordinated(comm, error);
        shape[d] = s[d];
        block_shape[d] = bs[d];
        lower[d] = lo[d];
        upper[d] = hi[d];
        periodic[d] = p[d];
        n[d] = s[d] + (p[d] ? 0 : 2);
        nb[d] = s[d] / bs[d];
        dx[d] = (hi[d] - lo[d]) / s[d];
        if (nodes > std::numeric_limits<int>::max() / n[d])
          error = "distributed grid too large";
        coordinated(comm, error);
        nodes *= n[d];
      }
      if (nodes > std::numeric_limits<int>::max())
        error = "distributed grid too large";
      coordinated(comm, error);
      unsigned long long metadata = 1469598103934665603ULL;
      for (int d = 0; d < dimensions; ++d)
        for (double value : {double(shape[d]), double(block_shape[d]), lower[d],
                             upper[d], double(periodic[d])})
          metadata = mix(metadata, value);
      for (double value :
           {double(options.packs_per_rank), double(options.angle_batch_size),
            double(options.periodic_max_matvec),
            double(options.periodic_krylov_restart),
            double(options.output_intensity), double(options.shared_face_heating),
            options.periodic_relative_tolerance, double(options.formal_scheme),
            double(options.upstream_scheme), double(options.periodic_max_limiter_updates)})
        metadata = mix(metadata, value);
      for (int owner : block_owners)
        metadata = mix(metadata, owner);
      consistent(comm, metadata, "RT geometry/options");
      const int total = nb[0] * nb[1] * nb[2];
      if (!block_owners.empty() &&
          (block_owners.size() != size_t(total) ||
           std::any_of(block_owners.begin(), block_owners.end(),
                       [&](int owner) { return owner < 0 || owner >= size; })))
        throw std::runtime_error("invalid explicit RT block ownership");
      int base = total / size,
          extra = total % size;
      std::vector<int> count(size), slots_per_pack(op.packs_per_rank);
      for (int id = 0; id < total; ++id) {
        Block b;
        b.id = id;
        b.owner = id < (base + 1) * extra
                      ? id / (base + 1)
                      : extra + (id - (base + 1) * extra) / base;
        if (!block_owners.empty())
          b.owner = block_owners[id];
        b.pack = count[b.owner]++ % op.packs_per_rank;
        b.slot = b.owner == rank ? slots_per_pack[b.pack]++ : 0;
        int v[3] = {id % nb[0], id / nb[0] % nb[1], id / (nb[0] * nb[1])};
        for (int d = 0; d < 3; ++d) {
          b.begin[d] =
              v[d] * block_shape[d] + (d < dimensions && !periodic[d] ? 1 : 0);
          b.end[d] = b.begin[d] + block_shape[d];
          if (d < dimensions && !periodic[d]) {
            if (v[d] == 0)
              b.begin[d] = 0;
            if (v[d] == nb[d] - 1)
              ++b.end[d];
          }
        }
        if (b.owner == rank) {
          local_blocks.push_back(id);
          for (int z = b.begin[2]; z < b.end[2]; ++z)
            for (int y = b.begin[1]; y < b.end[1]; ++y)
              for (int x = b.begin[0]; x < b.end[0]; ++x) {
                Id gid = index({x, y, z});
                int off = b.ids.size();
                b.ids.push_back(gid);
                local_index[gid] = ids.size();
                ids.push_back(gid);
                address.push_back({b.pack, b.slot, off});
              }
          capacity = std::max(capacity, int(b.ids.size()));
        }
        blocks.push_back(std::move(b));
      }
      for (int v : slots_per_pack)
        slots = std::max(slots, v);
    } catch (...) {
      auto original = comm;
      checkmpi(MPI_Comm_free(&comm), original);
      throw;
    }
  }
  ~Geometry() {
    if (comm != MPI_COMM_NULL) {
      auto original = comm;
      checkmpi(MPI_Comm_free(&comm), original);
    }
  }
  Geometry(const Geometry &) = delete;
  Geometry &operator=(const Geometry &) = delete;
  Id index(const std::array<int, 3> &v) const {
    return (Id(v[2]) * n[1] + v[1]) * n[0] + v[0];
  }
  std::array<int, 3> coord(Id id) const {
    return {int(id % n[0]), int(id / n[0] % n[1]), int(id / (Id(n[0]) * n[1]))};
  }
  double coordinate(int d, int i) const {
    if (d >= dimensions)
      return 0;
    if (periodic[d])
      return lower[d] + (i + .5) * dx[d];
    if (i == 0)
      return lower[d];
    if (i == n[d] - 1)
      return upper[d];
    return lower[d] + (i - .5) * dx[d];
  }
  int block_of(Id id) const {
    auto v = coord(id);
    int b[3] = {0, 0, 0};
    for (int d = 0; d < dimensions; ++d)
      b[d] = std::max(0, std::min(nb[d] - 1, (v[d] - (periodic[d] ? 0 : 1)) /
                                                 block_shape[d]));
    return (b[2] * nb[1] + b[1]) * nb[0] + b[0];
  }
  int owner(Id id) const { return blocks[block_of(id)].owner; }
};
using Field = Kokkos::View<double ***, Kokkos::LayoutRight>;
using Rays = Kokkos::View<double ****, Kokkos::LayoutRight>;
struct Medium {
  Field temperature, chi, source;
  explicit Medium(const Geometry &g)
      : temperature("rt_T", g.options.packs_per_rank, g.slots, g.capacity),
        chi("rt_chi", g.options.packs_per_rank, g.slots, g.capacity),
        source("rt_B", g.options.packs_per_rank, g.slots, g.capacity) {}
};
struct Boundary {
  Rays incoming;
  Boundary(const Geometry &g, int angles)
      : incoming("rt_boundary", angles, g.options.packs_per_rank, g.slots,
                 g.capacity) {}
};
struct Results {
  Rays intensity;
  Field J, Qabs, Qdiv, Qface, mixing_w, Qrad, heating_depth;
  Kokkos::View<double *> Fface;
  Kokkos::View<double **, Kokkos::LayoutRight> Iface;
  std::vector<Id> face_ids, face_anchors;
  std::vector<int> face_normals;
  std::vector<double> face_positions;
  double face_seconds = 0, center_sweep_seconds = 0;
  Kokkos::View<double ****, Kokkos::LayoutRight> F;
  std::vector<double> residual_I, residual_rhs, periodic_rhs_scales, periodic_I_scales, periodic_mean_losses;
  std::vector<InterpolationCounts> center_interpolation, face_interpolation;
  std::vector<std::vector<std::array<double, 4>>> limiter_history;
  std::string periodic_preconditioner="none";
  std::vector<std::vector<Id>> seam_ids;
  std::vector<std::vector<double>> seam_fluctuations;
  std::vector<double> seam_constants;
  std::vector<std::vector<std::array<double, 4>>> residual_history;
  std::vector<std::array<long long, 4>> direction_sweeps;
  std::vector<int> matvecs;
  double kernel_seconds = 0, transport_seconds = 0;
  double initialization_seconds = 0, medium_exchange_seconds = 0,
         sweep_seconds = 0, closure_seconds = 0, wait_seconds = 0,
         reduce_seconds = 0;
  long long messages = 0, working_intensity_bytes = 0;
  Results(const Geometry &g, int angles)
      : intensity("rt_I",
                  g.options.output_intensity
                      ? angles
                      : std::min(angles, g.options.angle_batch_size),
                  g.options.packs_per_rank, g.slots, g.capacity),
        J("rt_J", g.options.packs_per_rank, g.slots, g.capacity),
        Qabs("rt_Qabs", g.options.packs_per_rank, g.slots, g.capacity),
        Qdiv("rt_Qdiv", g.options.packs_per_rank, g.slots, g.capacity),
        Qface("rt_Qface", g.options.packs_per_rank, g.slots, g.capacity),
        mixing_w("rt_mixing_w", g.options.packs_per_rank, g.slots, g.capacity),
        Qrad("rt_Qrad", g.options.packs_per_rank, g.slots, g.capacity),
        heating_depth("rt_heating_depth", g.options.shared_face_heating ? g.options.packs_per_rank : 0,
                      g.slots, g.capacity),
        F("rt_F", g.options.packs_per_rank, g.slots, g.capacity, 3),
        residual_I(angles), residual_rhs(angles), periodic_rhs_scales(angles), periodic_I_scales(angles), periodic_mean_losses(angles), center_interpolation(angles), face_interpolation(angles),
        limiter_history(angles), seam_ids(angles),
        seam_fluctuations(angles), seam_constants(angles),
        residual_history(angles), direction_sweeps(angles), matvecs(angles) {
    working_intensity_bytes = intensity.size() * sizeof(double);
    Kokkos::deep_copy(J, 0);
    Kokkos::deep_copy(F, 0);
  }
};
struct PeriodicFailure : std::runtime_error {
  std::vector<std::vector<std::array<double,4>>> history, limiter_history;
  std::vector<int> matvecs;
  std::vector<double> rhs_scales,I_scales,mean_losses;
  std::string preconditioner;
  PeriodicFailure(const std::string &message,const Results &r):std::runtime_error(message),
    history(r.residual_history),limiter_history(r.limiter_history),matvecs(r.matvecs),rhs_scales(r.periodic_rhs_scales),I_scales(r.periodic_I_scales),
    mean_losses(r.periodic_mean_losses),preconditioner(r.periodic_preconditioner){}
};
inline void timed_reduce(const void *send, void *receive, int count,
                         MPI_Datatype datatype, MPI_Op operation,
                         const Geometry &g, Results &result) {
  Kokkos::Timer timer;
  checkmpi(MPI_Allreduce(send, receive, count, datatype, operation, g.comm),
           g.comm);
  result.reduce_seconds += timer.seconds();
}
inline double get(const Field::HostMirror &f, const Geometry &g, int i) {
  auto a = g.address[i];
  return f(a[0], a[1], a[2]);
}
inline double &at(const Field::HostMirror &f, const Geometry &g, int i) {
  auto a = g.address[i];
  return f(a[0], a[1], a[2]);
}
struct Link {
  Id id;
  double weight;
  bool wrap;
};
struct Stencil {
  std::array<Link, 4> links{};
  int count = 0;
  bool inflow = false;
  double ds = 0;
};
struct TransverseIndex {
  int index[3]{};
  TransverseAxis axis;
};
struct UpstreamInterpolation {
  Link donors[9]{};
  TransverseShape shape;
};

inline double coordinate_unwrapped(const Geometry &g, int axis, int index) {
  return g.periodic[axis] ? g.lower[axis] + (index + .5) * g.dx[axis]
                          : g.coordinate(axis, index);
}

inline TransverseIndex transverse_index(const Geometry &g, int axis,
                                        int up, int down, double fraction, int sign) {
  TransverseIndex choice;
  choice.index[0] = fraction == 1 ? down : up;
  if (fraction == 0 || fraction == 1)
    return choice;
  choice.index[1] = down;
  choice.axis.size = 2;
  choice.axis.fraction = fraction;
  int outer = up - sign;
  if (g.periodic[axis] ? g.n[axis] < 3 : outer < 0 || outer >= g.n[axis])
    return choice;
  const double inner = g.periodic[axis] ? g.dx[axis] :
      std::abs(g.coordinate(axis, down) - g.coordinate(axis, up));
  const double extension = g.periodic[axis] ? g.dx[axis] :
      std::abs(g.coordinate(axis, up) - g.coordinate(axis, outer));
  if (inner > 0 && extension > 0) {
    choice.index[2] = outer;
    choice.axis = {3, fraction, extension / inner};
  }
  return choice;
}

inline UpstreamInterpolation transverse_stencil(const Geometry &g,
    const std::array<TransverseIndex, 3> &choice, int plane) {
  UpstreamInterpolation result;
  int axes[2] = {-1, -1}, count = 0;
  for (int d = 0; d < dimensions; ++d)
    if (d != plane) {
      axes[count] = d;
      result.shape.axis[count++] = choice[d].axis;
    }
  for (int j = 0; j < result.shape.axis[1].size; ++j)
    for (int i = 0; i < result.shape.axis[0].size; ++i) {
      std::array<int, 3> nodes{};
      bool wrap = false;
      for (int d = 0; d < dimensions; ++d) {
        int index = choice[d].index[d == axes[0] ? i : (d == axes[1] ? j : 0)];
        if (g.periodic[d] && (index < 0 || index >= g.n[d])) {
          index = (index % g.n[d] + g.n[d]) % g.n[d];
          wrap = true;
        }
        nodes[d] = index;
      }
      result.donors[3*j+i] = {g.index(nodes), 0, wrap};
    }
  return result;
}
struct FaceBracket {
  int low = 0, high = 0;
  double upper_weight = 0;
};
inline int wrap_face_index(int i, int n) { return (i % n + n) % n; }
inline FaceBracket face_bracket(const Geometry &g, int d, double x) {
  if (d >= dimensions)
    return {};
  if (g.periodic[d]) {
    double u = (x - g.lower[d]) / g.dx[d] - .5;
    int low = int(std::floor(u));
    double f = u - low;
    if (f == 0)
      return {wrap_face_index(low, g.n[d]), wrap_face_index(low, g.n[d]), 0};
    return {wrap_face_index(low, g.n[d]), wrap_face_index(low + 1, g.n[d]), f};
  }
  if (x < g.lower[d] || x > g.upper[d]) {
    // Roundoff at an endpoint must be bounded, never broad extrapolation.
    double scale = std::max({1.0, std::abs(g.lower[d]), std::abs(g.upper[d])});
    if (x < g.lower[d] - 8 * std::numeric_limits<double>::epsilon() * scale ||
        x > g.upper[d] + 8 * std::numeric_limits<double>::epsilon() * scale)
      throw std::runtime_error("face interpolation outside physical domain");
    x = std::max(g.lower[d], std::min(g.upper[d], x));
  }
  int lo = 0, hi = g.n[d] - 1;
  while (hi - lo > 1) {
    int mid = (lo + hi) / 2;
    if (g.coordinate(d, mid) <= x)
      lo = mid;
    else
      hi = mid;
  }
  if (x == g.coordinate(d, lo))
    return {lo, lo, 0};
  if (x == g.coordinate(d, hi))
    return {hi, hi, 0};
  return {lo, hi, (x - g.coordinate(d, lo)) /
                      (g.coordinate(d, hi) - g.coordinate(d, lo))};
}
// Find the first strictly downstream material plane. Plane indices are
// topological; periodic candidates are kept unwrapped until sampling.
inline Stencil downstream_material_stencil(const Geometry &g,
    const std::array<double, 3> &position, const std::array<int, 3> &next,
    const std::array<double, 3> &direction) {
  Stencil material;
  double distance = std::numeric_limits<double>::infinity();
  int plane = -1;
  for (int d = 0; d < dimensions; ++d) {
    if (direction[d] == 0)
      continue;
    if (!g.periodic[d] && (next[d] < 0 || next[d] >= g.n[d]))
      return material; // The ray leaves the physical domain at the target.
    const double coordinate = coordinate_unwrapped(g, d, next[d]);
    const double step = (coordinate - position[d]) / direction[d];
    if (step < distance) {
      distance = step;
      plane = d;
    }
  }
  if (plane < 0 || distance <= 0 || !std::isfinite(distance))
    return material;
  material.ds = distance;
  std::array<FaceBracket, 3> brackets{};
  for (int d = 0; d < dimensions; ++d) {
    if (d == plane) {
      const int index = g.periodic[d] ? wrap_face_index(next[d], g.n[d]) : next[d];
      brackets[d] = {index, index, 0};
    } else
      brackets[d] = face_bracket(g, d, position[d] + distance * direction[d]);
  }
  for (int mask = 0; mask < (1 << dimensions); ++mask) {
    std::array<int, 3> node{};
    double weight = 1;
    for (int d = 0; d < dimensions; ++d) {
      const bool upper = mask & (1 << d);
      node[d] = upper ? brackets[d].high : brackets[d].low;
      weight *= upper ? brackets[d].upper_weight : 1 - brackets[d].upper_weight;
    }
    if (weight > 0)
      material.links[material.count++] = {g.index(node), weight, false};
  }
  return material;
}
struct Exchange {
  const Geometry &g;
  MPI_Comm comm = MPI_COMM_NULL;
  std::vector<std::vector<Id>> receive, send;
  long long messages = 0;
  double wait_seconds = 0;
  std::vector<int> send_offsets, receive_offsets;
  Kokkos::View<int *> send_indices;
  Kokkos::View<double *> packed;
  Kokkos::View<double *>::HostMirror host_send;
  std::vector<double> host_receive;
  std::vector<MPI_Request> requests;

  Exchange(const Geometry &geom, const std::set<Id> &need)
      : g(geom), receive(g.size), send(g.size) {
    checkmpi(MPI_Comm_dup(g.comm, &comm), g.comm);
    checkmpi(MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN), comm);
    for (Id id : need)
      if (g.owner(id) != g.rank)
        receive[g.owner(id)].push_back(id);
    std::vector<int> sc(g.size), rc(g.size), sd(g.size), rd(g.size);
    for (int r = 0; r < g.size; ++r)
      sc[r] = receive[r].size();
    checkmpi(MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, comm),
             comm);
    for (int r = 1; r < g.size; ++r) {
      sd[r] = sd[r - 1] + sc[r - 1];
      rd[r] = rd[r - 1] + rc[r - 1];
    }
    std::vector<Id> sbuf(std::accumulate(sc.begin(), sc.end(), 0)),
        rbuf(std::accumulate(rc.begin(), rc.end(), 0));
    for (int r = 0; r < g.size; ++r)
      std::copy(receive[r].begin(), receive[r].end(), sbuf.begin() + sd[r]);
    checkmpi(MPI_Alltoallv(sbuf.data(), sc.data(), sd.data(), MPI_LONG_LONG,
                           rbuf.data(), rc.data(), rd.data(), MPI_LONG_LONG,
                           comm),
             comm);
    for (int r = 0; r < g.size; ++r)
      send[r].assign(rbuf.begin() + rd[r], rbuf.begin() + rd[r] + rc[r]);
    std::vector<unsigned long long> outgoing(g.size), incoming(g.size);
    auto hash = [](const std::vector<Id> &v) {
      unsigned long long h = 1469598103934665603ULL;
      for (Id id : v) {
        h ^= id;
        h *= 1099511628211ULL;
      }
      return h;
    };
    for (int r = 0; r < g.size; ++r)
      outgoing[r] = hash(send[r]);
    if (std::getenv("MAP_RT_CORRUPT_DESCRIPTOR") && g.rank == 0)
      outgoing[0] ^= 1;
    checkmpi(MPI_Alltoall(outgoing.data(), 1, MPI_UNSIGNED_LONG_LONG,
                          incoming.data(), 1, MPI_UNSIGNED_LONG_LONG, comm),
             comm);
    std::string error;
    for (int r = 0; r < g.size; ++r)
      if (incoming[r] != hash(receive[r]))
        error = "communication_descriptor_mismatch";
    coordinated(comm, error);
    send_offsets.resize(g.size + 1);
    receive_offsets.resize(g.size + 1);
    for (int r = 0; r < g.size; ++r) {
      send_offsets[r + 1] = send_offsets[r] + send[r].size();
      receive_offsets[r + 1] = receive_offsets[r] + receive[r].size();
    }
    send_indices =
        Kokkos::View<int *>("rt_send_local_indices", send_offsets.back());
    packed = Kokkos::View<double *>("rt_send_packed", send_offsets.back());
    host_send = Kokkos::create_mirror_view(packed);
    host_receive.resize(receive_offsets.back());
    auto indices = Kokkos::create_mirror_view(send_indices);
    for (int r = 0; r < g.size; ++r)
      for (size_t j = 0; j < send[r].size(); ++j)
        indices(send_offsets[r] + j) = g.local_index.at(send[r][j]);
    Kokkos::deep_copy(send_indices, indices);
    requests.reserve(2 * g.size);
  }
  ~Exchange() {
    if (comm != MPI_COMM_NULL) {
      auto original = comm;
      checkmpi(MPI_Comm_free(&comm), original);
    }
  }
  void exchange_packed(int epoch) {
    requests.clear();
    for (int r = 0; r < g.size; ++r)
      if (!receive[r].empty()) {
        requests.push_back(MPI_REQUEST_NULL);
        checkmpi(MPI_Irecv(host_receive.data() + receive_offsets[r],
                           receive[r].size(), MPI_DOUBLE, r, epoch % 16000,
                           comm, &requests.back()),
                 comm);
      }
    for (int r = 0; r < g.size; ++r)
      if (!send[r].empty()) {
        requests.push_back(MPI_REQUEST_NULL);
        checkmpi(MPI_Isend(host_send.data() + send_offsets[r], send[r].size(),
                           MPI_DOUBLE, r, epoch % 16000, comm,
                           &requests.back()),
                 comm);
        ++messages;
      }
    Kokkos::Timer wait;
    checkmpi(MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE),
             comm);
    wait_seconds += wait.seconds();
  }
  void all_view(Kokkos::View<double *> values, int epoch) {
    if (host_send.size() == 0 && host_receive.empty())
      return;
    auto indices = send_indices;
    auto output = packed;
    Kokkos::parallel_for(
        "rt_pack_stencil_halo", int(indices.extent(0)),
        KOKKOS_LAMBDA(int i) { output(i) = values(indices(i)); });
    Kokkos::fence();
    Kokkos::deep_copy(host_send, packed);
    exchange_packed(epoch);
  }
  // Match donor indices to the receive buffer order. Only MPI halos are
  // uploaded here; complete owned fields stay in execution memory.
  std::map<Id, int> received_indices() const {
    std::map<Id, int> indices;
    for (int r = 0; r < g.size; ++r)
      for (size_t j = 0; j < receive[r].size(); ++j)
        indices[receive[r][j]] = receive_offsets[r] + j;
    return indices;
  }
  template <class View> void receive_into(const View &output) const {
    if (host_receive.empty())
      return;
    auto mirror = Kokkos::create_mirror_view(output);
    std::copy(host_receive.begin(), host_receive.end(), mirror.data());
    Kokkos::deep_copy(output, mirror);
  }
};
struct KernelLink {
  double weight;
  int donor;
  bool wrap;
};
struct GeometryStencil {
  KernelLink links[4]{};
  int count = 0;
  bool inflow = false;
  double ds = 0;
};
struct QuadraticKernel {
  int donor[9]{};
  bool wrap[9]{};
  TransverseShape shape;
};
struct DirectionGeometry {
  Kokkos::View<const GeometryStencil *> upstream, downstream;
  Kokkos::View<const QuadraticKernel *> quadratic;
  Kokkos::View<const int *> order, offsets, seam_indices;
  std::vector<Kokkos::View<const int *>> wave_blocks;
};
struct CommunicationPlan {
  const Geometry &g;
  std::array<double, 3> direction;
  std::vector<Stencil> stencil;
  std::vector<Stencil> downstream_material;
  std::vector<UpstreamInterpolation> upstream_intensity;
  std::vector<int> node_order;
  std::vector<std::vector<int>> waves;
  std::set<Id> needed, seam_ids;
  std::vector<int> seam_local;
  std::unique_ptr<Exchange> exchange, material_exchange;
  // Fixed under the cached geometry and quadrature, across SSPRK2 stages.
  DirectionGeometry device;
  CommunicationPlan(const Geometry &geom, const std::array<double, 3> &dir)
      : g(geom), direction(dir), stencil(g.ids.size()) {
    std::vector<std::pair<int, int>> keys;
    std::set<Id> material_needed;
    const bool bezier = g.options.formal_scheme == FormalScheme::bezier2;
    if (bezier)
      downstream_material.resize(g.ids.size());
    const bool quadratic = g.options.upstream_scheme == UpstreamScheme::limited_quadratic;
    if (quadratic)
      upstream_intensity.resize(g.ids.size());
    for (size_t i = 0; i < g.ids.size(); ++i) {
      auto v = g.coord(g.ids[i]);
      auto &s = stencil[i];
      int signedlevel = 0;
      for (int d = 0; d < dimensions; ++d) {
        int sign = dir[d] < 0 ? -1 : 1;
        signedlevel += sign > 0 ? v[d] : g.n[d] - 1 - v[d];
        if (!g.periodic[d] && dir[d] != 0 &&
            v[d] == (sign > 0 ? 0 : g.n[d] - 1))
          s.inflow = true;
      }
      keys.emplace_back(signedlevel, i);
      if (s.inflow)
        continue;
      double ds = std::numeric_limits<double>::max();
      int plane = -1;
      for (int d = 0; d < dimensions; ++d)
        if (dir[d] != 0) {
          int sign = dir[d] < 0 ? -1 : 1;
          double h = g.periodic[d]
                         ? sign * g.dx[d]
                         : g.coordinate(d, v[d]) - g.coordinate(d, v[d] - sign);
          double step = h / dir[d];
          if (step < ds) {
            ds = step;
            plane = d;
          }
        }
      s.ds = ds;
      int base[3] = {v[0], v[1], v[2]};
      double frac[3] = {0, 0, 0};
      for (int d = 0; d < dimensions; ++d)
        if (dir[d] != 0) {
          int sign = dir[d] < 0 ? -1 : 1;
          if (d == plane)
            base[d] -= sign;
          else {
            double h = g.periodic[d] ? sign * g.dx[d]
                                     : g.coordinate(d, v[d]) -
                                           g.coordinate(d, v[d] - sign);
            frac[d] = dir[d] * ds / h;
            if (frac[d] < -1e-12 || frac[d] > 1 + 1e-12)
              throw std::runtime_error("nonconvex SC stencil");
            frac[d] = std::clamp(frac[d], 0., 1.);
          }
        }
      for (int mask = 0; mask < (1 << dimensions); ++mask) {
        std::array<int, 3> u{base[0], base[1], base[2]};
        double wt = 1;
        bool wrap = false;
        for (int d = 0; d < dimensions; ++d) {
          if (d == plane || dir[d] == 0) {
            if (mask & (1 << d))
              wt = 0;
          } else if (mask & (1 << d)) {
            u[d] -= dir[d] < 0 ? -1 : 1;
            wt *= frac[d];
          } else
            wt *= 1 - frac[d];
        }
        if (wt == 0)
          continue;
        for (int d = 0; d < dimensions; ++d)
          if (u[d] < 0 || u[d] >= g.n[d]) {
            if (!g.periodic[d])
              throw std::runtime_error("SC dependency outside geometry");
            u[d] = (u[d] + g.n[d]) % g.n[d];
            wrap = true;
          }
        Id id = g.index(u);
        s.links[s.count++] = {id, wt, wrap};
        needed.insert(id);
        if (wrap)
          seam_ids.insert(id);
      }
      if (quadratic) {
        std::array<TransverseIndex, 3> choice{};
        for (int d = 0; d < dimensions; ++d) {
          const int sign = dir[d] < 0 ? -1 : 1;
          choice[d].index[0] = base[d];
          if (d != plane && frac[d] > 0)
            choice[d] = transverse_index(g, d, v[d] - sign, v[d], 1 - frac[d], sign);
        }
        auto &stencil = upstream_intensity[i];
        stencil = transverse_stencil(g, choice, plane);
        for (int j = 0; j < stencil.shape.axis[1].size; ++j)
          for (int k = 0; k < stencil.shape.axis[0].size; ++k) {
            auto link = stencil.donors[3*j+k];
            needed.insert(link.id);
            if (link.wrap)
              seam_ids.insert(link.id);
          }
      }
      if (bezier) {
        std::array<double, 3> position{};
        auto next = v;
        for (int d = 0; d < dimensions; ++d) {
          position[d] = g.coordinate(d, v[d]);
          next[d] += dir[d] < 0 ? -1 : 1;
        }
        auto &down = downstream_material[i];
        down = downstream_material_stencil(g, position, next, dir);
        for (int j = 0; j < down.count; ++j)
          material_needed.insert(down.links[j].id);
      }
    }
    std::sort(keys.begin(), keys.end());
    for (auto key : keys)
      node_order.push_back(key.second);
    // Distribute seam ownership without gathering radiation or medium fields.
    exchange = std::make_unique<Exchange>(g, needed);
    if (bezier)
      material_exchange = std::make_unique<Exchange>(g, material_needed);
    std::vector<int> mark(g.ids.size());
    for (Id id : seam_ids)
      if (g.owner(id) == g.rank)
        mark[g.local_index.at(id)] = 1;
    for (int r = 0; r < g.size; ++r) {
      std::vector<Id> wrapped;
      for (Id id : exchange->send[r])
        if (seam_candidate(id))
          wrapped.push_back(id);
      for (Id id : wrapped)
        mark[g.local_index.at(id)] = 1;
    }
    // An owned donor is a seam unknown exactly when a wrapped link requests it.
    std::vector<std::vector<Id>> requests(g.size);
    for (Id id : seam_ids)
      requests[g.owner(id)].push_back(id);
    std::vector<int> sc(g.size), rc(g.size), sd(g.size), rd(g.size);
    for (int r = 0; r < g.size; ++r)
      sc[r] = requests[r].size();
    checkmpi(MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, g.comm),
             g.comm);
    for (int r = 1; r < g.size; ++r) {
      sd[r] = sd[r - 1] + sc[r - 1];
      rd[r] = rd[r - 1] + rc[r - 1];
    }
    std::vector<Id> sb(std::accumulate(sc.begin(), sc.end(), 0)),
        rb(std::accumulate(rc.begin(), rc.end(), 0));
    for (int r = 0; r < g.size; ++r)
      std::copy(requests[r].begin(), requests[r].end(), sb.begin() + sd[r]);
    checkmpi(MPI_Alltoallv(sb.data(), sc.data(), sd.data(), MPI_LONG_LONG,
                           rb.data(), rc.data(), rd.data(), MPI_LONG_LONG,
                           g.comm),
             g.comm);
    std::fill(mark.begin(), mark.end(), 0);
    for (Id id : rb)
      mark[g.local_index.at(id)] = 1;
    for (size_t i = 0; i < mark.size(); ++i)
      if (mark[i])
        seam_local.push_back(i);
    // Actual block dependency graph, excluding only individual wrapped links.
    std::set<std::pair<int, int>> edges;
    for (size_t i = 0; i < stencil.size(); ++i)
      for (int l = 0; l < stencil[i].count; ++l) {
        auto a = stencil[i].links[l];
        int u = g.block_of(a.id), v = g.block_of(g.ids[i]);
        if (!a.wrap && u != v)
          edges.insert({u, v});
      }
    std::vector<int> local;
    for (auto e : edges) {
      local.push_back(e.first);
      local.push_back(e.second);
    }
    int count = local.size();
    std::vector<int> counts(g.size), disp(g.size);
    checkmpi(
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, g.comm),
        g.comm);
    for (int r = 1; r < g.size; ++r)
      disp[r] = disp[r - 1] + counts[r - 1];
    std::vector<int> global(std::accumulate(counts.begin(), counts.end(), 0));
    checkmpi(MPI_Allgatherv(local.data(), count, MPI_INT, global.data(),
                            counts.data(), disp.data(), MPI_INT, g.comm),
             g.comm);
    std::vector<std::set<int>> parents(g.blocks.size());
    for (size_t j = 0; j < global.size(); j += 2)
      parents[global[j + 1]].insert(global[j]);
    std::vector<int> level(g.blocks.size(), -1);
    int done = 0;
    while (done < int(g.blocks.size())) {
      bool changed = false;
      for (size_t b = 0; b < g.blocks.size(); ++b)
        if (level[b] < 0) {
          int max = -1;
          bool ready = true;
          for (int parent : parents[b]) {
            if (level[parent] < 0)
              ready = false;
            max = std::max(max, level[parent]);
          }
          if (ready) {
            level[b] = max + 1;
            ++done;
            changed = true;
          }
        }
      if (!changed)
        throw std::runtime_error("uncut cyclic block dependencies");
    }
    int max = *std::max_element(level.begin(), level.end());
    waves.resize(max + 1);
    for (int b : g.local_blocks)
      waves[level[b]].push_back(b);
  }
  bool seam_candidate(Id id) const {
    auto v = g.coord(id);
    for (int d = 0; d < dimensions; ++d)
      if (g.periodic[d] && direction[d] != 0 &&
          v[d] == (direction[d] > 0 ? g.n[d] - 1 : 0))
        return true;
    return false;
  }
};
inline DirectionGeometry move_donors_to_device(const CommunicationPlan &plan) {
  const auto &g = plan.g;
  DirectionGeometry device;
  const auto upstream_halos = plan.exchange->received_indices();
  auto resolve = [&](Id id, const std::map<Id, int> &halos) {
    auto local = g.local_index.find(id);
    return local == g.local_index.end() ? -1 - halos.at(id) : local->second;
  };
  auto copy_stencils = [&](const char *label, const std::vector<Stencil> &stencils,
                           const std::map<Id, int> &halos) {
    Kokkos::View<GeometryStencil *> view(std::string(label), stencils.size());
    auto host = Kokkos::create_mirror_view(view);
    for (size_t i = 0; i < stencils.size(); ++i) {
      const auto &s = stencils[i];
      auto &d = host(i);
      d.count = s.count;
      d.inflow = s.inflow;
      d.ds = s.ds;
      for (int l = 0; l < s.count; ++l) {
        const auto &link = s.links[l];
        d.links[l] = {link.weight, resolve(link.id, halos), link.wrap};
      }
    }
    Kokkos::deep_copy(view, host);
    return view;
  };
  device.upstream = copy_stencils("rt_upstream_geometry", plan.stencil, upstream_halos);
  if (plan.material_exchange)
    device.downstream = copy_stencils("rt_downstream_geometry", plan.downstream_material,
                                      plan.material_exchange->received_indices());
  if (!plan.upstream_intensity.empty()) {
    Kokkos::View<QuadraticKernel *> view("rt_upstream_intensity_donors", g.ids.size());
    auto host = Kokkos::create_mirror_view(view);
    for (size_t i = 0; i < g.ids.size(); ++i) {
      if (plan.stencil[i].inflow)
        continue;
      const auto &stencil = plan.upstream_intensity[i];
      auto &dest = host(i);
      dest.shape = stencil.shape;
      for (int j = 0; j < stencil.shape.axis[1].size; ++j)
        for (int k = 0; k < stencil.shape.axis[0].size; ++k) {
          const int slot = 3*j + k;
          const auto &link = stencil.donors[slot];
          dest.donor[slot] = resolve(link.id, upstream_halos);
          dest.wrap[slot] = link.wrap;
        }
    }
    Kokkos::deep_copy(view, host);
    device.quadratic = view;
  }
  std::vector<int> block_slot(g.blocks.size(), -1);
  std::vector<std::vector<int>> byblock(g.local_blocks.size());
  for (size_t b = 0; b < g.local_blocks.size(); ++b)
    block_slot[g.local_blocks[b]] = b;
  for (int i : plan.node_order)
    byblock[block_slot[g.block_of(g.ids[i])]].push_back(i);
  Kokkos::View<int *> order("rt_block_node_order", g.ids.size());
  Kokkos::View<int *> offsets("rt_block_node_offsets", byblock.size() + 1);
  auto ho = Kokkos::create_mirror_view(order);
  auto hf = Kokkos::create_mirror_view(offsets);
  int pos = 0;
  for (size_t b = 0; b < byblock.size(); ++b) {
    hf(b) = pos;
    for (int i : byblock[b])
      ho(pos++) = i;
  }
  hf(byblock.size()) = pos;
  Kokkos::deep_copy(order, ho);
  Kokkos::deep_copy(offsets, hf);
  device.order = order;
  device.offsets = offsets;
  Kokkos::View<int *> seam("rt_seam_indices", plan.seam_local.size());
  auto hs = Kokkos::create_mirror_view(seam);
  std::copy(plan.seam_local.begin(), plan.seam_local.end(), hs.data());
  Kokkos::deep_copy(seam, hs);
  device.seam_indices = seam;
  for (const auto &wave : plan.waves) {
    Kokkos::View<int *> ids("rt_wave_blocks", wave.size());
    auto host = Kokkos::create_mirror_view(ids);
    for (size_t i = 0; i < wave.size(); ++i)
      host(i) = block_slot[wave[i]];
    Kokkos::deep_copy(ids, host);
    device.wave_blocks.push_back(ids);
  }
  return device;
}
using Addresses = Kokkos::View<int *[3]>;
inline Addresses owned_addresses(const Geometry &g) {
  Addresses addresses("rt_owned_addresses", g.ids.size());
  auto host = Kokkos::create_mirror_view(addresses);
  for (size_t i = 0; i < g.ids.size(); ++i)
    for (int d = 0; d < 3; ++d)
      host(i, d) = g.address[i][d];
  Kokkos::deep_copy(addresses, host);
  return addresses;
}
inline Kokkos::View<Id *> owned_ids(const Geometry &g) {
  Kokkos::View<Id *> ids("rt_owned_global_ids", g.ids.size());
  auto host = Kokkos::create_mirror_view(ids);
  std::copy(g.ids.begin(), g.ids.end(), host.data());
  Kokkos::deep_copy(ids, host);
  return ids;
}
struct StageMaterial {
  Kokkos::View<double *> source, chi;
  StageMaterial(const Medium &medium, const Addresses &addresses)
      : source("rt_owned_source", addresses.extent(0)),
        chi("rt_owned_extinction", addresses.extent(0)) {
    gather_owned(medium, addresses);
  }
  void gather_owned(const Medium &medium, const Addresses &addresses) {
    auto source = this->source, chi = this->chi;
    auto B = medium.source, c = medium.chi;
    Kokkos::parallel_for("rt_gather_stage_medium", int(addresses.extent(0)),
        KOKKOS_LAMBDA(int i) {
          const int p = addresses(i, 0), b = addresses(i, 1), n = addresses(i, 2);
          source(i) = B(p, b, n);
          chi(i) = c(p, b, n);
        });
  }
  StageMaterial(Exchange &exchange, const StageMaterial &owned, int &epoch)
      : source("rt_received_source", exchange.host_receive.size()),
        chi("rt_received_extinction", exchange.host_receive.size()) {
    exchange.all_view(owned.source, epoch++);
    exchange.receive_into(source);
    exchange.all_view(owned.chi, epoch++);
    exchange.receive_into(chi);
  }
  StageMaterial() = default;

  KOKKOS_INLINE_FUNCTION RayMaterial operator()(int i) const {
    return {source(i), chi(i)};
  }
};
KOKKOS_INLINE_FUNCTION RayMaterial interpolate_stage_material(
    const GeometryStencil &s, const StageMaterial &owned, const StageMaterial &remote) {
  RayMaterial material;
  for (int l = 0; l < s.count; ++l) {
    const auto &link = s.links[l];
    const auto sample = link.donor >= 0 ? owned(link.donor) : remote(-1 - link.donor);
    material.source += link.weight * sample.source;
    material.chi += link.weight * sample.chi;
  }
  return material;
}
struct KernelStencil {
  double attenuation = 0, loss = 0, u = 0, d = 0, source = 0;
  // Bézier holds integrated source emission. Linear holds upstream source.
  double upstream_source_or_emission = 0;
  bool anchored = false;
};
struct DirectionSolver {
  const Geometry &g;
  CommunicationPlan &plan;
  int q;
  Results &result;
  Kokkos::View<KernelStencil *> kernels;
  Kokkos::View<TransverseWeights *> transverse_weights, trial_weights;
  Kokkos::View<InterpolationCounts *> interpolation_counts;
  int epoch = 0, calls = 0;
  double bscale = 0;
  Kokkos::View<double *> values, seed, ghost, seamghost, incoming, seam_values;

  DirectionSolver(CommunicationPlan &p, int angle, const Boundary &boundary,
                  const Addresses &addresses, const StageMaterial &owned, Results &r)
      : g(p.g), plan(p), q(angle), result(r),
        kernels("rt_stage_coefficients", g.ids.size()),
        values("rt_direction_work", g.ids.size()),
        seed("rt_wrap_seed", g.ids.size()),
        ghost("rt_halo", plan.exchange->host_receive.size()),
        seamghost("rt_wrap_halo", plan.exchange->host_receive.size()),
        incoming("rt_incoming_work", g.ids.size()),
        seam_values("rt_seam_values", plan.seam_local.size()) {
    initialize(boundary, addresses, owned);
  }
  void initialize(const Boundary &boundary, const Addresses &addresses,
                  const StageMaterial &owned) {
    Kokkos::Timer timer;
    if (plan.device.wave_blocks.empty())
      plan.device = move_donors_to_device(plan);
    const StageMaterial upstream(*plan.exchange, owned, epoch);
    StageMaterial downstream;
    const bool bezier = bool(plan.material_exchange);
    if (bezier) {
      auto &exchange = *plan.material_exchange;
      const auto previous_messages = exchange.messages;
      const auto previous_wait = exchange.wait_seconds;
      int material_epoch = 0;
      downstream = StageMaterial(exchange, owned, material_epoch);
      result.messages += exchange.messages - previous_messages;
      result.wait_seconds += exchange.wait_seconds - previous_wait;
    }
    const auto geom = plan.device.upstream, after = plan.device.downstream;
    const auto quadratic = plan.device.quadratic;
    if (g.options.upstream_scheme == UpstreamScheme::limited_quadratic) {
      transverse_weights = decltype(transverse_weights)("rt_upstream_frozen_weights", g.ids.size());
      trial_weights = decltype(trial_weights)("rt_upstream_trial_weights", g.ids.size());
      interpolation_counts = decltype(interpolation_counts)("rt_upstream_fallbacks", g.ids.size());
    }
    auto weights = transverse_weights;
    auto coefficients_out = kernels;
    auto incoming_out = incoming;
    auto boundary_values = boundary.incoming;
    const int angle = q;
    int invalid = 0;
    double local_scale = 0;
    Kokkos::parallel_reduce("rt_stage_direction_coefficients", int(g.ids.size()),
        KOKKOS_LAMBDA(int i, int &bad, double &scale) {
          const auto &s = geom(i);
          const auto here = owned(i);
          const auto up = interpolate_stage_material(s, owned, upstream);
          const double in = boundary_values(angle, addresses(i, 0), addresses(i, 1), addresses(i, 2));
          incoming_out(i) = in;
          scale = Kokkos::max(scale, Kokkos::max(here.source, in));
          KernelStencil k;
          double depth;
          if (bezier && !s.inflow) {
            const auto &d = after(i);
            const auto next = interpolate_stage_material(d, owned, downstream);
            const auto segment = bezier_segment(up, here, next, s.ds, d.ds);
            depth = segment.depth;
            k.attenuation = segment.attenuation;
            k.upstream_source_or_emission = segment.emission;
          } else {
            depth = .5 * (here.chi + up.chi) * s.ds;
            const auto coeff = coefficients(depth);
            k.attenuation = coeff.attenuation;
            k.u = coeff.upstream;
            k.d = coeff.downstream;
            k.upstream_source_or_emission = up.source;
            k.source = here.source;
          }
          k.loss = -Kokkos::expm1(-depth);
          k.anchored = s.inflow || depth > 0;
          if (!Kokkos::isfinite(depth) || depth < 0)
            ++bad;
          coefficients_out(i) = k;
          if (weights.extent(0) && !s.inflow)
            weights(i) = linear_transverse_weights(quadratic(i).shape);
        }, Kokkos::Sum<int>(invalid), Kokkos::Max<double>(local_scale));
    coordinated(g.comm, invalid ? "invalid optical depth" : "");
    local_scale = Kokkos::max(0., local_scale);
    timed_reduce(&local_scale, &bscale, 1, MPI_DOUBLE, MPI_MAX, g, result);
    result.medium_exchange_seconds += timer.seconds();
  }
  double maximum(const std::vector<double> &x) {
    double local = 0, global;
    for (double v : x)
      local = std::max(local, std::abs(v));
    timed_reduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, g, result);
    return global;
  }
  double dot(const std::vector<double> &x, const std::vector<double> &y) {
    double local = 0, global;
    for (size_t i = 0; i < x.size(); ++i)
      local += x[i] * y[i];
    timed_reduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, g, result);
    return global;
  }
  std::vector<double> extract() {
    auto indices = plan.device.seam_indices;
    auto v = values;
    auto output = seam_values;
    Kokkos::parallel_for(
        "rt_gather_seam", int(indices.extent(0)),
        KOKKOS_LAMBDA(int i) { output(i) = v(indices(i)); });
    Kokkos::fence();
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), output);
    return std::vector<double>(h.data(), h.data() + h.size());
  }
  double physical_maximum() {
    double local = 0, global;
    auto v = values;
    Kokkos::parallel_reduce(
        "rt_physical_maximum", int(v.extent(0)),
        KOKKOS_LAMBDA(int i, double &max) {
          max = Kokkos::fmax(max, Kokkos::abs(v(i)));
        },
        Kokkos::Max<double>(local));
    Kokkos::fence();
    timed_reduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, g, result);
    return global;
  }
  void uniqueness(const Kokkos::View<Id *> &ids) {
    auto k = kernels;
    auto geometry = plan.device.upstream;
    auto anchor = values;
    const auto next_count = int(g.ids.size());
    Kokkos::parallel_for("rt_uniqueness_anchors", next_count,
        KOKKOS_LAMBDA(int i) { anchor(i) = k(i).anchored ? 1. : 0.; });
    int globalchange = 1;
    auto next = seed;
    while (globalchange) {
      plan.exchange->all_view(anchor, epoch++);
      plan.exchange->receive_into(ghost);
      auto remote = ghost;
      int changed = 0;
      Kokkos::parallel_reduce("rt_propagate_uniqueness", next_count,
          KOKKOS_LAMBDA(int i, int &count) {
            next(i) = anchor(i);
            if (anchor(i) > 0)
              return;
            const auto &s = geometry(i);
            for (int l = 0; l < s.count; ++l) {
              const int donor = s.links[l].donor;
              if ((donor >= 0 ? anchor(donor) : remote(-1 - donor)) > 0) {
                next(i) = 1;
                ++count;
                return;
              }
            }
          }, changed);
      std::swap(anchor, next);
      timed_reduce(&changed, &globalchange, 1, MPI_INT, MPI_MAX, g, result);
    }
    Id bad = std::numeric_limits<Id>::max();
    Kokkos::parallel_reduce("rt_check_uniqueness", next_count,
        KOKKOS_LAMBDA(int i, Id &index) {
          if (anchor(i) == 0 && ids(i) < index)
            index = ids(i);
        }, Kokkos::Min<Id>(bad));
    Id global;
    timed_reduce(&bad, &global, 1, MPI_LONG_LONG, MPI_MIN, g, result);
    if (global != std::numeric_limits<Id>::max())
      throw std::runtime_error(
          "periodic_nonunique direction=" + std::to_string(q) +
          " representative_global_node=" + std::to_string(global));
  }

};

// Non-owning descriptors. BatchSolver and CommunicationPlan own each
// allocation through the last fenced wave.
struct BatchDevice {
  const KernelStencil *kernels = nullptr;
  const GeometryStencil *geometry = nullptr;
  const QuadraticKernel *quadratic_kernels = nullptr;
  TransverseWeights *transverse_weights = nullptr, *trial_weights = nullptr;
  InterpolationCounts *interpolation_counts = nullptr;
  const int *order = nullptr, *offsets = nullptr, *blocks = nullptr;
  int block_count = 0;
  double *values = nullptr;
  const double *seed = nullptr, *ghost = nullptr, *seamghost = nullptr, *incoming = nullptr;
};
// Geometry and quadrature remain fixed; medium/boundary may change between
// solves.
struct FacePlan;
// Center moment divergence uses the same pair of global centers on both
// owners. Keep these donor indices with the other immutable RT geometry.
struct CenterFluxPlan {
  const Geometry &g;
  std::unique_ptr<Exchange> exchange;
  Kokkos::View<int **[3], Kokkos::LayoutRight> neighbors;

  explicit CenterFluxPlan(const Geometry &geometry)
      : g(geometry), neighbors("rt_center_flux_neighbors", dimensions, g.ids.size()) {
    auto interior = [&](const std::array<int, 3> &v) {
      for (int d = 0; d < dimensions; ++d)
        if (!g.periodic[d] && (v[d] == 0 || v[d] == g.n[d] - 1))
          return false;
      return true;
    };
    auto adjacent_id = [&](std::array<int, 3> v, int d, int offset) {
      v[d] = (v[d] + offset + g.n[d]) % g.n[d];
      return g.index(v);
    };
    std::set<Id> need;
    for (Id id : g.ids) {
      const auto v = g.coord(id);
      if (!interior(v))
        continue;
      for (int d = 0; d < dimensions; ++d)
        for (int offset : {-1, 1})
          need.insert(adjacent_id(v, d, offset));
    }
    exchange = std::make_unique<Exchange>(g, need);
    const auto halo_indices = exchange->received_indices();
    auto host = Kokkos::create_mirror_view(neighbors);
    for (size_t i = 0; i < g.ids.size(); ++i) {
      const auto v = g.coord(g.ids[i]);
      for (int d = 0; d < dimensions; ++d) {
        if (!interior(v)) {
          host(d, i, 2) = -1;
          continue;
        }
        host(d, i, 2) = g.periodic[d] ? 0 :
            (v[d] == 1 ? 1 : 0) | (v[d] == g.n[d] - 2 ? 2 : 0);
        for (int side = 0; side < 2; ++side) {
          const Id id = adjacent_id(v, d, side ? 1 : -1);
          const auto local = g.local_index.find(id);
          host(d, i, side) = local == g.local_index.end()
              ? -1 - halo_indices.at(id) : local->second;
        }
      }
    }
    Kokkos::deep_copy(neighbors, host);
  }
  void divergence(const Addresses &addresses, Results &result) {
    const auto previous_messages = exchange->messages;
    const auto previous_wait = exchange->wait_seconds;
    Kokkos::View<double *> values("rt_flux_owned", g.ids.size()),
        halo("rt_flux_halo", exchange->host_receive.size());
    const auto neighbors = this->neighbors;
    auto Qdiv = result.Qdiv;
    auto F = result.F;
    Kokkos::deep_copy(Qdiv, 0);
    for (int d = 0; d < dimensions; ++d) {
      Kokkos::parallel_for(
          "rt_flux_pack", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
            int p = addresses(i, 0), b = addresses(i, 1), node = addresses(i, 2);
            values(i) = F(p, b, node, d);
          });
      exchange->all_view(values, d);
      exchange->receive_into(halo);
      const double dx = g.dx[d];
      Kokkos::parallel_for(
          "rt_shared_face_divergence", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
            const int boundary = neighbors(d, i, 2);
            if (boundary < 0)
              return;
            const int minus = neighbors(d, i, 0), plus = neighbors(d, i, 1);
            double fm = minus >= 0 ? values(minus) : halo(-1 - minus),
                   fp = plus >= 0 ? values(plus) : halo(-1 - plus);
            if (!(boundary & 1))
              fm = .5 * (fm + values(i));
            if (!(boundary & 2))
              fp = .5 * (fp + values(i));
            int p = addresses(i, 0), b = addresses(i, 1), node = addresses(i, 2);
            Qdiv(p, b, node) -= (fp - fm) / dx;
          });
    }
    Kokkos::fence();
    result.messages += exchange->messages - previous_messages;
    result.wait_seconds += exchange->wait_seconds - previous_wait;
  }
};
struct PlanCache {
  const Geometry *geometry;
  Addresses addresses;
  Kokkos::View<Id *> global_ids;
  std::shared_ptr<FacePlan> faces;
  std::shared_ptr<CenterFluxPlan> center_flux;
  std::map<int, std::shared_ptr<CommunicationPlan>> plans;
  explicit PlanCache(const Geometry &g) : geometry(&g) {}
};
enum class LimiterPass { frozen, physical, trial_update, trial_frozen };

KOKKOS_INLINE_FUNCTION void gather_transverse_sample(const BatchDevice &d,
    const QuadraticKernel &stencil, bool full_stencil, double *sample) {
  const int rows = full_stencil ? stencil.shape.axis[1].size
                                : Kokkos::min(2, stencil.shape.axis[1].size);
  const int cols = full_stencil ? stencil.shape.axis[0].size
                                : Kokkos::min(2, stencil.shape.axis[0].size);
  for (int row = 0; row < rows; ++row)
    for (int col = 0; col < cols; ++col) {
      const int slot = 3*row+col;
      const int donor = stencil.donor[slot];
      const bool wrap = stencil.wrap[slot];
      sample[slot] = donor >= 0 ? (wrap ? d.seed[donor] : d.values[donor])
                                : (wrap ? d.seamghost[-1-donor] : d.ghost[-1-donor]);
    }
}

struct BatchSolver {
  const Geometry &g;
  Results &result;
  std::vector<int> angles;
  std::vector<std::shared_ptr<CommunicationPlan>> plans;
  std::vector<std::unique_ptr<DirectionSolver>> solvers;
  std::vector<Kokkos::View<BatchDevice *>> wave_handles;
  std::vector<int> wave_width;
  std::vector<long long> initial_messages;
  std::vector<double> initial_wait;
  Kokkos::View<int *> enabled;
  Kokkos::View<Id *> global_ids;
  BatchSolver(const Geometry &geom, const Medium &m, const Boundary &b,
              Results &r, const std::vector<int> &qs, const Vectors &directions,
              PlanCache *cache = nullptr, const Addresses &cached_addresses = {},
              const StageMaterial *cached_medium = nullptr, const Kokkos::View<Id *> &ids = {})
      : g(geom), result(r), angles(qs), enabled("rt_batch_active", qs.size()),
        global_ids(ids.data() ? ids : owned_ids(geom)) {
    const auto addresses = cached_medium ? cached_addresses : owned_addresses(g);
    const StageMaterial temporary = cached_medium ? StageMaterial{} : StageMaterial(m, addresses);
    const auto &owned = cached_medium ? *cached_medium : temporary;
    auto hn =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), directions);
    size_t nwaves = 0;
    for (int q : qs) {
      std::array<double, 3> direction{hn(q, 0), hn(q, 1), hn(q, 2)};
      if (cache) {
        if (cache->geometry != &g)
          throw std::runtime_error("plan cache geometry mismatch");
        auto it = cache->plans.find(q);
        if (it == cache->plans.end())
          cache->plans[q] = std::make_shared<CommunicationPlan>(g, direction);
        else if (it->second->direction != direction)
          throw std::runtime_error("plan cache quadrature mismatch");
        plans.push_back(cache->plans.at(q));
      } else
        plans.push_back(std::make_shared<CommunicationPlan>(g, direction));
      initial_messages.push_back(plans.back()->exchange->messages);
      initial_wait.push_back(plans.back()->exchange->wait_seconds);
      solvers.push_back(
          std::make_unique<DirectionSolver>(*plans.back(), q, b, addresses, owned, result));
      nwaves = std::max(nwaves, plans.back()->waves.size());
    }
    for (size_t wave = 0; wave < nwaves; ++wave) {
      Kokkos::View<BatchDevice *> handles("rt_batch_wave_handles", qs.size());
      auto hh = Kokkos::create_mirror_view(handles);
      int width = 0;
      for (size_t q = 0; q < qs.size(); ++q) {
        auto &s = *solvers[q];
        const auto &geom = s.plan.device;
        BatchDevice d;
        d.kernels = s.kernels.data();
        d.geometry = geom.upstream.data();
        d.quadratic_kernels = geom.quadratic.data();
        d.transverse_weights = s.transverse_weights.data();
        d.trial_weights = s.trial_weights.data();
        d.interpolation_counts = s.interpolation_counts.data();
        d.order = geom.order.data();
        d.offsets = geom.offsets.data();
        d.values = s.values.data();
        d.seed = s.seed.data();
        d.ghost = s.ghost.data();
        d.seamghost = s.seamghost.data();
        d.incoming = s.incoming.data();
        if (wave < geom.wave_blocks.size()) {
          d.blocks = geom.wave_blocks[wave].data();
          d.block_count = geom.wave_blocks[wave].extent(0);
        }
        width = std::max(width, d.block_count);
        hh(q) = d;
      }
      Kokkos::deep_copy(handles, hh);
      wave_handles.push_back(handles);
      wave_width.push_back(width);
    }
  }
  void sweep(const std::vector<std::vector<double>> &seams, int mode,
             const std::vector<bool> &active, LimiterPass limiter = LimiterPass::frozen) {
    const bool update_limiter = limiter == LimiterPass::physical ||
                                limiter == LimiterPass::trial_update;
    const bool use_trial = limiter == LimiterPass::trial_update ||
                           limiter == LimiterPass::trial_frozen;
    Kokkos::Timer transport_timer;
    for (size_t q = 0; q < active.size(); ++q)
      if (active[q])
        ++result.direction_sweeps[angles[q]][mode];
    for (size_t q = 0; q < solvers.size(); ++q) {
      auto &s = *solvers[q];
      Kokkos::deep_copy(s.values, 0);
      Kokkos::deep_copy(s.seed, 0);
      auto hs = Kokkos::create_mirror_view(s.seam_values);
      for (size_t i = 0; i < seams[q].size(); ++i)
        hs(i) = seams[q][i];
      Kokkos::deep_copy(s.seam_values, hs);
      auto input = s.seam_values;
      auto indices = s.plan.device.seam_indices;
      auto seed = s.seed;
      Kokkos::parallel_for(
          "rt_scatter_seam_seed", int(indices.extent(0)),
          KOKKOS_LAMBDA(int i) { seed(indices(i)) = input(i); });
      Kokkos::fence();
      plans[q]->exchange->all_view(s.seed, s.epoch++);
      plans[q]->exchange->receive_into(s.seamghost);
    }
    auto enabled = this->enabled;
    auto he = Kokkos::create_mirror_view(enabled);
    for (size_t q = 0; q < active.size(); ++q)
      he(q) = active[q];
    Kokkos::deep_copy(enabled, he);
    for (size_t wave = 0; wave < wave_handles.size(); ++wave) {
      for (size_t q = 0; q < solvers.size(); ++q) {
        auto &s = *solvers[q];
        plans[q]->exchange->all_view(s.values, s.epoch++);
        plans[q]->exchange->receive_into(s.ghost);
      }
      auto handles = wave_handles[wave];
      int width = wave_width[wave];
      const bool bezier = g.options.formal_scheme == FormalScheme::bezier2;
      Kokkos::Timer kernel_timer;
      Kokkos::parallel_for(
          "rt_sign_direction_block_batch",
          Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0},
                                                 {int(solvers.size()), width}),
          KOKKOS_LAMBDA(int q, int item) {
            auto d = handles(q);
            if (!enabled(q) || item >= d.block_count)
              return;
            int block = d.blocks[item];
            for (int at = d.offsets[block]; at < d.offsets[block + 1]; ++at) {
              int i = d.order[at];
              const auto &s = d.geometry[i];
              if (s.inflow) {
                d.values[i] = mode == 0 ? d.incoming[i] : (mode == 2 ? 1. : 0.);
                continue;
              }
              double iu = 0;
              if (d.quadratic_kernels) {
                const auto &stencil = d.quadratic_kernels[i];
                double sample[9]{};
                gather_transverse_sample(d, stencil, update_limiter, sample);
                auto weights = use_trial ? d.trial_weights : d.transverse_weights;
                if (update_limiter) {
                  InterpolationCounts counters;
                  weights[i] = limited_transverse_weights(sample, stencil.shape, counters);
                  d.interpolation_counts[i] = counters;
                }
                iu = transverse_value(sample, weights[i]);
              } else {
                for (int l = 0; l < s.count; ++l) {
                  auto a = s.links[l];
                  double value =
                      a.donor >= 0
                          ? (a.wrap ? d.seed[a.donor] : d.values[a.donor])
                          : (a.wrap ? d.seamghost[-1 - a.donor]
                                    : d.ghost[-1 - a.donor]);
                  iu += a.weight * value;
                }
              }
              const auto &k = d.kernels[i];
              d.values[i] =
                  mode == 2 ? iu + k.loss * (1 - iu)
                            : k.attenuation * iu +
                                  (mode == 0
                                       ? (bezier ? k.upstream_source_or_emission
                                                 : k.u * k.upstream_source_or_emission + k.d * k.source)
                                       : 0.);
            }
          });
      Kokkos::fence();
      result.kernel_seconds += kernel_timer.seconds();
    }
    result.transport_seconds += transport_timer.seconds();
  }
  std::vector<std::vector<double>> extract() {
    std::vector<std::vector<double>> out;
    for (auto &s : solvers)
      out.push_back(s->extract());
    return out;
  }
  using SeamVectors = std::vector<std::vector<double>>;
  struct SeamState {
    SeamVectors fluctuation;
    std::vector<double> constant;
    SeamVectors physical() const {
      auto values = fluctuation;
      for (size_t q = 0; q < values.size(); ++q)
        for (auto &value : values[q])
          value += constant[q];
      return values;
    }
  };

  void record_seam(const SeamState &seam, const std::vector<bool> &periodic) {
    for (size_t q = 0; q < solvers.size(); ++q)
      if (periodic[q]) {
        const int angle = angles[q];
        result.seam_constants[angle] = seam.constant[q];
        result.seam_fluctuations[angle] = seam.fluctuation[q];
        for (int local : plans[q]->seam_local)
          result.seam_ids[angle].push_back(g.ids[local]);
      }
  }

  SeamState frozen_closure(const std::vector<long long> &totals,
                           const std::vector<bool> &periodic,
                           const std::vector<bool> &all, const SeamVectors &zero,
                           SeamState seam, bool warm_start) {
    const int count = solvers.size();
    auto &x = seam.fluctuation;
    auto &constant = seam.constant;
    std::vector<bool> done(count);
    for (int q = 0; q < count; ++q)
      done[q] = !periodic[q];
    sweep(zero, 0, all);
    auto b = extract();
    sweep(zero, 2, periodic);
    auto loss = extract();
    auto means = [&](const std::vector<std::vector<double>> &v) {
      std::vector<double> local(count), global(count);
      for (int q = 0; q < count; ++q)
        local[q] = std::accumulate(v[q].begin(), v[q].end(), 0.);
      timed_reduce(local.data(), global.data(), count, MPI_DOUBLE, MPI_SUM, g,
                   result);
      for (int q = 0; q < count; ++q)
        global[q] = periodic[q] ? global[q] / totals[q] : 0.;
      return global;
    };
    // Right precondition only the nearly-null constant mode. The loss sweep
    // computes A*1 without subtracting nearly equal intensities. All true
    // residuals below still evaluate the original physical operator.
    auto mean_loss=means(loss);
    result.periodic_preconditioner="constant_mode_right_mean_loss_v1";
    for(int q=0;q<count;++q)if(periodic[q]) {
      result.periodic_mean_losses[angles[q]]=mean_loss[q];
      if(!std::isfinite(mean_loss[q])||mean_loss[q]<=0)
        throw PeriodicFailure("periodic_invalid_constant_preconditioner_loss direction="+
          std::to_string(angles[q]),result);
    }
    auto recenter = [&]() {
      auto mean = means(x);
      for (int q = 0; q < count; ++q) {
        constant[q] += mean[q];
        for (double &v : x[q])
          v -= mean[q];
      }
    };
    auto A = [&](const std::vector<std::vector<double>> &v,
                 const std::vector<bool> &active, bool solution = false) {
      std::vector<double> sum(count), global(count);
      for (int q = 0; q < count; ++q) {
        if (active[q]) {
          if (solvers[q]->calls >= g.options.periodic_max_matvec)
            throw PeriodicFailure("periodic_maxiter direction=" +
                                     std::to_string(angles[q]),result);
          ++solvers[q]->calls;
          result.matvecs[angles[q]]=solvers[q]->calls;
        }
        sum[q] = std::accumulate(v[q].begin(), v[q].end(), 0.);
      }
      timed_reduce(sum.data(), global.data(), count, MPI_DOUBLE, MPI_SUM, g,
                   result);
      auto shifted = v;
      for (int q = 0; q < count; ++q)
        if (periodic[q])
          for (double &t : shifted[q])
            t -= global[q] / totals[q];
      sweep(shifted, 1, active);
      auto mapped = extract();
      auto output = v;
      for (int q = 0; q < count; ++q)
        if(periodic[q]&&active[q])for (size_t i = 0; i < v[q].size(); ++i)
          output[q][i] = shifted[q][i] - mapped[q][i] +
              (solution ? (global[q]/totals[q]+constant[q])*loss[q][i]
                        : (global[q]/totals[q])*(loss[q][i]/mean_loss[q]));
      return output;
    };
    for (int warm = 0; warm_start && warm < 8; ++warm) {
      auto ax = A(x, periodic, true);
      for (int q = 0; q < count; ++q)
        if (periodic[q]) {
          auto residual = b[q];
          for (size_t i = 0; i < residual.size(); ++i)
            residual[i] -= ax[q][i];
          double norm = solvers[q]->maximum(residual);
          double rhsnorm = solvers[q]->maximum(b[q]);
          result.residual_history[angles[q]].push_back(
              {double(solvers[q]->calls), 0.,
               norm /
                   std::max(solvers[q]->maximum(x[q]) + std::abs(constant[q]),
                            solvers[q]->bscale),
               norm / (rhsnorm > 0 ? rhsnorm : solvers[q]->bscale)});
        }
      for (int q = 0; q < count; ++q)
        for (size_t i = 0; i < x[q].size(); ++i)
          x[q][i] += b[q][i] - ax[q][i];
      recenter();
    }
    std::vector<double> rhs_scale(count), xscale(count);
    for (int q = 0; q < count; ++q) {
      rhs_scale[q] = solvers[q]->maximum(b[q]);
      if (rhs_scale[q] == 0)
        rhs_scale[q] = solvers[q]->bscale;
      result.periodic_rhs_scales[angles[q]]=rhs_scale[q];
    }
    const bool limited = g.options.upstream_scheme == UpstreamScheme::limited_quadratic;
    const double tolerance = g.options.periodic_relative_tolerance * (limited ? .01 : 1.);
    const int restart = g.options.periodic_krylov_restart;
    struct Krylov {
      std::vector<std::vector<double>> v;
      std::vector<std::vector<double>> h;
      std::vector<double> cs, sn, rhs;
      explicit Krylov(int width)
          : h(width + 1, std::vector<double>(width)), cs(width), sn(width),
            rhs(width + 1) {}
      int used = 0;
      bool inner = false;
    };
    while (true) {
      std::vector<bool> active(count);
      for (int q = 0; q < count; ++q)
        active[q] = !done[q];
      if (std::none_of(active.begin(), active.end(), [](bool v) { return v; }))
        break;
      auto ax = A(x, active, true);
      std::vector<Krylov> states(count, Krylov(restart));
      for (int q = 0; q < count; ++q)
        if (active[q]) {
          auto &s = *solvers[q];
          auto r = b[q];
          for (size_t i = 0; i < r.size(); ++i)
            r[i] -= ax[q][i];
          double maxr = s.maximum(r);
          result.residual_history[angles[q]].push_back(
              {double(s.calls), 2.,
               maxr /
                   std::max(s.maximum(x[q]) + std::abs(constant[q]), s.bscale),
               maxr / rhs_scale[q]});
          xscale[q] =
              std::max(s.maximum(x[q]) + std::abs(constant[q]), s.bscale);
          result.periodic_I_scales[angles[q]]=xscale[q];
          if (maxr <= tolerance * xscale[q] &&
              maxr <= tolerance * rhs_scale[q]) {
            done[q] = true;
            active[q] = false;
            continue;
          }
          double beta = std::sqrt(s.dot(r, r));
          if (!std::isfinite(beta) || beta == 0)
            throw PeriodicFailure("periodic_numerical_breakdown",result);
          for (double &t : r)
            t /= beta;
          states[q].v.push_back(std::move(r));
          states[q].rhs[0] = beta;
          states[q].inner = true;
        }
      for (int j = 0; j < restart; ++j) {
        std::vector<bool> inner(count);
        std::vector<std::vector<double>> vectors = zero;
        bool any = false;
        for (int q = 0; q < count; ++q) {
          inner[q] = states[q].inner;
          if (inner[q]) {
            vectors[q] = states[q].v[j];
            any = true;
          }
        }
        if (!any)
          break;
        auto outputs = A(vectors, inner);
        for (int q = 0; q < count; ++q)
          if (inner[q]) {
            auto &s = *solvers[q];
            auto &k = states[q];
            auto w = outputs[q];
            for (int pass = 0; pass < 2; ++pass)
              for (int i = 0; i <= j; ++i) {
                double c = s.dot(w, k.v[i]);
                k.h[i][j] += c;
                for (size_t l = 0; l < w.size(); ++l)
                  w[l] -= c * k.v[i][l];
              }
            double raw = std::sqrt(s.dot(w, w));
            k.h[j + 1][j] = raw;
            if (raw > 0) {
              for (double &t : w)
                t /= raw;
              k.v.push_back(std::move(w));
            }
            for (int i = 0; i < j; ++i) {
              double t = k.cs[i] * k.h[i][j] + k.sn[i] * k.h[i + 1][j];
              k.h[i + 1][j] = -k.sn[i] * k.h[i][j] + k.cs[i] * k.h[i + 1][j];
              k.h[i][j] = t;
            }
            double norm = std::hypot(k.h[j][j], k.h[j + 1][j]);
            if (norm == 0)
              throw PeriodicFailure("periodic_singular_krylov",result);
            k.cs[j] = k.h[j][j] / norm;
            k.sn[j] = k.h[j + 1][j] / norm;
            k.h[j][j] = norm;
            k.h[j + 1][j] = 0;
            k.rhs[j + 1] = -k.sn[j] * k.rhs[j];
            k.rhs[j] *= k.cs[j];
            k.used = j + 1;
            result.residual_history[angles[q]].push_back(
                {double(s.calls), 1., std::abs(k.rhs[j + 1]) / xscale[q],
                 std::abs(k.rhs[j + 1]) / rhs_scale[q]});
            if (std::abs(k.rhs[j + 1]) <=
                    tolerance * std::min(xscale[q], rhs_scale[q]) * .1 ||
                raw < 1e-28)
              k.inner = false;
          }
      }
      for (int q = 0; q < count; ++q)
        if (active[q]) {
          auto &k = states[q];
          std::vector<double> y(restart);
          for (int i = k.used - 1; i >= 0; --i) {
            double t = k.rhs[i];
            for (int j = i + 1; j < k.used; ++j)
              t -= k.h[i][j] * y[j];
            y[i] = t / k.h[i][i];
          }
          for (int j = 0; j < k.used; ++j) {
            double localmean =
                       std::accumulate(k.v[j].begin(), k.v[j].end(), 0.),
                   globalmean;
            timed_reduce(&localmean, &globalmean, 1, MPI_DOUBLE, MPI_SUM, g,
                         result);
            globalmean /= totals[q];
            constant[q] += (y[j] * globalmean)/mean_loss[q];
            if(!std::isfinite(constant[q]))
              throw PeriodicFailure("periodic_nonfinite_preconditioned_constant direction="+
                std::to_string(angles[q]),result);
            for (size_t i = 0; i < x[q].size(); ++i)
              x[q][i] += y[j] * (k.v[j][i] - globalmean);
          }
        }
    }
    recenter();
    auto ax = A(x, periodic, true);
    auto physical_seam = seam.physical();
    sweep(physical_seam, 0, all);
    for (int q = 0; q < count; ++q)
      if (periodic[q]) {
        auto &s = *solvers[q];
        auto residual = b[q];
        for (size_t i = 0; i < residual.size(); ++i)
          residual[i] -= ax[q][i];
        double scale = std::max(s.physical_maximum(), s.bscale);
        double norm = s.maximum(residual);
        result.residual_I[angles[q]] = norm / scale;
        result.residual_rhs[angles[q]] = norm / rhs_scale[q];
        result.residual_history[angles[q]].push_back(
            {double(s.calls), 3., norm / scale, norm / rhs_scale[q]});
        auto direct = physical_seam[q];
        auto returned = s.extract();
        for (size_t i = 0; i < direct.size(); ++i)
          direct[i] -= returned[i];
        if (!std::isfinite(norm) || !std::isfinite(scale) || scale <= 0 ||
            !std::isfinite(rhs_scale[q]) || rhs_scale[q] <= 0 ||
            norm > tolerance * scale || norm > tolerance * rhs_scale[q] ||
            s.maximum(direct) > tolerance * scale)
          throw PeriodicFailure("periodic_final_residual direction=" +
                                   std::to_string(angles[q]),result);
        result.matvecs[angles[q]] = s.calls;
      }
    return seam;
  }

  void refresh_frozen_weights(const std::vector<bool> &periodic,
                              const std::vector<double> &relaxation) {
    // At entry the most recent sweep is the complete frozen physical solve.
    // Exchange that field before updating any weights. Wrapped donors keep
    // using the seam seeds from that very solve, including outer support.
    auto handles = wave_handles.front();
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), handles);
    for (size_t q = 0; q < solvers.size(); ++q)
      if (periodic[q]) {
        auto &s = *solvers[q];
        auto &exchange = *plans[q]->exchange;
        exchange.all_view(s.values, s.epoch++);
        exchange.receive_into(s.ghost);
        auto d = h(q);
        const double fraction = relaxation[q];
        Kokkos::parallel_for("rt_refresh_frozen_upstream_weights", int(g.ids.size()),
            KOKKOS_LAMBDA(int i) {
              if (d.geometry[i].inflow)
                return;
              const auto &stencil = d.quadratic_kernels[i];
              double sample[9]{};
              gather_transverse_sample(d, stencil, true, sample);
              InterpolationCounts counts;
              auto next = limited_transverse_weights(sample, stencil.shape, counts);
              if (fraction != 1) {
                const auto prev = d.transverse_weights[i];
                next.x[0] = prev.x[0] + fraction*(next.x[0]-prev.x[0]);
                next.x[1] = prev.x[1] + fraction*(next.x[1]-prev.x[1]);
                next.y = prev.y + fraction*(next.y-prev.y);
              }
              d.transverse_weights[i] = next;
            });
        Kokkos::fence();
      }
  }

  bool evaluate_full_limiter(const std::vector<bool> &periodic,
                             const SeamVectors &zero, const SeamState &seam,
                             int outer) {
    const auto physical_seam = seam.physical();
    sweep(physical_seam, 0, periodic, LimiterPass::trial_update);
    auto direct = extract();
    std::vector<double> scale(solvers.size()), errors(solvers.size());
    for (size_t q = 0; q < solvers.size(); ++q)
      if (periodic[q]) {
        auto &s = *solvers[q];
        scale[q] = std::max(s.physical_maximum(), s.bscale);
        for (size_t i = 0; i < direct[q].size(); ++i)
          direct[q][i] = physical_seam[q][i] - direct[q][i];
        errors[q] = s.maximum(direct[q]);
      }

    // At this trial state only, the freshly recomputed weights reproduce the
    // full nonlinear map. Separate its constant-mode loss in thin rings.
    sweep(zero, 0, periodic, LimiterPass::trial_frozen);
    const auto b = extract();
    sweep(zero, 2, periodic, LimiterPass::trial_frozen);
    const auto loss = extract();
    sweep(seam.fluctuation, 1, periodic, LimiterPass::trial_frozen);
    const auto mapped = extract();
    bool accepted = true;
    const auto tolerance = .1 * g.options.periodic_relative_tolerance;
    for (size_t q = 0; q < solvers.size(); ++q)
      if (periodic[q]) {
        auto &s = *solvers[q];
        const int angle = angles[q];
        auto error = seam.fluctuation[q];
        for (size_t i = 0; i < error.size(); ++i)
          error[i] = error[i] - mapped[q][i] + seam.constant[q]*loss[q][i] - b[q][i];
        const double residual = s.maximum(error);
        const double rhs = s.maximum(b[q]);
        const double rhs_scale = rhs > 0 ? rhs : s.bscale;
        if (!(scale[q] > 0 && rhs_scale > 0 && std::isfinite(scale[q]) &&
              std::isfinite(rhs_scale) && std::isfinite(residual) && std::isfinite(errors[q])))
          throw PeriodicFailure("periodic_nonfinite_limiter_residual direction=" +
                                 std::to_string(angle), result);
        const double direct_over_I = errors[q]/scale[q];
        const double residual_over_I = residual/scale[q];
        const double residual_over_rhs = residual/rhs_scale;
        result.limiter_history[angle].push_back(
            {double(outer), direct_over_I, residual_over_I, residual_over_rhs});
        result.periodic_I_scales[angle] = scale[q];
        result.periodic_rhs_scales[angle] = rhs_scale;
        result.residual_I[angle] = std::max(direct_over_I, residual_over_I);
        result.residual_rhs[angle] = residual_over_rhs;
        accepted = accepted && result.residual_I[angle] <= tolerance &&
                               result.residual_rhs[angle] <= tolerance;
      }
    return accepted;
  }

  void physical() {
    const int count = solvers.size();
    std::vector<long long> local(count), totals(count);
    std::vector<bool> all(count, true), periodic(count);
    SeamVectors zero(count);
    for (int q = 0; q < count; ++q) {
      local[q] = plans[q]->seam_local.size();
      zero[q].resize(local[q]);
    }
    timed_reduce(local.data(), totals.data(), count, MPI_LONG_LONG, MPI_SUM, g, result);
    bool has_periodic = false;
    for (int q = 0; q < count; ++q) {
      periodic[q] = totals[q] > 0;
      has_periodic = has_periodic || periodic[q];
    }
    const bool limited = g.options.upstream_scheme == UpstreamScheme::limited_quadratic;
    if (!has_periodic) {
      sweep(zero, 0, all, limited ? LimiterPass::physical : LimiterPass::frozen);
      return;
    }
    Kokkos::Timer timer;
    for (int q = 0; q < count; ++q)
      if (periodic[q])
        solvers[q]->uniqueness(global_ids);
    SeamState seam{zero, std::vector<double>(count)};
    if (!limited) {
      seam = frozen_closure(totals, periodic, all, zero, std::move(seam), true);
      record_seam(seam, periodic);
    } else {
      bool accepted = false;
      std::vector<double> relaxation(count, 1.);
      std::vector<int> last_relaxation(count);
      for (int outer = 1; outer <= g.options.periodic_max_limiter_updates; ++outer) {
        seam = frozen_closure(totals, periodic, periodic, zero, std::move(seam), outer == 1);
        for (int q = 0; q < count; ++q) {
          const auto &history = result.limiter_history[angles[q]];
          const auto size = history.size();
          if (!periodic[q] || size < 3 || outer - last_relaxation[q] < 4 || relaxation[q] <= .25)
            continue;
          const double current = history.back()[3], previous = history[size-2][3];
          if (current > .1*g.options.periodic_relative_tolerance &&
              current > .8*previous && previous > .8*history[size-3][3]) {
            relaxation[q] *= .5;
            last_relaxation[q] = outer;
          }
        }
        refresh_frozen_weights(periodic, relaxation);
        if (evaluate_full_limiter(periodic, zero, seam, outer)) {
          // Publish centers from the full map. Both checks above used the
          // same seeding and the same current limiter support, including seams.
          sweep(seam.physical(), 0, all, LimiterPass::physical);
          record_seam(seam, periodic);
          accepted = true;
          break;
        }
      }
      if (!accepted)
        throw PeriodicFailure("periodic_limiter_max_updates", result);
    }
    result.closure_seconds += timer.seconds();
  }
};
} // namespace map::rt::distributed
#include "face_transport.hpp"
namespace map::rt::distributed {
inline Results solve(const Geometry &g, Medium &m, const Angles &a,
                     const Boundary &boundary, PlanCache *cache = nullptr) {
  Kokkos::Timer timer;
  std::string error;
  try {
    auto valid = [&](const Field &v) {
      return v.extent(0) == size_t(g.options.packs_per_rank) &&
             v.extent(1) == size_t(g.slots) &&
             v.extent(2) == size_t(g.capacity);
    };
    if (!valid(m.temperature) || !valid(m.chi) || !valid(m.source) ||
        boundary.incoming.extent(0) != size_t(a.size()) ||
        boundary.incoming.extent(1) != size_t(g.options.packs_per_rank) ||
        boundary.incoming.extent(2) != size_t(g.slots) ||
        boundary.incoming.extent(3) != size_t(g.capacity))
      throw std::runtime_error("distributed field View shape mismatch");
    if (a.size() < 1 || a.direction.extent(0) != a.weight.extent(0) ||
        a.direction.extent(1) != 3)
      throw std::runtime_error("angle View shape mismatch");
    validate_angles(a);
  } catch (const std::exception &e) {
    error = e.what();
  }
  coordinated(g.comm, error);
  if (cache && cache->geometry == &g && cache->addresses.extent(0) != g.ids.size())
    cache->addresses = owned_addresses(g);
  const auto addresses = cache && cache->geometry == &g ? cache->addresses : owned_addresses(g);
  auto temperature = m.temperature, chi = m.chi, source = m.source;
  auto bc = boundary.incoming;
  int nangle = a.size();
  int invalid = 0;
  Kokkos::parallel_reduce(
      "rt_validate_medium_and_source", int(g.ids.size()),
      KOKKOS_LAMBDA(int i, int &bad) {
        int p = addresses(i, 0), b = addresses(i, 1), node = addresses(i, 2);
        double t = temperature(p, b, node), c = chi(p, b, node);
        double B = sigma_sb / pi * t * t * t * t;
        if (!Kokkos::isfinite(t) || t <= 0 || !Kokkos::isfinite(c) || c < 0 ||
            !Kokkos::isfinite(B) || B <= 0)
          ++bad;
        source(p, b, node) = B;
        for (int q = 0; q < nangle; ++q)
          if (!Kokkos::isfinite(bc(q, p, b, node)) || bc(q, p, b, node) < 0)
            ++bad;
      },
      invalid);
  Kokkos::fence();
  coordinated(g.comm, invalid ? "ranklocal_invalid_medium_or_boundary" : "");
  unsigned long long anglehash = 1469598103934665603ULL;
  auto directions_host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.direction);
  auto weights_host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.weight);
  for (int q = 0; q < a.size(); ++q) {
    for (int d = 0; d < 3; ++d)
      anglehash = mix(anglehash, directions_host(q, d));
    anglehash = mix(anglehash, weights_host(q));
  }
  consistent(g.comm, anglehash, "RT quadrature");
  error.clear();
  unsigned long long cachehash = cache ? 1 : 0;
  if (cache) {
    if (cache->geometry != &g)
      error = "plan cache geometry mismatch";
    for (const auto &entry : cache->plans) {
      cachehash = mix(cachehash, entry.first);
      if (entry.first < 0 || entry.first >= a.size()) {
        error = "plan cache quadrature mismatch";
        continue;
      }
      for (int d = 0; d < 3; ++d)
        if (entry.second->direction[d] != directions_host(entry.first, d))
          error = "plan cache quadrature mismatch";
    }
  }
  coordinated(g.comm, error);
  consistent(g.comm, cachehash, "RT cache usage");
  if (cache && cache->global_ids.extent(0) != g.ids.size())
    cache->global_ids = owned_ids(g);
  const auto ids = cache ? cache->global_ids : owned_ids(g);
  const StageMaterial stage_material(m, addresses);
  Results result(g, a.size());
  std::shared_ptr<FacePlan> face_plan;
  if (g.options.shared_face_heating) {
    if (cache && cache->faces)
      face_plan = cache->faces;
    else {
      face_plan = std::make_shared<FacePlan>(g, a);
      if (cache)
        cache->faces = face_plan;
    }
    face_plan->initialize(m, a, result);
  }
  auto hn =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.direction);
  auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.weight);
  result.initialization_seconds = timer.seconds();
  timer.reset();
  // Stable sign grouping retains the original angle index in stored output.
  std::vector<int> qorder(a.size());
  std::iota(qorder.begin(), qorder.end(), 0);
  auto sign = [&](int q) {
    int mask = 0;
    for (int d = 0; d < dimensions; ++d)
      if (hn(q, d) > 0)
        mask |= 1 << d;
    return mask;
  };
  std::stable_sort(qorder.begin(), qorder.end(),
                   [&](int x, int y) { return sign(x) < sign(y); });
  for (size_t begin = 0; begin < qorder.size();) {
    size_t end = begin;
    while (end < qorder.size() &&
           end - begin < size_t(g.options.angle_batch_size) &&
           sign(qorder[end]) == sign(qorder[begin]))
      ++end;
    std::vector<int> qs(qorder.begin() + begin, qorder.begin() + end);
    Kokkos::Timer center_batch_timer;
    BatchSolver batch(g, m, boundary, result, qs, a.direction, cache, addresses, &stage_material, ids);
    batch.physical();
    auto handles = batch.wave_handles.front();
    int invalid = 0;
    int batch_count = qs.size();
    Kokkos::parallel_reduce(
        "rt_validate_physical_batch", int(g.ids.size()),
        KOKKOS_LAMBDA(int i, int &bad) {
          for (int q = 0; q < batch_count; ++q) {
            double value = handles(q).values[i];
            if (!Kokkos::isfinite(value) || value < 0)
              ++bad;
          }
        },
        invalid);
    Kokkos::fence();
    coordinated(g.comm,
                invalid ? "nonfinite_or_negative_physical_intensity" : "");
    Kokkos::View<int *> angles("rt_batch_angle_ids", qs.size());
    auto hq = Kokkos::create_mirror_view(angles);
    for (size_t q = 0; q < qs.size(); ++q)
      hq(q) = qs[q];
    Kokkos::deep_copy(angles, hq);
    auto I = result.intensity;
    auto J = result.J;
    auto F = result.F;
    auto weights = a.weight;
    auto directions = a.direction;
    int count = qs.size();
    bool full = g.options.output_intensity;
    Kokkos::parallel_for(
        "rt_batch_accumulate_moments", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
          int p = addresses(i, 0), b = addresses(i, 1), node = addresses(i, 2);
          for (int q = 0; q < count; ++q) {
            int angle = angles(q);
            double value = handles(q).values[i];
            I(full ? angle : q, p, b, node) = value;
            double wi = weights(angle) * value;
            J(p, b, node) += wi / (4 * pi);
            for (int d = 0; d < 3; ++d)
              F(p, b, node, d) += wi * directions(angle, d);
          }
        });
    Kokkos::fence();
    for (size_t q = 0; q < batch.plans.size(); ++q) {
      if (g.options.upstream_scheme == UpstreamScheme::limited_quadratic)
        result.center_interpolation[qs[q]] =
            sum_interpolation_counts(batch.solvers[q]->interpolation_counts);
      result.messages +=
          batch.plans[q]->exchange->messages - batch.initial_messages[q];
      result.wait_seconds +=
          batch.plans[q]->exchange->wait_seconds - batch.initial_wait[q];
    }
    result.center_sweep_seconds += center_batch_timer.seconds();
    if (face_plan)
      for (size_t q = 0; q < batch.plans.size(); ++q)
        face_plan->accumulate(qs[q], batch.solvers[q]->values, a, result);
    begin = end;
  }
  result.sweep_seconds = timer.seconds();
  auto Qabs = result.Qabs;
  auto J = result.J;
  Kokkos::parallel_for(
      "rt_heating", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
        int p = addresses(i, 0), b = addresses(i, 1), node = addresses(i, 2);
        Qabs(p, b, node) =
            4 * pi * chi(p, b, node) * (J(p, b, node) - source(p, b, node));
      });
  Kokkos::fence();
  auto center_flux = cache ? cache->center_flux : nullptr;
  if (!center_flux) {
    center_flux = std::make_shared<CenterFluxPlan>(g);
    if (cache)
      cache->center_flux = center_flux;
  }
  center_flux->divergence(addresses, result);
  auto Qdiv = result.Qdiv;
  auto F = result.F;
  if (face_plan)
    face_plan->finish(m, result);
  bool validate_faces = g.options.shared_face_heating;
  auto qface_final = result.Qface, qrad_final = result.Qrad;
  int terminal_invalid = 0;
  Kokkos::parallel_reduce(
      "rt_validate_final_moments", int(g.ids.size()),
      KOKKOS_LAMBDA(int i, int &bad) {
        int p = addresses(i, 0), b = addresses(i, 1), node = addresses(i, 2);
        if (!Kokkos::isfinite(J(p, b, node)) ||
            !Kokkos::isfinite(Qabs(p, b, node)) ||
            !Kokkos::isfinite(Qdiv(p, b, node)))
          ++bad;
        if (validate_faces && (!Kokkos::isfinite(qface_final(p, b, node)) ||
                               !Kokkos::isfinite(qrad_final(p, b, node))))
          ++bad;
        for (int d = 0; d < 3; ++d)
          if (!Kokkos::isfinite(F(p, b, node, d)))
            ++bad;
      },
      terminal_invalid);
  Kokkos::fence();
  coordinated(g.comm, terminal_invalid ? "nonfinite_final_moments" : "");
  return result;
}
} // namespace map::rt::distributed
