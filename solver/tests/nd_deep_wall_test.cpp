#include "nd/deep_background.hpp"
#include "nd/deep_forcing.hpp"
#include "nd/exchange.hpp"
#include "nd/numerics.hpp"
#include "nd_shared_faces.hpp"

#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {
using namespace map;
using namespace map::nd;

constexpr int z = Grid::vertical;
constexpr double pi = 3.14159265358979323846;

int periodic(int i, int n) { return (i % n + n) % n; }

template <class View>
decltype(auto) stored(const View &view, int b, int v, const int *x) {
  return view(b, v, x[2] + G, x[1] + G, x[0] + G);
}

template <class View>
decltype(auto) unpadded(const View &view, int b, int v, const int *x) {
  return view(b, v, x[2], x[1], x[0]);
}

// B = curl(A) on the native face lattice. A has zero amplitude at the
// bottom and stationary vertical envelope at the top.
double potential(int a, int i, int j, int k, const Grid &g) {
  const double x = 2 * pi * periodic(i, g.global[0]) / g.global[0];
  const double y = 2 * pi * periodic(j, g.global[1]) / g.global[1];
  const double envelope = std::sin(.5 * pi * k / g.global[z]);
  return envelope * (a == 0 ? .018 * std::sin(y) * (1 + .2 * std::cos(x))
                             : .027 * std::sin(x) * (1 + .3 * std::cos(y)));
}

double field(int a, int i, int j, int k, const Grid &g, double field_scale) {
  if (!field_scale)
    return 0.;
  if (a == 0)
    return -field_scale * (potential(1, i, j, k + 1, g) - potential(1, i, j, k, g)) / g.dx[z];
  if (a == 1)
    return field_scale * (potential(0, i, j, k + 1, g) - potential(0, i, j, k, g)) / g.dx[z];
  return field_scale * ((potential(1, i + 1, j, k, g) - potential(1, i, j, k, g)) / g.dx[0] -
                        (potential(0, i, j + 1, k, g) - potential(0, i, j, k, g)) / g.dx[1]);
}

double speed_tangent(int a, int i, int j, const Grid &g) {
  const double x = 2 * pi * (periodic(i, g.global[0]) + .5) / g.global[0];
  const double y = 2 * pi * (periodic(j, g.global[1]) + .5) / g.global[1];
  return a == 0 ? .11 + .03 * std::cos(y) : .063 + .02 * std::sin(x);
}

double pressure_ratio(int i, int j, int k, const Grid &g) {
  const double x = 2 * pi * (periodic(i, g.global[0]) + .5) / g.global[0];
  const double y = 2 * pi * (periodic(j, g.global[1]) + .5) / g.global[1];
  return 1 + .025 * std::cos(x + y) * (1. + .4 * k / g.global[z]);
}

template <class Ref>
Q conserved(int i, int j, int k, const Grid &g, const Ref &reference,
            double field_scale) {
  Q q;
  q[RHO] = reference(k).rho * (1.02 - .02 * pressure_ratio(i, j, k, g));
  const double velocity[3] = {
      speed_tangent(0, i, j, g), speed_tangent(1, i, j, g),
      // A static normal trace at the bottom isolates its magnetic pressure.
      k == 0 ? 0. : .02 * std::sin(2 * pi * (k + .5) / g.global[z])};
  q[EN] = reference(k).pressure * pressure_ratio(i, j, k, g) / (g.gamma - 1.);
  for (int a = 0; a < D; ++a) {
    q[MOM + a] = q[RHO] * velocity[a];
    int upper[3] = {i, j, k};
    ++upper[a];
    const double b = .5 * (field(a, i, j, k, g, field_scale) +
                           field(a, upper[0], upper[1], upper[2], g, field_scale));
    q[EN] += .5 * (q[RHO] * velocity[a] * velocity[a] + b * b);
  }
  return q;
}

template <class F>
void points(const Pack &pack, const int *lo, const int *shape, F f) {
  for (const auto &b : pack.blocks)
    for (int t = 0; t < shape[0] * shape[1] * shape[2]; ++t) {
      int local[3], global[3];
      coord(t, shape, local);
      for (int a = 0; a < D; ++a) {
        local[a] += lo[a];
        global[a] = b.start[a] + local[a];
      }
      f(b.slot, local, global);
    }
}

void observe(double &error, double actual, double expected) {
  error = std::max(error, std::isfinite(actual) ? std::abs(actual - expected)
                                                : std::numeric_limits<double>::infinity());
}

// Exercise the physical edge at both horizontal periodic seams. Every
// duplicate is compared independently before the owner copies can hide it.
double top_transport(int a, int i, int j, const Grid &g, double field_scale) {
  return speed_tangent(a, i, j, g) * field(z, i, j, g.global[z], g, field_scale);
}

struct Checks {
  double ghost = 0., magnetic_ghost = 0., stress = 0., wall_flux = 0., auxiliary = 0.;
  double edge_before = 0., edge_after = 0., edge_duplicates = 0.;
  double predictor = 0., bottom_b = 0., top_change = 0., top_net = 0.;
  double bottom_tangent_min = std::numeric_limits<double>::infinity();
};

void inspect_operator(Mesh &m, Checks &check, double field_scale, bool initial,
                      bool after_share) {
  const auto g = m.g;
  const int nx = g.global[0], ny = g.global[1];
  const int lo[3] = {0, 0, 0};
  const int faces[3] = {g.n[0], g.n[1], g.n[z] + 1};
  const auto refs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, g.solar_faces);
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> low(4 * nx * ny, inf), high(low.size(), -inf);
  for (const auto &pack : m.packs) {
    const auto flux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.f[z]);
    points(pack, lo, faces, [&](int b, const int *l, const int *w) {
      if (w[z] != 0 && w[z] != g.global[z])
        return;
      for (const int v : {RHO, EN, MOM, MOM + 1})
        observe(check.wall_flux, unpadded(flux, b, v, l), 0.);
      if (initial && w[z] == 0) {
        const int i = w[0], j = w[1];
        const double bx = .5 * (field(0, i, j, 0, g, field_scale) +
                                field(0, i + 1, j, 0, g, field_scale));
        const double by = .5 * (field(1, i, j, 0, g, field_scale) +
                                field(1, i, j + 1, 0, g, field_scale));
        const double expected = refs(0).pressure * pressure_ratio(i, j, 0, g) +
                                .5 * (bx * bx + by * by);
        observe(check.stress, unpadded(flux, b, MOM + z, l), expected);
      }
    });
    if (!g.magnetic)
      continue;
    if (initial && !after_share) {
      const auto aux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.aux[z]);
      for (int a = 0; a < z; ++a) {
        int origin[3] = {0, 0, 0}, strip[3] = {faces[0], faces[1], faces[z]};
        origin[a] = -1;
        strip[a] += 2;
        points(pack, origin, strip, [&](int b, const int *l, const int *w) {
          if (w[z] != 0 && w[z] != g.global[z])
            return;
          const double expected = w[z] == 0 ? 0. : -top_transport(a, w[0], w[1], g, field_scale);
          observe(check.auxiliary, stored(aux, b, ct_slot(z, a), l), expected);
        });
      }
    }
    for (int e = 0; e < z; ++e) {
      const auto edges = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.e[e]);
      const int tangent = 1 - e;
      int shape[3] = {faces[0], faces[1], faces[z]};
      ++shape[tangent];
      points(pack, lo, shape, [&](int b, const int *l, const int *w) {
        const bool top = w[z] == g.global[z];
        if (!top && w[z] != 0)
          return;
        const int i = w[0], j = w[1];
        const double emf = unpadded(edges, b, 0, l);
        if (!top || initial) {
          const double expected = top ? -.5 * eps(z, tangent, e) *
              (-top_transport(tangent, i - (tangent == 0), j - (tangent == 1), g, field_scale) -
                top_transport(tangent, i, j, g, field_scale)) : 0.;
          observe(after_share ? check.edge_after : check.edge_before, emf, expected);
        }
        const int index = ((top * z + e) * ny + periodic(j, ny)) * nx + periodic(i, nx);
        low[index] = std::min(low[index], emf);
        high[index] = std::max(high[index], emf);
      });
    }
  }
  if (g.magnetic) {
    MPI_Allreduce(MPI_IN_PLACE, low.data(), low.size(), MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, high.data(), high.size(), MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    for (size_t i = 0; i < low.size(); ++i)
      observe(check.edge_duplicates, high[i], low[i]);
  }
}

void inspect_field(Mesh &m, int state, Checks &check, double field_scale,
                   bool predictor, double dt) {
  if (!m.g.magnetic)
    return;
  const auto g = m.g;
  const int lo[3] = {0, 0, 0};
  const int shape[3] = {g.n[0], g.n[1], g.n[z] + 1};
  double top_net = 0., bottom_tangent = 0.;
  for (const auto &pack : m.packs) {
    const auto bz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.b[state][z]);
    points(pack, lo, shape, [&](int b, const int *l, const int *w) {
      const double value = stored(bz, b, 0, l);
      if (w[z] == 0)
        observe(check.bottom_b, value, 0.);
      if (w[z] != g.global[z])
        return;
      const int i = w[0], j = w[1];
      const double prior = field(z, i, j, w[z], g, field_scale);
      top_net += value * g.dx[0] * g.dx[1];
      observe(check.top_change, value, prior);
      if (predictor) {
        const double transport =
            (top_transport(0, i + 1, j, g, field_scale) - top_transport(0, i - 1, j, g, field_scale)) / (2 * g.dx[0]) +
            (top_transport(1, i, j + 1, g, field_scale) - top_transport(1, i, j - 1, g, field_scale)) / (2 * g.dx[1]);
        observe(check.predictor, value, prior - dt * transport);
      }
    });
    for (int a = 0; a < z; ++a) {
      const auto bt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.b[state][a]);
      int tangential_faces[3] = {g.n[0], g.n[1], g.n[z]};
      ++tangential_faces[a];
      points(pack, lo, tangential_faces, [&](int b, const int *l, const int *w) {
        if (w[z] == 0)
          bottom_tangent = std::max(bottom_tangent, std::abs(stored(bt, b, 0, l)));
      });
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &top_net, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &bottom_tangent, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  observe(check.top_net, top_net, 0.);
  check.bottom_tangent_min = std::min(check.bottom_tangent_min, bottom_tangent);
}

std::string state_hash(const Mesh &m) {
  const auto g = m.g;
  const int area = g.global[0] * g.global[1], cells = area * g.global[z];
  const int lo[3] = {0, 0, 0};
  const int variables = NE + (g.magnetic ? D : 0);
  std::vector<uint64_t> bits(cells * variables + (g.magnetic ? area : 0));
  auto store = [&](int i, double value) {
    static_assert(sizeof(value) == sizeof(bits[i]));
    std::memcpy(&bits[i], &value, sizeof(value));
  };
  for (const auto &pack : m.packs) {
    const auto u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.u[0]);
    std::array<std::decay_t<decltype(u)>, D> bfaces;
    if (g.magnetic)
      for (int a = 0; a < D; ++a)
        bfaces[a] = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.b[0][a]);
    points(pack, lo, g.n, [&](int b, const int *l, const int *w) {
      const int column = w[1] * g.global[0] + w[0];
      const int i = (w[z] * area + column) * variables;
      for (int v = 0; v < NE; ++v)
        store(i + v, stored(u, b, v, l));
      if (g.magnetic) {
        for (int a = 0; a < D; ++a)
          store(i + NE + a, stored(bfaces[a], b, 0, l));
        if (w[z] == g.global[z] - 1) {
          const int top[3] = {l[0], l[1], l[z] + 1};
          store(cells * variables + column, stored(bfaces[z], b, 0, top));
        }
      }
    });
  }
  // Each cell and each unique face contributes one native bit pattern.
  std::vector<uint64_t> global(m.rank == 0 ? bits.size() : 0);
  MPI_Reduce(bits.data(), global.data(), bits.size(), MPI_UINT64_T, MPI_BOR, 0, MPI_COMM_WORLD);
  Sha256 sha;
  sha.update(reinterpret_cast<const char *>(global.data()), global.size() * sizeof(global[0]));
  return sha.finish();
}

int run(const char *physics, const char *ct, double field_scale, bool fine,
        std::vector<double> *zero_field_mhd = nullptr) {
  Config c;
  c.problem = "deep_convection";
  c.physics = physics;
  c.riemann = c.physics == "ideal_mhd" ? "hlld_general" : "hllc_general";
  c.ct = ct;
  c.bcz = "closed";
  c.nx = c.ny = fine ? 48 : 24;
  c.nz = fine ? 32 : 16;
  c.bx = c.by = c.bz = c.nz / 2;
  c.zmax = Config::deep_depth;
  c.packs = 2;
  Mesh m(c);
  const auto refs = initialize_deep_reference(m);
  initialize_deep_forcing(m);
  const auto g = m.g;
  const int lo[3] = {0, 0, 0}, ghost_lo[3] = {-G, -G, -G};
  int ghosts[3] = {g.n[0] + 2 * G, g.n[1] + 2 * G, g.n[z] + 2 * G};
  Checks check;
  for (const auto &pack : m.packs) {
    auto u = Kokkos::create_mirror_view(pack.d.u[0]);
    points(pack, lo, g.n, [&](int b, const int *l, const int *w) {
      const Q q = conserved(w[0], w[1], w[z], g, refs, field_scale);
      for (int v = 0; v < NE; ++v)
        stored(u, b, v, l) = q[v];
    });
    Kokkos::deep_copy(pack.d.u[0], u);
    if (g.magnetic)
      for (int a = 0; a < D; ++a) {
        auto bface = Kokkos::create_mirror_view(pack.d.b[0][a]);
        int shape[3] = {g.n[0], g.n[1], g.n[z]};
        ++shape[a];
        points(pack, lo, shape, [&](int b, const int *l, const int *w) {
          stored(bface, b, 0, l) = field(a, w[0], w[1], w[z], g, field_scale);
        });
        Kokkos::deep_copy(pack.d.b[0][a], bface);
      }
  }
  Exchange halo(m, true), shared(m, false);
  halo.fill(0);
  for (const auto &pack : m.packs) {
    const auto u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.u[0]);
    points(pack, ghost_lo, ghosts, [&](int b, const int *l, const int *w) {
      const bool below = w[z] < 0, above = w[z] >= g.global[z];
      const int mirror = below ? -w[z] - 1 : above ? 2 * g.global[z] - w[z] - 1 : w[z];
      const auto q = conserved(w[0], w[1], mirror, g, refs, field_scale);
      for (int v = 0; v < NE; ++v)
        observe(check.ghost, stored(u, b, v, l), v == MOM + z && (below || above) ? -q[v] : q[v]);
    });
    if (g.magnetic)
      for (int a = 0; a < D; ++a) {
        const auto bface = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.b[0][a]);
        int shape[3] = {ghosts[0], ghosts[1], ghosts[z]};
        ++shape[a];
        points(pack, ghost_lo, shape, [&](int b, const int *l, const int *w) {
          const int stagger = a == z ? 0 : 1;
          const bool below = w[z] < 0, above = w[z] > g.global[z] - stagger;
          const int mirror = below ? -w[z] - stagger : above ? 2 * g.global[z] - w[z] - stagger : w[z];
          const double sign = (below && a == z) || (above && a != z) ? -1. : 1.;
          observe(check.magnetic_ghost, stored(bface, b, 0, l), sign * field(a, w[0], w[1], mirror, g, field_scale));
        });
      }
  }

  int remote_wall_edges[2]{};
  auto receives = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, shared.rmap);
  if (g.magnetic)
    for (size_t i = 0; i < receives.extent(0); ++i) {
      const auto dst = receives(i);
      const int height = m.packs[dst.pack].blocks[dst.block].start[z] + dst.x[z];
      if (dst.field >= 20 && dst.field < 20 + z && (height == 0 || height == g.global[z]))
        ++remote_wall_edges[height == g.global[z]];
    }
  MPI_Allreduce(MPI_IN_PLACE, remote_wall_edges, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

  const auto start = statistics(m, 0);
  const double dt = .12 / start.lambda;
  inspect_field(m, 0, check, field_scale, false, dt);
  Kokkos::View<long long *> flags("deep_wall_operator_flags", 7);
  Kokkos::deep_copy(flags, 0LL);
  double div = start.div;
  double face_gap = g.magnetic ? test::shared_face_gap(m, 0) : 0.;
  double weak_div = normalized_weak_field_div(start, g);
  long long invalid = start.invalid;
  for (int step = 0; step < 4; ++step) {
    for (int stage = 0; stage < 2; ++stage) {
      const bool initial = step == 0 && stage == 0;
      for (const auto &pack : m.packs) {
        reconstruct(pack.d, stage, g, false);
        face_flux(pack.d, stage, g, false, flags);
        edges(pack.d, stage, g, false, flags);
      }
      inspect_operator(m, check, field_scale, initial, false);
      shared.fill(stage);
      inspect_operator(m, check, field_scale, initial, true);
      for (const auto &pack : m.packs)
        update(pack.d, stage, g, dt);
      if (g.magnetic)
        face_gap = std::max(face_gap, test::shared_face_gap(m, stage + 1));
      halo.fill(stage + 1);
      inspect_field(m, stage + 1, check, field_scale, initial, dt);
      const auto state = statistics(m, stage + 1);
      div = std::max(div, state.div);
      weak_div = std::max(weak_div, normalized_weak_field_div(state, g));
      invalid += state.invalid;
    }
    m.commit();
  }
  const auto end = statistics(m, 0);
  double euler_mhd_difference = 0.;
  if (zero_field_mhd) {
    size_t next = 0;
    for (const auto &pack : m.packs) {
      const auto u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.u[0]);
      points(pack, lo, g.n, [&](int b, const int *l, const int *) {
        for (int v = 0; v < NE; ++v) {
          const double value = stored(u, b, v, l);
          if (g.magnetic)
            zero_field_mhd->push_back(value);
          else
            observe(euler_mhd_difference, value, zero_field_mhd->at(next++));
        }
      });
    }
    MPI_Allreduce(MPI_IN_PLACE, &euler_mhd_difference, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  }
  const auto local_flags = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flags);
  long long flux_bad = local_flags(1);
  MPI_Allreduce(MPI_IN_PLACE, &flux_bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  double errors[] = {check.ghost, check.stress, check.wall_flux, check.auxiliary,
      check.edge_before, check.edge_after, check.edge_duplicates, check.predictor,
      check.bottom_b, check.top_change, check.top_net, check.magnetic_ghost};
  MPI_Allreduce(MPI_IN_PLACE, errors, sizeof(errors) / sizeof(*errors),
                MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  auto worst_div = start;
  worst_div.div = div;
  const double relative_div = normalized_weak_field_div(worst_div, g);
  const double field_norm = start.bface_max > 0. ? start.bface_max : 1.;
  const double relative_face_gap = face_gap / field_norm;
  const double relative_ghost = errors[11] / field_norm;
  const double relative_top_flux = errors[10] / (field_norm * c.dx() * c.dy() * c.nx * c.ny);
  const double mass_drift = std::abs((end.sum[RHO] - start.sum[RHO]) / start.sum[RHO]);
  const auto digest = state_hash(m);
  if (m.rank == 0)
    std::cout << std::setprecision(12) << physics << ' ' << ct << " field_scale=" << field_scale
              << " grid=" << c.nx << 'x' << c.ny << 'x' << c.nz << " ranks=" << m.size
              << " remote_lower_edges=" << remote_wall_edges[0]
              << " remote_upper_edges=" << remote_wall_edges[1] << " steps=4 dt=" << dt
              << " ghost_error=" << errors[0] << " stress_error=" << errors[1]
              << " wall_mass_tangential_momentum_energy_flux_max=" << errors[2]
              << " aux_error=" << errors[3] << " emf_before_error=" << errors[4]
              << " emf_after_error=" << errors[5] << " duplicate_emf_gap=" << errors[6]
              << " top_predictor_error=" << errors[7] << " bottom_bz_max=" << errors[8]
              << " smallest_bottom_tangential_peak=" << (g.magnetic ? check.bottom_tangent_min : 0.)
              << " max_top_bz_change=" << errors[9] << " abs_top_flux_max=" << errors[10]
              << " relative_divergence=" << relative_div
              << " current_field_relative_divergence=" << weak_div
              << " relative_shared_face_gap=" << relative_face_gap
              << " relative_magnetic_ghost_error=" << relative_ghost
              << " relative_top_net_flux=" << relative_top_flux
              << " mass_drift=" << mass_drift
              << " euler_zero_field_mhd_difference=" << euler_mhd_difference
              << " bmax=" << end.bmax << " invalid=" << invalid + flux_bad
              << " state_sha256=" << digest << '\n';
  return invalid != 0 || flux_bad != 0 || errors[0] > 1e-14 || errors[1] > 1e-13 ||
      errors[2] != 0. || errors[3] > 1e-14 || errors[4] > 1e-14 || errors[5] > 1e-14 ||
      errors[6] > 1e-14 || errors[7] > 1e-14 || errors[8] != 0. || errors[10] > 1e-14 ||
      relative_div > 1e-12 || weak_div > 1e-12 || relative_face_gap > 1e-13 ||
      relative_ghost > 1e-13 || relative_top_flux > 1e-13 ||
      (errors[3] + errors[4] + errors[5] + errors[6] + errors[7]) / field_norm > 1e-12 || mass_drift > 1e-13 || euler_mhd_difference > 1e-13 ||
      (field_scale ? (errors[9] <= 1e-5 * field_scale || check.bottom_tangent_min <= 1e-3 * field_scale)
                  : (end.bmax != 0. || errors[9] != 0.)) ||
      (m.size == 4 && g.magnetic && (remote_wall_edges[0] == 0 || remote_wall_edges[1] == 0));
}
} // namespace

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  const bool fine = argc > 1 && std::string(argv[1]) == "--fine";
  int bad = run("ideal_mhd", "uct_hll", 1., fine);
  bad |= run("ideal_mhd", "uct_contact", 1., fine)
              | run("ideal_mhd", "uct_hll", 1.e-8, fine)
              | run("ideal_mhd", "uct_contact", 1.e-8, fine);
  std::vector<double> zero_field_mhd;
  bad |= run("ideal_mhd", "uct_hll", 0., fine, &zero_field_mhd);
  bad |= run("euler", "uct_hll", 0., fine, &zero_field_mhd);
  Kokkos::finalize();
  MPI_Finalize();
  return bad;
}
