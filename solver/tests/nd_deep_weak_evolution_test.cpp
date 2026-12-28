#include "nd/exchange.hpp"
#include "nd/numerics.hpp"
#include "nd_shared_faces.hpp"

#include <array>
#include <iomanip>
#include <iostream>

namespace {
using namespace map;
using namespace map::nd;

constexpr double tau = 6.2831853071795864769;
constexpr double loop_amplitude = 1.e-7;
constexpr double loop_radius = .3;
constexpr double ux = .2, uy = .1;

KOKKOS_INLINE_FUNCTION double wrap_center(double x, double length) {
  return x - length * Kokkos::floor(x / length + .5);
}

KOKKOS_INLINE_FUNCTION double potential(double x, double y, double t) {
  x = wrap_center(x - ux * t, 2.);
  y = wrap_center(y - uy * t, 1.);
  return loop_amplitude * maxd(0., loop_radius - Kokkos::sqrt(x * x + y * y));
}

struct Setup {
  int axis;
  double b0, amplitude;
  KOKKOS_INLINE_FUNCTION double face(const Grid &g, int a, const int *w,
                                      double time) const {
    if (axis < 0) {
      const double x = g.lo[0] + w[0] * g.dx[0], y = g.lo[1] + w[1] * g.dx[1];
      if (a == 0)
        return (potential(x, y + g.dx[1], time) - potential(x, y, time)) / g.dx[1];
      if (a == 1)
        return -(potential(x + g.dx[0], y, time) - potential(x, y, time)) / g.dx[0];
      return 0.;
    }
    if (a == axis)
      return b0;
    const double x = (w[axis] % g.global[axis] + .5) * g.dx[axis];
    const double phase = tau * (x - b0 * time);
    // Exact face averages along the propagation direction.
    const double half_phase = .5 * tau * g.dx[axis];
    const double cell_amplitude = amplitude * Kokkos::sin(half_phase) / half_phase;
    return cell_amplitude * (a == (axis + 1) % D ? Kokkos::cos(phase) : Kokkos::sin(phase));
  }
  KOKKOS_INLINE_FUNCTION double center(const Grid &g, int a, const int *w,
                                        double time) const {
    int next[3] = {w[0], w[1], w[2]};
    ++next[a];
    return .5 * (face(g, a, w, time) + face(g, a, next, time));
  }
};

void initialize(Mesh &mesh, const Setup initial) {
  const auto g = mesh.g;
  for (const auto &pack : mesh.packs) {
    const auto p = pack.d;
    for (int a = 0; a < D; ++a) {
      Kokkos::Array<int, 3> shape{g.n[0], g.n[1], g.n[2]};
      ++shape[a];
      const int count = shape[0] * shape[1] * shape[2];
      Kokkos::parallel_for("weak_test_initial_faces", p.count * count, KOKKOS_LAMBDA(int t) {
        const int b = t / count;
        int x[3], w[3];
        coord(t % count, shape.data(), x);
        for (int d = 0; d < D; ++d)
          w[d] = p.starts(b, d) + x[d];
        at(p.b[0][a], b, 0, x) = initial.face(g, a, w, 0.);
      });
    }
    Kokkos::parallel_for("weak_test_initial_cells", p.count * g.cells(), KOKKOS_LAMBDA(int t) {
      const int b = t / g.cells();
      int x[3], w[3];
      coord(t % g.cells(), g.n, x);
      for (int d = 0; d < D; ++d)
        w[d] = p.starts(b, d) + x[d];
      Q q;
      q[RHO] = 1.;
      q[EN] = 1.;
      for (int a = 0; a < D; ++a) {
        q[QB + a] = initial.center(g, a, w, 0.);
        if (initial.axis < 0)
          q[MOM + a] = a == 0 ? ux : (a == 1 ? uy : 0.);
        else
          q[MOM + a] = a == initial.axis ? 0. : -q[QB + a];
      }
      const Q u = conserved(q, g.eos, true);
      for (int n = 0; n < NE; ++n)
        at(p.u[0], b, n, x) = u[n];
    });
  }
}

struct Metrics {
  double error_l2, energy_ratio, outside_fraction, forbidden_component;
  double amplitude_ratio, phase, velocity_amplitude_ratio, velocity_phase, compressibility;
  double transverse_kinetic_to_magnetic;
};

Metrics measure(const Mesh &mesh, const Setup &setup, double t, double initial_magnetic) {
  const auto &g = mesh.g;
  enum { error, exact_energy, mag_energy, outside_energy, real, imag, vreal, vimag, kinetic, total };
  double sums[total]{}, compression = 0., out_of_plane = 0.;
  for (const auto &pack : mesh.packs) {
    using H = Kokkos::View<double *****, Kokkos::LayoutRight, Kokkos::HostSpace>;
    std::array<H, D> shared;
    for (int a = 0; a < D; ++a)
      shared[a] = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.b[0][a]);
    const auto u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, pack.d.u[0]);
    for (const auto &block : pack.blocks)
      for (int n = 0; n < g.cells(); ++n) {
        int x[3], w[3];
        coord(n, g.n, x);
        for (int a = 0; a < D; ++a) {
          w[a] = x[a] + block.start[a];
          x[a] += ghost(a);
        }
        const int b = block.slot;
        const double rho = u(b, RHO, x[2], x[1], x[0]);
        double pressure = u(b, EN, x[2], x[1], x[0]);
        double field[D], vel[D], magnetic = 0.;
        for (int a = 0; a < D; ++a) {
          int y[3] = {x[0], x[1], x[2]};
          ++y[a];
          field[a] = .5 * (shared[a](b, 0, x[2], x[1], x[0]) +
                           shared[a](b, 0, y[2], y[1], y[0]));
          vel[a] = u(b, MOM + a, x[2], x[1], x[0]) / rho;
          pressure -= .5 * (field[a] * field[a] + rho * vel[a] * vel[a]);
          const double exact = setup.center(g, a, w, t);
          const double residual = field[a] - exact;
          sums[error] += residual * residual;
          if (a != setup.axis) {
            sums[exact_energy] += exact * exact;
            magnetic += field[a] * field[a];
            sums[kinetic] += rho * vel[a] * vel[a];
          }
        }
        pressure *= g.gamma - 1.;
        compression = std::max({compression, std::abs(rho - 1.), std::abs(pressure - 1.)});
        sums[mag_energy] += magnetic;
        if (setup.axis < 0) {
          const double px = wrap_center(g.lo[0] + (w[0] + .5) * g.dx[0] - ux * t, 2.);
          const double py = wrap_center(g.lo[1] + (w[1] + .5) * g.dx[1] - uy * t, 1.);
          const double cutoff = loop_radius + .5 * std::hypot(g.dx[0], g.dx[1]);
          if (std::hypot(px, py) > cutoff)
            sums[outside_energy] += magnetic;
          out_of_plane = std::max(out_of_plane, std::abs(field[2]) / loop_amplitude);
        } else {
          const int a = (setup.axis + 1) % D, bdir = (setup.axis + 2) % D;
          const double phase = tau * ((w[setup.axis] + .5) * g.dx[setup.axis] - setup.b0 * t);
          const double c = std::cos(phase), s = std::sin(phase);
          sums[real] += field[a] * c + field[bdir] * s;
          sums[imag] += field[bdir] * c - field[a] * s;
          sums[vreal] -= vel[a] * c + vel[bdir] * s;
          sums[vimag] -= vel[bdir] * c - vel[a] * s;
        }
      }
  }
  MPI_Allreduce(MPI_IN_PLACE, sums, total, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &compression, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &out_of_plane, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  const double exact_norm = std::sqrt(sums[exact_energy] * g.global[0] * g.global[1] * g.global[2]);
  return {std::sqrt(sums[error] / sums[exact_energy]), sums[mag_energy] / initial_magnetic,
          sums[outside_energy] / sums[mag_energy], out_of_plane,
          std::hypot(sums[real], sums[imag]) / exact_norm, std::atan2(sums[imag], sums[real]),
          std::hypot(sums[vreal], sums[vimag]) / exact_norm, std::atan2(sums[vimag], sums[vreal]),
          compression, sums[kinetic] / sums[mag_energy]};
}

struct Outcome {
  Metrics metrics;
  bool failed;
};

Outcome run(int n, int axis, double alfven_to_sound, const std::string &ct, bool quick) {
  Config c;
  c.physics = "ideal_mhd";
  c.riemann = "hlld_general";
  c.ct = ct;
  c.bcx = c.bcy = c.bcz = "periodic";
  c.xmin = c.ymin = c.zmin = 0.;
  c.xmax = c.ymax = c.zmax = 1.;
  int cells[D] = {4, 4, 4};
  if (axis < 0) {
    c.xmin = -1.; c.xmax = 1.;
    c.ymin = -.5; c.ymax = .5;
    cells[0] = 2 * n;
    cells[1] = n;
  } else {
    cells[axis] = n;
  }
  c.nx = cells[0]; c.ny = cells[1]; c.nz = cells[2];
  c.bx = std::min(8, c.nx); c.by = std::min(8, c.ny); c.bz = std::min(8, c.nz);
  c.packs = 2;
  const double b0 = alfven_to_sound * std::sqrt(c.gamma);
  const Setup setup{axis, b0, .1 * b0};
  Mesh mesh(c);
  initialize(mesh, setup);
  Exchange halo(mesh, true), shared(mesh, false);
  const auto &g = mesh.g;
  const auto start = statistics(mesh, 0);
  const double raw_stepscale = .30 / start.lambda;
  const double end_time = axis < 0 ? (quick ? 2.5 : 10.) : (quick ? .15 : .25) / b0;
  // Reuse the frozen initial CFL scale for these smooth/weak perturbations.
  // The end point stays identical across layouts and resolutions.
  const int steps = static_cast<int>(std::ceil(end_time / raw_stepscale));
  const double dt = end_time / steps;
  double dup_gap = test::shared_face_gap(mesh, 0);
  double weak_div = normalized_weak_field_div(start, g), absolute_div = start.div;
  halo.fill(0);
  Kokkos::View<long long *> flags("weak_evolution_flags", 7);
  Kokkos::deep_copy(flags, 0LL);
  for (int step = 0; step < steps; ++step) {
    for (int stage = 0; stage < 2; ++stage) {
      for (const auto &pack : mesh.packs) {
        reconstruct(pack.d, stage, g, false);
        face_flux(pack.d, stage, g, false, flags);
        edges(pack.d, stage, g, false, flags);
      }
      shared.fill(stage);
      for (const auto &pack : mesh.packs)
        update(pack.d, stage, g, dt);
      if (step == 0 || step + 1 == steps)
        dup_gap = std::max(dup_gap, test::shared_face_gap(mesh, stage + 1));
      halo.fill(stage + 1);
    }
    mesh.commit();
    if (step == 0 || step + 1 == steps) {
      const auto current = statistics(mesh, 0, false, false);
      weak_div = std::max(weak_div, normalized_weak_field_div(current, g));
      absolute_div = std::max(absolute_div, current.div);
    }
  }
  const auto end = statistics(mesh, 0);
  const int volume_count = c.nx * c.ny * c.nz;
  const double initial_magnetic = (2 * start.sum[NU + V] / g.volume()) -
      (axis < 0 ? 0. : volume_count * b0 * b0);
  const auto metrics = measure(mesh, setup, end_time, initial_magnetic);
  const auto counts = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, flags);
  long long global_counts[7];
  MPI_Allreduce(counts.data(), global_counts, 7, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  const double mass_error = std::abs(end.sum[RHO] - start.sum[RHO]) / start.sum[RHO];
  const double energy_error = std::abs(end.sum[EN] - start.sum[EN]) / start.sum[EN];
  const double sharing_error = dup_gap / start.bface_max;
  bool pass = valid(start, g) && valid(end, g) && end.lambda * dt < .35 &&
      weak_div <= 1.e-12 && sharing_error <= 1.e-13 &&
      mass_error < 1.e-11 && energy_error < 1.e-11 && global_counts[1] == 0;
  // This gate checks the transport and CT regression. The energy fraction and
  // shape error quantify how well each grid resolves the loop.
  if (axis < 0)
    pass &= metrics.energy_ratio > 0. && metrics.energy_ratio <= 1. &&
            metrics.forbidden_component <= 1.e-12 && metrics.error_l2 < 1.;
  else
    pass &= metrics.amplitude_ratio > .75 && metrics.amplitude_ratio <= 1.01 &&
            metrics.velocity_amplitude_ratio > .75 && metrics.velocity_amplitude_ratio <= 1.01 &&
            std::abs(metrics.phase) < .25 && std::abs(metrics.velocity_phase) < .25 &&
            metrics.compressibility <= 1.e-4;
  if (mesh.rank == 0) {
    std::cout << std::setprecision(12) << (axis < 0 ? "loop" : "alfven")
              << " cells=" << c.nx << 'x' << c.ny << 'x' << c.nz << " axis=" << axis
              << " ranks=" << mesh.size << " ct=" << ct
              << " va_over_sound=" << alfven_to_sound << " accepted_steps=" << steps
              << " time=" << end_time << " l2_relative=" << metrics.error_l2
              << " magnetic_energy_ratio=" << metrics.energy_ratio
              << " div_absolute=" << absolute_div << " div_relative=" << weak_div
              << " duplicate_face_relative=" << sharing_error
              << " mass_relative=" << mass_error << " energy_relative=" << energy_error
              << " hlld_fallback=" << global_counts[3] << " pressure_rejections=" << global_counts[6]
              << " invalid_flux=" << global_counts[1];
    if (axis < 0)
      std::cout << " retained_above_20pct=" << (metrics.energy_ratio > .2)
                << " outside_energy_fraction=" << metrics.outside_fraction
                << " b_perp_relative=" << metrics.forbidden_component;
    else
      std::cout << " amplitude_ratio=" << metrics.amplitude_ratio
                << " phase_rad=" << metrics.phase
                << " relative_phase_speed=" << 1 - metrics.phase / (tau * b0 * end_time)
                << " velocity_amplitude_ratio=" << metrics.velocity_amplitude_ratio
                << " velocity_phase_rad=" << metrics.velocity_phase
                << " kinetic_to_magnetic=" << metrics.transverse_kinetic_to_magnetic
                << " compression=" << metrics.compressibility;
    std::cout << " regression_pass=" << pass << std::endl;
  }
  return {metrics, !pass};
}

bool suite(bool quick, const std::string &selection) {
  bool failed = false;
  for (const std::string ct : {"uct_hll", "uct_contact"}) {
    if (selection == "loop" || selection == "all") {
      const auto coarse = run(16, -1, 0., ct, quick);
      const auto fine = run(32, -1, 0., ct, quick);
      failed |= coarse.failed || fine.failed ||
          fine.metrics.error_l2 >= coarse.metrics.error_l2 ||
          fine.metrics.energy_ratio <= coarse.metrics.energy_ratio;
    }
    if (selection == "alfven" || selection == "all")
      for (int axis = 0; axis < D; ++axis) {
        const auto coarse = run(16, axis, .1, ct, quick);
        const auto fine = run(32, axis, .1, ct, quick);
        failed |= coarse.failed || fine.failed || fine.metrics.error_l2 >= coarse.metrics.error_l2;
        if (!quick)
          failed |= run(32, axis, .01, ct, false).failed;
      }
  }
  return failed;
}
} // namespace

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  const std::string selection = argc > 1 ? argv[1] : "all";
  const bool quick = argc > 2 && std::string(argv[2]) == "--quick";
  const bool valid_selection = selection == "all" || selection == "loop" || selection == "alfven";
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const bool usage_error = !valid_selection || argc > 3 || (argc == 3 && !quick);
  if (usage_error && rank == 0)
    std::cerr << "Usage: nd_deep_weak_evolution_test [all|loop|alfven] [--quick]\n";
  const int failure = usage_error ? 2 : suite(quick, selection);
  Kokkos::finalize();
  MPI_Finalize();
  return failure;
}
