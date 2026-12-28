#pragma once
#include "nd/exchange.hpp"
#include "nd/io.hpp"
#include <limits>
#include <numeric>

namespace map::nd {

struct DeepSeedMode {
  int kx, ky;
  double amplitude, phase;
};

// Frozen draws in docs/ssd_box.py order from NumPy default_rng(42).
inline constexpr DeepSeedMode deep_seed_modes[] = {
    {1, -6, 0.30471707975443135, 2.7575545642879962},
    {1, -5, 0.75045119580645725, 4.3816925538825817},
    {1, -4, -1.9510351886538364, 6.1300160251600602},
    {1, -3, 0.12784040316728537, 4.938987693414485},
    {1, 3, -0.016801157504288795, 2.8298583075457251},
    {1, 4, 0.87939797486282856, 5.8230361611419879},
    {1, 5, 0.066030697561216045, 5.1695636798146518},
    {1, 6, 0.4675093422520456, 1.42778299794038},
    {2, -6, 0.36875078408249884, 0.40097564589827117},
    {2, -5, 0.87845030130727253, 3.9688644716321799},
    {2, -4, -0.18486236354526056, 2.2275523539672073},
    {2, -3, 1.2225413386740303, 5.6116455070233888},
    {2, 3, -0.42832782216310722, 1.2229510693839025},
    {2, 4, 0.53230918555334872, 0.27522717759345167},
    {2, 5, 0.4127326115959884, 4.2917231470973869},
    {2, 6, 2.1416476008704612, 6.0790429353838809},
    {3, -6, -0.51224272907153734, 2.3276669818603568},
    {3, -5, 0.61597942257549565, 1.1904836595297312},
    {3, -4, -0.11394745765487507, 2.988942203015736},
    {3, -3, -0.82448121569123956, 4.2085654499324141},
    {3, -2, 0.74325417120344228, 5.2318714070794075},
    {3, -1, -1.1711951703625372, 1.9626574915846753},
    {3, 0, -0.6655097072886943, 5.056483586765725},
    {3, 1, 0.11668580914072822, 1.8116189062614585},
    {3, 2, 0.87142877794818985, 0.87809075165587136},
    {3, 3, 0.67891356307189488, 0.046258505127010546},
    {3, 4, 0.28911939868998415, 4.1773811336048183},
    {3, 5, -1.4571558198556664, 4.9054651766057837},
    {3, 6, -0.47037265429279551, 3.5735063259989679},
    {4, -5, -0.27514225122668373, 0.71961367527142595},
    {4, -4, -0.86583111569324323, 2.9599847607065759},
    {4, -3, -1.6828697716158048, 4.8066295809255433},
    {4, -2, 0.16275306510500559, 3.4782419565716007},
    {4, -1, 0.71122657979285497, 1.9097747902627993},
    {4, 0, -0.34872507224843757, 2.7439762834146078},
    {4, 1, 0.85797588125715385, 2.5668611718126377},
    {4, 2, -1.2756863233379219, 1.4698851403582556},
    {4, 3, -0.91945228600161133, 1.7679871360296158},
    {4, 4, 0.14242573607056525, 4.1589441199115473},
    {4, 5, -0.42725264633653426, 4.9253777097818086},
    {5, -4, 0.62559039396733673, 2.5534039568310773},
    {5, -3, 0.45677523755741145, 1.049121797060959},
    {5, -2, -0.36305384656507178, 0.56578739576846526},
    {5, -1, -1.1958396455890397, 2.90206022683632},
    {5, 0, -0.46940234020272387, 3.1481571691685541},
    {5, 1, 0.48074665890590895, 4.37510994977821},
    {5, 2, 0.66538510897278624, 2.3940269695329697},
    {5, 3, -0.42329831204415375, 3.9601823284556494},
    {5, 4, -1.6873344339580298, 0.55072068522240203},
    {6, -3, -1.3226996123544024, 6.0437812729078679},
    {6, -2, 0.3997742267234366, 4.3963895824884425},
    {6, -1, -0.3781625540393897, 6.0895147742167568},
    {6, 0, -0.35626397106142593, 4.5043539033849953},
    {6, 1, -0.93361768000987699, 1.7105441813891258},
    {6, 2, -0.95002205491058123, 5.6712181161893485},
    {6, 3, 0.84030813745739552, 1.2714865203928138},
};

using DeepSeedLayers = Kokkos::View<double *[5], Kokkos::LayoutRight>;

inline void sum_deep_seed_layers(const DeepSeedLayers &device,
                                const DeepSeedLayers::HostMirror &host) {
  Kokkos::deep_copy(host, device);
  MPI_Allreduce(MPI_IN_PLACE, host.data(), int(host.size()), MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
}

inline Json derive_deep_seed(Mesh &mesh, Exchange &halo, const Clock &clock) {
  const auto g = mesh.g;
  const int nx = g.global[0], ny = g.global[1], nz = g.global[2];
  const double samples = double(nx) * ny * nz, volume = g.volume();
  const double ratio = mesh.c.deep_seed_ratio;
  if (clock.next == 0 || !near(mesh.c.outputs[clock.next - 1], clock.time))
    throw std::runtime_error("deep magnetic seed parent must be at an output event");

  DeepSeedLayers layers("deep_seed_layer_statistics", nz);
  auto host = Kokkos::create_mirror_view(layers);
  Kokkos::deep_copy(layers, 0.);
  for (const auto &pack : mesh.packs) {
    const auto p = pack.d;
    Kokkos::parallel_for("deep_seed_favre_moments", p.count * g.n[1] * g.n[2],
      KOKKOS_LAMBDA(int row) {
        const int j = row % g.n[1], k = (row / g.n[1]) % g.n[2];
        const int b = row / (g.n[1] * g.n[2]), layer = p.starts(b, 2) + k;
        double sum[4]{};
        for (int i = 0; i < g.n[0]; ++i) {
          const int x[3] = {i, j, k};
          sum[0] += at(p.u[0], b, 0, x);
          for (int d = 0; d < 3; ++d)
            sum[1 + d] += at(p.u[0], b, MOM + d, x);
        }
        for (int v = 0; v < 4; ++v)
          Kokkos::atomic_add(&layers(layer, v), sum[v]);
      });
  }
  sum_deep_seed_layers(layers, host);
  Kokkos::View<double *[3], Kokkos::LayoutRight> favre("deep_seed_favre_velocity", nz);
  auto favre_host = Kokkos::create_mirror_view(favre);
  for (int k = 0; k < nz; ++k) {
    if (!(host(k, 0) > 0.) || !finite(host(k, 0)))
      throw std::runtime_error("deep magnetic seed has invalid parent layer mass");
    for (int d = 0; d < 3; ++d)
      favre_host(k, d) = host(k, 1 + d) / host(k, 0);
  }
  Kokkos::deep_copy(favre, favre_host);
  Kokkos::deep_copy(layers, 0.);
  for (const auto &pack : mesh.packs) {
    const auto p = pack.d;
    Kokkos::parallel_for("deep_seed_parent_kinetic_energy", p.count * g.n[1] * g.n[2],
      KOKKOS_LAMBDA(int row) {
        const int j = row % g.n[1], k = (row / g.n[1]) % g.n[2];
        const int b = row / (g.n[1] * g.n[2]), layer = p.starts(b, 2) + k;
        double total = 0., fluctuation = 0.;
        for (int i = 0; i < g.n[0]; ++i) {
          const int x[3] = {i, j, k};
          const double rho = at(p.u[0], b, 0, x);
          double speed_squared = 0., fluctuation_squared = 0.;
          for (int d = 0; d < 3; ++d) {
            const double velocity = at(p.u[0], b, MOM + d, x) / rho;
            const double difference = velocity - favre(layer, d);
            speed_squared += velocity * velocity;
            fluctuation_squared += difference * difference;
          }
          total += .5 * rho * speed_squared;
          fluctuation += .5 * rho * fluctuation_squared;
        }
        Kokkos::atomic_add(&layers(layer, 0), total);
        Kokkos::atomic_add(&layers(layer, 1), fluctuation);
      });
  }
  sum_deep_seed_layers(layers, host);
  double kinetic = 0., fluctuation = 0.;
  for (int k = 0; k < nz; ++k) {
    kinetic += host(k, 0);
    fluctuation += host(k, 1);
  }
  kinetic /= samples;
  fluctuation /= samples;
  if (!(kinetic > 0.) || !(fluctuation > 0.) || !finite(kinetic) || !finite(fluctuation))
    throw std::runtime_error("deep magnetic seed requires positive finite parent fluctuation kinetic energy");

  // Only the horizontal pattern and vertical envelope are replicated. Periodic
  // endpoints always use the same sample, including on split block faces.
  constexpr double pi = 3.14159265358979323846;
  std::vector<double> potential(size_t(nx) * ny, 0.);
  const auto flat = [nx](int i, int j) { return size_t(j) * nx + i; };
  Json modes = Json::array();
  for (const auto &mode : deep_seed_modes) {
    modes.push_back({mode.kx, mode.ky, mode.amplitude, mode.phase});
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i)
        potential[flat(i, j)] += mode.amplitude *
            std::cos(mode.kx * (2. * pi * i / nx) + mode.ky * (2. * pi * j / ny) + mode.phase);
  }
  Kokkos::View<double *[2], Kokkos::LayoutRight> plane("deep_seed_curl_xy", potential.size());
  auto plane_host = Kokkos::create_mirror_view(plane);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      const auto c = flat(i, j);
      plane_host(c, 0) = (potential[flat(i, (j + 1) % ny)] - potential[c]) / g.dx[1];
      plane_host(c, 1) = -(potential[flat((i + 1) % nx, j)] - potential[c]) / g.dx[0];
    }
  double plane_energy = 0.;
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      const auto c = flat(i, j);
      const double bx = .5 * (plane_host(c, 0) + plane_host(flat((i + 1) % nx, j), 0));
      const double by = .5 * (plane_host(c, 1) + plane_host(flat(i, (j + 1) % ny), 1));
      plane_energy += .5 * (bx * bx + by * by);
    }
  Kokkos::View<double *> envelope("deep_seed_envelope", nz);
  auto envelope_host = Kokkos::create_mirror_view(envelope);
  double envelope_squared = 0.;
  for (int k = 0; k < nz; ++k) {
    const double wave = std::sin(pi * (k + .5) / nz);
    envelope_host(k) = wave * wave;
    envelope_squared += envelope_host(k) * envelope_host(k);
  }
  const double unscaled = plane_energy * envelope_squared / samples;
  const double scale = std::sqrt(ratio * fluctuation / unscaled);
  if (!(scale > 0.) || !finite(scale))
    throw std::runtime_error("deep magnetic seed has invalid normalization");
  Kokkos::deep_copy(plane, plane_host);
  Kokkos::deep_copy(envelope, envelope_host);

  for (const auto &pack : mesh.packs) {
    const auto p = pack.d;
    for (int a = 0; a < 2; ++a) {
      const int shape[3] = {g.n[0] + (a == 0), g.n[1] + (a == 1), g.n[2]};
      const int cells = shape[0] * shape[1] * shape[2];
      Kokkos::parallel_for("deep_seed_ct_face_curl", p.count * cells,
        KOKKOS_LAMBDA(int t) {
          const int b = t / cells;
          int x[3];
          coord(t % cells, shape, x);
          const int i = (p.starts(b, 0) + x[0]) % nx;
          const int j = (p.starts(b, 1) + x[1]) % ny;
          const int k = p.starts(b, 2) + x[2];
          at(p.b[0][a], b, 0, x) = (scale * envelope(k)) * plane(size_t(j) * nx + i, a);
        });
    }
  }
  halo.fill(0);
  Kokkos::deep_copy(layers, 0.);
  double pressure_error = 0.;
  for (const auto &pack : mesh.packs) {
    const auto p = pack.d;
    double pack_error = 0.;
    Kokkos::parallel_reduce("deep_seed_preserve_pressure", p.count * g.n[1] * g.n[2],
      KOKKOS_LAMBDA(int row, double &maximum) {
        const int j = row % g.n[1], k = (row / g.n[1]) % g.n[2];
        const int b = row / (g.n[1] * g.n[2]), layer = p.starts(b, 2) + k;
        double sum[4]{};
        for (int i = 0; i < g.n[0]; ++i) {
          const int x[3] = {i, j, k};
          const Q q = recover(p, 0, b, x, g);
          double speed_squared = 0., magnetic_squared = 0.;
          for (int d = 0; d < 3; ++d) {
            speed_squared += q[1 + d] * q[1 + d];
            magnetic_squared += q[QB + d] * q[QB + d];
          }
          const double ke = .5 * q[0] * speed_squared, me = .5 * magnetic_squared;
          double &energy = at(p.u[0], b, EN, x);
          const double parent = energy, thermal = parent - ke;
          energy += me;
          const double error = absd(((energy - ke) - me) - thermal) / thermal;
          maximum = maxd(maximum, error);
          sum[0] += energy - parent;
          sum[1] += me;
          sum[2] += q[QB];
          sum[3] += q[QB + 1];
        }
        for (int v = 0; v < 4; ++v)
          Kokkos::atomic_add(&layers(layer, v), sum[v]);
      }, Kokkos::Max<double>(pack_error));
    pressure_error = std::max(pressure_error, pack_error);
  }
  // Gas energy changed after the face sync, so refresh its ghosts as well.
  halo.fill(0);
  sum_deep_seed_layers(layers, host);
  MPI_Allreduce(MPI_IN_PLACE, &pressure_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  double magnetic_energy = 0., mean_field_error = 0.;
  std::vector<double> added_by_z(nz);
  for (int k = 0; k < nz; ++k) {
    added_by_z[k] = host(k, 0) * volume;
    magnetic_energy += host(k, 1);
    mean_field_error = std::max(mean_field_error,
        std::max(std::abs(host(k, 2)), std::abs(host(k, 3))) / (double(nx) * ny));
  }
  const double magnetic_mean = magnetic_energy / samples;
  const double achieved_ratio = magnetic_mean / fluctuation;
  const double magnetic_rms = std::sqrt(2. * magnetic_mean);
  if (!finite(achieved_ratio) || std::abs(achieved_ratio / ratio - 1.) > 1e-12 ||
      !finite(pressure_error) || pressure_error > 16 * std::numeric_limits<double>::epsilon() ||
      mean_field_error > 1e-12 * magnetic_rms)
    throw std::runtime_error("deep magnetic seed failed initial energy, pressure or net flux check");
  return {
      {"applied", true}, {"algorithm", "periodic_az_numpy42_v1"}, {"seed", 42},
      {"mode_columns", {"kx", "ky", "amplitude", "phase_radians"}}, {"modes", modes},
      {"horizontal_band", {3, 7}}, {"vertical_envelope", "sin(pi*(k+0.5)/nz)^2"},
      {"target_ratio", ratio}, {"achieved_ratio", achieved_ratio},
      {"kinetic_fluctuation_mean", fluctuation}, {"kinetic_total_mean", kinetic},
      {"magnetic_energy_mean", magnetic_mean}, {"magnetic_to_total_kinetic_ratio", magnetic_mean / kinetic},
      {"unscaled_magnetic_energy_mean", unscaled}, {"scale", scale},
      {"energy_added_by_z", added_by_z},
      {"energy_added", std::accumulate(added_by_z.begin(), added_by_z.end(), 0.)},
      {"magnetic_energy_integral", magnetic_energy * volume},
      {"max_relative_pressure_change", pressure_error},
      {"max_abs_layer_mean_horizontal_field", mean_field_error},
      {"parent_manifest", clock.restart_parent.at("manifest")},
      {"parent_manifest_sha256", clock.restart_parent.at("manifest_sha256")},
      {"parent_event", clock.next - 1}, {"parent_step", clock.step}, {"parent_time", clock.time}};
}

} // namespace map::nd
