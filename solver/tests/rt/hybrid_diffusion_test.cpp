#include "core/config.hpp"
#include "nd/hybrid_radiation.hpp"
#include <iostream>

namespace dist = map::rt::distributed;
using map::nd::D;
using map::rt::pi;
using map::rt::sigma_sb;

void require_all(bool condition, const char *message) {
  dist::coordinated(MPI_COMM_WORLD, condition ? "" : message);
}

void face_response(double scale) {
  const dist::DiffusionSample l{6100, 150, 9e-7, 4.2}, r{6230, 180, 1.1e-6, 3.1};
  const double dx = 1e5 * scale;
  const auto base = dist::diffusion_face(l, r, dx);
  double derivatives[2]{};
  const double delta_energy = .01;
  for (int side = 0; side < 2; ++side) {
    auto plus_l = l, minus_l = l, plus_r = r, minus_r = r;
    auto adjust = [](dist::DiffusionSample &s, double du) {
      const double next_T = s.T + du / s.C;
      s.chi *= std::pow(next_T/s.T, s.dlog_chi_dlogT);
      s.T = next_T;
    };
    adjust(side ? plus_r : plus_l, delta_energy);
    adjust(side ? minus_r : minus_l, -delta_energy);
    derivatives[side] = (dist::diffusion_face(plus_l, plus_r, dx).flux -
                         dist::diffusion_face(minus_l, minus_r, dx).flux) / (2*delta_energy);
  }
  const double expected = std::abs(derivatives[0]) + std::abs(derivatives[1]);
  require_all(std::abs(base.response/expected-1) < 1e-7,
              "nonlinear opacity derivative in diffusion CFL");
}

struct Oracle {
  double slope, curvature;
  double B(double t) const { return 1e10 + slope*t + curvature*t*t; }
  double F(double t) const { return (4*pi/3) * (slope + 2*curvature*t); }
};

struct CaseResult {
  double diff_dt = 0, flux_error = 0, budget_error = 0, correction = 0;
};

CaseResult evaluate_case(int nz, int cut, int width, Oracle oracle,
                         double opacity_ratio = 1, bool expect_failure = false,
                         double tau_min = 10, const char *rejection = nullptr,
                         bool surface_thin = false, double lateral = 0,
                         dist::HybridMatchFault match_fault = dist::HybridMatchFault::none) {
  constexpr int z = D-1;
  // Refine every active direction in the parabolic CFL comparison.
  std::vector<int> shape(D, lateral || nz == 64 ? 8 : 4), block(D, 2);
  std::vector<double> lo(D, 0), hi(D, lateral ? 48. : 8.);
  std::vector<bool> periodic(D, true);
  shape[z] = nz; block[z] = nz/8; hi[z] = 96.; periodic[z] = false;
  if (match_fault == dist::HybridMatchFault::weak_jump)
    hi[0] *= 100.;
  dist::Options options;
  options.shared_face_heating = true;
  options.output_intensity = false;
  options.packs_per_rank = 2;
  dist::Geometry full(shape, block, lo, hi, periodic, options, MPI_COMM_WORLD);
  dist::Medium medium(full);
  auto rays = map::rt::make_angles("LSE_S4", 4);
  map::Config config;
  config.opacity_kappa = 1.; config.radiation_diffusion_kappa = opacity_ratio;
  config.radiation_boundary = surface_thin ? "vacuum" : "fixed_blackbody";
  config.radiation_boundary_temperature = std::pow(oracle.B(0)*pi/sigma_sb,.25);
  config.radiation_hybrid_cut_cells = cut;
  config.radiation_hybrid_overlap_cells = width;
  config.radiation_hybrid_min_tau = tau_min;
  config.radiation_diffusion_bottom_flux = oracle.F(hi[z]);
  if (oracle.curvature == 0)
    config.radiation_diffusion_bottom_boundary = "one_sided_gradient";
  double volume = 1;
  for (int d = 0; d < D; ++d)
    volume *= full.dx[d];
  map::nd::HybridRadiation hybrid(full, rays, config, volume);
  Kokkos::View<map::rt::MaterialResult *> states("hybrid manufactured material", full.ids.size());
  auto host = Kokkos::create_mirror_view(states);
  for (size_t i = 0; i < full.ids.size(); ++i) {
    const auto coordinate = full.coord(full.ids[i]);
    const double inward = hi[z] - full.coordinate(z, coordinate[z]);
    const double x = full.coordinate(0, coordinate[0]);
    auto &cell = host(i);
    cell.B = oracle.B(inward) + lateral*std::cos(2*pi*x/hi[0]);
    cell.T = std::pow(cell.B*pi/sigma_sb,.25);
    cell.rho_cgs = surface_thin ? 0.005 + 0.995*.5*(1 + std::tanh((inward-8.)/2.)) : 1.;
    cell.cv_cgs = 1e5; cell.C = cell.rho_cgs*cell.cv_cgs;
    cell.source_energy_sensitivity = 4*cell.B / (cell.T*cell.C);
  }
  Kokkos::deep_copy(states, host);

  map::nd::HybridEvaluation evaluation;
  bool failed = false;
  try {
    evaluation = hybrid.evaluate(states, medium, false, false);
  } catch (const std::exception &error) {
    failed = rejection && std::string(error.what()).find(rejection) != std::string::npos;
    if (!expect_failure || !failed)
      throw;
  }
  require_all(failed == expect_failure, "unqualified hybrid overlap was not rejected");
  if (expect_failure)
    return {};

  if (match_fault != dist::HybridMatchFault::none) {
    const int normal = match_fault == dist::HybridMatchFault::strong ? z : 0;
    std::array<int,3> probe{1,0,0};
    probe[z] = cut+2;
    const auto injection = dist::HybridMatchInjection{match_fault,normal,full.index(probe)};
    if (match_fault == dist::HybridMatchFault::weak_pass) {
      const auto injected = hybrid.evaluate(states, medium, false, false, injection);
      const auto original_flux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), evaluation.result->Fface);
      const auto injected_flux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), injected.result->Fface);
      bool same = true;
      for (size_t i = 0; i < original_flux.extent(0); ++i)
        same = same && original_flux(i) == injected_flux(i);
      require_all(same && injected.max_overlap_flux_error > config.radiation_hybrid_match_tolerance &&
          injected.max_overlap_strong_flux_error <= config.radiation_hybrid_match_tolerance &&
          injected.max_weak_jump_ratio <= dist::weak_jump_fraction &&
          injected.max_weak_heating_ratio <= dist::weak_heating_fraction,
          "weak safe injection must pass only the new gate without changing face transport");
    } else {
      bool isolated = false;
      try {
        hybrid.evaluate(states, medium, false, false, injection);
      } catch (const std::exception &error) {
        const std::string message = error.what();
        const auto metric = [&message](const std::string &key) {
          const auto pos = message.find(key);
          if (pos == std::string::npos)
            throw std::runtime_error("missing injected match metric: "+key+" in "+message);
          return std::stod(message.substr(pos+key.size()));
        };
        const bool strong = metric("relative strong flux error=") > config.radiation_hybrid_match_tolerance;
        const bool jump = metric("weak flux jump ratio=") > dist::weak_jump_fraction;
        const bool heating = metric("weak heating ratio=") > dist::weak_heating_fraction;
        isolated = strong == (match_fault == dist::HybridMatchFault::strong) &&
            jump == (match_fault == dist::HybridMatchFault::weak_jump) &&
            heating == (match_fault == dist::HybridMatchFault::weak_heating);
        if (!isolated)
          throw;
      }
      require_all(isolated, "injected hybrid mismatch did not fail its isolated gate");
    }
  }

  const auto &data = *evaluation.result;
  const auto flux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), data.Fface);
  const auto source = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), data.Qface);
  const auto weight = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), evaluation.face_weight);
  const auto correction = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), evaluation.correction);
  double peak_flux_error = 0, exact_flux_scale = 0;
  double lateral_flux_error = 0;
  bool local_pass = true;
  for (size_t f = 0; f < data.face_ids.size(); ++f) {
    const double inward = hi[z] - data.face_positions[3*f+z];
    if (data.face_normals[f] == z) {
      if (inward >= (surface_thin ? 28. : 20.)) {
        const double exact = oracle.F(inward);
        peak_flux_error = std::max(peak_flux_error, std::abs(flux(f)-exact));
        exact_flux_scale = std::max(exact_flux_scale, std::abs(exact));
      }
    } else if (weight(f) < 1.) {
      const double k = 2*pi/hi[0];
      if (lateral && data.face_normals[f] == 0) {
        const double x = data.face_positions[3*f];
        const double exact = (4*pi/3)*lateral*k*std::sin(k*x);
        lateral_flux_error = std::max(lateral_flux_error,
            std::abs(flux(f)-exact) / ((4*pi/3)*lateral*k));
      } else {
        local_pass = local_pass && std::abs(flux(f)) < 1e-4;
      }
    }
  }
  double deepest_heat_error = 0;
  for (size_t i = 0; i < full.ids.size(); ++i) {
    const auto v = full.coord(full.ids[i]);
    if (v[z] > 0 && v[z] < cut) {
      local_pass = local_pass && correction(i) == 0.;
      const auto a = full.address[i];
      // d tau/dz=-1, so -dF/dz=8 pi b/3 for this oracle.
      const double phase = 2*pi*full.coordinate(0,v[0])/hi[0];
      const double transverse = -lateral*std::cos(phase) * (8*pi/3) *
          (1-std::cos(2*pi*full.dx[0]/hi[0]))/(full.dx[0]*full.dx[0]);
      deepest_heat_error = std::max(deepest_heat_error,
          std::abs(source(a[0],a[1],a[2]) - (8*pi/3)*oracle.curvature - transverse));
    }
  }
  double maximum[4]{peak_flux_error, exact_flux_scale, deepest_heat_error, lateral_flux_error};
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, maximum, 4, MPI_DOUBLE, MPI_MAX, full.comm), full.comm);
  require_all(local_pass, "horizontal symmetry or deep-only transport gate failed");
  const double closure = evaluation.volume_source - evaluation.correction_source +
                         evaluation.lower_flux + evaluation.upper_flux;
  const double scale = evaluation.absolute_source + evaluation.absolute_correction +
                       std::abs(evaluation.lower_flux) + std::abs(evaluation.upper_flux);
  const double budget_error = std::abs(closure) / std::max(1., scale);
  require_all(budget_error < 1e-12, "shared face flux does not telescope");
  require_all(maximum[2] < 1e-3, "deep quadratic analytic volume heating");
  require_all(maximum[0]/maximum[1] < .015, "independent flux at individual overlap faces");
  require_all(maximum[3] < .10, "oblique/tangential diffusion overlaps independent flux");
  return {evaluation.diffusion_timestep_cgs, maximum[0]/maximum[1], budget_error,
          evaluation.absolute_correction / std::max(1., scale)};
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  int result = 0;
  try {
    face_response(1.);
    const auto lin = evaluate_case(32, 16, 4, {5e6,0.});
    const auto inverse = evaluate_case(32, 16, 4, {-5e6,0.});
    const auto coarse = evaluate_case(32, 16, 4, {5e6,2e3});
    const auto fine = evaluate_case(64, 32, 8, {5e6,2e3});
    const auto moved = evaluate_case(32, 12, 4, {5e6,2e3});
    const auto thin_coarse = evaluate_case(32, 16, 4, {5e6,2e3}, 1, false, 10, nullptr, true);
    const auto thin_fine = evaluate_case(128, 64, 16, {5e6,2e3}, 1, false, 10, nullptr, true);
    require_all(thin_coarse.correction > 0 && thin_fine.correction > 0 &&
                thin_fine.correction < .01, "thin SC correction must be localized and measured");
    if constexpr (D > 1) {
      evaluate_case(32, 16, 4, {5e6,0.}, 1, false, 10, nullptr, false, 3e5);
      for (auto fault : {dist::HybridMatchFault::weak_pass, dist::HybridMatchFault::strong,
                         dist::HybridMatchFault::weak_jump, dist::HybridMatchFault::weak_heating})
        evaluate_case(32, 16, 4, {5e6,0.}, 1, false, 10, nullptr, false, 0, fault);
    }
    require_all(coarse.diff_dt/fine.diff_dt > 3.9 && coarse.diff_dt/fine.diff_dt < 4.1,
                "diffusion timestep must scale with resolution");
    evaluate_case(32, 16, 4, {5e6,0.}, 1.44, true, 10, "hybrid match rejected");
    evaluate_case(32, 24, 6, {5e6,0.}, 1., true, 10, "hybrid transition too shallow");
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
      std::cout << "D=" << D << " conservative flux analytic relative errors: "
                << lin.flux_error << " " << inverse.flux_error << " "
                << coarse.flux_error << " " << fine.flux_error << " "
                << moved.flux_error << "  diffusion dt ratio " << coarse.diff_dt/fine.diff_dt
                << " manufactured thin-layer defect " << thin_coarse.correction
                << " " << thin_fine.correction << "\n";
  } catch (const std::exception &exception) {
    std::cerr << exception.what() << "\n";
    result = 1;
  }
  Kokkos::finalize();
  MPI_Finalize();
  return result;
}
