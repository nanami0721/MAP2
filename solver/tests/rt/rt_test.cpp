#include "rt/rt.hpp"
#include <iostream>

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  int result = 0;
  try {
    namespace rt = map::rt;
    auto zero = rt::coefficients(0);
    if (zero.attenuation != 1 || zero.upstream != 0 || zero.downstream != 0)
      throw std::runtime_error("vacuum coefficients");
    for (int i = -140; i <= 60; ++i) {
      double t = std::pow(10., i / 10.);
      auto c = rt::coefficients(t);
      if (c.attenuation < 0 || c.upstream < 0 || c.downstream < 0 ||
          std::abs(c.attenuation + c.upstream + c.downstream - 1) > 5e-15)
        throw std::runtime_error("coefficient positivity/partition");
    }
    // Hold all endpoint sources fixed while the forward extinction tends to zero.
    for (double forward_source : {1., 3.}) {
      auto transparent = rt::bezier_segment({1., 1.}, {2., 0.}, {forward_source, 0.}, 1., 1.);
      for (double chi : {1e-9, 1e-12, 1e-15}) {
        auto nearly_transparent = rt::bezier_segment(
            {1., 1.}, {2., chi}, {forward_source, chi}, 1., 1.);
        if (std::abs(nearly_transparent.emission-transparent.emission) > 5*chi)
          throw std::runtime_error("jump at vanishing forward optical depth");
      }
    }
    rt::InterpolationCounts counts;
    auto nonuniform = rt::TransverseAxis{3, .25, 1.};
    const double monotone[] = {1., 4., 0.};
    const double extremum[] = {9., 2., 0.};
    const double out_of_bounds[] = {9., 10., 0.};
    auto theta = rt::limited_fraction(monotone, nonuniform, counts);
    if (theta != .1875 || rt::limited_fraction(extremum, nonuniform, counts) != .25 ||
        rt::limited_fraction(out_of_bounds, {3, .75, 1.}, counts) != .75 ||
        rt::limited_fraction(monotone, {2, .25, 0.}, counts) != .25 ||
        counts.applied != 1 || counts.extrema != 1 || counts.bounds != 1 || counts.missing != 1)
      throw std::runtime_error("causal quadratic interpolation/fallback gates");
    rt::Geometry g(std::vector<int>(rt::dimensions, 2),
                   std::vector<double>(rt::dimensions, 0),
                   std::vector<double>(rt::dimensions, 1e8));
    // Node ordering, equal weights and moments are independent of transport.
    for (const auto &rule : {"LSE_S4", "Carlson_A4", "A4", "GL"}) {
      auto q = rt::make_angles(rule);
      rt::validate_angles(q);
      auto n = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), q.direction);
      auto w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), q.weight);
      const bool carlson = std::string(rule) == "Carlson_A4";
      if (std::string(rule) != "GL") {
        if (q.size() != 24) throw std::runtime_error("24-ray count");
        const double small = carlson ? 1. / 3 : std::sqrt((5 - std::sqrt(10.)) / 15);
        const double big = carlson ? std::sqrt(7.) / 3 : std::sqrt((5 + 2 * std::sqrt(10.)) / 15);
        for (int a = 0; a < 24; ++a) {
          if (std::abs(w(a) - 4 * rt::pi / 24) > 1e-15)
            throw std::runtime_error("equal weights");
          for (int d = 0; d < 3; ++d)
            if (n(a, d) != ((a % 8 >> d) & 1 ? 1 : -1) * (a / 8 == d ? big : small))
              throw std::runtime_error("ray node/order");
        }
      }
      for (int x = 0; x <= 4; ++x)
        for (int y = 0; y <= 4 - x; ++y)
          for (int z = 0; z <= 4 - x - y; ++z) {
            const int degree = x + y + z;
            double expected = 0, actual = 0;
            if (degree == 0) expected = 1;
            else if (!(x % 2 || y % 2 || z % 2))
              expected = degree == 2 ? 1. / 3 :
                (x == 4 || y == 4 || z == 4 ? (carlson ? 17. / 81 : 1. / 5) :
                                                             (carlson ? 5. / 81 : 1. / 15));
            for (int a = 0; a < q.size(); ++a)
              actual += w(a) / (4 * rt::pi) * std::pow(n(a, 0), x) *
                        std::pow(n(a, 1), y) * std::pow(n(a, 2), z);
            if (std::abs(actual - expected) > 2e-14)
              throw std::runtime_error("angular moment " + std::string(rule));
          }
    }
    auto a = rt::make_angles();
    auto alias = rt::make_angles("A4");
    auto an = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.direction);
    auto ln = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), alias.direction);
    for (size_t i = 0; i < an.size(); ++i)
      if (an.data()[i] != ln.data()[i]) throw std::runtime_error("alias/default nodes");
    rt::Medium m(g.nodes());
    rt::Boundary b(a.size(), g.nodes());
    Kokkos::deep_copy(m.temperature, 6000.);
    Kokkos::deep_copy(m.chi, 1e-7);
    Kokkos::deep_copy(b.incoming, rt::sigma_sb * std::pow(6000., 4) / rt::pi);
    auto r = rt::solve(g, m, a, b);
    auto h =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.intensity);
    double B = rt::sigma_sb * std::pow(6000., 4) / rt::pi;
    for (size_t i = 0; i < h.size(); ++i)
      if (std::abs(h.data()[i] / B - 1) > 1e-13)
        throw std::runtime_error("Planck equilibrium");
    // Public API rejects malformed owning Views before launching any kernel.
    rt::Medium invalid(1);
    bool caught = false;
    try {
      auto fail = rt::solve(g, invalid, a, b);
      (void)fail;
    } catch (const std::runtime_error &) {
      caught = true;
    }
    if (!caught)
      throw std::runtime_error("missing shape guard");
    auto custom = a;
    custom.direction = rt::Vectors("invalid_direction", a.size(), 2);
    caught = false;
    try {
      auto fail = rt::solve(g, m, custom, b);
      (void)fail;
    } catch (const std::runtime_error &) {
      caught = true;
    }
    if (!caught)
      throw std::runtime_error("missing angle shape guard");
    std::cout << "RT coefficients, equilibrium, API shapes passed D="
              << rt::dimensions << " V=" << MAP_NCOMP << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    result = 1;
  }
  Kokkos::finalize();
  return result;
}
