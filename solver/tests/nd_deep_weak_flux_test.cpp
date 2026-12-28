#include "nd/state.hpp"

#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace map;
using namespace map::nd;

struct Case {
  Q left, right;
  int axis;
  bool force;
};

struct Result {
  Q flux;
  long long fallback, fail, reasons[4], pressure;
};

Q primitive(int d, double density, double pressure, double un, double ut,
            double vt, double bn, double bt, double ct) {
  Q q;
  const int a = (d + 1) % V, b = (d + 2) % V;
  q[RHO] = density;
  q[EN] = pressure;
  q[MOM + d] = un;
  q[MOM + a] = ut;
  q[MOM + b] = vt;
  q[QB + d] = bn;
  q[QB + a] = bt;
  q[QB + b] = ct;
  return q;
}

int compare_fluxes() {
  std::vector<Case> cases;
  std::vector<const char *> families;
  auto add = [&](const char *name, int d, Q l, Q r, bool force = false) {
    cases.push_back({l, r, d, force});
    families.push_back(name);
  };
  for (int d = 0; d < D; ++d) {
    for (const double bn : {-1., -.5, -.01, -1e-6, -1e-10, -1e-14, 0.,
                            1e-14, 1e-10, 1e-6, .01, .5, 1.}) {
      for (const double translation : {-.12, 0., .12}) {
        const char *name = translation < 0 ? "right_fan" :
                           translation > 0 ? "left_fan" : "centered_fan";
        add(name, d, primitive(d, 1., 1., translation - .02, .03, -.06, bn, .04, -.07),
                     primitive(d, 1., 1., translation + .02, -.07, .04, bn, -.07, .04));
      }
      add("weak_tangent", d, primitive(d, 1.01, .99, .020, .015, -.02, bn, 4e-9, 7e-9),
                             primitive(d, .99, 1.01, .010, -.025, .01, bn, -7e-9, 4e-9));
    }
    add("hydrodynamic_limit", d, primitive(d, 1., 1., .02, .007, -.005, 0., 0., 0.),
                                 primitive(d, 1., 1., .01, -.002, .003, 0., 0., 0.));
    add("subsonic_expansion_bn0", d, primitive(d, 1., 6000., -1., 0., 0., 0., 0., 0.),
                                    primitive(d, 1., 6000., 1., 0., 0., 0., 0., 0.));
    add("subsonic_expansion_bn05", d, primitive(d, 1., 6000., -1., 0., 0., .5, 0., 0.),
                                     primitive(d, 1., 6000., 1., 0., 0., .5, 0., 0.));
    add("sonic_expansion", d, primitive(d, 1., .6, -1., 0., 0., .5, 0., 0.),
                              primitive(d, 1., .6, 1., 0., 0., .5, 0., 0.));
    add("pressure_guard", d, primitive(d, 1., .02, -.3, 0., 0., 1., .05, 0.),
                             primitive(d, 1., .02, .1, 0., 0., 1., .1, 0.));
    add("parallel_degeneracy", d, primitive(d, 1., .1, 0., .02, -.01, 1., 0., 0.),
                                   primitive(d, 1., .1, 0., -.01, .03, 1., 0., 0.));
    add("forced_hlle", d, primitive(d, 1., 1., .15, 0., 0., 1e-7, 2e-7, 0.),
                          primitive(d, .9, .95, .05, .1, 0., 1e-7, -2e-7, 0.), true);
    add("supersonic_translation", d, primitive(d, 1., 1., 4.1, 0., 0., .05, .12, -.1),
                                      primitive(d, .9, .95, 4., .1, 0., .05, -.1, .12));
  }

  Kokkos::View<Case *> input("weak_flux_input", cases.size());
  Kokkos::View<Result *> output("weak_flux_output", cases.size());
  const auto host_input = Kokkos::create_mirror_view(input);
  for (size_t i = 0; i < cases.size(); ++i)
    host_input(i) = cases[i];
  Kokkos::deep_copy(input, host_input);
  GeneralEos eos;
  Kokkos::parallel_for("weak_hlld_face_tests", cases.size(), KOKKOS_LAMBDA(int i) {
    const Case c = input(i);
    Result r{};
    r.flux = riemann(c.left, c.right, c.axis, eos, true, c.force, r.fallback,
                    r.fail, nullptr, true, r.reasons, false, true, &r.pressure);
    output(i) = r;
  });
  const auto host_output = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, output);
  std::cout << std::setprecision(17) << eos.gamma << '\n';
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto &c = cases[i];
    const auto &r = host_output(i);
    std::cout << families[i] << ' ' << c.axis << ' ' << c.force;
    for (const auto &q : {c.left, c.right, r.flux})
      for (double value : q.x)
        std::cout << ' ' << value;
    std::cout << ' ' << r.fallback << ' ' << r.fail;
    for (auto reason : r.reasons)
      std::cout << ' ' << reason;
    std::cout << ' ' << r.pressure << '\n';
  }
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  const int result = compare_fluxes();
  Kokkos::finalize();
  MPI_Finalize();
  return result;
}
