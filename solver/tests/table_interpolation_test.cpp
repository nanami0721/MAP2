#include "eos/general.hpp"
#include <iostream>
#include <utility>
// Send host-computed inverse targets to the default execution space. On a
// CUDA build these queries use the resident device table and separate storage.
int check_device_eos(const map::HostGeneralEos &host_eos,
                     map::GeneralEos device_eos, double rho, double T) {
  const auto forward = host_eos.from_rho_T(rho, T);
  if (forward.status != map::GeneralStatus::ok)
    return 1;
  const map::GeneralThermo expected[] = {
      forward, host_eos.from_rho_e(rho, forward.e),
      host_eos.from_rho_p(rho, forward.p)};
  const double e = forward.e, p = forward.p;
  Kokkos::View<map::GeneralThermo *> device("table_execution_space_check", 3);
  Kokkos::parallel_for(
      "table_execution_space_check", 1, KOKKOS_LAMBDA(int) {
        device(0) = device_eos.from_rho_T(rho, T);
        device(1) = device_eos.from_rho_e(rho, e);
        device(2) = device_eos.from_rho_p(rho, p);
      });
  const auto actual =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device);
  using Thermo = map::GeneralThermo;
  const auto fields = {&Thermo::p, &Thermo::e, &Thermo::T, &Thermo::ne,
                       &Thermo::cs2, &Thermo::cv, &Thermo::p_rho, &Thermo::p_T,
                       &Thermo::e_rho};
  int bad = 0;
  for (int i = 0; i < 3; ++i) {
    const auto &a = actual(i), &b = expected[i];
    bad += a.status != map::GeneralStatus::ok ||
           b.status != map::GeneralStatus::ok || a.available != b.available;
    for (auto field : fields) {
      // e_rho can vanish by cancellation. Scale it by the natural derivative.
      const double scale =
          field == &Thermo::e_rho ? std::abs(b.e) / rho : std::abs(b.*field);
      bad += !std::isfinite(a.*field) ||
             std::abs(a.*field - b.*field) > 1e-9 * scale;
    }
  }
  return bad;
}
// A manufactured potential isolates interpolation and inverse behavior from
// microphysics data. Keep this in the normal table test entry point.
int check_free_energy_table() {
  constexpr int nr = 5, nt = 33;
  constexpr double R = 8e7, Cv = 1.5 * R, shift = 2e12;
  Kokkos::View<double *> x("potential_test_rho", nr), y("potential_test_T", nt);
  Kokkos::View<double ***, Kokkos::LayoutRight> jets("potential_test_jets", nr,
                                                     nt, 9),
      electrons("potential_test_electrons", nr, nt, 4);
  Kokkos::View<unsigned char **, Kokkos::LayoutRight> mask(
      "potential_test_mask", nr, nt);
  Kokkos::View<int **, Kokkos::LayoutRight> ranges("potential_test_ranges",
                                                   nr - 1, 5);
  auto xh = Kokkos::create_mirror_view(x), yh = Kokkos::create_mirror_view(y);
  auto jh = Kokkos::create_mirror_view(jets),
       eh = Kokkos::create_mirror_view(electrons);
  auto mh = Kokkos::create_mirror_view(mask);
  auto rh = Kokkos::create_mirror_view(ranges);
  for (int i = 0; i < nr; ++i)
    xh(i) = std::log(1e-18) + i * std::log(1e14) / (nr - 1);
  for (int j = 0; j < nt; ++j)
    yh(j) = std::log(5000.) + j * std::log(3.) / (nt - 1);
  for (int i = 0; i < nr; ++i)
    for (int j = 0; j < nt; ++j) {
      double T = std::exp(yh(j));
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          double value = a == 0   ? R * T * xh(i) - Cv * T * (yh(j) + b)
                         : a == 1 ? R * T
                                  : 0.;
          if (a == 0 && b == 0)
            value += shift;
          jh(i, j, 3 * a + b) = value;
        }
      eh(i, j, 0) = xh(i) + std::log(1e23);
      eh(i, j, 1) = 0;
      eh(i, j, 2) = 1;
      eh(i, j, 3) = 0;
      mh(i, j) = 1;
    }
  Kokkos::deep_copy(x, xh);
  Kokkos::deep_copy(y, yh);
  Kokkos::deep_copy(jets, jh);
  Kokkos::deep_copy(electrons, eh);
  Kokkos::deep_copy(mask, mh);
  map::HostGeneralEos eos;
  eos.kind = 3;
  eos.potential = {xh, yh, jh, eh, mh};
  int bad = 0;
  double worst = 0;
  const std::pair<double, double> unit_systems[] = {
      {1., 1.}, {1e-7, 1e6}, {3.17e-12, 2.31e7}};
  for (const auto &units : unit_systems) {
    eos.unit_density = units.first;
    eos.unit_velocity = units.second;
    double v2 = units.second * units.second;
    for (int k = 0; k < 129; ++k) {
      double fraction = k / 128.,
             rc = std::exp(xh(0) + fraction * (xh(nr - 1) - xh(0))),
             T = std::exp(yh(0) + fraction * (yh(nt - 1) - yh(0))),
             r = rc / units.first;
      auto q = eos.from_rho_T(r, T);
      bad += q.status != map::GeneralStatus::ok;
      const double errors[] = {std::abs(q.p * units.first * v2 / (rc * R * T) - 1),
                               std::abs(q.e * v2 / (shift + Cv * T) - 1),
                               std::abs(q.cv * v2 / Cv - 1),
                               std::abs(q.cs2 * v2 / (R * T * (1 + R / Cv)) - 1),
                               std::abs(q.ne / (rc * 1e23) - 1)};
      for (double error : errors)
        worst = std::max(worst, error);
      for (auto inverse : {eos.from_rho_e(r, q.e), eos.from_rho_p(r, q.p)})
        bad += inverse.status != map::GeneralStatus::ok ||
               std::abs(inverse.T / T - 1) > 1e-7;
    }
    // Endpoints slightly outside by roundoff meet the public residual budget;
    // actual extrapolations must still be rejected, in either direction.
    for (int i : {0, nr - 1})
      for (int j : {0, nt - 1}) {
        double r = std::exp(xh(i)) / units.first, T = std::exp(yh(j));
        auto endpoint = eos.from_rho_T(r, T);
        for (double offset : {-1e-9, -2e-12, 0., 2e-12, 1e-9})
          for (bool energy : {false, true}) {
            double target = (energy ? endpoint.e : endpoint.p) * (1 + offset);
            auto inverse =
                energy ? eos.from_rho_e(r, target) : eos.from_rho_p(r, target);
            bool outside = j == 0 ? offset < -1e-11 : offset > 1e-11;
            if (outside)
              bad += inverse.status != map::GeneralStatus::out_of_range;
            else
              bad += inverse.status != map::GeneralStatus::ok ||
                     std::abs((energy ? inverse.e : inverse.p) / target - 1) >
                         1e-10;
          }
      }
  }
  eos.unit_density = eos.unit_velocity = 1;
  // A hole creates two valid intervals. Shared nodes remain valid, while an
  // inverse target in the gap cannot borrow data from either interval.
  for (int i = 0; i < nr; ++i)
    mh(i, 16) = 0;
  Kokkos::deep_copy(mask, mh);
  for (int i = 0; i < nr - 1; ++i) {
    rh(i, 0) = 2;
    rh(i, 1) = 0;
    rh(i, 2) = 15;
    rh(i, 3) = 17;
    rh(i, 4) = nt - 1;
  }
  Kokkos::deep_copy(ranges, rh);
  eos.potential.ranges = rh;
  double r = std::exp(xh(2));
  for (int j : {15, 17}) {
    double T = std::exp(yh(j));
    for (auto q : {eos.from_rho_T(r, T), eos.from_rho_e(r, shift + Cv * T),
                   eos.from_rho_p(r, r * R * T)})
      bad += q.status != map::GeneralStatus::ok || std::abs(q.T / T - 1) > 1e-7;
  }
  bad += eos.from_rho_T(r, std::exp(yh(16))).status == map::GeneralStatus::ok;
  bad += eos.from_rho_e(r, shift + Cv * std::exp(yh(16))).status ==
         map::GeneralStatus::ok;
  // The right rho cell is masked; the closed left cell owns their boundary.
  for (int i = 0; i < nr; ++i)
    for (int j = 0; j < nt; ++j)
      mh(i, j) = i != 3;
  Kokkos::deep_copy(mask, mh);
  for (int i = 0; i < nr - 1; ++i) {
    rh(i, 0) = i < 2 ? 1 : 0;
    rh(i, 1) = 0;
    rh(i, 2) = nt - 1;
  }
  Kokkos::deep_copy(ranges, rh);
  r = std::exp(xh(2));
  double T = std::exp(yh(8));
  for (auto q : {eos.from_rho_T(r, T), eos.from_rho_e(r, shift + Cv * T),
                 eos.from_rho_p(r, r * R * T)})
    bad += q.status != map::GeneralStatus::ok || std::abs(q.T / T - 1) > 1e-7;
  map::GeneralEos device_eos;
  device_eos.kind = 3;
  device_eos.potential = {x, y, jets, electrons, mask, ranges};
  bad += check_device_eos(eos, device_eos, r, T);
  bad += worst > 1e-6;
  std::cout << "free_energy_table_test failures=" << bad
            << " max_forward=" << worst << "\n";
  return bad;
}

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    bad += check_free_energy_table();
    // Manufactured EXACT ideal monatomic representation tests interpolation and
    // derivatives, not atomic physics or a solar mixture data product.
    Kokkos::View<double *> rho("test_rho", 3), temp("test_T", 6);
    Kokkos::View<double ***, Kokkos::LayoutRight> field("test_values", 3, 6, 3);
    Kokkos::View<unsigned char **, Kokkos::LayoutRight> valid("test_valid", 3,
                                                              6);
    auto rh = Kokkos::create_mirror_view(rho),
         th = Kokkos::create_mirror_view(temp);
    auto fh = Kokkos::create_mirror_view(field);
    auto vh = Kokkos::create_mirror_view(valid);
    for (int i = 0; i < 3; ++i) {
      rh(i) = std::log(1e-15) + i * std::log(1e4);
    }
    for (int j = 0; j < 6; ++j)
      th(j) = std::log(1e3) + j * std::log(2.);
    constexpr double R = 1e8;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 6; ++j) {
        double r = std::exp(rh(i)), T = std::exp(th(j));
        fh(i, j, 0) = std::log(r * R * T);
        fh(i, j, 1) = std::log(1.5 * R * T);
        fh(i, j, 2) = std::log(r / 1e-24);
        vh(i, j) = 1;
      }
    Kokkos::deep_copy(rho, rh);
    Kokkos::deep_copy(temp, th);
    Kokkos::deep_copy(field, fh);
    Kokkos::deep_copy(valid, vh);
    map::HostGeneralEos eos;
    eos.kind = 2;
    eos.table = {rh, th, fh, vh};
    map::GeneralEos device_eos;
    device_eos.kind = 2;
    device_eos.table = {rho, temp, field, valid};
    bad += check_device_eos(eos, device_eos, 1e-12, 7000);
    double worst = 0;
    for (int k = 0; k < 100; ++k) {
      double r = std::exp(rh(0) + (.001 + .998 * k / 99.) * (rh(2) - rh(0))),
             T = 1700 + k * 281.;
      auto a = eos.from_rho_T(r, T), b = eos.from_rho_e(r, 1.5 * R * T),
           c = eos.from_rho_p(r, r * R * T);
      bad += a.status != map::GeneralStatus::ok ||
             b.status != map::GeneralStatus::ok ||
             c.status != map::GeneralStatus::ok;
      worst = std::max({worst, std::abs(a.p / (r * R * T) - 1),
                        std::abs(a.cs2 / (5. / 3 * R * T) - 1),
                        std::abs(a.cv / (1.5 * R) - 1), std::abs(b.T / T - 1),
                        std::abs(c.T / T - 1)});
    }
    for (double physical_rho : {std::exp(rh(0)), std::exp(rh(2))})
      for (double physical_T : {std::exp(th(0)), std::exp(th(5))}) {
        auto corner = eos.from_rho_T(physical_rho, physical_T);
        bad += corner.status != map::GeneralStatus::ok;
        auto scaled = eos;
        scaled.unit_density = 1e-7;
        scaled.unit_velocity = 1e6;
        auto converted =
            scaled.from_rho_T(physical_rho / scaled.unit_density, physical_T);
        bad += converted.status != map::GeneralStatus::ok;
        bad += std::abs(converted.p * scaled.unit_density * 1e12 / corner.p -
                        1) > 1e-10;
      }
    auto beyond = eos.from_rho_T(std::exp(rh(2)) * (1 + 1e-10), 8000);
    bad += beyond.status != map::GeneralStatus::out_of_range;
    auto out = eos.from_rho_T(1e-19, 8000);
    bad += out.status != map::GeneralStatus::out_of_range;
    // Closed valid cells own their shared boundary even when the canonical
    // right-hand cell is masked. Check rho and T nodes and both inverses.
    for (int axis = 0; axis < 2; ++axis) {
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 6; ++j)
          vh(i, j) = axis == 0 ? i != 2 : j != 2;
      Kokkos::deep_copy(valid, vh);
      double r = axis == 0 ? std::exp(rh(1)) : std::exp((rh(0) + rh(1)) / 2);
      double T = axis == 0 ? 3000 : std::exp(th(1));
      for (auto q : {eos.from_rho_T(r, T), eos.from_rho_e(r, 1.5 * R * T),
                     eos.from_rho_p(r, r * R * T)})
        bad +=
            q.status != map::GeneralStatus::ok || std::abs(q.T / T - 1) > 1e-10;
    }
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 6; ++j)
        vh(i, j) = 1;
    // Masked low-T end must not poison a valid interior inverse.
    for (int i = 0; i < 3; ++i)
      vh(i, 0) = 0;
    Kokkos::deep_copy(valid, vh);
    auto mid = eos.from_rho_e(1e-12, 1.5 * R * 7000);
    bad += mid.status != map::GeneralStatus::ok ||
           std::abs(mid.T / 7000 - 1) > 1e-10;
    auto low = eos.from_rho_e(1e-12, 1.5 * R * 1500);
    bad += low.status == map::GeneralStatus::ok;
    // An interior mask hole separates the two surviving temperature segments.
    for (int i = 0; i < 3; ++i)
      vh(i, 3) = 0;
    Kokkos::deep_copy(valid, vh);
    auto gap = eos.from_rho_e(1e-12, 1.5 * R * 7000);
    bad += gap.status == map::GeneralStatus::ok;
    auto upper = eos.from_rho_e(1e-12, 1.5 * R * 24000);
    bad += upper.status != map::GeneralStatus::ok;
    // Manufacture a second increasing segment with the same target energy.
    for (int i = 0; i < 3; ++i) {
      fh(i, 4, 1) = std::log(1.5 * R * 2000);
      fh(i, 5, 1) = std::log(1.5 * R * 4000);
    }
    Kokkos::deep_copy(field, fh);
    auto ambiguous = eos.from_rho_e(1e-12, 1.5 * R * 3000);
    bad += ambiguous.status != map::GeneralStatus::invalid;
    // At an exact rho node, opposite adjacent rho cells may expose different
    // valid T segments. Both roots must be considered, including indexed mode.
    for (int i = 0; i < 3; ++i) {
      fh(i, 1, 1) = std::log(1.5 * R * 4000);
      for (int j = 0; j < 6; ++j)
        vh(i, j) = i == 0 ? j <= 1 : i == 1 ? (j <= 1 || j >= 4) : j >= 4;
    }
    Kokkos::deep_copy(field, fh);
    Kokkos::deep_copy(valid, vh);
    bad += eos.from_rho_e(std::exp(rh(1)), 1.5 * R * 3000).status !=
           map::GeneralStatus::invalid;
    Kokkos::View<int **, Kokkos::LayoutRight> ranges("ranges", 2, 3);
    auto ranges_h = Kokkos::create_mirror_view(ranges);
    ranges_h(0, 0) = ranges_h(1, 0) = 1;
    ranges_h(0, 1) = 0;
    ranges_h(0, 2) = 1;
    ranges_h(1, 1) = 4;
    ranges_h(1, 2) = 5;
    Kokkos::deep_copy(ranges, ranges_h);
    eos.table.ranges = ranges_h;
    bad += eos.from_rho_e(std::exp(rh(1)), 1.5 * R * 3000).status !=
           map::GeneralStatus::invalid;
    eos.table.ranges = {};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 6; ++j) {
        fh(i, j, 2) = 1000;
        vh(i, j) = 1;
      }
    Kokkos::deep_copy(field, fh);
    Kokkos::deep_copy(valid, vh);
    auto overflow = eos.from_rho_T(1e-12, 24000);
    bad += overflow.status != map::GeneralStatus::nonfinite;
    std::cout << "manufactured_table samples=100 worst=" << worst
              << " failures=" << bad << "\n";
    bad += worst > 1e-10;
  }
  Kokkos::finalize();
  return bad ? 1 : 0;
}
