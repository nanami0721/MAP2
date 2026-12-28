#pragma once
#include "eos/free_energy.hpp"
#include "eos/ideal_gas.hpp"
#include "eos/units.hpp"
namespace map {
// All returned thermodynamic derivatives use solver rho, p, specific-e units,
// except T (K), ne (cm^-3), and temperature derivatives (per Kelvin).
enum class GeneralStatus : int {
  ok,
  invalid,
  out_of_range,
  nonfinite,
  nonconverged,
  unavailable
};
enum ThermoAvailable : unsigned {
  pressure_energy = 1,
  temperature = 2,
  electrons = 4,
  derivatives = 8
};
struct GeneralThermo {
  double p = 0, e = 0, T = 0, ne = 0, cs2 = 0, cv = 0, p_rho = 0, p_T = 0,
         e_rho = 0;
  GeneralStatus status = GeneralStatus::ok;
  unsigned available = 0;
  int iterations = 0;
};
KOKKOS_INLINE_FUNCTION bool all_available_finite(const GeneralThermo &a) {
  if (!finite(a.p) || !finite(a.e) || !finite(a.cs2))
    return false;
  if ((a.available & temperature) && !finite(a.T))
    return false;
  if ((a.available & electrons) && !finite(a.ne))
    return false;
  if (a.available & derivatives)
    return finite(a.cv) && finite(a.p_rho) && finite(a.p_T) && finite(a.e_rho);
  return true;
}
// Canonicalize only representational roundoff at a declared log-coordinate
// boundary (<=8double epsilon*max(1,|boundary|)); larger excursions fail.
KOKKOS_INLINE_FUNCTION bool canonical_coordinate(double &x, double lo,
                                                 double hi) {
  constexpr double eps = 2.2204460492503131e-16;
  if (x < lo) {
    if (lo - x > 8 * eps * maxd(1., absd(lo)))
      return false;
    x = lo;
  }
  if (x > hi) {
    if (x - hi > 8 * eps * maxd(1., absd(hi)))
      return false;
    x = hi;
  }
  return true;
}
KOKKOS_INLINE_FUNCTION bool near_coordinate(double x, double node) {
  return absd(x - node) <= 8 * 2.2204460492503131e-16 * maxd(1., absd(node));
}
template <class MemorySpace> struct SolarTableViews {
  Kokkos::View<const double *, MemorySpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>> logrho,
      logT;
  Kokkos::View<const double ***, Kokkos::LayoutRight, MemorySpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      logfields;
  Kokkos::View<const unsigned char **, Kokkos::LayoutRight, MemorySpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      valid;
  Kokkos::View<const int **, Kokkos::LayoutRight, MemorySpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ranges;
};
template <class MemorySpace> struct GeneralEosIn {
  SolarTableViews<MemorySpace> table;
  FreeEnergyTableViews<MemorySpace> potential;
  int inverse_max_iterations = 96;
  int kind = 0; // ideal_gas=0, hydrogen_saha=1; unavailable tables fail closed.
  double gamma = 5. / 3, unit_density = 1, unit_length = 1, unit_velocity = 1;
  static constexpr double kb = 1.380649e-16, h = 6.62607015e-27;
  static constexpr double me = 9.1093837139e-28, mh = 1.6735575e-24;
  static constexpr double chi = 13.598434599702 * 1.602176634e-12;
  KOKKOS_INLINE_FUNCTION GeneralEosIn() = default;
  // Preserve legacy test and ideal numerical interfaces.
  KOKKOS_INLINE_FUNCTION GeneralEosIn(double g) : gamma(g) {}
  KOKKOS_INLINE_FUNCTION CgsUnitAdapter units() const {
    return {unit_density, unit_length, unit_velocity};
  }
  KOKKOS_INLINE_FUNCTION double bad_value() const { return NAN; }
  KOKKOS_INLINE_FUNCTION GeneralThermo table_rho_T(double rho, double T,
                                                   int fixed_i = -1,
                                                   int fixed_j = -1) const {
    GeneralThermo a;
    a.T = T;
    if (!finite(rho) || !finite(T)) {
      a.status = GeneralStatus::nonfinite;
      return a;
    }
    if (!(rho > 0) || !(T > 0)) {
      a.status = GeneralStatus::invalid;
      return a;
    }
    int nr = table.logrho.extent(0), nt = table.logT.extent(0);
    if (nr < 2 || nt < 2) {
      a.status = GeneralStatus::unavailable;
      return a;
    }
    double rc = rho * unit_density, lr = Kokkos::log(rc), lt = Kokkos::log(T);
    if (!canonical_coordinate(lr, table.logrho(0), table.logrho(nr - 1)) ||
        !canonical_coordinate(lt, table.logT(0), table.logT(nt - 1))) {
      a.status = GeneralStatus::out_of_range;
      return a;
    }
    int i = 0, j = 0, hi = nr - 1;
    while (hi - i > 1) {
      int m = (i + hi) / 2;
      if (table.logrho(m) <= lr)
        i = m;
      else
        hi = m;
    }
    hi = nt - 1;
    while (hi - j > 1) {
      int m = (j + hi) / 2;
      if (table.logT(m) <= lt)
        j = m;
      else
        hi = m;
    }
    if (i + 1 < nr - 1 && near_coordinate(lr, table.logrho(i + 1))) {
      lr = table.logrho(i + 1);
      ++i;
    } else if (near_coordinate(lr, table.logrho(i)))
      lr = table.logrho(i);
    if (j + 1 < nt - 1 && near_coordinate(lt, table.logT(j + 1))) {
      lt = table.logT(j + 1);
      ++j;
    } else if (near_coordinate(lt, table.logT(j)))
      lt = table.logT(j);
    if (fixed_i >= 0)
      i = fixed_i;
    if (fixed_j >= 0)
      j = fixed_j;
    int chosen_i = -1, chosen_j = -1;
    for (int ci = 0; ci < 2; ++ci)
      for (int cj = 0; cj < 2; ++cj) {
        if (ci &&
            (fixed_i >= 0 || i == 0 || !near_coordinate(lr, table.logrho(i))))
          continue;
        if (cj &&
            (fixed_j >= 0 || j == 0 || !near_coordinate(lt, table.logT(j))))
          continue;
        int ii = i - ci, jj = j - cj;
        bool valid = true;
        for (int di = 0; di < 2; ++di)
          for (int dj = 0; dj < 2; ++dj)
            valid &= table.valid(ii + di, jj + dj) != 0;
        if (valid && chosen_i < 0) {
          chosen_i = ii;
          chosen_j = jj;
        }
      }
    if (chosen_i < 0) {
      a.status = GeneralStatus::invalid;
      return a;
    }
    i = chosen_i;
    j = chosen_j;
    double dr = table.logrho(i + 1) - table.logrho(i),
           dt = table.logT(j + 1) - table.logT(j);
    double x = (lr - table.logrho(i)) / dr, y = (lt - table.logT(j)) / dt;
    double value[3], rd[3], td[3];
    for (int f = 0; f < 3; ++f) {
      double f00 = table.logfields(i, j, f), f01 = table.logfields(i, j + 1, f),
             f10 = table.logfields(i + 1, j, f),
             f11 = table.logfields(i + 1, j + 1, f);
      value[f] = Kokkos::exp((1 - x) * ((1 - y) * f00 + y * f01) +
                             x * ((1 - y) * f10 + y * f11));
      rd[f] = value[f] * ((1 - y) * (f10 - f00) + y * (f11 - f01)) / dr / rc;
      td[f] = value[f] * ((1 - x) * (f01 - f00) + x * (f11 - f10)) / dt / T;
    }
    double v2 = units().specific_energy(), pc = value[0], ec = value[1];
    double cs = rd[0] + td[0] * (pc / (rc * rc) - rd[1]) / td[1];
    a.p = pc / (unit_density * v2);
    a.e = ec / v2;
    a.ne = value[2];
    a.cs2 = cs / v2;
    a.cv = td[1] / v2;
    a.p_rho = rd[0] / v2;
    a.p_T = td[0] / (unit_density * v2);
    a.e_rho = rd[1] * unit_density / v2;
    a.available = pressure_energy | temperature | electrons | derivatives;
    if (!all_available_finite(a))
      a.status = GeneralStatus::nonfinite;
    else if (!(a.cv > 0) || !(a.p_rho > 0) || !(a.cs2 > 0))
      a.status = GeneralStatus::invalid;
    return a;
  }
  KOKKOS_INLINE_FUNCTION GeneralThermo potential_rho_T(double rho, double T,
                                                       int fixed_i = -1,
                                                       int fixed_j = -1) const {
    GeneralThermo a;
    a.T = T;
    auto q =
        sample_free_energy(potential, rho * unit_density, T, fixed_i, fixed_j);
    if (q.status != FreeEnergySample::ok) {
      a.status = q.status == FreeEnergySample::invalid ? GeneralStatus::invalid
                 : q.status == FreeEnergySample::out_of_range
                     ? GeneralStatus::out_of_range
                 : q.status == FreeEnergySample::nonfinite
                     ? GeneralStatus::nonfinite
                     : GeneralStatus::unavailable;
      return a;
    }
    const double rc = rho * unit_density, v2 = units().specific_energy();
    const double cv = (q.fy - q.fyy) / T, pr = q.fx + q.fxx,
                 pt = rc * q.fxy / T;
    a.p = rc * q.fx / (unit_density * v2);
    a.e = (q.f - q.fy) / v2;
    a.ne = q.ne;
    a.cv = cv / v2;
    a.p_rho = pr / v2;
    a.p_T = pt / (unit_density * v2);
    a.e_rho = (q.fx - q.fxy) / rc * unit_density / v2;
    a.cs2 = (pr + q.fxy * q.fxy / (q.fy - q.fyy)) / v2;
    a.available = pressure_energy | temperature | electrons | derivatives;
    if (!all_available_finite(a))
      a.status = GeneralStatus::nonfinite;
    else if (!(a.p > 0) || !(a.e > 0) || !(a.cv > 0) || !(a.p_rho > 0) ||
             !(a.p_T > 0) || !(a.cs2 > 0) || !(a.ne > 0))
      a.status = GeneralStatus::invalid;
    return a;
  }
  KOKKOS_INLINE_FUNCTION GeneralThermo from_rho_T(double rho, double T) const {
    if (kind == 3)
      return potential_rho_T(rho, T);
    if (kind == 2)
      return table_rho_T(rho, T);
    GeneralThermo a;
    a.T = T;
    if (!finite(rho) || !finite(T)) {
      a.status = GeneralStatus::nonfinite;
      return a;
    }
    if (!(rho > 0) || !(T > 0)) {
      a.status = GeneralStatus::invalid;
      return a;
    }
    if (kind != 1) {
      a.status = GeneralStatus::unavailable;
      return a;
    }
    if (T < 1 || T > 1e9) {
      a.status = GeneralStatus::out_of_range;
      return a;
    }
    double rc = rho * unit_density, n = rc / mh;
    double logS =
        1.5 * Kokkos::log(2 * 3.14159265358979323846 * me * kb * T / (h * h)) -
        chi / (kb * T);
    double lr = logS - Kokkos::log(n), x;
    // Stable positive quadratic root of x²/(1-x)=S/n.
    if (lr > 0) {
      double inv = Kokkos::exp(-lr);
      x = 2 / (1 + Kokkos::sqrt(1 + 4 * inv));
    } else {
      double r = Kokkos::exp(lr);
      x = 2 * Kokkos::sqrt(r) / (Kokkos::sqrt(r) + Kokkos::sqrt(r + 4));
    }
    double f = x * (1 - x) / (2 - x), xt = f * (1.5 / T + chi / (kb * T * T)),
           xr = -f / rc;
    double R = kb / mh, theta = chi / kb, v2 = units().specific_energy();
    double pc = rc * R * T * (1 + x), ec = R * (1.5 * T * (1 + x) + theta * x);
    double cv = R * (1.5 * (1 + x) + (1.5 * T + theta) * xt);
    double pr = R * T * (1 + x + rc * xr), pt = rc * R * (1 + x + T * xt),
           er = R * (1.5 * T + theta) * xr;
    double cs2 = pr + pt * (pc / (rc * rc) - er) / cv;
    a.p = pc / (unit_density * v2);
    a.e = ec / v2;
    a.ne = n * x;
    a.cs2 = cs2 / v2;
    a.cv = cv / v2;
    a.p_rho = pr / v2;
    a.p_T = pt / (unit_density * v2);
    a.e_rho = er * unit_density / v2;
    a.available = pressure_energy | temperature | electrons | derivatives;
    if (!all_available_finite(a))
      a.status = GeneralStatus::nonfinite;
    else if (!(cv > 0) || !(pr > 0) || !(cs2 > 0))
      a.status = GeneralStatus::invalid;
    return a;
  }
  KOKKOS_INLINE_FUNCTION GeneralThermo potential_inverse(
      double rho, double value, bool energy, double guess = 0) const {
    // Independent polynomial evaluations can differ by roundoff at an
    // envelope endpoint. Accept only a residual below the public 1e-10
    // inversion budget; interior Newton iterations retain the tighter test.
    constexpr double endpoint_tolerance = 1e-11;
    GeneralThermo a;
    if (!finite(rho) || !finite(value)) {
      a.status = GeneralStatus::nonfinite;
      return a;
    }
    if (!(rho > 0) || !(value > 0)) {
      a.status = GeneralStatus::invalid;
      return a;
    }
    const int nr = potential.logrho.extent(0), nt = potential.logT.extent(0);
    if (nr < 2 || nt < 2) {
      a.status = GeneralStatus::unavailable;
      return a;
    }
    double x = Kokkos::log(rho * unit_density);
    if (!potential_coordinate(x, potential.logrho(0),
                              potential.logrho(nr - 1))) {
      a.status = GeneralStatus::out_of_range;
      return a;
    }
    int primary = potential_interval(x, potential.logrho), selected = -1,
        first = -1, last = -1;
    if (primary + 1 < nr - 1 &&
        potential_near(x, potential.logrho(primary + 1))) {
      x = potential.logrho(primary + 1);
      ++primary;
    } else if (potential_near(x, potential.logrho(primary)))
      x = potential.logrho(primary);
    for (int candidate = 0; candidate < 2; ++candidate) {
      if (candidate &&
          (primary == 0 || !potential_near(x, potential.logrho(primary))))
        break;
      int i = primary - candidate;
      int count = potential.ranges.extent(0) == size_t(nr - 1)
                      ? potential.ranges(i, 0)
                      : nt - 1;
      for (int segment = 0; segment < count; ++segment) {
        int begin = potential.ranges.extent(0) == size_t(nr - 1)
                        ? potential.ranges(i, 1 + 2 * segment)
                        : segment;
        int end = potential.ranges.extent(0) == size_t(nr - 1)
                      ? potential.ranges(i, 2 + 2 * segment)
                      : segment + 1;
        auto left =
            potential_rho_T(rho, Kokkos::exp(potential.logT(begin)), i, begin);
        auto right =
            potential_rho_T(rho, Kokkos::exp(potential.logT(end)), i, end - 1);
        if (left.status != GeneralStatus::ok ||
            right.status != GeneralStatus::ok)
          continue;
        double lv = energy ? left.e : left.p, rv = energy ? right.e : right.p;
        if (value < lv * (1 - endpoint_tolerance) ||
            value > rv * (1 + endpoint_tolerance) || !(rv > lv))
          continue;
        if (first >= 0) {
          // Without a segment index, adjacent cells may share one exact root.
          if (begin != last || absd(value - lv) > endpoint_tolerance * value) {
            a.status = GeneralStatus::invalid;
            return a;
          }
          continue;
        }
        selected = i;
        first = begin;
        last = end;
      }
      if (first >= 0)
        break;
    }
    if (first < 0) {
      a.status = GeneralStatus::out_of_range;
      return a;
    }
    while (last - first > 1) {
      int middle = (first + last) / 2;
      auto q = potential_rho_T(rho, Kokkos::exp(potential.logT(middle)),
                               selected, middle);
      if (q.status != GeneralStatus::ok)
        return q;
      if ((energy ? q.e : q.p) <= value)
        first = middle;
      else
        last = middle;
    }
    double lo = Kokkos::exp(potential.logT(first)),
           hi = Kokkos::exp(potential.logT(last));
    auto left = potential_rho_T(rho, lo, selected, first),
         right = potential_rho_T(rho, hi, selected, first);
    if (left.status != GeneralStatus::ok)
      return left;
    if (right.status != GeneralStatus::ok)
      return right;
    if (absd(value - (energy ? left.e : left.p)) <= endpoint_tolerance * value)
      return potential_rho_T(rho, lo);
    if (absd(value - (energy ? right.e : right.p)) <=
        endpoint_tolerance * value)
      return potential_rho_T(rho, hi);
    double T = guess > lo && guess < hi ? guess : Kokkos::sqrt(lo * hi);
    for (int it = 1; it <= inverse_max_iterations; ++it) {
      a = potential_rho_T(rho, T, selected, first);
      a.iterations = it;
      if (a.status != GeneralStatus::ok)
        return a;
      double current = energy ? a.e : a.p;
      if (absd(current - value) <= 2e-13 * value)
        return a;
      if (current > value)
        hi = T;
      else
        lo = T;
      double derivative = energy ? a.cv : a.p_T;
      double next = Kokkos::log(T) -
                    Kokkos::log(current / value) * current / (T * derivative);
      if (!finite(next) || next <= Kokkos::log(lo) || next >= Kokkos::log(hi) ||
          it % 8 == 0)
        next = .5 * (Kokkos::log(lo) + Kokkos::log(hi));
      T = Kokkos::exp(next);
    }
    a.status = GeneralStatus::nonconverged;
    return a;
  }
  KOKKOS_INLINE_FUNCTION GeneralThermo inverse(double rho, double value,
                                               bool energy,
                                               double guess = 0) const {
    if (kind == 3)
      return potential_inverse(rho, value, energy, guess);
    GeneralThermo a;
    if (!finite(rho) || !finite(value)) {
      a.status = GeneralStatus::nonfinite;
      return a;
    }
    if (!(rho > 0) || !(value > 0)) {
      a.status = GeneralStatus::invalid;
      return a;
    }
    double lo = 1, hi = 1e9;
    if (kind == 1) {
      double R = kb / mh, theta = chi / kb,
             physical = value * units().specific_energy();
      if (!finite(physical)) {
        a.status = GeneralStatus::nonfinite;
        return a;
      }
      if (energy) {
        lo = maxd(1., (physical / R - theta) / 3.);
        hi = mind(1e9, physical / (1.5 * R));
      } else {
        double neutral_T = physical / (rho * R);
        lo = maxd(1., neutral_T / 2);
        hi = mind(1e9, neutral_T);
      }
      if (!canonical_coordinate(lo, 1., 1e9) ||
          !canonical_coordinate(hi, 1., 1e9) || !(lo <= hi)) {
        a.status = GeneralStatus::out_of_range;
        return a;
      }
    }
    int table_i = -1, table_j = -1;
    if (kind == 2) {
      int nr = table.logrho.extent(0), nt = table.logT.extent(0);
      if (nr < 2 || nt < 2) {
        a.status = GeneralStatus::unavailable;
        return a;
      }
      double lr = Kokkos::log(rho * unit_density);
      if (!canonical_coordinate(lr, table.logrho(0), table.logrho(nr - 1))) {
        a.status = GeneralStatus::out_of_range;
        return a;
      }
      int i = 0, high = nr - 1;
      while (high - i > 1) {
        int m = (i + high) / 2;
        if (table.logrho(m) <= lr)
          i = m;
        else
          high = m;
      }
      if (i + 1 < nr - 1 && near_coordinate(lr, table.logrho(i + 1))) {
        lr = table.logrho(i + 1);
        ++i;
      } else if (near_coordinate(lr, table.logrho(i)))
        lr = table.logrho(i);
      int primary_i = i;
      double selected_logT = 0;
      for (int candidate = 0; candidate < 2; ++candidate) {
        if (candidate) {
          if (primary_i == 0 || !near_coordinate(lr, table.logrho(primary_i)))
            break;
          i = primary_i - 1;
        }
        double x =
            (lr - table.logrho(i)) / (table.logrho(i + 1) - table.logrho(i));
        int f = energy ? 1 : 0;
        double scale = energy ? units().specific_energy() : units().pressure();
        if (!finite(value * scale)) {
          a.status = GeneralStatus::nonfinite;
          return a;
        }
        double target = Kokkos::log(value * scale);
        if (table.ranges.extent(0) == size_t(nr - 1)) {
          int count = table.ranges(i, 0);
          for (int segment = 0; segment < count; ++segment) {
            int first = table.ranges(i, 1 + 2 * segment),
                last = table.ranges(i, 2 + 2 * segment);
            double v0 = (1 - x) * table.logfields(i, first, f) +
                        x * table.logfields(i + 1, first, f);
            double v1 = (1 - x) * table.logfields(i, last, f) +
                        x * table.logfields(i + 1, last, f);
            double trial_target = target;
            if (!canonical_coordinate(trial_target, v0, v1))
              continue;
            while (last - first > 1) {
              int middle = (first + last) / 2;
              double vm = (1 - x) * table.logfields(i, middle, f) +
                          x * table.logfields(i + 1, middle, f);
              if (vm <= trial_target)
                first = middle;
              else
                last = middle;
            }
            double left = (1 - x) * table.logfields(i, first, f) +
                          x * table.logfields(i + 1, first, f);
            double right = (1 - x) * table.logfields(i, first + 1, f) +
                           x * table.logfields(i + 1, first + 1, f);
            double root = table.logT(first) +
                          (trial_target - left) / (right - left) *
                              (table.logT(first + 1) - table.logT(first));
            if (table_j >= 0) {
              if (!near_coordinate(root, selected_logT)) {
                a.status = GeneralStatus::invalid;
                return a;
              }
              continue;
            }
            selected_logT = root;
            table_i = i;
            table_j = first;
            lo = Kokkos::exp(table.logT(first));
            hi = Kokkos::exp(table.logT(first + 1));
          }
        } else {
          for (int j = 0; j < nt - 1; ++j) {
            bool valid = true;
            for (int di = 0; di < 2; ++di)
              for (int dj = 0; dj < 2; ++dj)
                valid &= table.valid(i + di, j + dj) != 0;
            if (!valid)
              continue;
            double v0 = (1 - x) * table.logfields(i, j, f) +
                        x * table.logfields(i + 1, j, f);
            double v1 = (1 - x) * table.logfields(i, j + 1, f) +
                        x * table.logfields(i + 1, j + 1, f);
            if (!(v1 > v0))
              continue;
            double cell_target = target;
            if (!canonical_coordinate(cell_target, v0, v1))
              continue;
            double root =
                table.logT(j) + (cell_target - v0) / (v1 - v0) *
                                    (table.logT(j + 1) - table.logT(j));
            if (table_j >= 0) {
              // Adjacent temperature/rho cells may own the same root.
              if (!near_coordinate(root, selected_logT)) {
                a.status = GeneralStatus::invalid;
                return a;
              }
              continue;
            }
            selected_logT = root;
            table_i = i;
            table_j = j;
            lo = Kokkos::exp(table.logT(j));
            hi = Kokkos::exp(table.logT(j + 1));
          }
        }
      }
      if (table_j < 0) {
        a.status = GeneralStatus::out_of_range;
        return a;
      }
    }
    auto l = kind == 2 ? table_rho_T(rho, lo, table_i, table_j)
                       : from_rho_T(rho, lo);
    auto r = kind == 2 ? table_rho_T(rho, hi, table_i, table_j)
                       : from_rho_T(rho, hi);
    if (l.status != GeneralStatus::ok)
      return l;
    if (r.status != GeneralStatus::ok)
      return r;
    double lv = energy ? l.e : l.p, rv = energy ? r.e : r.p;
    if (absd(value - lv) <= 2e-13 * value)
      return kind == 2 ? table_rho_T(rho, l.T) : l;
    if (absd(value - rv) <= 2e-13 * value)
      return kind == 2 ? table_rho_T(rho, r.T) : r;
    if (value < lv || value > rv) {
      a.status = GeneralStatus::out_of_range;
      return a;
    }
    double T = (guess > lo && guess < hi) ? guess : Kokkos::sqrt(lo * hi);
    for (int it = 1; it <= inverse_max_iterations; ++it) {
      a = kind == 2 ? table_rho_T(rho, T, table_i, table_j)
                    : from_rho_T(rho, T);
      a.iterations = it;
      if (a.status != GeneralStatus::ok)
        return a;
      double v = energy ? a.e : a.p, res = v - value;
      if (absd(res) <= 2e-13 * value) {
        if (kind == 2 &&
            (near_coordinate(Kokkos::log(T), table.logT(table_j)) ||
             near_coordinate(Kokkos::log(T), table.logT(table_j + 1))))
          return table_rho_T(rho, T);
        return a;
      }
      if (res > 0)
        hi = T;
      else
        lo = T;
      double deriv = energy ? a.cv : a.p_T;
      double loglo = Kokkos::log(lo), loghi = Kokkos::log(hi);
      // Newton on the log target residual scales pressure and specific energy
      // uniformly across the full physical envelope. Periodic bisection ensures
      // finite bracket contraction even for a stalled Newton sequence.
      double next = Kokkos::log(T) - Kokkos::log(v / value) * v / (T * deriv);
      if (!finite(next) || next <= loglo || next >= loghi || it % 8 == 0)
        next = .5 * (loglo + loghi);
      T = Kokkos::exp(next);
    }
    a.status = GeneralStatus::nonconverged;
    return a;
  }
  KOKKOS_INLINE_FUNCTION GeneralThermo from_rho_e(double rho, double e,
                                                  double guess = 0) const {
    if (kind)
      return inverse(rho, e, true, guess);
    GeneralThermo a;
    a.p = (gamma - 1) * rho * e;
    a.e = e;
    a.cs2 = gamma * (gamma - 1) * e;
    a.available = pressure_energy;
    if (!finite(rho) || !finite(e) || !all_available_finite(a))
      a.status = GeneralStatus::nonfinite;
    else if (rho <= 1e-12 || a.p <= 1e-12)
      a.status = GeneralStatus::out_of_range;
    return a;
  }
  KOKKOS_INLINE_FUNCTION GeneralThermo from_rho_p(double rho, double p,
                                                  double guess = 0) const {
    if (kind)
      return inverse(rho, p, false, guess);
    GeneralThermo a;
    a.p = p;
    a.e = p / ((gamma - 1) * rho);
    a.cs2 = gamma * p / rho;
    a.available = pressure_energy;
    if (!finite(rho) || !finite(p) || !all_available_finite(a))
      a.status = GeneralStatus::nonfinite;
    else if (rho <= 1e-12 || p <= 1e-12)
      a.status = GeneralStatus::out_of_range;
    return a;
  }
  KOKKOS_INLINE_FUNCTION bool valid_rho_p(double rho, double p) const {
    return from_rho_p(rho, p).status == GeneralStatus::ok;
  }
};
using EosDeviceMemory = Kokkos::DefaultExecutionSpace::memory_space;
using GeneralEos = GeneralEosIn<EosDeviceMemory>;
using HostGeneralEos = GeneralEosIn<Kokkos::HostSpace>;
} // namespace map
