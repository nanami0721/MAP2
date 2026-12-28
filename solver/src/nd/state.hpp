#pragma once
#include "core/config.hpp"
#include "eos/general.hpp"
#include "eos/load_table.hpp"
#include "eos/load_free_energy.hpp"
#include "rt/load_opacity.hpp"
#include <array>
#include <mpi.h>
#include <vector>
namespace map::nd {
using Array = Kokkos::View<double *****, Kokkos::LayoutRight>;
struct Q {
  double x[NQ]{};
  KOKKOS_INLINE_FUNCTION double &operator[](int n) { return x[n]; }
  KOKKOS_INLINE_FUNCTION double operator[](int n) const { return x[n]; }
};
KOKKOS_INLINE_FUNCTION bool legal(const Q &q, const GeneralEos &eos) {
  for (int n = 0; n < NQ; ++n)
    if (!finite(q[n]))
      return false;
  if (eos.kind == 0)
    return q[0] > 1e-12 && q[EN] > 1e-12;
  return q[0] > 0 && q[EN] > 0 && eos.valid_rho_p(q[0], q[EN]);
}
template <class MemorySpace>
KOKKOS_INLINE_FUNCTION Q conserved(const Q &q,
                                   const GeneralEosIn<MemorySpace> &eos,
                                   bool magnetic,
                                   const GeneralThermo *cached = nullptr) {
  Q u;
  u[0] = q[0];
  double k = 0, b = 0;
  for (int d = 0; d < V; ++d) {
    u[1 + d] = q[0] * q[1 + d];
    u[QB + d] = q[QB + d];
    k += q[1 + d] * q[1 + d];
    if (magnetic)
      b += q[QB + d] * q[QB + d];
  }
  double thermal = q[EN] / (eos.gamma - 1);
  if (eos.kind != 0) {
    auto thermo = cached ? *cached : eos.from_rho_p(q[0], q[EN]);
    thermal =
        thermo.status == GeneralStatus::ok ? q[0] * thermo.e : eos.bad_value();
  }
  u[EN] = thermal + .5 * (q[0] * k + b);
  return u;
}
KOKKOS_INLINE_FUNCTION double speed(const Q &q, int d, const GeneralEos &eos,
                                    bool magnetic,
                                    const GeneralThermo *cached = nullptr) {
  auto thermo = cached ? *cached : eos.from_rho_p(q[0], q[EN]);
  double a = thermo.status == GeneralStatus::ok ? thermo.cs2 : eos.bad_value();
  if (!magnetic)
    return Kokkos::sqrt(a);
  double b = 0;
  for (int v = 0; v < V; ++v)
    b += q[QB + v] * q[QB + v];
  b /= q[0];
  double disc = (a + b) * (a + b) - 4 * a * q[QB + d] * q[QB + d] / q[0];
  return Kokkos::sqrt(.5 * (a + b + Kokkos::sqrt(maxd(0., disc))));
}
KOKKOS_INLINE_FUNCTION Q flux(const Q &q, int d, const GeneralEos &eos,
                              bool magnetic,
                              const GeneralThermo *cached = nullptr) {
  Q u = conserved(q, eos, magnetic, cached), f;
  double b = 0, vb = 0;
  for (int a = 0; a < V; ++a) {
    if (magnetic) {
      b += q[QB + a] * q[QB + a];
      vb += q[1 + a] * q[QB + a];
    }
  }
  double pt = q[EN] + .5 * b;
  f[0] = q[0] * q[1 + d];
  for (int a = 0; a < V; ++a) {
    f[1 + a] = q[0] * q[1 + a] * q[1 + d] + (a == d ? pt : 0) -
               (magnetic ? q[QB + a] * q[QB + d] : 0);
    if (magnetic)
      f[QB + a] = q[1 + d] * q[QB + a] - q[1 + a] * q[QB + d];
  }
  f[EN] = (u[EN] + pt) * q[1 + d] - (magnetic ? q[QB + d] * vb : 0);
  return f;
}
// Miyoshi & Kusano (2005) five-wave construction, independently expressed
// with EOS checks on all selected star states; degeneracy returns to HLLE.
KOKKOS_INLINE_FUNCTION bool hlld_flux(const Q &l, const Q &r, int d,
                                      const GeneralEos &eos, double sl,
                                      double sr, const Q &ul, const Q &ur,
                                      const Q &fl, const Q &fr, Q &result,
                                      long long *pressure_rejections = nullptr) {
  double bn = l[QB + d], bl2 = 0, br2 = 0;
  for (int a = 0; a < V; ++a) {
    bl2 += l[QB + a] * l[QB + a];
    br2 += r[QB + a] * r[QB + a];
  }
  double ptl = l[EN] + .5 * bl2, ptr = r[EN] + .5 * br2;
  double dl = l[0] * (sl - l[1 + d]), dr = r[0] * (sr - r[1 + d]),
         den = dr - dl;
  if (absd(den) <= 1e-14 * maxd(absd(dl) + absd(dr), 1e-300))
    return false;
  double sm = (dr * r[1 + d] - dl * l[1 + d] + ptl - ptr) / den;
  double pts = (dr * ptl - dl * ptr + dl * dr * (r[1 + d] - l[1 + d])) / den;
  if (!finite(sm) || !finite(pts) || sm < sl || sm > sr)
    return false;
  Q us[2], alfven_invariant[2];
  double root[2], sa[2], thermal[2];
  double sign = bn >= 0 ? 1 : -1;
  bool admissible_star_pressure = true;
  for (int side = 0; side < 2; ++side) {
    const Q &q = side ? r : l, &u = side ? ur : ul;
    double sk = side ? sr : sl, v = q[1 + d], delta = sk - sm;
    if (absd(delta) <= 1e-14 * maxd(absd(sk) + absd(sm), 1e-300))
      return false;
    double rho = q[0] * (sk - v) / delta,
           Dn = q[0] * (sk - v) * delta - bn * bn;
    if (!(rho > (eos.kind == 0 ? 1e-12 : 0)) || !finite(rho))
      return false;
    // Bn=0 has coincident Alfven/contact waves and a well-defined single-star
    // branch; no division by Bn or cancellation of those speeds is required.
    if (absd(Dn) <= 1e-14 * maxd(q[0] * (sk - v) * (sk - v) + bn * bn, 1e-300))
      return false;
    root[side] = Kokkos::sqrt(rho);
    double direction = side ? 1 : -1;
    double signed_alfven = direction * absd(bn) / root[side];
    sa[side] = sm + signed_alfven;
    Q &st = us[side];
    st[0] = rho;
    double vb = 0, vsbs = 0, transverse = 0, magnetic_pressure_twice = 0;
    double energy_coupling = bn / (rho * delta);
    double magnetic_factor = Dn / (rho * delta * delta);
    double invariant_factor = (sm - v) / (delta + signed_alfven);
    for (int a = 0; a < V; ++a) {
      double va = a == d ? sm : q[1 + a] - bn * q[QB + a] * (sm - v) / Dn;
      double ba =
          a == d ? bn : q[QB + a] * (q[0] * (sk - v) * (sk - v) - bn * bn) / Dn;
      st[1 + a] = rho * va;
      st[QB + a] = ba;
      vb += q[1 + a] * q[QB + a];
      vsbs += va * ba;
      magnetic_pressure_twice += ba * ba;
      if (a != d) {
        // Complete the square in the single-star thermal energy. The
        // combination va + energy_coupling * ba equals its upstream value.
        double coupled_velocity = q[1 + a] + energy_coupling * q[QB + a];
        transverse += rho * coupled_velocity * coupled_velocity +
                      magnetic_factor * ba * ba;
        // Factor Dn in sqrt(rho) * va + direction * sign(Bn) * ba.
        // The remaining denominator adds two speeds of the same sign.
        alfven_invariant[side][a] =
            root[side] * q[1 + a] +
            direction * sign * q[QB + a] * (1 + invariant_factor);
      }
    }
    // Both fast waves use the same total pressure. If magnetic pressure
    // alone exhausts it, the implied gas pressure cannot be positive.
    admissible_star_pressure &= pts > .5 * magnetic_pressure_twice;
    const double pt = side ? ptr : ptl;
    st[EN] = ((sk - v) * u[EN] - pt * v + pts * sm + bn * (vb - vsbs)) / delta;
    double energy_base = ((sk - v) * u[EN] - pt * v + pts * sm +
                          bn * (vb - sm * bn)) / delta;
    thermal[side] = energy_base - .5 * (rho * sm * sm + bn * bn + transverse);
    if (eos.from_rho_e(rho, thermal[side] / rho).status != GeneralStatus::ok)
      return false;
  }
  if (sa[0] >= 0 || sa[1] <= 0) {
    int side = sa[0] >= 0 ? 0 : 1;
    const Q &u = side ? ur : ul, &f = side ? fr : fl;
    double sk = side ? sr : sl;
    for (int n = 0; n < NQ; ++n)
      result[n] = f[n] + sk * (us[side][n] - u[n]);
  } else {
    int side = sm >= 0 ? 0 : 1;
    double rho = us[side][0], sum = root[0] + root[1];
    double kin = rho * sm * sm, mag = bn * bn, vbss = sm * bn;
    result[0] = rho * sm;
    for (int a = 0; a < V; ++a) {
      double vd = sm, bd = bn;
      if (a != d) {
        double wl = alfven_invariant[0][a], wr = alfven_invariant[1][a];
        vd = (wl + wr) / sum;
        bd = sign * (root[0] * wr - root[1] * wl) / sum;
        kin += rho * vd * vd;
        mag += bd * bd;
        vbss += vd * bd;
      }
      result[1 + a] = result[0] * vd + (a == d ? pts : 0) - bn * bd;
      result[QB + a] = sm * bd - bn * vd;
    }
    // Alfven jumps preserve internal energy. The physical flux in the
    // double-star state is the sum of the two Rankine–Hugoniot jumps.
    double energy = thermal[side] + .5 * (kin + mag);
    if (eos.from_rho_e(rho, (energy - .5 * (kin + mag)) / rho).status !=
        GeneralStatus::ok)
      return false;
    result[EN] = sm * (energy + pts) - bn * vbss;
  }
  for (int n = 0; n < NQ; ++n)
    if (!finite(result[n]))
      return false;
  if (!admissible_star_pressure) {
    if (pressure_rejections)
      ++*pressure_rejections;
    return false;
  }
  return true;
}
template <int Axis = -1, int Magnetic = -1>
KOKKOS_INLINE_FUNCTION Q
riemann(const Q &l, const Q &r, int d, const GeneralEos &eos, bool magnetic,
        bool force, long long &fallback, long long &fail,
        double *signal_scale = nullptr, bool use_hlld = false,
        long long *reasons = nullptr, bool configured_hlle = false,
        bool pvrs_estimator = true,
        long long *hlld_pressure_rejections = nullptr) {
  if constexpr (Axis >= 0)
    d = Axis;
  if constexpr (Magnetic >= 0)
    magnetic = Magnetic;
  auto tl = eos.from_rho_p(l[0], l[EN]), tr = eos.from_rho_p(r[0], r[EN]);
  Q ul = conserved(l, eos, magnetic, &tl),
    ur = conserved(r, eos, magnetic, &tr), fl = flux(l, d, eos, magnetic, &tl),
    fr = flux(r, d, eos, magnetic, &tr), f;
  double cl = speed(l, d, eos, magnetic, &tl),
         cr = speed(r, d, eos, magnetic, &tr);
  double sl = mind(l[1 + d] - cl, r[1 + d] - cr),
         sr = maxd(l[1 + d] + cl, r[1 + d] + cr);
  bool pvrs_failed = false;
  bool zero_field = true;
  for (int a = 0; a < V; ++a)
    zero_field &= l[QB + a] == 0 && r[QB + a] == 0;
  if (pvrs_estimator && eos.kind != 0 &&
      (!magnetic || (use_hlld && zero_field))) {
    // Coleman2020 AppendixA8-A17. For exact B=0 the HLLD system reduces
    // to hydrodynamics and may use the same estimator. Finite B retains
    // Per-side Davis fast bounds, as in the Athena++ HLLD implementation
    // citing Miyoshi & Kusano (2005), Eq.67; no MHD PVRS is assumed.
    double rhobar = .5 * (l[0] + r[0]), abar = .5 * (cl + cr);
    double ppv =
        .5 * (l[EN] + r[EN]) - .5 * (r[1 + d] - l[1 + d]) * rhobar * abar;
    double upv =
        .5 * (l[1 + d] + r[1 + d]) - .5 * (r[EN] - l[EN]) / (rhobar * abar);
    double rhol = l[0] + (l[1 + d] - upv) * rhobar / abar;
    double rhor = r[0] + (upv - r[1 + d]) * rhobar / abar;
    auto pl = eos.from_rho_p(rhol, ppv), pr = eos.from_rho_p(rhor, ppv);
    if (pl.status != GeneralStatus::ok || pr.status != GeneralStatus::ok) {
      // These are approximate Riemann states, not accepted cell states.
      // An inadmissible estimate selects counted HLLE with Davis bounds.
      pvrs_failed = true;
    } else {
      double gl = rhol * pl.cs2 / ppv, gr = rhor * pr.cs2 / ppv;
      double ql =
          ppv <= l[EN]
              ? 1
              : Kokkos::sqrt(1 + (gl + 1) / (2 * gl) * (ppv / l[EN] - 1));
      double qr =
          ppv <= r[EN]
              ? 1
              : Kokkos::sqrt(1 + (gr + 1) / (2 * gr) * (ppv / r[EN] - 1));
      double estimate_left = l[1 + d] - cl * ql,
             estimate_right = r[1 + d] + cr * qr;
      if (!finite(estimate_left) || !finite(estimate_right) ||
          estimate_left >= estimate_right || upv < estimate_left ||
          upv > estimate_right)
        pvrs_failed = true;
      else {
        sl = estimate_left;
        sr = estimate_right;
      }
    }
  }
  if (pvrs_failed && reasons)
    ++reasons[0];
  if (signal_scale)
    *signal_scale = maxd(absd(l[1 + d]) + cl, absd(r[1 + d]) + cr);
  if (sl >= 0)
    return fl;
  if (sr <= 0)
    return fr;
  if (magnetic && use_hlld && !force && !pvrs_failed) {
    if (hlld_flux(l, r, d, eos, sl, sr, ul, ur, fl, fr, f,
                  hlld_pressure_rejections))
      return f;
    ++fallback;
    if (reasons)
      ++reasons[1];
  }
  bool use_hlle = magnetic || force || pvrs_failed || configured_hlle;
  if (!use_hlle) {
    double dl = l[0] * (sl - l[1 + d]), dr = r[0] * (sr - r[1 + d]),
           den = dl - dr;
    if (absd(den) <=
        64 * 2.2204460492503131e-16 * maxd(absd(dl) + absd(dr), 1e-300))
      use_hlle = true;
    else {
      double sm = (r[EN] - l[EN] + dl * l[1 + d] - dr * r[1 + d]) / den;
      if (!finite(sm) || sm < sl || sm > sr)
        use_hlle = true;
      else {
        Q q = sm >= 0 ? l : r, u = sm >= 0 ? ul : ur, ff = sm >= 0 ? fl : fr,
          star;
        double sk = sm >= 0 ? sl : sr, v = q[1 + d], delta = sk - sm;
        if (absd(delta) <=
            64 * 2.2204460492503131e-16 * maxd(absd(sk) + absd(sm), 1e-300))
          use_hlle = true;
        else {
          star[0] = q[0] * (sk - v) / delta;
          double ps = q[EN] + q[0] * (sk - v) * (sm - v);
          double ke = 0;
          for (int n = 0; n < V; ++n) {
            star[1 + n] = star[0] * (n == d ? sm : q[1 + n]);
            ke += star[1 + n] * star[1 + n] / star[0];
          }
          star[EN] = ((sk - v) * u[EN] - q[EN] * v + ps * sm) / delta;
          auto st = eos.from_rho_e(star[0], (star[EN] - .5 * ke) / star[0]);
          double p =
              eos.kind == 0
                  ? (eos.gamma - 1) * (star[EN] - .5 * ke)
                  : (st.status == GeneralStatus::ok ? st.p : eos.bad_value());
          if (!finite(ps) || ps <= (eos.kind == 0 ? 1e-12 : 0) || !finite(p) ||
              p <= (eos.kind == 0 ? 1e-12 : 0) ||
              star[0] <= (eos.kind == 0 ? 1e-12 : 0))
            use_hlle = true;
          else {
            for (int n = 0; n < NE; ++n) {
              f[n] = ff[n] + sk * (star[n] - u[n]);
              if (!finite(f[n]))
                ++fail;
            }
            return f;
          }
        }
      }
    }
  }
  if ((!magnetic && !configured_hlle) || (magnetic && (pvrs_failed || force))) {
    ++fallback;
    if (reasons && !pvrs_failed)
      ++reasons[force ? 3 : 2];
  }
  double a = mind(sl, 0), b = maxd(sr, 0), den = b - a;
  if (absd(den) <=
      64 * 2.2204460492503131e-16 * maxd(absd(a) + absd(b), 1e-300)) {
    ++fail;
    return f;
  }
  for (int n = 0; n < NQ; ++n) {
    f[n] = (b * fl[n] - a * fr[n] + a * b * (ur[n] - ul[n])) / den;
    if (!finite(f[n]))
      ++fail;
  }
  return f;
}
struct SolarCell {
  double rho, pressure, thermal;
};
struct SolarFace {
  double rho, pressure, sound_speed;
};
struct Grid {
  int n[3], global[3], nb[3];
  double lo[3], dx[3], gamma;
  GeneralEos eos;
  bool magnetic, contact, hlld, hlle, davis;
  int bc[3];
  static constexpr int vertical = D - 1;
  bool deep = false;
  bool relative_hydrostatic = false, upper_local_open = false;
  bool uniform_lower_pressure = false;
  double lower_pressure_target = 0., lower_pressure_shift = 0.;
  double gravity = 0, lower_entropy = 0, lower_temperature = 0, upper_temperature = 0;
  bool lower_closed = true, upper_closed = true, hydrostatic_reference = true;
  Kokkos::View<const SolarCell *> solar_cells;
  Kokkos::View<const SolarFace *> solar_faces;
  Kokkos::View<const double *[2]> deep_heat_rates;
  Kokkos::View<const double *[4]> snapshot_upper;
  KOKKOS_INLINE_FUNCTION int solar_cell_index(int i) const {
    const int nz = global[vertical];
    if (deep) {
      // Interior entries retain their physical indices. Wall ghosts are
      // appended in order of increasing distance from each wall.
      if (i < 0)
        return nz - 1 - i;
      if (i >= nz)
        return G + i;
      return i;
    }
    return i < 0 ? 0 : i >= nz ? nz - 1 : i;
  }
  explicit Grid(const Config &c)
      : n{c.bx, c.by, c.bz}, global{c.nx, c.ny, c.nz},
        lo{c.xmin, c.ymin, c.zmin}, dx{c.dx(), c.dy(), c.dz()}, gamma(c.gamma),
        magnetic(c.physics == "ideal_mhd"),
        contact(c.ct == "uct_contact" && D >= 2),
        deep(c.problem == "deep_convection") {
    hlld = c.riemann == "hlld_general";
    hlle = c.riemann == "hlle_general";
    davis = c.riemann == "hllc_davis";
    if (deep) {
      gravity = -1.;
      relative_hydrostatic = true;
    }
    eos.gamma = c.gamma;
    eos.kind = c.eos == "ideal_gas"
                   ? 0
                   : (c.eos == "hydrogen_saha"
                          ? 1
                          : (c.eos == "solar_free_energy_table" ? 3 : 2));
    eos.unit_density = c.unit_density;
    eos.unit_length = c.unit_length;
    eos.unit_velocity = c.unit_velocity;
    std::string bs[3] = {c.bcx, c.bcy, c.bcz};
    for (int d = 0; d < 3; ++d) {
      nb[d] = global[d] / n[d];
      bc[d] = bs[d] == "periodic" ? 0 : bs[d] == "outflow" ? 1 : 2;
    }
  }
  KOKKOS_INLINE_FUNCTION double volume() const {
    double r = 1;
    for (int d = 0; d < D; ++d)
      r *= dx[d];
    return r;
  }
  KOKKOS_INLINE_FUNCTION int cells() const { return n[0] * n[1] * n[2]; }
};
// Each Pack owns its independent resident Views. Unused directions are never
// allocated.
using Handle = Kokkos::View<double *****, Kokkos::LayoutRight,
                            Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
struct DevicePack {
  Handle u[3], b[3][D], q, slope[D], f[D], aux[D], e[3], solar_boundary;
  int count = 0;
  Kokkos::View<const int *[3], Kokkos::MemoryTraits<Kokkos::Unmanaged>> starts;
};
struct Block {
  int id, owner, pack, slot, start[3];
};
struct Pack {
  DevicePack d;
  std::vector<Array> owners;
  Kokkos::View<int *[3]> starts;
  std::vector<Block> blocks;
};
KOKKOS_INLINE_FUNCTION double &at(const Handle &a, int b, int v, const int *x) {
  return a(b, v, x[2] + ghost(2), x[1] + ghost(1), x[0] + G);
}
KOKKOS_INLINE_FUNCTION double &raw(const Handle &a, int b, int v,
                                   const int *x) {
  return a(b, v, x[2], x[1], x[0]);
}
KOKKOS_INLINE_FUNCTION void coord(int t, const int *n, int *x) {
  x[0] = t % n[0];
  x[1] = (t / n[0]) % n[1];
  x[2] = t / (n[0] * n[1]);
}
KOKKOS_INLINE_FUNCTION Q recover(const DevicePack &p, int s, int b,
                                 const int *x, const Grid &g) {
  Q q;
  q[0] = at(p.u[s], b, 0, x);
  double k = 0, m = 0;
  for (int a = 0; a < V; ++a) {
    q[1 + a] = at(p.u[s], b, 1 + a, x) / q[0];
    k += q[1 + a] * q[1 + a];
    if (g.magnetic) {
      if (a < D) {
        int y[3] = {x[0], x[1], x[2]};
        ++y[a];
        q[QB + a] = .5 * (at(p.b[s][a], b, 0, x) + at(p.b[s][a], b, 0, y));
      } else
        q[QB + a] = at(p.u[s], b, CB + a - D, x);
      m += q[QB + a] * q[QB + a];
    }
  }
  double thermal = (at(p.u[s], b, EN, x) - .5 * q[0] * k) - .5 * m;
  if (g.eos.kind == 0)
    q[EN] = (g.gamma - 1) * thermal;
  else {
    auto t = g.eos.from_rho_e(q[0], thermal / q[0]);
    q[EN] = t.status == GeneralStatus::ok ? t.p : g.eos.bad_value();
  }
  return q;
}
struct Mesh {
  Config c;
  std::string binary_sha256, input_sha256;
  Grid g;
  LoadedSolarTable table_owner;
  LoadedFreeEnergyTable potential_owner;
  rt::LoadedOpacity opacity_owner;
  int rank, size;
  std::vector<Block> all;
  std::vector<Pack> packs;
  std::vector<Array> radiation_diagnostics;
  long long radiation_diagnostic_version=-1;
  Kokkos::View<DevicePack *> device;
  // Keep host EOS handles out of Grid, which is captured by device kernels.
  // The loaded table owners keep both sets of const views alive.
  HostGeneralEos host_eos() const {
    HostGeneralEos eos(g.eos.gamma);
    eos.kind = g.eos.kind;
    eos.inverse_max_iterations = g.eos.inverse_max_iterations;
    eos.unit_density = g.eos.unit_density;
    eos.unit_length = g.eos.unit_length;
    eos.unit_velocity = g.eos.unit_velocity;
    eos.table = table_owner.host_views;
    eos.potential = potential_owner.host_views;
    return eos;
  }

  explicit Mesh(Config cfg) : c(cfg), g(c) {
    if (c.eos == "solar_lte_table") {
      table_owner = load_solar_table(c.eos_table, c.eos_table_sha256);
      const auto &loaded = table_owner;
      g.eos.table = loaded.views;
      c.eos_atomic_sha256 = loaded.atomic;
      c.eos_abundance_sha256 = loaded.abundance;
      c.eos_energy_zero = loaded.energy_zero;
    }
    if (c.eos == "solar_free_energy_table") {
      potential_owner = load_free_energy_table(c.eos_table, c.eos_table_sha256);
      g.eos.potential = potential_owner.views;
      c.eos_atomic_sha256 = potential_owner.atomic;
      c.eos_abundance_sha256 = potential_owner.abundance;
      c.eos_energy_zero = potential_owner.energy_zero;
    }
    if(c.radiation&&c.opacity_model=="continuum_table") {
      std::string error;
      try {
        rt::OpacityIdentity identity{c.eos_table_sha256,c.eos_atomic_sha256,c.eos_abundance_sha256,
                                     c.eos_energy_zero,c.opacity_model_sha256};
        opacity_owner=rt::load_opacity_table(c.opacity_table,c.opacity_table_sha256,identity,
          c.opacity_qualification,c.opacity_acceptance,c.opacity_acceptance_sha256);
        c.opacity_acceptance_report_sha256=opacity_owner.acceptance_report_sha256;
      }catch(const std::exception &e){error=e.what();}
      int bad=!error.empty();MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
      if(bad)throw std::runtime_error(error.empty()?"opacity table initialization failed on another rank":error);
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    packs.resize(c.packs);
    int total = g.nb[0] * g.nb[1] * g.nb[2];
    std::vector<int> local(size, 0);
    std::vector<std::vector<int>> slots(size, std::vector<int>(c.packs));
    for (int id = 0; id < total; ++id) {
      Block b{};
      b.id = id; // Balanced contiguous, including empty ranks.
      int base = total / size, extra = total % size;
      b.owner = id < (base + 1) * extra
                    ? id / (base + 1)
                    : extra + (id - (base + 1) * extra) / base;
      b.pack = local[b.owner]++ % c.packs;
      b.slot = slots[b.owner][b.pack]++;
      int z[3];
      coord(id, g.nb, z);
      for (int a = 0; a < 3; ++a)
        b.start[a] = z[a] * g.n[a];
      all.push_back(b);
      if (b.owner == rank)
        packs[b.pack].blocks.push_back(b);
    }
    for (auto &p : packs) {
      auto alloc = [&](const char *label, int nb, int nv, int nz, int ny,
                       int nx) {
        p.owners.emplace_back(std::string(label), nb, nv, nz, ny, nx);
        return Handle(p.owners.back());
      };
      auto &v = p.d;
      v.count = p.blocks.size();
      p.starts = Kokkos::View<int *[3]>("block_starts", v.count);
      auto sh = Kokkos::create_mirror_view(p.starts);
      for (int b = 0; b < v.count; ++b)
        for (int a = 0; a < 3; ++a)
          sh(b, a) = p.blocks[b].start[a];
      Kokkos::deep_copy(p.starts, sh);
      v.starts = p.starts;
      int n[3] = {ext(0, g.n[0], G), ext(1, g.n[1], G), ext(2, g.n[2], G)};
      int nv = g.magnetic ? NU : NE;
      for (int s = 0; s < 3; ++s) {
        v.u[s] = alloc("U", v.count, nv, n[2], n[1], n[0]);
        Kokkos::deep_copy(v.u[s], NAN);
        if (g.magnetic)
          for (int a = 0; a < D; ++a) {
            int z[3] = {n[0], n[1], n[2]};
            ++z[a];
            v.b[s][a] = alloc("face_B", v.count, 1, z[2], z[1], z[0]);
            Kokkos::deep_copy(v.b[s][a], NAN);
          }
      }
      if (c.problem == "solar_column") {
        int shape[3] = {g.n[0], g.n[1], g.n[2]};
        shape[Grid::vertical] = 2;
        v.solar_boundary = alloc("solar_boundary_flux_aux", v.count, 3,
                                shape[2], shape[1], shape[0]);
      }
      v.q = alloc("primitive", v.count, NQ, n[2], n[1], n[0]);
      for (int a = 0; a < D; ++a) {
        v.slope[a] = alloc("MC_slope", v.count, NQ, n[2], n[1], n[0]);
        int z[3] = {g.n[0], g.n[1], g.n[2]};
        ++z[a];
        v.f[a] = alloc("face_flux", v.count, nv, z[2], z[1], z[0]);
        if (g.magnetic && (g.contact ||
                          ((g.deep || c.problem == "solar_column") && a == Grid::vertical))) {
          int z2[3] = {n[0], n[1], n[2]};
          ++z2[a];
          v.aux[a] = alloc("face_induction_flux_velocity", v.count, CT_NVAR,
                           z2[2], z2[1], z2[0]);
        }
      }
      if (g.magnetic)
        for (int e = 0; e < 3; ++e)
          if (edge_active(e)) {
            int z[3] = {g.n[0], g.n[1], g.n[2]};
            for (int a = 0; a < D; ++a)
              z[a] += (a != e);
            v.e[e] = alloc("edge_E", v.count, 1, z[2], z[1], z[0]);
          }
    }
    refresh();
  }
  void commit() {
    for (auto &p : packs) {
      std::swap(p.d.u[0], p.d.u[2]);
      if (g.magnetic)
        for (int a = 0; a < D; ++a)
          std::swap(p.d.b[0][a], p.d.b[2][a]);
    }
    auto views = device;
    bool mag = g.magnetic;
    Kokkos::parallel_for(
        "commit_accepted_state_handles", packs.size(), KOKKOS_LAMBDA(int i) {
          auto temp = views(i).u[0];
          views(i).u[0] = views(i).u[2];
          views(i).u[2] = temp;
          if (mag)
            for (int a = 0; a < D; ++a) {
              auto t = views(i).b[0][a];
              views(i).b[0][a] = views(i).b[2][a];
              views(i).b[2][a] = t;
            }
        });
  }
  void refresh() {
    device = Kokkos::View<DevicePack *>("Pack_handles", packs.size());
    auto h = Kokkos::create_mirror_view(device);
    for (size_t p = 0; p < packs.size(); ++p)
      h(p) = packs[p].d;
    Kokkos::deep_copy(device, h);
  }
};
} // namespace map::nd
