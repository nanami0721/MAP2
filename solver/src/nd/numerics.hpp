#pragma once
#include "nd/deep_forcing.hpp"
#include "nd/solar_column.hpp"
namespace map::nd {
template <class F, size_t... Axes>
inline void for_axes_impl(F &&f, std::index_sequence<Axes...>) {
  (f(std::integral_constant<int, Axes>{}), ...);
}
template <int N, class F> inline void for_axes(F &&f) {
  for_axes_impl(std::forward<F>(f), std::make_index_sequence<N>{});
}

// CPU visits contiguous x rows; GPU assigns one work item per cell/face/edge.
template <class F>
inline void traverse(const char *label, int nb, const int *shape, F f) {
  int ni = shape[0], nj = shape[1], nk = shape[2];
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace,
                               Kokkos::DefaultHostExecutionSpace>) {
    Kokkos::parallel_for(
        std::string(label), nb * nj * nk, KOKKOS_LAMBDA(int row) {
          int b = row / (nj * nk), j = row % nj, k = (row / nj) % nk;
          for (int i = 0; i < ni; ++i) {
            int x[3] = {i, j, k};
            f(b, x);
          }
        });
  } else {
    Kokkos::parallel_for(
        std::string(label), nb * ni * nj * nk, KOKKOS_LAMBDA(int t) {
          int b = t / (ni * nj * nk),
              x[3] = {t % ni, (t / ni) % nj, (t / (ni * nj)) % nk};
          f(b, x);
        });
  }
}

KOKKOS_INLINE_FUNCTION double mc(double l, double r) {
  if (l * r <= 0)
    return 0;
  double s = .5 * (l + r);
  return (s > 0 ? 1 : -1) * mind(absd(s), 2 * mind(absd(l), absd(r)));
}
inline void reconstruct(DevicePack p, int state, Grid g, bool first) {
  int n[3] = {ext(0, g.n[0], G), ext(1, g.n[1], G), ext(2, g.n[2], G)};
  int count = n[0] * n[1] * n[2];
  traverse(
      "recover_primitive", p.count, n, KOKKOS_LAMBDA(int b, int *x) {
        for (int a = 0; a < 3; ++a)
          x[a] -= ghost(a); // Outermost positive ghosts lack an extra normal
                            // face: they are not read by reconstruction.
        bool valid = true;
        if (valid) {
          Q q = recover(p, state, b, x, g);
          if (g.gravity != 0) {
            constexpr int z = Grid::vertical;
            const auto ref = g.solar_cells(g.solar_cell_index(p.starts(b, z) + x[z]));
            q[RHO] = g.relative_hydrostatic ? q[RHO] / ref.rho - 1. : q[RHO] - ref.rho;
            q[EN] = g.relative_hydrostatic ? q[EN] / ref.pressure - 1. : q[EN] - ref.pressure;
          }
          for (int v = 0; v < NQ; ++v)
            at(p.q, b, v, x) = q[v];
        }
      });
  {
    int z[3] = {ext(0, g.n[0], G - 1), ext(1, g.n[1], G - 1),
                ext(2, g.n[2], G - 1)};
    int cells = z[0] * z[1] * z[2];
    traverse(
        "MC_shared_cell_slopes", p.count, z, KOKKOS_LAMBDA(int b, int *x) {
          for (int a = 0; a < 3; ++a)
            x[a] -= (a < D ? G - 1 : 0);
          for (int d = 0; d < D; ++d) {
            int l[3] = {x[0], x[1], x[2]}, r[3] = {x[0], x[1], x[2]};
            --l[d];
            ++r[d];
            for (int v = 0; v < NQ; ++v)
              at(p.slope[d], b, v, x) =
                  first ? 0
                        : mc(at(p.q, b, v, x) - at(p.q, b, v, l),
                             at(p.q, b, v, r) - at(p.q, b, v, x));
          }
        });
  }
}
KOKKOS_INLINE_FUNCTION Q reconstructed(DevicePack p, int b, const int *x, int d,
                                       double sign, long long &fallback,
                                       const GeneralEos &eos) {
  Q q;
  for (int v = 0; v < NQ; ++v)
    q[v] = at(p.q, b, v, x) + sign * .5 * at(p.slope[d], b, v, x);
  if (!legal(q, eos)) {
    for (int v = 0; v < NQ; ++v)
      q[v] = at(p.q, b, v, x);
    ++fallback;
  }
  return q;
}
// Canonical contact tie only when opposite reconstructed velocities cancel
// below the local HLLE characteristic roundoff scale. Both v and signal_scale
// carry velocity units; no dimensional speed constant is introduced.
KOKKOS_INLINE_FUNCTION double contact_velocity(double l, double r,
                                               double signal_scale) {
  double v = .5 * (l + r);
  if (!finite(v) || !finite(signal_scale) || !(signal_scale > 0))
    return v;
  const bool opposite = (l < 0 && r > 0) || (l > 0 && r < 0);
  constexpr double eps = 2.2204460492503131e-16;
  return opposite && absd(v) <= 64 * eps * signal_scale ? 0. : v;
}
KOKKOS_INLINE_FUNCTION void restore_solar_reference(Q &q, bool relative,
                                                    double rho_ref, double p_ref) {
  if (relative) {
    q[RHO] = (1. + q[RHO]) * rho_ref;
    q[EN] = (1. + q[EN]) * p_ref;
  } else {
    q[RHO] += rho_ref;
    q[EN] += p_ref;
  }
}

template <int d>
KOKKOS_INLINE_FUNCTION bool face_traces(DevicePack p, int s, Grid g, int b, const int *x,
                                        SolarFace solar_face, Q &ql, Q &qr, bool inject_reconstruction) {
  int l[3] = {x[0], x[1], x[2]};
  --l[d];
  for (int v = 0; v < NQ; ++v) {
    ql[v] = at(p.q, b, v, l) + .5 * at(p.slope[d], b, v, l);
    qr[v] = at(p.q, b, v, x) - .5 * at(p.slope[d], b, v, x);
  }
  constexpr int z = Grid::vertical;
  auto add_reference = [&](Q &left, Q &right) {
    if (g.gravity == 0)
      return;
    restore_solar_reference(left, g.relative_hydrostatic, solar_face.rho, solar_face.pressure);
    restore_solar_reference(right, g.relative_hydrostatic, solar_face.rho, solar_face.pressure);
  };
  add_reference(ql, qr);
  if (inject_reconstruction)
    ql[EN] = -1;
  bool rec_fallback = !legal(ql, g.eos) || !legal(qr, g.eos);
  if (rec_fallback) {
    for (int v = 0; v < NQ; ++v) {
      ql[v] = at(p.q, b, v, l);
      qr[v] = at(p.q, b, v, x);
    }
    add_reference(ql, qr);
    // Far from the reference atmosphere, even a zero perturbation slope
    // can place the face outside the EOS domain. Use the physical donor.
    if constexpr (d == z) {
      if (g.gravity != 0) {
        if (!legal(ql,g.eos)) ql=recover(p,s,b,l,g);
        if (!legal(qr,g.eos)) qr=recover(p,s,b,x,g);
      }
    }
  }
  return rec_fallback;
}

// Uniform Cartesian faces have equal area. Only the owner of each lower face contributes.
inline double lower_pressure_shift(const Mesh &m, int stage) {
  constexpr int z = Grid::vertical;
  const auto g = m.g;
  const int columns = g.cells() / g.n[z];
  double sum = 0.;
  for (const auto &pack : m.packs) {
    auto p = pack.d;
    double part = 0.;
    Kokkos::parallel_reduce("lower_face_pressure", p.count * columns,
      KOKKOS_LAMBDA(int index, double &local) {
        const int b = index / columns;
        if (p.starts(b,z) != 0) return;
        int x[3];
        coord(index % columns, g.n, x);
        Q left, right;
        face_traces<z>(p,stage,g,b,x,g.solar_faces(0),left,right,false);
        local += g.lower_pressure_target - right[EN];
      }, part);
    sum += part;
  }
  MPI_Allreduce(MPI_IN_PLACE,&sum,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
  double area_count = 1.;
  for (int a = 0; a < z; ++a) area_count *= g.global[a];
  return sum / area_count;
}
template <int d>
inline void face_flux_axis(DevicePack p, int s, Grid g, bool first,
                           Kokkos::View<long long *> flags,
                           bool inject_reconstruction = false) {
  int n[3] = {g.n[0], g.n[1], g.n[2]}, lo[3] = {0, 0, 0};
  ++n[d];
  const bool uses_face_aux = g.magnetic &&
                             (g.contact || (g.gravity != 0 && d == Grid::vertical));
  if (uses_face_aux)
    for (int a = 0; a < D; ++a)
      if (a != d) {
        n[a] += 2;
        lo[a] = -1;
      }
  int cells = n[0] * n[1] * n[2];
  traverse(
      "MC_face_HLLE_or_HLLC", p.count, n, KOKKOS_LAMBDA(int b, int *x) {
        bool interior = true;
        for (int a = 0; a < 3; ++a) {
          x[a] += lo[a];
          if (a != d)
            interior &= x[a] >= 0 && x[a] < g.n[a];
        }
        long long fb = 0, bad = 0;
        Q ql, qr;
        constexpr int z = Grid::vertical;
        const int global_face = g.gravity != 0 ? p.starts(b,z) + x[z] : 0;
        SolarFace solar_face{};
        if (g.gravity != 0) {
          if constexpr (d == z) solar_face = g.solar_faces(global_face);
          else {
            auto cell = g.solar_cells(g.solar_cell_index(global_face));
            solar_face = {cell.rho, cell.pressure, 0};
          }
        }
        const bool inject = inject_reconstruction && b == 0 && d == 0 &&
                            x[0] == 0 && x[1] == 0 && x[2] == 0;
        bool rec_fallback = face_traces<d>(p,s,g,b,x,solar_face,ql,qr,inject);
        fb += rec_fallback;
        bool closed = false;
        if constexpr (d == z) {
          if (g.gravity != 0 && global_face == 0) {
            closed = g.lower_closed;
            ql = qr;
            if (closed)
              ql[MOM + z] = -qr[MOM + z];
            else {
              ql[EN] = g.uniform_lower_pressure ? g.lower_pressure_target : qr[EN] + g.lower_pressure_shift;
              if (qr[MOM + z] > 0)
                ql[RHO] = entropy_inflow_density(ql[EN], ql[RHO], g);
            }
          }
          if (g.gravity != 0 && global_face == g.global[z]) {
            closed = g.upper_closed;
            if (closed) {
              qr = ql;
              qr[MOM + z] = -ql[MOM + z];
            } else {
              if(g.snapshot_upper.extent(0)>0) {
                const int col=p.starts(b,0)+x[0];
                qr=ql;
                for(int v=0;v<4;++v) qr[v]=g.snapshot_upper(col,v);
              } else if (g.upper_local_open) {
                qr = ql;
              } else {
              const double cs = solar_face.sound_speed;
              qr = ql;
              if (ql[MOM + z] < cs) {
                // Keep the outgoing acoustic mode and extrapolate the
                // entropy mode for outflow. Incoming perturbations are zero.
                const double dp = ql[EN] - solar_face.pressure;
                const double impedance = solar_face.rho * cs;
                const double u = ql[MOM + z];
                const double outgoing = u <= -cs ? 0. : u + dp / impedance;
                const double advected_density = outgoing > 0
                    ? ql[RHO] - solar_face.rho - dp / (cs * cs) : 0.;
                qr[MOM + z] = .5 * outgoing;
                qr[EN] = solar_face.pressure + impedance * qr[MOM + z];
                qr[RHO] = solar_face.rho + advected_density +
                          (qr[EN] - solar_face.pressure) / (cs * cs);
                // The vertical-field magnetic wall preserves footpoint
                // velocities even when the normal acoustic perturbation
                // changes sign. Its Alfvénic response is reflective.
                if (outgoing <= 0 && !g.magnetic)
                  for (int a = 0; a < V; ++a)
                    if (a != z) qr[MOM + a] = 0;
                // The linear characteristic assumes small perturbations. Limit
                // its increment toward the admissible interior trace when needed.
                if (!legal(qr,g.eos)) {
                  ++fb;
                  for (int n=0;n<16 && !legal(qr,g.eos);++n)
                    for(int v=0;v<NQ;++v) qr[v]=.5*(qr[v]+ql[v]);
                  if(!legal(qr,g.eos)) qr=ql;
                }
                ql = qr;
              }
              }
            }
          }
        }
        const bool solar_vertical_boundary = g.gravity != 0 && d == z &&
            (global_face == 0 || global_face == g.global[z]);
        const bool bottom_horizontal_field =
            g.deep && solar_vertical_boundary && global_face == 0;
        if (g.magnetic) {
          ql[QB + d] = qr[QB + d] = at(p.b[s][d], b, 0, x);
          // A zero bottom normal field is a compatibility condition for CT.
          // Retain the even tangential trace and its normal magnetic pressure.
          if (bottom_horizontal_field && ql[QB + d] != 0.)
            ++bad;
          if (solar_vertical_boundary && !bottom_horizontal_field)
            for (int a = 0; a < V; ++a)
              if (a != d)
                ql[QB + a] = qr[QB + a] = 0.;
        }
        if (rec_fallback || g.gravity != 0 ? (!legal(ql, g.eos) || !legal(qr, g.eos))
                                         : (g.magnetic && !finite(at(p.b[s][d], b, 0, x))))
          ++bad;
        long long reasons[4] = {0, 0, 0, 0};
        long long hlld_pressure_rejections = 0;
        double signal_scale = 0;
        Q f = g.magnetic
                  ? riemann<d, 1>(ql, qr, d, g.eos, true, first, fb, bad,
                                  &signal_scale, g.hlld, reasons, false, true,
                                  &hlld_pressure_rejections)
                  : riemann<d, 0>(ql, qr, d, g.eos, false, first, fb, bad,
                                  nullptr, false, reasons, g.hlle, !g.davis);
        if (g.magnetic && solar_vertical_boundary)
          for (int a = 0; a < V; ++a)
            if (a != d)
              f[QB + a] = bottom_horizontal_field ? 0. : -ql[MOM + a] * ql[QB + d];
        if (closed) {
          f[RHO] = f[EN] = 0.;
          for (int a = 0; a < V; ++a)
            if (a != d) f[MOM + a] = 0.;
        }
        if constexpr (d == z) {
          if (interior && solar_vertical_boundary && !g.deep) {
            int slot[3] = {x[0], x[1], x[2]};
            slot[z] = global_face > 0;
            double enthalpy = 0., kinetic = 0., inflow_entropy_error = 0.;
            if (!closed && f[RHO] != 0.) {
              const Q q = f[RHO] > 0. ? ql : qr;
              const auto th = g.eos.from_rho_p(q[RHO], q[EN]);
              enthalpy = f[RHO] * (th.e + q[EN] / q[RHO]);
              double speed2 = 0.;
              for (int a = 0; a < V; ++a)
                speed2 += q[MOM + a] * q[MOM + a];
              kinetic = .5 * f[RHO] * speed2;
              if (global_face == 0 && f[RHO] > 0.)
                inflow_entropy_error = absd(solar_entropy(g.eos, q[RHO], th.T) -
                                            g.lower_entropy);
            }
            raw(p.solar_boundary, b, 0, slot) = enthalpy;
            raw(p.solar_boundary, b, 1, slot) = kinetic;
            raw(p.solar_boundary, b, 2, slot) = inflow_entropy_error;
          }
        }
        if (interior) {
          for (int v = 0; v < (g.magnetic ? NU : NE); ++v) {
            double fv = f[v < CB ? v : QB + D + v - CB];
            raw(p.f[d], b, v, x) = fv;
            if (!finite(fv))
              ++bad;
          }
        }
        if (uses_face_aux) {
          for (int v = 0; v < D; ++v)
            if (v != d) {
              at(p.aux[d], b, ct_slot(d, v), x) = f[QB + v];
              if (!finite(f[QB + v]))
                ++bad;
            }
          double vn = contact_velocity(ql[1 + d], qr[1 + d], signal_scale);
          at(p.aux[d], b, CT_VN, x) = vn;
          if (!finite(vn))
            ++bad;
        }
        if (fb)
          Kokkos::atomic_add(&flags(0), fb);
        if (bad)
          Kokkos::atomic_add(&flags(1), bad);
        if (flags.extent(0) >= 6)
          for (int cause = 0; cause < 4; ++cause)
            if (reasons[cause])
              Kokkos::atomic_add(&flags(2 + cause), reasons[cause]);
        if (flags.extent(0) >= 7 && hlld_pressure_rejections)
          Kokkos::atomic_add(&flags(6), hlld_pressure_rejections);
      });
}
inline void face_flux(DevicePack p, int s, Grid g, bool first,
                      Kokkos::View<long long *> flags,
                      bool inject_reconstruction = false) {
  face_flux_axis<0>(p, s, g, first, flags, inject_reconstruction);
  if constexpr (D >= 2)
    face_flux_axis<1>(p, s, g, first, flags, inject_reconstruction);
  if constexpr (D == 3)
    face_flux_axis<2>(p, s, g, first, flags, inject_reconstruction);
}

// Source-informed adaptation of MPI-AMRVAC GPLv3 contact CT, commit
// 9b88501a53ed08b30b5063daf018e30cf32e6231, mod_mhd_phys.t:8332-8490.
// Gardiner & Stone (2005), Eq.41/50. See ALGORITHM_SOURCES.md.
// The cyclic-plane extension retains the same face/cell contact stencil.
KOKKOS_INLINE_FUNCTION double contact_upwind(double v, double l, double r) {
  return v > 0 ? l : v < 0 ? r : .5 * (l + r);
}
KOKKOS_INLINE_FUNCTION double
contact_formula(const double *xf, const double *yf, const double *vx,
                const double *vy, const double *c) {
  double e = .25 * (yf[0] + yf[1] + xf[0] + xf[1]);
  e += .25 * (contact_upwind(vx[0], yf[0] - c[0], yf[1] - c[1]) +
              contact_upwind(vx[1], yf[0] - c[2], yf[1] - c[3]));
  e += .25 * (contact_upwind(vy[0], xf[0] - c[0], xf[1] - c[2]) +
              contact_upwind(vy[1], xf[0] - c[1], xf[1] - c[3]));
  return e;
}
KOKKOS_INLINE_FUNCTION double emf(Q q, int a, int b) {
  return q[1 + b] * q[QB + a] - q[1 + a] * q[QB + b];
}
// (a,b,e) is right-handed. a/b quadrant bits correspond to SW,SE,NW,NE.
KOKKOS_INLINE_FUNCTION double hll_edge(const Q *q, int a, int b, double ba0,
                                       double ba1, double bb0, double bb1,
                                       const GeneralEos &eos) {
  double ap = 0, am = 0, bp = 0, bm = 0, e[4];
  for (int t = 0; t < 4; ++t) {
    ap = maxd(ap, q[t][1 + a] + speed(q[t], a, eos, true));
    am = maxd(am, -q[t][1 + a] + speed(q[t], a, eos, true));
    bp = maxd(bp, q[t][1 + b] + speed(q[t], b, eos, true));
    bm = maxd(bm, -q[t][1 + b] + speed(q[t], b, eos, true));
    e[t] = emf(q[t], a, b);
  }
  double sx = ap + am, sy = bp + bm, wp = sx > 0 ? ap / sx : .5,
         wm = sx > 0 ? am / sx : .5, zp = sy > 0 ? bp / sy : .5,
         zm = sy > 0 ? bm / sy : .5;
  return wp * zp * e[0] + wm * zp * e[1] + wp * zm * e[2] + wm * zm * e[3] +
         (sx > 0 ? ap * am / sx : 0) * (bb1 - bb0) -
         (sy > 0 ? bp * bm / sy : 0) * (ba1 - ba0);
}
template <int e, bool Contact>
inline void edges_axis(DevicePack p, int s, Grid g, bool first,
                       Kokkos::View<long long *> flags) {
  if (!g.magnetic)
    return;
  if constexpr (edge_active(e)) {
    constexpr int a = (e + 1) % 3, b = (e + 2) % 3;
    int n[3] = {g.n[0], g.n[1], g.n[2]};
    ++n[a];
    ++n[b];
    int cells = n[0] * n[1] * n[2];
    traverse(
        "cyclic_plane_UCT_edge", p.count, n, KOKKOS_LAMBDA(int bl, int *x) {
          const auto q_view = p.q;
          int input_state = s;
          bool first_order = first;
          const GeneralEos &eos = g.eos;
          constexpr int a = (e + 1) % 3, b = (e + 2) % 3;
          constexpr int z_axis = Grid::vertical;
          const int height = p.starts(bl, z_axis) + x[z_axis];
          double result = 0;
          long long fb = 0, bad = 0;
          const bool solar_wall = g.gravity != 0 && z_axis != e &&
                                 (height == 0 || height == g.global[z_axis]);
          if (solar_wall && g.deep && height == 0) {
            // Zero tangential EMFs keep the bottom normal field fixed by curl.
            result = 0.;
          } else if (solar_wall) {
            constexpr int tangent = z_axis == a ? b : a;
            int lower[3] = {x[0], x[1], x[2]};
            --lower[tangent];
            const int component = ct_slot(z_axis, tangent);
            const double f_low = at(p.aux[z_axis], bl, component, lower);
            const double f_high = at(p.aux[z_axis], bl, component, x);
            // Both sides of an edge use the same vertical-face closure. A
            // moving footpoint transports Bn along the wall through this EMF.
            result = -.5 * eps(z_axis, tangent, e) * (f_low + f_high);
          } else if constexpr (Contact) {
            double xf[2], yf[2], vx[2], vy[2], cc[4];
            for (int k = 0; k < 2; ++k) {
              int y[3] = {x[0], x[1], x[2]};
              y[b] -= 1 - k;
              xf[k] = -at(p.aux[a], bl, ct_slot(a, b), y);
              vx[k] = at(p.aux[a], bl, CT_VN, y);
              int z[3] = {x[0], x[1], x[2]};
              z[a] -= 1 - k;
              yf[k] = at(p.aux[b], bl, ct_slot(b, a), z);
              vy[k] = at(p.aux[b], bl, CT_VN, z);
            }
            for (int k = 0; k < 4; ++k) {
              int z[3] = {x[0], x[1], x[2]};
              z[a] -= 1 - k % 2;
              z[b] -= 1 - k / 2;
              cc[k] = at(q_view, bl, 1 + b, z) * at(q_view, bl, QB + a, z) -
                      at(q_view, bl, 1 + a, z) * at(q_view, bl, QB + b, z);
            }
            result = contact_formula(xf, yf, vx, vy, cc);
          } else {
            Q q[4];
            double ba[2], bb[2];
            for (int k = 0; k < 2; ++k) {
              int y[3] = {x[0], x[1], x[2]};
              y[b] -= 1 - k;
              int yl[3] = {y[0], y[1], y[2]}, yr[3] = {y[0], y[1], y[2]};
              --yl[b];
              ++yr[b];
              ba[k] =
                  at(p.b[input_state][a], bl, 0, y) +
                  (first_order ? 0
                               : (k ? -.5 : .5) *
                                     mc(at(p.b[input_state][a], bl, 0, y) -
                                            at(p.b[input_state][a], bl, 0, yl),
                                        at(p.b[input_state][a], bl, 0, yr) -
                                            at(p.b[input_state][a], bl, 0, y)));
              int z[3] = {x[0], x[1], x[2]};
              z[a] -= 1 - k;
              int zl[3] = {z[0], z[1], z[2]}, zr[3] = {z[0], z[1], z[2]};
              --zl[a];
              ++zr[a];
              bb[k] =
                  at(p.b[input_state][b], bl, 0, z) +
                  (first_order ? 0
                               : (k ? -.5 : .5) *
                                     mc(at(p.b[input_state][b], bl, 0, z) -
                                            at(p.b[input_state][b], bl, 0, zl),
                                        at(p.b[input_state][b], bl, 0, zr) -
                                            at(p.b[input_state][b], bl, 0, z)));
            }
            for (int k = 0; k < 4; ++k) {
              int z[3] = {x[0], x[1], x[2]};
              int ia = k % 2, ib = k / 2;
              z[a] -= 1 - ia;
              z[b] -= 1 - ib;
              for (int v = 0; v < NQ; ++v)
                q[k][v] = at(q_view, bl, v, z) +
                          (ia ? -.5 : .5) * at(p.slope[a], bl, v, z) +
                          (ib ? -.5 : .5) * at(p.slope[b], bl, v, z);
              double rho_ref = 0., p_ref = 0.;
              if (g.gravity != 0) {
                if constexpr (z_axis == a || z_axis == b) {
                  const auto ref = g.solar_faces(height);
                  rho_ref = ref.rho;
                  p_ref = ref.pressure;
                } else {
                  const auto ref = g.solar_cells(height);
                  rho_ref = ref.rho;
                  p_ref = ref.pressure;
                }
                restore_solar_reference(q[k], g.relative_hydrostatic, rho_ref, p_ref);
              }
              if (!legal(q[k], eos)) {
                for (int v = 0; v < NQ; ++v)
                  q[k][v] = at(q_view, bl, v, z);
                restore_solar_reference(q[k], g.relative_hydrostatic, rho_ref, p_ref);
                ++fb;
              }
              q[k][QB + a] = ba[ib];
              q[k][QB + b] = bb[ia];
              bool admissible = legal(q[k], eos);
              if constexpr (z_axis == a || z_axis == b) {
                if (g.gravity != 0 && !admissible) {
                  // Even the zero-slope donor can leave the EOS domain when
                  // moved to the edge height. Use its physical cell state.
                  q[k] = recover(p, input_state, bl, z, g);
                  q[k][QB + a] = ba[ib];
                  q[k][QB + b] = bb[ia];
                  admissible = legal(q[k], eos);
                }
              }
              if (!admissible)
                ++bad;
            }
            result = hll_edge(q, a, b, ba[0], ba[1], bb[0], bb[1], eos);
          }
          raw(p.e[e], bl, 0, x) = result;
          if (!finite(result))
            ++bad;
          if (fb)
            Kokkos::atomic_add(&flags(0), fb);
          if (bad)
            Kokkos::atomic_add(&flags(1), bad);
        });
  }
}
template <bool Contact>
inline void edges_impl(DevicePack p, int s, Grid g, bool first,
                       Kokkos::View<long long *> flags) {
  edges_axis<0, Contact>(p, s, g, first, flags);
  edges_axis<1, Contact>(p, s, g, first, flags);
  edges_axis<2, Contact>(p, s, g, first, flags);
}

inline void edges(DevicePack p, int s, Grid g, bool first,
                  Kokkos::View<long long *> flags) {
  if (g.contact)
    edges_impl<true>(p, s, g, first, flags);
  else
    edges_impl<false>(p, s, g, first, flags);
}
template <int d>
inline void update_face_axis(DevicePack p, int stage, Grid g, double dt) {
  double a = stage ? .5 : 0, b = stage ? .5 : 1;
  int n[3] = {g.n[0], g.n[1], g.n[2]};
  ++n[d];
  int count = n[0] * n[1] * n[2];
  traverse(
      "SSPRK2_full_edge_curl", p.count, n, KOKKOS_LAMBDA(int bl, int *x) {
        double rhs = 0;
        for (int deriv = 0; deriv < D; ++deriv)
          if (deriv != d) {
            int e = 3 - d - deriv, y[3] = {x[0], x[1], x[2]};
            ++y[deriv];
            rhs -= eps(d, deriv, e) *
                   (raw(p.e[e], bl, 0, y) - raw(p.e[e], bl, 0, x)) /
                   g.dx[deriv];
          }
        at(p.b[stage + 1][d], bl, 0, x) =
            a * at(p.b[0][d], bl, 0, x) +
            b * (at(p.b[stage][d], bl, 0, x) + dt * rhs);
      });
}
inline void update(DevicePack p, int stage, Grid g, double dt) {
  int cells = g.cells();
  double a = stage ? .5 : 0, b = stage ? .5 : 1;
  traverse(
      "SSPRK2_cell", p.count, g.n, KOKKOS_LAMBDA(int bl, int *x) {
        for (int v = 0; v < (g.magnetic ? NU : NE); ++v) {
          double rhs = 0;
          for (int d = 0; d < D; ++d) {
            int y[3] = {x[0], x[1], x[2]};
            ++y[d];
            if (g.gravity != 0 && d == Grid::vertical && v == MOM + d) {
              const int i = p.starts(bl, d) + x[d];
              const double upper = raw(p.f[d], bl, v, y) - g.solar_faces(i + 1).pressure;
              const double lower = raw(p.f[d], bl, v, x) - g.solar_faces(i).pressure;
              rhs -= (upper - lower) / g.dx[d];
              const double reference_density = g.hydrostatic_reference ? g.solar_cells(i).rho : 0.;
              rhs += g.gravity * (at(p.u[stage], bl, RHO, x) - reference_density);
            } else
              rhs -= (raw(p.f[d], bl, v, y) - raw(p.f[d], bl, v, x)) / g.dx[d];
          }
          if (g.gravity != 0 && v == EN)
            rhs += solar_gravity_work_density(g, p, bl, x);
          if (g.deep && v == EN)
            rhs += deep_heat_rate(g, p, bl, x);
          at(p.u[stage + 1], bl, v, x) =
              a * at(p.u[0], bl, v, x) +
              b * (at(p.u[stage], bl, v, x) + dt * rhs);
        }
      });
  if (g.magnetic) {
    update_face_axis<0>(p, stage, g, dt);
    if constexpr (D >= 2)
      update_face_axis<1>(p, stage, g, dt);
    if constexpr (D == 3)
      update_face_axis<2>(p, stage, g, dt);
  }
}
struct Stats {
  double sum[NU + V + 1]{};
  double rho = 1e300, p = 1e300, lambda = 0, div = 0, bmax = 0,
         boundary_div = 0, chi = 0, bface_max = 0;
  long long invalid = 0;
};
struct StatsKernel {
  using value_type = Stats;
  DevicePack p;
  Grid g;
  int state;
  bool with_cfl, integrals;
  KOKKOS_INLINE_FUNCTION void init(Stats &s) const { s = Stats{}; }
  KOKKOS_INLINE_FUNCTION void join(Stats &a, const Stats &b) const {
    for (int v = 0; v < NU + V + 1; ++v)
      a.sum[v] += b.sum[v];
    a.rho = mind(a.rho, b.rho);
    a.p = mind(a.p, b.p);
    a.lambda = maxd(a.lambda, b.lambda);
    a.div = maxd(a.div, b.div);
    a.bmax = maxd(a.bmax, b.bmax);
    a.bface_max = maxd(a.bface_max, b.bface_max);
    a.boundary_div = maxd(a.boundary_div, b.boundary_div);
    a.chi = maxd(a.chi, b.chi);
    a.invalid += b.invalid;
  }
  KOKKOS_INLINE_FUNCTION void operator()(int t, Stats &out) const {
    int bl = t / g.cells(), x[3];
    coord(t % g.cells(), g.n, x);
    Q q = recover(p, state, bl, x, g);
    out.invalid += !legal(q, g.eos);
    out.rho = mind(out.rho, q[0]);
    out.p = mind(out.p, q[EN]);
    double rate = 0, div = 0, mag = 0;
    for (int d = 0; d < D; ++d) {
      if (with_cfl)
        rate += (absd(q[1 + d]) + speed(q, d, g.eos, g.magnetic)) / g.dx[d];
      if (g.magnetic) {
        int y[3] = {x[0], x[1], x[2]};
        ++y[d];
        const double lower = at(p.b[state][d], bl, 0, x);
        const double upper = at(p.b[state][d], bl, 0, y);
        div += (upper - lower) / g.dx[d];
        out.bface_max = maxd(out.bface_max, maxd(absd(lower), absd(upper)));
      }
    }
    if (with_cfl) {
      out.lambda = maxd(out.lambda, rate);
      out.invalid += !finite(rate);
    }
    out.div = maxd(out.div, absd(div));
    for (int d = 0; d < D; ++d)
      if (p.starts(bl, d) + x[d] == 0 ||
          p.starts(bl, d) + x[d] == g.global[d] - 1)
        out.boundary_div = maxd(out.boundary_div, absd(div));
    out.invalid += !finite(div);
    for (int v = 0; v < V; ++v) {
      mag += .5 * q[QB + v] * q[QB + v];
      out.bmax = maxd(out.bmax, absd(q[QB + v]));
      if (v >= D)
        out.bface_max = maxd(out.bface_max, absd(q[QB + v]));
    }
    double kinetic = 0;
    for (int v = 0; v < V; ++v)
      kinetic += .5 * q[0] * q[1 + v] * q[1 + v];
    if (g.eos.kind == 0)
      out.chi = maxd(out.chi, (kinetic + mag) / (q[EN] / (g.gamma - 1)));
    else {
      auto thermo = g.eos.from_rho_p(q[0], q[EN]);
      if (thermo.status == GeneralStatus::ok)
        out.chi = maxd(out.chi, (kinetic + mag) * absd(thermo.p_T) /
                                    (q[0] * q[EN] * thermo.cv));
      else
        ++out.invalid;
    }
    if (integrals) {
      for (int v = 0; v < (g.magnetic ? NU : NE); ++v)
        out.sum[v] += at(p.u[state], bl, v, x) * g.volume();
      for (int v = 0; v < V; ++v)
        out.sum[NU + v] += q[QB + v] * g.volume();
      out.sum[NU + V] += mag * g.volume();
    }
  }
};
inline Stats statistics(Mesh &m, int state, bool cfl = true, bool sums = true) {
  Stats total;
  StatsKernel join{DevicePack{}, m.g, 0, false, false};
  for (auto &p : m.packs) {
    Stats s;
    StatsKernel f{p.d, m.g, state, cfl, sums};
    Kokkos::parallel_reduce("fused_state_and_optional_CFL",
                            p.d.count * m.g.cells(), f, s);
    join.join(total, s);
  }
  MPI_Allreduce(MPI_IN_PLACE, total.sum, NU + V + 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  double mins[2] = {total.rho, total.p};
  MPI_Allreduce(MPI_IN_PLACE, mins, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  total.rho = mins[0];
  total.p = mins[1];
  double maxs[6] = {total.lambda, total.div, total.bmax, total.boundary_div,
                    total.chi, total.bface_max};
  MPI_Allreduce(MPI_IN_PLACE, maxs, 6, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  total.lambda = maxs[0];
  total.div = maxs[1];
  total.bmax = maxs[2];
  total.boundary_div = maxs[3];
  total.chi = maxs[4];
  total.bface_max = maxs[5];
  MPI_Allreduce(MPI_IN_PLACE, &total.invalid, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  return total;
}
inline std::array<double, NU> physical_flux(Mesh &m) {
  std::array<double, NU> total{};
  Grid g = m.g;
  bool periodic = true;
  for (int a = 0; a < D; ++a)
    periodic &= g.bc[a] == 0;
  if (periodic)
    return total;
  for (auto &pack : m.packs) {
    auto p = pack.d;
    for (int d = 0; d < D; ++d)
      if (g.bc[d] != 0) {
        int n[3] = {g.n[0], g.n[1], g.n[2]};
        ++n[d];
        int cells = n[0] * n[1] * n[2];
        for (int v = 0; v < (g.magnetic ? NU : NE); ++v) {
          double sum = 0;
          Kokkos::parallel_reduce(
              "physical_boundary_flux_budget", p.count * cells,
              KOKKOS_LAMBDA(int t, double &out) {
                int b = t / cells, x[3];
                coord(t % cells, n, x);
                int global = p.starts(b, d) + x[d];
                if (global == 0)
                  out -= raw(p.f[d], b, v, x) * g.volume() / g.dx[d];
                if (global == g.global[d])
                  out += raw(p.f[d], b, v, x) * g.volume() / g.dx[d];
              },
              sum);
          total[v] += sum;
        }
      }
  }
  MPI_Allreduce(MPI_IN_PLACE, total.data(), NU, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  return total;
}
inline double normalized_div(Stats s, Grid g) {
  double dx = g.dx[0];
  for (int d = 1; d < D; ++d)
    dx = std::min(dx, g.dx[d]);
  if (g.eos.kind == 0)
    return s.div * dx / std::max(1., s.bmax);
  if (s.bmax == 0)
    return s.div == 0 ? 0 : INFINITY;
  return s.div * dx / s.bmax;
}
// The field scale uses the evolved face fields. Cell averaging can cancel a
// staggered field and would make a weak-field normalization ambiguous.
inline double normalized_weak_field_div(const Stats &s, const Grid &g,
                                        double reference_field) {
  double dx = g.dx[0];
  for (int d = 1; d < D; ++d)
    dx = std::min(dx, g.dx[d]);
  if (reference_field == 0)
    return s.div == 0 ? 0 : INFINITY;
  return s.div * dx / reference_field;
}
inline double normalized_weak_field_div(const Stats &s, const Grid &g) {
  return normalized_weak_field_div(s, g, s.bface_max);
}
inline bool valid(Stats s, Grid g, bool cfl = true) {
  return s.invalid == 0 && normalized_div(s, g) < 1e-12 &&
         (!cfl || (finite(s.lambda) && s.lambda > 0));
}
} // namespace map::nd
