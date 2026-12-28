#pragma once
#include "nd/deep_background.hpp"
#include "nd/solar_column.hpp"
namespace map::nd {
inline Q initial(const double *pos, const Config &c, double time = 0,
                 const HostGeneralEos &eos = HostGeneralEos{}) {
  constexpr double pi = 3.14159265358979323846;
  double x = pos[0], y = pos[1], z = pos[2];
  Q q;
  q[0] = 1;
  q[EN] = c.pressure;
  double vel[3] = {c.velocity_x, c.velocity_y, c.velocity_z},
         mag[3] = {c.magnetic_x, c.magnetic_y, c.magnetic_z};
  bool m = c.physics == "ideal_mhd";
  if (!m && c.problem == "smooth_advection") {
    vel[0] = .7;
    vel[1] = .3;
    vel[2] = .2;
  }
  for (int a = 0; a < V; ++a) {
    q[1 + a] = vel[a];
    if (m)
      q[QB + a] = mag[a];
  }
  if(c.problem=="radiation_wave"||c.problem=="radiation_shock") {
    if(eos.kind==0&&!(c.radiation_mu>0))throw std::runtime_error("physical ideal radiation initialization requires explicit mu");
    auto pressure=[&](double rho,double T) {
      if(eos.kind==0)return rho*GeneralEos::kb*T/(c.radiation_mu*GeneralEos::mh*c.unit_velocity*c.unit_velocity);
      auto value=eos.from_rho_T(rho,T);return value.status==GeneralStatus::ok?value.p:NAN;
    };
    if(c.problem=="radiation_shock") {
      bool left=x<.5*(c.xmin+c.xmax);
      q[0]=left?c.radiation_density:c.radiation_right_density;
      q[EN]=pressure(q[0],left?c.radiation_temperature:c.radiation_right_temperature);
      for(int a=0;a<V;++a) {
        q[1+a]=a==0?(left?c.velocity_x:c.radiation_right_velocity_x):0;
        q[QB+a]=m&&a==1?c.magnetic_y:0;
      }
    } else {
      if(c.wave_direction!="x"&&c.wave_direction!="diagonal")throw std::runtime_error("radiation_wave supports x or diagonal direction");
      bool diagonal=c.wave_direction=="diagonal";
      double phase=2*pi*(x-c.xmin)/(c.xmax-c.xmin)+c.radiation_phase;
      if(diagonal)phase+=2*pi*(y-c.ymin)/(c.ymax-c.ymin);
      double cosine=std::cos(phase),sine=std::sin(phase),basep=pressure(c.radiation_density,c.radiation_temperature);
      double cs2=eos.kind==0?eos.gamma*basep/c.radiation_density:eos.from_rho_T(c.radiation_density,c.radiation_temperature).cs2;
      double magnetic=m?c.magnetic_y:0;
      double speed=std::sqrt(cs2+magnetic*magnetic/c.radiation_density);
      double velocity=c.amp*speed*(c.radiation_wave_velocity_real*cosine-c.radiation_wave_velocity_imag*sine);
      double T=c.radiation_temperature*(1+c.amp*(c.radiation_wave_temperature_real*cosine-c.radiation_wave_temperature_imag*sine));
      q[0]=c.radiation_density*(1+c.amp*cosine);q[EN]=pressure(q[0],T);
      for(int a=0;a<V;++a){q[1+a]=0;q[QB+a]=0;}
      if(diagonal) {
        q[1]=q[2]=velocity/std::sqrt(2.);
        if(m){q[QB]=-magnetic*(1+c.amp*cosine)/std::sqrt(2.);q[QB+1]=-q[QB];}
      }else {
        q[1]=velocity;
        if(m&&V>=2)q[QB+1]=magnetic*(1+c.amp*cosine);
      }
    }
  } else if (c.problem == "radiation_thermal" || c.problem == "radiation_flow") {
    if (c.problem == "radiation_thermal" && !c.radiation)
      throw std::runtime_error("radiation_thermal requires radiation=gray_lte");
    if(eos.kind==0&&!(c.radiation_mu>0))
      throw std::runtime_error("physical ideal radiation initialization requires explicit mu");
    q[0]=c.radiation_density;
    double phase = 2*pi*c.radiation_wave_mode*(x-c.xmin)/(c.xmax-c.xmin)+c.radiation_phase;
    double temperature = c.radiation_temperature*(1+c.amp*std::cos(phase));
    if (eos.kind == 0)
      q[EN] = q[0]*GeneralEos::kb*temperature/
              (c.radiation_mu*GeneralEos::mh*c.unit_velocity*c.unit_velocity);
    else {
      auto thermo = eos.from_rho_T(q[0], temperature);
      q[EN] = thermo.status == GeneralStatus::ok ? thermo.p : NAN;
    }
  } else if (c.problem.find("hydrogen_shock") != std::string::npos) {
    bool left = x < .5;
    int test = c.problem.back() - '0';
    if (test == 7) {
      q[0] = left ? 1.08 : 1.;
      q[EN] = left ? .95 : 1.;
      for (int a = 0; a < V; ++a) {
        double velocity[3] = {1.2, .01, .5},
               field_left[3] = {.5641895835477563, 1.0155413, .56418958},
               field_right[3] = {.5641895835477563, 1.1283792, .56418958};
        q[1 + a] = left ? velocity[a] : 0;
        q[QB + a] = left ? field_left[a] : field_right[a];
      }
    } else {
      const double rhol[6] = {1e-7, 4e-6, 8e-7, 5e-7, 8e-5, 6e-5};
      const double rhor[6] = {1.25e-8, 4e-8, 4e-7, 4e-7, 8e-5, 8e-5};
      const double vl[6] = {0, 0, 1.1, 1.5, -.8, -.5},
                   vr[6] = {0, 0, -1.7, -1.8, .8, .9};
      const double tl[6] = {.15, .12, .006, .006, .095, .095},
                   tr[6] = {.062, .019, .006, .006, .095, .095};
      q[0] = left ? rhol[test - 1] : rhor[test - 1];
      for (int a = 0; a < V; ++a) {
        q[1 + a] = a == 0 ? (left ? vl[test - 1] : vr[test - 1]) : 0;
        q[QB + a] = m ? mag[a] : 0;
      }
      HostGeneralEos benchmark;
      benchmark.kind = 1;
      benchmark.unit_density = c.unit_density;
      benchmark.unit_velocity = c.unit_velocity;
      auto thermo =
          benchmark.from_rho_T(q[0], (left ? tl[test - 1] : tr[test - 1]) *
                                         GeneralEos::chi / GeneralEos::kb);
      q[EN] = thermo.status == GeneralStatus::ok ? thermo.p : NAN;
    }
  } else if (c.problem.find("lte_dissociation_shock") != std::string::npos ||
             c.problem.find("lte_ionization_shock") != std::string::npos) {
    bool ionization = c.problem.find("ionization_shock") != std::string::npos;
    q[0] = 1;
    double temperature = ionization ? 7000 : 2500;
    for (int a = 0; a < V; ++a) {
      q[1 + a] = a == 0 ? (x < .5 ? 1 : -1) * (ionization ? 2 : 1) : 0;
      q[QB + a] = m ? mag[a] : 0;
    }
    auto thermo = eos.from_rho_T(q[0], temperature);
    q[EN] = thermo.status == GeneralStatus::ok ? thermo.p : NAN;
  } else if (c.problem == "lte_contact" || c.problem == "mhd_lte_contact") {
    q[0] = x < .5 ? 1 : .5;
    q[EN] = c.pressure;
    for (int a = 0; a < V; ++a) {
      q[1 + a] = a == 0 ? c.velocity_x : 0;
      q[QB + a] = m ? mag[a] : 0;
    }
  } else if (c.problem == "sound_wave" || c.problem == "mhd_sound_wave") {
    auto base = eos.from_rho_p(1., c.pressure);
    double phase = 2 * pi * (x - c.xmin) / (c.xmax - c.xmin),
           wave = c.amp * std::sin(phase);
    double transverse = (m && V >= 2) ? c.magnetic_y : 0;
    double velocity = std::sqrt(base.cs2 + transverse * transverse);
    q[0] = 1 + wave;
    q[EN] = c.pressure + base.cs2 * wave;
    for (int a = 0; a < V; ++a) {
      q[1 + a] = a == 0 ? velocity * wave : 0;
      q[QB + a] = m ? (a == 1 ? transverse * (1 + wave) : 0) : 0;
    }
    if (base.status != GeneralStatus::ok)
      q[EN] = NAN;
  } else if (c.problem == "mhd_entropy" || c.problem == "smooth_advection") {
    double phase = 0, lo[3] = {c.xmin, c.ymin, c.zmin},
           hi[3] = {c.xmax, c.ymax, c.zmax};
    for (int a = 0; a < D; ++a)
      phase += (pos[a] - lo[a] - vel[a] * time) / (hi[a] - lo[a]);
    q[0] = 1 + (m ? .01 : .2) * std::sin(2 * pi * phase);
  } else if (c.problem == "diagnostic_field") {
    q[1] = std::sin(2 * pi * y);
    if constexpr (V >= 2)
      q[2] = std::sin(4 * pi * x);
    if constexpr (V == 3)
      q[3] = 0;
    q[EN] = 2.5;
  } else if (c.problem == "mhd_abc") {
    for (int a = 0; a < V; ++a) {
      q[QB + a] = .1 * (std::sin(2 * pi * pos[(a + 2) % 3]) +
                        std::cos(2 * pi * pos[(a + 1) % 3]));
      q[1 + a] = .1 * std::sin(2 * pi * (pos[(a + 1) % 3] + pos[(a + 2) % 3]));
    }
  } else if (c.problem == "alfven") {
    int d = c.wave_direction == "y" ? 1 : c.wave_direction == "z" ? 2 : 0;
    double dir[3] = {0, 0, 0};
    dir[d] = 1;
    double phase = 2 * pi * (pos[d] - time), s = .1 * std::sin(phase),
           t = .1 * std::cos(phase);
    if (c.wave_direction == "diagonal") {
      dir[0] = dir[1] = 1 / std::sqrt(2.);
      phase = 2 * pi * (x + y) - 2 * pi * std::sqrt(2.) * time;
      s = .1 * std::sin(phase);
      t = .1 * std::cos(phase);
      q[QB] = dir[0] - dir[1] * s;
      q[QB + 1] = dir[1] + dir[0] * s;
      q[QB + 2] = t;
      q[1] = dir[1] * s;
      q[2] = -dir[0] * s;
      q[3] = -t;
    } else {
      int a = (d + 1) % 3, b = (d + 2) % 3;
      q[QB + d] = 1;
      q[QB + a] = s;
      q[QB + b] = t;
      q[1 + d] = 0;
      q[1 + a] = -s;
      q[1 + b] = -t;
    }
    q[EN] = .1;
  } else if (c.problem == "brio_wu" || c.problem == "sod" ||
             c.problem == "sod_y") {
    int d = c.problem == "sod_y" ? 1
                                 : (c.wave_direction == "y"   ? 1
                                    : c.wave_direction == "z" ? 2
                                                              : 0);
    bool left = pos[d] < .5;
    q[0] = left ? 1 : .125;
    q[EN] = left ? 1 : .1;
    for (int a = 0; a < V; ++a) {
      q[1 + a] = 0;
      if (m)
        q[QB + a] = a == d ? .75 : (a == (d + 1) % V ? (left ? 1 : -1) : 0);
    }
  } else if (c.problem == "orszag_tang") {
    q[0] = 25 / (36 * pi);
    q[EN] = 5 / (12 * pi);
    for (int a = 0; a < V; ++a)
      q[1 + a] = q[QB + a] = 0;
    q[1] = -std::sin(2 * pi * y);
    q[2] = std::sin(2 * pi * x);
    q[QB] = -std::sin(2 * pi * y) / std::sqrt(4 * pi);
    q[QB + 1] = std::sin(4 * pi * x) / std::sqrt(4 * pi);
  } else if (c.problem == "field_loop") {
    q[0] = q[EN] = 1;
    for (int a = 0; a < V; ++a)
      q[1 + a] = q[QB + a] = 0;
    q[1] = 2;
    q[2] = 1;
  } else if (c.problem == "mhd_khi" || c.problem == "khi_periodic_smooth_v1") {
    double f = .5 *
               (1 + std::tanh(std::cos(2 * pi * (y - .5)) / (2 * pi * c.a))),
           cy = std::cos(2 * pi * y) / (2 * pi * c.sigma),
           w = std::exp(-cy * cy);
    q[0] = 1 + f;
    q[1] = f - .5;
    q[2] = c.amp * std::sin(c.kx * x) * w *
           (1 + c.perturb_z * std::cos(2 * pi * z));
    if constexpr (V == 3)
      q[3] =
          c.perturb_z * c.amp * std::sin(2 * pi * z) * std::sin(c.kx * x) * w;
    q[EN] = 2.5;
  }
  return q;
}
inline double potential(double x, double y) {
  return .001 * std::max(.3 - std::sqrt(x * x + y * y), 0.);
}
inline void initialize(Mesh &m) {
  const auto eos = m.host_eos();
  constexpr double qx[4] = {-.8611363115940526, -.3399810435848563,
                            .3399810435848563, .8611363115940526},
                   qw[4] = {.3478548451374538, .6521451548625461,
                            .6521451548625461, .3478548451374538};
  std::vector<double> snapshot;
  if (!m.c.solar_snapshot.empty()) {
    if(hash_file(m.c.solar_snapshot)!=m.c.solar_snapshot_sha256)
      throw std::runtime_error("solar snapshot SHA256 mismatch");
    table_file::Handle file(H5Fopen(m.c.solar_snapshot.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT),H5Fclose);
    double bounds[6];
    const double expected[] = {m.c.xmin, m.c.xmax, m.c.ymin, m.c.ymax, m.c.zmin, m.c.zmax};
    table_file::read(file,"bounds_solver",{2*D},H5T_NATIVE_DOUBLE,bounds);
    if (!std::equal(bounds, bounds + 2*D, expected))
      throw std::runtime_error("solar snapshot geometry mismatch");
    std::vector<hsize_t> shape{hsize_t(m.c.ny), hsize_t(m.c.nx), 2+V};
    if constexpr (D == 3) shape.insert(shape.begin(), hsize_t(m.c.nz));
    snapshot.resize(size_t(m.c.nz)*m.c.ny*m.c.nx*(2+V));
    table_file::read(file,D == 3 ? "rho_T_vx_vy_vz_cgs" : "rho_T_vx_vz_cgs",
                     shape,H5T_NATIVE_DOUBLE,snapshot.data());
  }
  if(m.c.solar_upper=="snapshot_reservoir") {
    table_file::Handle file(H5Fopen(m.c.solar_snapshot.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT),H5Fclose);
    Kokkos::View<double *[4]> states("snapshot_top_trace",m.c.nx);
    auto host=Kokkos::create_mirror_view(states);
    std::vector<double> raw(4*m.c.nx);
    table_file::read(file,"top_face_rho_T_vx_vz_cgs",{hsize_t(m.c.nx),4},H5T_NATIVE_DOUBLE,raw.data());
    for(int i=0;i<m.c.nx;++i) {
      const double *q=&raw[4*i];
      double rho=q[0]/m.c.unit_density;
      auto th=eos.from_rho_T(rho,q[1]);
      if(th.status!=GeneralStatus::ok || !finite(q[2]) || !finite(q[3]))
        throw std::runtime_error("inadmissible upper reservoir state");
      host(i,0)=rho; host(i,1)=q[2]/m.c.unit_velocity;
      host(i,2)=q[3]/m.c.unit_velocity; host(i,3)=th.p;
    }
    Kokkos::deep_copy(states,host);m.g.snapshot_upper=states;
  }
  const auto reference_cells = m.g.deep ? initialize_deep_reference(m)
                                        : initialize_solar_reference(m, eos);
  const auto &g = m.g;
  const DeepPerturbation deep_perturbation(g, m.c);
  for (auto &p : m.packs) {
    auto u = Kokkos::create_mirror_view(p.d.u[0]);
    decltype(u) b[D];
    if (g.magnetic)
      for (int a = 0; a < D; ++a) {
        b[a] = Kokkos::create_mirror_view(p.d.b[0][a]);
        if (g.deep)
          Kokkos::deep_copy(b[a], 0.);
      }
    for (size_t bl = 0; bl < p.blocks.size(); ++bl) {
      auto block = p.blocks[bl];
      if (g.magnetic && !g.deep)
        for (int a = 0; a < D; ++a) {
          int n[3] = {g.n[0], g.n[1], g.n[2]};
          ++n[a];
          for (int t = 0; t < n[0] * n[1] * n[2]; ++t) {
            int x[3];
            coord(t, n, x);
            double lower[3];
            for (int d = 0; d < 3; ++d)
              lower[d] = g.lo[d] + (block.start[d] + x[d]) * g.dx[d];
            double v = 0;
            if (g.gravity != 0) {
              const double field[3] = {m.c.magnetic_x, m.c.magnetic_y, m.c.magnetic_z};
              v = field[a];
            } else if (m.c.problem == "field_loop" && a < 2) {
              v = a == 0 ? (potential(lower[0], lower[1] + g.dx[1]) -
                            potential(lower[0], lower[1])) /
                               g.dx[1]
                         : -(potential(lower[0] + g.dx[0], lower[1]) -
                             potential(lower[0], lower[1])) /
                               g.dx[0];
            } else {
              int quadrature = 1;
              for (int d = 0; d < D; ++d)
                if (d != a)
                  quadrature *= 4;
              for (int q = 0; q < quadrature; ++q) {
                int tmp = q;
                double pos[3] = {lower[0], lower[1], lower[2]}, w = 1;
                for (int d = D - 1; d >= 0; --d)
                  if (d != a) {
                    int i = tmp % 4;
                    tmp /= 4;
                    pos[d] += .5 * (1 + qx[i]) * g.dx[d];
                    w *= .5 * qw[i];
                  }
                v += w * initial(pos, m.c, 0, eos)[QB + a];
              }
            }
            b[a](bl, 0, x[2] + ghost(2), x[1] + ghost(1), x[0] + G) = v;
          }
        }
      for (int t = 0; t < g.cells(); ++t) {
        int x[3];
        coord(t, g.n, x);
        double lower[3];
        for (int d = 0; d < 3; ++d)
          lower[d] = g.lo[d] + (block.start[d] + x[d]) * g.dx[d];
        Q avg;
        // Preserve the established Euler problem definitions: diagnostic/Sod/
        // uniform are point initializations; smooth density has an exact sinc
        // cell average; only KHI uses conservative Gauss quadrature.
        if (g.deep) {
          const int cell[3] = {block.start[0] + x[0], block.start[1] + x[1],
                               block.start[2] + x[2]};
          avg = deep_perturbation.initial_cell(g, reference_cells(cell[Grid::vertical]), cell);
        } else if (g.gravity != 0) {
          constexpr int z = Grid::vertical;
          const int i = block.start[z] + x[z];
          const auto ref = reference_cells(i);
          const double phase = (i + .5) / g.global[z];
          const double pulse = m.c.solar_velocity_amplitude *
                               std::exp(-64 * (phase - .5) * (phase - .5));
          double velocity[V]{};
          if (m.c.solar_perturbation == "vertical_pulse")
            velocity[z] = pulse;
          else if (m.c.solar_perturbation == "alfven_pulse")
            velocity[0] = pulse;
          else if (m.c.solar_perturbation == "footpoint") {
            constexpr double pi = 3.14159265358979323846;
            for (int a = 0; a < z; ++a) {
              const double horizontal_phase = (block.start[a] + x[a] + .5) / g.global[a];
              velocity[a] = m.c.solar_velocity_amplitude * std::sin(2. * pi * horizontal_phase);
            }
          }
          avg[RHO] = ref.rho;
          avg[EN] = ref.thermal;
          if (!snapshot.empty()) {
            const size_t plane = D == 3 ? block.start[2]+x[2] : 0;
            const size_t cell=(plane*m.c.ny+block.start[1]+x[1])*m.c.nx+block.start[0]+x[0];
            const double *raw=&snapshot[(2+V)*cell];
            avg[RHO]=raw[0]/m.c.unit_density;
            const auto th=eos.from_rho_T(avg[RHO],raw[1]);
            if(th.status!=GeneralStatus::ok || !finite(raw[2]) || !finite(raw[3]) || (V==3 && !finite(raw[4])))
              throw std::runtime_error("inadmissible solar snapshot state");
            avg[EN]=avg[RHO]*th.e;
            for(int a=0;a<V;++a) velocity[a]=raw[2+a]/m.c.unit_velocity;
          } else if (m.c.solar_perturbation == "isobaric") {
            constexpr double pi = 3.14159265358979323846;
            const double horizontal_phase = 2. * pi *
                (block.start[0] + x[0] + .5) / g.global[0];
            const double envelope = std::sin(pi * phase);
            // Freeze physical Fourier modes, phases, and amplitudes, using
            // global cell coordinates across all MPI and pack layouts.
            const double pattern =
                .40 * std::sin(3. * horizontal_phase + .17) +
                .28 * std::sin(5. * horizontal_phase + 1.11) +
                .20 * std::sin(7. * horizontal_phase + 2.37) +
                .12 * std::sin(11. * horizontal_phase + .53);
            avg[RHO] *= 1. + m.c.solar_density_amplitude * envelope * envelope * pattern;
            const auto th = eos.from_rho_p(avg[RHO], ref.pressure);
            if (th.status != GeneralStatus::ok)
              throw std::runtime_error("isobaric solar seed left the admitted EOS domain");
            avg[EN] = avg[RHO] * th.e;
          }
          for (int a = 0; a < V; ++a) {
            avg[MOM + a] = avg[RHO] * velocity[a];
            avg[EN] += .5 * avg[RHO] * velocity[a] * velocity[a];
          }
          if (g.magnetic) {
            const double field[3] = {m.c.magnetic_x, m.c.magnetic_y, m.c.magnetic_z};
            avg[EN] += .5 * field[z] * field[z];
          }
        } else if (!g.magnetic && m.c.problem != "khi_periodic_smooth_v1" &&
            m.c.problem != "sound_wave") {
          double center[3] = {lower[0], lower[1], lower[2]};
          for (int d = 0; d < D; ++d)
            center[d] += .5 * g.dx[d];
          Q q = initial(center, m.c, 0, eos);
          if (m.c.problem == "smooth_advection") {
            constexpr double pi = 3.14159265358979323846;
            double bounds_hi[3] = {m.c.xmax, m.c.ymax, m.c.zmax}, sinc = 1;
            for (int d = 0; d < D; ++d) {
              double theta = pi * g.dx[d] / (bounds_hi[d] - g.lo[d]);
              sinc *= std::sin(theta) / theta;
            }
            q[0] = 1 + (q[0] - 1) * sinc;
          }
          avg = conserved(q, eos, false);
        } else {
          int quadrature = 1;
          for (int d = 0; d < D; ++d)
            quadrature *= 4;
          for (int q = 0; q < quadrature; ++q) {
            int tmp = q;
            double pos[3] = {lower[0], lower[1], lower[2]}, w = 1;
            for (int d = D - 1; d >= 0; --d) {
              int i = tmp % 4;
              tmp /= 4;
              pos[d] += .5 * (1 + qx[i]) * g.dx[d];
              w *= .5 * qw[i];
            }
            Q uc = conserved(initial(pos, m.c, 0, eos), eos, g.magnetic);
            for (int v = 0; v < NQ; ++v)
              avg[v] += w * uc[v];
          }
        }
        if (m.c.problem == "field_loop")
          for (int a = 0; a < D; ++a) {
            int y[3] = {x[0], x[1], x[2]};
            ++y[a];
            double bv =
                .5 * (b[a](bl, 0, x[2] + ghost(2), x[1] + ghost(1), x[0] + G) +
                      b[a](bl, 0, y[2] + ghost(2), y[1] + ghost(1), y[0] + G));
            avg[EN] += .5 * bv * bv;
          }
        for (int v = 0; v < (g.magnetic ? NU : NE); ++v)
          u(bl, v, x[2] + ghost(2), x[1] + ghost(1), x[0] + G) =
              avg[v < CB ? v : QB + D + v - CB];
      }
    }
    Kokkos::deep_copy(p.d.u[0], u);
    if (g.magnetic)
      for (int a = 0; a < D; ++a)
        Kokkos::deep_copy(p.d.b[0][a], b[a]);
  }
}
} // namespace map::nd
