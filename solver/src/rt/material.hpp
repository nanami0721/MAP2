#pragma once
#include "eos/general.hpp"
#include "opacity.hpp"
#include "castelli_gray.hpp"
namespace map::rt {
enum class MaterialStatus : int { ok, illegal_state, eos_failure, missing_ideal_mu, opacity_failure };
struct MaterialResult {
  double rho_cgs = 0, internal_energy_cgs = 0, T = 0, cv_cgs = 0, ne = 0;
  double B = 0, C = 0, source_energy_sensitivity = 0, logchi_energy_sensitivity = 0;
  OpacityResult opacity;
  GeneralStatus eos_status = GeneralStatus::ok;
  MaterialStatus status = MaterialStatus::ok;
};
struct MaterialAdapter {
  GeneralEos eos;
  Opacity opacity;
  CastelliGray gray;
  // Required explicitly for ideal gas physical tests. Dimensionless in m_H.
  double ideal_mean_molecular_weight = 0;
  KOKKOS_INLINE_FUNCTION MaterialResult finish_opacity(MaterialResult r) const {
    double outside=0.;
    r.opacity=gray.logT.extent(0) ? gray.query(r.rho_cgs,r.T,outside) : opacity.query(r.rho_cgs,r.T);
    if(r.opacity.status!=OpacityStatus::ok) {r.status=MaterialStatus::opacity_failure;return r;}
    r.logchi_energy_sensitivity=Kokkos::abs(r.opacity.dlogk_dlogT)/(r.T*r.C);
    if(!Kokkos::isfinite(r.logchi_energy_sensitivity))r.status=MaterialStatus::illegal_state;
    return r;
  }
  KOKKOS_INLINE_FUNCTION MaterialResult from_internal(double rho_solver,
                                                     double internal_density_solver,bool query_opacity=true) const {
    MaterialResult r;
    auto units = eos.units();
    r.rho_cgs=rho_solver*units.density;
    r.internal_energy_cgs=internal_density_solver*units.pressure();
    if (!Kokkos::isfinite(rho_solver) || !Kokkos::isfinite(internal_density_solver) ||
        !(rho_solver > 0) || !(internal_density_solver > 0)) {
      r.status = MaterialStatus::illegal_state;
      return r;
    }
    r.rho_cgs = rho_solver * units.density;
    r.internal_energy_cgs = internal_density_solver * units.pressure();
    auto state = eos.from_rho_e(rho_solver, internal_density_solver / rho_solver);
    r.eos_status = state.status;
    if (state.status != GeneralStatus::ok) {
      r.status = MaterialStatus::eos_failure;
      return r;
    }
    if (eos.kind == 0) {
      if (!(ideal_mean_molecular_weight > 0) || !Kokkos::isfinite(ideal_mean_molecular_weight)) {
        r.status = MaterialStatus::missing_ideal_mu;
        return r;
      }
      r.cv_cgs = GeneralEos::kb / (ideal_mean_molecular_weight * GeneralEos::mh * (eos.gamma-1));
      r.T = r.internal_energy_cgs / (r.rho_cgs * r.cv_cgs);
    } else {
      if (!(state.available & temperature) || !(state.available & derivatives)) {
        r.status = MaterialStatus::eos_failure;
        return r;
      }
      r.T = state.T;
      r.cv_cgs = state.cv * units.specific_energy();
      r.ne = state.ne;
    }
    if (!(r.T > 0) || !(r.cv_cgs > 0) || !Kokkos::isfinite(r.T) || !Kokkos::isfinite(r.cv_cgs)) {
      r.status = MaterialStatus::eos_failure;
      return r;
    }
    constexpr double sigma = 5.670374419e-5, pi = 3.14159265358979323846;
    r.B = sigma / pi * r.T*r.T*r.T*r.T;
    r.C = r.rho_cgs * r.cv_cgs;
    r.source_energy_sensitivity = 4*r.B/(r.T*r.C);
    if (!Kokkos::isfinite(r.B) || !Kokkos::isfinite(r.C) ||
        !Kokkos::isfinite(r.source_energy_sensitivity) ||
        !Kokkos::isfinite(r.logchi_energy_sensitivity))
      r.status = MaterialStatus::illegal_state;
    return query_opacity?finish_opacity(r):r;
  }
  // Caller supplies cell-centered B in solver magnetic units, including CT
  // face-to-center averaging. This interface never substitutes face B^2.
  KOKKOS_INLINE_FUNCTION MaterialResult from_conservative(double rho, double energy,
                                                        const double momentum[3],
                                                        const double B[3], int ncomp,
                                                        bool magnetic) const {
    double internal = energy;
    if (!(rho > 0)) {
      MaterialResult r;
      r.status = MaterialStatus::illegal_state;
      return r;
    }
    for (int d = 0; d < ncomp; ++d) {
      internal -= .5 * momentum[d] * momentum[d] / rho;
      if (magnetic)
        internal -= .5 * B[d] * B[d];
    }
    return from_internal(rho, internal);
  }
};
KOKKOS_INLINE_FUNCTION double radiation_fraction_timestep(const MaterialResult &m,
                                                           double qrad, double safety) {
  return qrad != 0 ? safety * m.C * m.T / Kokkos::abs(qrad) : INFINITY;
}
struct RadiationResponseBound {
  double source_sensitivity = 0, opacity_sensitivity = 0,
         intensity_max = 0, face_rate = 0, incoming_sensitivity = 0;
  KOKKOS_INLINE_FUNCTION double intensity_sensitivity() const {
    return maxd(source_sensitivity, incoming_sensitivity) + 2*intensity_max*opacity_sensitivity;
  }
  KOKKOS_INLINE_FUNCTION double local_rate(const MaterialResult &m, double J,
                                          double qabs, double qface, double depth) const {
    if (m.opacity.chi == 0)
      return 0;
    constexpr double pi = 3.14159265358979323846;
    double chi = m.opacity.chi;
    double labs = 4*pi*chi*(intensity_sensitivity()+m.source_energy_sensitivity+
                           Kokkos::abs(J-m.B)*m.logchi_energy_sensitivity);
    double tau = depth/.1, x=tau*tau;
    double w=Kokkos::exp(-x), beta=-Kokkos::expm1(-x);
    double xw=Kokkos::isfinite(x) ? x*w : 0;
    return w*labs+beta*face_rate+Kokkos::abs(qabs-qface)*2*xw*opacity_sensitivity;
  }
  KOKKOS_INLINE_FUNCTION double timestep_cgs(const MaterialResult &m, double J,
                                            double qabs, double qface, double qrad,
                                            double depth, double safety=.1) const {
    double rate=local_rate(m,J,qabs,qface,depth);
    double relaxation=rate>0 ? safety/rate : INFINITY;
    double fraction=radiation_fraction_timestep(m,qrad,safety);
    return relaxation<fraction ? relaxation:fraction;
  }
};
} // namespace map::rt
