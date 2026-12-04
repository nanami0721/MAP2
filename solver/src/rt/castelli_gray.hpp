#pragma once
#include "load_phase4_opacity.hpp"
#include "eos/general.hpp"
#include <fstream>
#include <sstream>

namespace map::rt {
// ODFNEW solar metallicity, 2012-02 release. Published logs are base 10.
struct CastelliGray {
  static constexpr const char *digest =
      "613fa190cf65c09fed2d70adea3acbfeec6aaa665812f786a35a9a8e53fdd61a";
  Kokkos::View<double *> logT, logP;
  Kokkos::View<double **,Kokkos::LayoutRight> logk;
  GeneralEos eos;

  KOKKOS_INLINE_FUNCTION OpacityResult at(double rho, double T, double p,
      double dlogp_dlogrho, double dlogp_dlogT, double &outside_dex) const {
    OpacityResult r;
    r.status=phase4_opacity_detail::input_status(rho,T);
    if(r.status!=OpacityStatus::ok || !(p>0) || !Kokkos::isfinite(p)) {
      r.status=OpacityStatus::invalid;
      return r;
    }
    const double t=Kokkos::log10(T), q=Kokkos::log10(p);
    const double x=Kokkos::fmin(logT(56),Kokkos::fmax(logT(0),t));
    const double y=Kokkos::fmin(logP(41),Kokkos::fmax(logP(0),q));
    outside_dex=Kokkos::fmax(Kokkos::abs(t-x),Kokkos::abs(q-y));
    const int i=phase4_opacity_detail::cell(logT,x), j=phase4_opacity_detail::cell(logP,y);
    const double dt=logT(i+1)-logT(i), dp=logP(j+1)-logP(j);
    const double u=(x-logT(i))/dt, v=(y-logP(j))/dp;
    const double a=logk(i,j), b=logk(i+1,j), c=logk(i,j+1), d=logk(i+1,j+1);
    const double value=(1-u)*((1-v)*a+v*c)+u*((1-v)*b+v*d);
    const double kt=t==x ? ((1-v)*(b-a)+v*(d-c))/dt : 0.;
    const double kp=q==y ? ((1-u)*(c-a)+u*(d-b))/dp : 0.;
    return phase4_opacity_detail::result(rho,2.302585092994046*value,
              kp*dlogp_dlogrho,kt+kp*dlogp_dlogT);
  }
  KOKKOS_INLINE_FUNCTION OpacityResult query(double rho,double T,double &outside) const {
    const double rs=rho/eos.units().density;
    const auto s=eos.from_rho_T(rs,T);
    if(s.status!=GeneralStatus::ok) {
      OpacityResult r; r.status=OpacityStatus::invalid; return r;
    }
    return at(rho,T,s.p*eos.units().pressure(),rs*s.p_rho/s.p,T*s.p_T/s.p,outside);
  }
};

inline CastelliGray load_castelli_gray(const std::string &path,const std::string &sha,const GeneralEos &eos) {
  if(sha!=CastelliGray::digest || hash_file(path)!=sha)
    throw std::runtime_error("Castelli solar Rosseland table identity mismatch");
  CastelliGray g;
  g.eos=eos; g.logT=decltype(g.logT)("castelli_logT",57);
  g.logP=decltype(g.logP)("castelli_logP",42);
  g.logk=decltype(g.logk)("castelli_logk",57,42);
  auto t=Kokkos::create_mirror_view(g.logT); auto p=Kokkos::create_mirror_view(g.logP);
  auto k=Kokkos::create_mirror_view(g.logk);
  std::ifstream file(path); std::string line;
  std::getline(file,line); std::getline(file,line);
  for(int i=0;i<57;++i) for(int j=0;j<42;++j) {
    if(!std::getline(file,line))throw std::runtime_error("incomplete Castelli table");
    t(i)=std::stod(line.substr(0,5)); p(j)=std::stod(line.substr(5,5));
    std::istringstream columns(line.substr(10));
    double k0,k1;
    if(!(columns>>k0>>k1>>k(i,j)))throw std::runtime_error("invalid Castelli 2 km/s opacity");
  }
  Kokkos::deep_copy(g.logT,t); Kokkos::deep_copy(g.logP,p); Kokkos::deep_copy(g.logk,k);
  return g;
}
}
