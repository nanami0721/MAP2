#pragma once
#include "opacity.hpp"
#include "eos/table_file.hpp"
#include "io/sha256.hpp"
#include <climits>
#include <stdexcept>
#include <string>

namespace map::rt {

namespace phase4_opacity_detail {

template<class Axis>
KOKKOS_INLINE_FUNCTION int cell(const Axis &axis, double coordinate) {
  int lo=0, hi=axis.extent_int(0)-1;
  while(hi-lo>1) {
    const int mid=(lo+hi)/2;
    if(axis(mid)<=coordinate)lo=mid;
    else hi=mid;
  }
  return lo;
}

KOKKOS_INLINE_FUNCTION OpacityStatus input_status(double rho,double temperature) {
  if(!Kokkos::isfinite(rho)||!Kokkos::isfinite(temperature))return OpacityStatus::nonfinite;
  return (rho>0&&temperature>0)?OpacityStatus::ok:OpacityStatus::invalid;
}

KOKKOS_INLINE_FUNCTION OpacityResult result(double rho,double logk,double dx,double dy) {
  OpacityResult r;
  r.kappa=Kokkos::exp(logk);
  r.chi=rho*r.kappa;
  r.dlogk_dlogrho=dx;
  r.dlogk_dlogT=dy;
  if(!Kokkos::isfinite(r.kappa)||!Kokkos::isfinite(r.chi)||
     !Kokkos::isfinite(dx)||!Kokkos::isfinite(dy))r.status=OpacityStatus::nonfinite;
  else if(!(r.kappa>0&&r.chi>0))r.status=OpacityStatus::invalid;
  return r;
}

inline table_file::Handle verified_file(const std::string &path,const std::string &sha256) {
  if(hash_file(path)!=sha256)throw std::runtime_error("Phase 4 opacity table SHA256 mismatch");
  if(!table_file::is_hdf5(path))throw std::runtime_error("Phase 4 opacity table requires HDF5");
  return table_file::Handle(H5Fopen(path.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT),H5Fclose);
}

inline table_file::Json verify_metadata(const table_file::Handle &file,const char *format,
                                        const std::string &eos_sha256) {
  auto meta=table_file::metadata(file);
  if(meta.at("format")!=format||meta.at("units")!="cm^2 g^-1"||
     meta.at("identity").at("eos_table_sha256")!=eos_sha256||
     meta.at("status")!="split_validation_candidate")
    throw std::runtime_error("Phase 4 opacity table format/units/EOS/status mismatch");
  const auto shape=meta.at("shape");
  if(!shape.is_array()||shape.size()!=2||!shape[0].is_number_integer()||!shape[1].is_number_integer())
    throw std::runtime_error("Phase 4 opacity requires two integer axes");
  const long long nx=shape[0],ny=shape[1];
  if(nx<2||ny<2||nx>INT_MAX||ny>INT_MAX||
     static_cast<size_t>(nx)>std::numeric_limits<size_t>::max()/static_cast<size_t>(ny)/sizeof(double)/4)
    throw std::runtime_error("Phase 4 opacity invalid table dimensions");
  return meta;
}

inline Kokkos::View<double *> read_axis(const table_file::Handle &file,const char *name,size_t count) {
  Kokkos::View<double *> axis(std::string(name),count);
  auto host=Kokkos::create_mirror_view(axis);
  table_file::read(file,name,{count},H5T_NATIVE_DOUBLE,host.data());
  for(size_t i=0;i<count;++i)
    if(!std::isfinite(host(i))||(i&&host(i)<=host(i-1)))
      throw std::runtime_error(std::string("Phase 4 opacity invalid axis ")+name);
  Kokkos::deep_copy(axis,host);
  return axis;
}

} // namespace phase4_opacity_detail

struct Phase4AbsorptionOpacity {
  using Jets=Kokkos::View<const double ***,Kokkos::LayoutRight>;
  Kokkos::View<const double *> logrho,logT;
  Jets rosseland_absorption,kappa500_absorption,kappa500_extinction;
  Kokkos::View<const unsigned char **,Kokkos::LayoutRight> valid_cell;

  KOKKOS_INLINE_FUNCTION OpacityResult query(double rho,double temperature) const {
    return evaluate(rho,temperature,rosseland_absorption);
  }

  KOKKOS_INLINE_FUNCTION OpacityResult query_500(double rho,double temperature,bool extinction) const {
    return evaluate(rho,temperature,extinction?kappa500_extinction:kappa500_absorption);
  }

private:
  KOKKOS_INLINE_FUNCTION OpacityResult evaluate(double rho,double temperature,const Jets &jets) const {
    using namespace phase4_opacity_detail;
    OpacityResult r;
    r.status=input_status(rho,temperature);
    if(r.status!=OpacityStatus::ok)return r;
    const int nx=logrho.extent_int(0),ny=logT.extent_int(0);
    if(nx<2||ny<2||jets.extent_int(0)!=nx||jets.extent_int(1)!=ny||jets.extent_int(2)!=4||
       valid_cell.extent_int(0)!=nx-1||valid_cell.extent_int(1)!=ny-1) {
      r.status=OpacityStatus::unavailable;
      return r;
    }
    const double x=Kokkos::log(rho),y=Kokkos::log(temperature);
    if(x<logrho(0)||x>logrho(nx-1)||y<logT(0)||y>logT(ny-1)) {
      r.status=OpacityStatus::out_of_domain;
      return r;
    }
    const int i=cell(logrho,x),j=cell(logT,y);
    const int i_choices=(i>0&&x==logrho(i))?2:1;
    const int j_choices=(j>0&&y==logT(j))?2:1;
    for(int di=0;di<i_choices;++di)for(int dj=0;dj<j_choices;++dj) {
      const int ci=i-di,cj=j-dj;
      if(!valid_cell(ci,cj))continue;
      const double hx=logrho(ci+1)-logrho(ci),hy=logT(cj+1)-logT(cj);
      double local_jets[2][2][4];
      for(int a=0;a<2;++a)for(int b=0;b<2;++b)for(int k=0;k<4;++k)
        local_jets[a][b][k]=jets(ci+a,cj+b,k);
      const auto q=log_bicubic_hermite(local_jets,hx,hy,(x-logrho(ci))/hx,(y-logT(cj))/hy);
      return result(rho,q.value,q.dx,q.dy);
    }
    r.status=OpacityStatus::invalid_cell;
    return r;
  }
};

struct Phase4TransportOpacity {
  Kokkos::View<const double *> log10_R,log10_T;
  Kokkos::View<const double **,Kokkos::LayoutRight> log10_kappa;

  KOKKOS_INLINE_FUNCTION OpacityResult query(double rho,double temperature) const {
    using namespace phase4_opacity_detail;
    OpacityResult r;
    r.status=input_status(rho,temperature);
    if(r.status!=OpacityStatus::ok)return r;
    const int nr=log10_R.extent_int(0),nt=log10_T.extent_int(0);
    if(nr<2||nt<2||log10_kappa.extent_int(0)!=nr||log10_kappa.extent_int(1)!=nt) {
      r.status=OpacityStatus::unavailable;
      return r;
    }
    const double y=Kokkos::log10(temperature),x=Kokkos::log10(rho)-3*(y-6);
    if(x<log10_R(0)||x>log10_R(nr-1)||y<log10_T(0)||y>log10_T(nt-1)) {
      r.status=OpacityStatus::out_of_domain;
      return r;
    }
    const int i=cell(log10_R,x),j=cell(log10_T,y);
    const double hx=log10_R(i+1)-log10_R(i),hy=log10_T(j+1)-log10_T(j);
    const double u=(x-log10_R(i))/hx,v=(y-log10_T(j))/hy;
    const double a=log10_kappa(i,j),b=log10_kappa(i+1,j);
    const double c=log10_kappa(i,j+1),d=log10_kappa(i+1,j+1);
    const double logk=(1-u)*(1-v)*a+u*(1-v)*b+(1-u)*v*c+u*v*d;
    const double dex_R=((1-v)*(b-a)+v*(d-c))/hx;
    const double dex_T=((1-u)*(c-a)+u*(d-b))/hy;
    // d log10(k) / d log10(x) equals d ln(k) / d ln(x).
    return result(rho,2.302585092994045684*logk,dex_R,dex_T-3*dex_R);
  }
};

inline Phase4AbsorptionOpacity load_phase4_absorption(const std::string &path,const std::string &sha256,
                                                     const std::string &eos_sha256) {
  using namespace phase4_opacity_detail;
  auto file=verified_file(path,sha256);
  auto meta=verify_metadata(file,"map_phase4_absorption_logbicubic_v1",eos_sha256);
  if(meta.at("coordinates")!="natural_log_rho_T"||
     meta.at("jet_order")!=table_file::Json::array({"F","Fx","Fy","Fxy"}))
    throw std::runtime_error("Phase 4 absorption coordinate/jet convention mismatch");
  const size_t nr=meta.at("shape")[0],nt=meta.at("shape")[1];
  Phase4AbsorptionOpacity op;
  op.logrho=read_axis(file,"logrho",nr);
  op.logT=read_axis(file,"logT",nt);
  Kokkos::View<unsigned char **,Kokkos::LayoutRight> valid("phase4_absorption_valid",nr-1,nt-1);
  auto host_valid=Kokkos::create_mirror_view(valid);
  table_file::read(file,"valid_cell",{nr-1,nt-1},H5T_NATIVE_UCHAR,host_valid.data());
  size_t valid_count=0;
  for(size_t i=0;i<host_valid.size();++i) {
    if(host_valid.data()[i]>1)throw std::runtime_error("Phase 4 absorption cell mask invalid");
    valid_count+=host_valid.data()[i];
  }
  if(!valid_count)throw std::runtime_error("Phase 4 absorption must have at least one valid cell");
  Kokkos::deep_copy(valid,host_valid);
  op.valid_cell=valid;
  auto read_jets=[&](const char *name) {
    Kokkos::View<double ***,Kokkos::LayoutRight> jets(std::string(name),nr,nt,4);
    auto host=Kokkos::create_mirror_view(jets);
    table_file::read(file,name,{nr,nt,4},H5T_NATIVE_DOUBLE,host.data());
    for(size_t i=0;i<host.size();++i) {
      const double v=host.data()[i];
      if(!std::isfinite(v)||(i%4==0&&!(std::isfinite(std::exp(v))&&std::exp(v)>0)))
        throw std::runtime_error(std::string("Phase 4 absorption invalid log jet at ")+name);
    }
    Kokkos::deep_copy(jets,host);
    return jets;
  };
  op.rosseland_absorption=read_jets("rosseland_absorption_log_jets");
  op.kappa500_absorption=read_jets("kappa500_absorption_log_jets");
  op.kappa500_extinction=read_jets("kappa500_extinction_log_jets");
  return op;
}

inline Phase4TransportOpacity load_phase4_transport(const std::string &path,const std::string &sha256,
                                                  const std::string &eos_sha256) {
  using namespace phase4_opacity_detail;
  auto file=verified_file(path,sha256);
  auto meta=verify_metadata(file,"map_phase4_rosseland_transport_logbilinear_v1",eos_sha256);
  if(meta.at("coordinates")!="log10_R_log10_T"||
     meta.at("R_definition")!="rho_g_cm3/(T_K/1e6)^3")
    throw std::runtime_error("Phase 4 Rosseland transport coordinate convention mismatch");
  const size_t nr=meta.at("shape")[0],nt=meta.at("shape")[1];
  Phase4TransportOpacity op;
  op.log10_R=read_axis(file,"log10_R",nr);
  op.log10_T=read_axis(file,"log10_T",nt);
  Kokkos::View<double **,Kokkos::LayoutRight> values("phase4_rosseland_transport",nr,nt);
  auto host=Kokkos::create_mirror_view(values);
  table_file::read(file,"log10_kappa_transport",{nr,nt},H5T_NATIVE_DOUBLE,host.data());
  for(size_t i=0;i<host.size();++i)
    if(!std::isfinite(host.data()[i])||!(std::isfinite(std::pow(10.,host.data()[i]))&&std::pow(10.,host.data()[i])>0))
      throw std::runtime_error("Phase 4 Rosseland transport invalid nodal mean");
  Kokkos::deep_copy(values,host);
  op.log10_kappa=values;
  return op;
}

} // namespace map::rt
