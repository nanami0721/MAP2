#pragma once
#include "opacity.hpp"
#include "eos/table_file.hpp"
#include "io/sha256.hpp"
#include <climits>
namespace map::rt {
struct OpacityIdentity {
  std::string eos_table_sha256,atomic_sha256,abundance_sha256,energy_zero,continuum_model_sha256;
};
struct LoadedOpacity {
  Opacity query;
  OpacityIdentity identity;
  table_file::Json metadata;
  std::string acceptance_report_sha256;
};
inline LoadedOpacity load_opacity_table(const std::string &path,const std::string &sha256,
                                       const OpacityIdentity &expected,bool qualification_candidate=false,
                                       const std::string &acceptance_path="",const std::string &acceptance_sha256="") {
  if(hash_file(path)!=sha256)throw std::runtime_error("opacity table SHA256 mismatch");
  if(!table_file::is_hdf5(path))throw std::runtime_error("opacity table requires HDF5");
  table_file::Handle file(H5Fopen(path.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT),H5Fclose);
  auto meta=table_file::metadata(file);
  if(meta.at("format")!="map_continuum_opacity_logbilinear_v1" ||
     meta.at("coordinates")!="natural_log_rho_T" ||
     meta.at("units")!=table_file::Json{{"density","g cm^-3"},{"temperature","K"},
                                       {"mass_absorption","cm^2 g^-1"}})
    throw std::runtime_error("opacity format/coordinate/unit convention mismatch");
  if(!meta.contains("means")||meta.at("means")!=table_file::Json::array({"planck","rosseland"}))
    throw std::runtime_error("opacity mean order must be planck,rosseland");
  std::string status=meta.at("qualification_status"),report_sha;
  bool accepted=false;
  if(!acceptance_path.empty()) {
    if(hash_file(acceptance_path)!=acceptance_sha256)throw std::runtime_error("opacity acceptance ledger SHA256 mismatch");
    std::ifstream stream(acceptance_path);table_file::Json ledger;stream>>ledger;
    if(ledger.at("format")!="map.opacity.acceptance.v1"||ledger.at("status")!="accepted"||
       ledger.at("table_sha256")!=sha256||ledger.at("identity")!=meta.at("identity"))
      throw std::runtime_error("opacity acceptance ledger identity/status mismatch");
    auto report=ledger.at("independent_report");
    std::filesystem::path report_path=report.at("path").get<std::string>();
    if(report_path.is_relative())report_path=std::filesystem::path(acceptance_path).parent_path()/report_path;
    report_sha=report.at("sha256");
    if(report_sha.size()!=64||hash_file(report_path.string())!=report_sha)
      throw std::runtime_error("opacity independent acceptance report SHA256 mismatch");
    accepted=true;
  }
  if(status!="parent_frozen_candidate"&&status!="parent_frozen_qualified")
    throw std::runtime_error("opacity pilot/unfrozen data are not executable");
  if(!accepted&&!qualification_candidate)
    throw std::runtime_error("opacity table lacks independent accepted SHA ledger");
  auto shape=meta.at("shape");
  if(shape.size()!=2||!shape[0].is_number_integer()||!shape[1].is_number_integer())
    throw std::runtime_error("opacity shape must contain two integers");
  size_t nr=shape[0],nt=shape[1];
  if(nr<2||nt<2||nr>INT_MAX||nt>INT_MAX||nr>std::numeric_limits<size_t>::max()/nt/2/sizeof(double))
    throw std::runtime_error("opacity dimensions overflow");
  const auto &id=meta.at("identity");
  for(auto item:std::vector<std::pair<const char*,std::string>>{
      {"eos_table_sha256",expected.eos_table_sha256},{"atomic_sha256",expected.atomic_sha256},
      {"abundance_sha256",expected.abundance_sha256},{"energy_zero",expected.energy_zero},
      {"continuum_model_sha256",expected.continuum_model_sha256}})
    if(id.at(item.first)!=item.second)throw std::runtime_error(std::string("opacity physical identity mismatch: ")+item.first);
  Kokkos::View<double *> rho("opacity_logrho",nr),T("opacity_logT",nt);
  Kokkos::View<double ***,Kokkos::LayoutRight> values("opacity_logkappa",2,nr,nt);
  Kokkos::View<unsigned char **,Kokkos::LayoutRight> valid("opacity_valid_cell",nr-1,nt-1);
  auto rh=Kokkos::create_mirror_view(rho),th=Kokkos::create_mirror_view(T);
  auto vh=Kokkos::create_mirror_view(values);auto mh=Kokkos::create_mirror_view(valid);
  table_file::read(file,"logrho",{nr},H5T_NATIVE_DOUBLE,rh.data());
  table_file::read(file,"logT",{nt},H5T_NATIVE_DOUBLE,th.data());
  table_file::read(file,"logkappa",{2,nr,nt},H5T_NATIVE_DOUBLE,vh.data());
  table_file::read(file,"valid_cell",{nr-1,nt-1},H5T_NATIVE_UCHAR,mh.data());
  std::vector<unsigned short> flags((nr-1)*(nt-1));
  table_file::read(file,"mask_reason_flags",{nr-1,nt-1},H5T_NATIVE_USHORT,flags.data());
  for(size_t i=0;i<nr;++i)
    if(!std::isfinite(rh(i))||(i&&rh(i)<=rh(i-1)))throw std::runtime_error("opacity rho axis invalid");
  for(size_t j=0;j<nt;++j)
    if(!std::isfinite(th(j))||(j&&th(j)<=th(j-1)))throw std::runtime_error("opacity T axis invalid");
  size_t valid_count=0;
  for(size_t i=0;i<nr-1;++i)for(size_t j=0;j<nt-1;++j) {
    if(mh(i,j)>1||bool(mh(i,j))!=(flags[i*(nt-1)+j]==0))throw std::runtime_error("opacity cell validity/reason mismatch");
    valid_count+=mh(i,j)!=0;
  }
  if(!valid_count)throw std::runtime_error("opacity table has no valid cells");
  for(size_t m=0;m<2;++m)for(size_t i=0;i<nr;++i)for(size_t j=0;j<nt;++j)
    if(!std::isfinite(vh(m,i,j))||!std::isfinite(std::exp(vh(m,i,j)))||!(std::exp(vh(m,i,j))>0))
      throw std::runtime_error("opacity nonpositive/nonfinite mean");
  Kokkos::deep_copy(rho,rh);Kokkos::deep_copy(T,th);Kokkos::deep_copy(values,vh);Kokkos::deep_copy(valid,mh);
  LoadedOpacity result;result.query.kind=OpacityKind::continuum_table;
  result.query.logrho=rho;result.query.logT=T;result.query.logkappa=values;result.query.valid_cell=valid;
  result.identity=expected;result.metadata=meta;result.acceptance_report_sha256=report_sha;
  return result;
}
} // namespace map::rt
