#pragma once
#include "opacity.hpp"
#include "eos/table_file.hpp"
#include "io/sha256.hpp"
#include <climits>
namespace map::rt {
// Exact file SHA of solver/data/opacity/logbicubic-schema-v1.json.
inline constexpr const char *opacity_bicubic_schema_sha256=
  "e6c1f1cf95a9f3320923b6f5ea48dd77894d486b5ac162f80dda993794a0c6a3";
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
  const bool bicubic=meta.at("format")=="map_continuum_opacity_logbicubic_hermite_v1";
  if((meta.at("format")!="map_continuum_opacity_logbilinear_v1" && !bicubic) ||
     meta.at("coordinates")!="natural_log_rho_T" ||
     meta.at("units")!=table_file::Json{{"density","g cm^-3"},{"temperature","K"},
                                       {"mass_absorption","cm^2 g^-1"}})
    throw std::runtime_error("opacity format/coordinate/unit convention mismatch");
  if(!meta.contains("means")||meta.at("means")!=table_file::Json::array({"planck","rosseland"}))
    throw std::runtime_error("opacity mean order must be planck,rosseland");
  if(bicubic&&(!meta.contains("jet_order")||
     meta.at("jet_order")!=table_file::Json::array({"F","Fx","Fy","Fxy"})))
    throw std::runtime_error("opacity jet order must be F,Fx,Fy,Fxy");
  if(bicubic) {
    if(meta.value("numerical_schema_sha256",std::string())!=opacity_bicubic_schema_sha256)
      throw std::runtime_error("opacity numerical schema identity mismatch");
    const auto protocol=meta.value("mixed_jet_protocol_sha256",std::string());
    if(protocol.size()!=64||protocol.find_first_not_of("0123456789abcdef")!=std::string::npos)
      throw std::runtime_error("opacity mixed jet protocol identity missing/invalid");
  }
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
  if(nr<2||nt<2||nr>INT_MAX||nt>INT_MAX||nr>std::numeric_limits<size_t>::max()/nt/(bicubic?8:2)/sizeof(double))
    throw std::runtime_error("opacity dimensions overflow");
  const auto &id=meta.at("identity");
  for(auto item:std::vector<std::pair<const char*,std::string>>{
      {"eos_table_sha256",expected.eos_table_sha256},{"atomic_sha256",expected.atomic_sha256},
      {"abundance_sha256",expected.abundance_sha256},{"energy_zero",expected.energy_zero},
      {"continuum_model_sha256",expected.continuum_model_sha256}})
    if(id.at(item.first)!=item.second)throw std::runtime_error(std::string("opacity physical identity mismatch: ")+item.first);
  Kokkos::View<double *> rho("opacity_logrho",nr),T("opacity_logT",nt);
  Kokkos::View<double ***,Kokkos::LayoutRight> values;
  Kokkos::View<double ****,Kokkos::LayoutRight> jets;
  if(bicubic)jets=decltype(jets)("opacity_log_jets",2,nr,nt,4);
  else values=decltype(values)("opacity_logkappa",2,nr,nt);
  Kokkos::View<unsigned char **,Kokkos::LayoutRight> valid("opacity_valid_cell",nr-1,nt-1);
  auto rh=Kokkos::create_mirror_view(rho),th=Kokkos::create_mirror_view(T);
  auto vh=Kokkos::create_mirror_view(values);auto jh=Kokkos::create_mirror_view(jets);
  auto mh=Kokkos::create_mirror_view(valid);
  table_file::read(file,"logrho",{nr},H5T_NATIVE_DOUBLE,rh.data());
  table_file::read(file,"logT",{nt},H5T_NATIVE_DOUBLE,th.data());
  std::vector<unsigned char> jet_status(bicubic?nr*nt:0);
  if(bicubic) {
    // EOS table helpers intentionally accept at most rank3. This distinct
    // rank4 dataset is validated here rather than reinterpreted as values.
    table_file::Handle dataset(H5Dopen2(file,"log_jets",H5P_DEFAULT),H5Dclose);
    table_file::Handle space(H5Dget_space(dataset),H5Sclose);
    hsize_t dims[4]{};
    if(H5Sget_simple_extent_ndims(space)!=4)
      throw std::runtime_error("opacity log_jets rank mismatch");
    table_file::check(H5Sget_simple_extent_dims(space,dims,nullptr));
    if(dims[0]!=2||dims[1]!=nr||dims[2]!=nt||dims[3]!=4)
      throw std::runtime_error("opacity log_jets shape mismatch");
    table_file::Handle type(H5Dget_type(dataset),H5Tclose);
    if(H5Tequal(type,H5T_IEEE_F64LE)<=0)
      throw std::runtime_error("opacity log_jets type mismatch");
    table_file::check(H5Dread(dataset,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,jh.data()));
    table_file::read(file,"jet_status",{nr,nt},H5T_NATIVE_UCHAR,jet_status.data());
    for(auto status:jet_status)if(status>1)
      throw std::runtime_error("opacity unknown jet certification status");
  } else table_file::read(file,"logkappa",{2,nr,nt},H5T_NATIVE_DOUBLE,vh.data());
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
    if(bicubic&&mh(i,j))for(size_t a=0;a<2;++a)for(size_t b=0;b<2;++b)
      if(jet_status[(i+a)*nt+j+b]!=1)
        throw std::runtime_error("opacity valid cell consumes uncertified jet");
  }
  if(!valid_count)throw std::runtime_error("opacity table has no valid cells");
  for(size_t m=0;m<2;++m)for(size_t i=0;i<nr;++i)for(size_t j=0;j<nt;++j)
    if(bicubic) {
      for(size_t k=0;k<4;++k)if(!std::isfinite(jh(m,i,j,k)))
        throw std::runtime_error("opacity nonfinite log jet");
      if(!std::isfinite(std::exp(jh(m,i,j,0)))||!(std::exp(jh(m,i,j,0))>0))
        throw std::runtime_error("opacity nonpositive/nonfinite nodal mean");
    } else if(!std::isfinite(vh(m,i,j))||!std::isfinite(std::exp(vh(m,i,j)))||!(std::exp(vh(m,i,j))>0))
      throw std::runtime_error("opacity nonpositive/nonfinite mean");
  Kokkos::deep_copy(rho,rh);Kokkos::deep_copy(T,th);
  if(bicubic)Kokkos::deep_copy(jets,jh);else Kokkos::deep_copy(values,vh);
  Kokkos::deep_copy(valid,mh);
  LoadedOpacity result;result.query.kind=OpacityKind::continuum_table;
  result.query.logrho=rho;result.query.logT=T;result.query.logkappa=values;result.query.valid_cell=valid;
  result.query.log_jets=jets;
  result.query.layout=bicubic?OpacityLayout::log_bicubic_hermite:OpacityLayout::log_bilinear;
  result.identity=expected;result.metadata=meta;result.acceptance_report_sha256=report_sha;
  return result;
}
} // namespace map::rt
