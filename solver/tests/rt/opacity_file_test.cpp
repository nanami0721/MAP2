#include "rt/load_opacity.hpp"
#include <iostream>
#include <unistd.h>
using namespace map;
using namespace map::rt;
using Json=nlohmann::json;
static void require(bool value,const char *message){if(!value)throw std::runtime_error(message);}
template<class F> static void rejects(F operation,const char *message){bool bad=false;try{operation();}catch(const std::exception &){bad=true;}require(bad,message);}
int main(int argc,char **argv) {
 Kokkos::initialize(argc,argv);int result=0;
 auto directory=std::filesystem::temp_directory_path()/("map-opacity-file-test-"+std::to_string(getpid()));
 try {
  std::filesystem::create_directories(directory);
  OpacityIdentity identity{std::string(64,'1'),std::string(64,'2'),std::string(64,'3'),"H2-ground_other-neutral-ground",std::string(64,'4')};
  Json id={{"eos_table_sha256",identity.eos_table_sha256},{"atomic_sha256",identity.atomic_sha256},
   {"abundance_sha256",identity.abundance_sha256},{"energy_zero",identity.energy_zero},
   {"continuum_model_sha256",identity.continuum_model_sha256}};
  Json metadata={{"format","map_continuum_opacity_logbilinear_v1"},{"coordinates","natural_log_rho_T"},
   {"units",{{"density","g cm^-3"},{"temperature","K"},{"mass_absorption","cm^2 g^-1"}}},
   {"shape",{2,2}},{"means",{"planck","rosseland"}},{"qualification_status","parent_frozen_candidate"},{"identity",id}};
  auto write=[&](const std::string &name,const Json &meta){
   auto path=(directory/name).string();
   table_file::Handle f(H5Fcreate(path.c_str(),H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT),H5Fclose);
   auto text=meta.dump();double x[2]={-20,-10},y[2]={7,9},values[8]={0,0,0,0,1,1,1,1};
   unsigned char valid=1;unsigned short flags=0;
   table_file::write(f,"metadata",{text.size()},H5T_STD_U8LE,H5T_NATIVE_UCHAR,text.data());
   table_file::write(f,"logrho",{2},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,x);
   table_file::write(f,"logT",{2},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,y);
   table_file::write(f,"logkappa",{2,2,2},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,values);
   table_file::write(f,"valid_cell",{1,1},H5T_STD_U8LE,H5T_NATIVE_UCHAR,&valid);
   table_file::write(f,"mask_reason_flags",{1,1},H5T_STD_U16LE,H5T_NATIVE_USHORT,&flags);
   f.close_checked();return path;
  };
  auto table=write("synthetic.h5",metadata),sha=hash_file(table);
  rejects([&]{load_opacity_table(table,sha,identity);},"candidate accepted without qualification or ledger");
  auto loaded=load_opacity_table(table,sha,identity,true);
  require(loaded.query.query(std::exp(-15),std::exp(8)).kappa==1,"candidate mean failed");
  loaded.query.mean=OpacityMean::rosseland;
  require(std::abs(loaded.query.query(std::exp(-15),std::exp(8)).kappa/std::exp(1.)-1)<1e-14,"Rosseland mean failed");
  auto bad=identity;bad.abundance_sha256=std::string(64,'a');
  rejects([&]{load_opacity_table(table,sha,bad,true);},"wrong abundance identity accepted");
  rejects([&]{load_opacity_table(table,std::string(64,'f'),identity,true);},"corrupt table identity accepted");
  auto swappedmeta=metadata;swappedmeta["means"]={"rosseland","planck"};
  auto swapped=write("swapped-means.h5",swappedmeta);
  rejects([&]{load_opacity_table(swapped,hash_file(swapped),identity,true);},"swapped mean order accepted");
  auto missingmeta=metadata;missingmeta.erase("means");auto missing=write("missing-means.h5",missingmeta);
  rejects([&]{load_opacity_table(missing,hash_file(missing),identity,true);},"missing mean labels accepted");
  auto pilotmeta=metadata;pilotmeta["qualification_status"]="pilot_only_not_frozen";
  auto pilot=write("pilot.h5",pilotmeta);
  rejects([&]{load_opacity_table(pilot,hash_file(pilot),identity,true);},"pilot accepted by qualification flag");
  auto report=directory/"synthetic-report.txt";
  {std::ofstream out(report);out<<"Synthetic loader unit test; no physical data acceptance.\n";}
  Json ledger={{"format","map.opacity.acceptance.v1"},{"status","accepted"},{"table_sha256",sha},
   {"identity",id},{"independent_report",{{"path",report.filename().string()},{"sha256",hash_file(report.string())}}}};
  auto ledgerpath=directory/"synthetic-ledger.json";
  {std::ofstream out(ledgerpath);out<<ledger.dump();}
  auto accepted=load_opacity_table(table,sha,identity,false,ledgerpath.string(),hash_file(ledgerpath.string()));
  require(!accepted.acceptance_report_sha256.empty(),"accepted report identity not retained");
  {std::ofstream out(report,std::ios::app);out<<"modified";}
  rejects([&]{load_opacity_table(table,sha,identity,false,ledgerpath.string(),hash_file(ledgerpath.string()));},"modified acceptance report accepted");
  std::cout<<"opacity file/identity/qualification/acceptance ledger tests passed\n";
 }catch(const std::exception &e){std::cerr<<e.what()<<'\n';result=1;}
 std::filesystem::remove_all(directory);
 Kokkos::finalize();return result;
}
