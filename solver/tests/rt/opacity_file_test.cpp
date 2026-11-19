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
  auto write=[&](const std::string &name,const Json &meta,const std::string &defect=""){
   auto path=(directory/name).string();
   table_file::Handle f(H5Fcreate(path.c_str(),H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT),H5Fclose);
   auto text=meta.dump();double x[2]={-20,-10},y[2]={7,9},values[8]={0,0,0,0,1,1,1,1};
   unsigned char valid=1;unsigned short flags=0;
   table_file::write(f,"metadata",{text.size()},H5T_STD_U8LE,H5T_NATIVE_UCHAR,text.data());
   table_file::write(f,"logrho",{2},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,x);
   table_file::write(f,"logT",{2},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,y);
   if(meta.at("format")=="map_continuum_opacity_logbicubic_hermite_v1") {
    double jets[32]{};unsigned char status[4]={1,1,1,1};
    for(int m=0;m<2;++m)for(int i=0;i<4;++i)jets[m*16+i*4]=m;
    if(defect=="nonfinite")jets[7]=NAN;
    if(defect=="underflow")jets[0]=-1000;
    if(defect=="uncertified")status[0]=0;
    if(defect=="unknown_status")status[0]=2;
    if(defect!="missing_jets")table_file::write(f,"log_jets",defect=="rank"?std::vector<hsize_t>{2,4,4}:std::vector<hsize_t>{2,2,2,4},
     defect=="type"?H5T_IEEE_F32LE:H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,jets);
    table_file::write(f,"jet_status",{2,2},H5T_STD_U8LE,H5T_NATIVE_UCHAR,status);
   } else table_file::write(f,"logkappa",{2,2,2},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,values);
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
  auto cubicmeta=metadata;
  cubicmeta["format"]="map_continuum_opacity_logbicubic_hermite_v1";
  cubicmeta["jet_order"]={"F","Fx","Fy","Fxy"};
  cubicmeta["numerical_schema_sha256"]=opacity_bicubic_schema_sha256;
  cubicmeta["mixed_jet_protocol_sha256"]=std::string(64,'5');
  auto cubicpath=write("cubic.h5",cubicmeta),cubicsha=hash_file(cubicpath);
  rejects([&]{load_opacity_table(cubicpath,cubicsha,identity);},"C1 candidate bypassed production ledger");
  auto cubic=load_opacity_table(cubicpath,cubicsha,identity,true);
  require(cubic.query.layout==OpacityLayout::log_bicubic_hermite&&cubic.query.logkappa.extent(0)==0,
          "C1 format not explicitly dispatched");
  for(auto mean:{OpacityMean::planck,OpacityMean::rosseland}) {
   cubic.query.mean=mean;auto r=cubic.query.query(std::exp(-15),std::exp(8));
   require(r.status==OpacityStatus::ok&&std::abs(r.kappa/std::exp(int(mean))-1)<1e-14&&
           r.dlogk_dlogrho==0&&r.dlogk_dlogT==0,"C1 file query failed");
  }
  for(const auto *defect:{"nonfinite","underflow","uncertified","unknown_status","missing_jets","rank","type"}) {
   auto path=write(std::string("cubic-")+defect+".h5",cubicmeta,defect);
   rejects([&]{load_opacity_table(path,hash_file(path),identity,true);},"corrupt C1 table accepted");
  }
  for(const auto *field:{"jet_order","numerical_schema_sha256","mixed_jet_protocol_sha256"}) {
   auto badmeta=cubicmeta;badmeta.erase(field);auto path=write(std::string("missing-")+field+".h5",badmeta);
   rejects([&]{load_opacity_table(path,hash_file(path),identity,true);},"C1 numerical identity missing accepted");
  }
  auto wrongschema=cubicmeta;wrongschema["numerical_schema_sha256"]=std::string(64,'f');
  auto wrongpath=write("wrong-schema.h5",wrongschema);
  rejects([&]{load_opacity_table(wrongpath,hash_file(wrongpath),identity,true);},"C1 wrong schema accepted");
  auto wrongorder=cubicmeta;wrongorder["jet_order"]={"F","Fy","Fx","Fxy"};
  auto orderpath=write("wrong-jet-order.h5",wrongorder);
  rejects([&]{load_opacity_table(orderpath,hash_file(orderpath),identity,true);},"C1 swapped jet fields accepted");
  // A bilinear ledger cannot grant acceptance to the new C1 table SHA.
  rejects([&]{load_opacity_table(cubicpath,cubicsha,identity,false,ledgerpath.string(),hash_file(ledgerpath.string()));},
          "old bilinear acceptance granted to C1 table");
  ledger["table_sha256"]=cubicsha;auto cubicledger=directory/"cubic-ledger.json";
  {std::ofstream out(cubicledger);out<<ledger.dump();}
  auto cubicaccepted=load_opacity_table(cubicpath,cubicsha,identity,false,cubicledger.string(),hash_file(cubicledger.string()));
  require(!cubicaccepted.acceptance_report_sha256.empty(),"C1 accepted report identity missing");
  {std::ofstream out(report,std::ios::app);out<<"modified";}
  rejects([&]{load_opacity_table(table,sha,identity,false,ledgerpath.string(),hash_file(ledgerpath.string()));},"modified acceptance report accepted");
  std::cout<<"opacity file/identity/qualification/acceptance ledger tests passed\n";
 }catch(const std::exception &e){std::cerr<<e.what()<<'\n';result=1;}
 std::filesystem::remove_all(directory);
 Kokkos::finalize();return result;
}
