// Saved-state permanent regression; separate from full coupled qualification.
// medium.json is a lossless export of a pinned failed-medium HDF5 shard.
// Exactly directions17/21 of the fixed probe23 geometry are solved.
#include "rt/distributed.hpp"
#include "nlohmann/json.hpp"
#include <fstream>
#include <iostream>
namespace d=map::rt::distributed; namespace rt=map::rt; using json=nlohmann::json;
int main(int argc,char**argv){
 MPI_Init(&argc,&argv); Kokkos::initialize(argc,argv); int status=0;
 {
  try {
   const bool regression=argc==1;
   if(!regression&&argc!=4)throw std::runtime_error("usage: fixture [medium.json restart out.json]");
#ifdef MAP_RT_FAILED_MEDIUM_FIXTURE
   const std::string input_path=regression?MAP_RT_FAILED_MEDIUM_FIXTURE:argv[1];
#else
   if(regression)throw std::runtime_error("regression fixture path not compiled");
   const std::string input_path=argv[1];
#endif
   int size;MPI_Comm_size(MPI_COMM_WORLD,&size);if(size!=1)throw std::runtime_error("MPI1 fixture only");
   std::ifstream input(input_path);json in; input>>in;
   d::Options options; options.packs_per_rank=2;options.angle_batch_size=2;
   if(!regression)options.periodic_krylov_restart=std::stoi(argv[2]);options.periodic_max_matvec=1000;options.periodic_relative_tolerance=1e-10;
   d::Geometry g({128,4},{8,2},{0.,0.},{1.e7,312500.},{true,true},options,MPI_COMM_WORLD);
   d::Medium m(g);auto a=rt::make_angles("LSE_S4");d::Boundary boundary(g,a.size());
   auto host_T=Kokkos::create_mirror_view(m.temperature);
   auto host_chi=Kokkos::create_mirror_view(m.chi);
   auto host_B=Kokkos::create_mirror_view(m.source);
   auto host_boundary=Kokkos::create_mirror_view(boundary.incoming);
   auto ids=in["global_node_ids"].get<std::vector<long long>>();
   auto T=in["T"].get<std::vector<double>>(),chi=in["chi"].get<std::vector<double>>();
   if(ids.size()!=512||T.size()!=512||chi.size()!=512)throw std::runtime_error("invalid saved medium size");
   std::map<long long,size_t> slot;for(size_t i=0;i<ids.size();++i)slot[ids[i]]=i;
   for(size_t i=0;i<g.ids.size();++i){
    size_t j=slot.at(g.ids[i]);double t=T[j];d::at(host_T,g,i)=t;d::at(host_chi,g,i)=chi[j];
    d::at(host_B,g,i)=rt::sigma_sb/rt::pi*t*t*t*t;
    auto loc=g.address[i];for(int q=0;q<a.size();++q)host_boundary(q,loc[0],loc[1],loc[2])=rt::sigma_sb/rt::pi*std::pow(6000.,4);
   }
   Kokkos::deep_copy(m.temperature,host_T);
   Kokkos::deep_copy(m.chi,host_chi);
   Kokkos::deep_copy(m.source,host_B);
   Kokkos::deep_copy(boundary.incoming,host_boundary);
   d::Results r(g,a.size());d::BatchSolver batch(g,m,boundary,r,{17,21},a.direction);
   json out={{"status","pass"},{"restart",options.periodic_krylov_restart},{"max_matvec",1000},{"dual_relative_tolerance",1e-10},{"scope","isolated static failed medium, no fluid/RK timestep"}};
   try{batch.physical();}catch(const d::PeriodicFailure&e){out["status"]="periodic_failure";out["error"]=e.what();}
   out["directions"]=json::array();
   for(size_t j=0;j<batch.angles.size();++j){int q=batch.angles[j];json z={{"angle",q},{"matvecs",r.matvecs[q]},{"rhs_scale",r.periodic_rhs_scales[q]},{"I_scale",r.periodic_I_scales[q]},{"mean_loss",r.periodic_mean_losses[q]},{"residual_history",r.residual_history[q]},{"final_true_residual_I",r.residual_I[q]},{"final_true_residual_rhs",r.residual_rhs[q]},{"seam_ids",r.seam_ids[q]},{"seam_fluctuations",r.seam_fluctuations[q]},{"seam_constant",r.seam_constants[q]}};
    auto dir=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),a.direction);z["direction"]={dir(q,0),dir(q,1),dir(q,2)};
    if(out["status"]=="pass"){auto v=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),batch.solvers[j]->values);z["global_node_ids"]=g.ids;z["intensity"]=std::vector<double>(v.data(),v.data()+v.size());}
    out["directions"].push_back(z);
   }
   if(!regression){std::ofstream output(argv[3]);output<<out.dump(2)<<'\n';}
   if(regression){
    if(options.periodic_krylov_restart!=80||out["status"]!="pass")
      throw std::runtime_error("default restart80 failed saved periodic medium");
    for(const auto&z:out["directions"]){
     const int q=z["angle"];
     if(z["matvecs"].get<int>()>1000||z["final_true_residual_I"].get<double>()>1e-10||
        z["final_true_residual_rhs"].get<double>()>1e-10)
      throw std::runtime_error("original dual true-residual/call gate failed");
     const auto values=z["intensity"].get<std::vector<double>>();
     const auto owned=z["global_node_ids"].get<std::vector<long long>>();
     const auto reference=in["independent_reference"]["I"+std::to_string(q)].get<std::vector<double>>();
     double error=0,scale=0;
     for(size_t i=0;i<values.size();++i){
      if(!std::isfinite(values[i])||values[i]<=0)throw std::runtime_error("invalid intensity");
      error=std::max(error,std::abs(values[i]-reference.at(owned[i])));
      scale=std::max(scale,std::abs(reference.at(owned[i])));
     }
     if(!(scale>0)||error/scale>1e-8)throw std::runtime_error("independent fullnode intensity comparison failed");
    }
   }
   std::cout<<out["status"]<<" restart="<<options.periodic_krylov_restart<<'\n';
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';status=2;}
 }
 Kokkos::finalize();MPI_Finalize();return status;
}
