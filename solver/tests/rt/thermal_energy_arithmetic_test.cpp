#include "nd/radiation_energy.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
int main(int argc,char **argv) {
 Kokkos::initialize(argc,argv);int status=0;
 try {
  constexpr int count=3;
  map::nd::CoupledEnergyWorkspace workspace(count);
  auto rejects=[&](auto call){bool rejected=false;try{call();}catch(const std::runtime_error &){rejected=true;}if(!rejected)throw std::runtime_error("stale thermal RHS accepted");};
  rejects([&]{workspace.require(0,0,count);});
  Kokkos::View<double *[4]> data("thermal_adversarial_rounding",count);
  auto host=Kokkos::create_mirror_view(data);
  for(int i=0;i<count;++i) {
   double initial=std::ldexp(1.,(i-1)*400),ulp=std::nextafter(initial,INFINITY)-initial;
   host(i,0)=initial;host(i,1)=1.25*ulp;host(i,2)=.25*ulp;host(i,3)=std::nextafter(initial,INFINITY);
  }
  Kokkos::deep_copy(data,host);workspace.begin(0,0,count);auto rhs=workspace.first_rhs;
  Kokkos::View<double *> predictor("thermal_predictor",count),final("thermal_final",count);
  Kokkos::parallel_for("thermal_predictor_proof",count,KOKKOS_LAMBDA(int i){rhs(i)=data(i,1);predictor(i)=map::nd::coupled_energy_predictor(data(i,0),1.,rhs(i));});
  Kokkos::fence();workspace.ready=true;workspace.require(0,0,count);
  Kokkos::parallel_for("thermal_corrector_proof",count,KOKKOS_LAMBDA(int i){final(i)=map::nd::coupled_energy_corrector(data(i,0),1.,rhs(i),data(i,2));});
  Kokkos::fence();workspace.invalidate();rejects([&]{workspace.require(0,0,count);});
  auto p=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),predictor),f=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),final);
  for(int i=0;i<count;++i)if(p(i)!=host(i,3)||f(i)!=host(i,3))throw std::runtime_error("thermal predictor/final not nearest-even");
  workspace.begin(0,1,count);rejects([&]{workspace.require(0,1,count);}); // rollback/retry must overwrite RHS0
  workspace.ready=true;rejects([&]{workspace.require(0,0,count);});workspace.invalidate();
  map::nd::CoupledEnergyWorkspace restored(count);rejects([&]{restored.require(64,0,count);});restored.begin(64,0,count);rejects([&]{restored.require(64,0,count);});
  std::cout<<"thermal nearest-even adversarial controls and run-local retry/restart workspace guards passed\n";
 }catch(const std::exception &e){std::cerr<<e.what()<<'\n';status=2;}
 Kokkos::finalize();return status;
}
