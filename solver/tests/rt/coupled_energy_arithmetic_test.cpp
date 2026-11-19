#include "nd/radiation_energy.hpp"
#include "nlohmann/json.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
using Json = nlohmann::json;
int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  int status = 0;
  try {
    auto must_reject = [](auto check) {
      bool rejected = false;
      try { check(); } catch (const std::runtime_error &) { rejected = true; }
      if (!rejected) throw std::runtime_error("stale workspace accepted");
    };
    map::nd::CoupledEnergyWorkspace proof(2);
    if (proof.bytes() != 2*sizeof(double)) throw std::runtime_error("workspace byte count");
    must_reject([&]{ proof.require(0,0,2); });
    proof.begin(0,0,2);
    must_reject([&]{ proof.require(0,0,2); }); // Not ready before first kernel.
    proof.ready=true;proof.require(0,0,2);
    must_reject([&]{ proof.require(1,0,2); });
    must_reject([&]{ proof.require(0,1,2); });
    proof.begin(0,1,2); // A retry invalidates the preceding first-stage RHS.
    must_reject([&]{ proof.require(0,1,2); });
    proof.ready=true;proof.invalidate();
    must_reject([&]{ proof.require(0,1,2); });
    must_reject([&]{ proof.begin(0,0,3); });
    std::ifstream input(MAP_RT_ENERGY_ARITHMETIC_FIXTURE);
    Json fixture; input >> fixture;
    for (const auto &row : fixture.at("rows")) {
      const auto hi=row.at("reference_hi").get<std::vector<double>>();
      const auto lo=row.at("reference_lo").get<std::vector<double>>();
      const int count=hi.size();
      Kokkos::View<double *[5]> data("saved_energy_RHS",count);
      auto host=Kokkos::create_mirror_view(data);
      const char *names[]={"E0","R0","Q0","R1","Q1"};
      for(int j=0;j<5;++j) {
        const auto v=row.at(names[j]).get<std::vector<double>>();
        if(v.size()!=hi.size()||lo.size()!=hi.size())throw std::runtime_error("fixture shape mismatch");
        for(int i=0;i<count;++i)host(i,j)=v[i];
      }
      Kokkos::deep_copy(data,host);
      map::nd::CoupledEnergyWorkspace workspace(count);
      workspace.begin(row.at("step").get<int>(),0,count);
      auto first=workspace.first_rhs;
      Kokkos::View<double *> predictor("rounded_energy_predictor",count);
      Kokkos::View<double *[4]> results("energy_arithmetic_results",count);
      const double dt=row.at("dt");
      Kokkos::parallel_for("saved_coupled_energy_predictor",count,KOKKOS_LAMBDA(int i) {
        first(i)=data(i,1)+data(i,2);
        predictor(i)=map::nd::coupled_energy_predictor(data(i,0),dt,first(i));
      });
      Kokkos::fence();workspace.ready=true;
      workspace.require(row.at("step").get<int>(),0,count);
      Kokkos::parallel_for("saved_coupled_energy_corrector",count,KOKKOS_LAMBDA(int i) {
        const double initial=data(i,0),second=data(i,3)+data(i,4);
        double old_predictor=initial+dt*data(i,1);old_predictor+=dt*data(i,2);
        double old_final=.5*initial+.5*(old_predictor+dt*data(i,3));old_final+=.5*dt*data(i,4);
        results(i,0)=map::nd::coupled_energy_corrector(initial,dt,first(i),second);
        results(i,1)=old_final;
        results(i,2)=.5*initial+.5*(predictor(i)+dt*second);
        results(i,3)=initial+.5*((predictor(i)-initial)+dt*second);
      });
      Kokkos::fence();workspace.invalidate();
      auto values=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),results);
      double errors[4]={};int correctly_rounded=0;
      for(int i=0;i<count;++i) {
        for(int j=0;j<4;++j) {
          if(!std::isfinite(values(i,j)))throw std::runtime_error("nonfinite energy update");
          errors[j]+=(values(i,j)-hi.at(i))-lo.at(i);
        }
        correctly_rounded+=values(i,0)==hi.at(i);
        const double ulp=std::nextafter(hi.at(i),INFINITY)-hi.at(i);
        if(std::abs(values(i,0)-hi.at(i))>ulp)
          throw std::runtime_error("Butcher result exceeds1ulp of correctly-rounded oracle");
      }
      const double scale=row.at("volume_energy_scale"),limit=row.at("original_limit_cgs");
      for(double &e:errors)e*=scale;
      // Historical forms are reported, never required to fail on another compiler.
      if(std::abs(errors[0])>limit)throw std::runtime_error("Butcher update fails original saved-step budget");
      std::cout<<"step="<<row.at("step")<<" Butcher="<<errors[0]<<" split="<<errors[1]
               <<" convex="<<errors[2]<<" centered="<<errors[3]<<" unchanged_limit="<<limit
               <<" correctly_rounded_cells="<<correctly_rounded<<'/'<<count<<'\n';
    }
  } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';status=2;}
  Kokkos::finalize();return status;
}
