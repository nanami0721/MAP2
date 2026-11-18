#pragma once
#include "nd/state.hpp"
#include "rt/distributed.hpp"
#include "rt/material.hpp"
#include <memory>
namespace map::nd {
struct RadiationNode {
  int pack=0, slot=0, x[3]{}, boundary_offset[3]{};
  bool center=false;
};
struct RadiationRhs {
  std::shared_ptr<rt::distributed::Results> transfer;
  double timestep=INFINITY, volume_source=0, absolute_source=0,
         boundary_flux=0, absolute_boundary_flux=0;
  long long state_version=0;
  int attempt=0, stage=0;
};
class RadiationDriver {
  Mesh &mesh;
  std::unique_ptr<rt::distributed::Geometry> geometry;
  std::unique_ptr<rt::distributed::PlanCache> cache;
  std::unique_ptr<rt::distributed::Medium> medium;
  std::unique_ptr<rt::distributed::Boundary> boundary;
  rt::Angles angles;
  rt::MaterialAdapter adapter;
  Kokkos::View<RadiationNode *> nodes;
  Kokkos::View<rt::MaterialResult *> material;
  Kokkos::View<int *[3]> rt_addresses;
public:
  explicit RadiationDriver(Mesh &m) : mesh(m) {
    namespace dist=rt::distributed;
    dist::Options options;
    options.shared_face_heating=true;
    options.output_intensity=false;
    options.packs_per_rank=m.c.packs;
    options.angle_batch_size=m.c.radiation_batch;
    std::vector<int> shape, blocks;
    std::vector<double> lower,upper;
    std::vector<bool> periodic;
    for(int d=0;d<D;++d) {
      shape.push_back(m.g.global[d]);blocks.push_back(m.g.n[d]);
      lower.push_back(m.g.lo[d]*m.c.unit_length);
      upper.push_back((m.g.lo[d]+m.g.dx[d]*m.g.global[d])*m.c.unit_length);
      periodic.push_back(m.g.bc[d]==0);
    }
    angles=rt::make_angles(m.c.radiation_quadrature,m.c.radiation_polar);
    geometry=std::make_unique<dist::Geometry>(shape,blocks,lower,upper,periodic,options,MPI_COMM_WORLD);
    cache=std::make_unique<dist::PlanCache>(*geometry);
    medium=std::make_unique<dist::Medium>(*geometry);
    boundary=std::make_unique<dist::Boundary>(*geometry,angles.size());
    adapter.eos=m.g.eos;
    adapter.ideal_mean_molecular_weight=m.c.radiation_mu;
    adapter.opacity.kind=m.c.opacity_model=="constant"?rt::OpacityKind::constant:rt::OpacityKind::power_law;
    adapter.opacity.mean=m.c.opacity_mean=="planck"?rt::OpacityMean::planck:rt::OpacityMean::rosseland;
    adapter.opacity.constant_kappa=m.c.opacity_kappa;
    adapter.opacity.rho_ref=m.c.opacity_rho_ref;
    adapter.opacity.T_ref=m.c.opacity_T_ref;
    adapter.opacity.rho_power=m.c.opacity_rho_power;
    adapter.opacity.T_power=m.c.opacity_T_power;
    nodes=decltype(nodes)("fluid_to_rt_nodes",geometry->ids.size());
    material=decltype(material)("rt_material_stage",geometry->ids.size());
    rt_addresses=decltype(rt_addresses)("rt_stage_addresses",geometry->ids.size());
    auto hn=Kokkos::create_mirror_view(nodes);
    auto ha=Kokkos::create_mirror_view(rt_addresses);
    for(size_t i=0;i<geometry->ids.size();++i) {
      auto v=geometry->coord(geometry->ids[i]);
      int block=geometry->block_of(geometry->ids[i]);
      auto &node=hn(i);
      const auto &b=m.all.at(block);
      if(b.owner!=m.rank)throw std::runtime_error("fluid/RT block owner mismatch");
      node.pack=b.pack;node.slot=b.slot;
      node.center=dist::material_center(*geometry,v);
      for(int d=0;d<3;++d) {
        int global=v[d]-(d<D&&!periodic[d]?1:0);
        if(d<D&&!periodic[d]) {
          if(v[d]==0) {global=0;node.boundary_offset[d]=-1;}
          if(v[d]==geometry->n[d]-1) {global=geometry->shape[d]-1;node.boundary_offset[d]=1;}
        }
        node.x[d]=global-b.start[d];
        ha(i,d)=geometry->address[i][d];
      }
    }
    Kokkos::deep_copy(nodes,hn);Kokkos::deep_copy(rt_addresses,ha);
  }
  RadiationRhs evaluate(int state,long long version,int attempt,int stage) {
    namespace dist=rt::distributed;
    RadiationRhs rhs;
    rhs.state_version=version;rhs.attempt=attempt;rhs.stage=stage;
    auto nodes=this->nodes;
    auto material=this->material;
    auto packs=mesh.device;
    auto adapter=this->adapter;
    auto addresses=rt_addresses;
    auto T=medium->temperature,chi=medium->chi;
    auto incoming=boundary->incoming;
    int boundary_kind=mesh.c.radiation_boundary=="material"?0:
                      mesh.c.radiation_boundary=="fixed_blackbody"?1:2;
    double boundary_T=mesh.c.radiation_boundary_temperature;
    int nang=angles.size();
    bool magnetic=mesh.g.magnetic;
    int invalid=0;
    Kokkos::parallel_reduce("fluid_stage_to_radiation_material",int(nodes.extent(0)),
      KOKKOS_LAMBDA(int i,int &bad) {
        auto node=nodes(i);auto fluid_pack=packs(node.pack);
        double rho=0,thermal=0;
        for(int mask=0;mask<(1<<D);++mask) {
          int x[3]={node.x[0],node.x[1],node.x[2]};
          double weight=1;
          for(int d=0;d<D;++d) {
            if(node.boundary_offset[d]) {
              weight*=.5;
              if((mask>>d)&1)x[d]+=node.boundary_offset[d];
            } else if((mask>>d)&1)weight=0;
          }
          if(weight==0)continue;
          double r=at(fluid_pack.u[state],node.slot,RHO,x);
          double e=at(fluid_pack.u[state],node.slot,EN,x);
          for(int d=0;d<V;++d) {
            double momentum=at(fluid_pack.u[state],node.slot,MOM+d,x);
            e-=.5*momentum*momentum/r;
            if(magnetic) {
              double B=0;
              if(d<D) {
                int y[3]={x[0],x[1],x[2]};++y[d];
                B=.5*(at(fluid_pack.b[state][d],node.slot,0,x)+at(fluid_pack.b[state][d],node.slot,0,y));
              } else B=at(fluid_pack.u[state],node.slot,CB+d-D,x);
              e-=.5*B*B;
            }
          }
          rho+=weight*r;thermal+=weight*e;
        }
        auto value=adapter.from_internal(rho,thermal);
        material(i)=value;
        if(value.status!=rt::MaterialStatus::ok)++bad;
        int p=addresses(i,0),b=addresses(i,1),n=addresses(i,2);
        T(p,b,n)=value.T;chi(p,b,n)=value.opacity.chi;
        double B=boundary_kind==0?value.B:
                 boundary_kind==1?rt::sigma_sb/rt::pi*Kokkos::pow(boundary_T,4):0;
        for(int q=0;q<nang;++q)incoming(q,p,b,n)=B;
      },invalid);
    Kokkos::fence();
    dist::coordinated(geometry->comm,invalid?"radiation_material_EOS_or_opacity_failure":"");
    double maxima[3]{};
    for(int which=0;which<3;++which) {
      double maximum=0;
      Kokkos::parallel_reduce("radiation_sensitivity_max",int(nodes.extent(0)),
        KOKKOS_LAMBDA(int i,double &v) {
          auto m=material(i);
          double value=which==0?m.source_energy_sensitivity:
                       which==1?m.logchi_energy_sensitivity:m.B;
          if(value>v)v=value;
        },Kokkos::Max<double>(maximum));
      maxima[which]=maximum;
    }
    if(boundary_kind==1)maxima[2]=std::max(maxima[2],rt::sigma_sb/rt::pi*std::pow(boundary_T,4));
    MPI_Allreduce(MPI_IN_PLACE,maxima,3,MPI_DOUBLE,MPI_MAX,geometry->comm);
    rt::RadiationResponseBound bound;
    bound.source_sensitivity=maxima[0];bound.opacity_sensitivity=maxima[1];bound.intensity_max=maxima[2];
    double geometric=0,hmax=0;
    auto weights=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),angles.weight);
    auto directions=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),angles.direction);
    for(int d=0;d<D;++d) {
      double wd=0;
      for(int q=0;q<nang;++q)wd+=weights(q)*std::abs(directions(q,d));
      geometric+=wd/geometry->dx[d];hmax=std::max(hmax,geometry->dx[d]);
    }
    bound.face_rate=2*bound.intensity_sensitivity()*geometric;
    rhs.transfer=std::make_shared<dist::Results>(dist::solve(*geometry,*medium,angles,*boundary,cache.get()));
    auto J=rhs.transfer->J,Qabs=rhs.transfer->Qabs,Qface=rhs.transfer->Qface,Qrad=rhs.transfer->Qrad;
    double dt=INFINITY;
    double safety=mesh.c.radiation_safety;
    Kokkos::parallel_reduce("radiation_global_response_dt",int(nodes.extent(0)),
      KOKKOS_LAMBDA(int i,double &v) {
        if(!nodes(i).center)return;
        int p=addresses(i,0),b=addresses(i,1),n=addresses(i,2);
        double value=bound.timestep_cgs(material(i),J(p,b,n),Qabs(p,b,n),Qface(p,b,n),Qrad(p,b,n),hmax,safety);
        if(value<v)v=value;
      },Kokkos::Min<double>(dt));
    MPI_Allreduce(MPI_IN_PLACE,&dt,1,MPI_DOUBLE,MPI_MIN,geometry->comm);
    rhs.timestep=dt/mesh.g.eos.units().time();
    double volume=1;
    for(int d=0;d<D;++d)volume*=geometry->dx[d];
    auto hq=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),Qrad);
    auto hn=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),nodes);
    double budgets[4]{};
    for(size_t i=0;i<geometry->ids.size();++i)if(hn(i).center) {
      auto a=geometry->address[i];double q=hq(a[0],a[1],a[2]);
      budgets[0]+=q*volume;budgets[1]+=std::abs(q)*volume;
    }
    auto hf=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rhs.transfer->Fface);
    for(size_t f=0;f<rhs.transfer->face_ids.size();++f) {
      int d=rhs.transfer->face_normals[f];
      if(geometry->periodic[d])continue;
      auto v=geometry->coord(rhs.transfer->face_anchors[f]);
      int sign=v[d]==0?-1:(v[d]==geometry->n[d]-2?1:0);
      double flux=sign*hf(f)*volume/geometry->dx[d];
      budgets[2]+=flux;budgets[3]+=std::abs(flux);
    }
    MPI_Allreduce(MPI_IN_PLACE,budgets,4,MPI_DOUBLE,MPI_SUM,geometry->comm);
    rhs.volume_source=budgets[0];rhs.absolute_source=budgets[1];
    rhs.boundary_flux=budgets[2];rhs.absolute_boundary_flux=budgets[3];
    return rhs;
  }
  void refresh_output(long long version) {
    auto rhs=evaluate(0,version,0,-1);
    if(mesh.radiation_diagnostics.empty())
      for(auto &p:mesh.packs)mesh.radiation_diagnostics.emplace_back(
        "accepted_radiation_diagnostics",p.d.count,10,mesh.g.n[2],mesh.g.n[1],mesh.g.n[0]);
    Kokkos::View<Array *> outputs("radiation_output_handles",mesh.packs.size());
    auto ho=Kokkos::create_mirror_view(outputs);
    for(size_t p=0;p<mesh.packs.size();++p)ho(p)=mesh.radiation_diagnostics[p];
    Kokkos::deep_copy(outputs,ho);
    auto nodes=this->nodes;auto material=this->material;auto addresses=rt_addresses;
    auto qabs=rhs.transfer->Qabs,qface=rhs.transfer->Qface,w=rhs.transfer->mixing_w,
         qrad=rhs.transfer->Qrad,J=rhs.transfer->J,qdiv=rhs.transfer->Qdiv;
    Kokkos::parallel_for("accepted_state_radiation_output",int(nodes.extent(0)),KOKKOS_LAMBDA(int i) {
      auto n=nodes(i);if(!n.center)return;
      auto out=outputs(n.pack);auto m=material(i);
      int p=addresses(i,0),b=addresses(i,1),c=addresses(i,2);
      double values[10]={m.T,m.opacity.chi,J(p,b,c),qabs(p,b,c),qface(p,b,c),w(p,b,c),
                         qrad(p,b,c),qdiv(p,b,c),m.cv_cgs,m.ne};
      for(int v=0;v<10;++v)out(n.slot,v,n.x[2],n.x[1],n.x[0])=values[v];
    });
    Kokkos::fence();
    mesh.radiation_diagnostic_version=version;
  }
  void apply(const RadiationRhs &rhs,int stage,double dt,bool thermal_only) {
    if(thermal_only)
      for(auto &p:mesh.packs) {
        Kokkos::deep_copy(p.d.u[stage+1],p.d.u[0]);
        if(mesh.g.magnetic)for(int d=0;d<D;++d)Kokkos::deep_copy(p.d.b[stage+1][d],p.d.b[0][d]);
      }
    auto nodes=this->nodes;
    auto packs=mesh.device;
    auto addresses=rt_addresses;
    auto Q=rhs.transfer->Qrad;
    double heating_unit=mesh.g.eos.units().volumetric_heating();
    double weight=stage?.5:1;
    Kokkos::parallel_for("SSPRK2_radiation_total_energy",int(nodes.extent(0)),KOKKOS_LAMBDA(int i) {
      auto n=nodes(i);if(!n.center)return;
      auto p=packs(n.pack);
      double source=Q(addresses(i,0),addresses(i,1),addresses(i,2))/heating_unit;
      if(thermal_only)
        at(p.u[stage+1],n.slot,EN,n.x)=(stage?.5:0)*at(p.u[0],n.slot,EN,n.x)+
          weight*(at(p.u[stage],n.slot,EN,n.x)+dt*source);
      else at(p.u[stage+1],n.slot,EN,n.x)+=weight*dt*source;
    });
    Kokkos::fence();
  }
};
} // namespace map::nd
