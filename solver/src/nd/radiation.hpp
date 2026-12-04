#pragma once
#include "radiation_energy.hpp"
#include "nd/solar_column.hpp"
#include "nd/io.hpp"
#include "rt/distributed.hpp"
#include "rt/material.hpp"
#include "hybrid_radiation.hpp"
#include <memory>
namespace map::nd {
struct RadiationNode {
  int pack=0, slot=0, x[3]{}, boundary_offset[3]{};
  bool center=false;
};
KOKKOS_INLINE_FUNCTION double radiation_thermal_density(const DevicePack &pack,
    int state, int slot, const int *x, double rho, bool magnetic) {
  double thermal = at(pack.u[state], slot, EN, x);
  for (int d = 0; d < V; ++d) {
    const double momentum = at(pack.u[state], slot, MOM + d, x);
    thermal -= .5 * momentum * momentum / rho;
    if (magnetic) {
      double field = 0.;
      if (d < D) {
        int y[3] = {x[0], x[1], x[2]};
        ++y[d];
        field = .5 * (at(pack.b[state][d], slot, 0, x) +
                      at(pack.b[state][d], slot, 0, y));
      } else
        field = at(pack.u[state], slot, CB + d - D, x);
      thermal -= .5 * field * field;
    }
  }
  return thermal;
}
struct RadiationRhs {
  std::shared_ptr<rt::distributed::Results> transfer;
  std::shared_ptr<HybridEvaluation> hybrid;
  Json hybrid_budget() const {
    if (!hybrid)
      return nullptr;
    return {{"diffusion_dt_cgs",std::isfinite(hybrid->diffusion_timestep_cgs)
                  ? Json(hybrid->diffusion_timestep_cgs) : Json(nullptr)},
            {"sc_response_dt_cgs",std::isfinite(hybrid->sc_response_timestep_cgs)
                  ? Json(hybrid->sc_response_timestep_cgs) : Json(nullptr)},
            {"thermal_fraction_dt_cgs",std::isfinite(hybrid->thermal_fraction_timestep_cgs)
                  ? Json(hybrid->thermal_fraction_timestep_cgs) : Json(nullptr)},
            {"gray_clamped_queries",hybrid->gray_clamped_queries},
            {"gray_max_clamp_dex",hybrid->gray_max_clamp_dex},
            {"gray_first_clamped_global_node",hybrid->gray_first_clamped_node},
            {"min_overlap_absorption_tau",hybrid->absorption_depth},
            {"max_diffusion_knudsen",hybrid->max_knudsen},
            {"max_overlap_native_flux_error",hybrid->max_overlap_flux_error},
            {"max_overlap_native_flux_error_axis",hybrid->max_overlap_flux_error_axis},
            {"max_overlap_strong_flux_error",hybrid->max_overlap_strong_flux_error},
            {"max_overlap_strong_flux_error_axis",hybrid->max_overlap_strong_flux_error_axis},
            {"max_overlap_weak_flux_jump_ratio",hybrid->max_weak_jump_ratio},
            {"max_overlap_weak_heating_ratio",hybrid->max_weak_heating_ratio},
            {"weak_overlap_faces",hybrid->weak_overlap_faces},
            {"max_overlap_opacity_asymptote_error",hybrid->max_overlap_opacity_error},
            {"sc_defect_cgs",hybrid->correction_source},
            {"absolute_sc_defect_cgs",hybrid->absolute_correction},
            {"merged_flux_closure_cgs",volume_source-hybrid->correction_source+boundary_flux}};
  }
  double timestep=INFINITY, volume_source=0, absolute_source=0,
         boundary_flux=0, absolute_boundary_flux=0, lower_boundary_flux=0, upper_boundary_flux=0;
  long long state_version=0;
  int attempt=0, stage=0;
};
class RadiationDriver {
  struct WallAccumulator {
    double &seconds;double started=MPI_Wtime();
    explicit WallAccumulator(double &value):seconds(value){}
    ~WallAccumulator(){seconds+=MPI_Wtime()-started;}
  };
  // Disjoint material/query/transport/budget timers, plus separately labelled
  // inclusive transport diagnostics. All counters are per MPI rank.
  double eos_seconds=0,opacity_seconds=0,response_seconds=0,transfer_seconds=0,
         budget_seconds=0,audit_seconds=0,total_rhs_seconds=0;
  double center_sweep_seconds=0,face_seconds=0,periodic_closure_seconds=0,
         transport_wait_seconds=0,transport_reduce_seconds=0,medium_exchange_seconds=0;
  long long rhs_calls=0,eos_queries=0,opacity_queries=0;
  long long successful_periodic_operator_calls=0, successful_limiter_updates=0;
  int peak_successful_periodic_operator_calls=0, peak_successful_limiter_updates=0;
  std::vector<double> last_periodic_mean_losses;
  std::string last_periodic_preconditioner="none";
  Mesh &mesh;
  std::string run_directory;
  std::unique_ptr<rt::distributed::Geometry> geometry;
  std::unique_ptr<rt::distributed::PlanCache> cache;
  std::unique_ptr<rt::distributed::Medium> medium;
  std::unique_ptr<rt::distributed::Boundary> boundary;
  rt::Angles angles;
  rt::MaterialAdapter adapter;
  std::unique_ptr<HybridRadiation> hybrid;
  Kokkos::View<RadiationNode *> nodes;
  Kokkos::View<rt::MaterialResult *> material;
  Kokkos::View<int *[3]> rt_addresses;
  Kokkos::View<double *> boundary_factors;
  Kokkos::View<double *[2]> diffusion_response;
  double face_geometric=0,cell_volume_cgs=1;
public:
  size_t energy_workspace_extent() const { return nodes.extent(0); }
  explicit RadiationDriver(Mesh &m,const std::string &directory) : mesh(m),run_directory(directory) {
    namespace dist=rt::distributed;
    dist::Options options;
    options.shared_face_heating=true;
    options.output_intensity=m.c.audit_radiation_intensity();
    options.packs_per_rank=m.c.packs;
    options.angle_batch_size=m.c.radiation_batch;
    options.formal_scheme=rt::parse_formal_scheme(m.c.radiation_formal_scheme);
    options.upstream_scheme=rt::parse_upstream_scheme(m.c.radiation_upstream_scheme);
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
    auto weights=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),angles.weight);
    auto directions=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),angles.direction);
    for(int d=0;d<D;++d) {
      double wd=0;for(int q=0;q<angles.size();++q)wd+=weights(q)*std::abs(directions(q,d));
      face_geometric+=wd/geometry->dx[d];
      cell_volume_cgs*=geometry->dx[d];
    }
    if (m.c.radiation_hybrid_cut_cells > 0)
      hybrid = std::make_unique<HybridRadiation>(*geometry, angles, m.c, cell_volume_cgs, m.g.eos);
    cache=std::make_unique<dist::PlanCache>(*geometry);
    medium=std::make_unique<dist::Medium>(*geometry);
    boundary=std::make_unique<dist::Boundary>(*geometry,angles.size());
    adapter.eos=m.g.eos;
    if(m.c.opacity_model=="castelli_rosseland_2kms")
      adapter.gray=rt::load_castelli_gray(m.c.opacity_table,m.c.opacity_table_sha256,m.g.eos);
    adapter.ideal_mean_molecular_weight=m.c.radiation_mu;
    adapter.opacity.kind=m.c.opacity_model=="constant"?rt::OpacityKind::constant:rt::OpacityKind::power_law;
    adapter.opacity.mean=m.c.opacity_mean=="planck"?rt::OpacityMean::planck:rt::OpacityMean::rosseland;
    adapter.opacity.constant_kappa=m.c.opacity_kappa;
    adapter.opacity.rho_ref=m.c.opacity_rho_ref;
    adapter.opacity.T_ref=m.c.opacity_T_ref;
    adapter.opacity.rho_power=m.c.opacity_rho_power;
    adapter.opacity.T_power=m.c.opacity_T_power;
    if(m.c.opacity_model=="continuum_table") {
      adapter.opacity=m.opacity_owner.query;
      adapter.opacity.mean=m.c.opacity_mean=="planck"?rt::OpacityMean::planck:rt::OpacityMean::rosseland;
    }
    nodes=decltype(nodes)("fluid_to_rt_nodes",geometry->ids.size());
    material=decltype(material)("rt_material_stage",geometry->ids.size());
    rt_addresses=decltype(rt_addresses)("rt_stage_addresses",geometry->ids.size());
    if (m.c.radiation_boundary == "solar_diffusion_vacuum" && m.c.radiation_fixed_dt == 0)
      diffusion_response = decltype(diffusion_response)("solar_diffusion_response", geometry->ids.size());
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
    WallAccumulator rhs_wall(total_rhs_seconds);
    ++rhs_calls;
    double phase_started=MPI_Wtime();
    RadiationRhs rhs;
    rhs.state_version=version;rhs.attempt=attempt;rhs.stage=stage;
    auto nodes=this->nodes;
    auto material=this->material;
    auto packs=mesh.device;
    auto adapter=this->adapter;
    bool inject=false;
    if(const char *rank=std::getenv("MAP_RADIATION_FAIL_RANK")) {
      int selected_stage=std::getenv("MAP_RADIATION_FAIL_STAGE")?std::atoi(std::getenv("MAP_RADIATION_FAIL_STAGE")):0;
      int selected_attempt=std::getenv("MAP_RADIATION_FAIL_ATTEMPT")?std::atoi(std::getenv("MAP_RADIATION_FAIL_ATTEMPT")):0;
      long long selected_step=std::getenv("MAP_RADIATION_FAIL_STEP")?std::atoll(std::getenv("MAP_RADIATION_FAIL_STEP")):0;
      inject=mesh.rank==std::atoi(rank)&&stage==selected_stage&&version==selected_step&&
             (selected_attempt<0||attempt==selected_attempt);
    }
    std::string injection_kind=std::getenv("MAP_RADIATION_FAIL_KIND")?std::getenv("MAP_RADIATION_FAIL_KIND"):"opacity";
    if(inject&&injection_kind=="opacity") {
      adapter.opacity.kind=rt::OpacityKind::continuum_table;
      adapter.opacity.logrho=Kokkos::View<const double *>(); // invalidate local query copy even for a real table
    }
    bool inject_eos=inject&&injection_kind=="EOS";
    if(inject_eos&&adapter.eos.kind!=0)adapter.eos.inverse_max_iterations=0;
    bool inject_illegal=inject_eos&&adapter.eos.kind==0;
    auto addresses=rt_addresses;
    auto T=medium->temperature,chi=medium->chi;
    auto incoming=boundary->incoming;
    int boundary_kind=mesh.c.radiation_boundary=="material"?0:
                      mesh.c.radiation_boundary=="fixed_blackbody"?1:
                      mesh.c.radiation_boundary=="solar_diffusion_vacuum"?3:2;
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
          const double r = at(fluid_pack.u[state],node.slot,RHO,x);
          const double e = radiation_thermal_density(fluid_pack,state,node.slot,x,r,magnetic);
          rho+=weight*r;thermal+=weight*e;
        }
        auto value=adapter.from_internal(rho,inject_illegal?-1:thermal,false);
        material(i)=value;
        if(value.status!=rt::MaterialStatus::ok)++bad;
        int p=addresses(i,0),b=addresses(i,1),n=addresses(i,2);
        T(p,b,n)=value.T;chi(p,b,n)=value.opacity.chi;
        double B=boundary_kind==0?value.B:
                 boundary_kind==1?rt::sigma_sb/rt::pi*Kokkos::pow(boundary_T,4):0;
        for(int q=0;q<nang;++q)incoming(q,p,b,n)=B;
      },invalid);
    Kokkos::fence();
    material_failures(invalid,"EOS_or_internal_energy",rhs);
    eos_seconds+=MPI_Wtime()-phase_started;eos_queries+=nodes.extent(0);
    phase_started=MPI_Wtime();
    if (hybrid) {
      try {
        rhs.hybrid = std::make_shared<HybridEvaluation>(
            hybrid->evaluate(material, *medium, inject && injection_kind == "opacity",
                             inject && injection_kind == "RT"));
      } catch(const std::exception &error) {
        transport_failure(error.what(),rhs);
        throw;
      }
      const auto &h = *rhs.hybrid;
      rhs.transfer = h.result;
      rhs.timestep = h.timestep_cgs / mesh.g.eos.units().time();
      rhs.volume_source = h.volume_source; rhs.absolute_source = h.absolute_source;
      rhs.lower_boundary_flux = h.lower_flux; rhs.upper_boundary_flux = h.upper_flux;
      rhs.boundary_flux = h.lower_flux + h.upper_flux;
      rhs.absolute_boundary_flux = h.absolute_boundary;
      transfer_seconds += MPI_Wtime()-phase_started;
      if (mesh.c.audit_radiation_stages() && stage >= 0)
        write_audit(rhs);
      return rhs;
    }
    invalid=0;
    Kokkos::parallel_reduce("radiation_stage_opacity_query",int(nodes.extent(0)),KOKKOS_LAMBDA(int i,int &bad) {
      auto value=adapter.finish_opacity(material(i));material(i)=value;
      if(value.status!=rt::MaterialStatus::ok)++bad;
      chi(addresses(i,0),addresses(i,1),addresses(i,2))=value.opacity.chi;
    },invalid);
    Kokkos::fence();
    material_failures(invalid,"opacity",rhs);
    opacity_seconds+=MPI_Wtime()-phase_started;opacity_queries+=nodes.extent(0);
    phase_started=MPI_Wtime();
    const bool diffusion_adaptive = boundary_kind == 3 && mesh.c.radiation_fixed_dt == 0.;
    const auto response = diffusion_response;
    if (boundary_kind == 3) {
      const auto directions = angles.direction;
      const double dz = geometry->dx[Grid::vertical];
      int bad_boundary = 0;
      Kokkos::parallel_reduce("solar_diffusion_incoming", int(nodes.extent(0)),
        KOKKOS_LAMBDA(int i, int &bad) {
          constexpr int z = Grid::vertical;
          const auto node = nodes(i);
          if (diffusion_adaptive)
            response(i,0) = response(i,1) = 0.;
          if (node.boundary_offset[z] != -1)
            return;
          const auto pack = packs(node.pack);
          const auto u = pack.u[state];
          double planck[2]{}, source_sensitivity[2]{};
          for (int k = 0; k < 2; ++k) {
            int x[3] = {node.x[0], node.x[1], node.x[2]};
            x[z] += k;
            const double r = at(u, node.slot, RHO, x);
            const double e = radiation_thermal_density(pack,state,node.slot,x,r,magnetic);
            const auto a = adapter.from_internal(r, e, false);
            if (a.status != rt::MaterialStatus::ok)
              ++bad;
            planck[k] = a.B;
            source_sensitivity[k] = a.source_energy_sensitivity;
          }
          const double extinction = material(i).opacity.chi;
          if (!(extinction > 0)) {
            ++bad;
            return;
          }
          const double face_planck = 1.5 * planck[0] - .5 * planck[1];
          if (!(face_planck > 0.) || !finite(face_planck)) {
            ++bad;
            return;
          }
          const double derivative = (planck[1] - planck[0]) / dz;
          const int p = addresses(i,0), b = addresses(i,1), n = addresses(i,2);
          // The outgoing SC segment must end at the same LTE source used
          // by the incoming diffusion expansion. Preserve the half-cell slope.
          T(p,b,n) = Kokkos::sqrt(Kokkos::sqrt(face_planck * (rt::pi / rt::sigma_sb)));
          for (int q = 0; q < nang; ++q) {
            const double mu = directions(q, z);
            if (mu <= 0)
              continue;
            const double intensity = face_planck - mu * derivative / extinction;
            if (!finite(intensity) || intensity < 0)
              ++bad;
            incoming(q,p,b,n) = intensity;
            if (diffusion_adaptive) {
              // I = (1.5 + a) B0 - (0.5 + a) B1, a = mu/(chi*dz).
              // Bound the perturbation induced by each Planck function and
              // by the temperature sensitivity of the boundary opacity.
              const double a = mu / (extinction * dz);
              const double sensitivity = (1.5 + a) * source_sensitivity[0] +
                  (.5 + a) * source_sensitivity[1] +
                  a * absd(planck[0] - planck[1]) * material(i).logchi_energy_sensitivity;
              if (!finite(sensitivity))
                ++bad;
              response(i,0) = maxd(response(i,0), sensitivity);
              response(i,1) = maxd(response(i,1), intensity);
            }
          }
        }, bad_boundary);
      MPI_Allreduce(MPI_IN_PLACE, &bad_boundary, 1, MPI_INT, MPI_SUM, geometry->comm);
      if (bad_boundary)
        throw std::runtime_error("solar diffusion lower boundary returned inadmissible incident intensity");
    }
    const bool linear_response_bound =
        (boundary_kind != 3 || diffusion_adaptive) && geometry->options.formal_scheme == rt::FormalScheme::linear &&
        geometry->options.upstream_scheme == rt::UpstreamScheme::linear;
    rt::RadiationResponseBound bound;

    if (linear_response_bound) {
      double maxima[4]{};
      for(int which=0;which<3;++which) {
        double maximum=0;
        Kokkos::parallel_reduce("radiation_sensitivity_max",int(nodes.extent(0)),
          KOKKOS_LAMBDA(int i,double &v) {
            auto m=material(i);
            double value=which==0?m.source_energy_sensitivity:
                         which==1?m.logchi_energy_sensitivity:m.B;
            if (diffusion_adaptive && which == 2)
              value = maxd(value, response(i,1));
            if(value>v)v=value;
          },Kokkos::Max<double>(maximum));
        maxima[which]=maximum;
      }
      if(boundary_kind==1)maxima[2]=std::max(maxima[2],rt::sigma_sb/rt::pi*std::pow(boundary_T,4));
      if (diffusion_adaptive)
        Kokkos::parallel_reduce("solar_diffusion_sensitivity_max", int(nodes.extent(0)),
          KOKKOS_LAMBDA(int i, double &v) { v = maxd(v, response(i,0)); },
          Kokkos::Max<double>(maxima[3]));
      MPI_Allreduce(MPI_IN_PLACE,maxima,diffusion_adaptive ? 4 : 3,MPI_DOUBLE,MPI_MAX,geometry->comm);
      bound.incoming_sensitivity=maxima[3];
      bound.source_sensitivity=maxima[0];bound.opacity_sensitivity=maxima[1];bound.intensity_max=maxima[2];
      bound.face_rate=2*bound.intensity_sensitivity()*face_geometric;
    }
    if(inject&&injection_kind=="RT"&&!geometry->ids.empty()) {
      Kokkos::parallel_for("inject_ranklocal_RT_invalid_chi",1,KOKKOS_LAMBDA(int) {
        chi(addresses(0,0),addresses(0,1),addresses(0,2))=-1;
      });
      Kokkos::fence();
    }
    response_seconds+=MPI_Wtime()-phase_started;
    phase_started=MPI_Wtime();
    try {
      rhs.transfer=std::make_shared<dist::Results>(dist::solve(*geometry,*medium,angles,*boundary,cache.get()));
    } catch(const dist::PeriodicFailure &error) {
      auto metadata = static_replay_transport();
      metadata.update({{"residual_history_columns",{"operator_calls","kind_0warm_1Arnoldi_2true_3final","residual_over_I","residual_over_rhs"}},
        {"residual_history",error.history},{"matvecs",error.matvecs},
        {"rhs_scales",error.rhs_scales},{"I_scales",error.I_scales},
        {"preconditioner",error.preconditioner},{"mean_losses",error.mean_losses},
        {"limiter_history_columns",{"outer","direct_over_I","residual_over_I","residual_over_rhs"}},
        {"limiter_history",error.limiter_history}});
      transport_failure(error.what(),rhs,metadata);
      throw;
    } catch(const std::exception &error) {
      transport_failure(error.what(),rhs);
      throw;
    }
    transfer_seconds+=MPI_Wtime()-phase_started;
    last_periodic_mean_losses=rhs.transfer->periodic_mean_losses;
    last_periodic_preconditioner=rhs.transfer->periodic_preconditioner;
    for(int calls:rhs.transfer->matvecs) {
      successful_periodic_operator_calls+=calls;
      peak_successful_periodic_operator_calls=std::max(peak_successful_periodic_operator_calls,calls);
    }
    for(const auto &history:rhs.transfer->limiter_history) {
      const int steps=history.size();
      successful_limiter_updates+=steps;
      peak_successful_limiter_updates=std::max(peak_successful_limiter_updates,steps);
    }
    center_sweep_seconds+=rhs.transfer->center_sweep_seconds;
    face_seconds+=rhs.transfer->face_seconds;
    periodic_closure_seconds+=rhs.transfer->closure_seconds;
    transport_wait_seconds+=rhs.transfer->wait_seconds;
    transport_reduce_seconds+=rhs.transfer->reduce_seconds;
    medium_exchange_seconds+=rhs.transfer->medium_exchange_seconds;
    phase_started=MPI_Wtime();
    auto J=rhs.transfer->J,Qabs=rhs.transfer->Qabs,Qface=rhs.transfer->Qface,Qrad=rhs.transfer->Qrad;
    auto depth=rhs.transfer->heating_depth;
    double dt=INFINITY;
    double safety=mesh.c.radiation_safety;
    Kokkos::parallel_reduce("radiation_global_response_dt",int(nodes.extent(0)),
      KOKKOS_LAMBDA(int i,double &v) {
        if(!nodes(i).center)return;
        int p=addresses(i,0),b=addresses(i,1),n=addresses(i,2);
        double value = linear_response_bound
            ? bound.timestep_cgs(material(i),J(p,b,n),Qabs(p,b,n),Qface(p,b,n),Qrad(p,b,n),depth(p,b,n),safety)
            : rt::radiation_fraction_timestep(material(i),Qrad(p,b,n),safety);
        if(value<v)v=value;
      },Kokkos::Min<double>(dt));
    MPI_Allreduce(MPI_IN_PLACE,&dt,1,MPI_DOUBLE,MPI_MIN,geometry->comm);
    rhs.timestep=dt/mesh.g.eos.units().time();
    double volume=cell_volume_cgs;
    double budgets[6]{};
    for(int which=0;which<2;++which) {
      double sum=0;
      Kokkos::parallel_reduce("radiation_volume_budget",int(nodes.extent(0)),KOKKOS_LAMBDA(int i,double &total) {
        if(!nodes(i).center)return;
        int p=addresses(i,0),b=addresses(i,1),n=addresses(i,2);
        double q=Qrad(p,b,n);total+=(which?Kokkos::abs(q):q)*volume;
      },sum);
      budgets[which]=sum;
    }
    if(boundary_factors.extent(0)!=rhs.transfer->face_ids.size()) {
      boundary_factors=Kokkos::View<double *>("rt_boundary_face_area_factors",rhs.transfer->face_ids.size());
      auto h=Kokkos::create_mirror_view(boundary_factors);
      for(size_t f=0;f<rhs.transfer->face_ids.size();++f) {
        int d=rhs.transfer->face_normals[f];auto v=geometry->coord(rhs.transfer->face_anchors[f]);
        int sign=geometry->periodic[d]?0:v[d]==0?-1:(v[d]==geometry->n[d]-2?1:0);
        h(f)=sign*volume/geometry->dx[d];
      }
      Kokkos::deep_copy(boundary_factors,h);
    }
    auto factors=boundary_factors,fluxes=rhs.transfer->Fface;
    for(int which=0;which<2;++which) {
      double sum=0;
      Kokkos::parallel_reduce("radiation_boundary_budget",int(fluxes.extent(0)),KOKKOS_LAMBDA(int f,double &total) {
        double flux=factors(f)*fluxes(f);total+=which?Kokkos::abs(flux):flux;
      },sum);
      budgets[2+which]=sum;
    }
    if (boundary_kind == 3)
      for (int side = 0; side < 2; ++side)
        Kokkos::parallel_reduce("solar_rt_boundary_budget", int(fluxes.extent(0)),
          KOKKOS_LAMBDA(int f, double &out) {
            const double area = factors(f);
            if (side ? area > 0 : area < 0)
              out += area * fluxes(f);
          }, budgets[4 + side]);
    MPI_Allreduce(MPI_IN_PLACE,budgets,boundary_kind == 3 ? 6 : 4,MPI_DOUBLE,MPI_SUM,geometry->comm);
    rhs.volume_source=budgets[0];rhs.absolute_source=budgets[1];
    rhs.boundary_flux=budgets[2];rhs.absolute_boundary_flux=budgets[3];
    rhs.lower_boundary_flux=budgets[4];rhs.upper_boundary_flux=budgets[5];
    budget_seconds+=MPI_Wtime()-phase_started;
    if(mesh.c.audit_radiation_stages()&&stage>=0)write_audit(rhs);
    return rhs;
  }
  void reset_performance() {
    eos_seconds=opacity_seconds=response_seconds=transfer_seconds=budget_seconds=audit_seconds=total_rhs_seconds=0;
    center_sweep_seconds=face_seconds=periodic_closure_seconds=transport_wait_seconds=transport_reduce_seconds=medium_exchange_seconds=0;
    rhs_calls=eos_queries=opacity_queries=0;
    successful_periodic_operator_calls=peak_successful_periodic_operator_calls=0;
    successful_limiter_updates=peak_successful_limiter_updates=0;
    last_periodic_mean_losses.clear();last_periodic_preconditioner="none";
  }
  Json performance_record() const {
    return {{"rank",mesh.rank},{"rhs_calls",rhs_calls},{"EOS_queries",eos_queries},{"opacity_queries",opacity_queries},
      {"EOS_material_adapter_seconds",eos_seconds},{"opacity_query_seconds",opacity_seconds},
      {"response_bound_preparation_seconds",response_seconds},{"transport_total_seconds",transfer_seconds},
      {"timestep_and_scalar_budget_seconds",budget_seconds},{"audit_IO_seconds",audit_seconds},
      {"RHS_total_seconds",total_rhs_seconds},
      {"periodic_solver",{{"preconditioner",last_periodic_preconditioner},
        {"krylov_restart",geometry->options.periodic_krylov_restart},
        {"relative_tolerance",geometry->options.periodic_relative_tolerance},
        {"max_matvec",geometry->options.periodic_max_matvec},
        {"max_limiter_updates",geometry->options.periodic_max_limiter_updates},
        {"upstream_scheme",mesh.c.radiation_upstream_scheme},
        {"total_successful_limiter_updates",successful_limiter_updates},
        {"peak_successful_limiter_updates_one_direction",peak_successful_limiter_updates},
        {"last_successful_evaluation_mean_losses",last_periodic_mean_losses},
        {"successful_operator_calls",successful_periodic_operator_calls},
        {"peak_successful_calls_one_direction",peak_successful_periodic_operator_calls}}},
      {"coupled_energy_arithmetic","SSPRK2 Butcher energy accumulation from saved first-stage combined RHS; no global energy correction"},
      {"counter_semantics","per-rank successful EOS/material and opacity phases; RHS_calls/total include attempted evaluations and output refreshes; profile resets after20warmupsteps. Periodic operator counts here cover successful solves; failed solve traces retain their own counts."},
      {"transport_inclusive_breakdown",{{"center_sweep_seconds",center_sweep_seconds},
        {"shared_face_seconds",face_seconds},{"periodic_closure_seconds",periodic_closure_seconds},
        {"MPI_wait_seconds",transport_wait_seconds},{"MPI_reduction_seconds",transport_reduce_seconds},
        {"medium_exchange_seconds",medium_exchange_seconds}}},
      {"timing_semantics","rank-local wall seconds; transport diagnostics are inclusive and overlap; do not sum inclusive breakdown. RHS total includes its own raw audit, but fluid audit and attempt publication are outside RHS."}};
  }
  Json static_replay_transport() const {
    const auto &o = geometry->options;
    return {{"formal_scheme",mesh.c.radiation_formal_scheme},
            {"upstream_scheme",mesh.c.radiation_upstream_scheme},
            {"packs_per_rank",o.packs_per_rank},{"angle_batch_size",o.angle_batch_size},
            {"output_intensity",o.output_intensity},{"shared_face_heating",o.shared_face_heating},{"heating_depth_rule",geometry->periodic[D-1] ? "local_cell" : "top_column"},
            {"periodic_relative_tolerance",o.periodic_relative_tolerance},
            {"periodic_max_matvec",o.periodic_max_matvec},
            {"periodic_krylov_restart",o.periodic_krylov_restart},
            {"periodic_max_limiter_updates",o.periodic_max_limiter_updates}};
  }
  void transport_failure(const std::string &error,const RadiationRhs &rhs,const Json &periodic=Json(nullptr)) {
    auto addresses=rt_addresses;auto T=medium->temperature,chi=medium->chi;
    auto incoming=boundary->incoming;int nang=angles.size(),first=INT_MAX;
    Kokkos::parallel_reduce("RT_failure_first_invalid_medium",int(nodes.extent(0)),
      KOKKOS_LAMBDA(int i,int &value) {
        int p=addresses(i,0),b=addresses(i,1),n=addresses(i,2);
        double t=T(p,b,n),c=chi(p,b,n);
        bool bad=!Kokkos::isfinite(t)||t<=0||!Kokkos::isfinite(c)||c<0;
        for(int q=0;q<nang;++q)bad=bad||!Kokkos::isfinite(incoming(q,p,b,n))||incoming(q,p,b,n)<0;
        if(bad&&i<value)value=i;
      },Kokkos::Min<int>(first));
    int rank=first==INT_MAX?INT_MAX:mesh.rank;
    MPI_Allreduce(MPI_IN_PLACE,&rank,1,MPI_INT,MPI_MIN,geometry->comm);
    bool located=rank!=INT_MAX;if(!located)rank=0;
    std::string text;
    if(mesh.rank==rank) {
      Json record={{"phase","RT_transport"},{"rank",rank},{"state_version",rhs.state_version},
        {"attempt",rhs.attempt},{"stage",rhs.stage},{"error",error},{"invalid_medium_located",located},
        {"periodic_closure",periodic}};
      if(located) {
        auto a=geometry->address.at(first);
        auto r=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),Kokkos::subview(material,first))();
        auto cv=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),Kokkos::subview(chi,a[0],a[1],a[2]));
        auto number=[](double v){return std::isfinite(v)?Json(v):Json(nullptr);};
        record["global_node"]=geometry->ids.at(first);record["rho_cgs"]=number(r.rho_cgs);
        record["internal_energy_cgs"]=number(r.internal_energy_cgs);record["T_K"]=number(r.T);
        record["chi_cm_inverse"]=number(cv());
      }
      text=record.dump();
    }
    int size=text.size();MPI_Bcast(&size,1,MPI_INT,rank,geometry->comm);text.resize(size);
    MPI_Bcast(text.data(),size,MPI_CHAR,rank,geometry->comm);
    std::string write_error;
    if(mesh.rank==0)try {
      write_json(fs::path(run_directory)/("radiation_transport_failure_step_"+std::to_string(rhs.state_version)+
        "_attempt_"+std::to_string(rhs.attempt)+"_stage_"+std::to_string(rhs.stage)+".json"),Json::parse(text));
    }catch(const std::exception &e){write_error=e.what();}
    rt::distributed::coordinated(geometry->comm,write_error);
    write_failed_medium(rhs);
  }
  void write_failed_medium(const RadiationRhs &rhs) {
    fs::path directory=fs::path(run_directory)/("radiation_failed_medium_step_"+std::to_string(rhs.state_version)+
      "_attempt_"+std::to_string(rhs.attempt)+"_stage_"+std::to_string(rhs.stage));
    std::string error;
    if(mesh.rank==0)try {fs::create_directories(directory);}catch(const std::exception&e){error=e.what();}
    rt::distributed::coordinated(geometry->comm,error);
    Json shard;
    try {
      Json meta={{"format","map.radiation.failed_medium.v1"},{"state_version",rhs.state_version},
        {"attempt",rhs.attempt},{"stage",rhs.stage},{"rank",mesh.rank},{"config",config_record(mesh)},
        {"build",build_record()},{"shape",geometry->shape},{"augmented_shape",geometry->n},
        {"block_shape",geometry->block_shape},{"lower_cm",geometry->lower},{"upper_cm",geometry->upper},
        {"periodic_axes",geometry->periodic},{"static_replay_transport",static_replay_transport()}};
      std::string filename="rank_"+std::to_string(mesh.rank)+".h5";
      hid_t file=H5Fcreate((directory/filename).c_str(),H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT);
      if(file<0)throw std::runtime_error("cannot preserve failed radiation medium");
      auto text=meta.dump();dataset(file,"metadata",{text.size()},H5T_STD_U8LE,H5T_NATIVE_UCHAR,text.data());
      size_t count=geometry->ids.size();
      dataset(file,"global_node_ids",{count},H5T_STD_I64LE,H5T_NATIVE_LLONG,geometry->ids.data());
      auto hm=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),material);
      std::vector<double> rho(count),internal(count);
      for(size_t i=0;i<count;++i){rho[i]=hm(i).rho_cgs;internal[i]=hm(i).internal_energy_cgs;}
      dataset(file,"rho",{count},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,rho.data());
      dataset(file,"internal_energy_cgs",{count},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,internal.data());
      for(auto item:std::vector<std::pair<const char*,rt::distributed::Field>>{{"T",medium->temperature},{"chi",medium->chi}}) {
        auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),item.second);std::vector<double> values(count);
        for(size_t i=0;i<count;++i){auto a=geometry->address[i];values[i]=h(a[0],a[1],a[2]);}
        dataset(file,item.first,{count},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,values.data());
      }
      check(H5Fclose(file));shard={{"rank",mesh.rank},{"file",filename},{"sha256",digest(directory/filename)}};
    }catch(const std::exception&e){error=e.what();}
    rt::distributed::coordinated(geometry->comm,error);auto shards=gather(shard,mesh.size);error.clear();
    if(mesh.rank==0)try {
      write_json(directory/"manifest.json",{{"format","map.radiation.failed_medium.v1"},{"status","failure_evidence_only"},
        {"state_version",rhs.state_version},{"attempt",rhs.attempt},{"stage",rhs.stage},{"shards",shards}});
    }catch(const std::exception&e){error=e.what();}
    rt::distributed::coordinated(geometry->comm,error);
  }
  void material_failures(int invalid,const std::string &phase,const RadiationRhs &rhs) {
    int any=invalid;MPI_Allreduce(MPI_IN_PLACE,&any,1,MPI_INT,MPI_SUM,geometry->comm);
    if(!any)return;
    int failure_rank=invalid?mesh.rank:INT_MAX;
    MPI_Allreduce(MPI_IN_PLACE,&failure_rank,1,MPI_INT,MPI_MIN,geometry->comm);
    std::string text;
    if(mesh.rank==failure_rank) {
      int first=INT_MAX;auto material=this->material;
      Kokkos::parallel_reduce("radiation_first_failure_record",int(material.extent(0)),KOKKOS_LAMBDA(int i,int &value) {
        if(material(i).status!=rt::MaterialStatus::ok&&i<value)value=i;
      },Kokkos::Min<int>(first));
      auto selected=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),Kokkos::subview(material,first));
      auto r=selected();
      auto number=[](double value){return std::isfinite(value)?Json(value):Json(nullptr);};
      const char *material_names[]={"ok","illegal_state","EOS_failure","missing_ideal_mu","opacity_failure"};
      const char *eos_names[]={"ok","invalid","out_of_range","nonfinite","nonconverged","unavailable"};
      const char *opacity_names[]={"ok","invalid","nonfinite","out_of_domain","invalid_cell","unavailable"};
      Json record={{"phase",phase},{"rank",failure_rank},{"global_node",geometry->ids.at(first)},
        {"state_version",rhs.state_version},{"attempt",rhs.attempt},{"stage",rhs.stage},
        {"rho_cgs",number(r.rho_cgs)},{"internal_energy_cgs",number(r.internal_energy_cgs)},
        {"T_K",r.T>0?number(r.T):Json(nullptr)},{"invalid_nodes_global",any},
        {"global_node_coordinates",geometry->coord(geometry->ids.at(first))},
        {"material_status",int(r.status)},
        {"EOS_status",int(r.eos_status)},{"opacity_status",int(r.opacity.status)},
        {"material_status_name",material_names[int(r.status)]},{"EOS_status_name",eos_names[int(r.eos_status)]},
        {"opacity_status_name",phase=="opacity"?opacity_names[int(r.opacity.status)]:"not_evaluated"}};
      text=record.dump();
    }
    int size=text.size();MPI_Bcast(&size,1,MPI_INT,failure_rank,geometry->comm);text.resize(size);
    MPI_Bcast(text.data(),size,MPI_CHAR,failure_rank,geometry->comm);
    std::string write_error;
    if(mesh.rank==0)try {
      write_json(fs::path(run_directory)/("radiation_material_failure_step_"+std::to_string(rhs.state_version)+
        "_attempt_"+std::to_string(rhs.attempt)+"_stage_"+std::to_string(rhs.stage)+".json"),Json::parse(text));
    }catch(const std::exception &e){write_error=e.what();}
    rt::distributed::coordinated(geometry->comm,write_error);
    throw std::runtime_error("radiation_material_failure "+text);
  }
  bool output_failure(const std::string &phase,long long version,int attempt,int stage) const {
    const char *rank=std::getenv("MAP_RADIATION_FAIL_OUTPUT_RANK");
    if(!rank||mesh.rank!=std::atoi(rank))return false;
    const char *selected=std::getenv("MAP_RADIATION_FAIL_OUTPUT_PHASE");
    long long step=std::getenv("MAP_RADIATION_FAIL_OUTPUT_STEP")?std::atoll(std::getenv("MAP_RADIATION_FAIL_OUTPUT_STEP")):0;
    int selected_stage=std::getenv("MAP_RADIATION_FAIL_OUTPUT_STAGE")?std::atoi(std::getenv("MAP_RADIATION_FAIL_OUTPUT_STAGE")):0;
    int selected_attempt=std::getenv("MAP_RADIATION_FAIL_OUTPUT_ATTEMPT")?std::atoi(std::getenv("MAP_RADIATION_FAIL_OUTPUT_ATTEMPT")):0;
    return phase==(selected?selected:"manifest")&&version==step&&stage==selected_stage&&
      (selected_attempt<0||attempt==selected_attempt);
  }
  void write_audit(const RadiationRhs &rhs,bool accepted_state=false) {
    WallAccumulator io_wall(audit_seconds);
    namespace dist=rt::distributed;
    std::string tag="step_"+std::to_string(rhs.state_version)+"_attempt_"+std::to_string(rhs.attempt);
    fs::path directory=accepted_state?fs::path(run_directory)/"radiation_accepted"/("state_"+std::to_string(rhs.state_version)):
      fs::path(run_directory)/"radiation_audit"/tag/("stage_"+std::to_string(rhs.stage));
    std::string error;
    if(mesh.rank==0)try {
      if(fs::exists(directory))throw std::runtime_error("radiation RHS audit already exists");
      fs::create_directories(directory);
    } catch(const std::exception &e){error=e.what();}
    dist::coordinated(geometry->comm,error);MPI_Barrier(geometry->comm);
    Json shard;
    try {
      Json metadata={{"format","map.radiation.rhs.audit.v1"},{"state_version",rhs.state_version},
        {"attempt",rhs.attempt},{"stage",rhs.stage},{"accepted_state",accepted_state},{"build",build_record()},
        {"config",config_record(mesh)},{"shape",geometry->shape},{"augmented_shape",geometry->n},
        {"block_shape",geometry->block_shape},{"lower_cm",geometry->lower},{"upper_cm",geometry->upper},
        {"periodic_axes",geometry->periodic},{"rank",mesh.rank},
        {"periodic_preconditioner",rhs.transfer->periodic_preconditioner},
        {"periodic_krylov_restart",geometry->options.periodic_krylov_restart},
        {"periodic_mean_losses",rhs.transfer->periodic_mean_losses},
        {"periodic_matvecs",rhs.transfer->matvecs},{"periodic_residual_I",rhs.transfer->residual_I},
        {"periodic_residual_rhs",rhs.transfer->residual_rhs},
        {"periodic_residual_history",rhs.transfer->residual_history},
        {"output_intensity",mesh.c.audit_radiation_intensity()},
        {"heating_depth_rule",geometry->periodic[D-1] ? "local_cell" : "top_column"},
        {"formal_scheme",mesh.c.radiation_formal_scheme},
        {"upstream_scheme",mesh.c.radiation_upstream_scheme},
        {"timestep_policy",mesh.c.radiation_formal_scheme=="linear"&&mesh.c.radiation_upstream_scheme=="linear"?
          "linear_response_and_thermal_fraction":"fixed_cap_and_thermal_fraction"},
        {"output_mode",mesh.c.audit_radiation_intensity()?"full_intensity":"moments_faces"},
        {"material_boundary","convex rho and recovered internal-energy density from same-stage fluid ghosts"}};
      if (!rhs.hybrid && mesh.c.radiation_boundary == "solar_diffusion_vacuum")
        metadata["lower_transport_source"] = "T and B at lower face from linear extrapolation of interior B; chi from face material";
      if (rhs.hybrid) {
        metadata["hybrid"] = rhs.hybrid_budget();
        metadata["hybrid"]["sc_coverage"] = "layer coordinates above cut; deep SC moments have zero placeholders";
        metadata["hybrid"]["cut_boundary_columns"] =
            {"B_face","chi_abs_face","dB_dx","dB_dy","dB_dz"};
        metadata["timestep_policy"] = mesh.c.radiation_hybrid_sc_timestep == "fixed_cap"
            ? "explicit_SC_cap_nonlinear_diffusion_response_and_thermal_fraction"
            : "hybrid_branches_stage_response_and_thermal_fraction";
      }
      if(mesh.c.radiation_upstream_scheme=="limited_quadratic") {
        metadata["upstream_interpolation_columns"]={"applied","missing","extrema","bounds"};
        metadata["center_upstream_interpolation"]=rt::interpolation_record(rhs.transfer->center_interpolation);
        metadata["face_upstream_interpolation"]=rt::interpolation_record(rhs.transfer->face_interpolation);
        metadata["periodic_limiter_history_columns"]={"outer","direct_over_I","residual_over_I","residual_over_rhs"};
        metadata["periodic_limiter_history"]=rhs.transfer->limiter_history;
      }
      if(output_failure("shard",rhs.state_version,rhs.attempt,rhs.stage))throw std::runtime_error("injected radiation shard write failure");
      std::string filename="rank_"+std::to_string(mesh.rank)+".h5";
      hid_t file=H5Fcreate((directory/filename).c_str(),H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT);
      if(file<0)throw std::runtime_error("cannot create radiation RHS audit shard");
      auto text=metadata.dump();dataset(file,"metadata",{text.size()},H5T_STD_U8LE,H5T_NATIVE_UCHAR,text.data());
      size_t count=geometry->ids.size(),nf=rhs.transfer->face_ids.size();
      dataset(file,"global_node_ids",{count},H5T_STD_I64LE,H5T_NATIVE_LLONG,geometry->ids.data());
      auto hm=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),material);
      std::vector<double> rho(count),internal(count),valid(count),coords(count*3);
      for(size_t i=0;i<count;++i) {
        rho[i]=hm(i).rho_cgs;internal[i]=hm(i).internal_energy_cgs;auto v=geometry->coord(geometry->ids[i]);
        valid[i]=dist::material_center(*geometry,v);
        for(int d=0;d<3;++d)coords[3*i+d]=geometry->coordinate(d,v[d]);
      }
      dataset(file,"rho",{count},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,rho.data());
      dataset(file,"internal_energy_cgs",{count},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,internal.data());
      dataset(file,"material_center_valid",{count},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,valid.data());
      dataset(file,"coordinates_cm",{count,3},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,coords.data());
      for(auto item:std::vector<std::pair<const char*,dist::Field>>{
         {"T",medium->temperature},{"chi",medium->chi},{"B",medium->source},{"J",rhs.transfer->J},
         {"Qabs",rhs.transfer->Qabs},{"Qface",rhs.transfer->Qface},{"mixing_w",rhs.transfer->mixing_w},
         {"Qrad",rhs.transfer->Qrad},{"Qdiv",rhs.transfer->Qdiv}}) {
        auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),item.second);
        std::vector<double> values(count);
        for(size_t i=0;i<count;++i){auto a=geometry->address[i];values[i]=host(a[0],a[1],a[2]);}
        dataset(file,item.first,{count},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,values.data());
      }
      auto hf=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rhs.transfer->F);
      std::vector<double> F(count*3);
      for(size_t i=0;i<count;++i) {
        auto a=geometry->address[i];for(int d=0;d<3;++d)F[3*i+d]=hf(a[0],a[1],a[2],d);
      }
      if(mesh.c.audit_radiation_intensity()) {
        auto hi=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),rhs.transfer->intensity);
        std::vector<double> I(angles.size()*count);
        for(size_t i=0;i<count;++i) {
          auto a=geometry->address[i];for(int q=0;q<angles.size();++q)I[q*count+i]=hi(q,a[0],a[1],a[2]);
        }
        dataset(file,"I",{hsize_t(angles.size()),count},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,I.data());
      }
      dataset(file,"F",{count,3},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,F.data());
      auto &result=*rhs.transfer;
      dataset(file,"face_id",{nf},H5T_STD_I64LE,H5T_NATIVE_LLONG,result.face_ids.data());
      dataset(file,"face_anchor_global_id",{nf},H5T_STD_I64LE,H5T_NATIVE_LLONG,result.face_anchors.data());
      std::vector<int> owners(nf,mesh.rank);
      dataset(file,"face_normal",{nf},H5T_STD_I32LE,H5T_NATIVE_INT,result.face_normals.data());
      dataset(file,"face_owner_rank",{nf},H5T_STD_I32LE,H5T_NATIVE_INT,owners.data());
      dataset(file,"face_position_cm",{nf,3},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,result.face_positions.data());
      auto faceflux=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),result.Fface);

      dataset(file,"Fface",{nf},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,faceflux.data());
      if (rhs.hybrid) {
        const auto &h = *rhs.hybrid;
        for (auto item : std::vector<std::pair<const char *,Kokkos::View<double *>>>{
               {"Fface_native_SC",h.native_sc},{"Fface_native_diffusion",h.native_diffusion},
               {"Fface_weight_SC",h.face_weight},{"Q_SC_defect",h.correction}}) {
          auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),item.second);
          dataset(file,item.first,{host.size()},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,host.data());
        }
        auto cut = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),h.cut_boundary);
        dataset(file,"hybrid_cut_anchor_global_id",{h.cut_boundary_anchors.size()},
            H5T_STD_I64LE,H5T_NATIVE_LLONG,h.cut_boundary_anchors.data());
        dataset(file,"hybrid_cut_B_chi_gradB_cgs",{cut.extent(0),5},
            H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,cut.data());
      }
      if(mesh.c.audit_radiation_intensity()) {
        auto faceI=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),result.Iface);
        dataset(file,"Iface",{hsize_t(angles.size()),nf},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,faceI.data());
      }
      auto hn=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),angles.direction);
      auto hw=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),angles.weight);
      dataset(file,"angles",{hsize_t(angles.size()),3},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,hn.data());
      dataset(file,"weights",{hsize_t(angles.size())},H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,hw.data());
      check(H5Fclose(file));
      shard={{"rank",mesh.rank},{"file",filename},{"sha256",digest(directory/filename)}};
    }catch(const std::exception &e){error=e.what();}
    dist::coordinated(geometry->comm,error);
    auto shards=gather(shard,mesh.size);
    error.clear();
    if(mesh.rank==0)try {
      if(output_failure(accepted_state?"accepted_manifest":"manifest",rhs.state_version,rhs.attempt,rhs.stage))
        throw std::runtime_error("injected radiation manifest publication failure");
      write_json(directory/"manifest.json",{{"format","map.radiation.rhs.audit.v1"},
       {"status","success"},{"output_mode",mesh.c.audit_radiation_intensity()?"full_intensity":"moments_faces"},
       {"state_version",rhs.state_version},{"attempt",rhs.attempt},{"stage",rhs.stage},{"shards",shards}});
    }catch(const std::exception &e){error=e.what();}
    dist::coordinated(geometry->comm,error);
    MPI_Barrier(geometry->comm);
  }
  void write_fluid_audit(int stage,long long version,int attempt,bool thermal_only,bool safety_retry) {
    if(!mesh.c.audit_radiation_stages())return;
    WallAccumulator io_wall(audit_seconds);
    fs::path directory=fs::path(run_directory)/"radiation_audit"/
      ("step_"+std::to_string(version)+"_attempt_"+std::to_string(attempt))/("stage_"+std::to_string(stage));
    std::string error;Json shard;
    try {
      std::string filename="fluid-rank_"+std::to_string(mesh.rank)+".h5";
      hid_t file=H5Fcreate((directory/filename).c_str(),H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT);
      if(file<0)throw std::runtime_error("cannot create fluid RHS audit shard");
      std::vector<int> ids;
      for(const auto &p:mesh.packs)for(const auto &b:p.blocks)ids.push_back(b.id);
      dataset(file,"block_ids",{ids.size()},H5T_STD_I32LE,H5T_NATIVE_INT,ids.data());
      Json meta={{"format","map.radiation.fluid.rhs.audit.v1"},{"state_version",version},
        {"attempt",attempt},{"stage",stage},{"config",config_record(mesh)},{"build",build_record()},
        {"rank",mesh.rank},{"hydro_rhs_zero",thermal_only},
        {"fluid_reconstruction_mode",thermal_only?"not_applicable_thermal":safety_retry?"first_order_safety_retry":"mc_plm"}};
      auto text=meta.dump();dataset(file,"metadata",{text.size()},H5T_STD_U8LE,H5T_NATIVE_UCHAR,text.data());
      for(int field=0;field<1+(mesh.g.magnetic?D:0);++field) {
        auto values=pack_field(mesh,field,stage);
        int n[3]={mesh.g.n[0],mesh.g.n[1],mesh.g.n[2]};if(field)++n[field-1];
        std::string name=field?std::string("B")+"xyz"[field-1]+"Face":"U";
        dataset(file,name,{ids.size(),hsize_t(field?1:(mesh.g.magnetic?NU:NE)),hsize_t(n[2]),hsize_t(n[1]),hsize_t(n[0])},
          H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,values.data());
      }
      if(!thermal_only)for(int axis=0;axis<D;++axis) {
        std::vector<double> values;
        for(const auto &pack:mesh.packs) {
          auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pack.d.f[axis]);
          values.insert(values.end(),host.data(),host.data()+host.size());
        }
        int n[3]={mesh.g.n[0],mesh.g.n[1],mesh.g.n[2]};++n[axis];
        auto name=std::string("fluid_flux_")+"xyz"[axis];
        dataset(file,name,{ids.size(),hsize_t(mesh.g.magnetic?NU:NE),hsize_t(n[2]),hsize_t(n[1]),hsize_t(n[0])},
          H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,values.data());
      }
      if(!thermal_only&&mesh.g.magnetic)for(int component=0;component<3;++component)if(edge_active(component)) {
        std::vector<double> values;
        for(const auto &pack:mesh.packs) {
          auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pack.d.e[component]);
          values.insert(values.end(),host.data(),host.data()+host.size());
        }
        int n[3]={mesh.g.n[0],mesh.g.n[1],mesh.g.n[2]};
        for(int d=0;d<D;++d)if(d!=component)++n[d];
        auto name=std::string("edge_emf_")+"xyz"[component];
        dataset(file,name,{ids.size(),1,hsize_t(n[2]),hsize_t(n[1]),hsize_t(n[0])},
          H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,values.data());
      }
      check(H5Fclose(file));shard={{"rank",mesh.rank},{"file",filename},{"sha256",digest(directory/filename)}};
    }catch(const std::exception &e){error=e.what();}
    rt::distributed::coordinated(geometry->comm,error);
    auto shards=gather(shard,mesh.size);
    error.clear();
    if(mesh.rank==0)try {
      if(output_failure("fluid_manifest",version,attempt,stage))throw std::runtime_error("injected fluid manifest publication failure");
      write_json(directory/"fluid_manifest.json",{{"format","map.radiation.fluid.rhs.audit.v1"},
       {"status","success"},{"state_version",version},{"attempt",attempt},{"stage",stage},
       {"fluid_reconstruction_mode",thermal_only?"not_applicable_thermal":safety_retry?"first_order_safety_retry":"mc_plm"},
       {"shards",shards}});
    }catch(const std::exception &e){error=e.what();}
    rt::distributed::coordinated(geometry->comm,error);
  }
  void finalize_attempt(long long version,int attempt,bool accepted) {
    if(!mesh.c.audit_radiation_stages())return;
    WallAccumulator io_wall(audit_seconds);
    fs::path directory=fs::path(run_directory)/"radiation_audit"/
      ("step_"+std::to_string(version)+"_attempt_"+std::to_string(attempt));
    std::string error;
    if(mesh.rank==0)try {
      fs::create_directories(directory);
      write_json(directory/"attempt_status.json",{{"state_version",version},{"attempt",attempt},
        {"status",accepted?"accepted":"rejected"}});
    }catch(const std::exception &e){error=e.what();}
    rt::distributed::coordinated(geometry->comm,error);
  }
  void refresh_output(long long version) {
    auto rhs=evaluate(0,version,0,-1);
    if(mesh.c.audit_radiation_events())write_audit(rhs,true);
    if(mesh.radiation_diagnostics.empty())
      for(auto &p:mesh.packs)mesh.radiation_diagnostics.emplace_back(
        "accepted_radiation_diagnostics",p.d.count,10,mesh.g.n[2],mesh.g.n[1],mesh.g.n[0]);
    Kokkos::View<Handle *> outputs("radiation_output_handles",mesh.packs.size());
    auto ho=Kokkos::create_mirror_view(outputs);
    for(size_t p=0;p<mesh.packs.size();++p)ho(p)=Handle(mesh.radiation_diagnostics[p]);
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
  void apply(const RadiationRhs &rhs,int stage,double dt,bool thermal_only,
             CoupledEnergyWorkspace &energy_workspace) {
    std::string workspace_error;
    try {
      if(rhs.stage!=stage||stage<0||stage>1)
        throw std::runtime_error("coupled energy stage identity mismatch");
      if(stage==0)energy_workspace.begin(rhs.state_version,rhs.attempt,nodes.extent(0));
      else energy_workspace.require(rhs.state_version,rhs.attempt,nodes.extent(0));
    } catch(const std::exception &error) {workspace_error=error.what();}
    rt::distributed::coordinated(geometry->comm,workspace_error);
    if(thermal_only)
      for(auto &p:mesh.packs) {
        Kokkos::deep_copy(p.d.u[stage+1],p.d.u[0]);
        if(mesh.g.magnetic)for(int d=0;d<D;++d)Kokkos::deep_copy(p.d.b[stage+1][d],p.d.b[0][d]);
      }
    auto nodes=this->nodes;
    auto packs=mesh.device;
    auto addresses=rt_addresses;
    auto Q=rhs.transfer->Qrad;
    auto g=mesh.g;
    auto first_rhs=energy_workspace.first_rhs;
    double heating_unit=mesh.g.eos.units().volumetric_heating();
    Kokkos::parallel_for("SSPRK2_radiation_total_energy",int(nodes.extent(0)),KOKKOS_LAMBDA(int i) {
      auto n=nodes(i);if(!n.center)return;
      auto p=packs(n.pack);
      double source=Q(addresses(i,0),addresses(i,1),addresses(i,2))/heating_unit;
      // Both radiation modes retain RHS0. Thermal-only has no fluid flux;
      // its other conservative and face fields remain copied from U0 above.
      double fluid_rhs=0;
      if(!thermal_only)for(int d=0;d<D;++d) {
        int y[3]={n.x[0],n.x[1],n.x[2]};++y[d];
        fluid_rhs-=(raw(p.f[d],n.slot,EN,y)-raw(p.f[d],n.slot,EN,n.x))/g.dx[d];
      }
      if (!thermal_only && g.gravity != 0)
        fluid_rhs += solar_gravity_work_density(g, p, n.slot, n.x);
      double combined_rhs=fluid_rhs+source;
      double initial=at(p.u[0],n.slot,EN,n.x);
      if(stage==0) {
        first_rhs(i)=combined_rhs; // Every physical center overwritten, including retries.
        at(p.u[1],n.slot,EN,n.x)=coupled_energy_predictor(initial,dt,combined_rhs);
      } else at(p.u[2],n.slot,EN,n.x)=coupled_energy_corrector(initial,dt,first_rhs(i),combined_rhs);
    });
    Kokkos::fence();
    if(stage==0)energy_workspace.ready=true;
    else energy_workspace.invalidate();
  }
};
} // namespace map::nd
