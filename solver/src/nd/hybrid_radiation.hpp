#pragma once
#include <numeric>
#include "rt/castelli_gray.hpp"
#include "rt/hybrid_diffusion.hpp"
#include "rt/load_phase4_opacity.hpp"
#include "rt/material.hpp"

namespace map::nd {
namespace hybrid_detail = rt::distributed;

struct HybridEvaluation {
  std::shared_ptr<hybrid_detail::Results> result;
  Kokkos::View<double *> native_sc, native_diffusion, face_weight, correction;
  Kokkos::View<double *[5], Kokkos::LayoutRight> cut_boundary;
  std::vector<hybrid_detail::Id> cut_boundary_anchors;
  double timestep_cgs = INFINITY, diffusion_timestep_cgs = INFINITY;
  double sc_response_timestep_cgs = INFINITY, thermal_fraction_timestep_cgs = INFINITY;
  long long gray_clamped_queries = 0, gray_first_clamped_node = -1;
  double gray_max_clamp_dex = 0;
  double absorption_depth = 0, max_knudsen = 0;
  double max_overlap_flux_error = 0, max_overlap_opacity_error = 0;
  std::array<double, 3> max_overlap_flux_error_axis{};
  double max_overlap_strong_flux_error = 0, max_weak_jump_ratio = 0, max_weak_heating_ratio = 0;
  std::array<double, 3> max_overlap_strong_flux_error_axis{};
  long long weak_overlap_faces = 0;
  double volume_source = 0, absolute_source = 0, correction_source = 0;
  double absolute_correction = 0, lower_flux = 0, upper_flux = 0, absolute_boundary = 0;
};

class HybridRadiation {
  using Id = hybrid_detail::Id;
  static constexpr int z = D - 1;
  const hybrid_detail::Geometry &full;
  const rt::Angles &angles;
  const int cut, end, columns;
  const double min_tau, max_kn, match_tolerance, bottom_flux, cell_volume, safety;
  const bool constant, thermal_top, prescribed_wall, adaptive_sc;
  const double sc_kappa, transport_kappa, top_T;
  rt::CastelliGray gray;
  rt::Phase4AbsorptionOpacity absorption;
  rt::Phase4TransportOpacity transport;
  std::unique_ptr<hybrid_detail::Geometry> slab;
  std::unique_ptr<hybrid_detail::PlanCache> cache;
  std::unique_ptr<hybrid_detail::Medium> medium;
  std::unique_ptr<hybrid_detail::Boundary> boundary;
  std::unique_ptr<hybrid_detail::HybridHalo> material_halo, divergence_halo;
  Kokkos::View<hybrid_detail::HybridSlabNode *> slab_nodes;
  Kokkos::View<hybrid_detail::HybridFaceRecord *> faces;
  Kokkos::View<int *[3]> full_address, plus_face, minus_cell, cell_coord;
  Kokkos::View<int *[2]> slab_cut_faces;
  Kokkos::View<int *> cell_column;
  std::vector<Id> anchors, cut_boundary_anchors;
  std::vector<int> normals;
  std::vector<double> positions;

public:
  HybridRadiation(const hybrid_detail::Geometry &geometry, const rt::Angles &quadrature,
                  const Config &c, double volume, const GeneralEos &gas = {})
      : full(geometry), angles(quadrature), cut(c.radiation_hybrid_cut_cells),
        end(cut + c.radiation_hybrid_overlap_cells),
        columns(D == 1 ? 1 : full.shape[0] * (D == 3 ? full.shape[1] : 1)),
        min_tau(c.radiation_hybrid_min_tau), max_kn(c.radiation_hybrid_max_kn),
        match_tolerance(c.radiation_hybrid_match_tolerance),
        bottom_flux(c.radiation_diffusion_bottom_flux), cell_volume(volume),
        safety(c.radiation_safety), constant(c.radiation_absorption_table.empty()),
        thermal_top(c.radiation_boundary == "material" || c.radiation_boundary == "fixed_blackbody"),
        prescribed_wall(c.radiation_diffusion_bottom_boundary == "prescribed_flux"),
        adaptive_sc(c.radiation_hybrid_sc_timestep != "fixed_cap"),
        sc_kappa(c.opacity_kappa), transport_kappa(c.radiation_diffusion_kappa),
        top_T(c.radiation_boundary == "fixed_blackbody" ? c.radiation_boundary_temperature : 0.) {
    namespace dist = hybrid_detail;
    const auto &g = full;
    if (g.periodic[z] || std::any_of(g.periodic.begin(), g.periodic.begin() + z,
                                      [](bool periodic) { return !periodic; }))
      throw std::runtime_error("hybrid radiation requires periodic horizontal and bounded vertical axes");
    if (c.radiation_hybrid_gray_model == "castelli_rosseland_2kms") {
      gray = rt::load_castelli_gray(c.radiation_absorption_table,c.radiation_absorption_table_sha256,gas);
      if(hash_file(c.radiation_transport_table)!=c.radiation_transport_table_sha256)
        throw std::runtime_error("Castelli diffusion table identity mismatch");
    } else if (!constant) {
      absorption = rt::load_phase4_absorption(c.radiation_absorption_table,
                                   c.radiation_absorption_table_sha256, c.eos_table_sha256);
      transport = rt::load_phase4_transport(c.radiation_transport_table,
                                   c.radiation_transport_table_sha256, c.eos_table_sha256);
    }
    std::vector<int> shape(g.shape.begin(), g.shape.begin() + D);
    std::vector<int> block(g.block_shape.begin(), g.block_shape.begin() + D);
    std::vector<double> lo(g.lower.begin(), g.lower.begin() + D);
    std::vector<double> hi(g.upper.begin(), g.upper.begin() + D);
    std::vector<bool> periodic(g.periodic.begin(), g.periodic.begin() + D);
    block[z] = std::gcd(block[z], cut);
    shape[z] -= cut;
    lo[z] += cut * g.dx[z];
    slab = std::make_unique<dist::Geometry>(shape, block, lo, hi, periodic, g.options,
                                           g.comm, dist::slab_parent_owners(g, cut, block[z]));
    cache = std::make_unique<dist::PlanCache>(*slab);
    medium = std::make_unique<dist::Medium>(*slab);
    boundary = std::make_unique<dist::Boundary>(*slab, angles.size());

    std::map<std::pair<int, Id>, int> sc_faces;
    int next_sc_face = 0;
    std::vector<std::array<int, 2>> local_cut_faces;
    for (int d = 0; d < D; ++d)
      for (Id id : slab->ids)
        if (dist::face_anchor(*slab, id, d)) {
          auto v = slab->coord(id);
          v[z] += cut;
          if (d == z && v[z] == cut)
            local_cut_faces.push_back({dist::horizontal_column(g, v), next_sc_face});
          else
            sc_faces.emplace(std::make_pair(d, g.index(v)), next_sc_face);
          ++next_sc_face;
        }
    slab_cut_faces = decltype(slab_cut_faces)("hybrid_cut_face_addresses", local_cut_faces.size());
    auto cut_host = Kokkos::create_mirror_view(slab_cut_faces);
    for (size_t i = 0; i < local_cut_faces.size(); ++i)
      for (int d = 0; d < 2; ++d)
        cut_host(i,d) = local_cut_faces[i][d];
    Kokkos::deep_copy(slab_cut_faces, cut_host);
    std::set<Id> material_need, minus_need;
    std::vector<std::array<Id, 3>> slab_plus(slab->ids.size()), slab_minus(slab->ids.size());
    for (size_t i = 0; i < slab->ids.size(); ++i) {
      auto v = slab->coord(slab->ids[i]);
      if (v[z] != 0)
        continue;
      v[z] = cut + 1;
      for (int d = 0; d < D; ++d) {
        slab_plus[i][d] = g.index(dist::adjacent(g, v, d, 1));
        slab_minus[i][d] = g.index(dist::adjacent(g, v, d, -1));
        material_need.insert(slab_plus[i][d]);
        material_need.insert(slab_minus[i][d]);
      }
    }
    std::vector<dist::HybridFaceRecord> host_faces;
    std::vector<Id> left_ids, right_ids;
    full_address = decltype(full_address)("hybrid_full_address", g.ids.size());
    plus_face = decltype(plus_face)("hybrid_plus_face", g.ids.size());
    minus_cell = decltype(minus_cell)("hybrid_minus_cell", g.ids.size());
    cell_coord = decltype(cell_coord)("hybrid_coordinates", g.ids.size());
    cell_column = decltype(cell_column)("hybrid_column", g.ids.size());
    auto h_address = Kokkos::create_mirror_view(full_address);
    auto h_plus = Kokkos::create_mirror_view(plus_face);
    auto h_minus = Kokkos::create_mirror_view(minus_cell);
    auto h_coord = Kokkos::create_mirror_view(cell_coord);
    auto h_column = Kokkos::create_mirror_view(cell_column);
    for (size_t i = 0; i < g.ids.size(); ++i) {
      auto v = g.coord(g.ids[i]);
      h_column(i) = dist::horizontal_column(g, v);
      for (int d = 0; d < 3; ++d) {
        h_address(i,d) = g.address[i][d];
        h_coord(i,d) = v[d];
        h_plus(i,d) = h_minus(i,d) = -1;
      }
      for (int d = 0; d < D; ++d) {
        if (dist::material_center(g, v))
          minus_need.insert(g.index(dist::adjacent(g, v, d, -1)));
        if (!dist::face_anchor(g, g.ids[i], d))
          continue;
        const double height = v[z] - (d == z ? 0. : .5);
        dist::HybridFaceRecord f;
        f.axis = d;
        f.weight = dist::overlap_weight(height, cut, end);
        f.cut_column = d == z && v[z] == cut ? h_column(i) : -1;
        const bool lower = d == z && v[z] == 0;
        const bool upper = d == z && v[z] == g.n[z]-2;
        if (lower || upper)
          f.outward_area = (upper ? 1 : -1) * cell_volume / g.dx[z];
        auto it = sc_faces.find({d, g.ids[i]});
        if (it != sc_faces.end())
          f.sc = it->second;
        if (f.weight > 0 && f.sc < 0)
          throw std::runtime_error("hybrid shared face lost a slab owner");
        const bool gradient_wall = lower && !prescribed_wall;
        const Id left = gradient_wall ? g.index(dist::adjacent(g, v, d, 1)) : g.ids[i];
        const Id right = g.index(dist::adjacent(g, v, d, gradient_wall ? 2 : 1));
        f.material_neighbors = !lower && !upper && dist::material_center(g, v) &&
            dist::material_center(g, dist::adjacent(g, v, d, 1));
        if (f.weight < 1 && (!lower || gradient_wall)) {
          material_need.insert(left);
          material_need.insert(right);
        }
        h_plus(i,d) = int(host_faces.size());
        host_faces.push_back(f);
        left_ids.push_back(left);
        right_ids.push_back(right);
        anchors.push_back(g.ids[i]);
        normals.push_back(d);
        for (int axis = 0; axis < 3; ++axis)
          positions.push_back(axis == d && !lower && !upper
                    ? g.coordinate(axis, v[axis]) + .5 * g.dx[axis]
                    : axis == d && upper ? g.upper[axis] : g.coordinate(axis, v[axis]));
      }
    }
    material_halo = std::make_unique<dist::HybridHalo>(g, material_need);
    divergence_halo = std::make_unique<dist::HybridHalo>(g, minus_need);
    for (size_t i = 0; i < host_faces.size(); ++i) {
      auto &f = host_faces[i];
      f.left = material_halo->at(left_ids[i]);
      if (f.weight < 1 && !(f.outward_area < 0 && prescribed_wall))
        f.right = material_halo->at(right_ids[i]);
    }
    for (size_t i = 0; i < g.ids.size(); ++i) {
      auto v = g.coord(g.ids[i]);
      if (dist::material_center(g, v))
        for (int d = 0; d < D; ++d)
          h_minus(i,d) = divergence_halo->at(g.index(dist::adjacent(g, v, d, -1)));
    }
    Kokkos::deep_copy(full_address, h_address);
    Kokkos::deep_copy(plus_face, h_plus);
    Kokkos::deep_copy(minus_cell, h_minus);
    Kokkos::deep_copy(cell_coord, h_coord);
    Kokkos::deep_copy(cell_column, h_column);
    faces = decltype(faces)("hybrid_unique_faces", host_faces.size());
    auto h_faces = Kokkos::create_mirror_view(faces);
    for (size_t i = 0; i < host_faces.size(); ++i)
      h_faces(i) = host_faces[i];
    Kokkos::deep_copy(faces, h_faces);

    slab_nodes = decltype(slab_nodes)("hybrid_slab_to_full", slab->ids.size());
    auto h_nodes = Kokkos::create_mirror_view(slab_nodes);
    for (size_t i = 0; i < slab->ids.size(); ++i) {
      auto v = slab->coord(slab->ids[i]);
      auto &node = h_nodes(i);
      node.boundary = v[z] == 0 ? -1 : v[z] == slab->n[z]-1 ? 1 : 0;
      if (node.boundary < 0) {
        auto lower_face = v;
        lower_face[z] = cut;
        node.cut_audit = cut_boundary_anchors.size();
        cut_boundary_anchors.push_back(g.index(lower_face));
      }
      v[z] += cut + (node.boundary < 0 ? 1 : 0);
      node.full = g.local_index.at(g.index(v));
      node.column = dist::horizontal_column(g, v);
      for (int d = 0; d < 3; ++d)
        node.a[d] = slab->address[i][d];
      if (node.boundary < 0)
        for (int d = 0; d < D; ++d) {
          node.plus[d] = material_halo->at(slab_plus[i][d]);
          node.minus[d] = material_halo->at(slab_minus[i][d]);
        }
    }
    Kokkos::deep_copy(slab_nodes, h_nodes);
  }

  HybridEvaluation evaluate(Kokkos::View<rt::MaterialResult *> eos,
                            hybrid_detail::Medium &full_medium,
                            bool inject_opacity, bool inject_transfer,
                            hybrid_detail::HybridMatchInjection injection = {});
};

inline HybridEvaluation HybridRadiation::evaluate(
    Kokkos::View<rt::MaterialResult *> eos, hybrid_detail::Medium &full_medium,
    bool inject_opacity, bool inject_transfer, hybrid_detail::HybridMatchInjection injection) {
  namespace dist = hybrid_detail;
  const int vertical = z;
  const int n = full.ids.size(), nz = full.shape[vertical];
  const int cut = this->cut, end = this->end, columns = this->columns;
  const double max_kn = this->max_kn;
  const bool constant = this->constant;
  const double sc_kappa = this->sc_kappa, transport_kappa = this->transport_kappa;
  const auto gray_query = gray;
  const bool use_gray = gray.logT.extent(0)>0;
  Kokkos::View<double *> outside("castelli_clamp_dex",use_gray ? n+slab_nodes.extent_int(0) : 0);
  const auto abs_query = absorption;
  const auto transport_query = transport;
  const auto coordinate = cell_coord;
  const auto address = full_address;
  const auto full_chi = full_medium.chi, full_B = full_medium.source;
  Kokkos::Array<double, 3> dx{full.dx[0], full.dx[1], full.dx[2]};
  Kokkos::View<dist::HybridCell *> cells("hybrid_cell_state", material_halo->size());
  Kokkos::View<double *> tau("hybrid_column_absorption_depth", columns);
  const auto column = cell_column;
  int bad = 0;
  Kokkos::parallel_reduce("hybrid_separate_source_queries", n,
    KOKKOS_LAMBDA(int i, int &invalid) {
      auto e = eos(i);
      auto &m = cells(i);
      m.T = e.T; m.rho = e.rho_cgs; m.capacity = e.C;
      const int layer = coordinate(i,vertical);
      rt::OpacityResult gray_value;
      if (use_gray && layer>0) gray_value=gray_query.query(e.rho_cgs,e.T,outside(i));
      if (layer > cut) {
        if (constant) {
          m.absorption = sc_kappa * e.rho_cgs;
        } else {
          const auto k = use_gray ? gray_value : abs_query.query(e.rho_cgs, e.T);
          if (k.status == rt::OpacityStatus::ok) {
            m.absorption = k.chi;
            e.logchi_energy_sensitivity = Kokkos::abs(k.dlogk_dlogT) / (e.C * e.T);
          }
        }
        e.opacity.chi = m.absorption;
        eos(i) = e;
        if (!Kokkos::isfinite(e.logchi_energy_sensitivity) || !(m.absorption > 0) || !Kokkos::isfinite(m.absorption) || inject_opacity)
          ++invalid;
        if (layer > end && layer <= nz)
          Kokkos::atomic_add(&tau(column(i)), dx[vertical] * m.absorption);
      }
      if (layer > 0 && layer <= end) {
        if (constant) {
          m.transport = transport_kappa * e.rho_cgs;
        } else {
          const auto k = use_gray ? gray_value : transport_query.query(e.rho_cgs, e.T);
          if (k.status == rt::OpacityStatus::ok) {
            m.transport = k.chi;
            m.transport_slope = k.dlogk_dlogT;
          }
        }
        if (!(m.transport > 0) || !Kokkos::isfinite(m.transport) ||
            !Kokkos::isfinite(m.transport_slope))
          ++invalid;
      }
      full_chi(address(i,0),address(i,1),address(i,2)) = m.absorption;
      full_B(address(i,0),address(i,1),address(i,2)) = e.B;
    }, bad);
  dist::coordinated(full.comm, bad ? "hybrid opacity outside declared role domain" : "");
  auto h_tau = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tau);
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, h_tau.data(), columns, MPI_DOUBLE,
                             MPI_SUM, full.comm), full.comm);
  HybridEvaluation out;
  out.absorption_depth = *std::min_element(h_tau.data(), h_tau.data() + columns);
  if (!(out.absorption_depth >= min_tau))
    throw std::runtime_error("hybrid transition too shallow: absorption depth " +
                             std::to_string(out.absorption_depth) + " < " + std::to_string(min_tau));

  // The only material carried over faces is the EOS-based state; the deep
  // branch never evaluates the SC absorption table.
  for (int component = 0; component < 6; ++component) {
    Kokkos::View<double *> own("hybrid_send_cell_scalar", n);
    Kokkos::parallel_for("hybrid_pack_cell_scalar", n, KOKKOS_LAMBDA(int i) {
      const auto c = cells(i);
      const double vals[6] = {c.T, c.rho, c.capacity, c.absorption, c.transport, c.transport_slope};
      own(i) = vals[component];
    });
    const auto remote = material_halo->pull(own, component);
    Kokkos::parallel_for("hybrid_unpack_cell_scalar", int(remote.extent(0)),
      KOKKOS_LAMBDA(int i) {
        auto &c = cells(n+i);
        double *const vals[6] = {&c.T, &c.rho, &c.capacity, &c.absorption,
                               &c.transport, &c.transport_slope};
        *vals[component] = remote(i);
      });
  }
  out.cut_boundary_anchors = cut_boundary_anchors;
  out.cut_boundary = decltype(out.cut_boundary)("hybrid_raw_cut_boundary_cgs",cut_boundary_anchors.size());
  const auto cut_audit = out.cut_boundary;
  const auto sn = slab_nodes;
  const auto slab_T = medium->temperature, slab_chi = medium->chi;
  const auto upwind = boundary->incoming;
  const auto direction = angles.direction;
  const int nrays = angles.size();
  const bool thermal_top = this->thermal_top;
  const double top_T = this->top_T;
  Kokkos::View<double *[2]> inflow_bound("hybrid_inflow_response", sn.extent(0));
  bad = 0;
  Kokkos::parallel_reduce("hybrid_slab_diffusion_inflow", int(sn.extent(0)),
    KOKKOS_LAMBDA(int i, int &invalid) {
      const auto p = sn(i);
      const auto center = cells(p.full);
      const int a = p.a[0], b = p.a[1], k = p.a[2];
      double B = center.B(), T = center.T, chi = center.absorption;
      double grad[3]{}, opacity_slope = 0;
      if (p.boundary < 0) {
        const auto lower = cells(p.minus[vertical]);
        const double below = lower.B();
        // The two half-cells use the same face value and normal derivative.
        // Deep temperature comes from the EOS, with no absorption lookup below
        // the cut. At each cut face only one true-absorption lookup is needed.
        grad[vertical] = (B-below) / dx[vertical];
        for (int d = 0; d < vertical; ++d)
          grad[d] = (cells(p.plus[d]).B()-cells(p.minus[d]).B()) / (2*dx[d]);
        B = .5*(B + below);
        if (!(B > 0)) {
          ++invalid;
          return;
        }
        T = Kokkos::sqrt(Kokkos::sqrt(B * rt::pi / rt::sigma_sb));
        const double density = Kokkos::sqrt(center.rho * lower.rho);
        if (constant) {
          chi = sc_kappa * density;
        } else {
          const auto value = use_gray ? gray_query.query(density,T,outside(n+i)) : abs_query.query(density, T);
          chi = value.status == rt::OpacityStatus::ok ? value.chi : 0;
          opacity_slope = Kokkos::abs(value.dlogk_dlogT);
        }
        if (!(chi > 0) || !Kokkos::isfinite(chi)) {
          ++invalid;
          return;
        }
        cut_audit(p.cut_audit,0) = B;
        cut_audit(p.cut_audit,1) = chi;
        for (int d = 0; d < 3; ++d)
          cut_audit(p.cut_audit,d+2) = grad[d];
      }
      slab_T(a,b,k) = T;
      slab_chi(a,b,k) = inject_transfer && i == 0 ? -1 : chi;
      for (int q = 0; q < nrays; ++q) {
        double intensity = 0;
        if (p.boundary < 0 && direction(q,vertical) > 0) {
          double projected = 0, response = 0;
          for (int d = 0; d < D; ++d) {
            projected += direction(q,d) * grad[d];
            response += Kokkos::abs(direction(q,d)) * (d == vertical ? 2. : 1.) / dx[d];
          }
          intensity = B - projected / chi;
          // Dimensionless amplification of max |dB/dE|. The face source
          // and its two-point vertical derivative use absolute stencil sums.
          const double amplitude = 1 + response/chi +
              Kokkos::abs(projected/chi) * opacity_slope / (4 * B);
          inflow_bound(i,0) = Kokkos::fmax(inflow_bound(i,0), amplitude);
        } else if (p.boundary > 0 && thermal_top) {
          intensity = top_T > 0 ? rt::sigma_sb / rt::pi * Kokkos::pow(top_T,4) : B;
        }
        if (!Kokkos::isfinite(intensity) || intensity < 0)
          ++invalid;
        inflow_bound(i,1) = Kokkos::fmax(inflow_bound(i,1), intensity);
        upwind(q,a,b,k) = intensity;
      }
    }, bad);
  dist::coordinated(full.comm, bad ? "hybrid artificial boundary outside diffusion admission" : "");
  if (use_gray) {
    auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),outside);
    long long count=0, first=LLONG_MAX;
    double max_dex=0.;
    for(int i=0;i<h.extent_int(0);++i) if(h(i)>0) {
      ++count; max_dex=std::max(max_dex,h(i));
      auto id=i<n ? full.ids[i] : slab->ids[i-n];
      if(i>=n) {
        auto coord=slab->coord(id); coord[vertical]+=cut; id=full.index(coord);
      }
      first=std::min(first,static_cast<long long>(id));
    }
    dist::checkmpi(MPI_Allreduce(&count,&out.gray_clamped_queries,1,MPI_LONG_LONG,MPI_SUM,full.comm),full.comm);
    dist::checkmpi(MPI_Allreduce(&first,&out.gray_first_clamped_node,1,MPI_LONG_LONG,MPI_MIN,full.comm),full.comm);
    dist::checkmpi(MPI_Allreduce(&max_dex,&out.gray_max_clamp_dex,1,MPI_DOUBLE,MPI_MAX,full.comm),full.comm);
    if(!out.gray_clamped_queries)out.gray_first_clamped_node=-1;
  }
  double bounds[5]{};
  for (int feature = 0; feature < 5; ++feature)
    Kokkos::parallel_reduce("hybrid_slab_response", int(sn.extent(0)),
      KOKKOS_LAMBDA(int i, double &maximum) {
        const auto sample = eos(sn(i).full);
        const double value = feature == 0 ? sample.source_energy_sensitivity :
                  feature == 1 ? sample.logchi_energy_sensitivity : feature == 2 ? sample.B :
                  feature == 3 ? inflow_bound(i,0) : inflow_bound(i,1);
        maximum = Kokkos::fmax(maximum, value);
      }, Kokkos::Max<double>(bounds[feature]));
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, bounds, 5, MPI_DOUBLE, MPI_MAX, full.comm), full.comm);
  auto angle_weights = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), angles.weight);
  auto direction_cosines = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), angles.direction);
  double face_geometry = 0;
  for (int d = 0; d < D; ++d) {
    for (int q = 0; q < nrays; ++q)
      face_geometry += angle_weights(q) * std::abs(direction_cosines(q,d))/dx[d];
  }
  rt::RadiationResponseBound sc_bound;
  sc_bound.source_sensitivity = bounds[0] * std::max(1., bounds[3]);
  sc_bound.opacity_sensitivity = bounds[1];
  sc_bound.intensity_max = std::max(bounds[2], bounds[4]);
  sc_bound.face_rate = 2 * face_geometry * sc_bound.intensity_sensitivity();
  const auto sc = dist::solve(*slab, *medium, angles, *boundary, cache.get());
  Kokkos::View<double *> cut_flux("hybrid_cut_sc_flux", columns);
  const auto local_cut = slab_cut_faces;
  const auto on_slab = sc.Fface;
  Kokkos::parallel_for("hybrid_pack_cut_flux_face", int(local_cut.extent(0)),
    KOKKOS_LAMBDA(int i) {
      cut_flux(local_cut(i,0)) = on_slab(local_cut(i,1));
    });
  auto h_cut = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cut_flux);
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, h_cut.data(), columns, MPI_DOUBLE,
                             MPI_SUM, full.comm), full.comm);
  Kokkos::deep_copy(cut_flux, h_cut);

  out.result = std::make_shared<dist::Results>(full, nrays);
  auto &result = *out.result;
  result.face_anchors = anchors; result.face_normals = normals;
  result.face_positions = positions;
  const Id total = Id(full.n[0]) * full.n[1] * full.n[2];
  for (size_t f = 0; f < anchors.size(); ++f)
    result.face_ids.push_back(normals[f] * total + anchors[f]);
  const int nf = int(anchors.size());
  result.Fface = Kokkos::View<double *>("hybrid_merged_flux", nf);
  out.native_sc = Kokkos::View<double *>("hybrid_overlap_sc_flux", nf);
  out.native_diffusion = Kokkos::View<double *>("hybrid_diffusion_flux", nf);
  out.face_weight = Kokkos::View<double *>("hybrid_face_sc_weight", nf);
  out.correction = Kokkos::View<double *>("hybrid_upper_sc_correction", n);
  const auto face = faces;
  const auto native_sc = out.native_sc, native_diff = out.native_diffusion;
  const auto combined = result.Fface, sc_flux = sc.Fface, face_weight = out.face_weight;
  Kokkos::View<double *> response("hybrid_face_total_energy_response", nf);
  Kokkos::View<double *[3]> checks("hybrid_overlap_admission", nf);
  const double bottom_flux = this->bottom_flux;
  const bool prescribed_wall = this->prescribed_wall;
  Kokkos::parallel_for("hybrid_unique_face_flux", nf, KOKKOS_LAMBDA(int i) {
    const auto f = face(i);
    const bool has_sc = f.sc >= 0 || f.cut_column >= 0;
    const auto left = cells(f.left);
    const auto right = cells(f.right);
    const double Fs = f.cut_column >= 0 ? cut_flux(f.cut_column) :
                      f.sc >= 0 ? sc_flux(f.sc) : 0.;
    double Fd = 0., rate = 0.;
    if (f.weight < 1) {
      if (f.outward_area < 0 && prescribed_wall) {
        Fd = bottom_flux;
      } else {
        const auto diffusion = dist::diffusion_face(left.diffusion(), right.diffusion(), dx[f.axis]);
        Fd = diffusion.flux;
        rate = diffusion.response / dx[f.axis];
        const double t_length = Kokkos::abs(Kokkos::log(right.T / left.T));
        const double extinction_length = Kokkos::abs(Kokkos::log(right.transport / left.transport));
        const double density_length = Kokkos::abs(Kokkos::log(right.rho / left.rho));
        double chi = Kokkos::fmin(left.transport, right.transport);
        if (has_sc) {
          // The center below the cut did not enter the absorption lookup.
          const double abs_left = f.cut_column >= 0 ? right.absorption : left.absorption;
          const double abs_right = right.absorption;
          const double la = f.cut_column >= 0 ? right.transport : left.transport;
          checks(i,2) = Kokkos::fmax(Kokkos::abs(1 - abs_left / la),
                                    Kokkos::abs(1 - abs_right / right.transport));
          chi = Kokkos::fmin(chi, Kokkos::fmin(abs_left, abs_right));
          const double abs_length = Kokkos::abs(Kokkos::log(abs_right / abs_left));
          checks(i,0) = abs_length / (dx[f.axis] * chi);
          const double floor = 1e-10 * rt::pi * Kokkos::fmax(left.B(), right.B());
          checks(i,1) = dist::relative_overlap_jump(Fs, Fd, floor);
        }
        const double gradients = Kokkos::fmax(t_length, Kokkos::fmax(extinction_length, density_length));
        checks(i,0) = Kokkos::fmax(checks(i,0), gradients / (dx[f.axis] * chi));
      }
    }
    native_sc(i) = Fs; native_diff(i) = Fd; face_weight(i) = f.weight;
    combined(i) = f.weight * Fs + (1 - f.weight) * Fd;
    response(i) = (1 - f.weight) * rate;
  });
  int invalid_flux = 0;
  Kokkos::parallel_reduce("hybrid_finite_face_fluxes", nf, KOKKOS_LAMBDA(int i, int &invalid) {
    if (!Kokkos::isfinite(combined(i)) || !Kokkos::isfinite(response(i)))
      ++invalid;
  }, invalid_flux);
  dist::coordinated(full.comm, invalid_flux ? "hybrid nonfinite face flux or derivative" : "");
  double maxima[3]{};
  for (int which = 0; which < 3; ++which)
    Kokkos::parallel_reduce("hybrid_overlap_maxima", nf,
      KOKKOS_LAMBDA(int i, double &m) {
        m = Kokkos::fmax(m, checks(i,which));
      }, Kokkos::Max<double>(maxima[which]));
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, maxima, 3, MPI_DOUBLE, MPI_MAX, full.comm), full.comm);
  out.max_knudsen = maxima[0];
  out.max_overlap_opacity_error = maxima[2];
  const auto upper = plus_face, lower = minus_cell;
  const auto qface = result.Qface;
  Kokkos::View<double *> rate_sum("hybrid_diffusion_cell_response", n);
  Kokkos::View<double *[D]> cell_axis_flux("hybrid_cell_axis_face_scale", D > 1 ? n : 0);
  for (int d = 0; d < D; ++d) {
    Kokkos::View<double *> own("hybrid_face_divergence_scalar", n),
                           own_rate("hybrid_face_response_scalar", n);
    Kokkos::parallel_for("hybrid_pack_unique_faces", n, KOKKOS_LAMBDA(int i) {
      const int index = upper(i,d);
      own(i) = index >= 0 ? combined(index) : 0;
      own_rate(i) = index >= 0 ? response(index) : 0;
    });
    const auto remote = divergence_halo->pull(own, 2*d);
    const auto remote_rate = divergence_halo->pull(own_rate, 2*d+1);
    Kokkos::parallel_for("hybrid_divergence_and_response", n, KOKKOS_LAMBDA(int i) {
      const int other = lower(i,d);
      if (other < 0)
        return;
      const double before = other < n ? own(other) : remote(other-n);
      const double before_rate = other < n ? own_rate(other) : remote_rate(other-n);
      qface(address(i,0),address(i,1),address(i,2)) += (before-own(i)) / dx[d];
      rate_sum(i) += own_rate(i) + before_rate;
      // Capture outside a constexpr-if for CUDA extended lambdas.
      if (cell_axis_flux.extent(0) != 0)
        cell_axis_flux(i,d) = Kokkos::fmax(Kokkos::abs(before), Kokkos::abs(own(i)));
    });
  }
  if constexpr (D > 1) {
    Kokkos::View<double *> strong_error("hybrid_strong_face_error", nf);
    Kokkos::View<double *> weak_jump("hybrid_weak_face_jump", nf);
    Kokkos::View<double *> weak_jump_ratio("hybrid_weak_face_jump_ratio", nf);
    Kokkos::View<int *> weak("hybrid_weak_face_flag", nf);
    const auto fault = injection.fault;
    int probe = -1;
    if (fault != dist::HybridMatchFault::none)
      for (int i = 0; i < nf; ++i)
        if (anchors[i] == injection.anchor && normals[i] == injection.axis)
          probe = i;
    Kokkos::parallel_for("hybrid_legacy_strong_face_error", nf,
      KOKKOS_LAMBDA(int i) { strong_error(i) = checks(i,1); });
    for (int d = 0; d < D; ++d) {
      Kokkos::View<double *> tangent("hybrid_cell_tangent_face_scale", n);
      Kokkos::parallel_for("hybrid_tangent_face_scale", n, KOKKOS_LAMBDA(int i) {
        if (lower(i,d) < 0)
          return;
        for (int a = 0; a < D; ++a)
          if (a != d)
            tangent(i) = Kokkos::fmax(tangent(i), cell_axis_flux(i,a));
      });
      const auto remote = material_halo->pull(tangent, 16+d);
      Kokkos::parallel_for("hybrid_strong_or_weak_face_match", nf, KOKKOS_LAMBDA(int i) {
        const auto f = face(i);
        if (f.axis != d || f.weight >= 1 || (f.sc < 0 && f.cut_column < 0) ||
            !f.material_neighbors)
          return;
        const double left = f.left < n ? tangent(f.left) : remote(f.left-n);
        const double right = f.right < n ? tangent(f.right) : remote(f.right-n);
        const double reference = Kokkos::fmin(left, right);
        double fs = native_sc(i), fd = native_diff(i);
        // Fault injection touches the admission samples only.
        if (i == probe) {
          switch (fault) {
          case dist::HybridMatchFault::strong:
            fs = Kokkos::fmax(Kokkos::abs(fs), Kokkos::abs(fd));
            fd = -fs;
            break;
          case dist::HybridMatchFault::weak_pass:
            fs = 2e-7 * reference; fd = 0.; break;
          case dist::HybridMatchFault::weak_jump:
            fs = 1.1 * dist::weak_jump_fraction * reference; fd = 0.; break;
          case dist::HybridMatchFault::weak_heating:
            fs = .98 * dist::weak_jump_fraction * reference; fd = 0.; break;
          case dist::HybridMatchFault::none: break;
          }
          const double floor = 1e-10 * rt::pi *
              Kokkos::fmax(cells(f.left).B(), cells(f.right).B());
          checks(i,1) = dist::relative_overlap_jump(fs, fd, floor);
          strong_error(i) = checks(i,1);
        }
        const double scale = Kokkos::fmax(Kokkos::abs(fs), Kokkos::abs(fd));
        if (reference > 0 && scale <= dist::weak_flux_fraction * reference) {
          strong_error(i) = 0.;
          weak(i) = 1;
          weak_jump(i) = Kokkos::abs(fs-fd);
          weak_jump_ratio(i) = weak_jump(i) / reference;
        }
      });
    }
    double strong[3]{};
    for (int d = 0; d < D; ++d) {
      double maximum = 0.;
      Kokkos::parallel_reduce("hybrid_strong_direction_error", nf,
        KOKKOS_LAMBDA(int i, double &value) {
          if (face(i).axis == d)
            value = Kokkos::fmax(value, strong_error(i));
        }, Kokkos::Max<double>(maximum));
      strong[d] = std::max(0., maximum);
    }
    dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, strong, 3, MPI_DOUBLE, MPI_MAX, full.comm), full.comm);
    std::copy(strong, strong+3, out.max_overlap_strong_flux_error_axis.begin());
    out.max_overlap_strong_flux_error = *std::max_element(strong, strong+3);
    long long count = 0;
    Kokkos::parallel_reduce("hybrid_count_weak_overlap_faces", nf,
      KOKKOS_LAMBDA(int i, long long &total) { total += weak(i); }, count);
    dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_LONG_LONG, MPI_SUM, full.comm), full.comm);
    out.weak_overlap_faces = count;
    if (count > 0) {
      Kokkos::View<double *> heat_envelope("hybrid_weak_heat_envelope", n);
      for (int d = 0; d < D; ++d) {
        Kokkos::View<double *> own("hybrid_weak_heat_face", n);
        Kokkos::parallel_for("hybrid_weak_heat_pack", n, KOKKOS_LAMBDA(int i) {
          const int index = upper(i,d);
          own(i) = index >= 0 ? weak_jump(index) : 0.;
        });
        const auto remote = divergence_halo->pull(own, 16+d);
        Kokkos::parallel_for("hybrid_weak_overlap_heating", n, KOKKOS_LAMBDA(int i) {
          const int other = lower(i,d);
          if (other >= 0) {
            const double before = other < n ? own(other) : remote(other-n);
            heat_envelope(i) += (before + own(i)) / dx[d];
          }
        });
      }
      double weak_limits[2]{};
      Kokkos::parallel_reduce("hybrid_max_weak_face_jump", nf,
        KOKKOS_LAMBDA(int i, double &value) {
          value = Kokkos::fmax(value, weak_jump_ratio(i));
        }, Kokkos::Max<double>(weak_limits[0]));
      Kokkos::parallel_reduce("hybrid_max_weak_cell_heating", n,
        KOKKOS_LAMBDA(int i, double &value) {
          const double heat = heat_envelope(i);
          if (heat <= 0.)
            return;
          double scale = 0.;
          for (int d = 0; d < D; ++d)
            scale += cell_axis_flux(i,d) / dx[d];
          const double reference = Kokkos::fmax(
              Kokkos::abs(qface(address(i,0),address(i,1),address(i,2))),
              dist::weak_heating_floor_fraction * scale);
          value = Kokkos::fmax(value, heat / reference);
        }, Kokkos::Max<double>(weak_limits[1]));
      dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, weak_limits, 2, MPI_DOUBLE, MPI_MAX, full.comm), full.comm);
      out.max_weak_jump_ratio = std::max(0., weak_limits[0]);
      out.max_weak_heating_ratio = std::max(0., weak_limits[1]);
    }
  }
  for (int d = 0; d < D; ++d)
    Kokkos::parallel_reduce("hybrid_per_axis_flux_mismatch", nf,
      KOKKOS_LAMBDA(int i, double &m) {
        if (face(i).axis == d)
          m = Kokkos::fmax(m, checks(i,1));
      }, Kokkos::Max<double>(out.max_overlap_flux_error_axis[d]));
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, out.max_overlap_flux_error_axis.data(), D,
                             MPI_DOUBLE, MPI_MAX, full.comm), full.comm);
  for (int d = 0; d < D; ++d)
    out.max_overlap_flux_error_axis[d] = std::max(0., out.max_overlap_flux_error_axis[d]);
  out.max_overlap_flux_error = *std::max_element(out.max_overlap_flux_error_axis.begin(),
                                                out.max_overlap_flux_error_axis.end());
  if constexpr (D == 1) {
    out.max_overlap_strong_flux_error = out.max_overlap_flux_error;
    out.max_overlap_strong_flux_error_axis = out.max_overlap_flux_error_axis;
  }
  if (maxima[0] > max_kn || maxima[2] > match_tolerance ||
      out.max_overlap_strong_flux_error > match_tolerance ||
      out.max_weak_jump_ratio > dist::weak_jump_fraction ||
      out.max_weak_heating_ratio > dist::weak_heating_fraction)
    throw std::runtime_error("hybrid match rejected: Kn=" + std::to_string(maxima[0]) +
      " relative native flux error=" + std::to_string(out.max_overlap_flux_error) +
      " relative strong flux error=" + std::to_string(out.max_overlap_strong_flux_error) +
      " weak flux jump ratio=" + std::to_string(out.max_weak_jump_ratio) +
      " weak heating ratio=" + std::to_string(out.max_weak_heating_ratio) +
      " relative opacity asymptote error=" + std::to_string(maxima[2]));
  const auto correction = out.correction;
  const auto qrad = result.Qrad, qabs = result.Qabs;
  const auto slab_abs = sc.Qabs, slab_face = sc.Qface, slab_rad = sc.Qrad;
  const auto mean = result.J, slab_mean = sc.J;
  const auto qdiv = result.Qdiv, slab_div = sc.Qdiv;
  const auto flux = result.F, slab_vector = sc.F;
  const auto defect_weight = result.mixing_w;
  const auto depth = sc.heating_depth;
  const auto slab_mixing = sc.mixing_w;
  Kokkos::View<double *> sc_rate("hybrid_SC_cell_response", n);
  Kokkos::parallel_for("hybrid_sc_defect_above_cut", int(sn.extent(0)), KOKKOS_LAMBDA(int i) {
    const auto node = sn(i);
    if (node.boundary != 0)
      return;
    const int j = node.full;
    const int a = address(j,0), b = address(j,1), k = address(j,2);
    const int p = node.a[0], s = node.a[1], l = node.a[2];
    const double u = Kokkos::fmin((coordinate(j,vertical) - .5 - cut) / (end-cut), 1.);
    const double w = u*u*(3-2*u);
    correction(j) = w*(slab_rad(p,s,l)-slab_face(p,s,l));
    qabs(a,b,k) = slab_abs(p,s,l);
    qdiv(a,b,k) = slab_div(p,s,l);
    mean(a,b,k) = slab_mean(p,s,l);
    defect_weight(a,b,k) = w * slab_mixing(p,s,l);
    sc_rate(j) = 2 * sc_bound.face_rate +
        sc_bound.local_rate(eos(j), slab_mean(p,s,l), slab_abs(p,s,l),
                            slab_face(p,s,l), depth(p,s,l));
    for (int d = 0; d < 3; ++d)
      flux(a,b,k,d) = slab_vector(p,s,l,d);
  });
  const double safety = this->safety;
  const bool adaptive_sc = this->adaptive_sc;
  Kokkos::View<double *> fraction_limits("hybrid_thermal_fraction_limits", n);
  Kokkos::deep_copy(fraction_limits, INFINITY);
  Kokkos::parallel_reduce("hybrid_stage_timestep", n,
    KOKKOS_LAMBDA(int i, double &limit) {
      if (coordinate(i,vertical) == 0 || coordinate(i,vertical) > nz)
        return;
      const int a = address(i,0), b = address(i,1), k = address(i,2);
      const double Q = qface(a,b,k) + correction(i);
      qrad(a,b,k) = Q;
      const double local_rate = rate_sum(i) + (adaptive_sc ? sc_rate(i) : 0.);
      const double dq = Kokkos::abs(qface(a,b,k)) + Kokkos::abs(correction(i));
      const auto cell = cells(i);
      const double diff_dt = local_rate > 0 ? safety / local_rate : INFINITY;
      const double frac_dt = dq > 0 ? safety * cell.capacity * cell.T / dq : INFINITY;
      fraction_limits(i) = frac_dt;
      limit = Kokkos::fmin(limit, Kokkos::fmin(diff_dt, frac_dt));
    }, Kokkos::Min<double>(out.timestep_cgs));
  Kokkos::parallel_reduce("hybrid_diffusion_timestep", n,
    KOKKOS_LAMBDA(int i, double &limit) {
      const double response = rate_sum(i);
      limit = Kokkos::fmin(limit, response > 0 ? safety / response : INFINITY);
    }, Kokkos::Min<double>(out.diffusion_timestep_cgs));
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, &out.timestep_cgs, 1, MPI_DOUBLE, MPI_MIN, full.comm), full.comm);
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, &out.diffusion_timestep_cgs, 1, MPI_DOUBLE, MPI_MIN, full.comm), full.comm);
  Kokkos::parallel_reduce("hybrid_sc_response_timestep", n,
    KOKKOS_LAMBDA(int i, double &limit) {
      const double response = sc_rate(i);
      limit = Kokkos::fmin(limit, response > 0 ? safety / response : INFINITY);
    }, Kokkos::Min<double>(out.sc_response_timestep_cgs));
  Kokkos::parallel_reduce("hybrid_thermal_fraction_timestep", n,
    KOKKOS_LAMBDA(int i, double &limit) {
      limit = Kokkos::fmin(limit, fraction_limits(i));
    }, Kokkos::Min<double>(out.thermal_fraction_timestep_cgs));
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, &out.sc_response_timestep_cgs, 1,
                             MPI_DOUBLE, MPI_MIN, full.comm), full.comm);
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, &out.thermal_fraction_timestep_cgs, 1,
                             MPI_DOUBLE, MPI_MIN, full.comm), full.comm);

  const double volume = cell_volume;
  double sums[7]{};
  for (int which = 0; which < 4; ++which)
    Kokkos::parallel_reduce("hybrid_volume_budget", n, KOKKOS_LAMBDA(int i, double &sum) {
      if (coordinate(i,vertical) == 0 || coordinate(i,vertical) > nz)
        return;
      const int a = address(i,0), b = address(i,1), k = address(i,2);
      double term = which < 2 ? qrad(a,b,k) : correction(i);
      if (which % 2)
        term = Kokkos::abs(term);
      sum += volume * term;
    }, sums[which]);
  for (int which = 0; which < 3; ++which)
    Kokkos::parallel_reduce("hybrid_physical_boundary_budget", nf, KOKKOS_LAMBDA(int i, double &sum) {
      const double a = face(i).outward_area;
      const double flux = a * combined(i);
      if (which == 2)
        sum += Kokkos::abs(flux);
      else if (which ? a > 0 : a < 0)
        sum += flux;
    }, sums[4+which]);
  dist::checkmpi(MPI_Allreduce(MPI_IN_PLACE, sums, 7, MPI_DOUBLE, MPI_SUM, full.comm), full.comm);
  out.volume_source = sums[0]; out.absolute_source = sums[1];
  out.correction_source = sums[2]; out.absolute_correction = sums[3];
  out.lower_flux = sums[4]; out.upper_flux = sums[5]; out.absolute_boundary = sums[6];
  return out;
}
} // namespace map::nd
