#pragma once
#include "face_geometry.hpp"
namespace map::rt::distributed {
struct FaceTemplate {
  int upstream[4][3]{},target[2][3]{},count=0,targets=0,incoming=0;
  double weight[4]{},target_weight[2]{},distance=0;
};
struct BezierFaceTemplate {
  int downstream[4][3]{}, outer_target[2][3]{}, count = 0;
  double weights[4]{}, forward = 0, target_span = 0;
};
struct QuadraticFaceTemplate {
  int donor[9][3]{};
  TransverseShape shape;
};
struct FaceGrid {
  int n[3]{};
  bool periodic[3]{};
  KOKKOS_INLINE_FUNCTION int axis_index(Id anchor, int axis) const {
    if (axis == 0)
      return anchor % n[0];
    if (axis == 1)
      return anchor / n[0] % n[1];
    return anchor / (Id(n[0]) * n[1]);
  }
  KOKKOS_INLINE_FUNCTION Id offset(Id anchor,const int *delta) const {
    int v[3] = {axis_index(anchor, 0), axis_index(anchor, 1), axis_index(anchor, 2)};
    for(int d=0;d<3;++d) {
      v[d]+=delta[d];
      if(periodic[d])v[d]=(v[d]%n[d]+n[d])%n[d];
      else if(v[d]<0||v[d]>=n[d])return -1;
    }
    return (Id(v[2])*n[1]+v[1])*n[0]+v[0];
  }
};
struct ColumnSegment {
  Id top;
  int cells, slot;
};
struct FacePlan {
  const Geometry &g;
  const int category_count; // six legacy or eight quadratic position classes per axis
  FaceGrid grid;
  std::vector<Id> anchors,halo_ids,material_halo_ids,divergence_halo_ids;
  std::vector<int> normals;
  std::vector<double> positions;
  std::map<Id,int> combined_index;
  std::unique_ptr<Exchange> stencil_exchange,material_exchange,divergence_exchange;
  Kokkos::View<FaceTemplate **,Kokkos::LayoutRight> kernels;
  Kokkos::View<BezierFaceTemplate **,Kokkos::LayoutRight> bezier_kernels;
  Kokkos::View<QuadraticFaceTemplate **,Kokkos::LayoutRight> quadratic_kernels;
  Kokkos::View<InterpolationCounts *> interpolation_counts;
  Kokkos::View<Id *> anchor_ids;
  Kokkos::View<int *> normal_indices,face_categories,global_lookup;
  Kokkos::View<double *> source,chi,intensity;
  Kokkos::View<int *[3]> addresses;
  Kokkos::View<int **,Kokkos::LayoutRight> face_at_node,minus_node;
  Kokkos::View<int *> material_centers;
  Kokkos::View<const ColumnSegment *> column_segments;
  Kokkos::View<double *> segment_offsets;
  long long initial_messages=0;
  double initial_wait=0;
  int category(const std::array<int,3> &v) const {
    int code=0,multiplier=1;
    const bool quadratic = category_count == 512;
    const int radix = quadratic ? 8 : 6;
    for(int d=0;d<3;++d) {
      int c=0;
      if(d<dimensions) {
        if(g.periodic[d])c=3;
        else if(v[d]==0)c=0;
        else if(v[d]==g.n[d]-1)c=5;
        else if(g.shape[d]==1)c=1;
        else if(v[d]==1)c=2;
        else if(v[d]==g.n[d]-2)c=4;
        else if(quadratic && v[d]==2)c=6;
        else if(quadratic && v[d]==g.n[d]-3)c=7;
        else c=3;
      }
      code+=c*multiplier;multiplier*=radix;
    }
    return code;
  }
  std::array<int,3> relative(Id target,Id anchor) const {
    auto u=g.coord(target),v=g.coord(anchor);
    std::array<int,3> offset{};
    for(int d=0;d<3;++d) {
      offset[d]=u[d]-v[d];
      if(g.periodic[d]) {
        if(offset[d]>g.n[d]/2)offset[d]-=g.n[d];
        if(offset[d]<-g.n[d]/2)offset[d]+=g.n[d];
      }
    }
    return offset;
  }
  explicit FacePlan(const Geometry &geom,const Angles &a)
      : g(geom), category_count(g.options.upstream_scheme == UpstreamScheme::limited_quadratic ? 512 : 216) {
    for(int d=0;d<3;++d){grid.n[d]=g.n[d];grid.periodic[d]=g.periodic[d];}
    std::vector<Id> representatives(dimensions*category_count,-1);
    std::vector<int> categories;
    for(size_t i=0;i<g.ids.size();++i)combined_index[g.ids[i]]=i;
    for(int d=0;d<dimensions;++d)for(Id id:g.ids)if(face_anchor(g,id,d)) {
      auto f=make_face_geometry(g,id,d,{1.,1.,1.});
      int c=category(g.coord(id));
      representatives[d*category_count+c]=id;
      anchors.push_back(id);normals.push_back(d);categories.push_back(c);
      positions.insert(positions.end(),f.position.begin(),f.position.end());
    }
    // Representatives are geometry metadata, not rank-dependent interpolation
    // choices. Share the first existing global anchor for each category.
    MPI_Allreduce(MPI_IN_PLACE,representatives.data(),representatives.size(),MPI_LONG_LONG,MPI_MAX,g.comm);
    auto n=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),a.direction);
    kernels=decltype(kernels)("rt_face_geometry_templates",a.size(),dimensions*category_count);
    auto hk=Kokkos::create_mirror_view(kernels);
    const bool bezier = g.options.formal_scheme == FormalScheme::bezier2;
    if (bezier)
      bezier_kernels = decltype(bezier_kernels)("rt_bezier_face_templates", a.size(),
                                                dimensions * category_count);
    auto hb = Kokkos::create_mirror_view(bezier_kernels);
    const bool quadratic = g.options.upstream_scheme == UpstreamScheme::limited_quadratic;
    if (quadratic) {
      quadratic_kernels = decltype(quadratic_kernels)("rt_quadratic_face_templates", a.size(),
                                                      dimensions*category_count);
      interpolation_counts = decltype(interpolation_counts)("rt_face_upstream_counts", anchors.size());
    }
    auto hq = Kokkos::create_mirror_view(quadratic_kernels);
    std::vector<std::set<std::array<int,3>>> material_offsets(category_count);
    std::vector<std::set<std::array<int,3>>> needed_offsets(category_count);
    for(int q=0;q<a.size();++q)for(int d=0;d<dimensions;++d)for(int c=0;c<category_count;++c) {
      Id id=representatives[d*category_count+c];
      if(id<0)continue;
      auto f=make_face_geometry(g,id,d,{n(q,0),n(q,1),n(q,2)});
      auto &k=hk(q,d*category_count+c);
      k.count=f.upstream.count;k.targets=f.target_count;k.distance=f.upstream.ds;k.incoming=f.incoming;
      for(int j=0;j<k.count;++j) {
        auto offset=relative(f.upstream.links[j].id,id);
        needed_offsets[c].insert(offset);
        for(int e=0;e<3;++e)k.upstream[j][e]=offset[e];
        k.weight[j]=f.upstream.links[j].weight;
      }
      for(int j=0;j<k.targets;++j) {
        auto offset=relative(f.target[j].id,id);
        needed_offsets[c].insert(offset);
        for(int e=0;e<3;++e)k.target[j][e]=offset[e];
        k.target_weight[j]=f.target[j].weight;
      }
      if (quadratic && !f.incoming) {
        auto &dest = hq(q,d*category_count+c);
        const auto &sample = f.upstream_intensity;
        dest.shape = sample.shape;
        for (int j = 0; j < sample.shape.axis[1].size; ++j)
          for (int i = 0; i < sample.shape.axis[0].size; ++i) {
            const int slot = 3*j+i;
            auto offset = relative(sample.donors[slot].id, id);
            needed_offsets[c].insert(offset);
            for (int e = 0; e < 3; ++e)
              dest.donor[slot][e] = offset[e];
          }
      }
      if (bezier && !f.incoming) {
        auto &b = hb(q,d*category_count+c);
        b.count = f.downstream.count;
        b.forward = f.downstream.ds;
        b.target_span = f.target_span;
        for (int j = 0; j < b.count; ++j) {
          auto offset = relative(f.downstream.links[j].id, id);
          material_offsets[c].insert(offset);
          for (int e = 0; e < 3; ++e)
            b.downstream[j][e] = offset[e];
          b.weights[j] = f.downstream.links[j].weight;
        }
        if (b.target_span > 0)
          for (int j = 0; j < 2; ++j) {
            auto offset = relative(f.outer_target[j], id);
            material_offsets[c].insert(offset);
            for (int e = 0; e < 3; ++e)
              b.outer_target[j][e] = offset[e];
          }
      }
    }
    Kokkos::deep_copy(kernels,hk);
    if (quadratic)
      Kokkos::deep_copy(quadratic_kernels, hq);
    std::set<Id> need;
    for(Id id:g.ids)for(const auto &offset:needed_offsets[category(g.coord(id))]) {
      Id target=grid.offset(id,offset.data());
      if(target<0)throw std::runtime_error("face template crosses nonperiodic domain");
      if(g.owner(target)!=g.rank)need.insert(target);
    }
    stencil_exchange=std::make_unique<Exchange>(g,need);
    for(const auto &rank:stencil_exchange->receive)for(Id id:rank) {
      combined_index[id]=g.ids.size()+halo_ids.size();halo_ids.push_back(id);
    }
    if (bezier) {
      Kokkos::deep_copy(bezier_kernels, hb);
      need.clear();
      for (Id id : g.ids)
        for (const auto &offset : material_offsets[category(g.coord(id))]) {
          Id target = grid.offset(id, offset.data());
          if (target < 0)
            throw std::runtime_error("Bézier face material template crosses nonperiodic domain");
          if (!combined_index.count(target))
            need.insert(target);
        }
      material_exchange = std::make_unique<Exchange>(g, need);
      for (const auto &rank : material_exchange->receive)
        for (Id id : rank) {
          combined_index[id] = g.ids.size() + halo_ids.size() + material_halo_ids.size();
          material_halo_ids.push_back(id);
        }
    }
    global_lookup=Kokkos::View<int *>("rt_face_global_id_index",Id(g.n[0])*g.n[1]*g.n[2]);
    auto hl=Kokkos::create_mirror_view(global_lookup);
    for(size_t i=0;i<hl.extent(0);++i)hl(i)=-1;
    for(const auto &entry:combined_index)hl(entry.first)=entry.second;
    Kokkos::deep_copy(global_lookup,hl);
    normal_indices=Kokkos::View<int *>("rt_face_normals",normals.size());
    face_categories=Kokkos::View<int *>("rt_face_categories",categories.size());
    anchor_ids=Kokkos::View<Id *>("rt_face_anchors",anchors.size());
    auto hn=Kokkos::create_mirror_view(normal_indices),hc=Kokkos::create_mirror_view(face_categories);
    auto hi=Kokkos::create_mirror_view(anchor_ids);
    for(size_t i=0;i<normals.size();++i){hn(i)=normals[i];hc(i)=categories[i];hi(i)=anchors[i];}
    Kokkos::deep_copy(normal_indices,hn);Kokkos::deep_copy(face_categories,hc);Kokkos::deep_copy(anchor_ids,hi);
    int combined=g.ids.size()+halo_ids.size();
    source=Kokkos::View<double *>("rt_face_source",combined + material_halo_ids.size());
    chi=Kokkos::View<double *>("rt_face_chi",combined + material_halo_ids.size());
    intensity=Kokkos::View<double *>("rt_face_center_intensity",combined);
    addresses = owned_addresses(g);
    if (!g.periodic[dimensions-1])
      initialize_columns();
    face_at_node=decltype(face_at_node)("rt_face_at_anchor",g.ids.size(),dimensions);
    auto hf=Kokkos::create_mirror_view(face_at_node);
    for(size_t i=0;i<g.ids.size();++i)for(int d=0;d<dimensions;++d)hf(i,d)=-1;
    for(size_t f=0;f<anchors.size();++f)hf(g.local_index.at(anchors[f]),normals[f])=f;
    Kokkos::deep_copy(face_at_node,hf);
    need.clear();
    for(Id id:g.ids) {
      auto v=g.coord(id);if(!material_center(g,v))continue;
      for(int d=0;d<dimensions;++d){auto u=v;u[d]=(u[d]-1+g.n[d])%g.n[d];need.insert(g.index(u));}
    }
    divergence_exchange=std::make_unique<Exchange>(g,need);
    std::map<Id,int> halo_index;
    for(const auto &rank:divergence_exchange->receive)for(Id id:rank){halo_index[id]=divergence_halo_ids.size();divergence_halo_ids.push_back(id);}
    minus_node=decltype(minus_node)("rt_face_minus_anchor",g.ids.size(),dimensions);
    auto hm=Kokkos::create_mirror_view(minus_node);
    material_centers = decltype(material_centers)("rt_face_material_center", g.ids.size());
    auto valid = Kokkos::create_mirror_view(material_centers);
    for(size_t i=0;i<g.ids.size();++i) {
      auto v=g.coord(g.ids[i]);
      valid(i) = material_center(g,v);
      for(int d=0;d<dimensions;++d) {
        hm(i,d)=0;if(!valid(i))continue;
        auto u=v;u[d]=(u[d]-1+g.n[d])%g.n[d];Id id=g.index(u);
        auto local=g.local_index.find(id);
        hm(i,d)=local!=g.local_index.end()?local->second:-1-halo_index.at(id);
      }
    }
    Kokkos::deep_copy(minus_node,hm);
    Kokkos::deep_copy(material_centers,valid);
  }
  void fill_combined(Kokkos::View<double *> own, Kokkos::View<double *> combined,
                     int epoch, bool material = false) {
    stencil_exchange->all_view(own, epoch);
    // Keep owned centers on the device and stage only MPI halos.
    const int offset = g.ids.size();
    auto centers = Kokkos::subview(combined, std::make_pair(0, offset));
    Kokkos::deep_copy(centers, own);
    auto halo = Kokkos::subview(combined, std::make_pair(offset, offset + int(halo_ids.size())));
    stencil_exchange->receive_into(halo);
    if (material && material_exchange) {
      material_exchange->all_view(own, epoch);
      const int start = offset + halo_ids.size();
      auto extra = Kokkos::subview(combined, std::make_pair(start, start + int(material_halo_ids.size())));
      material_exchange->receive_into(extra);
    }
  }
  void initialize(const Medium &m, const Angles &a, Results &r) {
    Kokkos::Timer timer;
    initial_messages = stencil_exchange->messages + divergence_exchange->messages;
    initial_wait = stencil_exchange->wait_seconds + divergence_exchange->wait_seconds;
    Kokkos::View<double *> own("rt_face_pack_material", g.ids.size());
    auto addresses = this->addresses;
    auto B = m.source, c = m.chi;
    Kokkos::parallel_for("rt_face_pack_B", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
      own(i) = B(addresses(i, 0), addresses(i, 1), addresses(i, 2));
    });
    Kokkos::fence();
    const auto material_messages = material_exchange ? material_exchange->messages : 0;
    const auto material_wait = material_exchange ? material_exchange->wait_seconds : 0;
    fill_combined(own, source, 0, true);
    Kokkos::parallel_for("rt_face_pack_chi", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
      own(i) = c(addresses(i, 0), addresses(i, 1), addresses(i, 2));
    });
    Kokkos::fence();
    fill_combined(own, chi, 1, true);
    if (material_exchange) {
      r.messages += material_exchange->messages - material_messages;
      r.wait_seconds += material_exchange->wait_seconds - material_wait;
    }
    r.face_anchors = anchors;
    r.face_normals = normals;
    r.face_positions = positions;
    Id total = Id(g.n[0]) * g.n[1] * g.n[2];
    for (size_t f = 0; f < anchors.size(); ++f)
      r.face_ids.push_back(normals[f] * total + anchors[f]);
    r.Fface = Kokkos::View<double *>("rt_owned_face_flux", anchors.size());
    r.Iface = decltype(r.Iface)("rt_owned_face_intensity",
                              g.options.output_intensity ? a.size() : 0, anchors.size());
    Kokkos::deep_copy(r.Fface, 0);
    Kokkos::deep_copy(r.Qface, 0);
    Kokkos::deep_copy(r.Qrad, 0);
    Kokkos::deep_copy(r.mixing_w, 0);
    r.face_seconds += timer.seconds();
  }
  void accumulate(int q, Kokkos::View<double *> centers, const Angles &a, Results &r) {
    Kokkos::Timer timer;
    fill_combined(centers, intensity, q + 2);
    auto kernels = this->kernels;
    auto bezier_kernels = this->bezier_kernels;
    auto quadratic_kernels = this->quadratic_kernels;
    auto interpolation_counts = this->interpolation_counts;
    const bool quadratic = g.options.upstream_scheme == UpstreamScheme::limited_quadratic;
    const bool bezier = g.options.formal_scheme == FormalScheme::bezier2;
    auto categories=face_categories;
    auto anchor_ids=this->anchor_ids;
    auto lookup=global_lookup;
    auto grid=this->grid;
    auto I = intensity, B = source, c = chi, F = r.Fface;
    auto Iface = r.Iface;
    auto normals_view = normal_indices;
    auto weights = a.weight;
    auto directions = a.direction;
    bool keep = g.options.output_intensity;
    const int category_count = this->category_count;
    Kokkos::parallel_for("rt_face_formal", int(anchors.size()), KOKKOS_LAMBDA(int f) {
      const int template_index = normals_view(f) * category_count + categories(f);
      auto k = kernels(q, template_index);
      Id anchor=anchor_ids(f);
      double value = 0;
      InterpolationCounts counts;
      if (k.incoming) {
        Id id=grid.offset(anchor,k.target[0]);
        value=id>=0&&lookup(id)>=0?I(lookup(id)):NAN;
      }
      else {
        double iu = 0, bu = 0, cu = 0, bf = 0, cf = 0;
        for (int j = 0; j < k.count; ++j) {
          Id id=grid.offset(anchor,k.upstream[j]);
          int at=id>=0?lookup(id):-1;
          if (!quadratic)
            iu += k.weight[j] * (at>=0?I(at):NAN);
          bu += k.weight[j] * (at>=0?B(at):NAN);
          cu += k.weight[j] * (at>=0?c(at):NAN);
        }
        if (quadratic) {
          const auto &stencil = quadratic_kernels(q, template_index);
          double sample[9]{};
          for (int j = 0; j < stencil.shape.axis[1].size; ++j)
            for (int i = 0; i < stencil.shape.axis[0].size; ++i) {
              const int slot = 3*j+i;
              const auto id = grid.offset(anchor, stencil.donor[slot]);
              const int at = id >= 0 ? lookup(id) : -1;
              sample[slot] = at >= 0 ? I(at) : NAN;
            }
          iu = transverse_value(sample, limited_transverse_weights(sample, stencil.shape, counts));
        }
        for (int j = 0; j < k.targets; ++j) {
          Id id=grid.offset(anchor,k.target[j]);
          int at=id>=0?lookup(id):-1;
          bf += k.target_weight[j] * (at>=0?B(at):NAN);
          cf += k.target_weight[j] * (at>=0?c(at):NAN);
        }
        if (bezier) {
          auto b = bezier_kernels(q, template_index);
          if (b.target_span > 0) {
            const int lower = lookup(grid.offset(anchor, k.target[0]));
            const int upper = lookup(grid.offset(anchor, k.target[1]));
            const int outer_lower = lookup(grid.offset(anchor, b.outer_target[0]));
            const int outer_upper = lookup(grid.offset(anchor, b.outer_target[1]));
            // A template category can contain both the last interior face and
            // other interior faces, so get boundary half spacings from the anchor.
            const int normal = normals_view(f);
            const int index = grid.axis_index(anchor, normal);
            const double left = !grid.periodic[normal] && index == 1
                                    ? .5 * b.target_span : b.target_span;
            const double right = !grid.periodic[normal] && index == grid.n[normal] - 3
                                     ? .5 * b.target_span : b.target_span;
            bf = midpoint_from_neighbors(B(lower), B(upper), B(outer_lower), B(outer_upper),
                                         left, right, b.target_span);
            cf = midpoint_from_neighbors(c(lower), c(upper), c(outer_lower), c(outer_upper),
                                         left, right, b.target_span);
          }
          RayMaterial after;
          for (int j = 0; j < b.count; ++j) {
            const int at = lookup(grid.offset(anchor, b.downstream[j]));
            after.source += b.weights[j] * B(at);
            after.chi += b.weights[j] * c(at);
          }
          value = bezier_segment({bu, cu}, {bf, cf}, after, k.distance, b.forward)
                      .propagate(iu);
        } else {
          value = face_formal_solution(iu, bu, cu, bf, cf, k.distance);
        }
      }
      if (quadratic)
        interpolation_counts(f) = counts;
      F(f) += weights(q) * directions(q, normals_view(f)) * value;
      if (keep)
        Iface(q, f) = value;
    });
    Kokkos::fence();
    if (quadratic)
      r.face_interpolation[q] = sum_interpolation_counts(interpolation_counts);
    r.face_seconds += timer.seconds();
  }
  // The geometry records each owned column segment and its position in
  // the rank-spanning column. Both integrations are top-to-bottom to keep
  // the existing summation order.
  void initialize_columns() {
    constexpr int z = dimensions - 1;
    const int columns = (z > 0 ? g.n[0] : 1) * (z > 1 ? g.n[1] : 1);
    segment_offsets = decltype(segment_offsets)("rt_column_segment_offsets", columns * g.nb[z]);
    std::vector<ColumnSegment> segments;
    for (int id : g.local_blocks) {
      const auto &block = g.blocks[id];
      auto begin = block.begin, end = block.end;
      for (int d = 0; d < dimensions; ++d)
        if (!g.periodic[d]) {
          begin[d] = std::max(begin[d], 1);
          end[d] = std::min(end[d], g.n[d] - 1);
        }
      const int cells = end[z] - begin[z];
      if (cells <= 0)
        continue;
      end[z] = begin[z] + 1;
      for (int j = begin[1]; j < end[1]; ++j)
        for (int i = begin[0]; i < end[0]; ++i) {
          std::array<int,3> v{i, j, begin[2]};
          v[z] += cells - 1;
          const Id top = g.index(v);
          const int slot = ((v[z] - 1) / g.block_shape[z]) * columns + int(top % columns);
          segments.push_back({top, cells, slot});
        }
    }
    Kokkos::View<ColumnSegment *> device("rt_column_segments", segments.size());
    auto host = Kokkos::create_mirror_view(device);
    std::copy(segments.begin(), segments.end(), host.data());
    Kokkos::deep_copy(device, host);
    column_segments = device;
  }
  void column_depth(const Medium &m, Results &r) const {
    constexpr int z = dimensions - 1;
    const int columns = (z > 0 ? g.n[0] : 1) * (z > 1 ? g.n[1] : 1);
    const double dz = g.dx[z];
    const bool split = g.nb[z] > 1;
    auto segments = column_segments;
    auto offsets = segment_offsets;
    auto lookup = global_lookup;
    auto addresses = this->addresses;
    auto chi = m.chi;
    auto depth = r.heating_depth;
    if (split)
      Kokkos::deep_copy(offsets, 0.);
    Kokkos::parallel_for("rt_column_depth_owned_segments", int(segments.extent(0)),
        KOKKOS_LAMBDA(int i) {
          const auto segment = segments(i);
          double sum = 0.;
          Id id = segment.top;
          for (int k = 0; k < segment.cells; ++k, id -= columns) {
            const int local = lookup(id);
            const int p = addresses(local, 0), b = addresses(local, 1), n = addresses(local, 2);
            const double dt = chi(p, b, n) * dz;
            depth(p, b, n) = sum + .5 * dt;
            sum += dt;
          }
          if (split)
            offsets(segment.slot) = sum;
        });
    if (!split)
      return;
    if (g.size > 1) {
      auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), offsets);
      checkmpi(MPI_Allreduce(MPI_IN_PLACE, host.data(), int(host.size()),
                             MPI_DOUBLE, MPI_SUM, g.comm), g.comm);
      Kokkos::deep_copy(offsets, host);
    }
    const int vertical_segments = g.nb[z];
    Kokkos::parallel_for("rt_column_depth_above_segment", columns,
        KOKKOS_LAMBDA(int col) {
          double sum = 0.;
          for (int k = vertical_segments - 1; k >= 0; --k) {
            auto &offset = offsets(k * columns + col);
            const double dt = offset;
            offset = sum;
            sum += dt;
          }
        });
    Kokkos::parallel_for("rt_column_depth_apply_offsets", int(segments.extent(0)),
        KOKKOS_LAMBDA(int i) {
          const auto segment = segments(i);
          const double offset = offsets(segment.slot);
          Id id = segment.top;
          for (int k = 0; k < segment.cells; ++k, id -= columns) {
            const int local = lookup(id);
            depth(addresses(local, 0), addresses(local, 1), addresses(local, 2)) += offset;
          }
        });
  }
  void finish(const Medium &m, Results &r) {
    Kokkos::Timer timer;
    Kokkos::View<double *> own("rt_face_flux_pack", g.ids.size());
    auto face_at_node = this->face_at_node;
    auto flux = r.Fface;
    auto Qface = r.Qface, Qrad = r.Qrad, w = r.mixing_w, Qabs = r.Qabs;
    auto addresses = this->addresses;
    Kokkos::View<double *> halo_flux("rt_received_face_flux", divergence_halo_ids.size());
    auto minus_node = this->minus_node;
    const auto valid = material_centers;
    for (int d = 0; d < dimensions; ++d) {
      Kokkos::parallel_for("rt_face_flux_pack", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
        int f = face_at_node(i, d);
        own(i) = f >= 0 ? flux(f) : 0;
      });
      Kokkos::fence();
      divergence_exchange->all_view(own, d);
      divergence_exchange->receive_into(halo_flux);
      double h = g.dx[d];
      Kokkos::parallel_for("rt_face_heating_divergence", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
        if (!valid(i))
          return;
        Qface(addresses(i, 0), addresses(i, 1), addresses(i, 2)) -=
            (own(i) - (minus_node(i, d) >= 0 ? own(minus_node(i, d))
                                            : halo_flux(-1-minus_node(i, d)))) / h;
      });
      Kokkos::fence();
    }
    double hmax = 0;
    for (int d = 0; d < dimensions; ++d)
      hmax = std::max(hmax, g.dx[d]);
    const bool periodic_top = g.periodic[dimensions-1];
    if (!periodic_top) column_depth(m, r);
    auto depth = r.heating_depth;
    auto chi = m.chi;
    Kokkos::parallel_for("rt_mixed_heating", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
      if (!valid(i))
        return;
      int p = addresses(i, 0), b = addresses(i, 1), n = addresses(i, 2);
      double c = chi(p, b, n);
      if (periodic_top) depth(p,b,n) = c*hmax;
      const double tau = depth(p,b,n) / .1;
      w(p, b, n) = Kokkos::exp(-tau * tau);
      Qrad(p, b, n) = mixed_heating(Qabs(p, b, n), Qface(p, b, n), c, depth(p,b,n));
    });
    Kokkos::fence();
    r.messages += stencil_exchange->messages + divergence_exchange->messages - initial_messages;
    r.wait_seconds += stencil_exchange->wait_seconds + divergence_exchange->wait_seconds - initial_wait;
    r.face_seconds += timer.seconds();
  }
};
} // namespace map::rt::distributed
