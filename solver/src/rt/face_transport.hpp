#pragma once
#include "face_geometry.hpp"
namespace map::rt::distributed {
struct FaceKernel {
  int upstream[4]{}, target[2]{}, count = 0, targets = 0, incoming = -1;
  double weight[4]{}, target_weight[2]{}, distance = 0;
};
struct FacePlan {
  const Geometry &g;
  std::vector<Id> anchors, halo_ids, divergence_halo_ids;
  std::vector<int> normals;
  std::vector<double> positions;
  std::map<Id, int> combined_index;
  std::unique_ptr<Exchange> stencil_exchange, divergence_exchange;
  Kokkos::View<FaceKernel **, Kokkos::LayoutRight> kernels;
  Kokkos::View<double *> source, chi, intensity;
  Kokkos::View<int *> normal_indices;
  Kokkos::View<int *[3]> addresses;
  Kokkos::View<int **, Kokkos::LayoutRight> face_at_node, minus_node;
  long long initial_messages = 0;
  double initial_wait = 0;
  explicit FacePlan(const Geometry &geom, const Angles &a) : g(geom) {
    for (size_t i = 0; i < g.ids.size(); ++i)
      combined_index[g.ids[i]] = i;
    for (int d = 0; d < dimensions; ++d)
      for (Id id : g.ids)
        if (face_anchor(g, id, d)) {
          auto f = make_face_geometry(g, id, d, {1., 1., 1.});
          anchors.push_back(id);
          normals.push_back(d);
          positions.insert(positions.end(), f.position.begin(), f.position.end());
        }
    auto n = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.direction);
    std::vector<std::vector<FaceGeometry>> geometry(a.size());
    std::set<Id> need;
    for (int q = 0; q < a.size(); ++q)
      for (size_t i = 0; i < anchors.size(); ++i) {
        auto f = make_face_geometry(g, anchors[i], normals[i],
                                   {n(q, 0), n(q, 1), n(q, 2)});
        for (int k = 0; k < f.upstream.count; ++k)
          need.insert(f.upstream.links[k].id);
        for (int k = 0; k < f.target_count; ++k)
          need.insert(f.target[k].id);
        geometry[q].push_back(f);
      }
    stencil_exchange = std::make_unique<Exchange>(g, need);
    for (const auto &rank : stencil_exchange->receive)
      for (Id id : rank) {
        combined_index[id] = g.ids.size() + halo_ids.size();
        halo_ids.push_back(id);
      }
    normal_indices = Kokkos::View<int *>("rt_face_normals", normals.size());
    auto hn = Kokkos::create_mirror_view(normal_indices);
    for (size_t i = 0; i < normals.size(); ++i)
      hn(i) = normals[i];
    Kokkos::deep_copy(normal_indices, hn);
    int combined = g.ids.size() + halo_ids.size();
    source = Kokkos::View<double *>("rt_face_source", combined);
    chi = Kokkos::View<double *>("rt_face_chi", combined);
    intensity = Kokkos::View<double *>("rt_face_center_intensity", combined);
    kernels = decltype(kernels)("rt_face_stencils", a.size(), anchors.size());
    auto hk = Kokkos::create_mirror_view(kernels);
    for (int q = 0; q < a.size(); ++q)
      for (size_t i = 0; i < anchors.size(); ++i) {
        const auto &f = geometry[q][i];
        auto &k = hk(q, i);
        k.count = f.upstream.count;
        k.targets = f.target_count;
        k.distance = f.upstream.ds;
        if (f.incoming)
          k.incoming = combined_index.at(f.target[0].id);
        for (int j = 0; j < k.count; ++j) {
          k.upstream[j] = combined_index.at(f.upstream.links[j].id);
          k.weight[j] = f.upstream.links[j].weight;
        }
        for (int j = 0; j < k.targets; ++j) {
          k.target[j] = combined_index.at(f.target[j].id);
          k.target_weight[j] = f.target[j].weight;
        }
      }
    Kokkos::deep_copy(kernels, hk);
    addresses = decltype(addresses)("rt_face_owned_addresses", g.ids.size());
    auto ha = Kokkos::create_mirror_view(addresses);
    for (size_t i = 0; i < g.ids.size(); ++i)
      for (int d = 0; d < 3; ++d)
        ha(i, d) = g.address[i][d];
    Kokkos::deep_copy(addresses, ha);
    face_at_node = decltype(face_at_node)("rt_face_at_anchor", g.ids.size(), dimensions);
    auto hf = Kokkos::create_mirror_view(face_at_node);
    for (size_t i = 0; i < g.ids.size(); ++i)
      for (int d = 0; d < dimensions; ++d)
        hf(i, d) = -1;
    for (size_t f = 0; f < anchors.size(); ++f)
      hf(g.local_index.at(anchors[f]), normals[f]) = f;
    Kokkos::deep_copy(face_at_node, hf);
    need.clear();
    for (Id id : g.ids) {
      auto v = g.coord(id);
      if (!material_center(g, v))
        continue;
      for (int d = 0; d < dimensions; ++d) {
        auto u = v;
        u[d] = (u[d] - 1 + g.n[d]) % g.n[d];
        need.insert(g.index(u));
      }
    }
    divergence_exchange = std::make_unique<Exchange>(g, need);
    std::map<Id, int> halo_index;
    for (const auto &rank : divergence_exchange->receive)
      for (Id id : rank) {
        halo_index[id] = divergence_halo_ids.size();
        divergence_halo_ids.push_back(id);
      }
    minus_node = decltype(minus_node)("rt_face_minus_anchor", g.ids.size(), dimensions);
    auto hm = Kokkos::create_mirror_view(minus_node);
    for (size_t i = 0; i < g.ids.size(); ++i) {
      auto v = g.coord(g.ids[i]);
      for (int d = 0; d < dimensions; ++d) {
        hm(i, d) = 0;
        if (!material_center(g, v))
          continue;
        auto u = v;
        u[d] = (u[d] - 1 + g.n[d]) % g.n[d];
        Id id = g.index(u);
        auto local = g.local_index.find(id);
        hm(i, d) = local != g.local_index.end() ? local->second : -1-halo_index.at(id);
      }
    }
    Kokkos::deep_copy(minus_node, hm);
  }
  void fill_combined(Kokkos::View<double *> own, Kokkos::View<double *> combined,
                     int epoch) {
    stencil_exchange->all_view(own, epoch);
    // Owned centers remain in execution memory; MPI stages halo values only.
    Kokkos::parallel_for("rt_face_copy_owned", int(g.ids.size()),
                        KOKKOS_LAMBDA(int i) { combined(i) = own(i); });
    auto halo = Kokkos::View<double *>("rt_face_received_halo", halo_ids.size());
    auto h = Kokkos::create_mirror_view(halo);
    for (size_t i = 0; i < halo_ids.size(); ++i)
      h(i) = stencil_exchange->halo.at(halo_ids[i]);
    Kokkos::deep_copy(halo, h);
    int offset = g.ids.size();
    Kokkos::parallel_for("rt_face_copy_halo", int(halo_ids.size()),
                        KOKKOS_LAMBDA(int i) { combined(offset + i) = halo(i); });
    Kokkos::fence();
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
    fill_combined(own, source, 0);
    Kokkos::parallel_for("rt_face_pack_chi", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
      own(i) = c(addresses(i, 0), addresses(i, 1), addresses(i, 2));
    });
    Kokkos::fence();
    fill_combined(own, chi, 1);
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
    auto I = intensity, B = source, c = chi, F = r.Fface;
    auto Iface = r.Iface;
    auto normals_view = normal_indices;
    auto weights = a.weight;
    auto directions = a.direction;
    bool keep = g.options.output_intensity;
    Kokkos::parallel_for("rt_face_formal", int(anchors.size()), KOKKOS_LAMBDA(int f) {
      auto k = kernels(q, f);
      double value = 0;
      if (k.incoming >= 0)
        value = I(k.incoming);
      else {
        double iu = 0, bu = 0, cu = 0, bf = 0, cf = 0;
        for (int j = 0; j < k.count; ++j) {
          iu += k.weight[j] * I(k.upstream[j]);
          bu += k.weight[j] * B(k.upstream[j]);
          cu += k.weight[j] * c(k.upstream[j]);
        }
        for (int j = 0; j < k.targets; ++j) {
          bf += k.target_weight[j] * B(k.target[j]);
          cf += k.target_weight[j] * c(k.target[j]);
        }
        value = face_formal_solution(iu, bu, cu, bf, cf, k.distance);
      }
      F(f) += weights(q) * directions(q, normals_view(f)) * value;
      if (keep)
        Iface(q, f) = value;
    });
    Kokkos::fence();
    r.face_seconds += timer.seconds();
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
    Kokkos::View<int *> valid("rt_face_material_center", g.ids.size());
    auto hv = Kokkos::create_mirror_view(valid);
    for (size_t i = 0; i < g.ids.size(); ++i)
      hv(i) = material_center(g, g.coord(g.ids[i]));
    Kokkos::deep_copy(valid, hv);
    for (int d = 0; d < dimensions; ++d) {
      Kokkos::parallel_for("rt_face_flux_pack", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
        int f = face_at_node(i, d);
        own(i) = f >= 0 ? flux(f) : 0;
      });
      Kokkos::fence();
      divergence_exchange->all_view(own, d);
      auto hh = Kokkos::create_mirror_view(halo_flux);
      for (size_t i = 0; i < divergence_halo_ids.size(); ++i)
        hh(i) = divergence_exchange->halo.at(divergence_halo_ids[i]);
      Kokkos::deep_copy(halo_flux, hh);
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
    auto chi = m.chi;
    Kokkos::parallel_for("rt_mixed_heating", int(g.ids.size()), KOKKOS_LAMBDA(int i) {
      if (!valid(i))
        return;
      int p = addresses(i, 0), b = addresses(i, 1), n = addresses(i, 2);
      double c = chi(p, b, n), tau = c * hmax / .1;
      w(p, b, n) = Kokkos::exp(-tau * tau);
      Qrad(p, b, n) = mixed_heating(Qabs(p, b, n), Qface(p, b, n), c, hmax);
    });
    Kokkos::fence();
    r.messages += stencil_exchange->messages + divergence_exchange->messages - initial_messages;
    r.wait_seconds += stencil_exchange->wait_seconds + divergence_exchange->wait_seconds - initial_wait;
    r.face_seconds += timer.seconds();
  }
};
} // namespace map::rt::distributed
