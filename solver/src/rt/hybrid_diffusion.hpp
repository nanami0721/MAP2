#pragma once
#include "rt/distributed.hpp"
#include "rt/hybrid_flux_admission.hpp"

namespace map::rt::distributed {
struct DiffusionSample {
  double T, C, chi, dlog_chi_dlogT;
};
struct DiffusionFace {
  double flux, response;
};

// Two half-cell resistances in series, with T^4 as the diffused variable.
// response is the sum of absolute face derivatives with respect to the
// two volumetric gas energies. Density remains fixed in the thermal step.
KOKKOS_INLINE_FUNCTION DiffusionFace diffusion_face(
    DiffusionSample left, DiffusionSample right, double dx) {
  const double sum = left.chi + right.chi;
  const double factor = 8 * sigma_sb / (3 * dx * sum);
  const double a = left.T * left.T, b = right.T * right.T;
  const double jump = (b - a) * (a + b);
  const double flux = -factor * jump;
  const double dl = (4 * factor * a * a - flux * left.chi / sum *
                     left.dlog_chi_dlogT) / (left.C * left.T);
  const double dr = (-4 * factor * b * b - flux * right.chi / sum *
                     right.dlog_chi_dlogT) / (right.C * right.T);
  return {flux, Kokkos::abs(dl) + Kokkos::abs(dr)};
}

struct HybridCell {
  double T = 0, rho = 0, capacity = 0;
  double absorption = 0, transport = 0, transport_slope = 0;
  KOKKOS_INLINE_FUNCTION double B() const {
    const double T2 = T * T;
    return sigma_sb / pi * T2 * T2;
  }
  KOKKOS_INLINE_FUNCTION DiffusionSample diffusion() const {
    return {T, capacity, transport, transport_slope};
  }
};

struct HybridFaceRecord {
  int axis = 0, left = 0, right = 0;
  int sc = -1, cut_column = -1;
  double weight = 0, outward_area = 0;
  bool material_neighbors = false;
};

enum class HybridMatchFault { none, weak_pass, strong, weak_jump, weak_heating };
struct HybridMatchInjection {
  HybridMatchFault fault = HybridMatchFault::none;
  int axis = -1;
  Id anchor = -1;
};

struct HybridSlabNode {
  int full = -1, column = 0;
  int a[3]{};
  int plus[3]{}, minus[3]{};
  int boundary = 0, cut_audit = -1;
};

inline std::vector<int> slab_parent_owners(const Geometry &g, int cut_cells, int slab_block_height) {
  const int z = dimensions - 1;
  const int horizontal_blocks = int(g.blocks.size()) / g.nb[z];
  std::vector<int> owners;
  // Slab blocks tile the remaining cells and never straddle a parent block.
  for (int layer = cut_cells; layer < g.shape[z]; layer += slab_block_height) {
    const int first_parent = (layer / g.block_shape[z]) * horizontal_blocks;
    for (int h = 0; h < horizontal_blocks; ++h)
      owners.push_back(g.blocks[first_parent + h].owner);
  }
  return owners;
}

inline int horizontal_column(const Geometry &g, const std::array<int, 3> &v) {
  if constexpr (dimensions == 1)
    return 0;
  if constexpr (dimensions == 2)
    return v[0];
  return v[0] + v[1] * g.n[0];
}

inline double overlap_weight(double i, int cut, int end) {
  const double u = std::clamp((i - cut) / (end - cut), 0., 1.);
  return u * u * (3 - 2 * u);
}

inline std::array<int, 3> adjacent(const Geometry &g, std::array<int, 3> v,
                                    int d, int offset) {
  v[d] += offset;
  if (g.periodic[d])
    v[d] = (v[d] + g.n[d]) % g.n[d];
  return v;
}

// Existing RT exchange owns the communication descriptors. Geometry is frozen
// over a run. Each exchange stages remote packet data only.
class HybridHalo {
  std::vector<Id> ids;
  std::map<Id, int> lookup;
  std::unique_ptr<Exchange> exchange;
public:
  HybridHalo(const Geometry &g, const std::set<Id> &need)
      : exchange(std::make_unique<Exchange>(g, need)) {
    lookup = g.local_index;
    for (const auto &rank : exchange->receive)
      for (Id id : rank) {
        lookup.emplace(id, static_cast<int>(g.ids.size() + ids.size()));
        ids.push_back(id);
      }
  }
  int at(Id id) const { return lookup.at(id); }
  size_t size() const { return lookup.size(); }
  Kokkos::View<double *> pull(Kokkos::View<double *> own, int epoch) {
    exchange->all_view(own, epoch);
    Kokkos::View<double *> remote("hybrid_received_scalar", ids.size());
    auto host = Kokkos::create_mirror_view(remote);
    for (size_t i = 0; i < ids.size(); ++i)
      host(i) = exchange->halo.at(ids[i]);
    Kokkos::deep_copy(remote, host);
    return remote;
  }
};
} // namespace map::rt::distributed
