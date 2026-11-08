#pragma once
#include "core/dimensions.hpp"
#include <Kokkos_Core.hpp>
#include <cstdint>
#include <vector>
namespace map {
constexpr int NG = 2, NV = 5;
using Cell = Kokkos::View<double *****, Kokkos::LayoutRight>;
template <int D> struct FieldAccessor {
  Cell a;
  KOKKOS_INLINE_FUNCTION double &operator()(int b, int v, int k, int j,
                                            int i) const {
    return a(b, v, Dimensions<D>::active(2) ? k + NG : 0,
             Dimensions<D>::active(1) ? j + NG : 0, i + NG);
  }
  KOKKOS_INLINE_FUNCTION double &operator()(int b, int v, int j, int i) const {
    static_assert(D == 2, "2D convenience only");
    return (*this)(b, v, 0, j, i);
  }
};
using Accessor = FieldAccessor<Dim::ndim>;
struct Block {
  uint64_t id;
  int ix, iy, owner, pack, slot;
  int iz = 0;
};
struct Pack {
  std::vector<Block> blocks;
  Cell un, us, uc, w, fx, fy, slopes;
  Kokkos::View<int **> starts;
  uint64_t epoch = 1;
  Pack(std::vector<Block> bs, int nx, int ny, int bx, int by)
      : blocks(std::move(bs)) {
    int n = blocks.size();
    un = Cell("U_n", n, NV, 1, ny + 2 * NG, nx + 2 * NG);
    us = Cell("U_s", n, NV, 1, ny + 2 * NG, nx + 2 * NG);
    uc = Cell("U_c", n, NV, 1, ny + 2 * NG, nx + 2 * NG);
    w = Cell("W", n, NV, 1, ny + 2 * NG, nx + 2 * NG);
    slopes = Cell("MC_slopes", n, NV, 1, ny + 2 * NG, nx + 2 * NG);
    fx = Cell("Fx", n, NV, 1, ny, nx + 1);
    fy = Cell("Fy", n, NV, 1, ny + 1, nx);
    starts = Kokkos::View<int **>("global_start", n, 2);
    auto h = Kokkos::create_mirror_view(starts);
    for (int s = 0; s < n; ++s) {
      h(s, 0) = blocks[s].ix * bx;
      h(s, 1) = blocks[s].iy * by;
    }
    Kokkos::deep_copy(starts, h);
  }
};
} // namespace map
