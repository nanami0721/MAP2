#pragma once
#include "core/config.hpp"
#include "field/store.hpp"
#include <mpi.h>
namespace map {
struct Mesh {
  Config c;
  int rank, size, nbx, nby;
  std::vector<Block> all;
  std::vector<Pack> packs;
  uint64_t epoch = 1;
  explicit Mesh(Config config, bool allocate_packs = true)
      : c(std::move(config)) {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    nbx = c.nx / c.bx;
    nby = c.ny / c.by;
    std::vector<int> counts(size, 0);
    std::vector<std::vector<Block>> groups(c.packs);
    for (int y = 0; y < nby; ++y)
      for (int x = 0; x < nbx; ++x) {
        int id = x + nbx * y;
        // Balanced contiguous global-ID ranges preserve identity and minimize
        // cross-rank faces; ranks beyond the number of blocks remain empty.
        int total = nbx * nby, base = total / size, extra = total % size;
        int split = (base + 1) * extra;
        int owner = id < split ? id / (base + 1) : extra + (id - split) / base;
        int local = counts[owner]++;
        Block b{uint64_t(id), x, y, owner, local % c.packs, local / c.packs};
        all.push_back(b);
        if (owner == rank)
          groups[b.pack].push_back(b);
      }
    if (allocate_packs)
      for (auto &g : groups)
        packs.emplace_back(g, c.bx, c.by, c.bx, c.by);
  }
  int neighbor(const Block &b, int axis, int side) const {
    int x = b.ix, y = b.iy;
    int delta = side ? 1 : -1;
    if (axis == 0)
      x += delta;
    else
      y += delta;
    bool periodic = (axis == 0 ? c.bcx : c.bcy) == "periodic";
    if (x < 0 || x >= nbx || y < 0 || y >= nby) {
      if (!periodic)
        return -1;
      x = (x + nbx) % nbx;
      y = (y + nby) % nby;
    }
    return x + nbx * y;
  }
};
} // namespace map
