#pragma once
#include <iostream>
#include <mpi.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef MAP_DEVICE_CUDA
#include <cuda_runtime_api.h>
#endif
namespace map {
struct Binding {
  int ordinal = -1, local_rank = 0, local_size = 1;
  std::string physical = "cpu", visible = "cpu", mode = "auto", pci = "cpu";
};
inline Binding bind(MPI_Comm node, int requested, const std::string &mode,
                    bool allow_sharing = false) {
  Binding b;
  b.mode = mode;
  MPI_Comm_rank(node, &b.local_rank);
  MPI_Comm_size(node, &b.local_size);
#ifdef MAP_DEVICE_CUDA
  b.visible.clear();
  int count = 0;
  int failed = cudaGetDeviceCount(&count) != cudaSuccess || count == 0;
  std::vector<std::string> identities(count), pci_identities(count);
  for (int d = 0; d < count; ++d) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) {
      failed = 1;
      continue;
    }
    std::ostringstream s;
    s << "GPU-";
    static const char *hex = "0123456789abcdef";
    for (int k = 0; k < 16; ++k) {
      if (k == 4 || k == 6 || k == 8 || k == 10)
        s << '-';
      unsigned char x = prop.uuid.bytes[k];
      s << hex[x >> 4] << hex[x & 15];
    }
    identities[d] = s.str();
    std::ostringstream pci;
    pci << std::hex << prop.pciDomainID << ":" << prop.pciBusID << ":"
        << prop.pciDeviceID;
    pci_identities[d] = pci.str();
  }
  for (auto &id : identities)
    b.visible += id + ",";
  char vis[2048] = {};
  if (b.visible.size() >= sizeof(vis))
    failed = 1;
  else
    std::copy(b.visible.begin(), b.visible.end(), vis);
  std::vector<char> allvis(b.local_size * sizeof(vis));
  MPI_Allgather(vis, sizeof(vis), MPI_CHAR, allvis.data(), sizeof(vis),
                MPI_CHAR, node);
  bool common = true;
  for (int r = 1; r < b.local_size; ++r)
    common &= std::string(allvis.data() + r * sizeof(vis)) ==
              std::string(allvis.data());
  if (requested >= 0) {
    b.ordinal = requested;
    b.mode = "explicit";
  } else if (mode == "isolated" || (mode == "auto" && count == 1)) {
    b.ordinal = 0;
    b.mode = "isolated";
    if (count != 1)
      failed = 1;
  } else if (mode == "shared-visible" || (mode == "auto" && common)) {
    b.ordinal = b.local_rank;
    b.mode = "shared-visible";
    if (!common)
      failed = 1;
  } else
    failed = 1;
  if (b.ordinal < 0 || b.ordinal >= count)
    failed = 1;
  else {
    b.physical = identities[b.ordinal];
    b.pci = pci_identities[b.ordinal];
    if (b.physical.empty())
      failed = 1;
  }
  char id[128] = {};
  std::copy(b.physical.begin(), b.physical.end(), id);
  std::vector<char> ids(b.local_size * sizeof(id));
  MPI_Allgather(id, sizeof(id), MPI_CHAR, ids.data(), sizeof(id), MPI_CHAR,
                node);
  char pci[64] = {};
  std::copy(b.pci.begin(), b.pci.end(), pci);
  std::vector<char> pcis(b.local_size * sizeof(pci));
  MPI_Allgather(pci, sizeof(pci), MPI_CHAR, pcis.data(), sizeof(pci), MPI_CHAR,
                node);
  int duplicate = 0;
  if (!allow_sharing)
    for (int r = 0; r < b.local_size; ++r)
      for (int s = r + 1; s < b.local_size; ++s) {
        auto a = std::string(ids.data() + r * sizeof(id)),
             z = std::string(ids.data() + s * sizeof(id));
        auto pa = std::string(pcis.data() + r * sizeof(pci)),
             pz = std::string(pcis.data() + s * sizeof(pci));
        // UUID distinguishes devices; shared PCI parent also rejects partition
        // aliases.
        if (!a.empty() && a != "cpu" &&
            ((a == z) || (!pa.empty() && pa != "cpu" && pa == pz))) {
          duplicate = 1;
          failed = 1;
        }
      }
  int any = 0, any_duplicate = 0;
  MPI_Allreduce(&failed, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&duplicate, &any_duplicate, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  if (any_duplicate)
    throw std::runtime_error(
        "device binding rejected: duplicate physical GPU UUID or PCI parent");
  if (any)
    throw std::runtime_error(
        "device binding rejected: invalid ordinal, ambiguous visibility, or "
        "unavailable GPU identity");
  if (cudaSetDevice(b.ordinal) != cudaSuccess)
    throw std::runtime_error("cudaSetDevice failed");
#else
  (void)requested;
  (void)allow_sharing;
#endif
  return b;
}
} // namespace map
