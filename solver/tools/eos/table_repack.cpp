#include "eos/table_file.hpp"
#include <iostream>
// Serialization-only migration: preserve every numerical array bit for bit.
int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::runtime_error("usage: eos_table_repack INPUT OUTPUT");
    auto a = map::table_file::read_arrays(argv[1]);
    map::table_file::Handle f(H5Fopen(argv[1], H5F_ACC_RDONLY, H5P_DEFAULT),
                              H5Fclose);
    std::vector<unsigned short> reasons(a.valid.size());
    map::table_file::read(f, "mask_reason_flags", {a.rho.size(), a.T.size()},
                          H5T_NATIVE_USHORT, reasons.data());
    a.meta.erase("generation_seconds");
    a.meta.erase("generator_threads");
    map::table_file::write_table(argv[2], a.meta, a.rho, a.T, a.fields, a.valid,
                                 reasons);
    std::cout << "repacked " << a.rho.size() << " " << a.T.size() << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
