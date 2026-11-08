#include "core/config.hpp"
#include <iostream>
// Exercise the shared parser and direct construction; expected default is
// supplied independently by the backend-specific validation invocation.
int main(int argc, char **argv) {
  try {
    if (argc != 4) return 2;
    const int expected_default = std::stoi(argv[1]);
    const int expected_parsed = std::stoi(argv[3]);
    if (map::Config{}.packs != expected_default)
      throw std::runtime_error("direct Config default mismatch");
    const auto c = map::read_config(argv[2]);
    if (c.packs != expected_parsed)
      throw std::runtime_error("parsed Pack count mismatch");
    std::cout << "CONFIG PASS backend=" << Kokkos::DefaultExecutionSpace::name()
              << " direct_default=" << map::Config{}.packs
              << " physics=" << c.physics << " packs=" << c.packs << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "CONFIG ERROR " << e.what() << '\n';
    return 1;
  }
}
