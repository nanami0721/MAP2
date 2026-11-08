#include "io/sha256.hpp"
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::ifstream f(argv[1]);
  nlohmann::json j;
  f >> j;
  auto s = j.dump();
  std::cout << s << "\n" << map::hash_text(s) << "\n";
}
