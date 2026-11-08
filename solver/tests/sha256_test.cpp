#include "io/sha256.hpp"
#include <iostream>
int main() {
  if (map::hash_text("") !=
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ||
      map::hash_text("abc") !=
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" ||
      map::hash_text(std::string(1000000, 'a')) !=
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")
    return 1;
  std::cout << "SHA256 known vectors PASS\n";
}
