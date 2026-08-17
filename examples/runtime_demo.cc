#include "aicraft/backend/backend.h"
#include "aicraft/version.h"
#include <iostream>

int main() {
  std::cout << "AICraft " << aicraft_version() << " runtime ABI is ready; load CUDA/Triton plugins here.\n";
  return 0;
}
