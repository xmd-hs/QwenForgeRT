#pragma once
#include "aicraft/backend/backend.h"
#include <memory>
namespace aicraft { std::unique_ptr<Backend> create_cuda_backend(); }
