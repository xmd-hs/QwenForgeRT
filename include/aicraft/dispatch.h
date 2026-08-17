#pragma once
#include "aicraft/backend/backend.h"
#include <string>
namespace aicraft {
struct DispatchPlan { std::string backend; std::string op; bool fallback = false; };
struct TensorSpec { int32_t dtype = 0; int32_t device = 0; int32_t ndim = 0; int64_t last_dim = 0; bool contiguous = true; };
inline DispatchPlan choose_backend(const Backend& b, std::string_view op, int32_t dtype) {
  if (b.supports(op, dtype)) return {std::string(b.name()), std::string(op), false};
  return {"reference", std::string(op), true};
}
inline DispatchPlan choose_backend(const Backend& b, std::string_view op, const TensorSpec& s) {
  if (s.device != 0 || !s.contiguous || s.last_dim <= 0) return {"reference", std::string(op), true};
  if (b.supports(op, s.dtype)) return {std::string(b.name()), std::string(op), false};
  return {"reference", std::string(op), true};
}
}
