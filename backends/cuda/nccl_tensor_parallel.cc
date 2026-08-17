#include "aicraft/nccl_tensor_parallel.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <memory>
#include <string>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace aicraft {
namespace {
using NcclResult = int;
using NcclComm = void*;
constexpr NcclResult kNcclSuccess = 0;
constexpr int kNcclFloat32 = 7;
constexpr int kNcclFloat16 = 6;
constexpr int kNcclSum = 0;

class DynamicLibrary {
 public:
  DynamicLibrary() {
#ifdef _WIN32
    handle_ = LoadLibraryA("nccl.dll");
#else
    handle_ = dlopen("libnccl.so", RTLD_NOW | RTLD_LOCAL);
    if (!handle_) handle_ = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!handle_) throw std::runtime_error("NCCL runtime library was not found; install NCCL and expose it on the library path");
  }
  ~DynamicLibrary() {
#ifdef _WIN32
    if (handle_) FreeLibrary(static_cast<HMODULE>(handle_));
#else
    if (handle_) dlclose(handle_);
#endif
  }
  template <typename T> T symbol(const char* name) const {
#ifdef _WIN32
    auto value = reinterpret_cast<T>(GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
    auto value = reinterpret_cast<T>(dlsym(handle_, name));
#endif
    if (!value) throw std::runtime_error(std::string("NCCL symbol is missing: ") + name);
    return value;
  }
 private:
  void* handle_ = nullptr;
};

void check_cuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}
}  // namespace

struct NcclTensorParallelCommunicator::State {
  explicit State(std::vector<int32_t> ids) : device_ids(std::move(ids)) {
    std::unordered_set<int32_t> seen;
    int count = 0;
    check_cuda(cudaGetDeviceCount(&count), "query CUDA device count");
    if (device_ids.empty()) throw std::invalid_argument("NCCL tensor parallel requires at least one device");
    for (int32_t id : device_ids) {
      if (id < 0 || id >= count || !seen.insert(id).second)
        throw std::invalid_argument("NCCL tensor parallel device IDs must be unique available CUDA devices");
    }
    library = std::make_unique<DynamicLibrary>();
    comm_init_all = library->symbol<CommInitAll>("ncclCommInitAll");
    all_reduce = library->symbol<AllReduce>("ncclAllReduce");
    group_start = library->symbol<Group>("ncclGroupStart");
    group_end = library->symbol<Group>("ncclGroupEnd");
    comm_destroy = library->symbol<CommDestroy>("ncclCommDestroy");
    error_string = library->symbol<ErrorString>("ncclGetErrorString");
    communicators.resize(device_ids.size(), nullptr);
    check_nccl(comm_init_all(communicators.data(), static_cast<int>(device_ids.size()), device_ids.data()), "ncclCommInitAll");
  }
  ~State() {
    for (size_t rank = 0; rank < communicators.size(); ++rank) {
      if (communicators[rank]) {
        cudaSetDevice(device_ids[rank]);
        comm_destroy(communicators[rank]);
      }
    }
  }
  using CommInitAll = NcclResult (*)(NcclComm*, int, const int*);
  using AllReduce = NcclResult (*)(const void*, void*, size_t, int, int, NcclComm, cudaStream_t);
  using Group = NcclResult (*)();
  using CommDestroy = NcclResult (*)(NcclComm);
  using ErrorString = const char* (*)(NcclResult);
  void check_nccl(NcclResult result, const char* action) const {
    if (result != kNcclSuccess)
      throw std::runtime_error(std::string(action) + ": " + (error_string ? error_string(result) : "NCCL error"));
  }
  std::unique_ptr<DynamicLibrary> library;
  std::vector<int32_t> device_ids;
  std::vector<NcclComm> communicators;
  CommInitAll comm_init_all = nullptr;
  AllReduce all_reduce = nullptr;
  Group group_start = nullptr;
  Group group_end = nullptr;
  CommDestroy comm_destroy = nullptr;
  ErrorString error_string = nullptr;
};

NcclTensorParallelCommunicator::NcclTensorParallelCommunicator(std::vector<int32_t> device_ids)
    : state_(std::make_unique<State>(std::move(device_ids))) {}
NcclTensorParallelCommunicator::~NcclTensorParallelCommunicator() = default;
int32_t NcclTensorParallelCommunicator::world_size() const noexcept { return static_cast<int32_t>(state_->device_ids.size()); }
const std::vector<int32_t>& NcclTensorParallelCommunicator::device_ids() const noexcept { return state_->device_ids; }

void NcclTensorParallelCommunicator::all_reduce_sum_fp32(
    const std::vector<float*>& buffers, size_t elements, const std::vector<void*>& streams) {
  std::vector<void*> raw(buffers.begin(), buffers.end());
  all_reduce_sum(raw, elements, streams, kNcclFloat32);
}

void NcclTensorParallelCommunicator::all_reduce_sum_fp16(
    const std::vector<uint16_t*>& buffers, size_t elements, const std::vector<void*>& streams) {
  std::vector<void*> raw(buffers.begin(), buffers.end());
  all_reduce_sum(raw, elements, streams, kNcclFloat16);
}

void NcclTensorParallelCommunicator::all_reduce_sum(
    const std::vector<void*>& buffers, size_t elements, const std::vector<void*>& streams, int nccl_data_type) {
  if (elements == 0 || buffers.size() != state_->communicators.size() || streams.size() != buffers.size())
    throw std::invalid_argument("NCCL all-reduce requires one non-empty buffer and stream per rank");
  state_->check_nccl(state_->group_start(), "ncclGroupStart");
  bool group_open = true;
  try {
    for (size_t rank = 0; rank < buffers.size(); ++rank) {
      if (!buffers[rank]) throw std::invalid_argument("NCCL all-reduce device buffer is null");
      check_cuda(cudaSetDevice(state_->device_ids[rank]), "select NCCL rank device");
      state_->check_nccl(state_->all_reduce(buffers[rank], buffers[rank], elements, nccl_data_type, kNcclSum,
                                            state_->communicators[rank], static_cast<cudaStream_t>(streams[rank])),
                         "ncclAllReduce");
    }
    const NcclResult end_result = state_->group_end();
    group_open = false;
    state_->check_nccl(end_result, "ncclGroupEnd");
  } catch (...) {
    if (group_open) state_->group_end();
    throw;
  }
}
}  // namespace aicraft
