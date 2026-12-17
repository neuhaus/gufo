#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_VERBS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_VERBS_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/communicator.hpp"

namespace gufo::models::qwen4exp::rocm {

struct IbrverbsConfig {
  std::uint32_t rank{0};
  std::uint32_t world_size{2};
  /// TCP bootstrap address used by rank 1. Rank 0 binds to all interfaces.
  std::string bootstrap_host;
  std::uint16_t bootstrap_port{18515};
  /// HIP device index.
  std::uint32_t device_index{0};
  /// Comma-separated RDMA device names; empty selects the host's only one.
  std::string rdma_device;
  std::uint32_t rdma_port{1};
  /// GID table index; unset uses 0 on InfiniBand and, on RoCE, the port's
  /// RoCE v2 GID (see SelectRoceV2Gid).
  std::optional<std::uint32_t> gid_index;
  /// For multiple comma-separated devices, one index per device in list
  /// order, or empty for automatic selection. Leave gid_index unset.
  std::vector<std::uint8_t> gid_indices{};
};

/// Creates a two-rank RC communicator over native InfiniBand or RoCE v2; both
/// ends of each rail must use the same link layer. Each exchange uses one
/// rail, writing a header and partial into a host window or sending the
/// partial into a posted GPU window. The bootstrap socket stays open to
/// detect a lost peer. Overlapped exchanges run on a background thread.
/// Callers bind the same control scope before model execution. Every
/// collective carries and validates its operation ordinal.
[[nodiscard]] std::shared_ptr<Communicator> CreateIbrverbsCommunicator(
    const IbrverbsConfig& config, std::string* error_msg);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_VERBS_HPP_
