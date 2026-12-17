#ifndef GUFO_SERVING_TEXT_TP_SERVE_HPP_
#define GUFO_SERVING_TEXT_TP_SERVE_HPP_

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/serving/text/inference_backend.hpp"

namespace gufo::server {

/// The `--tp-*` options of `gufo serve llm`: TP2 paired inference.
struct TpServeOptions {
  std::uint32_t tp_rank = 0;
  std::uint32_t tp_world_size = 1;
  std::uint32_t tp_device = 0;
  std::string tp_rdma_device;
  std::uint32_t tp_rdma_port = 1;
  std::vector<std::uint8_t> tp_gid_indices;
  std::uint32_t tp_bootstrap_port = 18515;
  std::uint32_t tp_control_port = 18516;
  std::string tp_bootstrap_host;
  std::string tp_control_token;

  [[nodiscard]] bool IsTp() const noexcept { return tp_world_size == 2; }
  [[nodiscard]] bool IsRankZero() const noexcept {
    return tp_world_size == 2 && tp_rank == 0;
  }
  [[nodiscard]] bool IsRankOne() const noexcept {
    return tp_world_size == 2 && tp_rank == 1;
  }
};

/// Validates TP2 CLI options, installs rank-1 signal handlers, establishes the
/// TP2 worker control channel when `--tp-world-size 2`, and fills `out`. On
/// error writes a diagnostic to stderr, sets `exit_code`, and returns false.
[[nodiscard]] bool PrepareTpConfig(const TpServeOptions& opts,
                                   TextTpConfig* out, int* exit_code);

/// Pre-warms rank 1's peer-store disk directory into the page cache while the
/// model loads; stops and joins in `Stop()` or on destruction.
class TpPeerStoreWarmer {
public:
  TpPeerStoreWarmer(const TpServeOptions& opts,
                    const std::filesystem::path& cache_disk_directory,
                    std::size_t cache_disk_bytes);
  ~TpPeerStoreWarmer();

  TpPeerStoreWarmer(const TpPeerStoreWarmer&) = delete;
  TpPeerStoreWarmer& operator=(const TpPeerStoreWarmer&) = delete;

  void Stop();

private:
#if defined(GUFO_HAS_TP2_CONTROL)
  std::jthread thread_;
#endif
};

/// If `opts` selects rank 1 of a TP2 pair, runs the worker loop until the
/// control channel closes and returns true with `exit_code = 0` (or exits
/// directly after flushing the peer store on worker failure).
[[nodiscard]] bool RunTpWorkerIfRankOne(const TpServeOptions& opts,
                                        InferenceBackend& backend,
                                        int* exit_code);

/// Watches `backend->tp_failure()` on rank 0 while the HTTP server runs and
/// exits the process if the peer or RDMA link is lost.
class TpPairWatch {
public:
  explicit TpPairWatch(std::shared_ptr<InferenceBackend> backend);
  ~TpPairWatch();

  TpPairWatch(const TpPairWatch&) = delete;
  TpPairWatch& operator=(const TpPairWatch&) = delete;

  void Stop();

private:
  std::atomic<bool> serving_{true};
  std::thread thread_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_TP_SERVE_HPP_
