#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace diffulex_ctrl {

using TokenId = std::int32_t;

struct ReqId {
  std::uint64_t value = 0;

  friend bool operator==(ReqId lhs, ReqId rhs) { return lhs.value == rhs.value; }
  friend bool operator!=(ReqId lhs, ReqId rhs) { return !(lhs == rhs); }
};

struct BlockId {
  std::int32_t value = -1;

  friend bool operator==(BlockId lhs, BlockId rhs) { return lhs.value == rhs.value; }
  friend bool operator!=(BlockId lhs, BlockId rhs) { return !(lhs == rhs); }
};

struct PageId {
  std::int32_t value = -1;

  friend bool operator==(PageId lhs, PageId rhs) { return lhs.value == rhs.value; }
  friend bool operator!=(PageId lhs, PageId rhs) { return !(lhs == rhs); }
};

enum class BlockType : std::uint8_t {
  InContext,
  LastInContext,
  OutOfContext,
};

enum class BlockStatus : std::uint8_t {
  Dummy,
  Active,
  ToCache,
  InCache,
};

enum class ReqStatus : std::uint8_t {
  Waiting,
  Pending,
  Prefilling,
  Decoding,
  Completed,
  Finished,
};

constexpr int kBlockStatusCount = 4;

inline int status_index(BlockStatus status) {
  return static_cast<int>(status);
}

inline bool is_running(ReqStatus status) {
  return status == ReqStatus::Prefilling || status == ReqStatus::Decoding;
}

inline bool is_cached(BlockStatus status) {
  return status == BlockStatus::ToCache || status == BlockStatus::InCache;
}

inline std::string_view to_string(ReqStatus status) {
  switch (status) {
    case ReqStatus::Waiting:
      return "WAITING";
    case ReqStatus::Pending:
      return "PENDING";
    case ReqStatus::Prefilling:
      return "PREFILLING";
    case ReqStatus::Decoding:
      return "DECODING";
    case ReqStatus::Completed:
      return "COMPLETED";
    case ReqStatus::Finished:
      return "FINISHED";
  }
  return "UNKNOWN";
}

inline std::string_view to_string(BlockStatus status) {
  switch (status) {
    case BlockStatus::Dummy:
      return "DUMMY";
    case BlockStatus::Active:
      return "ACTIVE";
    case BlockStatus::ToCache:
      return "TO_CACHE";
    case BlockStatus::InCache:
      return "IN_CACHE";
  }
  return "UNKNOWN";
}

inline std::string_view to_string(BlockType type) {
  switch (type) {
    case BlockType::InContext:
      return "IN_CONTEXT";
    case BlockType::LastInContext:
      return "LAST_IN_CONTEXT";
    case BlockType::OutOfContext:
      return "OUT_OF_CONTEXT";
  }
  return "UNKNOWN";
}

struct DecodingThresholds {
  double add_block_threshold = 0.5;
  double semi_complete_threshold = 0.5;
  double accept_threshold = 0.5;
  double edit_threshold = 0.0;
  double remask_threshold = 0.4;
  double token_stability_threshold = 0.0;
};

struct EngineConfig {
  int block_size = 32;
  int buffer_size = 4;
  int page_size = 32;
  int num_pages = 0;
  int host_slots = 0;
  bool enable_prefix_caching = true;
  TokenId mask_token_id = 151666;
  TokenId eos_token_id = -1;
  int max_model_len = 2048;
  int max_num_reqs = 128;
  int max_num_batched_tokens = 4096;
  int auto_max_nfe_warmup_steps = 8;
  double auto_max_nfe_tpf_floor = 1.0;
  DecodingThresholds thresholds;
};

struct SamplingParams {
  double temperature = 1.0;
  int max_tokens = 512;
  std::optional<int> max_nfe;
  std::optional<int> max_repetition_run;
  bool ignore_eos = false;
};

}  // namespace diffulex_ctrl
