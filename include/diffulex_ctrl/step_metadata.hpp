#pragma once

#include <cstdint>
#include <vector>

#include "diffulex_ctrl/request_state.hpp"

namespace diffulex_ctrl {

// Flattened single-step inputs. Field layout follows
// DiffulexMultiBlockModelRunner.prepare_chunked_prefill_multi_block().
struct StepMetadata {
  std::vector<TokenId> input_ids;
  std::vector<int> positions;
  std::vector<int> cu_seqlens_q;
  std::vector<int> cu_seqlens_k;
  std::vector<int> valid_slices;
  std::vector<int> slot_mapping;
  std::vector<int> context_lens;
  std::vector<int> status_table;
  std::vector<int> prefix_lens;
  std::vector<int> padded_prefix_lens;
  // Row-major [num_reqs, page_table_cols], padded with -1.
  std::vector<std::int32_t> page_tables;
  int page_table_cols = 0;
  std::vector<std::uint8_t> is_prefill;

  int max_seqlen_q = 0;
  int max_seqlen_k = 0;
  bool need_kv_cache_store = false;

  int num_tokens() const { return static_cast<int>(input_ids.size()); }
  int num_reqs() const { return static_cast<int>(context_lens.size()); }
};

// Call after RequestState::step(), matching the engine execution order.
StepMetadata build_step_metadata(const std::vector<RequestState*>& reqs);

}  // namespace diffulex_ctrl
