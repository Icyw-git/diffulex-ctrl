#pragma once

#include <array>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "diffulex_ctrl/block_buffer.hpp"
#include "diffulex_ctrl/types.hpp"
#include "diffulex_ctrl/xxhash64.hpp"

namespace diffulex_ctrl {

class PageTable;

class RequestState {
 public:
  RequestState(ReqId id, std::vector<TokenId> tokens, SamplingParams params);

  void init_multi_block(const EngineConfig& config);

  ReqId id() const { return id_; }
  ReqStatus status() const { return status_; }
  const std::string& completion_reason() const { return completion_reason_; }

  int num_tokens() const { return static_cast<int>(token_ids_.size()); }
  TokenId token_at(int index) const { return token_ids_[index]; }
  int page_size() const { return page_size_; }
  int block_size() const { return block_size_; }
  int buffer_size() const { return buffer_size_; }
  int chunk_size() const { return block_size_ * buffer_size_; }
  int prefix_len() const { return prefix_len_; }
  int padded_prefix_len() const { return padded_prefix_len_; }
  int nfe() const { return nfe_; }
  int new_tokens() const { return new_tokens_; }
  int num_cached_tokens() const { return num_cached_tokens_; }
  const std::vector<PageId>& page_table() const { return page_table_; }
  const std::vector<bool>& page_cache_missed() const { return page_cache_missed_; }

  int num_pages() const;
  int num_pages_with_seq_len(int seq_len) const {
    return (seq_len + page_size_ - 1) / page_size_;
  }
  TokenPageView page(int index) const;

  int in_cache_len() const;
  int to_cache_len() const;
  int cache_len() const;
  int contiguous_in_cache_prefix_len() const {
    return contiguous_in_cache_blocks_ * block_size_;
  }
  int running_len() const;
  int valid_len() const;
  int running_seq_start() const;
  std::vector<TokenId> running_sequence() const;
  std::vector<int> running_positions() const;
  int block_page_index(const Block& block) const { return block.start / page_size_; }

  bool is_waiting() const { return status_ == ReqStatus::Waiting; }
  bool is_pending() const { return status_ == ReqStatus::Pending; }
  bool is_prefilling() const { return status_ == ReqStatus::Prefilling; }
  bool is_decoding() const { return status_ == ReqStatus::Decoding; }
  bool is_completed() const { return status_ == ReqStatus::Completed; }
  bool is_finished() const { return status_ == ReqStatus::Finished; }
  bool is_running_request() const { return is_prefilling() || is_decoding(); }
  bool is_preempted() const;

  bool eos_token_generated() const;
  bool max_new_tokens_reached() const;
  bool max_model_len_reached() const;
  bool max_nfe_reached() const;
  bool max_repetition_run_reached() const;
  bool is_truncated() const;
  bool last_block_finished() const;

  std::deque<Block>& blocks() { return blocks_; }
  const std::deque<Block>& blocks() const { return blocks_; }
  Block& block(BlockId block_id) { return blocks_[block_id.value]; }
  const Block& block(BlockId block_id) const { return blocks_[block_id.value]; }
  BlockBuffer& buffer() { return *buffer_; }
  const BlockBuffer& buffer() const { return *buffer_; }

  void make_pending();
  void step();
  void postprocess();
  void preempt();
  void apply_cached_prefix_pages();

  void reset_new_tokens() { new_tokens_ = 0; }
  void add_new_tokens(int count) { new_tokens_ += count; }
  void advance_nfe() { ++nfe_; }
  void update_auto_max_nfe();
  void force_deactivate(const std::string& reason);
  void finish() { status_ = ReqStatus::Finished; }

  void write_token(Block& block, int rel_idx, TokenId token);
  void on_block_token_rewrite(Block& block, TokenId old_token, TokenId new_token);

 private:
  friend class PageTable;

  void lazy_activate();
  void log_status();
  void set_status(Block& block, BlockStatus status);
  void append_block(Block block);
  void extend_block_tokens();
  void maybe_postprocess_prefix_blocks();
  void push_back_dummy_block();
  void set_terminal_context_block(Block* block);
  void deactivate(const std::string& reason);
  int repetition_run_length() const;
  int truncated_end() const;
  int mask_count_between(int start, int end) const;

  ReqId id_;
  ReqStatus status_ = ReqStatus::Waiting;
  std::vector<ReqStatus> status_history_;
  std::vector<TokenId> token_ids_;

  int page_size_ = 32;
  int block_size_ = 32;
  int buffer_size_ = 4;
  TokenId mask_token_id_ = 0;
  TokenId eos_token_id_ = -1;
  int max_model_len_ = 2048;
  int max_new_tokens_ = 512;
  std::optional<int> max_nfe_;
  std::optional<int> max_repetition_run_;
  bool ignore_eos_ = false;
  int auto_max_nfe_warmup_steps_ = 8;
  double auto_max_nfe_tpf_floor_ = 1.0;
  int auto_max_nfe_token_count_ = 0;
  std::optional<int> auto_max_nfe_value_;
  DecodingThresholds thresholds_;

  int prefix_len_ = 0;
  int padded_prefix_len_ = 0;
  bool padded_ = false;

  std::deque<Block> blocks_;
  std::unique_ptr<BlockBuffer> buffer_;
  std::array<int, kBlockStatusCount> status_counts_{};
  int contiguous_in_cache_blocks_ = 0;

  std::vector<PageId> page_table_;
  std::vector<bool> page_cache_missed_;
  int num_cached_tokens_ = 0;

  int new_tokens_ = 0;
  int nfe_ = 0;
  int resume_prefill_until_ = 0;
  int terminal_block_id_ = -1;
  std::string completion_reason_;
};

}  // namespace diffulex_ctrl
