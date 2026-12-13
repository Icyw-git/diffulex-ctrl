#include "diffulex_ctrl/request_state.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace diffulex_ctrl {

RequestState::RequestState(ReqId id, std::vector<TokenId> tokens, SamplingParams params)
    : id_(id),
      token_ids_(std::move(tokens)),
      max_new_tokens_(params.max_tokens),
      max_nfe_(params.max_nfe),
      max_repetition_run_(params.max_repetition_run),
      ignore_eos_(params.ignore_eos) {}

void RequestState::init_multi_block(const EngineConfig& config) {
  page_size_ = config.page_size;
  block_size_ = config.block_size;
  buffer_size_ = config.buffer_size;
  mask_token_id_ = config.mask_token_id;
  eos_token_id_ = config.eos_token_id;
  max_model_len_ = config.max_model_len;
  auto_max_nfe_warmup_steps_ = config.auto_max_nfe_warmup_steps;
  auto_max_nfe_tpf_floor_ = config.auto_max_nfe_tpf_floor;
  thresholds_ = config.thresholds;

  status_history_.clear();
  status_history_.push_back(status_);
  if (max_model_len_reached()) {
    force_deactivate("max_model_len_reached");
    return;
  }

  prefix_len_ = num_tokens();
  if (prefix_len_ % block_size_ != 0) {
    const int padding = block_size_ - prefix_len_ % block_size_;
    token_ids_.insert(token_ids_.end(), padding, mask_token_id_);
    padded_prefix_len_ = prefix_len_ + padding;
    padded_ = true;
  } else {
    padded_prefix_len_ = prefix_len_;
  }

  const int prefix_blocks = padded_prefix_len_ / block_size_;
  for (int i = 0; i < prefix_blocks; ++i) {
    Block block;
    block.id = BlockId{i};
    block.start = i * block_size_;
    block.end = block.start + block_size_;
    block.block_size = block_size_;
    block.editable_start = (padded_ && i == prefix_blocks - 1) ? prefix_len_ - block.start : 0;
    block.mask_count = mask_count_between(block.start, block.end);
    block.status = block.is_complete() ? BlockStatus::ToCache : BlockStatus::Active;
    block.commit_ready = block.is_complete();
    append_block(std::move(block));
  }

  const int dummy_blocks = padded_ ? buffer_size_ - 1 : buffer_size_;
  for (int i = 0; i < dummy_blocks; ++i) {
    const int block_id = static_cast<int>(blocks_.size());
    extend_block_tokens();
    Block block;
    block.id = BlockId{block_id};
    block.start = block_id * block_size_;
    block.end = block.start + block_size_;
    block.block_size = block_size_;
    block.status = BlockStatus::Dummy;
    block.mask_count = block_size_;
    append_block(std::move(block));
  }

  std::vector<Block*> window;
  window.reserve(buffer_size_);
  for (int i = static_cast<int>(blocks_.size()) - buffer_size_;
       i < static_cast<int>(blocks_.size()); ++i) {
    window.push_back(&blocks_[i]);
  }
  buffer_ = std::make_unique<BlockBuffer>(buffer_size_, window);
}

int RequestState::num_pages() const {
  return num_pages_with_seq_len(to_cache_len());
}

TokenPageView RequestState::page(int index) const {
  const int offset = index * page_size_;
  const int size = std::min(page_size_, num_tokens() - offset);
  return TokenPageView{token_ids_.data() + offset, size};
}

int RequestState::in_cache_len() const {
  return status_counts_[status_index(BlockStatus::InCache)] * block_size_;
}

int RequestState::to_cache_len() const {
  if (is_prefilling() || is_pending() || is_waiting()) {
    return status_counts_[status_index(BlockStatus::ToCache)] * block_size_;
  }
  if (is_decoding() || is_preempted()) {
    return buffer_->count(BlockStatus::ToCache) * block_size_;
  }
  return 0;
}

int RequestState::cache_len() const {
  return (status_counts_[status_index(BlockStatus::ToCache)] +
          status_counts_[status_index(BlockStatus::InCache)]) *
         block_size_;
}

int RequestState::running_len() const {
  if (is_prefilling()) {
    if (resume_prefill_until_ > 0) {
      return resume_prefill_until_;
    }
    return padded_ ? (padded_prefix_len_ - block_size_) + buffer_->num_valid() * block_size_
                   : prefix_len_;
  }
  if (is_pending() || is_waiting()) {
    int length = (padded_prefix_len_ - block_size_) + buffer_->num_valid() * block_size_;
    if (buffer_->first_running_block()->should_add_block(thresholds_)) {
      length += block_size_;
    }
    return padded_ ? length : prefix_len_ + block_size_;
  }
  if (is_decoding()) {
    return buffer_size_ * block_size_;
  }
  return 0;
}

int RequestState::running_seq_start() const {
  if (is_decoding()) {
    return buffer_->first_running_block()->start;
  }
  return 0;
}

int RequestState::valid_len() const {
  if (is_prefilling()) {
    return running_len();
  }
  if (is_decoding()) {
    return buffer_->num_valid() * block_size_;
  }
  return 0;
}

std::vector<TokenId> RequestState::running_sequence() const {
  if (is_prefilling()) {
    const int begin = contiguous_in_cache_prefix_len();
    const int end = running_len();
    return std::vector<TokenId>(token_ids_.begin() + begin, token_ids_.begin() + end);
  }
  if (is_decoding() || is_completed()) {
    return std::vector<TokenId>(token_ids_.begin() + buffer_->first_running_block()->start,
                                token_ids_.begin() + buffer_->last_running_block()->end);
  }
  return {};
}

std::vector<int> RequestState::running_positions() const {
  if (is_prefilling()) {
    const int begin = contiguous_in_cache_prefix_len();
    const int end = running_len();
    std::vector<int> positions;
    positions.reserve(std::max(0, end - begin));
    for (int i = begin; i < end; ++i) {
      positions.push_back(i);
    }
    return positions;
  }
  if (is_decoding() || is_completed()) {
    std::vector<int> positions;
    positions.reserve(chunk_size());
    for (int i = buffer_->first_running_block()->start;
         i < buffer_->last_running_block()->end; ++i) {
      positions.push_back(i);
    }
    return positions;
  }
  return {};
}

bool RequestState::is_preempted() const {
  const ReqStatus last = status_history_.back();
  return last == ReqStatus::Prefilling || last == ReqStatus::Decoding;
}

bool RequestState::eos_token_generated() const {
  if (ignore_eos_) {
    return false;
  }
  return std::find(token_ids_.begin() + prefix_len_, token_ids_.end(), eos_token_id_) !=
         token_ids_.end();
}

bool RequestState::max_new_tokens_reached() const {
  return num_tokens() - prefix_len_ >= max_new_tokens_;
}

bool RequestState::max_model_len_reached() const {
  return num_tokens() >= max_model_len_;
}

bool RequestState::max_nfe_reached() const {
  return max_nfe_.has_value() && nfe_ >= *max_nfe_;
}

int RequestState::truncated_end() const {
  int end = num_tokens();
  if (!ignore_eos_) {
    const auto it = std::find(token_ids_.begin() + prefix_len_, token_ids_.end(), eos_token_id_);
    if (it != token_ids_.end()) {
      return static_cast<int>(it - token_ids_.begin());
    }
  }
  if (max_model_len_reached()) {
    return std::min(end, max_model_len_);
  }
  if (max_new_tokens_reached()) {
    return std::min(end, prefix_len_ + max_new_tokens_);
  }
  const int dummy_len = chunk_size() - buffer_->num_valid() * block_size_;
  if (dummy_len > 0) {
    end -= dummy_len;
  }
  return end;
}

int RequestState::repetition_run_length() const {
  const int end = truncated_end();
  if (end <= prefix_len_) {
    return 0;
  }
  const TokenId last = token_ids_[end - 1];
  int run = 1;
  for (int i = end - 2; i >= prefix_len_ && token_ids_[i] == last; --i) {
    ++run;
  }
  return run;
}

bool RequestState::max_repetition_run_reached() const {
  return max_repetition_run_.has_value() && repetition_run_length() >= *max_repetition_run_;
}

bool RequestState::is_truncated() const {
  return eos_token_generated() || max_model_len_reached() || max_new_tokens_reached() ||
         max_nfe_reached() || max_repetition_run_reached();
}

bool RequestState::last_block_finished() const {
  return terminal_block_id_ >= 0 &&
         blocks_[terminal_block_id_].is_complete();
}

void RequestState::make_pending() {
  if (is_waiting()) {
    status_ = ReqStatus::Pending;
  }
}

void RequestState::log_status() {
  if (std::find(status_history_.begin(), status_history_.end(), status_) == status_history_.end()) {
    status_history_.push_back(status_);
  }
}

void RequestState::lazy_activate() {
  log_status();
  status_ = status_history_.back();
  if (resume_prefill_until_ > 0) {
    status_ = ReqStatus::Prefilling;
  } else if (is_pending()) {
    status_ = ReqStatus::Prefilling;
  } else if (is_prefilling()) {
    status_ = ReqStatus::Decoding;
  }
}

void RequestState::step() {
  lazy_activate();

  if (is_decoding() && buffer_->count(BlockStatus::Active) == 0 &&
      buffer_->count(BlockStatus::ToCache) == 0) {
    Block* head = buffer_->first_running_block();
    if (head->is_in_cache() && !head->is_last_in_context()) {
      set_status(*head, BlockStatus::ToCache);
    }
  }

  for (int i = 0; i < buffer_size_; ++i) {
    Block* block = buffer_->at(i);
    if (block->is_active()) {
      ++block->total_steps;
    }
  }

  const bool activate = buffer_->should_add_block(thresholds_) && !buffer_->is_overflow();
  Block* first = buffer_->first_running_block();
  const bool activate_all_dummy =
      buffer_->count(BlockStatus::Active) == 0 && !eos_token_generated() &&
      first->is_dummy() && first->prev != nullptr && first->prev->is_in_cache();
  if (activate || activate_all_dummy) {
    set_status(*buffer_->slot_block(), BlockStatus::Active);
  }
}

void RequestState::set_status(Block& block, BlockStatus next) {
  if (block.status == next) {
    return;
  }
  const BlockStatus old = block.status;
  --status_counts_[status_index(old)];
  ++status_counts_[status_index(next)];
  if (block.in_buffer) {
    buffer_->note_status_change(old, next);
  }
  block.status = next;

  if (next == BlockStatus::InCache) {
    if (block.id.value == contiguous_in_cache_blocks_) {
      while (contiguous_in_cache_blocks_ < static_cast<int>(blocks_.size()) &&
             blocks_[contiguous_in_cache_blocks_].is_in_cache()) {
        ++contiguous_in_cache_blocks_;
      }
    }
  } else if (old == BlockStatus::InCache &&
             block.id.value < contiguous_in_cache_blocks_) {
    contiguous_in_cache_blocks_ = block.id.value;
  }
}

void RequestState::append_block(Block block) {
  blocks_.push_back(std::move(block));
  Block& added = blocks_.back();
  added.prev = blocks_.size() > 1 ? &blocks_[blocks_.size() - 2] : nullptr;
  ++status_counts_[status_index(added.status)];
}

void RequestState::extend_block_tokens() {
  token_ids_.insert(token_ids_.end(), block_size_, mask_token_id_);
}

int RequestState::mask_count_between(int start, int end) const {
  return static_cast<int>(
      std::count(token_ids_.begin() + start, token_ids_.begin() + end, mask_token_id_));
}

void RequestState::maybe_postprocess_prefix_blocks() {
  if (!is_prefilling()) {
    return;
  }
  const int prefix_blocks = prefix_len_ / block_size_;
  for (int i = 0; i < prefix_blocks; ++i) {
    if (blocks_[i].is_to_cache()) {
      set_status(blocks_[i], BlockStatus::InCache);
    }
  }
  if (resume_prefill_until_ > 0) {
    for (Block& block : blocks_) {
      if (block.end > resume_prefill_until_) {
        break;
      }
      if (block.is_to_cache() && block.is_complete()) {
        set_status(block, BlockStatus::InCache);
      }
    }
  }
}

void RequestState::apply_cached_prefix_pages() {
  if (page_cache_missed_.empty()) {
    return;
  }

  int cached_pages = 0;
  for (bool missed : page_cache_missed_) {
    if (missed) {
      break;
    }
    ++cached_pages;
  }
  if (cached_pages == 0) {
    return;
  }

  const int blocks_per_page = page_size_ / block_size_;
  const int cached_blocks =
      std::min(cached_pages * blocks_per_page, static_cast<int>(blocks_.size()));
  for (int i = 0; i < cached_blocks; ++i) {
    if (blocks_[i].is_to_cache()) {
      set_status(blocks_[i], BlockStatus::InCache);
    }
  }
}

void RequestState::push_back_dummy_block() {
  extend_block_tokens();
  Block block;
  block.id = BlockId{static_cast<int>(blocks_.size())};
  block.start = blocks_.back().end;
  block.end = block.start + block_size_;
  block.block_size = block_size_;
  block.status = BlockStatus::Dummy;
  block.mask_count = block_size_;
  append_block(std::move(block));

  Block& added = blocks_.back();
  if (max_new_tokens_reached() || max_model_len_reached() || terminal_block_id_ >= 0 ||
      added.prev->is_out_of_context() || added.prev->is_last_in_context()) {
    added.make_out_of_context();
  }
  buffer_->push_back(&added);
}

void RequestState::set_terminal_context_block(Block* block) {
  while (block != nullptr && block->is_dummy()) {
    block = block->prev;
  }
  if (block == nullptr) {
    terminal_block_id_ = -1;
    return;
  }

  terminal_block_id_ = block->id.value;
  for (Block& candidate : blocks_) {
    if (candidate.is_dummy() || candidate.id.value > terminal_block_id_) {
      candidate.make_out_of_context();
    } else if (candidate.id.value < terminal_block_id_) {
      candidate.make_in_context();
    } else {
      candidate.make_in_context();
      candidate.make_last_in_context();
    }
  }
}

void RequestState::postprocess() {
  maybe_postprocess_prefix_blocks();

  int slot = 0;
  while (slot < buffer_size_) {
    Block* block = buffer_->at(slot);
    const bool prev_ready = block->prev == nullptr || block->prev->is_to_cache() ||
                            block->prev->is_in_cache();
    if (block->is_active() && block->is_complete() && block->commit_ready && prev_ready) {
      set_status(*block, BlockStatus::ToCache);
      ++slot;
    } else if (block->is_to_cache()) {
      set_status(*block, BlockStatus::InCache);
      buffer_->pop_front();
      push_back_dummy_block();
    } else {
      ++slot;
    }
  }

  if (resume_prefill_until_ > 0 &&
      contiguous_in_cache_prefix_len() >= resume_prefill_until_) {
    resume_prefill_until_ = 0;
  }

  if (is_truncated()) {
    set_terminal_context_block(buffer_->last_valid_block());
  }

  if (eos_token_generated()) {
    Block* first = buffer_->first_running_block();
    if (first->is_dummy() && first->is_last_in_context() && first->prev != nullptr) {
      first->prev->make_last_in_context();
    }
  }

  if (is_truncated() && last_block_finished()) {
    bool all_complete = true;
    for (int i = 0; i < buffer_->num_valid(); ++i) {
      if (!buffer_->at(i)->is_complete()) {
        all_complete = false;
        break;
      }
    }
    if (all_complete) {
      if (eos_token_generated()) {
        deactivate("eos_token_generated");
      } else if (max_new_tokens_reached()) {
        deactivate("max_new_tokens_reached");
      } else if (max_model_len_reached()) {
        deactivate("max_model_len_reached");
      } else if (max_nfe_reached()) {
        deactivate("max_nfe_reached");
      } else {
        deactivate("max_repetition_run_reached");
      }
    }
  }
}

void RequestState::preempt() {
  lazy_activate();
  int rebuild_until = 0;
  if (is_decoding()) {
    rebuild_until = running_seq_start();
    resume_prefill_until_ = rebuild_until;
  }
  for (Block& block : blocks_) {
    if (rebuild_until > 0 && block.end <= rebuild_until && block.is_to_cache()) {
      continue;
    }
    if (block.is_in_cache()) {
      set_status(block, BlockStatus::ToCache);
    }
  }
  status_ = ReqStatus::Waiting;
}

void RequestState::write_token(Block& block, int rel_idx, TokenId token) {
  TokenId& slot = token_ids_[block.start + rel_idx];
  if (slot == mask_token_id_ && token != mask_token_id_) {
    --block.mask_count;
  } else if (slot != mask_token_id_ && token == mask_token_id_) {
    ++block.mask_count;
  }
  slot = token;
  block.commit_ready = false;
}

void RequestState::on_block_token_rewrite(Block& block, TokenId old_token, TokenId new_token) {
  (void)block;
  if (old_token == mask_token_id_ && new_token != mask_token_id_) {
    ++new_tokens_;
  }
}

void RequestState::deactivate(const std::string& reason) {
  if (is_running_request()) {
    completion_reason_ = reason;
    status_ = ReqStatus::Completed;
  }
}

void RequestState::force_deactivate(const std::string& reason) {
  if (!reason.empty()) {
    completion_reason_ = reason;
  }
  status_ = ReqStatus::Completed;
}

void RequestState::update_auto_max_nfe() {
  if (max_nfe_.has_value()) {
    return;
  }
  auto_max_nfe_token_count_ += std::max(0, new_tokens_);
  if (nfe_ < std::max(1, auto_max_nfe_warmup_steps_)) {
    return;
  }

  const double avg_tpf =
      static_cast<double>(auto_max_nfe_token_count_) / static_cast<double>(std::max(1, nfe_));
  const double effective_tpf = std::max(avg_tpf, auto_max_nfe_tpf_floor_);
  auto_max_nfe_value_ =
      std::max(1, static_cast<int>(std::ceil(max_new_tokens_ / effective_tpf)));
  max_nfe_ = std::max(nfe_, *auto_max_nfe_value_);
}

}  // namespace diffulex_ctrl
