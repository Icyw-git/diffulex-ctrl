#pragma once

#include <array>
#include <vector>

#include "diffulex_ctrl/block.hpp"

namespace diffulex_ctrl {

// Fixed-size window of block slots. Slots are stored in a ring so sliding the
// window is O(1); status counts and the valid prefix length are maintained
// incrementally instead of being recomputed on every access.
class BlockBuffer {
 public:
  BlockBuffer(int buffer_size, const std::vector<Block*>& initial);

  int buffer_size() const { return buffer_size_; }
  int num_valid() const { return valid_; }
  bool is_overflow() const { return valid_ >= buffer_size_; }

  Block* at(int slot) const { return ring_[(head_ + slot) % buffer_size_]; }
  Block* slot_block() const { return at(valid_); }
  Block* first_running_block() const { return at(0); }
  Block* last_running_block() const { return at(buffer_size_ - 1); }
  Block* last_valid_block() const {
    return valid_ > 0 ? at(valid_ - 1) : at(buffer_size_ - 1);
  }
  bool should_add_block(const DecodingThresholds& thresholds) const {
    return last_valid_block()->should_add_block(thresholds);
  }

  int count(BlockStatus status) const { return counts_[status_index(status)]; }
  const std::array<int, kBlockStatusCount>& counts() const { return counts_; }

  void note_status_change(BlockStatus old_status, BlockStatus new_status);
  void pop_front();
  void push_back(Block* block);

 private:
  void insert(Block* block);
  void remove(Block* block);

  int buffer_size_;
  std::vector<Block*> ring_;
  int head_ = 0;
  int valid_ = 0;
  std::array<int, kBlockStatusCount> counts_{};
};

}  // namespace diffulex_ctrl
