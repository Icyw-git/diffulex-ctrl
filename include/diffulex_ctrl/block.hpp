#pragma once

#include "diffulex_ctrl/types.hpp"

namespace diffulex_ctrl {

struct Block {
  BlockId id;
  int start = 0;
  int end = 0;
  int block_size = 0;
  BlockStatus status = BlockStatus::Dummy;
  BlockType type = BlockType::InContext;
  bool in_buffer = false;

  int editable_start = 0;
  bool commit_ready = false;
  bool same_as_previous = false;
  double same_token_ratio = 0.0;
  bool all_confident = false;
  int post_edit_steps = 0;
  int total_steps = 0;
  int mask_count = 0;

  Block* prev = nullptr;

  int num_tokens() const { return end - start; }
  double progress() const {
    return static_cast<double>(block_size - mask_count) / static_cast<double>(block_size);
  }
  bool is_complete() const { return mask_count == 0; }
  bool is_semi_complete(const DecodingThresholds& thresholds) const {
    return progress() >= thresholds.semi_complete_threshold;
  }
  bool should_add_block(const DecodingThresholds& thresholds) const {
    return progress() >= thresholds.add_block_threshold &&
           same_token_ratio >= thresholds.token_stability_threshold &&
           type != BlockType::LastInContext;
  }

  bool is_dummy() const { return status == BlockStatus::Dummy; }
  bool is_active() const { return status == BlockStatus::Active; }
  bool is_to_cache() const { return status == BlockStatus::ToCache; }
  bool is_in_cache() const { return status == BlockStatus::InCache; }
  bool is_in_context() const { return type == BlockType::InContext; }
  bool is_last_in_context() const { return type == BlockType::LastInContext; }
  bool is_out_of_context() const { return type == BlockType::OutOfContext; }

  void make_in_context() { type = BlockType::InContext; }
  void make_out_of_context() { type = BlockType::OutOfContext; }
  void make_last_in_context() {
    if (type == BlockType::InContext) {
      type = BlockType::LastInContext;
    }
  }
};

}  // namespace diffulex_ctrl
