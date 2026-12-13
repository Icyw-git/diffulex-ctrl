#include "diffulex_ctrl/block_buffer.hpp"

namespace diffulex_ctrl {

BlockBuffer::BlockBuffer(int buffer_size, const std::vector<Block*>& initial)
    : buffer_size_(buffer_size), ring_(initial.begin(), initial.end()) {
  for (Block* block : ring_) {
    insert(block);
  }
}

void BlockBuffer::insert(Block* block) {
  block->in_buffer = true;
  ++counts_[status_index(block->status)];
  if (!block->is_dummy()) {
    ++valid_;
  }
}

void BlockBuffer::remove(Block* block) {
  block->in_buffer = false;
  --counts_[status_index(block->status)];
  if (!block->is_dummy()) {
    --valid_;
  }
}

void BlockBuffer::note_status_change(BlockStatus old_status, BlockStatus new_status) {
  --counts_[status_index(old_status)];
  ++counts_[status_index(new_status)];
  if (old_status == BlockStatus::Dummy && new_status != BlockStatus::Dummy) {
    ++valid_;
  } else if (old_status != BlockStatus::Dummy && new_status == BlockStatus::Dummy) {
    --valid_;
  }
}

void BlockBuffer::pop_front() {
  remove(at(0));
  head_ = (head_ + 1) % buffer_size_;
}

void BlockBuffer::push_back(Block* block) {
  ring_[(head_ + buffer_size_ - 1) % buffer_size_] = block;
  insert(block);
}

}  // namespace diffulex_ctrl
