#include "diffulex_ctrl/block_allocator.hpp"

#include <algorithm>
#include <cassert>

namespace diffulex_ctrl {

FifoAllocator::FifoAllocator(int capacity)
    : next_(capacity, -1), prev_(capacity, -1), free_(capacity, true) {
  for (int id = 0; id < capacity; ++id) {
    link_back(id);
  }
}

void FifoAllocator::link_back(int id) {
  next_[id] = -1;
  prev_[id] = tail_;
  if (tail_ >= 0) {
    next_[tail_] = id;
  } else {
    head_ = id;
  }
  tail_ = id;
  ++size_;
}

void FifoAllocator::unlink(int id) {
  const int before = prev_[id];
  const int after = next_[id];
  if (before >= 0) {
    next_[before] = after;
  } else {
    head_ = after;
  }
  if (after >= 0) {
    prev_[after] = before;
  } else {
    tail_ = before;
  }
  prev_[id] = -1;
  next_[id] = -1;
  --size_;
}

int FifoAllocator::take_front() {
  const int id = head_;
  take(id);
  return id;
}

void FifoAllocator::take(int id) {
  assert(free_[id]);
  unlink(id);
  free_[id] = false;
}

void FifoAllocator::release(int id) {
  assert(!free_[id]);
  free_[id] = true;
  link_back(id);
}

BuddyAllocator::BuddyAllocator(int capacity) : capacity_(1), levels_(0) {
  while (capacity_ < capacity) {
    capacity_ <<= 1;
    ++levels_;
  }
  free_.resize(levels_ + 1);
  free_[levels_].insert(0);
}

std::optional<BuddyAllocation> BuddyAllocator::allocate(int tokens) {
  int order = 0;
  while ((1 << order) < tokens) {
    ++order;
  }
  if (order > levels_) {
    return std::nullopt;
  }

  int level = order;
  while (level <= levels_ && free_[level].empty()) {
    ++level;
  }
  if (level > levels_) {
    return std::nullopt;
  }

  const int offset = *free_[level].begin();
  free_[level].erase(free_[level].begin());

  while (level > order) {
    --level;
    free_[level].insert(offset + (1 << level));
  }
  return BuddyAllocation{offset, order};
}

void BuddyAllocator::release(int offset, int order) {
  while (order < levels_) {
    const int buddy = offset ^ (1 << order);
    auto it = free_[order].find(buddy);
    if (it == free_[order].end()) {
      break;
    }
    free_[order].erase(it);
    offset = std::min(offset, buddy);
    ++order;
  }
  free_[order].insert(offset);
}

}  // namespace diffulex_ctrl
