#pragma once

#include <optional>
#include <set>
#include <vector>

namespace diffulex_ctrl {

// Intrusive FIFO free list. Every operation, including taking a specific id,
// is O(1); ids are expected to be dense in [0, capacity).
class FifoAllocator {
 public:
  explicit FifoAllocator(int capacity);

  bool empty() const { return size_ == 0; }
  int size() const { return size_; }
  int capacity() const { return static_cast<int>(free_.size()); }
  bool is_free(int id) const { return free_[id]; }
  int front() const { return head_; }

  int take_front();
  void take(int id);
  void release(int id);

 private:
  void unlink(int id);
  void link_back(int id);

  std::vector<int> next_;
  std::vector<int> prev_;
  std::vector<bool> free_;
  int head_ = -1;
  int tail_ = -1;
  int size_ = 0;
};

struct BuddyAllocation {
  int offset = -1;
  int order = 0;

  int size() const { return 1 << order; }
};

// Power-of-two buddy allocator. Allocations are contiguous, which keeps KV
// prefetch/writeback segments DMA-friendly.
class BuddyAllocator {
 public:
  explicit BuddyAllocator(int capacity);

  std::optional<BuddyAllocation> allocate(int tokens);
  void release(int offset, int order);

  int capacity() const { return capacity_; }
  int free_blocks(int order) const { return static_cast<int>(free_[order].size()); }

 private:
  int capacity_;
  int levels_;
  std::vector<std::set<int>> free_;
};

}  // namespace diffulex_ctrl
