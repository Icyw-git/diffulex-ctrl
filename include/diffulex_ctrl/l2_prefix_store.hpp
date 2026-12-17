#pragma once

#include <cstdint>
#include <deque>
#include <list>
#include <unordered_map>
#include <vector>

#include "diffulex_ctrl/types.hpp"

namespace diffulex_ctrl {

struct L2MatchResult {
  int matched_pages = 0;
  std::vector<std::int32_t> host_slots;
  std::vector<std::uint64_t> hashes;
};

struct L2InsertPlan {
  std::vector<std::int32_t> page_indices;
  std::vector<std::int32_t> host_slots;
  int already_cached = 0;
  int evicted = 0;
};

// Content-addressed Host DRAM L2 prefix store with O(1) pin-aware LRU eviction.
// Pages are indexed by Diffulex chained xxh64 hashes and verified against
// stored token slices so hash collisions never alias KV content.
class L2PrefixStore {
 public:
  L2PrefixStore(int capacity, int page_size);

  std::vector<std::uint64_t> hash_token_pages(
      const std::vector<TokenId>& token_ids) const;

  L2MatchResult match_prefix(const std::vector<TokenId>& token_ids,
                             bool pin_hits = false);

  L2InsertPlan reserve_insert(const std::vector<TokenId>& token_ids,
                              int max_full_pages);

  void commit_insert(const std::vector<std::int32_t>& host_slots);
  void abort_insert(const std::vector<std::int32_t>& host_slots);
  void unpin(const std::vector<std::int32_t>& host_slots);
  void clear();

  int capacity() const { return capacity_; }
  int page_size() const { return page_size_; }
  int num_valid_pages() const { return static_cast<int>(hash_to_slot_.size()); }
  int num_free_slots() const { return static_cast<int>(free_slots_.size()); }
  int num_pinned_slots() const { return pinned_slots_; }
  std::uint64_t hit_pages() const { return hit_pages_; }
  std::uint64_t miss_pages() const { return miss_pages_; }
  std::uint64_t evicted_pages() const { return evicted_pages_; }

 private:
  struct Entry {
    std::uint64_t hash = 0;
    std::vector<TokenId> token_ids;
    int pin_count = 0;
    bool valid = false;
    bool in_flight_insert = false;
    bool in_lru = false;
    std::list<int>::iterator lru_it{};
  };

  void touch_lru(int slot);
  void pin_slot(int slot);
  void return_slot_to_free(int slot);

  int capacity_ = 0;
  int page_size_ = 0;
  int pinned_slots_ = 0;
  std::uint64_t hit_pages_ = 0;
  std::uint64_t miss_pages_ = 0;
  std::uint64_t evicted_pages_ = 0;

  std::vector<Entry> entries_;
  std::unordered_map<std::uint64_t, int> hash_to_slot_;
  std::list<int> lru_;
  std::deque<int> free_slots_;
};

}  // namespace diffulex_ctrl
