#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "diffulex_ctrl/block_allocator.hpp"
#include "diffulex_ctrl/types.hpp"

namespace diffulex_ctrl {

class RequestState;

struct Page {
  PageId id;
  int ref_count = 0;
  std::optional<std::uint64_t> hash;
  std::vector<TokenId> token_ids;

  int host_slot = -1;
  bool host_valid = false;
  bool gpu_resident = true;
  bool writeback_in_flight = false;
  bool prefetch_in_flight = false;
};

class PageTable {
 public:
  PageTable(int num_pages, int page_size, bool enable_prefix_caching,
            int host_slots = 0);

  bool can_allocate(const RequestState& req) const;
  void allocate(RequestState& req);
  void free(RequestState& req);

  bool can_append(const RequestState& req) const;
  void may_append(RequestState& req);

  int num_free_pages() const { return free_.size(); }
  int capacity() const { return static_cast<int>(pages_.size()); }
  int num_free_host_slots() const { return host_.size(); }
  PageId cached_page(std::uint64_t hash) const;
  const Page& page(PageId id) const { return pages_[id.value]; }
  Page& mutable_page(PageId id) { return pages_[id.value]; }

  // Host slots are owned by the page table so they are reclaimed together with
  // the page, regardless of whether the page was evicted or still in VRAM.
  // Outstanding transfers must be completed before their pages are freed.
  int acquire_host_slot(PageId id);
  void release_host_slot(PageId id);
  // Drops host/residency state for a page that no live request references.
  // PageTable cannot verify liveness; callers must pass unreferenced pages.
  void release_page_state(PageId id);

 private:
  int missing_cache_pages(const RequestState& req) const;
  void allocate_page(PageId id);
  void free_page(PageId id);
  void finalize_last_unhashed_page(RequestState& req);

  std::vector<Page> pages_;
  std::unordered_map<std::uint64_t, int> hash_to_page_;
  FifoAllocator free_;
  FifoAllocator host_;
  int page_size_;
  bool prefix_caching_;
};

}  // namespace diffulex_ctrl
