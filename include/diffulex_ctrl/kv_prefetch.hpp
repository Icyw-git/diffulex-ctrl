#pragma once

#include <cstdint>
#include <vector>

#include "diffulex_ctrl/block_allocator.hpp"
#include "diffulex_ctrl/page_table.hpp"
#include "diffulex_ctrl/request_state.hpp"

namespace diffulex_ctrl {

// Packed transfer descriptor: {src, src_begin, src_end, dst}.
// For writeback, src is a GPU page id and dst a host slot.
// For prefetch, src is a host slot and dst a GPU page id.
struct KvSegment {
  std::int32_t src = -1;
  std::int32_t src_begin = 0;
  std::int32_t src_end = 0;
  std::int32_t dst = -1;

  int tokens() const { return src_end - src_begin; }
  std::int64_t bytes(std::int64_t bytes_per_token) const {
    return static_cast<std::int64_t>(tokens()) * bytes_per_token;
  }
};

struct KvPrefetchPlan {
  std::vector<KvSegment> writeback_segments;
  std::vector<KvSegment> prefetch_segments;
  std::vector<std::int32_t> evict_pages;

  std::int64_t writeback_bytes = 0;
  std::int64_t prefetch_bytes = 0;
  std::int64_t evict_bytes = 0;

  // Distinct pages referenced by demanded views. Diffulex attention walks the
  // full page table, so every one of them must be resident before compute.
  int demand_pages = 0;
  // Demanded pages that exceed the VRAM budget. Eviction cannot recover these;
  // the caller must preempt or shrink the batch before compute starts.
  int shortfall_pages = 0;

  bool empty() const {
    return writeback_segments.empty() && prefetch_segments.empty() && evict_pages.empty();
  }
};

struct KvPlanConfig {
  int page_size = 32;
  std::int64_t bytes_per_token = 0;
};

// Lightweight request view for engines that keep request state outside this
// library. Block ids are implicit indices into block_in_cache.
struct KvRequestView {
  int block_size = 0;
  int cache_len = 0;
  std::vector<std::int32_t> page_table;
  std::vector<std::uint8_t> block_in_cache;
  // True when every page in this view is read by the upcoming compute step.
  // A page demanded by any view is pinned and never evicted.
  bool demanded = true;
};

// Two-phase planner: plan() emits an asynchronous writeback/prefetch/evict set,
// complete() applies the resulting residency and host-copy state.
//
// Residency contract: pages of demanded views are only ever prefetched, never
// evicted. Views with demanded=false describe resident-but-idle requests; their
// clean, host-backed pages are evicted, lowest page id first, while the
// resident page count exceeds vram_budget_pages. A demanded page always wins
// over an idle view of the same page.
//
// evict_pages still only flips planner residency flags. Wiring it into a real
// allocator additionally requires stable logical page ids: Diffulex recycles
// physical page ids, so a stale host copy must not be prefetched into a page
// that now belongs to another request.
class KvPrefetchPlanner {
 public:
  KvPrefetchPlanner(PageTable& pages, KvPlanConfig config);

  KvPrefetchPlan plan(const std::vector<RequestState*>& reqs, int vram_budget_pages);
  KvPrefetchPlan plan_views(const std::vector<KvRequestView>& reqs,
                            int vram_budget_pages);
  // Releases host/residency state for pages that were live on the previous
  // call but are absent from `live_pages`. Callers must enumerate every live
  // request and must have completed outstanding transfers.
  void release_unseen_pages(const std::vector<std::int32_t>& live_pages);
  // Drops host state for pages returned to the backing allocator. The page id
  // may be reused by another request, so its old host copy must not survive.
  // Pending plan entries are canceled; the host slot may be reused only after
  // the copy stream has been synchronized.
  void invalidate_pages(const std::vector<std::int32_t>& page_ids);
  void complete();

  bool has_in_flight() const {
    return !writeback_pages_.empty() || !prefetch_pages_.empty() ||
           !evict_pages_.empty();
  }

 private:
  struct PageInfo {
    int fill = 0;
    bool demanded = false;
    bool clean = false;
  };

  bool page_is_clean(const KvRequestView& req, int rel_page) const;
  int page_fill(const KvRequestView& req, int rel_page) const;

  PageTable& pages_;
  KvPlanConfig config_;

  std::vector<PageId> writeback_pages_;
  std::vector<PageId> prefetch_pages_;
  std::vector<PageId> evict_pages_;
  std::vector<std::uint8_t> invalid_stamp_;
  std::vector<std::int32_t> live_pages_;
  std::vector<std::int32_t> live_stamp_;
  std::int32_t live_generation_ = 0;
  std::vector<PageInfo> info_;
  std::vector<std::int32_t> info_stamp_;
  std::vector<std::int32_t> touched_;
  std::int32_t info_generation_ = 0;
};

}  // namespace diffulex_ctrl
