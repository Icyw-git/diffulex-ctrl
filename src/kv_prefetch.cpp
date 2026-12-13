#include "diffulex_ctrl/kv_prefetch.hpp"

#include <algorithm>
#include <limits>

namespace diffulex_ctrl {

KvPrefetchPlanner::KvPrefetchPlanner(PageTable& pages, KvPlanConfig config)
    : pages_(pages), config_(config) {}

bool KvPrefetchPlanner::page_is_clean(const KvRequestView& req, int rel_page) const {
  const int blocks_per_page = config_.page_size / req.block_size;
  const int first = rel_page * blocks_per_page;
  const int last =
      std::min(static_cast<int>(req.block_in_cache.size()), first + blocks_per_page);
  if (first >= last) {
    return false;
  }
  for (int i = first; i < last; ++i) {
    if (!req.block_in_cache[i]) {
      return false;
    }
  }
  return true;
}

int KvPrefetchPlanner::page_fill(const KvRequestView& req, int rel_page) const {
  const int begin = rel_page * config_.page_size;
  return std::clamp(req.cache_len - begin, 0, config_.page_size);
}

KvPrefetchPlan KvPrefetchPlanner::plan(const std::vector<RequestState*>& reqs,
                                       int vram_budget_pages) {
  std::vector<KvRequestView> views;
  views.reserve(reqs.size());
  for (const RequestState* req : reqs) {
    KvRequestView view;
    view.block_size = req->block_size();
    view.cache_len = req->cache_len();
    view.page_table.reserve(req->page_table().size());
    for (PageId page : req->page_table()) {
      view.page_table.push_back(page.value);
    }
    view.block_in_cache.reserve(req->blocks().size());
    for (const Block& block : req->blocks()) {
      view.block_in_cache.push_back(block.is_in_cache() ? 1 : 0);
    }
    views.push_back(std::move(view));
  }
  return plan_views(views, vram_budget_pages);
}

KvPrefetchPlan KvPrefetchPlanner::plan_views(const std::vector<KvRequestView>& reqs,
                                             int vram_budget_pages) {
  KvPrefetchPlan result;
  if (reqs.empty()) {
    return result;
  }

  const int capacity = pages_.capacity();
  if (static_cast<int>(info_.size()) != capacity) {
    info_.assign(capacity, PageInfo{});
    info_stamp_.assign(capacity, -1);
    touched_.reserve(capacity);
  }
  if (info_generation_ == std::numeric_limits<std::int32_t>::max()) {
    std::fill(info_stamp_.begin(), info_stamp_.end(), -1);
    info_generation_ = 0;
  }
  ++info_generation_;
  touched_.clear();

  for (const KvRequestView& req : reqs) {
    const int page_count = static_cast<int>(req.page_table.size());
    for (int rel_page = 0; rel_page < page_count; ++rel_page) {
      const int page_id = req.page_table[rel_page];
      if (info_stamp_[page_id] != info_generation_) {
        info_stamp_[page_id] = info_generation_;
        info_[page_id] = PageInfo{};
        touched_.push_back(page_id);
      }
      PageInfo& entry = info_[page_id];
      entry.fill = std::max(entry.fill, page_fill(req, rel_page));
      entry.demanded = entry.demanded || req.demanded;
      entry.clean = entry.clean || page_is_clean(req, rel_page);
    }
  }

  std::sort(touched_.begin(), touched_.end());

  for (int page_id : touched_) {
    if (info_[page_id].demanded) {
      ++result.demand_pages;
    }
  }
  result.shortfall_pages = std::max(0, result.demand_pages - vram_budget_pages);

  int resident_pages = 0;
  for (int page_id : touched_) {
    if (pages_.page(PageId{page_id}).gpu_resident) {
      ++resident_pages;
    }
  }
  int evict_budget = std::max(0, resident_pages - vram_budget_pages);

  for (int page_id : touched_) {
    const PageInfo& entry = info_[page_id];
    Page& page = pages_.mutable_page(PageId{page_id});

    if (entry.clean && !page.host_valid && !page.writeback_in_flight) {
      const int slot = pages_.acquire_host_slot(page.id);
      if (slot < 0) {
        continue;
      }
      page.writeback_in_flight = true;
      writeback_pages_.push_back(page.id);
      result.writeback_segments.push_back(
          KvSegment{page_id, 0, entry.fill, slot});
      result.writeback_bytes +=
          static_cast<std::int64_t>(entry.fill) * config_.bytes_per_token;
    }

    const bool will_have_host_copy = page.host_valid || page.writeback_in_flight;
    if (entry.demanded && !page.gpu_resident && will_have_host_copy &&
        !page.prefetch_in_flight) {
      page.prefetch_in_flight = true;
      prefetch_pages_.push_back(page.id);
      result.prefetch_segments.push_back(
          KvSegment{page.host_slot, 0, entry.fill, page_id});
      result.prefetch_bytes +=
          static_cast<std::int64_t>(entry.fill) * config_.bytes_per_token;
    }

    if (!entry.demanded && evict_budget > 0 && will_have_host_copy &&
        (page.gpu_resident || page.prefetch_in_flight)) {
      --evict_budget;
      evict_pages_.push_back(page.id);
      result.evict_pages.push_back(page.id.value);
      result.evict_bytes +=
          static_cast<std::int64_t>(entry.fill) * config_.bytes_per_token;
    }
  }

  return result;
}

void KvPrefetchPlanner::release_unseen_pages(
    const std::vector<std::int32_t>& live_pages) {
  const int capacity = pages_.capacity();
  if (static_cast<int>(live_stamp_.size()) != capacity) {
    live_stamp_.assign(capacity, -1);
  }
  if (live_generation_ == std::numeric_limits<std::int32_t>::max()) {
    std::fill(live_stamp_.begin(), live_stamp_.end(), -1);
    live_generation_ = 0;
  }
  ++live_generation_;

  std::vector<std::int32_t> current;
  current.reserve(live_pages.size());
  for (std::int32_t page_id : live_pages) {
    if (live_stamp_[page_id] != live_generation_) {
      live_stamp_[page_id] = live_generation_;
      current.push_back(page_id);
    }
  }
  for (std::int32_t page_id : live_pages_) {
    if (live_stamp_[page_id] != live_generation_) {
      pages_.release_page_state(PageId{page_id});
    }
  }
  live_pages_ = std::move(current);
}

void KvPrefetchPlanner::invalidate_pages(
    const std::vector<std::int32_t>& page_ids) {
  const int capacity = pages_.capacity();
  if (static_cast<int>(invalid_stamp_.size()) != capacity) {
    invalid_stamp_.assign(capacity, 0);
  }
  for (std::int32_t page_id : page_ids) {
    invalid_stamp_[page_id] = 1;
    pages_.release_page_state(PageId{page_id});
  }
  const auto drop_invalid = [this](std::vector<PageId>& pages) {
    pages.erase(
        std::remove_if(pages.begin(), pages.end(),
                       [this](PageId id) { return invalid_stamp_[id.value] != 0; }),
        pages.end());
  };
  drop_invalid(writeback_pages_);
  drop_invalid(prefetch_pages_);
  drop_invalid(evict_pages_);
  for (std::int32_t page_id : page_ids) {
    invalid_stamp_[page_id] = 0;
  }
}

void KvPrefetchPlanner::complete() {
  for (PageId id : writeback_pages_) {
    Page& page = pages_.mutable_page(id);
    page.host_valid = true;
    page.writeback_in_flight = false;
  }
  for (PageId id : prefetch_pages_) {
    Page& page = pages_.mutable_page(id);
    page.gpu_resident = true;
    page.prefetch_in_flight = false;
  }
  for (PageId id : evict_pages_) {
    pages_.mutable_page(id).gpu_resident = false;
  }

  writeback_pages_.clear();
  prefetch_pages_.clear();
  evict_pages_.clear();
}

}  // namespace diffulex_ctrl
