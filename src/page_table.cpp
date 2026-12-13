#include "diffulex_ctrl/page_table.hpp"

#include <algorithm>
#include <stdexcept>

#include "diffulex_ctrl/request_state.hpp"

namespace diffulex_ctrl {

PageTable::PageTable(int num_pages, int page_size, bool enable_prefix_caching,
                     int host_slots)
    : pages_(num_pages),
      free_(num_pages),
      host_(host_slots),
      page_size_(page_size),
      prefix_caching_(enable_prefix_caching) {
  for (int i = 0; i < num_pages; ++i) {
    pages_[i].id = PageId{i};
  }
}

bool PageTable::can_allocate(const RequestState& req) const {
  return free_.size() >= req.num_pages();
}

PageId PageTable::cached_page(std::uint64_t hash) const {
  const auto it = hash_to_page_.find(hash);
  return it == hash_to_page_.end() ? PageId{} : PageId{it->second};
}

void PageTable::allocate_page(PageId id) {
  Page& page = pages_[id.value];
  if (page.hash) {
    const auto it = hash_to_page_.find(*page.hash);
    if (it != hash_to_page_.end() && it->second == id.value) {
      hash_to_page_.erase(it);
    }
  }
  page.ref_count = 1;
  page.hash.reset();
  page.token_ids.clear();
  page.host_slot = -1;
  page.host_valid = false;
  page.gpu_resident = true;
  page.writeback_in_flight = false;
  page.prefetch_in_flight = false;
  free_.take(id.value);
}

void PageTable::free_page(PageId id) {
  release_host_slot(id);
  free_.release(id.value);
}

int PageTable::acquire_host_slot(PageId id) {
  if (host_.empty()) {
    return -1;
  }
  Page& page = pages_[id.value];
  const int slot = host_.take_front();
  page.host_slot = slot;
  return slot;
}

void PageTable::release_host_slot(PageId id) {
  Page& page = pages_[id.value];
  if (page.host_slot < 0) {
    return;
  }
  host_.release(page.host_slot);
  page.host_slot = -1;
  page.host_valid = false;
  page.writeback_in_flight = false;
  page.prefetch_in_flight = false;
}

void PageTable::release_page_state(PageId id) {
  release_host_slot(id);
  Page& page = pages_[id.value];
  page.host_valid = false;
  page.gpu_resident = true;
  page.writeback_in_flight = false;
  page.prefetch_in_flight = false;
}

void PageTable::allocate(RequestState& req) {
  req.page_cache_missed_.clear();
  req.num_cached_tokens_ = 0;

  std::optional<std::uint64_t> hash;
  bool cache_miss = false;

  for (int i = 0; i < req.num_pages(); ++i) {
    const TokenPageView view = req.page(i);
    const std::vector<TokenId> tokens(view.data, view.data + view.size);
    if (view.size == page_size_) {
      hash = hash_page(view, hash);
    } else {
      hash.reset();
    }

    int page_id = -1;
    if (prefix_caching_ && hash) {
      const auto it = hash_to_page_.find(*hash);
      if (it != hash_to_page_.end()) {
        page_id = it->second;
      }
    }

    if (page_id == -1 || pages_[page_id].hash != hash ||
        pages_[page_id].token_ids != tokens) {
      cache_miss = true;
    }
    req.page_cache_missed_.push_back(cache_miss);

    if (cache_miss) {
      page_id = free_.front();
      allocate_page(PageId{page_id});
    } else {
      req.num_cached_tokens_ += page_size_;
      if (pages_[page_id].ref_count > 0) {
        ++pages_[page_id].ref_count;
      } else {
        allocate_page(PageId{page_id});
      }
    }

    if (hash) {
      pages_[page_id].hash = hash;
      pages_[page_id].token_ids = tokens;
      if (prefix_caching_) {
        hash_to_page_[*hash] = page_id;
      }
    }
    req.page_table_.push_back(PageId{page_id});
  }
}

void PageTable::free(RequestState& req) {
  for (auto it = req.page_table_.rbegin(); it != req.page_table_.rend(); ++it) {
    Page& page = pages_[it->value];
    --page.ref_count;
    if (page.ref_count == 0) {
      free_page(*it);
    }
  }
  req.page_table_.clear();
  req.page_cache_missed_.clear();
  req.num_cached_tokens_ = 0;
}

int PageTable::missing_cache_pages(const RequestState& req) const {
  const int cached_pages = req.num_pages_with_seq_len(req.cache_len());
  return std::max(0, cached_pages - static_cast<int>(req.page_table_.size()));
}

bool PageTable::can_append(const RequestState& req) const {
  return free_.size() >= missing_cache_pages(req);
}

void PageTable::finalize_last_unhashed_page(RequestState& req) {
  if (req.page_table_.empty()) {
    return;
  }
  Page& last = pages_[req.page_table_.back().value];
  if (last.hash) {
    return;
  }

  const int rel_page_id = static_cast<int>(req.page_table_.size()) - 1;
  if (rel_page_id >= req.num_pages()) {
    return;
  }

  const TokenPageView view = req.page(rel_page_id);
  std::optional<std::uint64_t> prefix;
  if (req.page_table_.size() > 1) {
    prefix = pages_[req.page_table_[req.page_table_.size() - 2].value].hash;
  }
  last.hash = hash_page(view, prefix);
  last.token_ids.assign(view.data, view.data + view.size);
  if (prefix_caching_) {
    hash_to_page_[*last.hash] = last.id.value;
  }
}

void PageTable::may_append(RequestState& req) {
  if (req.cache_len() == 0) {
    return;
  }

  const int missing = missing_cache_pages(req);
  if (missing > free_.size()) {
    throw std::runtime_error("PageTable::may_append: insufficient free pages");
  }

  for (int i = 0; i < missing; ++i) {
    finalize_last_unhashed_page(req);
    const int page_id = free_.front();
    allocate_page(PageId{page_id});
    req.page_table_.push_back(PageId{page_id});
  }
}

}  // namespace diffulex_ctrl
