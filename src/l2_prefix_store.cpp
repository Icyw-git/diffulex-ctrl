#include "diffulex_ctrl/l2_prefix_store.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>

#include "diffulex_ctrl/xxhash64.hpp"

namespace diffulex_ctrl {

L2PrefixStore::L2PrefixStore(int capacity, int page_size)
    : capacity_(capacity), page_size_(page_size), entries_(capacity) {
  if (capacity_ < 0) {
    throw std::invalid_argument("L2PrefixStore capacity must be non-negative");
  }
  if (page_size_ <= 0) {
    throw std::invalid_argument("L2PrefixStore page_size must be positive");
  }
  for (int slot = 0; slot < capacity_; ++slot) {
    free_slots_.push_back(slot);
  }
}

void L2PrefixStore::touch_lru(int slot) {
  Entry& entry = entries_[slot];
  if (entry.in_lru) {
    lru_.splice(lru_.begin(), lru_, entry.lru_it);
    entry.lru_it = lru_.begin();
  }
}

void L2PrefixStore::pin_slot(int slot) {
  Entry& entry = entries_[slot];
  if (entry.in_lru) {
    lru_.erase(entry.lru_it);
    entry.in_lru = false;
  }
  if (entry.pin_count == 0) {
    ++pinned_slots_;
  }
  ++entry.pin_count;
}

void L2PrefixStore::return_slot_to_free(int slot) {
  Entry& entry = entries_[slot];
  if (entry.in_lru) {
    lru_.erase(entry.lru_it);
    entry.in_lru = false;
  }
  if (entry.pin_count > 0) {
    --pinned_slots_;
    entry.pin_count = 0;
  }
  entry.valid = false;
  entry.in_flight_insert = false;
  entry.hash = 0;
  entry.token_ids.clear();
  free_slots_.push_back(slot);
}

std::vector<std::uint64_t> L2PrefixStore::hash_token_pages(
    const std::vector<TokenId>& token_ids) const {
  const int full_pages = static_cast<int>(token_ids.size()) / page_size_;
  std::vector<std::uint64_t> hashes;
  hashes.reserve(static_cast<std::size_t>(full_pages));
  std::optional<std::uint64_t> prefix;
  for (int i = 0; i < full_pages; ++i) {
    const TokenId* ptr = token_ids.data() + static_cast<std::size_t>(i) * page_size_;
    prefix = hash_page(TokenPageView{ptr, page_size_}, prefix);
    hashes.push_back(*prefix);
  }
  return hashes;
}

L2MatchResult L2PrefixStore::match_prefix(const std::vector<TokenId>& token_ids,
                                          bool pin_hits) {
  L2MatchResult result;
  const int full_pages = static_cast<int>(token_ids.size()) / page_size_;
  std::optional<std::uint64_t> prefix;
  for (int i = 0; i < full_pages; ++i) {
    const TokenId* ptr = token_ids.data() + static_cast<std::size_t>(i) * page_size_;
    prefix = hash_page(TokenPageView{ptr, page_size_}, prefix);
    const auto it = hash_to_slot_.find(*prefix);
    if (it == hash_to_slot_.end()) {
      ++miss_pages_;
      break;
    }
    const int slot = it->second;
    const Entry& entry = entries_[slot];
    if (!entry.valid ||
        static_cast<int>(entry.token_ids.size()) != page_size_ ||
        !std::equal(entry.token_ids.begin(), entry.token_ids.end(), ptr)) {
      ++miss_pages_;
      break;
    }
    ++hit_pages_;
    ++result.matched_pages;
    result.host_slots.push_back(static_cast<std::int32_t>(slot));
    result.hashes.push_back(*prefix);
    if (pin_hits) {
      pin_slot(slot);
    } else {
      touch_lru(slot);
    }
  }
  return result;
}

L2InsertPlan L2PrefixStore::reserve_insert(
    const std::vector<TokenId>& token_ids, int max_full_pages) {
  L2InsertPlan plan;
  if (capacity_ == 0 || max_full_pages <= 0) {
    return plan;
  }
  const int full_pages = std::min(
      max_full_pages, static_cast<int>(token_ids.size()) / page_size_);
  std::optional<std::uint64_t> prefix;
  for (int i = 0; i < full_pages; ++i) {
    const TokenId* ptr = token_ids.data() + static_cast<std::size_t>(i) * page_size_;
    prefix = hash_page(TokenPageView{ptr, page_size_}, prefix);

    const auto existing = hash_to_slot_.find(*prefix);
    if (existing != hash_to_slot_.end()) {
      const Entry& entry = entries_[existing->second];
      if (static_cast<int>(entry.token_ids.size()) == page_size_ &&
          std::equal(entry.token_ids.begin(), entry.token_ids.end(), ptr)) {
        touch_lru(existing->second);
        ++plan.already_cached;
      }
      continue;
    }

    int slot = -1;
    if (!free_slots_.empty()) {
      slot = free_slots_.front();
      free_slots_.pop_front();
    } else if (!lru_.empty()) {
      slot = lru_.back();
      lru_.pop_back();
      Entry& victim = entries_[slot];
      victim.in_lru = false;
      if (victim.valid) {
        const auto erase_it = hash_to_slot_.find(victim.hash);
        if (erase_it != hash_to_slot_.end() && erase_it->second == slot) {
          hash_to_slot_.erase(erase_it);
        }
        victim.valid = false;
        ++plan.evicted;
        ++evicted_pages_;
      }
    } else {
      break;
    }

    Entry& target = entries_[slot];
    target.hash = *prefix;
    target.token_ids.assign(ptr, ptr + page_size_);
    target.valid = false;
    target.in_flight_insert = true;
    target.in_lru = false;
    target.pin_count = 1;
    ++pinned_slots_;

    plan.page_indices.push_back(static_cast<std::int32_t>(i));
    plan.host_slots.push_back(static_cast<std::int32_t>(slot));
  }
  return plan;
}

void L2PrefixStore::commit_insert(const std::vector<std::int32_t>& host_slots) {
  for (std::int32_t raw_slot : host_slots) {
    const int slot = static_cast<int>(raw_slot);
    if (slot < 0 || slot >= capacity_) {
      continue;
    }
    Entry& entry = entries_[slot];
    if (!entry.in_flight_insert) {
      continue;
    }
    entry.in_flight_insert = false;
    if (hash_to_slot_.find(entry.hash) != hash_to_slot_.end()) {
      return_slot_to_free(slot);
      continue;
    }
    entry.valid = true;
    hash_to_slot_[entry.hash] = slot;
    if (entry.pin_count > 0) {
      --entry.pin_count;
      if (entry.pin_count == 0) {
        --pinned_slots_;
        if (!entry.in_lru) {
          lru_.push_front(slot);
          entry.in_lru = true;
          entry.lru_it = lru_.begin();
        }
      }
    }
  }
}

void L2PrefixStore::abort_insert(const std::vector<std::int32_t>& host_slots) {
  for (std::int32_t raw_slot : host_slots) {
    const int slot = static_cast<int>(raw_slot);
    if (slot < 0 || slot >= capacity_) {
      continue;
    }
    if (entries_[slot].in_flight_insert) {
      return_slot_to_free(slot);
    }
  }
}

void L2PrefixStore::unpin(const std::vector<std::int32_t>& host_slots) {
  for (std::int32_t raw_slot : host_slots) {
    const int slot = static_cast<int>(raw_slot);
    if (slot < 0 || slot >= capacity_) {
      continue;
    }
    Entry& entry = entries_[slot];
    if (entry.pin_count <= 0) {
      continue;
    }
    --entry.pin_count;
    if (entry.pin_count == 0) {
      --pinned_slots_;
      if (entry.valid && !entry.in_lru) {
        lru_.push_front(slot);
        entry.in_lru = true;
        entry.lru_it = lru_.begin();
      }
    }
  }
}

void L2PrefixStore::clear() {
  hash_to_slot_.clear();
  lru_.clear();
  free_slots_.clear();
  pinned_slots_ = 0;
  for (int slot = 0; slot < capacity_; ++slot) {
    entries_[slot] = Entry{};
    free_slots_.push_back(slot);
  }
}

}  // namespace diffulex_ctrl
