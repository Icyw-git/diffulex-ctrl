#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "diffulex_ctrl/types.hpp"

namespace diffulex_ctrl {

struct TokenPageView {
  const TokenId* data = nullptr;
  int size = 0;
};

std::uint64_t xxh64(const std::uint8_t* data, std::size_t size, std::uint64_t seed = 0);

// Diffulex hashes a page as xxh64(prefix_hash_le64 || token_ids_bytes).
// Token ids are hashed as 64-bit integers, matching numpy on 64-bit Linux.
std::uint64_t hash_page(TokenPageView tokens, std::optional<std::uint64_t> prefix);

}  // namespace diffulex_ctrl
