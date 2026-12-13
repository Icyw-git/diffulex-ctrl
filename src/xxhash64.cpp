#include "diffulex_ctrl/xxhash64.hpp"

#include <cstring>
#include <vector>

namespace diffulex_ctrl {
namespace {

constexpr std::uint64_t kPrime1 = 11400714785074694791ULL;
constexpr std::uint64_t kPrime2 = 14029467366897019727ULL;
constexpr std::uint64_t kPrime3 = 1609587929392839161ULL;
constexpr std::uint64_t kPrime4 = 9650029242287828579ULL;
constexpr std::uint64_t kPrime5 = 2870177450012600261ULL;

std::uint64_t rotate_left(std::uint64_t value, int bits) {
  return (value << bits) | (value >> (64 - bits));
}

std::uint64_t read64(const std::uint8_t* data) {
  std::uint64_t value = 0;
  std::memcpy(&value, data, sizeof(value));
  return value;
}

std::uint32_t read32(const std::uint8_t* data) {
  std::uint32_t value = 0;
  std::memcpy(&value, data, sizeof(value));
  return value;
}

std::uint64_t mix_round(std::uint64_t accumulator, std::uint64_t input) {
  accumulator += input * kPrime2;
  accumulator = rotate_left(accumulator, 31);
  accumulator *= kPrime1;
  return accumulator;
}

std::uint64_t merge_round(std::uint64_t accumulator, std::uint64_t value) {
  accumulator ^= mix_round(0, value);
  accumulator = accumulator * kPrime1 + kPrime4;
  return accumulator;
}

void append_le64(std::vector<std::uint8_t>& bytes, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    bytes.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
  }
}

}  // namespace

std::uint64_t xxh64(const std::uint8_t* data, std::size_t size, std::uint64_t seed) {
  const std::uint8_t* cursor = data;
  const std::uint8_t* const end = data + size;
  std::uint64_t hash;

  if (size >= 32) {
    std::uint64_t v1 = seed + kPrime1 + kPrime2;
    std::uint64_t v2 = seed + kPrime2;
    std::uint64_t v3 = seed;
    std::uint64_t v4 = seed - kPrime1;

    const std::uint8_t* const limit = end - 32;
    do {
      v1 = mix_round(v1, read64(cursor));
      cursor += 8;
      v2 = mix_round(v2, read64(cursor));
      cursor += 8;
      v3 = mix_round(v3, read64(cursor));
      cursor += 8;
      v4 = mix_round(v4, read64(cursor));
      cursor += 8;
    } while (cursor <= limit);

    hash = rotate_left(v1, 1) + rotate_left(v2, 7) + rotate_left(v3, 12) + rotate_left(v4, 18);
    hash = merge_round(hash, v1);
    hash = merge_round(hash, v2);
    hash = merge_round(hash, v3);
    hash = merge_round(hash, v4);
  } else {
    hash = seed + kPrime5;
  }

  hash += static_cast<std::uint64_t>(size);

  while (cursor + 8 <= end) {
    hash ^= mix_round(0, read64(cursor));
    hash = rotate_left(hash, 27) * kPrime1 + kPrime4;
    cursor += 8;
  }

  if (cursor + 4 <= end) {
    hash ^= static_cast<std::uint64_t>(read32(cursor)) * kPrime1;
    hash = rotate_left(hash, 23) * kPrime2 + kPrime3;
    cursor += 4;
  }

  while (cursor < end) {
    hash ^= static_cast<std::uint64_t>(*cursor) * kPrime5;
    hash = rotate_left(hash, 11) * kPrime1;
    ++cursor;
  }

  hash ^= hash >> 33;
  hash *= kPrime2;
  hash ^= hash >> 29;
  hash *= kPrime3;
  hash ^= hash >> 32;
  return hash;
}

std::uint64_t hash_page(TokenPageView tokens, std::optional<std::uint64_t> prefix) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve((prefix ? 8U : 0U) + static_cast<std::size_t>(tokens.size) * 8U);
  if (prefix) {
    append_le64(bytes, *prefix);
  }
  for (int i = 0; i < tokens.size; ++i) {
    append_le64(bytes, static_cast<std::uint64_t>(static_cast<std::int64_t>(tokens.data[i])));
  }
  return xxh64(bytes.data(), bytes.size());
}

}  // namespace diffulex_ctrl
