#include "diffulex_ctrl/step_metadata.hpp"

#include <algorithm>

namespace diffulex_ctrl {
namespace {

void append_block_slots(const RequestState& req, const Block& block,
                        std::vector<int>& slot_mapping) {
  const int rel_page = req.block_page_index(block);
  if (rel_page >= static_cast<int>(req.page_table().size())) {
    return;
  }
  const int page = req.page_table()[rel_page].value;
  const int start = page * req.page_size() + block.start % req.page_size();
  if (block.is_to_cache()) {
    for (int slot = start; slot < start + block.block_size; ++slot) {
      slot_mapping.push_back(slot);
    }
  } else {
    slot_mapping.insert(slot_mapping.end(), block.block_size, -1);
  }
}

}  // namespace

StepMetadata build_step_metadata(const std::vector<RequestState*>& reqs) {
  StepMetadata metadata;
  metadata.cu_seqlens_q.push_back(0);
  metadata.cu_seqlens_k.push_back(0);

  std::vector<std::vector<std::int32_t>> rows;
  std::size_t max_pages = 1;

  for (RequestState* req : reqs) {
    const bool prefill = req->is_prefilling();
    metadata.is_prefill.push_back(prefill ? 1 : 0);

    const std::vector<TokenId> input = req->running_sequence();
    const std::vector<int> positions = req->running_positions();
    const int q_len = static_cast<int>(input.size());
    const int context_len = req->contiguous_in_cache_prefix_len();

    int seqlen_q = 0;
    int seqlen_k = 0;
    int valid_slice = 0;
    if (prefill) {
      seqlen_q = q_len;
      seqlen_k = q_len;
      valid_slice = q_len;
      metadata.status_table.push_back(0);
      metadata.prefix_lens.push_back(req->prefix_len());
      metadata.padded_prefix_lens.push_back(req->padded_prefix_len());
    } else {
      seqlen_q = req->chunk_size();
      seqlen_k = req->chunk_size();
      valid_slice = req->valid_len();
      metadata.status_table.push_back(1);
      metadata.prefix_lens.push_back(0);
      metadata.padded_prefix_lens.push_back(0);
    }

    metadata.input_ids.insert(metadata.input_ids.end(), input.begin(), input.end());
    metadata.positions.insert(metadata.positions.end(), positions.begin(), positions.end());
    metadata.context_lens.push_back(context_len);
    metadata.cu_seqlens_q.push_back(metadata.cu_seqlens_q.back() + seqlen_q);
    metadata.cu_seqlens_k.push_back(metadata.cu_seqlens_k.back() + seqlen_k);
    metadata.max_seqlen_q = std::max(metadata.max_seqlen_q, seqlen_q);
    metadata.max_seqlen_k = std::max(metadata.max_seqlen_k, seqlen_k);
    metadata.valid_slices.push_back(metadata.cu_seqlens_q[metadata.cu_seqlens_q.size() - 2] +
                                    valid_slice);

    std::vector<int> slots;
    if (prefill) {
      const int running_end = req->running_len();
      int first_block = 0;
      while (first_block < static_cast<int>(req->blocks().size()) &&
             req->blocks()[first_block].end <= context_len) {
        ++first_block;
      }
      int last_block = first_block;
      while (last_block < static_cast<int>(req->blocks().size()) &&
             req->blocks()[last_block].start < running_end) {
        ++last_block;
      }
      for (int i = first_block; i < last_block; ++i) {
        const Block& block = req->blocks()[i];
        if (req->block_page_index(block) >= static_cast<int>(req->page_table().size())) {
          break;
        }
        append_block_slots(*req, block, slots);
      }
    } else {
      for (int slot = 0; slot < req->buffer_size(); ++slot) {
        const Block& block = *req->buffer().at(slot);
        if (req->block_page_index(block) >= static_cast<int>(req->page_table().size())) {
          break;
        }
        append_block_slots(*req, block, slots);
      }
    }
    slots.resize(q_len, -1);
    metadata.slot_mapping.insert(metadata.slot_mapping.end(), slots.begin(), slots.end());

    std::vector<std::int32_t> row;
    row.reserve(req->page_table().size());
    for (PageId page : req->page_table()) {
      row.push_back(page.value);
    }
    max_pages = std::max(max_pages, row.size());
    rows.push_back(std::move(row));
  }

  metadata.page_table_cols = static_cast<int>(max_pages);
  metadata.page_tables.reserve(rows.size() * max_pages);
  for (std::vector<std::int32_t>& row : rows) {
    row.resize(max_pages, -1);
    metadata.page_tables.insert(metadata.page_tables.end(), row.begin(), row.end());
  }

  metadata.need_kv_cache_store =
      std::any_of(metadata.slot_mapping.begin(), metadata.slot_mapping.end(),
                  [](int slot) { return slot >= 0; });
  return metadata;
}

}  // namespace diffulex_ctrl
