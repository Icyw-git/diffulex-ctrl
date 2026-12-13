#include <algorithm>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "diffulex_ctrl/kv_prefetch.hpp"
#include "diffulex_ctrl/scheduler.hpp"
#include "diffulex_ctrl/step_metadata.hpp"

namespace {

using diffulex_ctrl::ReqId;
using diffulex_ctrl::RequestState;
using diffulex_ctrl::Scheduler;
using diffulex_ctrl::StepOutput;
using diffulex_ctrl::TokenId;

constexpr TokenId kMaskToken = 99;
constexpr int kHostSlots = 16;

diffulex_ctrl::EngineConfig parity_config(const std::string& scenario) {
  diffulex_ctrl::EngineConfig config;
  config.block_size = 4;
  config.buffer_size = 4;
  config.page_size = 8;
  config.num_pages = 32;
  config.enable_prefix_caching = true;
  config.mask_token_id = kMaskToken;
  config.eos_token_id = scenario == "eos" ? 1141 : -1;
  config.max_model_len = 128;
  config.max_num_reqs = 4;
  config.max_num_batched_tokens = 256;
  config.thresholds.add_block_threshold = 0.5;
  config.thresholds.semi_complete_threshold = 0.5;
  config.thresholds.accept_threshold = 0.5;
  config.thresholds.token_stability_threshold = 0.0;
  return config;
}

std::vector<TokenId> tokens_from(int begin, int count) {
  std::vector<TokenId> tokens;
  for (int i = 0; i < count; ++i) {
    tokens.push_back(begin + i);
  }
  return tokens;
}

StepOutput fill_active(RequestState& req, int step) {
  StepOutput output;
  diffulex_ctrl::RequestUpdate update;
  update.req_id = req.id();

  for (int slot = 0; slot < req.buffer().buffer_size(); ++slot) {
    diffulex_ctrl::Block* block = req.buffer().at(slot);
    if (!block->is_active()) {
      continue;
    }
    diffulex_ctrl::BlockUpdate block_update;
    block_update.block_id = block->id;
    for (int rel = block->editable_start; rel < block->block_size; ++rel) {
      if (req.token_at(block->start + rel) == kMaskToken) {
        block_update.rel_ids.push_back(rel);
        block_update.tokens.push_back(1000 + step * 100 + block->id.value * 10 + rel);
      }
    }
    block_update.has_state = true;
    block_update.committable = true;
    block_update.same_token_ratio = 1.0;
    block_update.all_confident = true;
    update.blocks.push_back(std::move(block_update));
  }

  output.requests.push_back(std::move(update));
  return output;
}

void print_trace(int step, const RequestState& req) {
  std::cout << "S" << step << " R" << req.id().value << ' ' << diffulex_ctrl::to_string(req.status())
            << " reason="
            << (req.completion_reason().empty() ? "-" : req.completion_reason())
            << " n=" << req.num_tokens() << " pages=";
  if (req.page_table().empty()) {
    std::cout << '-';
  } else {
    for (std::size_t i = 0; i < req.page_table().size(); ++i) {
      if (i != 0) {
        std::cout << ',';
      }
      std::cout << req.page_table()[i].value;
    }
  }

  std::cout << " tokens=";
  for (int i = 0; i < req.num_tokens(); ++i) {
    if (i != 0) {
      std::cout << ',';
    }
    std::cout << req.token_at(i);
  }

  std::cout << " blocks=";
  bool first = true;
  for (const diffulex_ctrl::Block& block : req.blocks()) {
    if (!first) {
      std::cout << ';';
    }
    first = false;
    std::cout << block.id.value << ',' << block.start << ',' << block.end << ','
              << diffulex_ctrl::to_string(block.status) << ','
              << diffulex_ctrl::to_string(block.type) << ',' << block.mask_count << ','
              << (block.commit_ready ? 1 : 0);
  }
  std::cout << '\n';
}

void print_metadata(int step, int display_id, int index,
                    const diffulex_ctrl::StepMetadata& metadata) {
  const int begin = metadata.cu_seqlens_q[index];
  const int end = metadata.cu_seqlens_q[index + 1];
  const int valid = metadata.valid_slices[index] - begin;

  std::cout << "M" << step << " R" << display_id << " prefilling="
            << (metadata.is_prefill[index] ? 1 : 0)
            << " seqlen_q=" << (end - begin) << " seqlen_k="
            << (metadata.cu_seqlens_k[index + 1] - metadata.cu_seqlens_k[index])
            << " valid=" << valid << " ctx=" << metadata.context_lens[index]
            << " status=" << metadata.status_table[index] << " prefix="
            << metadata.prefix_lens[index] << " pprefix=" << metadata.padded_prefix_lens[index]
            << " in=";
  for (int i = begin; i < end; ++i) {
    if (i != begin) {
      std::cout << ',';
    }
    std::cout << metadata.input_ids[i];
  }
  std::cout << " pos=";
  for (int i = begin; i < end; ++i) {
    if (i != begin) {
      std::cout << ',';
    }
    std::cout << metadata.positions[i];
  }
  std::cout << " slots=";
  for (int i = begin; i < end; ++i) {
    if (i != begin) {
      std::cout << ',';
    }
    std::cout << metadata.slot_mapping[i];
  }
  std::cout << " pages=";
  const int row_begin = index * metadata.page_table_cols;
  for (int i = 0; i < metadata.page_table_cols; ++i) {
    if (i != 0) {
      std::cout << ',';
    }
    std::cout << metadata.page_tables[row_begin + i];
  }
  std::cout << '\n';
}

void print_segments(const std::vector<diffulex_ctrl::KvSegment>& segments) {
  std::cout << '[';
  for (std::size_t i = 0; i < segments.size(); ++i) {
    if (i != 0) {
      std::cout << ',';
    }
    const diffulex_ctrl::KvSegment& segment = segments[i];
    std::cout << segment.src << ':' << segment.src_begin << '-' << segment.src_end
              << "->" << segment.dst;
  }
  std::cout << ']';
}

void print_pages(const std::vector<std::int32_t>& pages) {
  std::cout << '[';
  for (std::size_t i = 0; i < pages.size(); ++i) {
    if (i != 0) {
      std::cout << ',';
    }
    std::cout << pages[i];
  }
  std::cout << ']';
}

diffulex_ctrl::KvRequestView request_view(const RequestState& req) {
  diffulex_ctrl::KvRequestView view;
  view.block_size = req.block_size();
  view.cache_len = req.cache_len();
  view.page_table.reserve(req.page_table().size());
  for (diffulex_ctrl::PageId page : req.page_table()) {
    view.page_table.push_back(page.value);
  }
  view.block_in_cache.reserve(req.blocks().size());
  for (const diffulex_ctrl::Block& block : req.blocks()) {
    view.block_in_cache.push_back(block.is_in_cache() ? 1 : 0);
  }
  return view;
}

void print_offload(int step, int budget, const diffulex_ctrl::KvPrefetchPlan& plan) {
  std::cout << "O" << step << " budget=" << budget << " demand=" << plan.demand_pages
            << " short=" << plan.shortfall_pages << " wb=";
  print_segments(plan.writeback_segments);
  std::cout << " pf=";
  print_segments(plan.prefetch_segments);
  std::cout << " ev=";
  print_pages(plan.evict_pages);
  std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  const std::string scenario = argc > 1 ? argv[1] : "basic";
  const auto config = parity_config(scenario);
  Scheduler scheduler(config);
  diffulex_ctrl::PageTable offload_pages(config.num_pages, config.page_size, false,
                                         kHostSlots);
  diffulex_ctrl::KvPrefetchPlanner planner(
      offload_pages,
      diffulex_ctrl::KvPlanConfig{config.page_size, 128});

  diffulex_ctrl::SamplingParams params;
  params.max_tokens = scenario == "eos" ? 64 : 24;
  std::vector<TokenId> first_tokens;
  std::vector<TokenId> second_tokens;
  if (scenario == "shared") {
    first_tokens = tokens_from(1, 16);
    second_tokens = tokens_from(1, 16);
  } else if (scenario == "padded") {
    first_tokens = tokens_from(1, 10);
    second_tokens = tokens_from(21, 14);
  } else {
    first_tokens = tokens_from(1, 16);
    second_tokens = tokens_from(101, 16);
  }

  RequestState first(ReqId{0}, std::move(first_tokens), params);
  RequestState second(ReqId{1}, std::move(second_tokens), params);
  scheduler.add(first);
  scheduler.add(second);

  int step = 0;
  while (!scheduler.is_finished() && step < 200) {
    const auto batch = scheduler.schedule();
    for (RequestState* req : batch.reqs) {
      req->step();
    }

    const auto metadata = diffulex_ctrl::build_step_metadata(batch.reqs);
    std::vector<int> order(batch.reqs.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
      order[i] = static_cast<int>(i);
    }
    std::sort(order.begin(), order.end(),
              [&](int lhs, int rhs) { return batch.reqs[lhs]->id().value < batch.reqs[rhs]->id().value; });
    for (int index : order) {
      print_metadata(step, batch.reqs[index]->id().value, index, metadata);
    }

    StepOutput output;
    for (RequestState* req : batch.reqs) {
      output.requests.push_back(fill_active(*req, step).requests.front());
    }
    scheduler.postprocess(batch.reqs, output);

    std::vector<RequestState*> ordered = batch.reqs;
    std::sort(ordered.begin(), ordered.end(),
              [](const RequestState* lhs, const RequestState* rhs) {
                return lhs->id().value < rhs->id().value;
              });
    for (const RequestState* req : ordered) {
      print_trace(step, *req);
    }

    std::vector<diffulex_ctrl::KvRequestView> views;
    views.reserve(batch.reqs.size());
    for (const RequestState* req : batch.reqs) {
      views.push_back(request_view(*req));
    }
    const int budget = step % 3 == 0 ? 2 : 10;
    print_offload(step, budget, planner.plan_views(views, budget));
    planner.complete();
    ++step;
  }
  return 0;
}
