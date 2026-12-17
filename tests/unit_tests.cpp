#include <algorithm>
#include <iostream>
#include <vector>

#include "diffulex_ctrl/block_allocator.hpp"
#include "diffulex_ctrl/kv_prefetch.hpp"
#include "diffulex_ctrl/l2_prefix_store.hpp"
#include "diffulex_ctrl/request_state.hpp"
#include "diffulex_ctrl/scheduler.hpp"
#include "diffulex_ctrl/simulation.hpp"
#include "diffulex_ctrl/step_batch_plan.hpp"
#include "diffulex_ctrl/step_metadata.hpp"
#include "diffulex_ctrl/xxhash64.hpp"

namespace {

int failures = 0;

void expect(bool condition, const char* expression, int line) {
  if (!condition) {
    std::cerr << "line " << line << ": check failed: " << expression << '\n';
    ++failures;
  }
}

#define CHECK(expression) expect((expression), #expression, __LINE__)

diffulex_ctrl::EngineConfig make_config(int num_pages = 64) {
  diffulex_ctrl::EngineConfig config;
  config.block_size = 4;
  config.buffer_size = 4;
  config.page_size = 8;
  config.num_pages = num_pages;
  config.host_slots = 32;
  config.enable_prefix_caching = true;
  config.mask_token_id = 99;
  config.eos_token_id = -1;
  config.max_model_len = 256;
  config.max_num_reqs = 8;
  config.max_num_batched_tokens = 1024;
  config.thresholds.add_block_threshold = 0.5;
  config.thresholds.semi_complete_threshold = 0.5;
  config.thresholds.accept_threshold = 0.5;
  config.thresholds.token_stability_threshold = 0.0;
  return config;
}

std::vector<diffulex_ctrl::TokenId> iota_tokens(int begin, int count) {
  std::vector<diffulex_ctrl::TokenId> tokens;
  tokens.reserve(count);
  for (int i = 0; i < count; ++i) {
    tokens.push_back(begin + i);
  }
  return tokens;
}

diffulex_ctrl::StepOutput fill_active_blocks(diffulex_ctrl::RequestState& req, int step) {
  diffulex_ctrl::StepOutput output;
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
      if (req.token_at(block->start + rel) == 99) {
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

void test_fifo_allocator() {
  diffulex_ctrl::FifoAllocator fifo(4);
  CHECK(fifo.size() == 4);
  CHECK(fifo.take_front() == 0);
  CHECK(fifo.take_front() == 1);
  fifo.release(1);
  CHECK(fifo.take_front() == 2);
  fifo.release(0);
  CHECK(fifo.take_front() == 3);
  CHECK(fifo.take_front() == 1);
  CHECK(fifo.take_front() == 0);
  CHECK(fifo.empty());
}

void test_xxh64_vectors() {
  CHECK(diffulex_ctrl::xxh64(nullptr, 0) == 0xEF46DB3751D8E999ULL);
  const auto* abc = reinterpret_cast<const std::uint8_t*>("abc");
  CHECK(diffulex_ctrl::xxh64(abc, 3) == 0x44BC2CF5AD770999ULL);

  const std::vector<diffulex_ctrl::TokenId> tokens{1, 2, 3, 4};
  const diffulex_ctrl::TokenPageView view{tokens.data(), 4};
  const std::uint64_t first = diffulex_ctrl::hash_page(view, std::nullopt);
  const std::uint64_t chained = diffulex_ctrl::hash_page(view, first);
  CHECK(first != chained);
}

void test_fifo_take_specific() {
  diffulex_ctrl::FifoAllocator fifo(4);
  fifo.take(1);
  CHECK(fifo.front() == 0);
  CHECK(fifo.take_front() == 0);
  fifo.release(1);
  CHECK(fifo.front() == 2);
  CHECK(fifo.take_front() == 2);
  CHECK(fifo.take_front() == 3);
  CHECK(fifo.take_front() == 1);
}

void test_buddy_allocator() {
  diffulex_ctrl::BuddyAllocator buddy(16);
  const auto first = buddy.allocate(4);
  CHECK(first.has_value());
  CHECK(first->offset == 0 && first->order == 2);

  const auto second = buddy.allocate(4);
  CHECK(second.has_value());
  CHECK(second->offset == 4);

  const auto third = buddy.allocate(8);
  CHECK(third.has_value());
  CHECK(third->offset == 8 && third->order == 3);

  buddy.release(first->offset, first->order);
  buddy.release(second->offset, second->order);
  const auto merged = buddy.allocate(8);
  CHECK(merged.has_value());
  CHECK(merged->offset == 0);
  CHECK(!buddy.allocate(8).has_value());

  buddy.release(third->offset, third->order);
  const auto tail = buddy.allocate(8);
  CHECK(tail.has_value());
  CHECK(tail->offset == 8);
  CHECK(!buddy.allocate(1).has_value());
}

void test_page_table_prefix_cache() {
  const auto config = make_config(8);
  diffulex_ctrl::SamplingParams params;

  diffulex_ctrl::RequestState first(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  first.init_multi_block(config);
  CHECK(first.num_pages() == 2);

  diffulex_ctrl::PageTable table(8, config.page_size, true);
  table.allocate(first);
  CHECK(first.page_cache_missed().size() == 2);
  CHECK(first.num_cached_tokens() == 0);

  table.free(first);
  CHECK(first.page_cache_missed().empty());

  diffulex_ctrl::RequestState second(diffulex_ctrl::ReqId{1}, iota_tokens(1, 16), params);
  second.init_multi_block(config);
  table.allocate(second);
  CHECK(second.num_cached_tokens() == 16);
  CHECK(second.page_table().size() == 2);
  CHECK(second.page_table()[0].value == 0);
  CHECK(second.page_table()[1].value == 1);
}

void prefill_and_commit(diffulex_ctrl::Scheduler& scheduler, diffulex_ctrl::RequestState& req) {
  const auto batch = scheduler.schedule();
  for (diffulex_ctrl::RequestState* item : batch.reqs) {
    item->step();
  }
  diffulex_ctrl::StepOutput output;
  output.requests.push_back(fill_active_blocks(req, 0).requests.front());
  scheduler.postprocess(batch.reqs, output);
}

void test_kv_plan_pins_demanded_pages() {
  const auto config = make_config(64);
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 32), params);
  scheduler.add(req);
  prefill_and_commit(scheduler, req);
  CHECK(req.page_table().size() == 4);

  diffulex_ctrl::KvPrefetchPlanner planner(
      scheduler.kv_cache(), diffulex_ctrl::KvPlanConfig{config.page_size, 128});

  const auto first = planner.plan({&req}, 10);
  CHECK(first.writeback_segments.size() == 4);
  CHECK(first.writeback_bytes == 4 * 8 * 128);
  CHECK(first.prefetch_segments.empty());
  CHECK(first.evict_pages.empty());
  CHECK(first.demand_pages == 4);
  CHECK(first.shortfall_pages == 0);
  planner.complete();
  CHECK(scheduler.kv_cache().page(req.page_table()[0]).host_valid);

  const auto second = planner.plan({&req}, 2);
  CHECK(second.writeback_segments.empty());
  CHECK(second.prefetch_segments.empty());
  CHECK(second.evict_pages.empty());
  CHECK(second.demand_pages == 4);
  CHECK(second.shortfall_pages == 2);
  planner.complete();
  for (diffulex_ctrl::PageId page : req.page_table()) {
    CHECK(scheduler.kv_cache().page(page).gpu_resident);
  }
}

void test_kv_plan_evicts_only_idle_pages() {
  diffulex_ctrl::PageTable pages(16, 8, false, 16);
  diffulex_ctrl::KvPrefetchPlanner planner(pages,
                                           diffulex_ctrl::KvPlanConfig{8, 128});

  diffulex_ctrl::KvRequestView demanded;
  demanded.block_size = 4;
  demanded.cache_len = 16;
  demanded.page_table = {0, 1};
  demanded.block_in_cache.assign(4, 1);

  diffulex_ctrl::KvRequestView idle = demanded;
  idle.page_table = {2, 3};
  idle.demanded = false;

  const auto first = planner.plan_views({demanded, idle}, 2);
  CHECK(first.demand_pages == 2);
  CHECK(first.shortfall_pages == 0);
  CHECK(first.writeback_segments.size() == 4);
  CHECK(first.evict_pages == std::vector<std::int32_t>({2, 3}));
  planner.complete();
  CHECK(pages.page(diffulex_ctrl::PageId{2}).host_valid);
  CHECK(!pages.page(diffulex_ctrl::PageId{2}).gpu_resident);
  CHECK(pages.page(diffulex_ctrl::PageId{0}).gpu_resident);

  diffulex_ctrl::KvRequestView resumed = idle;
  resumed.demanded = true;
  const auto second = planner.plan_views({demanded, resumed}, 10);
  CHECK(second.prefetch_segments.size() == 2);
  planner.complete();
  CHECK(pages.page(diffulex_ctrl::PageId{2}).gpu_resident);
  CHECK(pages.page(diffulex_ctrl::PageId{3}).gpu_resident);
}

void test_kv_plan_keeps_shared_pages_resident() {
  diffulex_ctrl::PageTable pages(16, 8, false, 16);
  diffulex_ctrl::KvPrefetchPlanner planner(pages,
                                           diffulex_ctrl::KvPlanConfig{8, 128});

  diffulex_ctrl::KvRequestView demanded;
  demanded.block_size = 4;
  demanded.cache_len = 32;
  demanded.page_table = {0, 1, 2, 3};
  demanded.block_in_cache.assign(8, 1);

  diffulex_ctrl::KvRequestView idle = demanded;
  idle.page_table = {2, 3, 4, 5};
  idle.demanded = false;

  const auto plan = planner.plan_views({demanded, idle}, 2);
  CHECK(plan.demand_pages == 4);
  CHECK(plan.evict_pages == std::vector<std::int32_t>({4, 5}));
  CHECK(plan.prefetch_segments.empty());
}

void test_kv_release_unseen_pages() {
  diffulex_ctrl::PageTable pages(16, 8, false, 2);
  diffulex_ctrl::KvPrefetchPlanner planner(pages,
                                           diffulex_ctrl::KvPlanConfig{8, 128});

  diffulex_ctrl::KvRequestView view;
  view.block_size = 4;
  view.cache_len = 16;
  view.page_table = {0, 1};
  view.block_in_cache.assign(4, 1);

  planner.release_unseen_pages({0, 1});
  CHECK(planner.plan_views({view}, 8).writeback_segments.size() == 2);
  planner.complete();
  CHECK(pages.num_free_host_slots() == 0);

  planner.release_unseen_pages({});
  CHECK(pages.num_free_host_slots() == 2);
  CHECK(!pages.page(diffulex_ctrl::PageId{0}).host_valid);
  CHECK(pages.page(diffulex_ctrl::PageId{0}).gpu_resident);

  const auto again = planner.plan_views({view}, 8);
  CHECK(again.writeback_segments.size() == 2);
}

void test_kv_plan_deduplicates_shared_pages() {
  const auto config = make_config(64);
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState first(diffulex_ctrl::ReqId{0}, iota_tokens(1, 32), params);
  diffulex_ctrl::RequestState second(diffulex_ctrl::ReqId{1}, iota_tokens(1, 32), params);
  scheduler.add(first);
  scheduler.add(second);
  prefill_and_commit(scheduler, first);

  diffulex_ctrl::KvPrefetchPlanner planner(
      scheduler.kv_cache(), diffulex_ctrl::KvPlanConfig{config.page_size, 128});
  const auto plan = planner.plan({&first, &second}, 8);
  CHECK(plan.writeback_segments.size() == 4);
  CHECK(first.page_table() == second.page_table());
}

void test_kv_plan_host_capacity() {
  auto config = make_config(64);
  config.host_slots = 2;
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 32), params);
  scheduler.add(req);
  prefill_and_commit(scheduler, req);

  diffulex_ctrl::KvPrefetchPlanner planner(
      scheduler.kv_cache(), diffulex_ctrl::KvPlanConfig{config.page_size, 128});
  const auto plan = planner.plan({&req}, 10);
  CHECK(plan.writeback_segments.size() == 2);
  CHECK(scheduler.kv_cache().num_free_host_slots() == 0);
}

void test_kv_plan_request_view() {
  diffulex_ctrl::PageTable pages(64, 8, false, 32);
  diffulex_ctrl::KvPrefetchPlanner planner(
      pages, diffulex_ctrl::KvPlanConfig{8, 128});
  diffulex_ctrl::KvRequestView view;
  view.block_size = 4;
  view.cache_len = 32;
  view.page_table = {0, 1, 2, 3};
  view.block_in_cache.assign(8, 1);

  const auto first = planner.plan_views({view}, 10);
  CHECK(first.writeback_segments.size() == 4);
  CHECK(first.writeback_bytes == 4 * 8 * 128);
  planner.complete();

  const auto second = planner.plan_views({view}, 2);
  CHECK(second.evict_pages.empty());
  CHECK(second.shortfall_pages == 2);
  CHECK(second.prefetch_segments.empty());
}

void test_kv_host_slot_reclaimed_on_free() {
  auto config = make_config(64);
  config.host_slots = 4;
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 32), params);
  scheduler.add(req);
  prefill_and_commit(scheduler, req);

  diffulex_ctrl::KvPrefetchPlanner planner(
      scheduler.kv_cache(), diffulex_ctrl::KvPlanConfig{config.page_size, 128});
  CHECK(planner.plan({&req}, 10).writeback_segments.size() == 4);
  CHECK(planner.has_in_flight());
  planner.complete();
  CHECK(!planner.has_in_flight());
  CHECK(scheduler.kv_cache().num_free_host_slots() == 0);

  const std::vector<diffulex_ctrl::PageId> pages = req.page_table();
  CHECK(scheduler.abort(req.id()));
  CHECK(scheduler.kv_cache().num_free_host_slots() == 4);
  for (diffulex_ctrl::PageId page : pages) {
    CHECK(scheduler.kv_cache().page(page).host_slot == -1);
  }
}

void test_simulation_amortization() {
  diffulex_ctrl::SimulationConfig config;
  config.prompt_tokens = 4096;
  config.generated_tokens = 512;
  config.gpu_kv_pages = 64;
  config.pcie_gbps = 8.0;
  config.compute_us_per_token = 100.0;

  const auto baseline = diffulex_ctrl::simulate(config);
  CHECK(baseline.ar_stall_ratio > baseline.multi_bd_stall_ratio);
  CHECK(baseline.ar_prefetch_bytes > baseline.multi_bd_prefetch_bytes);
  CHECK(baseline.ar_prefetch_bytes > 0);
  CHECK(baseline.multi_bd_stall_ratio > 0.0);

  diffulex_ctrl::SimulationConfig fast = config;
  fast.pcie_gbps = 64.0;
  CHECK(diffulex_ctrl::simulate(fast).ar_stall_ratio < baseline.ar_stall_ratio);

  diffulex_ctrl::SimulationConfig wide = config;
  wide.buffer_size = 8;
  CHECK(diffulex_ctrl::simulate(wide).multi_bd_stall_ratio <
        baseline.multi_bd_stall_ratio);

  diffulex_ctrl::SimulationConfig ample = config;
  ample.gpu_kv_pages = 100000;
  const auto resident = diffulex_ctrl::simulate(ample);
  CHECK(resident.ar_stall_ratio == 0.0);
  CHECK(resident.multi_bd_stall_ratio == 0.0);

  CHECK(diffulex_ctrl::sweep_pcie(config, {8.0, 16.0, 32.0}).size() == 3);
  CHECK(diffulex_ctrl::sweep_vram(config, {32, 64, 128}).size() == 3);
}

void test_request_initial_layout() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  req.init_multi_block(config);
  CHECK(req.blocks().size() == 8);
  CHECK(req.buffer().num_valid() == 0);
  CHECK(req.buffer().count(diffulex_ctrl::BlockStatus::Dummy) == 4);
  CHECK(req.to_cache_len() == 16);
  CHECK(req.num_pages() == 2);

  req.make_pending();
  req.step();
  CHECK(req.is_prefilling());
  req.postprocess();
  CHECK(req.in_cache_len() == 16);

  req.step();
  CHECK(req.is_decoding());
  CHECK(req.buffer().count(diffulex_ctrl::BlockStatus::Active) == 1);
  CHECK(req.buffer().num_valid() == 1);
}

void test_request_padded_layout() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 10), params);
  req.init_multi_block(config);
  CHECK(req.blocks().size() == 6);
  CHECK(req.prefix_len() == 10);
  CHECK(req.blocks()[2].editable_start == 2);
  CHECK(req.blocks()[2].is_active());
  CHECK(req.blocks()[2].mask_count == 2);
  CHECK(req.buffer().count(diffulex_ctrl::BlockStatus::Active) == 1);
  CHECK(req.buffer().count(diffulex_ctrl::BlockStatus::Dummy) == 3);
}

void test_step_metadata_prefill() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  scheduler.add(req);

  const auto batch = scheduler.schedule();
  for (diffulex_ctrl::RequestState* item : batch.reqs) {
    item->step();
  }

  const auto metadata = diffulex_ctrl::build_step_metadata(batch.reqs);
  CHECK(metadata.num_reqs() == 1);
  CHECK(metadata.num_tokens() == 16);
  CHECK(metadata.is_prefill[0]);
  CHECK(metadata.status_table[0] == 0);
  CHECK(metadata.context_lens[0] == 0);
  CHECK(metadata.cu_seqlens_q.size() == 2);
  CHECK(metadata.cu_seqlens_q[0] == 0 && metadata.cu_seqlens_q[1] == 16);
  CHECK(metadata.valid_slices[0] == 16);
  CHECK(metadata.slot_mapping.size() == 16);
  CHECK(metadata.slot_mapping.front() == 0);
  CHECK(metadata.slot_mapping.back() == 15);
  CHECK(metadata.page_table_cols >= 2);
  CHECK(metadata.page_tables.size() ==
        static_cast<std::size_t>(metadata.num_reqs() * metadata.page_table_cols));
  CHECK(metadata.need_kv_cache_store);
}

void test_step_metadata_decode() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  scheduler.add(req);

  bool saw_decode = false;
  bool saw_decode_store = false;

  for (int step = 0; step < 6 && !scheduler.is_finished(); ++step) {
    const auto batch = scheduler.schedule();
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      item->step();
    }

    const auto metadata = diffulex_ctrl::build_step_metadata(batch.reqs);
    CHECK(metadata.positions.size() == static_cast<std::size_t>(metadata.num_tokens()));
    CHECK(metadata.slot_mapping.size() == static_cast<std::size_t>(metadata.num_tokens()));
    CHECK(metadata.cu_seqlens_q.back() == metadata.num_tokens());
    CHECK(metadata.cu_seqlens_k.back() == metadata.num_tokens());
    CHECK(metadata.page_tables.size() ==
          static_cast<std::size_t>(metadata.num_reqs() * metadata.page_table_cols));

    if (!metadata.is_prefill[0]) {
      saw_decode = true;
      CHECK(metadata.status_table[0] == 1);
      CHECK(metadata.context_lens[0] >= 16);
      CHECK(metadata.input_ids.size() == 16);
      CHECK(metadata.positions.front() == metadata.context_lens[0]);
      CHECK(metadata.positions.back() == metadata.context_lens[0] + 15);
      if (std::any_of(metadata.slot_mapping.begin(), metadata.slot_mapping.end(),
                      [](int slot) { return slot >= 0; })) {
        saw_decode_store = true;
      }
    }

    diffulex_ctrl::StepOutput output;
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      output.requests.push_back(fill_active_blocks(*item, step).requests.front());
    }
    scheduler.postprocess(batch.reqs, output);
  }

  CHECK(saw_decode);
  CHECK(saw_decode_store);
}

void test_step_batch_plan() {
  const auto config = make_config(64);
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 32), params);
  scheduler.add(req);
  prefill_and_commit(scheduler, req);

  diffulex_ctrl::KvPrefetchPlanner planner(
      scheduler.kv_cache(), diffulex_ctrl::KvPlanConfig{config.page_size, 128});
  const auto plan = diffulex_ctrl::build_step_batch_plan({&req}, planner, 10);
  CHECK(plan.metadata.num_reqs() == 1);
  CHECK(plan.kv.writeback_segments.size() == 4);
}

void test_single_request_finishes() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 20;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  scheduler.add(req);

  int steps = 0;
  while (!scheduler.is_finished() && steps < 200) {
    const auto batch = scheduler.schedule();
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      item->step();
    }
    diffulex_ctrl::StepOutput output;
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      output.requests.push_back(fill_active_blocks(*item, steps).requests.front());
    }
    scheduler.postprocess(batch.reqs, output);
    ++steps;
  }

  CHECK(scheduler.is_finished());
  CHECK(req.is_finished());
  CHECK(req.completion_reason() == "max_new_tokens_reached");
  CHECK(scheduler.kv_cache().num_free_pages() == scheduler.kv_cache().capacity());
}

void test_two_requests_finish() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 20;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState first(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  diffulex_ctrl::RequestState second(diffulex_ctrl::ReqId{1}, iota_tokens(41, 16), params);
  scheduler.add(first);
  scheduler.add(second);

  int steps = 0;
  while (!scheduler.is_finished() && steps < 200) {
    const auto batch = scheduler.schedule();
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      item->step();
    }
    diffulex_ctrl::StepOutput output;
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      output.requests.push_back(fill_active_blocks(*item, steps).requests.front());
    }
    scheduler.postprocess(batch.reqs, output);
    ++steps;
  }

  CHECK(scheduler.is_finished());
  CHECK(first.is_finished());
  CHECK(second.is_finished());
  CHECK(scheduler.kv_cache().num_free_pages() == scheduler.kv_cache().capacity());
}

void test_preempt_and_resume() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 32;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  scheduler.add(req);

  int steps = 0;
  bool preempted = false;
  while (!scheduler.is_finished() && steps < 200) {
    const auto batch = scheduler.schedule();
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      item->step();
    }
    diffulex_ctrl::StepOutput output;
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      output.requests.push_back(fill_active_blocks(*item, steps).requests.front());
    }
    scheduler.postprocess(batch.reqs, output);

    if (!preempted && req.is_decoding() && req.nfe() >= 3) {
      scheduler.preempt(req);
      CHECK(req.is_waiting());
      CHECK(req.is_preempted());
      preempted = true;
    }
    ++steps;
  }

  CHECK(preempted);
  CHECK(scheduler.is_finished());
  CHECK(req.is_finished());
}

void test_abort_waiting_request() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 20;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{7}, iota_tokens(1, 16), params);
  scheduler.add(req);

  CHECK(scheduler.abort(diffulex_ctrl::ReqId{7}));
  CHECK(req.is_finished());
  CHECK(req.completion_reason() == "aborted");
  CHECK(scheduler.is_finished());
}

void test_abort_running_request() {
  const auto config = make_config();
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 20;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{8}, iota_tokens(1, 16), params);
  scheduler.add(req);

  const auto batch = scheduler.schedule();
  CHECK(batch.reqs.size() == 1);
  CHECK(scheduler.abort(diffulex_ctrl::ReqId{8}));
  CHECK(req.is_finished());
  CHECK(req.completion_reason() == "aborted");
  CHECK(scheduler.is_finished());
  CHECK(scheduler.kv_cache().num_free_pages() == scheduler.kv_cache().capacity());
}

void test_eos_completion() {
  auto config = make_config();
  config.eos_token_id = 1141;
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 64;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState req(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  scheduler.add(req);

  int steps = 0;
  while (!scheduler.is_finished() && steps < 100) {
    const auto batch = scheduler.schedule();
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      item->step();
    }
    diffulex_ctrl::StepOutput output;
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      output.requests.push_back(fill_active_blocks(*item, steps).requests.front());
    }
    scheduler.postprocess(batch.reqs, output);
    ++steps;
  }

  CHECK(scheduler.is_finished());
  CHECK(req.completion_reason() == "eos_token_generated");
}

void test_page_exhaustion_preempts() {
  const auto config = make_config(4);
  diffulex_ctrl::SamplingParams params;
  params.max_tokens = 24;

  diffulex_ctrl::Scheduler scheduler(config);
  diffulex_ctrl::RequestState first(diffulex_ctrl::ReqId{0}, iota_tokens(1, 16), params);
  diffulex_ctrl::RequestState second(diffulex_ctrl::ReqId{1}, iota_tokens(41, 16), params);
  scheduler.add(first);
  scheduler.add(second);

  int steps = 0;
  while (!scheduler.is_finished() && steps < 500) {
    const auto batch = scheduler.schedule();
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      item->step();
    }
    diffulex_ctrl::StepOutput output;
    for (diffulex_ctrl::RequestState* item : batch.reqs) {
      output.requests.push_back(fill_active_blocks(*item, steps).requests.front());
    }
    scheduler.postprocess(batch.reqs, output);
    ++steps;
  }

  CHECK(scheduler.is_finished());
  CHECK(first.is_finished());
  CHECK(second.is_finished());
  CHECK(scheduler.kv_cache().num_free_pages() == scheduler.kv_cache().capacity());
}

void test_l2_prefix_store() {
  using diffulex_ctrl::L2InsertPlan;
  using diffulex_ctrl::L2MatchResult;
  using diffulex_ctrl::L2PrefixStore;
  using diffulex_ctrl::TokenId;
  using diffulex_ctrl::TokenPageView;
  using diffulex_ctrl::hash_page;

  L2PrefixStore store(3, 4);
  const std::vector<TokenId> seq_a = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  const auto hashes = store.hash_token_pages(seq_a);
  CHECK(hashes.size() == 2);
  const auto h0 = hash_page(TokenPageView{seq_a.data(), 4}, std::nullopt);
  const auto h1 = hash_page(TokenPageView{seq_a.data() + 4, 4}, h0);
  CHECK(hashes[0] == h0 && hashes[1] == h1);

  // Reserve and abort returns slots cleanly.
  const L2InsertPlan aborted = store.reserve_insert(seq_a, 2);
  CHECK(aborted.host_slots.size() == 2);
  CHECK(store.num_pinned_slots() == 2);
  store.abort_insert(aborted.host_slots);
  CHECK(store.num_pinned_slots() == 0);
  CHECK(store.num_free_slots() == 3);
  CHECK(store.num_valid_pages() == 0);

  // Reserve and commit seq_a (2 pages -> slots 0, 1).
  const L2InsertPlan ins_a = store.reserve_insert(seq_a, 2);
  CHECK(ins_a.page_indices == (std::vector<std::int32_t>{0, 1}));
  CHECK(store.match_prefix(seq_a, false).matched_pages == 0);  // uncommitted
  store.commit_insert(ins_a.host_slots);
  CHECK(store.num_valid_pages() == 2);
  CHECK(store.num_free_slots() == 1);
  CHECK(store.num_pinned_slots() == 0);

  // Duplicate insert is skipped with zero extra slots.
  const L2InsertPlan dup = store.reserve_insert(seq_a, 2);
  CHECK(dup.page_indices.empty());
  CHECK(dup.already_cached == 2);

  // Match and pin seq_a's 2 pages, leaving only 1 unpinned free slot (slot 2).
  const L2MatchResult hit_a = store.match_prefix(seq_a, true);
  CHECK(hit_a.matched_pages == 2);
  CHECK(store.num_pinned_slots() == 2);

  // Insert seq_b (2 pages) while seq_a is pinned: only 1 page fits, pinned slots protected.
  const std::vector<TokenId> seq_b = {11, 12, 13, 14, 15, 16, 17, 18};
  const L2InsertPlan ins_b = store.reserve_insert(seq_b, 2);
  CHECK(ins_b.page_indices.size() == 1);
  store.commit_insert(ins_b.host_slots);
  CHECK(store.num_valid_pages() == 3);
  CHECK(store.match_prefix(seq_a, false).matched_pages == 2);

  // Unpin seq_a, touch seq_a (MRU), then insert seq_c -> evicts seq_b (LRU).
  store.unpin(hit_a.host_slots);
  CHECK(store.num_pinned_slots() == 0);
  CHECK(store.match_prefix(seq_a, false).matched_pages == 2);
  const std::vector<TokenId> seq_c = {21, 22, 23, 24};
  const L2InsertPlan ins_c = store.reserve_insert(seq_c, 1);
  CHECK(ins_c.evicted == 1);
  store.commit_insert(ins_c.host_slots);
  CHECK(store.match_prefix(seq_b, false).matched_pages == 0);
  CHECK(store.match_prefix(seq_a, false).matched_pages == 2);
  CHECK(store.match_prefix(seq_c, false).matched_pages == 1);
  CHECK(store.num_valid_pages() + store.num_free_slots() == store.capacity());
}

}  // namespace

int main() {
  test_xxh64_vectors();
  test_fifo_allocator();
  test_fifo_take_specific();
  test_buddy_allocator();
  test_page_table_prefix_cache();
  test_kv_plan_pins_demanded_pages();
  test_kv_plan_evicts_only_idle_pages();
  test_kv_plan_keeps_shared_pages_resident();
  test_kv_release_unseen_pages();
  test_kv_plan_deduplicates_shared_pages();
  test_kv_plan_host_capacity();
  test_kv_plan_request_view();
  test_kv_host_slot_reclaimed_on_free();
  test_simulation_amortization();
  test_request_initial_layout();
  test_request_padded_layout();
  test_step_metadata_prefill();
  test_step_metadata_decode();
  test_step_batch_plan();
  test_single_request_finishes();
  test_two_requests_finish();
  test_preempt_and_resume();
  test_abort_waiting_request();
  test_abort_running_request();
  test_eos_completion();
  test_page_exhaustion_preempts();
  test_l2_prefix_store();

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
