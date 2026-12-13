#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "diffulex_ctrl/scheduler.hpp"

namespace {

constexpr diffulex_ctrl::TokenId kMaskToken = 99;

struct Args {
  int requests = 64;
  int rounds = 1;
  int max_reqs = 16;
};

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string key = argv[i];
    const int value = std::atoi(argv[i + 1]);
    if (key == "--requests") {
      args.requests = value;
    } else if (key == "--rounds") {
      args.rounds = value;
    } else if (key == "--max-reqs") {
      args.max_reqs = value;
    }
  }
  return args;
}

diffulex_ctrl::EngineConfig bench_config(int max_reqs) {
  diffulex_ctrl::EngineConfig config;
  config.block_size = 4;
  config.buffer_size = 4;
  config.page_size = 8;
  config.num_pages = 4096;
  config.enable_prefix_caching = true;
  config.mask_token_id = kMaskToken;
  config.eos_token_id = -1;
  config.max_model_len = 256;
  config.max_num_reqs = max_reqs;
  config.max_num_batched_tokens = 4096;
  config.thresholds.add_block_threshold = 0.5;
  config.thresholds.semi_complete_threshold = 0.5;
  config.thresholds.accept_threshold = 0.5;
  config.thresholds.token_stability_threshold = 0.0;
  return config;
}

diffulex_ctrl::RequestUpdate fill_active(diffulex_ctrl::RequestState& req, int step) {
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
  return update;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse_args(argc, argv);
  const auto config = bench_config(args.max_reqs);

  long long scheduler_steps = 0;
  long long request_steps = 0;
  const auto started = std::chrono::steady_clock::now();

  for (int round = 0; round < args.rounds; ++round) {
    diffulex_ctrl::Scheduler scheduler(config);
    std::vector<std::unique_ptr<diffulex_ctrl::RequestState>> requests;
    requests.reserve(args.requests);
    for (int i = 0; i < args.requests; ++i) {
      std::vector<diffulex_ctrl::TokenId> tokens;
      tokens.reserve(32);
      for (int token = 0; token < 32; ++token) {
        tokens.push_back(1 + i * 1000 + token);
      }
      diffulex_ctrl::SamplingParams params;
      params.max_tokens = 32;
      requests.push_back(std::make_unique<diffulex_ctrl::RequestState>(
          diffulex_ctrl::ReqId{static_cast<std::uint64_t>(i)}, std::move(tokens), params));
      scheduler.add(*requests.back());
    }

    int step = 0;
    while (!scheduler.is_finished() && step < 10000) {
      const auto batch = scheduler.schedule();
      request_steps += static_cast<long long>(batch.reqs.size());
      for (diffulex_ctrl::RequestState* req : batch.reqs) {
        req->step();
      }
      diffulex_ctrl::StepOutput output;
      for (diffulex_ctrl::RequestState* req : batch.reqs) {
        output.requests.push_back(fill_active(*req, step));
      }
      scheduler.postprocess(batch.reqs, output);
      ++scheduler_steps;
      ++step;
    }
  }

  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::cout << "{\"requests\":" << args.requests << ",\"rounds\":" << args.rounds
            << ",\"scheduler_steps\":" << scheduler_steps
            << ",\"request_steps\":" << request_steps << ",\"seconds\":" << seconds
            << ",\"steps_per_sec\":" << scheduler_steps / seconds
            << ",\"request_steps_per_sec\":" << request_steps / seconds << "}\n";
  return 0;
}
