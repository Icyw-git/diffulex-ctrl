#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "diffulex_ctrl/kv_prefetch.hpp"

namespace {

int arg_int(int argc, char** argv, const std::string& name, int fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return std::stoi(argv[i + 1]);
    }
  }
  return fallback;
}

}  // namespace

int main(int argc, char** argv) {
  const int requests = arg_int(argc, argv, "--requests", 16);
  const int pages_per_req = arg_int(argc, argv, "--pages-per-req", 4096);
  const int page_size = arg_int(argc, argv, "--page-size", 8);
  const int steps = arg_int(argc, argv, "--steps", 20);
  const int churn = arg_int(argc, argv, "--churn", 0);

  const int num_pages = requests * pages_per_req;
  diffulex_ctrl::PageTable pages(num_pages, page_size, false, num_pages);
  diffulex_ctrl::KvPrefetchPlanner planner(
      pages, diffulex_ctrl::KvPlanConfig{page_size, 128});

  std::vector<diffulex_ctrl::KvRequestView> views(requests);
  for (int r = 0; r < requests; ++r) {
    diffulex_ctrl::KvRequestView& view = views[r];
    view.block_size = 4;
    view.cache_len = pages_per_req * page_size;
    view.page_table.resize(pages_per_req);
    for (int p = 0; p < pages_per_req; ++p) {
      view.page_table[p] = r * pages_per_req + p;
    }
    view.block_in_cache.assign(view.cache_len / view.block_size, 1);
    view.demanded = true;
  }

  const int half = requests / 2;
  const int demand_pages = std::max(half, requests - half);
  const int budget = churn ? demand_pages * pages_per_req : num_pages;

  const auto run_step = [&](int step) {
    if (churn) {
      for (int r = 0; r < requests; ++r) {
        const bool first_half = r < half;
        views[r].demanded = (step % 2 == 0) ? first_half : !first_half;
      }
    }
    auto plan = planner.plan_views(views, budget);
    planner.complete();
    return plan;
  };

  run_step(0);
  std::int64_t sink = 0;
  const auto started = std::chrono::steady_clock::now();
  for (int step = 0; step < steps; ++step) {
    const auto plan = run_step(step);
    sink += plan.writeback_bytes + plan.prefetch_bytes + plan.evict_bytes;
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  const std::int64_t pages_scanned =
      static_cast<std::int64_t>(requests) * pages_per_req * steps;

  std::cout << "{\n"
            << "  \"requests\": " << requests << ",\n"
            << "  \"pages_per_req\": " << pages_per_req << ",\n"
            << "  \"page_size\": " << page_size << ",\n"
            << "  \"steps\": " << steps << ",\n"
            << "  \"churn\": " << (churn != 0 ? "true" : "false") << ",\n"
            << "  \"seconds\": " << seconds << ",\n"
            << "  \"us_per_step\": "
            << (seconds * 1e6 / static_cast<double>(steps)) << ",\n"
            << "  \"ns_per_page\": "
            << (seconds * 1e9 / static_cast<double>(pages_scanned)) << ",\n"
            << "  \"bytes_processed\": " << sink << "\n"
            << "}\n";
  return 0;
}
