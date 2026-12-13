#include "diffulex_ctrl/simulation.hpp"

#include <algorithm>
#include <cmath>

namespace diffulex_ctrl {
namespace {

constexpr double kMicrosecondsPerSecond = 1e6;
constexpr double kBytesPerGigabyte = 1e9;

double transfer_us(std::int64_t bytes, double gbps) {
  if (bytes <= 0 || gbps <= 0.0) {
    return 0.0;
  }
  return static_cast<double>(bytes) / (gbps * kBytesPerGigabyte) * kMicrosecondsPerSecond;
}

std::int64_t missing_bytes(const SimulationConfig& config, int context_tokens) {
  const int needed_pages = (context_tokens + config.page_size - 1) / config.page_size;
  const int missing_pages = std::max(0, needed_pages - config.gpu_kv_pages);
  return static_cast<std::int64_t>(missing_pages) * config.page_size * config.bytes_per_token;
}

void finalize_ratio(SimulationResult& result) {
  result.ar_stall_ratio =
      result.ar_total_ms > 0.0 ? result.ar_stall_ms / result.ar_total_ms : 0.0;
  result.multi_bd_stall_ratio =
      result.multi_bd_total_ms > 0.0 ? result.multi_bd_stall_ms / result.multi_bd_total_ms : 0.0;
}

}  // namespace

SimulationResult simulate(const SimulationConfig& config) {
  SimulationResult result;
  if (config.generated_tokens <= 0) {
    return result;
  }

  const double compute_us = config.compute_us_per_token;
  for (int i = 0; i < config.generated_tokens; ++i) {
    const std::int64_t bytes = missing_bytes(config, config.prompt_tokens + i);
    const double prefetch_us = transfer_us(bytes, config.pcie_gbps);
    const double stall_us = std::max(0.0, prefetch_us - compute_us);
    result.ar_total_ms += (compute_us + stall_us) / 1000.0;
    result.ar_stall_ms += stall_us / 1000.0;
    result.ar_prefetch_bytes += bytes;
  }

  const int window = config.block_size * config.buffer_size;
  const int steps = (config.generated_tokens + window - 1) / window;
  for (int step = 0; step < steps; ++step) {
    const int generated = std::min(config.generated_tokens, (step + 1) * window);
    const std::int64_t bytes = missing_bytes(config, config.prompt_tokens + generated);
    const double prefetch_us = transfer_us(bytes, config.pcie_gbps);
    const double window_compute_us = compute_us * window;
    const double stall_us = std::max(0.0, prefetch_us - window_compute_us);
    result.multi_bd_total_ms += (window_compute_us + stall_us) / 1000.0;
    result.multi_bd_stall_ms += stall_us / 1000.0;
    result.multi_bd_prefetch_bytes += bytes;
  }

  finalize_ratio(result);
  return result;
}

std::vector<SimulationResult> sweep_pcie(const SimulationConfig& config,
                                         const std::vector<double>& gbps) {
  std::vector<SimulationResult> results;
  results.reserve(gbps.size());
  for (double value : gbps) {
    SimulationConfig candidate = config;
    candidate.pcie_gbps = value;
    results.push_back(simulate(candidate));
  }
  return results;
}

std::vector<SimulationResult> sweep_vram(const SimulationConfig& config,
                                         const std::vector<int>& gpu_pages) {
  std::vector<SimulationResult> results;
  results.reserve(gpu_pages.size());
  for (int value : gpu_pages) {
    SimulationConfig candidate = config;
    candidate.gpu_kv_pages = value;
    results.push_back(simulate(candidate));
  }
  return results;
}

}  // namespace diffulex_ctrl
