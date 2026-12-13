#pragma once

#include <cstdint>
#include <vector>

namespace diffulex_ctrl {

struct SimulationConfig {
  int page_size = 32;
  int block_size = 32;
  int buffer_size = 4;
  int prompt_tokens = 4096;
  int generated_tokens = 512;
  int gpu_kv_pages = 64;
  std::int64_t bytes_per_token = 128 * 1024;
  double pcie_gbps = 16.0;
  double compute_us_per_token = 200.0;
};

struct SimulationResult {
  double ar_total_ms = 0.0;
  double ar_stall_ms = 0.0;
  double ar_stall_ratio = 0.0;
  std::int64_t ar_prefetch_bytes = 0;

  double multi_bd_total_ms = 0.0;
  double multi_bd_stall_ms = 0.0;
  double multi_bd_stall_ratio = 0.0;
  std::int64_t multi_bd_prefetch_bytes = 0;
};

// Analytical model: both modes stream the KV pages that do not fit in VRAM.
// AR pays the transfer once per token; MultiBD pays it once per fixed window.
SimulationResult simulate(const SimulationConfig& config);

std::vector<SimulationResult> sweep_pcie(const SimulationConfig& config,
                                         const std::vector<double>& gbps);
std::vector<SimulationResult> sweep_vram(const SimulationConfig& config,
                                         const std::vector<int>& gpu_pages);

}  // namespace diffulex_ctrl
