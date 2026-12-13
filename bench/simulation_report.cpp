#include <iostream>
#include <vector>

#include "diffulex_ctrl/simulation.hpp"

int main() {
  diffulex_ctrl::SimulationConfig config;
  config.prompt_tokens = 4096;
  config.generated_tokens = 512;
  config.compute_us_per_token = 100.0;

  std::cout << "pcie_gbps,gpu_pages,ar_stall_ratio,multi_bd_stall_ratio,"
               "ar_prefetch_bytes,multi_bd_prefetch_bytes\n";
  for (double gbps : {8.0, 16.0, 32.0, 64.0}) {
    for (int pages : {32, 64, 128, 256}) {
      config.pcie_gbps = gbps;
      config.gpu_kv_pages = pages;
      const auto result = diffulex_ctrl::simulate(config);
      std::cout << gbps << ',' << pages << ',' << result.ar_stall_ratio << ','
                << result.multi_bd_stall_ratio << ',' << result.ar_prefetch_bytes << ','
                << result.multi_bd_prefetch_bytes << '\n';
    }
  }
  return 0;
}
