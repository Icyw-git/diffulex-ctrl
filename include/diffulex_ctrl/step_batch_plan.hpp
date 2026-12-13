#pragma once

#include <vector>

#include "diffulex_ctrl/kv_prefetch.hpp"
#include "diffulex_ctrl/step_metadata.hpp"

namespace diffulex_ctrl {

// One cross-boundary handoff for a scheduler step.
struct StepBatchPlan {
  StepMetadata metadata;
  KvPrefetchPlan kv;
};

StepBatchPlan build_step_batch_plan(const std::vector<RequestState*>& reqs,
                                    KvPrefetchPlanner& planner,
                                    int vram_budget_pages);

}  // namespace diffulex_ctrl
