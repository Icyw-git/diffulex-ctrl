#include "diffulex_ctrl/step_batch_plan.hpp"

namespace diffulex_ctrl {

StepBatchPlan build_step_batch_plan(const std::vector<RequestState*>& reqs,
                                    KvPrefetchPlanner& planner,
                                    int vram_budget_pages) {
  return StepBatchPlan{build_step_metadata(reqs), planner.plan(reqs, vram_budget_pages)};
}

}  // namespace diffulex_ctrl
