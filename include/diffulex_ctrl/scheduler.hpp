#pragma once

#include <deque>
#include <utility>
#include <vector>

#include "diffulex_ctrl/page_table.hpp"
#include "diffulex_ctrl/request_state.hpp"
#include "diffulex_ctrl/types.hpp"

namespace diffulex_ctrl {

struct BlockUpdate {
  BlockId block_id;
  std::vector<int> rel_ids;
  std::vector<TokenId> tokens;
  std::vector<std::pair<int, TokenId>> rewrites;
  bool has_state = false;
  bool committable = false;
  bool same_as_previous = false;
  double same_token_ratio = 0.0;
  bool all_confident = false;
};

struct RequestUpdate {
  ReqId req_id;
  std::vector<BlockUpdate> blocks;
};

struct StepOutput {
  std::vector<RequestUpdate> requests;
};

struct ScheduleResult {
  std::vector<RequestState*> reqs;
  bool is_prefill = false;
};

class Scheduler {
 public:
  explicit Scheduler(EngineConfig config);

  void add(RequestState& req);
  ScheduleResult schedule();
  void postprocess(const std::vector<RequestState*>& reqs, const StepOutput& output);
  void preempt(RequestState& req);
  bool abort(ReqId req_id);

  bool is_finished() const { return waiting_.empty() && running_.empty(); }
  const EngineConfig& config() const { return config_; }
  PageTable& kv_cache() { return kv_; }

 private:
  static const RequestUpdate* find_update(const StepOutput& output, ReqId req_id);
  static const BlockUpdate* find_block(const RequestUpdate& update, BlockId block_id);

  EngineConfig config_;
  PageTable kv_;
  std::deque<RequestState*> waiting_;
  std::deque<RequestState*> running_;
};

}  // namespace diffulex_ctrl
