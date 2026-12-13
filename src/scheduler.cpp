#include "diffulex_ctrl/scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace diffulex_ctrl {

Scheduler::Scheduler(EngineConfig config)
    : config_(config),
      kv_(config.num_pages, config.page_size, config.enable_prefix_caching,
          config.host_slots) {}

void Scheduler::add(RequestState& req) {
  req.init_multi_block(config_);
  waiting_.push_back(&req);
}

const RequestUpdate* Scheduler::find_update(const StepOutput& output, ReqId req_id) {
  for (const RequestUpdate& update : output.requests) {
    if (update.req_id == req_id) {
      return &update;
    }
  }
  return nullptr;
}

const BlockUpdate* Scheduler::find_block(const RequestUpdate& update, BlockId block_id) {
  for (const BlockUpdate& block : update.blocks) {
    if (block.block_id == block_id) {
      return &block;
    }
  }
  return nullptr;
}

ScheduleResult Scheduler::schedule() {
  std::vector<RequestState*> scheduled;
  int num_reqs = 0;
  int num_batched_tokens = 0;

  while (!waiting_.empty() && num_reqs < config_.max_num_reqs &&
         static_cast<int>(running_.size()) < config_.max_num_reqs) {
    RequestState* req = waiting_.front();
    const int projected = req->num_tokens() + config_.block_size;
    if (num_batched_tokens + projected > config_.max_num_batched_tokens ||
        !kv_.can_allocate(*req)) {
      break;
    }

    ++num_reqs;
    kv_.allocate(*req);
    req->apply_cached_prefix_pages();
    if (req->is_preempted()) {
      if (!kv_.can_append(*req)) {
        kv_.free(*req);
        --num_reqs;
        break;
      }
      kv_.may_append(*req);
    }

    num_batched_tokens += projected - req->num_cached_tokens();
    req->make_pending();
    waiting_.pop_front();
    running_.push_back(req);
    scheduled.push_back(req);
  }

  if (!scheduled.empty()) {
    return ScheduleResult{std::move(scheduled), true};
  }

  while (!running_.empty() && num_reqs < config_.max_num_reqs) {
    RequestState* req = running_.front();
    running_.pop_front();
    bool can_run = kv_.can_append(*req);
    while (!can_run) {
      if (!running_.empty()) {
        RequestState* victim = running_.back();
        running_.pop_back();
        preempt(*victim);
        can_run = kv_.can_append(*req);
      } else {
        preempt(*req);
        can_run = false;
        break;
      }
    }
    if (can_run) {
      ++num_reqs;
      kv_.may_append(*req);
      scheduled.push_back(req);
    }
  }

  if (scheduled.empty()) {
    throw std::runtime_error("Scheduler: unable to schedule any request in decode");
  }

  for (auto it = scheduled.rbegin(); it != scheduled.rend(); ++it) {
    running_.push_front(*it);
  }
  return ScheduleResult{std::move(scheduled), false};
}

void Scheduler::preempt(RequestState& req) {
  const auto it = std::find(running_.begin(), running_.end(), &req);
  if (it != running_.end()) {
    running_.erase(it);
  }
  req.preempt();
  kv_.free(req);
  waiting_.push_front(&req);
}

void Scheduler::postprocess(const std::vector<RequestState*>& reqs, const StepOutput& output) {
  for (RequestState* req : reqs) {
    req->reset_new_tokens();
    const RequestUpdate* update = find_update(output, req->id());

    if (update != nullptr) {
      for (const BlockUpdate& block_update : update->blocks) {
        Block& block = req->block(block_update.block_id);
        for (std::size_t i = 0; i < block_update.rel_ids.size(); ++i) {
          req->write_token(block, block_update.rel_ids[i], block_update.tokens[i]);
        }
        req->add_new_tokens(static_cast<int>(block_update.rel_ids.size()));
        for (const auto& [rel_idx, token] : block_update.rewrites) {
          const TokenId old_token = req->token_at(block.start + rel_idx);
          req->write_token(block, rel_idx, token);
          req->on_block_token_rewrite(block, old_token, token);
        }
      }
    }

    for (Block& block : req->blocks()) {
      if (!block.is_active()) {
        continue;
      }
      const BlockUpdate* block_update =
          update != nullptr ? find_block(*update, block.id) : nullptr;
      if (block_update != nullptr && block_update->has_state) {
        block.commit_ready = block_update->committable;
        block.same_as_previous = block_update->same_as_previous;
        block.same_token_ratio = block_update->same_token_ratio;
        block.all_confident = block_update->all_confident;
      } else if (block.is_complete()) {
        block.commit_ready = true;
        block.same_token_ratio = 1.0;
      }
    }

    req->postprocess();
    req->advance_nfe();
    req->update_auto_max_nfe();

    if (req->max_new_tokens_reached() || req->max_model_len_reached() ||
        req->max_nfe_reached() || req->max_repetition_run_reached()) {
      if (req->max_new_tokens_reached()) {
        req->force_deactivate("max_new_tokens_reached");
      } else if (req->max_model_len_reached()) {
        req->force_deactivate("max_model_len_reached");
      } else if (req->max_nfe_reached()) {
        req->force_deactivate("max_nfe_reached");
      } else {
        req->force_deactivate("max_repetition_run_reached");
      }
    }

    if (req->is_completed()) {
      if (req->completion_reason().empty()) {
        req->force_deactivate("completed_without_reason");
      }
      req->finish();
      kv_.free(*req);
      const auto it = std::find(running_.begin(), running_.end(), req);
      if (it != running_.end()) {
        running_.erase(it);
      }
    }
  }
}

bool Scheduler::abort(ReqId req_id) {
  for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
    if ((*it)->id() == req_id) {
      (*it)->force_deactivate("aborted");
      (*it)->finish();
      waiting_.erase(it);
      return true;
    }
  }
  for (auto it = running_.begin(); it != running_.end(); ++it) {
    if ((*it)->id() == req_id) {
      (*it)->force_deactivate("aborted");
      (*it)->finish();
      kv_.free(**it);
      running_.erase(it);
      return true;
    }
  }
  return false;
}

}  // namespace diffulex_ctrl
