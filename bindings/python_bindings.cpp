#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "diffulex_ctrl/l2_prefix_store.hpp"
#include "diffulex_ctrl/scheduler.hpp"
#include "diffulex_ctrl/step_batch_plan.hpp"

namespace py = pybind11;

namespace {

using diffulex_ctrl::BlockUpdate;
using diffulex_ctrl::EngineConfig;
using diffulex_ctrl::KvPlanConfig;
using diffulex_ctrl::KvPrefetchPlanner;
using diffulex_ctrl::KvRequestView;
using diffulex_ctrl::KvSegment;
using diffulex_ctrl::L2InsertPlan;
using diffulex_ctrl::L2MatchResult;
using diffulex_ctrl::L2PrefixStore;
using diffulex_ctrl::ReqId;
using diffulex_ctrl::RequestState;
using diffulex_ctrl::RequestUpdate;
using diffulex_ctrl::SamplingParams;
using diffulex_ctrl::Scheduler;
using diffulex_ctrl::StepBatchPlan;
using diffulex_ctrl::StepOutput;

struct EngineState {
  EngineState(EngineConfig config, KvPlanConfig plan_config)
      : scheduler(std::move(config)), planner(scheduler.kv_cache(), plan_config) {}

  Scheduler scheduler;
  KvPrefetchPlanner planner;
  std::unordered_map<RequestState*, std::shared_ptr<RequestState>> requests;
};

struct RequestHandle {
  std::shared_ptr<RequestState> state;
};

struct BlockInfo {
  std::int32_t id = -1;
  int start = 0;
  int end = 0;
  int block_size = 0;
  int editable_start = 0;
  int mask_count = 0;
  std::string status;
  std::string type;
};

struct ScheduleBatch {
  std::vector<std::shared_ptr<RequestState>> reqs;
  bool is_prefill = false;

  std::vector<RequestHandle> requests() const {
    std::vector<RequestHandle> handles;
    handles.reserve(reqs.size());
    for (const std::shared_ptr<RequestState>& req : reqs) {
      handles.push_back(RequestHandle{req});
    }
    return handles;
  }

  std::vector<RequestState*> raw() const {
    std::vector<RequestState*> raw_reqs;
    raw_reqs.reserve(reqs.size());
    for (const std::shared_ptr<RequestState>& req : reqs) {
      raw_reqs.push_back(req.get());
    }
    return raw_reqs;
  }
};

struct StepBatch {
  StepBatchPlan batch;
};

struct KvPlanHandle {
  diffulex_ctrl::KvPrefetchPlan plan;
};

struct KvPlannerHandle {
  KvPlannerHandle(int num_pages, int host_slots, KvPlanConfig config)
      : pages(num_pages, config.page_size, false, host_slots),
        planner(pages, config) {}

  KvPlannerHandle(const KvPlannerHandle&) = delete;
  KvPlannerHandle& operator=(const KvPlannerHandle&) = delete;
  KvPlannerHandle(KvPlannerHandle&&) = delete;
  KvPlannerHandle& operator=(KvPlannerHandle&&) = delete;

  KvPlanHandle plan(const std::vector<KvRequestView>& reqs, int vram_budget_pages) {
    return KvPlanHandle{planner.plan_views(reqs, vram_budget_pages)};
  }

  void release_unseen(const std::vector<std::int32_t>& live_pages) {
    planner.release_unseen_pages(live_pages);
  }

  void invalidate(const std::vector<std::int32_t>& page_ids) {
    planner.invalidate_pages(page_ids);
  }

  void complete() { planner.complete(); }
  int num_free_host_slots() const { return pages.num_free_host_slots(); }

  diffulex_ctrl::PageTable pages;
  KvPrefetchPlanner planner;
};

template <typename T>
py::array vector_view(py::object base, const std::vector<T>& values) {
  static_assert(std::is_trivially_copyable_v<T>);
  const py::ssize_t size = static_cast<py::ssize_t>(values.size());
  if (size == 0) {
    return py::array_t<T>(0);
  }
  return py::array(py::dtype::of<T>(),
                   std::vector<py::ssize_t>{size},
                   std::vector<py::ssize_t>{static_cast<py::ssize_t>(sizeof(T))},
                   values.data(), std::move(base));
}

template <typename T>
py::array matrix_view(py::object base, const std::vector<T>& values,
                      int rows, int cols) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (rows == 0 || cols == 0) {
    return py::array_t<T>(std::vector<py::ssize_t>{rows, cols});
  }
  return py::array(
      py::dtype::of<T>(), std::vector<py::ssize_t>{rows, cols},
      std::vector<py::ssize_t>{static_cast<py::ssize_t>(cols * sizeof(T)),
                               static_cast<py::ssize_t>(sizeof(T))},
      values.data(), std::move(base));
}

py::array segment_view(py::object base, const std::vector<KvSegment>& segments) {
  static_assert(std::is_trivially_copyable_v<KvSegment>);
  static_assert(sizeof(KvSegment) == 4 * sizeof(std::int32_t));
  const int rows = static_cast<int>(segments.size());
  if (rows == 0) {
    return py::array_t<std::int32_t>(std::vector<py::ssize_t>{0, 4});
  }
  return py::array(
      py::dtype::of<std::int32_t>(),
      std::vector<py::ssize_t>{rows, 4},
      std::vector<py::ssize_t>{static_cast<py::ssize_t>(sizeof(KvSegment)),
                               static_cast<py::ssize_t>(sizeof(std::int32_t))},
      segments.data(), std::move(base));
}

class Engine {
 public:
  Engine(EngineConfig config, KvPlanConfig plan_config)
      : state_(std::make_shared<EngineState>(std::move(config), plan_config)) {}

  RequestHandle add_request(std::uint64_t id, std::vector<diffulex_ctrl::TokenId> tokens,
                            SamplingParams params) {
    auto req = std::make_shared<RequestState>(ReqId{id}, std::move(tokens), params);
    state_->scheduler.add(*req);
    state_->requests.emplace(req.get(), req);
    return RequestHandle{std::move(req)};
  }

  ScheduleBatch schedule() {
    auto result = state_->scheduler.schedule();
    std::vector<std::shared_ptr<RequestState>> reqs;
    reqs.reserve(result.reqs.size());
    for (RequestState* req : result.reqs) {
      reqs.push_back(state_->requests.at(req));
    }
    return ScheduleBatch{std::move(reqs), result.is_prefill};
  }

  StepBatch plan(const ScheduleBatch& batch, int vram_budget_pages) {
    return StepBatch{diffulex_ctrl::build_step_batch_plan(
        batch.raw(), state_->planner, vram_budget_pages)};
  }

  void postprocess(const ScheduleBatch& batch, const StepOutput& output) {
    state_->scheduler.postprocess(batch.raw(), output);
    for (auto it = state_->requests.begin(); it != state_->requests.end();) {
      if (it->second->is_finished()) {
        it = state_->requests.erase(it);
      } else {
        ++it;
      }
    }
  }

  void complete_transfers() { state_->planner.complete(); }
  bool abort(std::uint64_t id) { return state_->scheduler.abort(ReqId{id}); }
  bool is_finished() const { return state_->scheduler.is_finished(); }
  int num_free_pages() const { return state_->scheduler.kv_cache().num_free_pages(); }
  int num_free_host_slots() const {
    return state_->scheduler.kv_cache().num_free_host_slots();
  }

 private:
  std::shared_ptr<EngineState> state_;
};

}  // namespace

PYBIND11_MODULE(diffulex_ctrl_core, m) {
  m.doc() = "C++17 control-plane bindings for diffulex-ctrl";

  py::class_<diffulex_ctrl::DecodingThresholds>(m, "DecodingThresholds")
      .def(py::init<>())
      .def_readwrite("add_block_threshold",
                     &diffulex_ctrl::DecodingThresholds::add_block_threshold)
      .def_readwrite("semi_complete_threshold",
                     &diffulex_ctrl::DecodingThresholds::semi_complete_threshold)
      .def_readwrite("accept_threshold",
                     &diffulex_ctrl::DecodingThresholds::accept_threshold)
      .def_readwrite("edit_threshold",
                     &diffulex_ctrl::DecodingThresholds::edit_threshold)
      .def_readwrite("remask_threshold",
                     &diffulex_ctrl::DecodingThresholds::remask_threshold)
      .def_readwrite("token_stability_threshold",
                     &diffulex_ctrl::DecodingThresholds::token_stability_threshold);

  py::class_<EngineConfig>(m, "EngineConfig")
      .def(py::init<>())
      .def_readwrite("block_size", &EngineConfig::block_size)
      .def_readwrite("buffer_size", &EngineConfig::buffer_size)
      .def_readwrite("page_size", &EngineConfig::page_size)
      .def_readwrite("num_pages", &EngineConfig::num_pages)
      .def_readwrite("host_slots", &EngineConfig::host_slots)
      .def_readwrite("enable_prefix_caching", &EngineConfig::enable_prefix_caching)
      .def_readwrite("mask_token_id", &EngineConfig::mask_token_id)
      .def_readwrite("eos_token_id", &EngineConfig::eos_token_id)
      .def_readwrite("max_model_len", &EngineConfig::max_model_len)
      .def_readwrite("max_num_reqs", &EngineConfig::max_num_reqs)
      .def_readwrite("max_num_batched_tokens", &EngineConfig::max_num_batched_tokens)
      .def_readwrite("auto_max_nfe_warmup_steps",
                     &EngineConfig::auto_max_nfe_warmup_steps)
      .def_readwrite("auto_max_nfe_tpf_floor", &EngineConfig::auto_max_nfe_tpf_floor)
      .def_readwrite("thresholds", &EngineConfig::thresholds);

  py::class_<SamplingParams>(m, "SamplingParams")
      .def(py::init<>())
      .def_readwrite("temperature", &SamplingParams::temperature)
      .def_readwrite("max_tokens", &SamplingParams::max_tokens)
      .def_readwrite("max_nfe", &SamplingParams::max_nfe)
      .def_readwrite("max_repetition_run", &SamplingParams::max_repetition_run)
      .def_readwrite("ignore_eos", &SamplingParams::ignore_eos);

  py::class_<KvPlanConfig>(m, "KvPlanConfig")
      .def(py::init<>())
      .def_readwrite("page_size", &KvPlanConfig::page_size)
      .def_readwrite("bytes_per_token", &KvPlanConfig::bytes_per_token);

  py::class_<KvRequestView>(m, "KvRequestView")
      .def(py::init<>())
      .def_readwrite("block_size", &KvRequestView::block_size)
      .def_readwrite("cache_len", &KvRequestView::cache_len)
      .def_readwrite("page_table", &KvRequestView::page_table)
      .def_readwrite("block_in_cache", &KvRequestView::block_in_cache)
      .def_readwrite("demanded", &KvRequestView::demanded);

  py::class_<BlockUpdate>(m, "BlockUpdate")
      .def(py::init<>())
      .def(py::init([](std::int32_t id) {
        BlockUpdate update;
        update.block_id = diffulex_ctrl::BlockId{id};
        return update;
      }))
      .def_property(
          "block_id",
          [](const BlockUpdate& update) { return update.block_id.value; },
          [](BlockUpdate& update, std::int32_t id) {
            update.block_id = diffulex_ctrl::BlockId{id};
          })
      .def_readwrite("rel_ids", &BlockUpdate::rel_ids)
      .def_readwrite("tokens", &BlockUpdate::tokens)
      .def_readwrite("rewrites", &BlockUpdate::rewrites)
      .def_readwrite("has_state", &BlockUpdate::has_state)
      .def_readwrite("committable", &BlockUpdate::committable)
      .def_readwrite("same_as_previous", &BlockUpdate::same_as_previous)
      .def_readwrite("same_token_ratio", &BlockUpdate::same_token_ratio)
      .def_readwrite("all_confident", &BlockUpdate::all_confident);

  py::class_<RequestUpdate>(m, "RequestUpdate")
      .def(py::init<>())
      .def(py::init([](std::uint64_t id) {
        RequestUpdate update;
        update.req_id = ReqId{id};
        return update;
      }))
      .def_property(
          "req_id", [](const RequestUpdate& update) { return update.req_id.value; },
          [](RequestUpdate& update, std::uint64_t id) {
            update.req_id = ReqId{id};
          })
      .def_readwrite("blocks", &RequestUpdate::blocks)
      .def("add", [](RequestUpdate& update, const BlockUpdate& block) {
        update.blocks.push_back(block);
      });

  py::class_<StepOutput>(m, "StepOutput")
      .def(py::init<>())
      .def_readwrite("requests", &StepOutput::requests)
      .def("add", [](StepOutput& output, const RequestUpdate& update) {
        output.requests.push_back(update);
      });

  py::class_<RequestHandle>(m, "Request")
      .def_property_readonly("id",
                             [](const RequestHandle& req) {
                               return req.state->id().value;
                             })
      .def_property_readonly("status", [](const RequestHandle& req) {
        return std::string(diffulex_ctrl::to_string(req.state->status()));
      })
      .def_property_readonly("nfe", [](const RequestHandle& req) {
        return req.state->nfe();
      })
      .def_property_readonly("new_tokens", [](const RequestHandle& req) {
        return req.state->new_tokens();
      })
      .def_property_readonly("num_pages", [](const RequestHandle& req) {
        return req.state->num_pages();
      })
      .def_property_readonly("tokens", [](const RequestHandle& req) {
        std::vector<diffulex_ctrl::TokenId> tokens;
        tokens.reserve(req.state->num_tokens());
        for (int i = 0; i < req.state->num_tokens(); ++i) {
          tokens.push_back(req.state->token_at(i));
        }
        return tokens;
      })
      .def_property_readonly("blocks", [](const RequestHandle& req) {
        std::vector<BlockInfo> blocks;
        blocks.reserve(req.state->blocks().size());
        for (const diffulex_ctrl::Block& block : req.state->blocks()) {
          blocks.push_back(BlockInfo{
              block.id.value,
              block.start,
              block.end,
              block.block_size,
              block.editable_start,
              block.mask_count,
              std::string(diffulex_ctrl::to_string(block.status)),
              std::string(diffulex_ctrl::to_string(block.type)),
          });
        }
        return blocks;
      })
      .def_property_readonly("page_table", [](const RequestHandle& req) {
        std::vector<std::int32_t> pages;
        pages.reserve(req.state->page_table().size());
        for (diffulex_ctrl::PageId page : req.state->page_table()) {
          pages.push_back(page.value);
        }
        return pages;
      })
      .def("is_finished", [](const RequestHandle& req) {
        return req.state->is_finished();
      })
      .def("step", [](RequestHandle& req) { req.state->step(); },
           py::call_guard<py::gil_scoped_release>());

  py::class_<BlockInfo>(m, "BlockInfo")
      .def_readonly("id", &BlockInfo::id)
      .def_readonly("start", &BlockInfo::start)
      .def_readonly("end", &BlockInfo::end)
      .def_readonly("block_size", &BlockInfo::block_size)
      .def_readonly("editable_start", &BlockInfo::editable_start)
      .def_readonly("mask_count", &BlockInfo::mask_count)
      .def_readonly("status", &BlockInfo::status)
      .def_readonly("type", &BlockInfo::type);

  py::class_<ScheduleBatch>(m, "ScheduleBatch")
      .def_property_readonly("reqs", &ScheduleBatch::requests)
      .def_readonly("is_prefill", &ScheduleBatch::is_prefill)
      .def("__len__",
           [](const ScheduleBatch& batch) { return batch.reqs.size(); });

  py::class_<StepBatch>(m, "StepBatch")
      .def_property_readonly("input_ids", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.input_ids);
      })
      .def_property_readonly("positions", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.positions);
      })
      .def_property_readonly("cu_seqlens_q", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.cu_seqlens_q);
      })
      .def_property_readonly("cu_seqlens_k", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.cu_seqlens_k);
      })
      .def_property_readonly("valid_slices", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.valid_slices);
      })
      .def_property_readonly("slot_mapping", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.slot_mapping);
      })
      .def_property_readonly("context_lens", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.context_lens);
      })
      .def_property_readonly("status_table", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.status_table);
      })
      .def_property_readonly("prefix_lens", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.prefix_lens);
      })
      .def_property_readonly("padded_prefix_lens", [](py::object self) {
        return vector_view(self,
                           self.cast<StepBatch&>().batch.metadata.padded_prefix_lens);
      })
      .def_property_readonly("is_prefill", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.metadata.is_prefill);
      })
      .def_property_readonly("page_table_cols", [](const StepBatch& self) {
        return self.batch.metadata.page_table_cols;
      })
      .def_property_readonly("page_tables", [](py::object self) {
        const auto& metadata = self.cast<StepBatch&>().batch.metadata;
        return matrix_view(self, metadata.page_tables, metadata.num_reqs(),
                           metadata.page_table_cols);
      })
      .def_property_readonly("max_seqlen_q", [](const StepBatch& self) {
        return self.batch.metadata.max_seqlen_q;
      })
      .def_property_readonly("max_seqlen_k", [](const StepBatch& self) {
        return self.batch.metadata.max_seqlen_k;
      })
      .def_property_readonly("need_kv_cache_store", [](const StepBatch& self) {
        return self.batch.metadata.need_kv_cache_store;
      })
      .def_property_readonly("writeback_segments", [](py::object self) {
        return segment_view(self,
                            self.cast<StepBatch&>().batch.kv.writeback_segments);
      })
      .def_property_readonly("prefetch_segments", [](py::object self) {
        return segment_view(self,
                            self.cast<StepBatch&>().batch.kv.prefetch_segments);
      })
      .def_property_readonly("evict_pages", [](py::object self) {
        return vector_view(self, self.cast<StepBatch&>().batch.kv.evict_pages);
      })
      .def_property_readonly("writeback_bytes", [](const StepBatch& self) {
        return self.batch.kv.writeback_bytes;
      })
      .def_property_readonly("prefetch_bytes", [](const StepBatch& self) {
        return self.batch.kv.prefetch_bytes;
      })
      .def_property_readonly("evict_bytes", [](const StepBatch& self) {
        return self.batch.kv.evict_bytes;
      })
      .def_property_readonly("demand_pages", [](const StepBatch& self) {
        return self.batch.kv.demand_pages;
      })
      .def_property_readonly("shortfall_pages", [](const StepBatch& self) {
        return self.batch.kv.shortfall_pages;
      });

  py::class_<KvPlanHandle>(m, "KvPlan")
      .def_property_readonly("writeback_segments", [](py::object self) {
        return segment_view(self, self.cast<KvPlanHandle&>().plan.writeback_segments);
      })
      .def_property_readonly("prefetch_segments", [](py::object self) {
        return segment_view(self, self.cast<KvPlanHandle&>().plan.prefetch_segments);
      })
      .def_property_readonly("evict_pages", [](py::object self) {
        return vector_view(self, self.cast<KvPlanHandle&>().plan.evict_pages);
      })
      .def_property_readonly("writeback_bytes", [](const KvPlanHandle& self) {
        return self.plan.writeback_bytes;
      })
      .def_property_readonly("prefetch_bytes", [](const KvPlanHandle& self) {
        return self.plan.prefetch_bytes;
      })
      .def_property_readonly("evict_bytes", [](const KvPlanHandle& self) {
        return self.plan.evict_bytes;
      })
      .def_property_readonly("demand_pages", [](const KvPlanHandle& self) {
        return self.plan.demand_pages;
      })
      .def_property_readonly("shortfall_pages", [](const KvPlanHandle& self) {
        return self.plan.shortfall_pages;
      });

  py::class_<KvPlannerHandle>(m, "KvPlanner")
      .def(py::init<int, int, KvPlanConfig>())
      .def("plan", &KvPlannerHandle::plan,
           py::call_guard<py::gil_scoped_release>())
      .def("release_unseen", &KvPlannerHandle::release_unseen,
           py::call_guard<py::gil_scoped_release>())
      .def("invalidate", &KvPlannerHandle::invalidate,
           py::call_guard<py::gil_scoped_release>())
      .def("complete", &KvPlannerHandle::complete,
           py::call_guard<py::gil_scoped_release>())
      .def("num_free_host_slots", &KvPlannerHandle::num_free_host_slots);

  py::class_<Engine>(m, "Engine")
      .def(py::init<EngineConfig, KvPlanConfig>())
      .def("add_request", &Engine::add_request,
           py::call_guard<py::gil_scoped_release>())
      .def("schedule", &Engine::schedule,
           py::call_guard<py::gil_scoped_release>())
      .def("plan", &Engine::plan, py::call_guard<py::gil_scoped_release>())
      .def("postprocess", &Engine::postprocess,
           py::call_guard<py::gil_scoped_release>())
      .def("complete_transfers", &Engine::complete_transfers,
           py::call_guard<py::gil_scoped_release>())
      .def("abort", &Engine::abort, py::call_guard<py::gil_scoped_release>())
      .def("is_finished", &Engine::is_finished)
      .def("num_free_pages", &Engine::num_free_pages)
      .def("num_free_host_slots", &Engine::num_free_host_slots);

  py::class_<L2MatchResult>(m, "L2MatchResult")
      .def_readonly("matched_pages", &L2MatchResult::matched_pages)
      .def_readonly("host_slots", &L2MatchResult::host_slots)
      .def_readonly("hashes", &L2MatchResult::hashes);

  py::class_<L2InsertPlan>(m, "L2InsertPlan")
      .def_readonly("page_indices", &L2InsertPlan::page_indices)
      .def_readonly("host_slots", &L2InsertPlan::host_slots)
      .def_readonly("already_cached", &L2InsertPlan::already_cached)
      .def_readonly("evicted", &L2InsertPlan::evicted);

  py::class_<L2PrefixStore>(m, "L2PrefixStore")
      .def(py::init<int, int>(), py::arg("capacity"), py::arg("page_size"))
      .def("hash_token_pages", &L2PrefixStore::hash_token_pages,
           py::call_guard<py::gil_scoped_release>())
      .def("match_prefix", &L2PrefixStore::match_prefix, py::arg("token_ids"),
           py::arg("pin_hits") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("reserve_insert", &L2PrefixStore::reserve_insert,
           py::arg("token_ids"), py::arg("max_full_pages"),
           py::call_guard<py::gil_scoped_release>())
      .def("commit_insert", &L2PrefixStore::commit_insert,
           py::call_guard<py::gil_scoped_release>())
      .def("abort_insert", &L2PrefixStore::abort_insert,
           py::call_guard<py::gil_scoped_release>())
      .def("unpin", &L2PrefixStore::unpin,
           py::call_guard<py::gil_scoped_release>())
      .def("clear", &L2PrefixStore::clear)
      .def("capacity", &L2PrefixStore::capacity)
      .def("page_size", &L2PrefixStore::page_size)
      .def("num_valid_pages", &L2PrefixStore::num_valid_pages)
      .def("num_free_slots", &L2PrefixStore::num_free_slots)
      .def("num_pinned_slots", &L2PrefixStore::num_pinned_slots)
      .def("hit_pages", &L2PrefixStore::hit_pages)
      .def("miss_pages", &L2PrefixStore::miss_pages)
      .def("evicted_pages", &L2PrefixStore::evicted_pages);
}
