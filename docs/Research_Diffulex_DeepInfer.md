# Diffulex 与 DeepInfer 控制面源码调研及 `diffulex-ctrl` 架构设计

> 本文档为路线 B（基于 `SJTU-DENG-Lab/Diffulex` 构建高工程质量的 C++17 MultiBD 控制面与 KV Prefetch 原型）的立项调研与详细架构设计，所有源码引用均对照本地 `refs/` 实盘核对。

---

## 1. 调研基线与参考仓库

| 仓库 | 锁定基线 Commit | 日期 | 提交说明 |
| --- | --- | --- | --- |
| `SJTU-DENG-Lab/Diffulex` | `37b1f7f818df3df24e72a278f2f21b687174d3e6` | 2026-06-29 | `fix(diffusion_gemma): init preempt-rebuild runtime fields in init_multi_block` |
| `deepseek-ai/DeepInfer` | `f894829c56c72ac9cfc5ecae95fbe3583c9b0e60` | 2026-12-10 | `chore(eval): answer extraction and rollout scoring (#397)` |

---

## 2. Diffulex 控制面源码剖析

### 2.1 三层状态枚举（`diffulex/engine/status.py:4-34`）

Diffulex 将扩散块、块上下文边界和请求生命周期拆成三个正交枚举：

* `DllmBlockType`（`status.py:4-9`）：`IN_CONTEXT`、`LAST_IN_CONTEXT`、`OUT_OF_CONTEXT`
* `DllmBlockStatus`（`status.py:12-18`）：`DUMMY`（占位槽位）、`ACTIVE`（正在去噪）、`TO_CACHE`（已完成待写 KV 缓存）、`IN_CACHE`（已提交进 KV 缓存）
* `DllmReqStatus`（`status.py:21-34`）：`WAITING` → `PENDING` → `PREFILLING` → `DECODING` → `COMPLETED` → `FINISHED`

### 2.2 固定槽位块缓冲与请求状态机（`dllm_block.py` & `request.py`）

1. **固定物理槽位抽象 `DllmBlock` & `DllmBlockBuffer`（`diffulex/engine/dllm_block.py:22-355`）**：
   * MultiBD 在推理期维护长度为 `buffer_size` 的固定槽位窗口（`DllmBlockBuffer.dllm_blocks`），确保传递给 CUDA Graph / Triton attention 的批内 token 形状保持静态（`running_len == buffer_size * block_size`）。
   * 块激活条件由 `DllmBlock.should_add_block`（`dllm_block.py:147-152`）控制：要求块内非 MASK 比例 `progress >= add_block_threshold`、token 稳定性 `same_token_ratio >= token_stability_threshold`，且不能是 `LAST_IN_CONTEXT`。
2. **请求生命周期核心转移（`diffulex/engine/request.py:119-710`）**：
   * **初始化与对齐（`request.py:119-200`）**：`init_multi_block()` 先按 `block_size` 对齐 prompt（若存在余数则填充 `mask_token_id` 并在末块记录 `editable_start`），生成前缀块，再追加 `buffer_size`（或 `buffer_size - 1`）个 `DUMMY` 块组成初始 `DllmBlockBuffer`。
   * **每步前准备 `DllmReq.step()`（`request.py:576-600`）**：通过 `lazy_activate()` 推进请求状态（`PENDING -> PREFILLING -> DECODING`）；若处于解码态且 `should_add_block and not is_overflow`，或出现全 `DUMMY` 缓冲兜底条件时，将 `cursor_slot_idx` 处的 `DUMMY` 块激活为 `ACTIVE`。
   * **每步后提交与滑动 `DllmReq.postprocess()`（`request.py:662-710`）**：
     * 先对前缀块执行 `maybe_postprocess_prefix_blocks()`（将已缓存前缀及 `_resume_prefill_until` 范围内已完整块转为 `IN_CACHE`）；
     * 自左向右扫描 `DllmBlockBuffer`：满足 `is_active && is_complete && commit_ready && prev_ready` 的块切到 `TO_CACHE`；原 `TO_CACHE` 块在 KV 写入完成后切到 `IN_CACHE`，并触发 `pop_front()` + `push_back_dummy_block()`，完成窗口向前滑动与新占位块补齐；
     * 若触发截断条件（EOS / `max_new_tokens` / `max_model_len` / `max_nfe` / `max_repetition_run`），调用 `set_terminal_context_block()` 标记 `LAST_IN_CONTEXT` / `OUT_OF_CONTEXT`，等所有有效块完成即 `deactivate()`。
   * **抢占与重建恢复（`request.py:520-534, 678-680`）**：`preempt()` 在 `DECODING` 态下记录 `_resume_prefill_until = running_seq_start`，将非重建前缀内的 `IN_CACHE` 块退回 `TO_CACHE` 并重置请求为 `WAITING`；恢复后走 `PREFILLING` 直到 `contiguous_in_cache_prefix_len >= _resume_prefill_until` 再清零标志回到解码态。

### 2.3 分页 KV 缓存管理（`diffulex/engine/kv_cache_manager.py:39-172`）

* `KVCacheManagerBase` 维护 `pages`（含 `ref_count`、`hash`、`token_ids`）、`hash_to_page_id`、`free_page_ids`（`deque`）与 `used_page_ids`（`set`）。
* `allocate()`（`kv_cache_manager.py:80-114`）逐页计算链式 `xxh64` 哈希，支持 `enable_prefix_caching` 的零拷贝复用（增加 `ref_count`）；`may_append()`（`kv_cache_manager.py:153-172`）按 `cache_len`（即所有 `TO_CACHE` 与 `IN_CACHE` 块之和）动态补齐缺失物理页并定稿上一整页哈希；`free()` 逆序递减引用计数并回收页。

### 2.4 调度器与引擎步进（`scheduler.py:16-225` & `engine.py:212-242`）

* `SchedulerBase.schedule()`（`scheduler.py:57-136`）优先调度 `waiting_reqs` 进入 prefill（一旦有新请求进入即先返回 `(scheduled, True)`）；否则调度 `running_reqs` 进行 decode，若 `can_append(req)` 为假则从队尾抢占其他请求（或抢占自身）并调用 `kv_cache_manager.free(req)`。
* `DiffulexEngine.step()`（`engine.py:212-242`）每步串行执行：`scheduler.schedule()` → `_prepare_reqs_for_execution(reqs)` → `model_runner.call("run", reqs)` → `_clear_execution_prepared(reqs)` → `scheduler.postprocess(reqs, sample_output)` → `evict_sampler_state`。

### 2.5 定位出的 4 类核心瓶颈与缺失能力

1. **Python 热路径高频全量扫描与临时对象分配**：
   * `DllmBlockBuffer`（`dllm_block.py:270-324`）每次访问 `valid_blocks`、`active_blocks`、`to_cache_blocks`、`in_cache_blocks`、`cursor_slot_idx` 都重新遍历整个缓冲区并构造 Python list；`DllmBlock.num_mask_tokens`（`dllm_block.py:127-128`）每次全扫块内 token。
   * `DllmReq`（`request.py:202-398`）每次属性读取 `in_cache_len`、`contiguous_in_cache_prefix_len`、`cache_len`、`eos_token_generated`、`repetition_run_length` 都线性扫描全部 `dllm_blocks` 或整个 `token_ids` 切片。
2. **页分配器数据结构退化**：
   * `KVCacheManagerBase._allocate_page()`（`kv_cache_manager.py:68`）执行 `self.free_page_ids.remove(page_id)`，在 `deque` 上是 $O(N_{\text{pages}})$ 线性扫描；
   * `compute_hash()`（`kv_cache_manager.py:53-60`）每页创建一个临时 `np.array(token_ids)`。
3. **ModelRunner 元数据拼装与阻塞式 H2D 拷贝**：
   * `MultiBlockModelRunnerMixin.prepare_chunked_prefill_multi_block()`（`diffulex/mixin/multi_block/model_runner.py:483-540`）每步在 Python 中构造 11 个列表（`input_ids`、`positions`、`cu_seqlens_q/k`、`valid_slices`、`slot_mapping`、`context_lens`、`status_table`、`prefix_lens`、`padded_prefix_lens`、`page_tables`），并逐个调用 `_copy_1d_to_runtime_static()` 执行阻塞 `dst.copy_(host)`（`model_runner.py:407-414`）。
4. **完全缺乏分层 KV Offload / Prefetch 机制**：
   * 当显存页不足时，`SchedulerBase.schedule()`（`scheduler.py:96-101`）只能调用 `preempt()` 把整条请求的 GPU KV 页全部释放，恢复时重新走 `PREFILLING` 重复计算；没有任何 GPU VRAM ↔ Host DRAM 换出、保留和提前异步预取通道。

---

## 3. DeepInfer C++ 控制面值得借鉴的 5 项工程范式

对比 `deepseek-ai/DeepInfer` 的 `csrc/` 实现，以下 5 项设计直接适配我们的控制面需求：

1. **双模式零分配块分配器（`csrc/engine/block_allocator.cpp:16-187`）**：
   * `FifoBlockAllocator` 用连续整型数组 `_next` 实现 $O(1)$ 空闲块分配与释放；
   * `BuddyBlockAllocator` 按 2 的幂次 order 维护空闲循环链表，在 `allocate_batch()` / `allocate_next()` 时尽量分配连续物理块，在 `free_batch()` 时先合并连续递增区间再逐级合并 buddy，天然适合大块连续 DMA 搬运。
2. **严谨的 `BlockManager` 不变量与引用计数（`csrc/engine/block_manager.hpp:29-229`）**：
   * 批量接口 `allocate_batch_nolock` / `free_blocks_nolock` 将连续相同释放边界合并为一次 `free_batch` 调用；
   * 严格的 `check_live` / `check_count` / `claim_blocks` 校验与 RAII 锁守卫 `BlockManagerMutexAcquire`，避免引用计数泄漏或重复释放。
3. **极窄且零拷贝的 Pybind11 边界（`csrc/engine/pybind_scheduler.cpp:20-143`）**：
   * 将高频列表转为带 `py::capsule` 的零拷贝 NumPy 视图（如 `clone_states`、`clone_blocks`、`zero_states`），明确约定“单步借用、下一次 `schedule()` 覆写”；
   * 长路径加 `py::call_guard<py::gil_scoped_release>()` 释放 GIL，并使用 `SequenceMetadataPool` 复用元数据对象避免高频堆分配。
4. **结构化加载计划 `BlockLoadPlanBuilder`（`csrc/engine/input_metadata/block_load_plan.hpp:7-34`, `.cpp:5-60`）**：
   * 把离散页表映射和零填充压缩为统一四元组 `BlockLoadSegment{src_block_id, src_begin, src_end, dst_offset}`，打包成一块 pinned `int32 [N, 4]` 张量一次性交付执行层。这一范式可直接迁移为我们的 **KV Prefetch / Writeback Plan** 输出格式。
5. **独立 Copy Stream 与小张量合并 DMA（`csrc/copy_streams.cpp:25-146`）**：
   * 超过 `kMaxStagedTensorBytes`（64 KiB）的大张量直接加入 `MemcpyBatch` 零拷贝传输，小于等于 64 KiB 的多个小元数据张量在 pinned staging buffer 中合并为**单次** H2D DMA，并在独立 `copy_stream` 上用 `c10::Event` 与计算流同步，消除 Diffulex 中 11 次分散阻塞拷贝的开销。

**需要主动规避的耦合点**：DeepInfer 的 `csrc/engine/scheduler.hpp` 直接耦合了 `torch/extension.h` 与 `c10d::ProcessGroup`，不利于脱离 PyTorch/GPU 独立编译和测试。因此 `diffulex-ctrl` 必须将 **纯 C++17 核心控制面（零 Torch/CUDA 依赖）** 与 **Pybind11 / Torch 适配层** 严格解耦。

---

## 4. 核心研究论证：MultiBD + C++ 控制面 + KV Prefetch 的结构性优势

在单张 24 GB GPU（RTX 3090 / 4090）+ Host DRAM 分层存储场景下，**MultiBD 块粒度推理相比逐 token 自回归（AR）在 KV Offload / Prefetch 上具备三项结构性优势**：

1. **历史 KV 搬运成本按块宽摊薄**：
   * AR 每步只生成 1 个 token，每换入 1 页历史 KV 仅服务于 1 个 query token，PCIe 带宽极易成为瓶颈；
   * MultiBD 每步对长度 `buffer_size × block_size` 的连续窗口（如 4×32 = 128 tokens）执行一次前向，同一份换入的历史 KV 被整块窗口共同复用，等价于将历史 KV 的传输/算力比摊薄数十倍，计算窗口也随之拉长，更容易完全掩盖异步预取延迟。
2. **块提交语义天然给出确定性 Writeback 与零代价驱逐**：
   * 当块从 `TO_CACHE` 转移到 `IN_CACHE` 时，其对应的 KV 页内容即永久只读不可变。控制面可以在该步立即派发一次异步 D2H writeback 到 Host DRAM 备份；
   * 后续显存页紧张时，只需回收 GPU 物理页（`evict`），不必像 Diffulex 当前 `preempt()` 那样销毁整条请求的上下文并重算前缀。
3. **Active 块生命周期多步驻留，预取窗口高度可预测**：
   * MultiBD 中一个块往往需要多步去噪才能完成，且下一个待恢复或滑动预取的请求/前缀页表在 C++ 控制面完全可见；结合 `BuddyBlockAllocator` 的连续物理页分配与 `BlockLoadPlan` 式的分段合并描述，可以把碎片化小页 H2D 合并成大粒度连续拷贝，打满 PCIe Gen4 有效带宽。

---

## 5. `diffulex-ctrl` 目标工程架构与质量规范

### 5.1 分层目录规划

```text
diffulex-ctrl/
├── CMakeLists.txt                     # C++17, -Wall -Wextra -Werror, CTest
├── include/diffulex_ctrl/             # 纯 C++17 核心控制面（零 Torch/CUDA 依赖）
│   ├── types.hpp                      # 强类型 ReqId / BlockId / PageId / SlotId 与状态枚举
│   ├── block_allocator.hpp            # O(1) FifoAllocator 与连续页 BuddyAllocator
│   ├── page_table.hpp                 # 页引用计数、链式前缀哈希与 GPU/DRAM 双层页状态
│   ├── block_buffer.hpp               # 固定槽位 DllmBlockBuffer 与 O(1) 增量计数
│   ├── request_state.hpp              # MultiBD Req 状态机与抢占/截断逻辑
│   ├── kv_prefetch_plan.hpp           # KV Writeback / Evict / Prefetch 计划器
│   ├── step_metadata.hpp              # 一次打包单步全部静态缓冲区输入与 Segment 清单
│   └── scheduler.hpp                  # MultiBDScheduler C++ 核心实现
├── src/                               # 对应 .cpp 实现
├── tests/                             # CTest 单元测试 + 与 Diffulex Python 逐步对拍测试
├── bench/                             # C++ vs Diffulex Python 调度微基准
├── python/                            # 薄 Pybind11 绑定与 Diffulex 插件适配器（M3 接入）
└── docs/
    └── Research_Diffulex_DeepInfer.md
```

### 5.2 核心接口与数据结构要点

1. **强类型与不变量**：定义 `ReqId`、`BlockId`、`PageId`、`SlotId` 显式结构体避免参数混传；`BlockBuffer` 内部维护 `active_count`、`to_cache_count`、`in_cache_count`、`valid_count` 与每块 `mask_count`，把 Diffulex 中的 $O(N)$ 扫描降为 $O(1)$ 增量更新。
2. **双层页生命周期（VRAM ↔ Host DRAM）**：
   * 每个逻辑页记录 `gpu_page_id`（`-1` 表示仅在 Host）、`host_slot_id`、`dirty_writeback`、`pinned_for_step` 与 `in_flight_prefetch` 标志；
   * 只有处于 `IN_CACHE` 且已完成 D2H 备份的只读页才允许被零代价驱逐（`evict_gpu_page`），取代粗暴的整条请求重算。
3. **一次跨边界产出完整调度清单**：
   * `Scheduler::step()` 一次性输出 `StepBatchPlan`：
     * 扁平化连续数组：`input_ids`、`positions`、`slot_mapping`、`context_lens`、`cu_seqlens_q/k`、`valid_slices`、`status_table`、`prefix_lens`、`padded_prefix_lens`、`page_tables`；
     * 传输计划 `KvPrefetchPlan`：`writeback_segments`（`TO_CACHE -> IN_CACHE` 只读页异步 D2H）、`evict_gpu_pages`、`prefetch_segments`（按未来步长或队列优先级提前 H2D 合并段）。

### 5.3 代码质量标准与分阶段里程碑

* **硬性编码规范**：C++17 标准，GCC/Clang 开启 `-Wall -Wextra -Werror`；函数短小单一职责，显式状态转移校验，零隐式全局状态。
* **里程碑路线**：
  * **M1（纯 C++17 核心内核与对拍验证，本机可完成）**：实现 `types`、`block_allocator`（FIFO + Buddy）、`page_table`（含前缀哈希）、`block_buffer`、`request_state`、`scheduler`，并与本地 `refs/Diffulex` 跑通**逐步状态与页表对拍测试**（覆盖乱序完成、EOS 截断、取消、`preempt-rebuild` 抢占恢复、前缀缓存命中、空槽、KV 页耗尽）。
  * **M2（KV Prefetch 计划器与离线评估，本机可完成）**：实现 `KvPrefetchPlan`（Writeback/Evict/Prefetch）、`StepMetadata` 一次打包与离散延迟/带宽模拟器（对比 AR vs MultiBD 在不同 PCIe 带宽与 VRAM 预算下的 stall 占比），以及 C++ vs Python 调度器微基准。
  * **M3（Pybind11 绑定与 Diffulex 插件层）**：通过极窄 Pybind11 边界（零拷贝缓冲视图 + `gil_scoped_release`）与独立 `copy_stream` 接入 `DiffulexEngine`。
  * **M4（3090/4090 单卡实测）**：在 SDAR / MBD-SDAR 模型上对比原版 Diffulex Python 调度 vs `diffulex-ctrl` C++ 控制面 + KV Prefetch（4K / 16K / 32K 受限显存），给出真实加速比与带宽统计。
