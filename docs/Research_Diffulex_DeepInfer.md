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
2. **块提交语义天然给出确定性 Writeback 与可恢复驱逐**：
   * 当块从 `TO_CACHE` 转移到 `IN_CACHE` 时，其对应的 KV 页内容即永久只读不可变。控制面可以在该步立即派发一次异步 D2H writeback 到 Host DRAM 备份；
   * 后续显存页紧张时，可以回收 GPU 物理页（`evict`），不必像 Diffulex 当前 `preempt()` 那样销毁整条请求的上下文并重算前缀；但 Diffulex attention 会读取完整 `context_len`，因此**被调度请求的所有页都必须在 compute 前驻留**。planner 现在固定这些页，驱逐只作用于本轮未调度的空闲请求，keep-last-N 不再用于执行路径。
   * 源码依据：`diffulex_kernel/python/chunked_prefill_triton.py:161-169` 按 `context_len` 全量遍历 page table；decode 与 prefill 共用该 kernel，不能假设只读活跃窗口。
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
   * 只有处于 `IN_CACHE`、已完成 D2H 备份、且不被下一步调度需求引用的只读页才允许被零代价驱逐（`evict_gpu_page`），取代粗暴的整条请求重算。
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

### 5.4 实施进度（2026-12-12）

* **M1 已完成**：`types`、FIFO/Buddy 分配器、分页 KV 表（引用计数 + 链式前缀哈希）、增量计数 `BlockBuffer`、`RequestState` 状态机（padded prompt、提交滑窗、EOS/长度截断、preempt-rebuild 恢复）、页耗尽抢占调度器。
* **M2 已完成**：`StepMetadata` 单步打包并与 Diffulex `_prepare_prefill_req` / `_prepare_decode_req` 逐字段对拍；两阶段 `KvPrefetchPlan`（Writeback/Evict/Prefetch、主机页槽、页级去重，M3.6 起改为按需驻留）；步离散 PCIe/VRAM 模拟器；C++/Python 调度微基准。
* **验证**：CTest 单测覆盖前缀缓存、padded prompt、EOS、取消、抢占恢复、双请求乱序完成、KV 页耗尽、主机页容量与共享页去重；与 `refs/Diffulex` 在 `basic`、`shared`、`padded`、`eos` 四组场景的请求状态、块状态、页表与单步元数据全部一致。
* **M3 适配层已完成（2026-12-12）**：
  * Pybind11 薄边界 `Engine`/`Request`/`ScheduleBatch`/`StepBatch`，`schedule`、
    `postprocess`、`plan` 在 C++ 内执行并释放 GIL；
  * `StepBatch` 的 `input_ids`、`slot_mapping`、`page_tables`、KV segment 等字段
    以 NumPy 视图零拷贝导出，并由 `StepBatch` 持有底层内存生命周期；
  * 主机页槽改由 `PageTable` 持有，页引用归零时自动回收；planner 的
    `plan()/complete()` 明确区分 in-flight 与完成态；
  * `KvCopyStream` 使用独立 CUDA copy stream，prefetch 与 writeback 分别记录事件，
    计算流只等待 prefetch；连续整页段在 Python 侧合并为单次 DMA，CPU 环境同步退化；
  * 新增 `ControlPlane` 单步编排入口与 `sample_output_to_step_output` 桥接，
    按 Diffulex `SampleOutputBase` 的 accepted/sampled/writes/state 四类 map
    生成 C++ `StepOutput`；
  * 新增不依赖 GPU 的 Python CTest，覆盖零拷贝视图、页槽回收、CPU DMA、
    `StepBatch` 静态缓冲区写入、完整控制面 fake runner 回路，以及
    `ControlPlane` → `KvCopyStream` 的 CPU KV 搬运。
  * 新增 `DiffulexKvOffload` / `DiffulexKvOffloadHook` sidecar：Diffulex 继续
    持有 `DllmReq` 状态机，C++ 只负责页表、传输计划与主机页槽。
  * `canonical_kv_layers` 适配 `unified` 与 `distinct` 两种 KV 布局；
    distinct 的 K cache 为 6 维，单独按页/序列维重排。
  * 新增 `prepare_from_step_batch`：把 C++ `StepBatch` 的扁平 NumPy 视图
    写入 Diffulex 静态缓冲区，并复用 `set_attn_metadata` /
    `init_multi_block` 尾部；CPU fake runner 集成测试已覆盖字段与 dtype，
    另有可选测试以同一确定性 sampler 同步驱动参考 scheduler 与 C++
    `ControlPlane`，在 `basic` / `shared` / `padded` 场景逐步对比真实 mixin 的静态
    缓冲区与 attention 元数据，覆盖 prefill、decode 与滑窗提交。
* **M3.5 KV offload 逐步对拍已完成（2026-12-12）**：对拍轨迹新增
  `O{step}` 行，C++ `KvPrefetchPlanner` 与独立 Python oracle 在每步比较
  writeback / prefetch / evict 段、页序、主机页槽复用与预算缺口；四组场景的
  块状态、页表、单步元数据与 offload 计划全部一致。
* **M3.6 驻留契约（2026-12-12）**：planner 改为按需驻留。被调度请求的页
  （`demanded=true`）只做 writeback/prefetch，永不出现在 `evict_pages`；
  未调度的空闲请求页在驻留页数超过预算时按页号升序驱逐，共享页由调度需求
  优先固定。需求页数超出预算时通过 `shortfall_pages` 报出，驱逐无法修复，
  调用方必须抢占或缩小 batch。该语义已由 C++ 单测、Python sidecar 测试与
  四场景对拍覆盖。sidecar 同时按存活请求集合回收已结束请求的页状态与主机
  页槽，避免长跑时 host slots 泄漏；同一物理页在相邻两步间被回收再分配时
  的陈旧主机副本，仍需要逻辑页层的内容标识来消除。
* **M3.7 sidecar 时序与生命周期（2026-12-12）**：hook 改为包装
  `scheduler.schedule()`，在 model runner 执行前提交 prefetch；每层 K/V
  张量展平后逐张量搬运；每次调度按 `running_reqs` / `waiting_reqs` 的页集合
  回收已结束请求的主机页槽。可选集成测试在真实 scheduler 上安装 hook，
  与独立 `OffloadOracle` 逐步对拍 sidecar 计划。
* **M3.8 planner 长上下文开销（2026-12-12）**：`plan_views` 的页信息聚合从
  `std::map` 改为按页号稠密数组 + 代际标记 + 排序 touched 列表。16 请求 ×
  32K 上下文（4096 页/请求）稳态从约 9.8 ms/步降到约 1.1 ms/步，churn 场景
  从约 12.6 ms/步降到约 1.4 ms/步（本机，仅控制面开销）。
* **M3.9 sidecar 存活页扫描（2026-12-12）**：同规模下 Python 侧
  `release_unseen` 的全量页枚举约 4.6 ms/步，曾是该路径的主要控制面开销。
  M3.11 起真实 Diffulex 默认不再执行该扫描，`release_unseen` 仅作为无
  `free` 钩子时的回退。补充共享页回归：两个请求共享同一页时，
  一个请求结束不会释放该页的主机槽，直到最后一个引用它的请求结束。
  真实 scheduler 的 `shared` sidecar 回路也已加入逐计划对拍。
  planner 基准复测稳定在 1.13–1.21 ms/步，此前的高值是机器负载波动。
* **M3.10 页释放失效（2026-12-13）**：sidecar 包装 Diffulex
  `KVCacheManager.free(req)`，在请求释放后按 `ref_count == 0` 批量调用
  `invalidate_pages`，每次请求只跨边界一次。实现用页号稠密标记一次过滤
  writeback/prefetch/evict 三个 pending 向量，避免逐页扫描的平方级开销。
  同时清除主机页槽、`host_valid` 与 in-flight 标志，避免后续 `complete()`
  复活陈旧状态。
  物理页号复用后不会把旧请求的主机副本预取到新页；共享页在最后一个引用
  释放前不受影响。单页驱逐仍需逻辑页层，因此 `evict_pages` 继续保持规划态。
* **M3.11 增量存活回收（2026-12-13）**：hook 安装 `free` 钩子后，
  `schedule()` 不再枚举 `running_reqs` / `waiting_reqs` 的页表；完成、抢占、
  取消等所有带页请求释放都经由 `kv_cache_manager.free`，由 M3.10 的批量失效
  维护 host slots。只有 manager 没有 `free` 钩子时才回退到 `release_unseen`。
  真实 scheduler 集成 trace 断言 `incremental_liveness=true`。
* **本机验证（2026-12-13）**：`ctest` 2/2 通过；`basic/shared/padded/eos`
  分别产生 20/18/15/10 条对拍轨迹；256 请求、16 并发下 C++ 调度吞吐约为
  Python 参考实现的 10–30 倍，随机器负载波动（仅控制面开销）。M3.10/M3.11
  回归覆盖驱逐后在途释放、页号复用、共享页最后一个引用释放与增量回收路径。
* **下一步**：保持 sidecar 作为 M3 接入边界；`StepBatch` 缓冲区写入与 fake
  runner 集成测试已完成，剩余工作是把主机层布局、真实 in-flight 事件接到
  真实 model runner。`evict_pages` 仍未接到 Diffulex KV allocator：除了
  attention 读取完整上下文（已由按需驻留解决），还缺一层稳定的逻辑页→物理页
  映射。Diffulex 按请求整条释放 KV 并回收物理页号，单页被 `req.page_table`
  引用时不能直接交还；页释放路径已通过 `free(req)` 批量失效旧主机副本，但单页
  驱逐仍需要稳定的逻辑页身份。该层落地前，sidecar 的 evict 只更新 planner
  驻留状态，不释放 GPU 页。传输规划已前移到 `scheduler.schedule()` 之后、
  model runner 之前，
  本轮驱逐的页可以在 compute 前完成 prefetch。直接替换
  `DiffulexEngine.step()` 需要 C++ 持有请求状态，会与
  Diffulex `DllmReq` 形成双状态机，留到 M4 真机数据证明收益后再做；M4 真机
  实测按要求暂缓。

## 6. M4 逻辑页层设计（未实现，真机前置）

当前 `PageTable` 把逻辑页与物理 KV 槽合并为一个 `PageId`，这是 sidecar
无法安全驱逐的根因。M4 接线前应拆成三层：

* `LogicalPage`：块进入 `IN_CACHE` 后内容不可变，携带链式 xxh64、引用计数、
  主机槽、`host_valid` 与传输状态；前缀缓存以 hash → logical 索引。
* `PhysicalPage`：内核 KV 槽，只记录 `resident` 与所属逻辑页；可由 allocator
  回收，并在 H2D 后重新分配。
* `KvPageDirectory`：维护 `logical -> physical` 映射，按步 materialize 出请求
  的 `page_table` 交给 model runner。

不变量：

1. 逻辑页内容不可变；物理页号可复用，主机副本只按逻辑页索引，禁止按物理页号
   复用。
2. 共享前缀页共用一个逻辑页并增加引用计数；只有引用计数归零且无 in-flight
   传输时才能回收物理页。
3. 被调度请求的每个逻辑页在构建 `StepMetadata` 前必须有 physical 映射；
   否则由 scheduler 抢占，不能写出悬空 page table。
4. `evict` 只解除 logical→physical 映射并保留 host 副本；`prefetch` 重新分配
   物理页并 materialize。

接入路线：

* **A（推荐）**：C++ 控制面持有请求状态与 `KvPageDirectory`，替换
  `KVCacheManager`。可直接实现单页回收与稳定逻辑页，但需要 C++ 接管
  `DllmReq` 状态机，与当前 parity 基线分离。
* **B**：保留 Diffulex `DllmReq`，sidecar 通过包装 `allocate/free` 或页内容
  哈希镜像逻辑页。改动小，但物理页复用与单页释放仍受 Diffulex allocator
  约束，只能做保守驱逐。M3.10/M3.11 已包装 `free(req)` 做批量释放失效并用它
  替代每步存活页扫描，但尚未镜像逻辑页内容。

M4 真机数据出来前不落地 A/B；当前 sidecar 的 evict 保持规划态。

## 7. M4 真机实验协议（待执行）

### 7.1 变体与假设

* **B0**：原版 Diffulex，占满 KV 页后按现有 `preempt()` 整条请求释放并重算。
* **B1**：当前 sidecar，保留 Diffulex 状态机，只启用 writeback/prefetch；
  `evict` 仍不接 allocator。hook 会把本步未调度的 `running_reqs` 作为
  idle 视图交给 planner，因此 prefill 与 decode 交替时会触发 idle 页
  writeback/evict，并在下一次调度前 prefetch。用于测控制面与预取本身的
  收益和开销。
* **B2**：逻辑页层落地后，启用真实单页驱逐。
* **B3**：C++ 控制面接管请求状态，替换 `DiffulexEngine.step()` 的调度路径。

假设是：MultiBD 的块宽能把历史 KV 搬运摊薄。B1 不释放 GPU 页，因此不应
期待它减少 preempt/重算；B1 用于验证 writeback/prefetch 路径、测量控制面
与带宽开销。只有 B2 实现真实单页驱逐后，才应观察 preempt/重算下降；若 B2
仍无法降低重算，再评估 B3 接管状态机是否值得。

### 7.2 硬件与模型

* RTX 3090 / 4090 24 GB，PCIe Gen4，Host pinned memory。
* SDAR / MBD-SDAR，固定 dtype、block size、buffer size 与 sampler 配置。
* 对照组使用同一模型权重、同一 prompt 集、同一随机种子与确定性采样。

### 7.3 负载矩阵

* 上下文：4K / 16K / 32K。
* 并发：1 / 8 / 16 请求。
* 生成：固定 128 或 256 token 上限。
* 显存：分别把 KV 页预算压到默认容量的 80% / 60% / 40%。
* 额外场景：共享前缀（验证前缀缓存页共享）、冷启动与 warm prefix。

### 7.4 指标

* 端到端：TTFT、输出 token/s、step latency p50/p95。
* 调度：preempt 次数、重算 token 数、每步驻留页数与 `shortfall_pages`。
* 搬运：H2D/D2H 字节数、copy stream 等待时间、prefetch 命中率。
* 控制面：`schedule()`、planner、liveness、`complete()` 的每步耗时。
* 资源：host slots 峰值与长跑后的回收情况、pinned memory 占用。
* 正确性：输出 token 与 B0 逐步一致（确定性场景），页表与块状态无越界。

### 7.5 采集与统计

每步记录一行 JSONL：`step`、`phase`、`wall_us`、CUDA event 时间、
writeback/prefetch/evict 段数与字节数、`demand_pages`、`shortfall_pages`、
host slots、preempt 次数。预热 20 步，测量 100 步，重复 3 次取中位数与
p95；所有 CUDA 计时使用 event，不用 CPU `time.perf_counter()` 代替。
sidecar 的 `trace` 回调已提供 schedule/plan/copy 分段 wall time 与计划统计，
可直接作为 JSONL 的 CPU 侧字段；`incremental_liveness` 标明本步是否走了
增量回收路径，`release_us` 在回退扫描时才有实际开销。

### 7.6 执行顺序与停止条件

1. 先跑 B0 vs B1 的 4K 场景，确认输出一致且 sidecar 没有明显 step 回归。
2. 只有 B1 在 4K 的 p50 step latency 回归可接受，才扩到 16K/32K。
3. 若 B1 开销可接受但 preempt/重算仍频繁，且受限显存下收益明确，再做 B2
   逻辑页层。
4. B2 只有在单页驱逐确实降低 stall 或重算时，才考虑 B3 接管状态机。
5. 任一阶段出现输出不一致、host slot 泄漏、页表悬空或无法解释的带宽回退，
   停止扩展并先修正确性。

### 7.7 RTX 4090 M4 实测基线记录（2026-12-16）

* **硬件与模型**：单卡 RTX 4090 (24 GB)，`Gen-Verse/TraDo-4B-Instruct`（`sdar` 架构，36 层，8 KV heads，`page_size=32`，`block_size=4`，`buffer_size=1`，4.5 MiB/页），配置见 `bench/m4/trado4b.yaml`。
* **4K 基线对照（`num_pages=2114`，`warmup=1`，3 次重复中位数）**：
  * `c=1`：`b0` 37.50 tok/s / `44.49 ms`；`b1p`（纯规划）39.28 tok/s / `42.25 ms`；`b1`（含 589.5 MiB D2H）37.76 tok/s / `44.86 ms`（+0.8%）。全部 3/3 逐 token `identical`，`host_slots` 528/528 零泄漏。
  * `c=8`：`b0` 121.09 tok/s / `65.60 ms`；`b1p` 123.24 tok/s / `65.41 ms`；`b1`（含 2,376 MiB D2H）118.00 tok/s / `67.49 ms`（+2.9%）。全部 3/3 `identical`，528/528 零泄漏。
* **4K 受限显存压测（`num_pages` 压到 80%=1691 / 60%=1268 / 40%=846，`c=8, 16`，`host_slots=2048`）**：
  * `p80% c=16` 触发真实抢占 `preempt=1`（重算 `4,164` tokens）；`b0` 与 `b1` 输出 `identical`，`host_slots` 2048/2048 零泄漏。
  * 暴露出 B1 的**无条件写回税**：`p80%/p60% c=16` 下 `b1` 搬运了 9.4–9.8 GiB D2H 但 `pf=0.0 MiB`，吞吐下降 11%–16%；`p40%` 并发从 16 拆成 6+6+4 波次串行化，吞吐从 134.10 跌至 94.38 tok/s（-29.6%）。
* **8K / 16K 长上下文（`num_pages=1024`，预留激活显存，`c=1`）**：
  * `8K`：`b0` prefill/重算 `785.0 ms`（KV 1,165.5 MiB，估算 H2D ~50 ms，**~16×**）；`b1p` `plan=910 us`，`b1` `decode=48.40 ms`（+1.8%）。
  * `16K`：`b0` prefill/重算 `2,222.2 ms`（KV 2,313.0 MiB，估算 H2D ~98 ms，**~23×**）；`b1p` `plan=1865 us`，`b1` `decode=60.35 ms`（+3.6%）。全部 `identical`，2048/2048 零泄漏。
* **三点核心推论**：(1) 4K→16K 重算代价二次膨胀到 15×–23×；(2) B1 异步 DMA 几乎完全被 MultiBD 宽步长（45–60 ms）掩盖，主要额外开销来自无水位控制的写回和 `request_view` 的全块列表扫描；(3) 需要进入 **B2**，将"只写不换"改为"水位门控 + 抢占换出到 Host DRAM + 再准入异步 H2D 预取免重算"。

## 8. M5 / B2：抢占换出与水位预写回（已实现，待 4090 对决实测）

* **组件**：`DiffulexKvSwapHook`（`python/diffulex_ctrl/diffulex_offload.py`）与增强后的 `KvCopyStream.submit_d2h` / `submit_h2d`（`python/diffulex_ctrl/runtime.py`）。
* **两种工作模式**（接入 `bench/gpu_m4_experiment.py`）：
  * **`b2`（`writeback_watermark=0.0`）**：无压零搬运开销；仅在 `scheduler.preempt(req)` 发生时，用 `submit_d2h(wait_compute_first=True, block_compute_after=True)` 把该请求已提交的 `IN_CACHE` 页换出到逻辑主机页槽并保存块状态；再准入时分配新 GPU 页，走 `submit_h2d(block_compute_after=True)` 异步回填，恢复 `DECODING` 状态与 `num_cached_tokens`，跳过整条 prefill 重算，H2D 完成后自动释放主机页槽。
  * **`b2p`（`writeback_watermark > 0.0`，默认 `0.25`）**：在 `b2` 基础上，当空闲 KV 页比例低于水位时，每步从 `running_reqs` 尾部最多取 2 个候选抢占请求异步后台写回（`block_compute_after=False`，隐藏在 MultiBD decode 中）；真正被抢占时仅增量拷贝新增已提交页，并在主机槽不足时自动回收未换出请求的主动副本。
* **Python 控制面优化**：`request_view` 与 `_in_cache_prefix_len` 利用 `dllm_block_buffer` 首块编号做 O(1) 前缀快速路径；`KvCopyStream.submit_layers` 将 `_coalesce` 与层列表构建提到循环外只执行一次，零传输步直接跳过 CUDA 事件同步。
* **B2.1 连续分块 PCIe DMA（`f10398d`）**：针对 Diffulex `KVCacheManager.free()` 逆序放回导致重新分配页号呈逆序/散落的问题，在 `KvCopyStream` 中加入 `submit_unified_d2h` / `submit_unified_h2d`，在 HBM 内聚散到 32 页 staging 后执行整块连续 PCIe DMA，同时将 `b2p` 预写回收敛为单尾请求（`proactive_max_victims=1`）。RTX 4090 实测：
  * `4K (c=16, 1691页, preempt=1)`：Swap-In 步耗时从 `219.6–280.1 ms` 降至 `95.2–96.0 ms`；`b2` 端到端 `124.02 tok/s`（`b0` 为 `121.90`），前 116 生成 token 与 `b0` 零差异（`b2` 因省掉 1 步重算 NFE 多生成 4 token）。
  * `8K (c=4, 1036页, preempt=1)`：`b0` `48.11 tok/s (8.15s)` → `b2` **`51.13 tok/s (7.67s, +6.3%)`**、`b2p` **`51.02 tok/s (7.68s, +6.0%)`**，且 `b2p` 达到 **100.0% 命中（1,158.2 MiB 零浪费）**，抢占当步耗时腰斩（`115.5 → 58.7 ms`）。
  * `8K (c=8, 1030页, max_nfe=128, preempt=2)`：`b0` `51.08 tok/s (20.05s, 重算 16,452 tok)` → `b2` **`55.89 tok/s (18.32s, +9.4%)`**、`b2p` **`55.09 tok/s (18.59s)`**（100% 命中、仅 0.6 MiB 尾页补充）。`preempt=0` 时 `b2` 与 `b0` 持平（`46.32` vs `46.21 tok/s`，零无压开销）。

## 9. B3：C++ `L2PrefixStore` + 分层 GPU↔DRAM KV Cache + MultiBD Lookahead Prefetch

纯抢占救火（B2.1）在单轮短解码中受 Amdahl 定律限制（重算占比仅 3%–18%）。**B3** 将已有 Unified 连续 DMA 与 C++17 `xxhash64` 升级为面向多轮对话 / 长前缀复用的分层 KV 缓存：

* **C++ `L2PrefixStore`（`include/diffulex_ctrl/l2_prefix_store.hpp`, `src/l2_prefix_store.cpp`）**：基于 Diffulex 链式 xxh64 哈希与精确 token 切片校验，维护带 `pin_count` 保护与 O(1) LRU 淘汰的 Host DRAM 逻辑页索引；异步 `reserve_insert -> commit_insert / abort_insert` 与 `match_prefix(..., pin_hits=True) -> unpin` 保证在途 DMA 绝不被覆盖或淘汰。
* **`DiffulexTieredKvHook`（`python/diffulex_ctrl/tiered_kv.py`）**：
  * **C++ 快速分配与哈希**：以单次 C++ `hash_token_pages` 和 O(1) `popleft` 替换 Python 逐页 `xxhash` 与线性查找（消除 8K/16K 准入 `~70 ms` 控制面抖动）。
  * **L2 Writeback / Restore（`b3`）**：请求释放时把已提交的 `IN_CACHE` 整页异步写入 L2 Host DRAM；GPU L1 被挤出后再准入时从 L2 异步 H2D 拉回缺失前缀并跳过整条 prefill（若整条 prompt 100% 命中直接推进 `DECODING`）。
  * **MultiBD 步间 Lookahead Prefetch（`b3p`）**：当 `waiting_reqs[0]` 排队而 `running_reqs` 正在执行 MultiBD 宽步长 decode 时，利用预留 headroom 后的空闲显存页提前把下一请求在 L2 命中的 KV 异步预取入显存并藏在当前计算步后；并在 `can_allocate / can_append / preempt / abort` 安装抢占回收安全阀，确保预取绝不引发额外抢占或泄漏。
* **对照入口**：`bench/gpu_b3_tiered_experiment.py`（Turn 1 溢出 GPU L1 后测 Turn 2 TTFT、`actual_prefill_tokens`、L1/L2/Lookahead 命中与 `buffer_size` 块宽对照）。

构建、测试与对拍命令见仓库根目录 `README.md`。
