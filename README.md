# diffulex-ctrl

Diffulex MultiBD 的 C++17 控制面原型：核心调度、分页 KV 与块状态机不依赖
Torch/CUDA，通过薄 Pybind11 层输出零拷贝单步元数据，并提供 KV
Writeback/Evict/Prefetch 计划器与独立 copy stream 适配器。

## 当前进度：M1 / M2 已完成，M3 适配层、KV offload 对拍与按需驻留契约已完成

- 强类型 `ReqId`/`BlockId`/`PageId` 与三套状态枚举
- O(1) 的 `FifoAllocator`（支持按 id 摘除）与连续页 `BuddyAllocator`
- 分页 KV 表：引用计数、链式 xxh64 前缀哈希、`allocate/free/may_append`
- 固定槽位 `BlockBuffer`：环形窗口 + 增量状态计数，无逐步全量扫描
- `RequestState` 状态机：prompt 对齐、空槽激活、块提交/滑窗、EOS 与长度截断、
  `preempt`/`prefill` 恢复、自动 `max_nfe`
- `Scheduler`：prefill/decode 调度与页耗尽抢占
- CTest 单测覆盖分配器、前缀缓存命中、padded prompt、EOS、取消、抢占恢复、
  双请求乱序完成、KV 页耗尽
- 与 `refs/Diffulex` 的逐步对拍：`basic`、`shared`、`padded`、`eos`
- `StepMetadata` 单步打包：input/position/slot mapping、cu_seqlens、valid slices、
  context/prefix 长度与 padded page table，逐字段与 Diffulex `_prepare_*_req` 对拍
- `KvPrefetchPlan`：两阶段 Writeback / Evict / Prefetch，主机页槽、页级去重、
  共享前缀页只搬运一次；被调度请求的页一律固定驻留，只有空闲请求的
  干净页会被驱逐，预算不足通过 `shortfall_pages` 报出
- 步离散带宽/显存模拟器：同一 PCIe 与 VRAM 预算下对比 AR 与 MultiBD 的 stall 占比
- C++ 调度微基准与 Python 参考实现对比脚本
- Pybind11 薄边界：`Engine`/`Request`/`ScheduleBatch`/`StepBatch`，调度与
  postprocess 在 C++ 内执行并释放 GIL
- `StepBatch` 的 `input_ids`、`slot_mapping`、`page_tables` 等字段直接暴露为
  NumPy 视图，额外持有 `StepBatch` 生命周期，不做逐字段复制
- `KvCopyStream`：独立 CUDA copy stream、prefetch/writeback 分事件同步、
  连续整页 DMA 合并；CPU 环境退化为同步拷贝
- `ControlPlane`：把 C++ `schedule/step/plan/postprocess` 串成单步执行入口，
  支持注入 model runner 回调与 copy stream；没有 copy 路径但计划包含
  prefetch 时直接报错，避免未搬运就执行 compute
- `sample_output_to_step_output`：按 Diffulex `SampleOutputBase` 的
  `accepted_ids_map` / `sampled_tokens_map` / `block_writes_map` /
  `block_state_map` 精确翻译为 C++ postprocess 输入
- 主机页槽归 `PageTable` 管理，页引用归零时自动回收；planner 的
  `plan()/complete()` 明确区分 in-flight 与完成态
- sidecar 在 Diffulex `free(req)` 时按引用计数批量回收页状态与主机页槽，
  共享页保留到最后一个引用；无 `free` 钩子的 manager 回退到每步存活页扫描
- sidecar 在 Diffulex 物理页真正释放时失效主机副本与 pending 计划，
  避免物理页号复用后把旧主机副本预取进新页；每次请求批量失效，不逐页跨边界
- KV offload 计划进入逐步对拍：C++ `KvPrefetchPlanner` 与独立 Python
  oracle 比较 writeback / prefetch / evict 段、页序、主机页槽复用与预算缺口
- sidecar 的 `canonical_kv_layers` 同时适配 Diffulex `unified` 与 `distinct`
  两种 KV 布局（distinct 的 K cache 为 6 维）
- `prepare_from_step_batch` 把 C++ `StepBatch` 的扁平元数据写入 Diffulex
  静态缓冲区，并复用 `set_attn_metadata` / `init_multi_block` 尾部

尚未完成：把 `Engine` 直接替换进 `DiffulexEngine.step()` 的完整请求状态
代理、CUDA copy path 的真机验证、M4 GPU 实测。当前 M3 的接入边界是
sidecar hook：Diffulex 继续持有 `DllmReq` 状态机，C++ 只负责规划与页表。

## 构建与测试

Linux（GCC/Clang）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

可选构建 Python 适配层（需要 NumPy；pybind11 头文件优先取已安装包，否则从
Torch 自带头文件读取）：

```powershell
cmake -S . -B build-m3 -G "MinGW Makefiles" `
  -DCMAKE_CXX_COMPILER=D:/tools/mingw64/bin/g++.exe `
  -DCMAKE_MAKE_PROGRAM=D:/tools/mingw64/bin/mingw32-make.exe `
  -DDIFFULEX_CTRL_STATIC_RUNTIME=ON `
  -DDIFFULEX_CTRL_PYTHON=ON `
  -DPython3_EXECUTABLE=D:/Anaconda/python.exe
cmake --build build-m3 -j
ctest --test-dir build-m3 --output-on-failure
```

## Python 适配层

```python
import sys
sys.path[:0] = ["build-m3/python", "python"]

import diffulex_ctrl as dc

engine = dc.Engine(config, plan_config)
plane = dc.ControlPlane(engine, vram_budget_pages=16)
req = plane.add_request(0, prompt_ids, sampling_params)

step, sampler_output = plane.run_model(
    lambda batch, plan: run_diffulex_model_runner(batch, plan)
)
# sampler_output 可以是 Diffulex SampleOutputBase，也可以是 dc.StepOutput。

# 若 model runner 直接消费 StepBatch：
input_ids, positions = dc.prepare_from_step_batch(model_runner, step.plan)
```

### Diffulex sidecar

对已经有 `DiffulexEngine` 的实例，可以不替换调度器，只把 KV
writeback/prefetch/evict 规划挂到 `engine.step()` 外层：

```python
import diffulex_ctrl as dc

offload = dc.DiffulexKvOffload(
    num_pages=engine.config.num_pages,
    page_size=engine.config.kv_cache_page_size,
    host_slots=host_slots,
    bytes_per_token=kv_bytes_per_token,
)
gpu_layers = dc.canonical_kv_layers(engine.model_runner)
host_layers = dc.allocate_host_layers(gpu_layers, host_slots)

dc.DiffulexKvOffloadHook(
    engine,
    offload,
    vram_budget_pages=vram_budget_pages,
    gpu_layers=gpu_layers,
    host_layers=host_layers,
    copy_stream=dc.KvCopyStream(),
).install()
```

sidecar 包装 `scheduler.schedule()`：在调度结果返回后、model runner 执行前
规划并提交传输，因此不会和 Diffulex 自己的请求状态机争抢状态所有权。
`DiffulexKvOffloadHook` 支持可选 `trace` 回调，每步给出
sync/schedule/release/plan/copy 分段耗时、计划字节数与 host slot 余量，
可直接写入 M4 的 JSONL。
当前只完成 CPU 级规划/搬运测试；真实 CUDA 事件与模型 KV 布局需要在 M4
真机验证。planner 现在固定被调度请求的全部页（attention 会读取完整
`context_len`），只对未调度的空闲请求页生成驱逐计划；hook 在每次
`schedule()` 后把本步未调度的 `running_reqs` 作为 idle 视图传给 planner，
因此新请求 prefill 时，已有 decoding 请求的干净页会被写回并驱逐，下一步
decode 前再 prefetch。`evict_pages` 仍只
更新 planner 的驻留状态，没有把 GPU 页交还 Diffulex KV allocator。真正
接线还差一层稳定的逻辑页到物理页映射：Diffulex 会回收并复用物理页号，
sidecar 已在 Diffulex `KVCacheManager.free(req)` 时按引用计数批量调用
`invalidate_pages`，清除主机副本与驻留状态，并取消本轮计划中尚未完成的搬运
记录，页号复用时不会再把旧备份当成新页。调度后规划已经保证被驱逐页可以在
compute 前完成 prefetch；当前 hook 仍只用于验证 CPU 搬运路径。单页驱逐仍需要
逻辑页层的内容标识与稳定映射，因此 evict 继续不接真实 allocator。

Windows/MinGW（仓库当前验证环境）：

```powershell
cmake -S . -B build -G "MinGW Makefiles" `
  -DCMAKE_CXX_COMPILER=D:/tools/mingw64/bin/g++.exe `
  -DCMAKE_MAKE_PROGRAM=D:/tools/mingw64/bin/mingw32-make.exe `
  -DDIFFULEX_CTRL_STATIC_RUNTIME=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## 与 Diffulex 对拍

对拍脚本使用 `refs/Diffulex` 的原始 `MultiBDReq`/`MultiBDScheduler`，以相同的
确定性 sampler 驱动，逐步比较请求状态、token、块状态与页表。

```powershell
python python/parity_check.py --binary build-m3/diffulex_ctrl_parity_dump.exe
python python/parity_check.py --scenario padded --oracle
```

首次运行会导入 Diffulex 与 Torch，耗时明显长于 C++ 单测；该脚本不参与 CTest。

可选的真实 mixin CPU 集成检查（同样依赖 `refs/Diffulex`，不参与 CTest）：

```powershell
$env:DIFFULEX_CTRL_BUILD_DIR = "build-m3"
python tests/python/test_step_batch_integration.py
```

脚本用同一确定性 sampler 同步驱动参考 scheduler 与 C++ `ControlPlane`，在
`basic` / `shared` / `padded` 三组场景逐步对比真实 mixin 的静态缓冲区与 attention
元数据，覆盖 prefill、decode 与滑窗提交；同一 scheduler 上还会安装
`DiffulexKvOffloadHook`，与独立 `OffloadOracle` 逐步对拍 sidecar 的
writeback / prefetch / evict 计划与预算缺口。

## 离线评估与微基准

```powershell
.\build\diffulex_ctrl_sim_report.exe
.\build\diffulex_ctrl_bench.exe --requests 64 --max-reqs 16
python python\scheduler_bench.py --compare --requests 256 --max-reqs 16
.\build-m3\diffulex_ctrl_kv_plan_bench.exe --requests 16 --pages-per-req 4096 --steps 30
.\build-m3\diffulex_ctrl_kv_plan_bench.exe --requests 16 --pages-per-req 4096 --steps 30 --churn 1
$env:DIFFULEX_CTRL_BUILD_DIR = "build-m3"
python bench\sidecar_liveness_bench.py
```

本机 256 请求、16 并发的小样本中，C++ 调度吞吐约为 Python 参考实现的
10–30 倍，随机器负载波动；该数字只反映控制面开销，不代表端到端推理加速。
16 请求 × 32K 上下文（`pages-per-req=4096`）下，KV planner 稳态约
1.1 ms/步，churn 场景约 1.4 ms/步；同样只反映控制面开销。
同规模下回退路径的 `release_unseen` 枚举约 4.6 ms/步；真实 Diffulex 已走
增量 `free` 钩子，默认不再执行该扫描。

## M4 GPU 实验

单卡、`tensor_parallel_size=1`。`bench/gpu_m4_experiment.py` 每个进程加载
一次模型并跑一组上下文/并发矩阵，输出：

* `steps.jsonl`：每个 engine step 一行，含 CUDA event 延时、驻留页、preempt、
  sidecar 的 writeback/prefetch 段数与字节数。
* `runs.jsonl`：每次 `generate()` 的汇总（p50/p95、TTFT、吞吐、preempt、
  host slot 余量）。
* `outputs.json`：每个请求的 token 序列与 sha256，用于 B0/B1 一致性对比。

先修改 `bench/m4/sdar.yaml` 的 `model`，然后：

```bash
# 冒烟：1K 上下文、2 并发、16 步
python bench/gpu_m4_experiment.py --config bench/m4/sdar.yaml \
  --variant b0 --smoke --out runs/smoke-b0
python bench/gpu_m4_experiment.py --config bench/m4/sdar.yaml \
  --variant b1 --smoke --out runs/smoke-b1

# 4K 主实验（B0 / 仅规划 / 真实搬运）
python bench/gpu_m4_experiment.py --config bench/m4/sdar.yaml \
  --variant b0 --out runs/b0-4k
python bench/gpu_m4_experiment.py --config bench/m4/sdar.yaml \
  --variant b1p --out runs/b1p-4k
python bench/gpu_m4_experiment.py --config bench/m4/sdar.yaml \
  --variant b1 --out runs/b1-4k

python bench/gpu_m4_experiment.py --compare runs/b0-4k runs/b1-4k
```

`b1p` 只跑 planner、不做主机搬运，用来把 sidecar 的 CPU 开销和 DMA 开销分开。
当前 B1 不释放 GPU 页，因此 preempt 次数应与 B0 接近；先用它验证输出一致、
`incremental_liveness=true`、host slot 不泄漏，再扩到 16K/32K 和受限页预算。

## 目录

| 路径 | 内容 |
| --- | --- |
| `include/diffulex_ctrl/` | 纯 C++17 控制面接口 |
| `src/` | 分配器、页表、块缓冲、请求状态机、调度器实现 |
| `tests/unit_tests.cpp` | CTest 单测 |
| `tests/parity_dump.cpp` | 对拍用 C++ trace 生成器 |
| `python/parity_check.py` | Diffulex oracle 与 trace 比较 |
| `bindings/python_bindings.cpp` | Pybind11 薄边界与零拷贝 NumPy 视图 |
| `python/diffulex_ctrl/` | Python 包与 `KvCopyStream` 适配器 |
| `tests/python/test_bindings.py` | 不依赖 GPU 的绑定/视图/CPU DMA 测试 |
| `tests/python/test_step_batch_integration.py` | 与 Diffulex mixin 的 `StepBatch` 可选 CPU 集成检查 |
| `bench/scheduler_bench.cpp` | C++ 调度微基准 |
| `bench/kv_plan_bench.cpp` | KV planner 长上下文微基准 |
| `bench/sidecar_liveness_bench.py` | sidecar 回退存活页扫描微基准 |
| `bench/gpu_m4_experiment.py` | B0/B1 GPU 逐步采集与输出一致性对比 |
| `bench/m4/sdar.yaml` | M4 单卡实验配置模板 |
| `bench/simulation_report.cpp` | PCIe/VRAM 扫描报告 |
| `python/scheduler_bench.py` | C++ / Python 调度吞吐对比 |
| `docs/Research_Diffulex_DeepInfer.md` | 立项调研与总体架构 |

## 下一步

1. **M3 收尾已完成**：sidecar 规划、sampler 输出翻译、零拷贝视图、CPU DMA
   与 KV offload 逐步对拍均已覆盖。
2. **M4 准备**：`StepBatch` 静态缓冲区消费与 fake runner 测试已完成；剩余
   工作是把主机层布局、真实 in-flight 事件接到真实 model runner，并补一层
   逻辑页→物理页间接映射，解决 Diffulex 物理页号复用与单页回收。直接替换
   `DiffulexEngine.step()` 需要 C++ 持有请求状态，留到真机数据证明值得后再做。
3. **M4 真机**：3090/4090 单卡实测，用 `bench/gpu_m4_experiment.py` 采集。
   在逻辑页层落地前，sidecar 的 evict 不接入真实 allocator。实验变体、
   负载矩阵、指标与停止条件见 `docs/Research_Diffulex_DeepInfer.md` §7。
