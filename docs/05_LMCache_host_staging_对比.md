# LMCache / LMCache-Ascend host staging PD 实验记录

> 目标：在单机 2×910B2（vLLM 0.19.1 / vllm-ascend 0.19.1rc1 / CANN 8.5.1）上，用
> **LMCache + LMCache-Ascend** 实现 host staging（KV 经 CPU DRAM 中转）的 PD 分离，
> 并与现有 HCCL 直传、单实例基线同条件对比。
>
> 测试口径：**与 vLLM 官方完全一致**——`vllm bench serve` 经代理测客户端收到的**第一个流式 token**
> （proxy 把 prefill 请求的 `max_tokens=1` 输出丢弃，用户可见首 token 由 decode 实例产生）。
> 不做 SGLang 式 "handoff token" 变体。

---

## 1. 结论（TL;DR）

| 数据面 | 实现 | 正确性（greedy vs 单实例） | 是否真正传输 KV |
|---|---|---|---|
| hccl 直传（对照） | 自定义 `HcclPDConnector` + HCCL P2P | 5/5 token 级一致 | ✅ |
| **LMCache TCP（host staging，本方案重点）** | **LMCache 0.4.3 + LMCache-Ascend 插件 + `lm://` CPU server** | 5/5 token 级一致 | ✅（`Stored` / `hit tokens` 日志） |
| host_shm（对比臂，精简） | 自定义 connector `transport=host_shm`（D2H→`/dev/shm`→H2D） | 5/5 token 级一致 | ✅（`PD-SHM` 280/280） |
| 单实例基线 | - | 参照 | - |

- 三种 PD 的 **TPOT 完全一致**（55.3~56.6 ms）⇒ decode 均未重算 prompt。
- **同机场景 host staging(TCP) 的 TTFT 反而优于 HCCL 直传**（2048 输入：426 ms vs 587 ms）：
  瓶颈在传输协议实现（逐张量 RPC/同步）而非链路带宽（KV 117MB/请求，25GB/s 仅需 ~5ms）。
- LMCache 自带 `local_disk` 无法跨进程共享（索引为进程内字典），shm 对比臂用自定义 connector 实现（见第 4 节）。

---

## 2. 测试口径与实验设置

### 2.1 指标定义（与 vLLM 官方一致）

- **TTFT**：客户端发出请求 → 收到**第一个流式输出 chunk** 的时间（`vllm bench serve` 源码定义）。
  PD 下该值包含：proxy 转发 + prefill 实例计算 prompt KV + KV 交付/加载 + decode 首个前向采样。
  prefill 请求（`max_tokens=1`）的输出被代理丢弃，**不计入 TTFT**——这是 vLLM 官方 disagg 代理的既定行为。
- **TPOT**：每请求 `(总延迟 − TTFT) / (输出 token 数 − 1)`，即首 token 之后的平均 decode 步耗时。
- **ITL**：相邻流式 chunk 的到达间隔分布；**E2EL**：单请求端到端延迟。

### 2.2 压测参数（四个 arm 共用）

```bash
vllm bench serve --backend vllm \
  --model /model/Qwen2.5-7B-Instruct-nodca \
  --tokenizer /model/Qwen2.5-7B-Instruct-nodca \
  --dataset-name random \
  --random-input-len 128|2048 --random-output-len 64 \
  --num-prompts 8 --max-concurrency 2 --request-rate 2 \
  --host 127.0.0.1 --port 9100|8001 --endpoint /v1/completions \
  --ignore-eos --save-result --result-dir /tmp/opencode/bench_*
```

| 参数 | 含义/选择理由 |
|---|---|
| `--dataset-name random` | 合成 token 序列、长度精确可控，避免请求间前缀共享干扰 |
| `--random-input-len 128 / 2048` | 128：KV <1 chunk，协议开销主导；2048：约 117MB KV/请求，暴露数据面差异 |
| `--random-output-len 64` + `--ignore-eos` | 固定输出量，防止提前 EOS 导致吞吐不可比 |
| `--max-concurrency 2`、`--request-rate 2` | 轻并发；到达间隔服从 gamma 分布（默认 burstiness=1 ⇒ 泊松到达） |

### 2.3 部署侧受控变量

四组一致：同一模型/tokenizer、`--enforce-eager`、`--no-enable-prefix-caching`、TP=1、
`--block-size 128`、`--max-model-len 32768`、`--gpu-memory-utilization 0.9`。
PD 为 1P1D（prefill NPU0 / decode NPU2），单实例仅用 NPU0。

---

## 3. LMCache / LMCache-Ascend 方案实现（重点）

### 3.1 组件与版本选型

| 组件 | 版本 | 说明 |
|---|---|---|
| LMCache server | 0.4.3（CPU 后端） | 独立进程，`python -m lmcache.v1.server 127.0.0.1 6800 cpu` |
| lmcache | **0.4.3**（源码构建） | 0.4.3 无 aarch64 wheel，需 `NO_CUDA_EXT=1` 从 sdist 构建 |
| lmcache-ascend | main（钉 `e05a757…`） | 提供 NPU GPU connector + `c_ops` 编译扩展 |
| vLLM / vllm-ascend | 0.19.1 / 0.19.1rc1 | 使用 vllm-ascend 注册的 `LMCacheAscendConnector` |
| CANN | 8.5.1 | 构建期启用 hixl/hcomm one-sided 通道 |

**为什么是 0.4.3（关键结论）**：
- `lmcache 0.5.5`（aarch64 wheel 可用）只有平台层软回退，**没有 NPU 的 GPUConnector**，
  初始化直接报 `RuntimeError: No supported npu connector found`，LMCache 进入
  `degraded mode (recompute)`——看起来能跑，实际 KV 完全不传输。
- `lmcache 0.4.4`（PyPI 有 aarch64 wheel）把 allocator 拆到 `memory_allocators/`，并把
  `CudaIPCWrapper` 改名 `DeviceIPCWrapper`。LMCache-Ascend main 引用的是旧布局
  （`from lmcache.v1.memory_management import PagedCpuGpuMemoryAllocator`、
  `from lmcache.v1.multiprocess.custom_types import CudaIPCWrapper`），import 直接失败。
- 插件仓库自身的 `Dockerfile.a2.openEuler` 钉的也是 **lmcache==0.4.3**，与代码符号一致
  （其 README 兼容矩阵写 0.4.4、CI 装 0.4.4，属文档滞后）。

### 3.2 安装步骤

仓库提供一键脚本与补丁：`tools/lmcache-ascend/`（install.sh + cmake patch + README）。

```bash
# 1) 隔离 venv（--system-site-packages 复用系统 torch/torch_npu/vLLM，避免升级 numpy 破坏 CANN）
python3 -m venv --system-site-packages /workspace/lmcache-venv
# 2) lmcache 0.4.3：源码构建
NO_CUDA_EXT=1 /workspace/lmcache-venv/bin/pip install --no-deps lmcache==0.4.3
# 3) 最小运行依赖（不装 cufile-python/awscrt 等 CUDA/云存储重依赖）
/workspace/lmcache-venv/bin/pip install sortedcontainers aiofiles aiofile blake3 pyyaml \
  psutil py-cpuinfo msgspec safetensors cachetools fastapi uvicorn httptools httpx aiohttp cryptography
# 4) LMCache-Ascend：下载源码 + 子模块钉 commit + 打补丁 + 构建
bash tools/lmcache-ascend/install.sh
```

LMCache-Ascend 构建要点：
- 子模块来源与钉定版本（GitHub 不可达时用 gitcode/atomgit）：
  `third_party/hcomm` = `gitcode.com/cann/hcomm.git@4ca1db91…`；
  `third_party/kvcache-ops` = `atomgit.com/openeuler/kvcache-ops.git@de43ed5d…`
- **CMake 补丁**：CANN 8.5.1 中 `pkg_inc/toolchain/prof_api.h` 需要 `pkg_inc/profiling` 在 include 路径中，
  否则 hixl 目标编译报 `prof_common.h: No such file or directory`。补丁见
  `tools/lmcache-ascend/cmake-hixl-profiling.patch`。
- 安装：`SETUPTOOLS_SCM_PRETEND_VERSION=0.4.4 pip install --no-build-isolation --no-deps .`

### 3.3 配置与启动

配置（`configs/lmcache/host/`）：

```yaml
# prefiller: local_cpu: False; remote_url: lm://127.0.0.1:6800; remote_serde: naive; save_unfull_chunk: true
# decoder:   同上 + save_unfull_chunk: true; save_decode_cache: false; 且不设 retrieve_locations
```

启动（代理与 hccl 方案共用，:9100）：

```bash
/workspace/lmcache-venv/bin/python -m lmcache.v1.server 127.0.0.1 6800 cpu &
LMCACHE_CONFIG_FILE=configs/lmcache/host/lmcache-prefiller-host.yaml \
PYTHONHASHSEED=0 bash scripts/launch_prefill_lmcache_host.sh
LMCACHE_CONFIG_FILE=configs/lmcache/host/lmcache-decoder-host.yaml \
PYTHONHASHSEED=0 bash scripts/launch_decode_lmcache_host.sh
bash scripts/launch_proxy_hccl.sh
```

关键参数：
- `--kv-transfer-config` 用 **`LMCacheAscendConnector`**（vllm-ascend 注册；import 时触发
  `lmcache_ascend` 的 GPUConnector/工厂补丁），producer/consumer extra config 带
  `discard_partial_chunks: false`、`lmcache_rpc_port: producer1/consumer1`。
- 两侧 `PYTHONHASHSEED=0`（chunk hash 一致性）。

### 3.4 兼容性坑清单（实测）

1. `save_unfull_chunk` **同时影响 lookup 的 chunk 切分**：两侧必须同为 `true`，否则 <256 token
   的 prompt 永远 miss（我们最初 decoder 设 false，现象是所有请求 `hit tokens: 0` → decode 本地重算）。
2. decoder 不要设 `retrieve_locations`：该字段会作为 lookup 的 `search_range` 过滤后端，写错会查不到
   `RemoteBackend`（留空则搜索全部后端）。
3. `remote_serde` 用 `naive`：无序列化/压缩拷贝；`cachegen` 依赖 CUDA 算子，NPU 不可用。
4. PUT 是异步后台发送、无应用层 ACK；GET 是同步 RPC（`lookup_timeout_ms=3000`）。
5. 模型短 prompt（<256 token）也要两侧 `save_unfull_chunk: true`（同 1）。
6. lmcache 0.4.3 的 vLLM 适配层返回旧式 `int`，vLLM 0.19.1 的包装层已兼容（自动转 tuple）。

### 3.5 正确性验证

方法：同一 prompt、`temperature=0`，对比 PD 代理（:9100）与单实例（:8001）返回文本是否逐 token 相同。

| 项 | 结果 |
|---|---|
| 5 个请求（France ×3、2+2 chat、Japan） | **5/5 token 级一致** |
| 传输证据 | prefiller 日志 `Stored 6 out of 6 tokens`；decoder 日志 `LMCache hit tokens: 8, need to load: 7` |
| 样例 | `The largest planet in the solar system is` → ` Jupiter. It is a gas giant...`；`The chemical symbol for gold is` → ` Au, which comes from the Latin word aurum...` |

> `need to load: N-1` 的含义：decode 本地补算最后 1 个 prompt token 并采样首 token，其余 KV 由
> LMCache server 加载（vLLM 调度器要求每步至少计算 1 个 token）。

### 3.6 基准与解读

**128 输入 / 64 输出**

| 数据面 | Output tok/s | Total tok/s | Mean TTFT | Mean TPOT |
|---|---|---|---|---|
| hccl 直传 | 31.45 | 94.36 | 314.20 ms | 55.87 ms |
| **LMCache TCP** | **32.25** | **96.74** | **231.42 ms** | **55.61 ms** |
| host_shm | 31.45 | 94.36 | 308.82 ms | 55.96 ms |
| 单实例 | 32.36 | 97.07 | 160.73 ms | 56.39 ms |

**2048 输入 / 64 输出（KV ≈ 117 MB/请求）**

| 数据面 | Output tok/s | Total tok/s | Mean TTFT | Mean TPOT |
|---|---|---|---|---|
| hccl 直传 | 29.57 | 975.73 | 587.25 ms | 56.60 ms |
| **LMCache TCP** | **30.78** | **1015.63** | **425.73 ms** | **55.83 ms** |
| host_shm | 29.78 | 982.66 | 564.76 ms | 55.30 ms |
| 单实例 | 32.01 | 1056.31 | 247.03 ms | 55.93 ms |

解读：
- 四组 **TPOT 一致** ⇒ 三种 PD 的 decode 都没有重算 prompt。
- TTFT 排序 `单实例 < LMCache-TCP < host_shm ≈ hccl`：LMCache 的远端读写是批量/异步 RPC，
  decoder 可提前加载；自定义 connector 目前逐张量同步（56 次 ZMQ 往返 + 每张量 synchronize），
  协议开销大于链路差异。
- 2048 输入下 KV 117MB，HCCL 25GB/s 仅需 ~5ms ⇒ **带宽不是瓶颈**，优化重点在批量/流水线化。

---

## 4. shm 对比臂（精简）

- **为什么不用 LMCache 自带方案**：`LocalDiskBackend.contains` 只查进程内 `self.dict`（无目录扫描），
  无法看到另一进程写入的 chunk；MP 架构的 posix shm 只服务实例内 worker↔server，不跨实例。
- **实现**：自定义 connector 增加 `transport=host_shm`（`pd_hccl_connector/hccl_pd_engine.py`）：
  128MB `/dev/shm` 单缓冲，producer `copy_` D2H 后发 META，consumer H2D 后回 ACK 释放缓冲；
  控制面仍走 ZMQ。启动：`scripts/launch_prefill_shm.sh` / `launch_decode_shm.sh`。
- **结果**：正确性 5/5；`[PD-SHM]` SENT/RECV = 280/280；性能见第 3.6 节表格（与 hccl 接近）。
- 详细实现见源码文件，本文不展开。

---

## 5. 改动文件与复现命令

```
docs/05_LMCache_host_staging_对比.md          # 本文档
docs/04_vLLM0.19.1_本机复现记录.md             # 环境移植与 hccl 方案验证
pd_hccl_connector/hccl_pd_engine.py            # transport=host_shm（含 hccl 数据面）
pd_hccl_connector/hccl_pd_connector.py         # vLLM 0.19.1 适配 + xfer_id 归一化
scripts/launch_prefill_lmcache_host.sh         # LMCache TCP arm
scripts/launch_decode_lmcache_host.sh
scripts/launch_prefill_shm.sh                  # host_shm arm
scripts/launch_decode_shm.sh
configs/lmcache/host/lmcache-{prefiller,decoder}-host.yaml
tools/lmcache-ascend/install.sh                # 插件一键安装
tools/lmcache-ascend/cmake-hixl-profiling.patch
tools/lmcache-ascend/README.md
```

环境侧（不在仓库）：`/workspace/lmcache-venv`（已安装）、`/workspace/lmcache-ascend-src`（源码+子模块）。

---

## 6. 局限与后续

- 仅验证同机（TCP 回环 / 共享内存）；跨机需真实 NIC，结论不可直接外推。
- 每组仅 1 次、8 个请求；泊松到达下方差偏大，P99 参考价值有限（结论看 Mean/Median）。
- 未测 CPU 占用与 host 内存带宽。
- 后续优化方向：自定义 connector 批量化/异步化（合并 k/v、批量 META、去逐张量 synchronize），
  或直接使用 LMCache PD 直连通道（插件含 `hccl_channel`/`hixl_channel`，CANN 8.5.1 已具备 hixl/hcomm）。
- 建议向 LMCache-Ascend 上游反馈：0.4.4 改名/拆包导致插件不可用，兼容矩阵与 Docker 钉版本不一致。
