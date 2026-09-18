# 本机复现记录（vLLM 0.19.1 / CANN 8.5.1 / 2×910B2）

> 本文档记录在**当前机器**上复现方案 A（自定义 HCCL connector）的过程、移植改动、验证数据与踩坑。
> 原作者文档 `01`/`02`/`03` 基于 vLLM 0.11.0rc3 + CANN 8.2.RC1；本机版本已升级，**直接照搬无法启动**，
> 必须完成本文第 3 节的移植改动。
>
> 复现结论：**方案 A 在本机跑通，KV 传输正确性达 token 级一致，可与单实例性能对比**。

---

## 1. 复现结论（TL;DR）

| 项目 | 结果 |
|---|---|
| 双卡 HCCL P2P | 通过（128MB × 10，双向 ~25 GB/s） |
| PD 1P1D 端到端 | 通过，prefill :7100 / decode :7200 / proxy :9100 |
| KV 传输计数 | 616 = 11 请求 × 28 层 × (k+v)，SENT/RECV 完全配对 |
| 正确性（1.5B，greedy 对比单实例） | 4/4 请求 **token 级完全一致** |
| 正确性（7B nodca，greedy 对比单实例） | 3/3 请求 **token 级完全一致** |
| PD vs 单实例（Qwen2.5-7B） | Output 吞吐 97%；TPOT 55.9 vs 56.4 ms（一致）；TTFT +153 ms |
| 已知问题 | Qwen2.5-1M 的 DualChunk Attention 在 vllm-ascend 上输出退化（见第 5.4 节） |

---

## 2. 环境差异（原文档 vs 本机）

| 项 | 原文档（docs/01-03） | 本机 |
|---|---|---|
| 硬件 | 2× Ascend 910B2 (64GB)，逻辑 0,1 = 物理 NPU2,3 | 2× Ascend 910B2 (64GB)，逻辑 0,1 = 物理 NPU0,2 |
| 卡间拓扑 | HCCS | **PHB（PCIe host bridge）**，HCCL P2P 仍可用 |
| Driver | 25.2.1 | 25.2.1 |
| CANN Toolkit | 8.2.RC1 | **8.5.1** |
| Python | 3.11.13 | **3.11.14** |
| torch / torch_npu | 2.7.1 | **2.9.0** |
| vLLM | 0.11.0rc3 | **0.19.1** |
| vLLM-Ascend | 0.11.0rc0 | **0.19.1rc1** |
| numpy | 1.26.4 | 1.26.4（已满足） |
| 模型 | Qwen2.5-7B-Instruct（已下载） | 同路径缺失；用 HF 缓存 Qwen2.5-7B-Instruct-1M / 1.5B |

新增可用组件（CANN 8.5.1 自带，本方案未使用，但对官方路线有意义）：
`libllm_datadist.so`、`libcann_hixl.so`、`libhcomm.so`、`include/hixl`、`include/adxl`、Python `llm_datadist` 包。

---

## 3. 移植改动清单（vLLM 0.11 → 0.19.1）

### 3.1 平台/环境类

| # | 文件 | 改动 |
|---|---|---|
| 1 | `env.sh` | `PATH` 的 Python 3.11.13 → 3.11.14 |
| 2 | `scripts/launch_prefill_hccl.sh`、`launch_decode_hccl.sh` | 删除 vLLM 0.19 已移除的 `--disable-log-requests`（新 flag 为 `--enable-log-requests/--no-enable-log-requests`，默认关闭请求日志） |
| 3 | 启动脚本 | `export MODEL=${MODEL:-...}`，支持用环境变量覆盖模型（不覆盖默认值） |

### 3.2 Connector 接口适配

| # | 文件:行 | 改动 | 原因 |
|---|---|---|---|
| 4 | `hccl_pd_engine.py:22` | `from vllm.utils import get_ip` → `from vllm.utils.network_utils import get_ip` | 0.19 工具函数迁移 |
| 5 | `hccl_pd_connector.py:23` | `vllm.v1.attention.backends.mla.common.MLACommonMetadata` → `vllm.model_executor.layers.attention.mla_attention.MLACommonMetadata` | 模块路径迁移，否则 import 失败 |
| 6 | `hccl_pd_connector.py:29` | `vllm.attention.backends.abstract.AttentionMetadata` → `vllm.v1.attention.backend.AttentionMetadata` | 同上 |
| 7 | `hccl_pd_connector.py:62-65` | `__init__` 增加 `kv_cache_config` 参数并透传 `super().__init__` | 0.19 的 connector 构造签名 |
| 8 | `hccl_pd_connector.py:140` | 删除 `layer = kv_cache[forward_context.virtual_engine]`，直接 `layer = kv_cache` | 0.19 直接把 `(k, v)` 元组绑定到 `layer.kv_cache` |
| 9 | `hccl_pd_connector.py:220/248/260` | `prompt_token_ids` 可能为 `None` → `... or []` | 0.19 字段语义变化 |
| 10 | `hccl_pd_connector.py:267` | `cached_reqs.resumed_from_preemption[i]` → `req_id in cached_reqs.resumed_req_ids` | 0.19 字段结构变化 |

### 3.3 关键问题修复（不修必挂/必崩）

| # | 文件:行 | 改动 | 现象与原因 |
|---|---|---|---|
| 11 | `hccl_pd_connector.py:39-43, 143/149/192/195` | 新增 `xfer_id()`：剥离 vLLM 0.19 追加的随机 8 位后缀（`-{8hex}`），P/D 传输 key 统一 | 0.19 会把外部 request_id 变成 `<id>-<client>-<random8>`，P/D 两侧随机后缀不同，导致 consumer 永远等不到 KV，请求挂死 120s。见 5.1 |
| 12 | `hccl_pd_engine.py:266-270` | `get_finished()` 返回空集合，并清理内部记账集合 | 0.19 调度器新增 `assert req_id in self.requests`，connector 返回已释放请求的 id 会直接让 EngineCore 崩溃。我们的传输是同步的（发送/接收在 forward 内完成），无需上报异步完成。见 5.2 |

### 3.4 上游 vLLM 修补（非仓库文件）

| # | 文件 | 改动 | 原因 |
|---|---|---|---|
| 13 | `/vllm-workspace/vllm/vllm/model_executor/layers/rotary_embedding/dual_chunk_rope.py` | `torch.device(f"cuda:{idx}")` → `torch.device(f"{current_platform.device_type}:{idx}")` | 上游硬编码 CUDA 设备，Ascend 上构造 DualChunk RoPE 时报 `Torch not compiled with CUDA enabled` |

---

## 4. 验证方法与数据

### 4.1 前置：双卡 HCCL P2P

```bash
source env.sh
ASCEND_RT_VISIBLE_DEVICES=0 python scripts/hccl_p2p_test.py --rank 0 --port 9002 &
ASCEND_RT_VISIBLE_DEVICES=1 python scripts/hccl_p2p_test.py --rank 1 --port 9002 &
# 两侧均输出 "P2P test passed"（4M fp16，数据校验 OK）
```

带宽（新增 `scripts/hccl_p2p_bw.py`）：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python scripts/hccl_p2p_bw.py --rank 0 --port 9003 &
ASCEND_RT_VISIBLE_DEVICES=1 python scripts/hccl_p2p_bw.py --rank 1 --port 9003 &
# rank0->rank1: 25.06 GB/s；rank1->rank0: 24.92 GB/s（128MB × 10）
```

> 本机两卡拓扑为 PHB（PCIe），非原文档的 HCCS；HCCL P2P 可用，带宽约 25 GB/s。

### 4.2 端到端与 KV 传输计数

```bash
export MODEL=/model/Qwen2.5-7B-Instruct-nodca
bash scripts/launch_prefill_hccl.sh   # 先启动，worker 会阻塞在 HCCL 建链
bash scripts/launch_decode_hccl.sh    # 后启动
bash scripts/launch_proxy_hccl.sh
curl -s http://127.0.0.1:9100/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"'"$MODEL"'","prompt":"The capital of France is","max_tokens":32}'

grep -c 'PD-HCCL.*SENT' logs/prefill.log   # 每请求 +56（28 层 × k/v）
grep -c 'PD-HCCL.*RECV' logs/decode.log    # 每请求 +56
```

复现时累计 11 个请求：SENT = RECV = **616**（= 11 × 56），完全配对。

### 4.3 正确性（greedy 逐 token 对比单实例）

方法：同一模型、`temperature=0`，分别请求单实例（:8001）与 PD 代理（:9100），比较返回文本。

| 模型 | 请求 | 结果 |
|---|---|---|
| Qwen2.5-1.5B | "The capital of France is" ×3、日本首都问答 | 4/4 **token 级一致** |
| Qwen2.5-7B-Instruct-nodca | France、2+2（chat）、Japan | 3/3 **token 级一致** |

示例（7B nodca，PD 输出）：
- `The capital of France is` → ` Paris. It is located in the north-central part of the country, on the River Seine...`
- `What is 2+2?` → `4`
- `Question: What is the capital of Japan?` → ` Tokyo`

### 4.4 性能基准（`vllm bench serve`，128 in / 64 out，8 prompts，并发 2，rate 2）

DCA 模型（存在质量问题，仅作对照）：

| 指标 | PD（:9100） | 单实例（:8001） |
|---|---|---|
| Output 吞吐 | 17.87 tok/s | 19.43 tok/s |
| Mean TTFT | 990.24 ms | 281.36 ms |
| Mean TPOT | 95.18 ms | 96.23 ms |

nodca 模型（推荐基准）：

| 指标 | PD（:9100） | 单实例（:8001） | 说明 |
|---|---|---|---|
| Output 吞吐 | 31.45 tok/s | 32.36 tok/s | PD 为单实例的 ~97% |
| Total 吞吐 | 94.36 tok/s | 97.07 tok/s | |
| Mean TTFT | 314.20 ms | 160.73 ms | +153 ms 为 prefill + KV 传输 + 代理串行开销 |
| Mean TPOT | 55.87 ms | 56.39 ms | **一致 ⇒ decode 未重算 prompt** |

### 4.5 数值层面的说明

PD 与单实例在 greedy 下并非在所有模型上都必然逐 token 相同：prompt 最后一个 token 在 decode 卡本地计算，
末位 logits 可能因算子/批形状产生极小差异，分布平坦时会翻转 argmax。本机在 1.5B/7B 一致模型中均观测到
token 级一致，说明 KV 传输本身正确；单实例与 PD 输出若出现个别 token 分叉，应先排除模型质量问题（见 5.4）。

---

## 5. 踩坑记录

### 5.1 request_id 随机后缀（挂死）

vLLM 0.19 `input_processor.assign_request_id` 会把外部 id 变为 `<external>-<random8>`，P/D 两侧各自生成，
connector 用它作传输 key 时两边永不匹配。修复：`xfer_id()` 剥掉末尾 `-[0-9a-f]{8}`。
（如坚持环境变量方式，也可设 `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1`，但该变量已标记废弃。）

### 5.2 get_finished 触发调度器断言（EngineCore 崩溃）

0.19 `scheduler._update_from_kv_xfer_finished` 对 connector 返回值执行 `assert req_id in self.requests`。
只有 `request_finished()` 返回 True（声明异步传输）的请求才允许在 `get_finished()` 中上报。本方案传输是同步的，
改为返回空集。若未来实现异步发送，需同步实现 `request_finished → True` + 完成后再上报并释放。

### 5.3 模型分片截断

`Qwen2.5-7B-Instruct-1M` 的 `model-00001-of-00004.safetensors` 本地不完整（缺 3.66GB，实际 15.23GB 只到 11.57GB），
加载报 `SafetensorsError: incomplete metadata`。huggingface.co 在本机不可达，通过 `hf-mirror.com` 补齐：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HOME=/model/HuggingFace \
  hf download Qwen/Qwen2.5-7B-Instruct-1M model-00001-of-00004.safetensors
```

### 5.4 Qwen2.5-1M 的 DualChunk Attention 兼容性（重要）

该模型 config 含 `dual_chunk_attention_config`（chunk 262144 / local 8192）。在 vllm-ascend 0.19.1 上：

- **单实例也输出退化**（"2+2" 返回 9999、答非所问），说明与 PD connector 无关；
- **性能明显下降**：TPOT 95-96 ms，而移除 DCA 后为 56 ms（+72% 吞吐）。

临时 workaround：`/model/Qwen2.5-7B-Instruct-nodca`（symlink 全部文件 + 复制一份删掉
`dual_chunk_attention_config` 的 config.json）。对长度 < local_size(8192) 的上下文，DCA 与标准 RoPE 数学等价，
因此短上下文验证可信；**长上下文（>8192）行为不等价，不可用于生产**，需等 vllm-ascend 正式支持 DCA。

### 5.5 EngineCore 残留占用 HBM

vLLM 异常退出时 `VLLM::EngineCore` 会成为孤儿进程继续占用 HBM，新实例启动报
`Free memory on device (5.2/60.96 GiB) less than desired`。启动前需彻底清理：

```bash
pkill -9 -f "vllm[.]entrypoints"; pkill -9 -f "VLLM[:][:]EngineCore"; pkill -9 -f "disagg[_]proxy"
```

### 5.6 其他

- github.com 直连不稳定（HTTP2 framing / 超时），clone 改用 codeload tarball；
- `python -m vllm.entrypoints.openai.api_server` 仍可用，但 0.19 的 flag 有增删（见 3.1）；
- proxy 仅代理 `/v1/completions` 与 `/v1/chat/completions`，无 `/health`，prefill 失败会把错误体透传。

---

## 6. 改动文件与运行命令

本次相对仓库的改动：

```
env.sh                                        # Python 3.11.14
pd_hccl_connector/hccl_pd_connector.py        # 接口移植 + xfer_id 归一化
pd_hccl_connector/hccl_pd_engine.py           # get_ip 路径 + get_finished 修复
scripts/launch_prefill_hccl.sh                # 参数/模型默认值
scripts/launch_decode_hccl.sh                 # 参数/模型默认值
scripts/hccl_p2p_bw.py                        # 新增：双卡 P2P 带宽测试
docs/04_vLLM0.19.1_本机复现记录.md             # 新增：本文档
```

本机额外创建（非仓库文件）：

```
/model/Qwen2.5-7B-Instruct        -> HF 缓存 snapshot（DCA 原版）
/model/Qwen2.5-1.5B               -> HF 缓存 snapshot
/model/Qwen2.5-7B-Instruct-nodca  -> symlink + 移除 dual_chunk_attention_config 的短上下文 workaround
/vllm-workspace/vllm/.../dual_chunk_rope.py   # 上游 cuda 硬编码修复
```

标准启动命令：

```bash
source env.sh
export PYTHONPATH=/workspace/pd-disaggregation:$PYTHONPATH
# 先 prefill，后 decode；最后 proxy（三个进程分别放后台）
bash scripts/launch_prefill_hccl.sh
bash scripts/launch_decode_hccl.sh
bash scripts/launch_proxy_hccl.sh

curl -s http://127.0.0.1:9100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"/model/Qwen2.5-7B-Instruct-nodca","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

---

## 7. 局限与后续建议

- 仅覆盖 1P1D / TP=1 / 单机 / 非 MLA；多 P/D、TP>1、MLA、chunked prefill 未验证（与原作者结论一致）。
- 传输性能未优化：当前每层 k/v 各一次 ZMQ 往返 + 逐张量 `torch.npu.synchronize()`；7B 每请求 KV 仅 ~7MB，
  在 25 GB/s 下传输不是瓶颈，TTFT 开销主要来自 prefill 与代理串行。可选优化：k/v 合并、`HcclBatchSendRecv`、多流。
- 健壮性：`_recv_store` 超时清理、proxy `/health` 与 prefill 失败降级、并发压测。
- 官方路线：CANN 8.5.1 已带 hixl/hcomm/llm_datadist，`MooncakeConnectorV1` 仍缺 ADXL 运行时（驱动只有
  `libascend_rdma_lite.so`）；LMCache-Ascend 的 `hcomm_onesided` 通道（要求 CANN≥8.5）值得后续评估。
- DCA：关注 vllm-ascend 对 `dual_chunk_attention_config` 的支持进展，长上下文场景不应使用 nodca workaround。
