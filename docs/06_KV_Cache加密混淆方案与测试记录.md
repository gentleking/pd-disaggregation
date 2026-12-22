# PD 分离 KV Cache 加解密/混淆方案设计与测试记录

> 分支：`feat/pd-dsgg-obfuscation`（基于 `feat/cpu-dram-kv-cache`）
> 日期：2026-12-18
> 测试环境：单机 2× Ascend 910B2，CANN 8.5.1，Python 3.11.14，torch/torch_npu 2.9.0，vLLM 0.19.1，vLLM-Ascend 0.19.1rc1，numpy 1.26.4
> 模型：`/root/models/Qwen2.5-7B-Instruct`（`torch_dtype=bfloat16`，28 层，4 个 KV head，head_dim=128，`block_size=128`）

## 1. 目标与范围

在现有 `HcclPDConnector`（1P1D / TP=1）上，对跨卡传输的 KV cache 增加加解密或混淆能力，并且**与 producer 侧 CPU DRAM host cache 联动**：

1. 先测试**无任何加解密/混淆方案**的基线性能；
2. 在 connector 层实现三种方案：
   - 方案一：直接对 KV cache 做异或（`xor`）；
   - 方案二：对每个 head 的 KV 向量左乘正交矩阵（`orthogonal`）；
   - 方案三：使用 `npu_aes_ctr_operator` 已安装的加解密算子（`aes_ctr`）；
3. 所有方案的密文/混淆结果同时用于 HCCL 传输和 host cache 存储，host cache 命中时先逆变换再注入 producer KV buffer；
4. 记录设计、代码修改细节、正确性验证、微基准和端到端性能结果。

范围边界：
- 仅修改 `pd_hccl_connector` 与启动/测试脚本，**不修改** `hccl_pd_engine.py`、vLLM、vLLM-Ascend、HCCL 或 CANN 算子；
- 仅支持当前验证配置（1P1D / TP=1 / 单机 / Qwen2.5-7B / block_size=128 / host cache 开启）；
- XOR 与正交矩阵属于**混淆**而非密码学安全；AES-CTR 受现有算子接口限制（固定零 IV），通过逐 block/layer 派生 key 避免密钥流复用，详见第 4.5 节。

## 2. 配置与复现入口

测试使用的密钥为仅用于测试的 32 字节 hex（生产环境必须替换，不写入仓库）：

```bash
export KV_CRYPTO_KEY=00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff
export KV_CRYPTO_MODE=none|xor|orthogonal|aes_ctr
bash scripts/launch_prefill_hccl.sh
bash scripts/launch_decode_hccl.sh
bash scripts/launch_proxy_hccl.sh
```

也可以通过 `kv_connector_extra_config.crypto_key` 传入密钥（hex 字符串）；`KV_CRYPTO_KEY` 环境变量与它二选一。密钥要求至少 16 字节（hex 至少 32 字符），从未加密日志输出。

测试/基准脚本：

```bash
# 单元与算子预检（seeds、AES golden、三方案 roundtrip、host cache 密文联动）
source env.sh
export PYTHONPATH=/root/pd-disaggregation:$PYTHONPATH
python3 scripts/test_kv_transform.py --output benchmarks/kv_crypto/unit/preflight.json

# 微基准（28 层 × k/v × 6/16 blocks）
python3 scripts/bench_kv_transform.py --output benchmarks/kv_crypto/micro/microbench.json

# 冷/热 host cache 请求基准（660-token prompt × 3 个不同前缀变体，各 cold + warm）
python3 scripts/bench_kv_crypto.py --label <mode> --variants 3 \
  --prompt-tokens 660 --max-tokens 24 \
  --output benchmarks/kv_crypto/<mode>/repeated_cold_warm.json

# 标准 vLLM 基准（每个模式、输入长度 128/2048、重复 3 次）
vllm bench serve --backend vllm \
  --model /root/models/Qwen2.5-7B-Instruct \
  --tokenizer /root/models/Qwen2.5-7B-Instruct \
  --dataset-name random --random-input-len 128 \
  --random-output-len 64 --num-prompts 8 \
  --max-concurrency 2 --request-rate 2 \
  --host 127.0.0.1 --port 9100 --endpoint /v1/completions \
  --ignore-eos --save-result --result-dir benchmarks/kv_crypto/<mode>/bench_in128_run1
```

## 3. 基线测试结果（无任何方案）

基线在修改 connector 代码之前、在 `feat/cpu-dram-kv-cache` 代码基础上测得（`mode=none`，host cache 开启）。

### 3.1 660-token 冷/热请求（3 组不同前缀变体，取中位数）

| 阶段 | TTFT 中位数 (s) | 总耗时中位数 (s) | TTFT 均值 (s) | 总耗时均值 (s) |
|---|---:|---:|---:|---:|
| cold（host cache miss） | 0.3140 | 1.4075 | 0.3150 | 1.4012 |
| warm（host cache hit） | 0.3536 | 1.4481 | 0.3588 | 1.4395 |

- 3 个 cold 请求均未命中，3 个 warm 请求均出现 `[PD-HOSTCACHE] hit blocks=5 tokens=640` 和 `loaded prefix blocks=5`；
- 7 个请求（1 个 warmup + 3 cold + 3 warm）共 `SENT=392`、`RECV=392`（每请求 28 层 × k/v = 56 个张量）；
- cold/warm 输出完全一致，无 ERROR/Traceback/AssertionError；
- 该配置下 warm 未比 cold 更快（660 token 的 prefill 计算收益较小，命中路径仍有 H2D/注入开销），如实记录。

### 3.2 标准 vLLM bench serve 基线（8 prompts，输出 64，并发 2，request-rate 2）

3 次运行汇总（中位数，原始每次结果见 `benchmarks/kv_crypto/summary.json`）：

| 输入长度 | 输出吞吐 (tok/s) | Mean TTFT (ms) | Mean TPOT (ms) | P99 TTFT (ms) |
|---|---:|---:|---:|---:|
| 128 | 32.532 | 290.581 | 52.764 | 307.592 |
| 2048 | 31.261 | 539.867 | 52.575 | 548.060 |

说明：输入 128 的 run1 Mean TTFT 为 873.22 ms（首次请求预热/冷启动波动），run2/3 为 290.58/279.50 ms；汇总取 3 次中位数并保留全部原始运行记录。

## 4. 方案设计

### 4.1 总体流程与块粒度

KV block 形状为 `[block_size=128, num_kv_heads=4, head_dim=128]`，dtype 为 `bfloat16`；每层有 k/v 两个张量。变换按 **block** 独立进行，保证 host cache 可以按 block hash 单独存取和逆变换。

**block seed 派生**（`compute_block_seeds`）：
- 从位置 0 开始对 prompt token 做链式 SHA-256，每个 chunk 最多 `block_size` 个 token；
- 前 `floor(len(prompt)/block_size)` 个完整 block 的 seed 与既有 host cache 的 `compute_block_hashes` 完全一致；
- 最后一个不足 `block_size` 的尾块也追加一个 seed，保证 660-token prompt 的 6 个 block（5 个完整 + 1 个 20-token 尾块）都能参与变换；host cache 仍只存完整 block。

**producer → decode 与 host cache 联动流程**：

```
producer forward (plaintext KV in NPU buffer)
  └─ save_kv_layer(layer, kv_layer)
       提取请求 block 张量
       逐 block encode(block, seed, layer, kv_index)  [NPU]
         ├─ HCCL send_tensor(encoded) → decode
         └─ host_cache.put_layer(block_hash, layer, encoded_k, encoded_v)  [D2H, 缓存密文]

producer host cache hit (warm request)
  └─ start_load_kv → _load_prefix_from_host_cache
       host_cache.get_layer() 得到 CPU 密文
       H2D 到 NPU → 逐 block decode() → 写入 producer KV buffer（明文）
       forward 计算剩余 token → save_kv_layer 再 encode → 发送/写缓存

decode forward
  └─ start_load_kv
       engine.recv_tensor() 得到 HCCL 密文
       逐 block decode(block, seed, layer, kv_index, out_dtype=layer.dtype) → 明文
       inject_kv_into_layer() 注入 decode KV buffer
```

关键点：
- `ReqMeta` 新增 `block_seeds`，producer 和 consumer 都基于 `prompt_token_ids` 计算同一组 seed；
- host cache 命中时使用 `block_hash` 作为 seed（对完整 block 等价于 `block_seeds[j]`）；
- `HostKVCache` 类本身不做加密，仍然负责按 block hash 的 LRU 存取；**存入其中的张量已是变换后的密文/混淆结果**；
- 无方案（`crypto_mode=none`）时完全走原有明文路径，不改变基线行为。

**密钥派生**：`master_key` 来自 `KV_CRYPTO_KEY`/`crypto_key`；每个 `(mode, seed, layer_name, kv_index)` 用 HMAC-SHA256 派生独立参数，producer、decode、host cache 三方独立计算得到相同结果，不需要在控制面传输密钥。

### 4.2 方案一：直接异或（`xor`）

- 每个 `(layer_name, kv_index)` 由主密钥确定性生成一个与 block 形状相同的随机 mask（按 dtype 对应整数位宽，`bfloat16` 使用 `int16` 视图）；
- 每个 block 再由 `(block_seed, layer_name, kv_index)` 的 HMAC 派生一个有符号整数 tweak，实际 mask 为 `base_mask XOR tweak`；
- 编码/解码均为 `XOR`（对称），批量实现 `encode_blocks`：构造 `[nblocks, bs, nh, hd]` 的 mask 一次异或，避免 per-block Python/内核开销；
- 编码后仍为 `bfloat16`，**bit-level 精确可逆**（roundtrip 误差 0）；
- host cache 中保存 `XOR` 后的 block，命中时用同一 seed 再 XOR 还原；
- 安全说明：仅混淆，固定 mask + per-block 常量 tweak 不具备强密码学安全性。

### 4.3 方案二：左乘正交矩阵（`orthogonal`）

- 每个 `(layer_name, kv_index)` 由主密钥确定性生成一个随机高斯矩阵并做 QR 分解，得到 `Q (128×128)`，缓存在 NPU（`torch.float32`）；
- 对每个 block `[bs, nh, hd]` reshape 为 `[bs*nh, hd]`（每行是一个 head 的 128 维 KV 向量）：
  - 编码：`Y = X @ Q^T`（等价于每个列向量左乘 `Q`）；
  - 解码：`X = Y @ Q`；
- **编码结果是 `float32`**：`bfloat16` 密文往返有约 `0.0078` 的最大误差且只有约 65% 元素精确还原，可能影响生成；`float32` 密文往返最大误差仅 `1.907e-06`（约 99.4% 元素位级一致，其余为远小于 bf16 分辨率的浮点误差），端到端 greedy 输出与基线逐 token 一致；
- 代价：正交方案传输和 host cache 存储的是 `float32`，字节数为明文 bf16 的 2 倍，同时增加 NPU fp32 矩阵乘；
- 编码/解码按 layer/kv 批量 matmul（一次处理该 layer 的全部 block），逆变换最后转回 `out_dtype`（bf16）；
- 端到端正确性验证中 3 个 cold + 3 个 warm 输出与基线完全一致，无限次重复解码误差累积（每次数据独立）。

### 4.4 方案三：AES-CTR NPU 算子（`aes_ctr`）

- 复用本机已编译部署的 C 扩展：`/workspace/kvcache-dev/aes_ctr_decrypt_op`（`torch.ops.aes_ctr`，底层调用 CANN 自定义算子 `custom_aes_ctr`），可用环境变量 `AES_CTR_OP_DIR` 覆盖路径；
- 算子限制：`uint8` ND 输入、密钥 16 字节、固定 IV=0、CTR 模式加解密同一操作；通过 `bytes` 视图将 bf16 block 视为 `uint8` 调用；
- **逐 block/layer/kv 派生 16 字节 AES-128 key**：`HMAC-SHA256(master_key, "aes_ctr|seed|layer|kv")[:16]`，避免相同密钥流复用于不同 block/layer；
- 性能实现：
  - 批量派生同一 layer/kv 下全部 block 的 key，一次 H2D 创建 `[nblocks, 16]` NPU tensor，并缓存 key 切片（LRU 上限 8192 项）；
  - 使用扩展提供的异步接口 `npu_aes_ctr_decrypt_out_async(in_u8, key, out_u8, workspace)`，按 block 顺序 enqueue 到当前 NPU stream，每层 tensor 只 `torch.npu.synchronize()` 一次，避免逐 block 同步；
  - 相比初版同步逐 block `torch.ops.aes_ctr.decrypt`（含 clone/copy 和每 block stream sync），16-block 编码耗时从 ~0.354s 降至 ~0.184s，端到端 2048 输入 Mean TTFT 从 ~3.0s 降至 ~2.2s（仍高于其余方案）；
- 预检验证：算子输出与 `pycryptodome` AES-CTR（IV=0）对 131072 字节数据逐字节一致；变换后 bf16 精确可逆（误差 0），与基线输出逐 token 一致。

### 4.5 安全边界与已知限制

- `xor` / `orthogonal` 为可逆混淆，不提供密码学机密性；`Q` 或 mask 已知即可还原；
- `aes_ctr` 使用已安装算子，接口无 nonce 参数且 IV 固定 0；当前以逐 block/layer/kv 独立 key 隔离密钥流，但不等价于标准化 nonce-based AES-CTR，也无完整性认证（AEAD），生产安全场景需要扩展算子接口或增加 MAC；
- 控制面 ZMQ 的 `ROOT`/`META`/`ACK` 仍为明文，当前只保护 KV 数据本体；如需要端到端防护应另加 ZMQ CURVE/TLS 或签名；
- host cache 的 key 为 block hash（明文计算），不包含 prompt 原文，但命中行为本身可能泄露前缀存在性；缓存仅在 producer 进程内，重启后清空；
- 本方案不修改 `hccl_pd_engine.py`，大 block/非 Qwen 结构（不同 `head_dim` 等）需要重新验证。

## 5. 代码修改细节

| 文件 | 修改内容 |
|---|---|
| `pd_hccl_connector/kv_transform.py`（新增） | `KVTransform` 实现 `none/xor/orthogonal/aes_ctr`；`compute_block_seeds`、`seed_at`；HMAC 派生；XOR 批量 mask/tweak；正交矩阵 QR 生成与批量 matmul；AES 算子加载、异步 out-of-place 调用、批量 key 缓存 |
| `pd_hccl_connector/hccl_pd_connector.py`（修改） | `ReqMeta` 增加 `block_seeds`；`HcclPDConnectorMetadata.add_request` 支持 `block_seeds`；`__init__` 读取 `crypto_mode`/`crypto_key` 并创建 `KVTransform`（日志 `[PD-CRYPTO] enabled mode=...`）；新增 `_encode_request_tensor`/`_decode_request_tensor`；producer `save_kv_layer` 变换后同时 send + host cache store；`_load_prefix_from_host_cache` H2D 后 decode 再注入；consumer `start_load_kv` recv 后 decode 再 inject；`build_connector_meta` 为 producer/consumer 生成 block seeds（含 chunked prefill 与 resumed 分支） |
| `scripts/launch_prefill_hccl.sh`（修改） | 读取 `KV_CRYPTO_MODE` 拼入 `kv_connector_extra_config.crypto_mode`（默认 `none`） |
| `scripts/launch_decode_hccl.sh`（修改） | 同上，确保 decode 侧使用同一 crypto mode；密钥通过环境变量 `KV_CRYPTO_KEY` 传递 |
| `scripts/test_kv_transform.py`（新增） | 单元/算子预检：seed 一致性、AES golden、三方案 roundtrip、host cache 存密文验证 |
| `scripts/bench_kv_transform.py`（新增） | 三方案微基准（28 层 × k/v × 6/16 blocks，编码/解码/吞吐/误差） |
| `scripts/bench_kv_crypto.py`（新增） | 代理 HTTP 客户端：固定 660-token 变体 prompt，流式记录 cold/warm 的 TTFT、总耗时、输出文本 |
| `pd_hccl_connector/host_kv_cache.py`（未修改） | 仍负责 CPU DRAM block LRU；调用方传入的数据在 crypto 模式下已是密文/混淆结果 |
| `pd_hccl_connector/hccl_pd_engine.py`（未修改） | HCCL/ZMQ 传输协议不变；只传输 connector 编码后的张量（正交模式 dtype=float32，其余 bf16） |
| `README.md` / `AGENTS.md`（修改） | 增加本分支方案入口、配置开关、host cache 密文联动说明与文档链接 |

新增配置项（`kv_connector_extra_config`）：
- `crypto_mode`：`none`（默认） / `xor` / `orthogonal` / `aes_ctr`
- `crypto_key`（可选）：hex 字符串；未设置时读环境变量 `KV_CRYPTO_KEY`
- 原有 `enable_host_cache=true`、`host_cache_bytes` 保持不变；crypto 模式不改 host cache 的 key/LRU 逻辑

## 6. 功能验证结果

原始结果：`benchmarks/kv_crypto/unit/preflight.json`、`benchmarks/kv_crypto/summary.json`。

### 6.1 单元/算子预检（`scripts/test_kv_transform.py`，全部 `all_ok=true`）

| 检查项 | 结果 |
|---|---|
| 660-token seed：完整 block hash 5 个、总 seed 6 个、前缀一致 | 通过 |
| `xor` roundtrip（6 blocks，bf16） | 精确一致，max_abs_err=0；变换前后不同；host cache 存密文并可还原 |
| `orthogonal` roundtrip（6 blocks，bf16→fp32 密文→bf16） | max_abs_err=1.907e-06；变换前后不同；host cache 存密文并可还原 |
| `aes_ctr` roundtrip（6 blocks，bf16） | 精确一致，max_abs_err=0；变换前后不同；host cache 存密文并可还原 |
| AES 算子 vs pycryptodome golden（131072 bytes，IV=0） | 逐字节一致 |

### 6.2 端到端功能（660-token prompt，3 个变体 cold+warm + warmup）

| 模式 | cold/warm 输出一致 | 与基线输出逐字一致 | host cache hit/loaded | SENT/RECV | 日志错误 |
|---|---|---|---:|---:|---|
| 基线（无方案） | 是 | 是 | 3 / 3 | 392 / 392 | 0 |
| `none`（修改后回归） | 是 | 是 | 3 / 3 | 392 / 392 | 0 |
| `xor` | 是 | 是 | 3 / 3 | 392 / 392 | 0 |
| `orthogonal` | 是 | 是 | 3 / 3 | 392 / 392 | 0 |
| `aes_ctr` | 是 | 是 | 3 / 3 | 392 / 392 | 0 |

说明：每模式 7 个请求（1 warmup + 3 cold + 3 warm），每请求 28 层 × k/v = 56 个张量，因此 392/392 证明全部 SEND/RECV 配对；`hit=3` / `loaded=3` 证明 host cache 在密文存储模式下仍能被正确命中并解码注入。基准压测中另核对 `xor`/`orthogonal` 48 请求 `SENT=RECV=2688`、`aes_ctr` 55 请求（7+48）`SENT=RECV=3080`，均无错误。

## 7. 性能测试结果

### 7.1 微基准（`benchmarks/kv_crypto/micro/microbench.json`，28 层 k/v，bf16，NPU，取 3 轮中位数）

| 模式 | tokens / blocks | 编码中位数 (s) | 解码中位数 (s) | 编码吞吐 (MiB/s，按明文计) | 解码吞吐 (MiB/s) | 密文 dtype | roundtrip |
|---|---|---:|---:|---:|---:|---|---|
| `xor` | 768 / 6 | 0.0242 | 0.0237 | 1735.42 | 1773.04 | bfloat16 | 精确 |
| `xor` | 2048 / 16 | 0.0284 | 0.0277 | 3947.76 | 4048.06 | bfloat16 | 精确 |
| `orthogonal` | 768 / 6 | 0.0100 | 0.0096 | 4182.81 | 4356.85 | float32（2×字节） | max err 1.907e-06 |
| `orthogonal` | 2048 / 16 | 0.0106 | 0.0099 | 10523.03 | 11290.46 | float32（2×字节） | max err 1.907e-06 |
| `aes_ctr` | 768 / 6 | 0.0795 | 0.0792 | 528.19 | 530.09 | bfloat16 | 精确 |
| `aes_ctr` | 2048 / 16 | 0.1843 | 0.1839 | 607.61 | 608.93 | bfloat16 | 精确 |

注：
- 微基准包含每层/kv 张量的 NPU 同步（与 connector 调用粒度一致），第 1 轮包含 mask/Q/key/算子首次初始化开销，表中取中位数；
- 正交模式密文为 float32，实际传输/缓存字节数为表中明文 bf16 的 2 倍；
- AES 使用异步 out-of-place 算子接口，每层 tensor 一次同步；初版同步逐 block 实现为 0.142/0.354s（6/16 blocks），经 key 批量化与异步化后降至 0.0795/0.1843s。

### 7.2 冷/热 host cache 端到端延迟（660-token，completion=24，3 变体中位数）

| 模式 | cold TTFT (s) | cold 总耗时 (s) | warm TTFT (s) | warm 总耗时 (s) | 相对基线 cold 总耗时 |
|---|---:|---:|---:|---:|---:|
| 基线（无方案） | 0.3140 | 1.4075 | 0.3536 | 1.4481 | - |
| `none`（修改后） | 0.3041 | 1.4085 | 0.3393 | 1.4322 | +0.1% |
| `xor` | 0.3398 | 1.4636 | 0.4400 | 1.5511 | +4.0% |
| `orthogonal` | 0.3720 | 1.6007 | 0.4512 | 1.6242 | +13.7% |
| `aes_ctr` | 0.4710 | 1.5538 | 0.5940 | 1.6757 | +10.4% |

观察：
- `none` 与基线一致，说明 connector 重构未引入回归；
- `xor` 的额外开销主要来自变换与 host cache 密文存取，冷请求增加约 56 ms；
- `orthogonal` 因 float32 密文使 HCCL/CPU DRAM 数据量翻倍且引入 matmul，冷请求增加约 193 ms；
- `aes_ctr` TTFT 增加约 157 ms（冷），但因异步算子+批量 key 优化，总耗时增加约 146 ms；warm 路径需对 host cache 密文逐块解密，附加开销较 cold 稍高。

### 7.3 标准 `vllm bench serve`（每模式每输入长度 3 次运行，中位数）

测试口径：`random` 数据集，8 prompts，输出 64 tokens，并发 2，request-rate 2，经代理 `:9100`，`--ignore-eos`。

| 模式 | 输入长度 | 输出吞吐 (tok/s) | Mean TTFT (ms) | Mean TPOT (ms) | P99 TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| 基线 | 128 | 32.532 | 290.581 | 52.764 | 307.592 |
| 基线 | 2048 | 31.261 | 539.867 | 52.575 | 548.060 |
| `xor` | 128 | 31.104 | 320.108 | 55.920 | 342.469 |
| `xor` | 2048 | 28.328 | 700.095 | 54.823 | 713.999 |
| `orthogonal` | 128 | 32.159 | 301.807 | 52.779 | 339.991 |
| `orthogonal` | 2048 | 27.855 | 1117.842 | 52.698 | 1398.852 |
| `aes_ctr` | 128 | 32.741 | 355.680 | 52.646 | 402.089 |
| `aes_ctr` | 2048 | 22.405 | 2209.178 | 52.117 | 2317.010 |

分析：
- 所有模式 TPOT 保持约 52~56 ms，说明 decode 阶段未重算 prompt，KV 经加解密/混淆后仍正确交付；
- 输入 128（1 个 block）时 `orthogonal` 几乎无 TTFT 损失（301.8 vs 290.6 ms），`xor` +29.5 ms，`aes_ctr` +65.1 ms；
- 输入 2048（16 blocks）时：`xor` Mean TTFT +160 ms（约 +30%），`orthogonal` +578 ms（约 +107%，主要来自 float32 的 2× HCCL/host cache 数据量与 fp32 matmul），`aes_ctr` +1669 ms（约 +309%，AES-CTR 算子计算+同步开销主导）；
- `xor`/`orthogonal`/`aes_ctr` 输出吞吐相对基线下降比例：输入 128 为 -4.4%/-1.1%/+0.6%，输入 2048 为 -9.4%/-10.9%/-28.3%；数值受 8 prompts 小样本与并发波动影响，单次原始数据均保存在对应 `benchmarks/kv_crypto/<mode>/bench_in*/` 目录；
- 基线输入 128 run1 有 873 ms 冷启动波动，其他模式首次运行也存在类似偏低吞吐样本（如 `xor` 128 run1 604 ms、`orthogonal` 128 run1 622 ms）；表中为 3 次中位数，`benchmarks/kv_crypto/summary.json` 包含每次原始值。

## 8. 原始数据与复现文件

- 单元/算子预检：`benchmarks/kv_crypto/unit/preflight.json`
- 微基准：`benchmarks/kv_crypto/micro/microbench.json`
- 汇总结果：`benchmarks/kv_crypto/summary.json`
- 日志计数核对：`benchmarks/kv_crypto/log_checks.json`
- 冷/热重复请求：`benchmarks/kv_crypto/{baseline,none,xor,orthogonal,aes_ctr}/repeated_cold_warm.json`
- 标准基准：`benchmarks/kv_crypto/{baseline,xor,orthogonal,aes_ctr}/bench_in{128,2048}_run{1,2,3}/`（含 `stdout.log` 与 vLLM 生成的 JSON）
- 代码：`pd_hccl_connector/kv_transform.py`、`pd_hccl_connector/hccl_pd_connector.py`、`scripts/launch_{prefill,decode}_hccl.sh`、`scripts/test_kv_transform.py`、`scripts/bench_kv_transform.py`、`scripts/bench_kv_crypto.py`

## 9. 后续可改进项

1. AES-CTR 算子增加 nonce/counter 输入接口，或替换为支持 AEAD 的实现；
2. 对正交方案探索更省带宽的精度方案（例如 fp16/bf16 密文 + 误差校正，或使用更结构化的快速正交变换），并评估数值稳定性；
3. 将变换与 HCCL send/recv、host cache D2H/H2D 做流水线重叠（当前为同步路径，直接计入 TTFT）；
4. 对 chunked prefill 大 prompt（> max_num_batched_tokens）做专项验证（当前 660/2048 token 请求已覆盖完整路径，但 chunked 分支仅代码对齐未单独压测）；
5. 控制面 ZMQ 消息认证/加密与密钥管理（KMS/环境变量轮换）。
