# AGENTS.md

本仓库是**单机 2× Ascend 910B2** 上的 vLLM V1 Prefill/Decode 分离实现。核心是自定义
`pd_hccl_connector`，用标准 HCCL P2P 在 prefill(producer, rank0) 与 decode(consumer, rank1) 间传 KV
cache。官方 LMCache-Ascend hccl 通道 / Mooncake-NPU 在本环境**不可用**（缺驱动 RDMA），不要试图用
`launch_prefill.sh`/`launch_decode.sh`/`launch_proxy.sh` 复现。

## 当前容器实测环境
- 硬件：逻辑 `ASCEND_RT_VISIBLE_DEVICES=0/1`；可见物理卡以现场 `npu-smi info` 为准（不同实例曾见
  NPU1/NPU6、NPU2/NPU5 等）；`npu-smi info -t topo` 显示为 **SYS(PCIe)** 而非 HCCS，但标准 HCCL P2P
  实测可用（`hccl_p2p_test.py` 通过）。
- `torch 2.9.0+cpu` / `torch_npu 2.9.0` / `vllm 0.19.1` / `vllm-ascend 0.19.1rc1`（editable 在
  `/vllm-workspace/`）/ `numpy 1.26.4` / CANN 8.5.1；完整环境与安装见 `docs/02_工程实现.md`。
- Python 是 `/usr/local/python3.11.14`（**不是** 3.11.13；`env.sh` 已改）。
- `/model` 是**只读**挂载，当前只有 `Qwen3.8-27B-w8a8`；模型下载到 `/root/models/Qwen2.5-7B-Instruct`，
  启动脚本里的 `MODEL` 已指向该路径。
- 仓库在 `/root/pd-disaggregation`；`launch_*_hccl.sh` 内路径已改为 `/root/...`（原为 `/workspace/...`）。
- 本机无法写 `/model`，下载模型用 modelscope：
  `modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir /root/models/Qwen2.5-7B-Instruct`；
  网络慢时 `tokenizer.json` 可能超时失败，单独补：`modelscope download --model Qwen/Qwen2.5-7B-Instruct tokenizer.json --local_dir ...`。

## 运行（顺序有要求，全程约 3-4 分钟启动）
```bash
source env.sh                                          # Python3.11.14 + Ascend driver/toolkit LD_LIBRARY_PATH
export PYTHONPATH=/root/pd-disaggregation:$PYTHONPATH  # 否则找不到 pd_hccl_connector 包
mkdir -p logs
# 先杀掉残留 vllm/EngineCore（下面模式不会误杀当前 shell）
for p in $(ps -eo pid,cmd | awk '/vllm\.entrypoints\.openai\.api_server|EngineCore|multiprocessing\.spawn/ && !/awk/ {print $1}'); do kill -9 "$p"; done

bash scripts/launch_prefill_hccl.sh   # producer: NPU0, HTTP :7100, kv_port 14579
bash scripts/launch_decode_hccl.sh    # consumer: NPU1, HTTP :7200, kv_port 14580（必须后启动）
bash scripts/launch_proxy_hccl.sh     # 简化 1P1D 代理 :9100
```
- producer 先启动并 bind，consumer 后启动 connect。prefill worker 会阻塞在 `HcclCommInitRootInfo`
  等 decode 汇合（日志停在 connector 创建处属正常）；两侧都出现 `Application startup complete` 才算就绪。
- **稳妥启动顺序**：先起 prefill，等 `logs/prefill.log` 出现 `[PD-HOSTCACHE] enabled`（模型已加载完）
  再起 decode。两实例同时加载模型偶发 NPU segfault；`HCCL_CONNECT_TIMEOUT` 已设 600s 兜底。
- 每侧用独立 kv_port（14579/14580），`peer_host`/`peer_port` 指向**对端**端口；同端口会 bind 冲突。
- 代理的 `launch_proxy_hccl.sh` 用的是 PATH 里的 `python`；若后台启动后 9100 无响应，直接用
  `/usr/local/python3.11.14/bin/python3 scripts/disagg_proxy_1p1d.py ... > logs/proxy.log 2>&1 &` 起。

## 验证（无单元测试/构建系统）
```bash
# 双卡 HCCL 可用性（方案成立前提）
ASCEND_RT_VISIBLE_DEVICES=0 python scripts/hccl_p2p_test.py --rank 0 --port 9002 &
ASCEND_RT_VISIBLE_DEVICES=1 python scripts/hccl_p2p_test.py --rank 1 --port 9002 &  # 两日志含 "P2P test passed"

# 端到端（模型名必须是脚本里的 MODEL 路径）
curl -s http://127.0.0.1:9100/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"/root/models/Qwen2.5-7B-Instruct","prompt":"The capital of France is","max_tokens":32}'
# KV 真实传输：每请求 28 层×k,v = 56 个张量（第二请求后应为 112）
grep -c 'PD-HCCL.*SENT' logs/prefill.log
grep -c 'PD-HCCL.*RECV' logs/decode.log
grep 'PD-TRANSFER.*consumer loaded' logs/decode.log | tail   # 应显示 layers=28
```
实测：请求 HTTP 200、输出正常，`SENT=RECV=56/请求`，`consumer loaded blocks=1 layers=28`。

## vLLM 0.19.1 移植要点（本仓库已适配，改 connector 前必读）
- import 路径变了：`vllm.utils.get_ip` → `vllm.utils.network_utils.get_ip`；
  `vllm.v1.attention.backends.mla.common.MLACommonMetadata` →
  `vllm.model_executor.layers.attention.mla_attention.MLACommonMetadata`。
- `ForwardContext` 无 `virtual_engine`；attention 的 `kv_cache` 已是**该层的 per-layer 缓冲**，Ascend 为
  `[k, v]` 两个 tensor 的列表。不要再 `kv_cache[forward_context.virtual_engine]`。
- `CachedRequestData` 用 `resumed_req_ids`（集合），旧的 `resumed_from_preemption` 已删除。
- `KVConnectorBase_V1.__init__` 增加 `kv_cache_config` 参数，工厂会按签名传入。
- **`get_finished()` 必须返回 `(None, None)`**：本方案收发在 `send_tensor/recv_tensor` 内同步完成，
  若上报 `finished_sending`，vLLM 0.19 会 `assert req_id in self.requests` 崩溃（自带 P2pNcclEngine 同样返回 None）。
- **必须设 `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1`**（两个启动脚本已加）：否则 vLLM 0.19 给内部
  request_id 追加 8 位随机后缀，prefill/decode 的 id 不一致，consumer 永远等不到对应 KV 而挂起（日志里能看到
  两组 request_id 仅末尾 hash 不同）。

## 架构要点
- 控制面 ZMQ ROUTER/DEALER（**不是 REQ/REP**，需要 producer 主动推送 META）；数据面 `HcclSend/HcclRecv`。
- producer 发 META 后必须等 consumer 回 ACK 再 `HcclSend`，否则 HCCL rendezvous 死锁。
- consumer 在后台 listener 线程 `HcclRecv` 存入 `_recv_store`；`start_load_kv` 只阻塞取用。
- Ascend KV 是 `[k, v]` 列表，layer 键用 `{layer}:0` / `{layer}:1`；extract/inject 改布局时要同步两处。
- `get_num_new_matched_tokens` 返回 `len(prompt)-1` 是 vLLM PD 约定（留 1 个 token 触发 decode）。
- 自定义模块 INFO 日志默认被 vLLM root(WARNING) 过滤；用 `logger.setLevel("INFO")` 或 `print(..., flush=True)`。

## CPU DRAM 前缀缓存（producer）
- 仅 producer 侧缓存完整 prompt block 到 CPU DRAM：命中 H2D 注入、跳过 prefill 重算；跨卡 HCCL 仍全量发送。
- 配置：`enable_host_cache=true`、`host_cache_bytes`（默认 100GB，LRU）；模块 `pd_hccl_connector/host_kv_cache.py`。
- 命中需整段前缀一致（链式 block hash，`block_size=128`）且至少留 1 个 block 计算；依赖 TP=1 同进程单例共享。
- 详细设计、验证结果与问题见 `docs/01_方案架构.md` 第 5 节。

## KV Cache 加解密/混淆
- 通过 `kv_connector_extra_config.crypto_mode` 或环境变量 `KV_CRYPTO_MODE` 选择
  `none | xor | orthogonal | aes_ctr | aes_gcm`（默认 `none`）；密钥从 `KV_CRYPTO_KEY`（hex，≥16 字节）或
  extra_config `crypto_key` 读取，两侧一致；可选 `crypto_key_id`/`KV_CRYPTO_KEY_ID`（未设置时由主密钥派生）；
  日志只打印 `[PD-CRYPTO] enabled mode=... key_id=...`，不打印密钥。
- 变换按 block 粒度进行并与 host cache 联动：host cache 保存密文/混淆结果（`aes_gcm` 另存 nonce/tag/key_id/alg），
  命中时 decode 后注入；`save_kv_layer` encode 后同时 send + put；consumer recv 后 decode 再 inject；模块 `kv_transform.py`。
- `xor`/`aes_ctr` 密文保持 bf16 且精确可逆；`orthogonal` 按 head 向量左乘正交矩阵，密文/缓存为 float32
  （往返 max_abs_err≈1.9e-6），输出 token 级一致。
- `aes_ctr` 复用 `/workspace/kvcache-dev/aes_ctr_decrypt_op`（可用 `AES_CTR_OP_DIR` 覆盖），逐 block/layer/kv
  派生 AES-128 key，使用异步 `npu_aes_ctr_decrypt_out_async`；算子固定 IV=0、无 AEAD。
- `aes_gcm` 当前使用 CPU 算子包 `cpu_aes_gcm_operator`（可用 `AES_GCM_OP_MODULE` 替换后续 NPU 算子）：
  每 block 随机 12B nonce、16B tag、AAD 绑定 seed/layer/kv/block_index/key_id；nonce/tag/key_id/alg 通过
  `META["crypto"]` 传递并随 host cache 保存；master key 假设握手后已确认，握手/防重放/轮换尚未实现。
  解密校验 tag/AAD/key_id 失败会拒绝注入；CPU 路径吞吐约 165 MiB/s，20xx 输入 TTFT 明显增加。
- 测试脚本：`scripts/test_kv_transform.py`、`scripts/bench_kv_transform.py`、`scripts/bench_kv_crypto.py`；
  原始结果在 `benchmarks/kv_crypto/`；`scripts/build_kv_crypto_metrics.py` 生成 `metrics.json`/`stage_metrics.json`，
  `scripts/generate_docs_charts.py` 生成 `docs/figures/kv_crypto/*.svg`；设计、性能结果与安全边界见 `docs/01_方案架构.md` 第 6 节。

## 约束
- `numpy` 必须 `1.26.4`；2.x 会让 CANN torchair/AOE 报 `np.float_` / `GEInitialize failed`。
- 仅支持 1P1D / TP=1 / 单机 / 非 MLA 模型；跨机需 RDMA（本环境不支持）。
- vLLM/vLLM-Ascend 为 `/vllm-workspace/` 下 editable 安装，可直接改源码。

## 文档
- `docs/01_方案架构.md`：技术原理、方案选型/不可行路径、总体架构与图、host cache、KV 加解密/混淆设计与验证结果、问题与限制
- `docs/02_工程实现.md`：当前环境与软件栈、安装/编译方式、代码结构与实现细节、配置启动、测试命令、排障与历史版本参考
- 导航入口：`README.md`（含快速开始与文档导航）
