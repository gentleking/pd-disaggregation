# PD 分离实现方案 A：自定义 HCCL KV-Transfer Connector（已跑通）

> 环境：单机容器，2× Ascend 910B2 (64GB)，Python 3.11.13
> 组件安装位置见文末「安装位置清单」。

## 1. 背景与结论

本机要基于 vLLM / vLLM-Ascend / LMCache / LMCache-Ascend 实现 PD 分离（prefill-decode 拆分）。
在实测中发现：**本容器的 Ascend 驱动缺少 RDMA（设备 RoCE / llm_datadist）组件**，导致官方两条路径
（LMCache-Ascend 的 `hccl` 传输通道、Mooncake-NPU）都不可用（详见 `02_Mooncake_PD_Disaggregation.md`
与下文第 4 节）。

但**标准 HCCL（走 HCCS 双卡直连）在本机完全可用**。因此本方案实现了一个自定义 vLLM V1
KV-Transfer Connector：`HcclPDConnector`，用标准 HCCL P2P 在 prefill(rank0)/decode(rank1) 之间传输 KV，
**已在 1P1D（各 1 卡）下跑通并验证**。

## 2. 验证结论（1P1D / TP=1 / Qwen2.5-7B-Instruct）

| 项目 | 结果 |
|---|---|
| KV 传输 | 56 张量/请求（28 层 × k/v），prefill→decode 全部 SENT/RECV 成功 |
| 长 prompt (94 tok) | 正确，传输随长度扩展（112 张量/请求） |
| 输出正确性 | 通过代理返回结果与单实例一致 |
| 基准 (8 req, 128in/64out) | PD: TTFT 192ms, TPOT 44.4ms, 吞吐 39.5tok/s |
| 单实例对比 | TTFT 83ms, TPOT 45.0ms, 吞吐 40.4tok/s |
| 结论 | TPOT 一致 ⇒ decode 未重算；TTFT 多出的 ~110ms 为 prefill+KV 传输开销（PD 设计使然） |

## 3. 架构与流程

```
                    ┌──────────────── 代理 (disagg_proxy_1p1d.py :9100) ────────────────┐
                    │ 1. 收到请求, 生成 request_id                                     │
                    │ 2. 转发给 prefill (max_tokens=1, 只算 KV)                       │
                    │ 3. 转发给 decode (原始请求, 生成)                               │
                    └───────┬──────────────────────────────┬──────────────┘
                            ▼                              ▼
              ┌──────────────────────┐         ┌──────────────────────┐
              │  Prefill  (NPU0,TP1) │         │  Decode   (NPU1,TP1) │
              │  kv_role=producer    │         │  kv_role=consumer    │
              │  rank0               │  HCCL   │  rank1               │
              │  计算 prompt KV      │ ──────► │  加载 KV, 逐 token 生成│
              └──────────────────────┘  P2P    └──────────────────────┘
                     ZMQ(元数据) + HcclSend/HcclRecv(HCCS)
```

- **控制面**：ZMQ ROUTER/DEALER。prefill 先启动并 bind 端口，decode connect；双方交换
  `HcclGetRootInfo` 的 root info 后调用 `HcclCommInitRootInfo(2, root, rank)` 建立 2-rank HCCL 通信组。
- **元数据**：producer 对每个 (request_id, layer, k/v) 先经 ZMQ 发送 shape/dtype/numel，consumer 回复 ACK
  后 producer 再 `HcclSend`；consumer 后台线程 `HcclRecv` 入队，`start_load_kv` 取出注入。ACK 机制避免
  HCCL rendezvous 死锁。
- **与 vLLM V1 的集成**：connector 实现 `KVConnectorBase_V1` 接口（scheduler 侧 `get_num_new_matched_tokens`
  /`build_connector_meta`；worker 侧 `save_kv_layer`/`start_load_kv`）。Ascend 的 KV cache 是 `[k, v]`
  两个 tensor 的列表，connector 按该格式处理。

## 4. 遇到的问题与解决（完整记录）

### 4.1 LMCache-Ascend 官方 hccl 通道失败（RDMA 缺失）
- 现象：`HcclPDEngine` 相关（实为 LMCache `hccl_channel`）报
  `Connect failed | HCCL Error Code: 16`；plog 根因
  `drvGetInfoFromDevInfo(dev_id=2, infotype=1) failed` / `hrtHalGetDeviceInfo fail, return[8]`。
- 排查：容器无 `/dev/rdma*`；`libllm_datadist.so` 全盘 + 9.1.0 toolkit/ops/nnal/hcomm/atb 各安装包均无；
  LMCache-Ascend 的 hccl 通道硬编码 `HcclNet(NIC_DEPLOYMENT_DEVICE)`（设备 RoCE），依赖驱动 RDMA 组件。
- 尝试：patch `hccl_agent.cpp` 的 `TpType::ROCE → IPC`、改 `pd_buffer_device: cpu` 等，仍被
  `register_mem`/`hrtHalGetDeviceInfo` 卡住（设备 RDMA 信息查询本身失败）。`hcomm_onesided`/`hixl` 通道需
  CANN≥8.5，本机为 8.2.RC1 未构建。

### 4.2 mooncake-NPU 导入失败（libllm_datadist.so）
- 现象：`ImportError: libllm_datadist.so: cannot open shared object file`。
- 排查：mooncake 所有 `.so` 的 DT_NEEDED 依赖 `libllm_datadist.so`（Ascend LLM DataDist 库，属**驱动**，
  不在任何 CANN 包）。补装 `libibverbs` 后仍缺。详见 `02_Mooncake_PD_Disaggregation.md`。

### 4.3 vLLM 直接部署的问题
- **numpy 2.x 破坏 CANN 组件**：lmcache 安装把 numpy 升到 2.2.6，CANN 的 torchair/AOE 用了已移除的
  `np.float_` → `AOE Failed to call InitCannKB` / `GEInitialize failed`。**解决：`pip install numpy==1.26.4`**。
- **多实例内存冲突**：旧的 EngineCore 进程未清干净时，新 decode 会 OOM（旧进程占用 NPU 3）。**解决：
  启动前彻底 kill 所有 `vllm.entrypoints`/`EngineCore` 进程**。
- **日志被 root(WARNING) 过滤**：自定义模块不在 vllm logger 层级下，INFO 日志不显示。用 `print(..., flush=True)`
  或 `logger.setLevel("INFO")` 解决。

### 4.4 自定义 connector 的迭代
- Ascend KV cache 是 `[k, v]` 列表而非单 tensor → extract/inject 按列表处理，layer 键用 `layer:0/1`。
- ZMQ REQ/REP 方向限制 → 改 ROUTER/DEALER 双向自由收发。
- 每侧独立端口（producer 14579 / consumer 14580），互连对端；否则端口冲突。
- 加 ACK 等待避免 HCCL rendezvous 死锁；consumer 后台 recv 线程。

## 5. 部署与验证命令

```bash
# 环境
source /workspace/pd-disaggregation/env.sh
export PYTHONPATH=/workspace/pd-disaggregation:$PYTHONPATH

# 1) 启动 prefill (producer, NPU0, :7100, 绑 14579)
bash scripts/launch_prefill_hccl.sh
# 2) 启动 decode (consumer, NPU1, :7200, 绑 14580)
bash scripts/launch_decode_hccl.sh
# 3) 启动代理 (:9100)
bash scripts/launch_proxy_hccl.sh

# 冒烟
curl -s http://127.0.0.1:9100/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/model/Qwen2.5-7B-Instruct","prompt":"The capital of France is","max_tokens":32}'

# 验证 KV 传输（日志中应出现 PD-HCCL SENT/RECV）
grep 'PD-HCCL' logs/prefill.log | tail -1
grep 'PD-HCCL' logs/decode.log | tail -1

# 基准
vllm bench serve --backend vllm --model /model/Qwen2.5-7B-Instruct \
  --tokenizer /model/Qwen2.5-7B-Instruct --dataset-name random \
  --random-input-len 128 --random-output-len 64 --num-prompts 8 \
  --host 127.0.0.1 --port 9100 --endpoint /v1/completions \
  --max-concurrency 2 --request-rate 2 --ignore-eos
```

## 6. 安装位置清单（本机）

| 组件 | 版本 | 位置 |
|---|---|---|
| Python | 3.11.13 | `/usr/local/python3.11.13`（bashrc 已设为默认 PATH） |
| vLLM | 0.11.0rc3 | `/vllm-workspace/vllm`（editable） |
| vLLM-Ascend | 0.11.0rc0 | `/vllm-workspace/vllm-ascend`（editable） |
| LMCache | 0.3.12 | `/vllm-workspace/lmcache`（editable） |
| LMCache-Ascend | 0.3.12 | `/vllm-workspace/lmcache-ascend`（editable，含 third_party/kvcache-ops @ 98fe68d） |
| mooncake-transfer-engine-npu | 0.3.13 | pip site-packages（导入需 `third_party_libs` 兜底） |
| 自定义 connector | - | `/workspace/pd-disaggregation/pd_hccl_connector/` |
| 启动脚本 / 配置 | - | `/workspace/pd-disaggregation/scripts/`、`configs/` |
| 从 9.1.0 提取的依赖库 | - | `/workspace/pd-disaggregation/third_party_libs/`（libmetadef.so, libunified_dlog.so, libllm_datadist.so→libllm_engine.so） |

## 7. 局限与后续

- 当前 1P1D / TP=1 / 单机。多 P/D、TP>1、chunked prefill 未覆盖（vllm 官方 P2pNcclConnector 思路可扩展）。
- 传输走 HCCS（同机），跨机需 RDMA（本环境不支持）。
- 仅测试 Qwen2.5 系列（非 MLA）。MLA 模型的 KV 布局不同，需扩展。
