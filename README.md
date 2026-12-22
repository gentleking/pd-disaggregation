# 单机（2× Ascend 910B2）PD 分离实现

在无 RDMA 的云容器环境中，基于 vLLM / vLLM-Ascend 实现 Prefill-Decode 分离。

## 最终结果

| 方案 | 状态 | 说明 |
|---|---|---|
| **自定义 HCCL connector（方案 A）** | ✅ **跑通** | 标准 HCCL（HCCS 双卡）传输 KV，1P1D 验证通过，见 `docs/01_LMCache_PD_Disaggregation.md`；完整复现指南见 `docs/03_完整复现指南.md` |
| **KV Cache 混淆/加密（connector 层，与 host cache 联动）** | ✅ **跑通** | `xor` / `orthogonal` / `aes_ctr` 三方案均可逆、token 级输出一致，见 `docs/06_KV_Cache加密混淆方案与测试记录.md` |
| LMCache-Ascend 官方 hccl 通道 | ❌ 环境限制 | 依赖设备 RoCE，本容器驱动无 RDMA 组件 |
| Mooncake 官方方案（方案 B） | ❌ 环境限制 | 依赖驱动 ADXL / llm_datadist 库，已定位根因并尽力补齐，见 `docs/02_Mooncake_PD_Disaggregation.md` |

## 目录结构

```
pd-disaggregation/
├── env.sh                         # 统一环境（LD_LIBRARY_PATH + set_env + Python 3.11）
├── pd_hccl_connector/             # 自定义 HCCL PD connector（方案 A 核心）
│   ├── hccl_pd_engine.py          #   ZMQ 控制面 + HcclSend/Recv 数据面
│   ├── hccl_pd_connector.py       #   vLLM V1 KVConnector 实现
│   ├── host_kv_cache.py           #   producer CPU DRAM 前缀 KV 缓存
│   └── kv_transform.py            #   KV 混淆/加密（xor/orthogonal/aes_ctr）
├── scripts/
│   ├── launch_prefill_hccl.sh     # prefill (NPU0, :7100, kv_producer)
│   ├── launch_decode_hccl.sh      # decode  (NPU1, :7200, kv_consumer)
│   ├── launch_proxy_hccl.sh       # 1P1D 代理 (:9100)
│   ├── disagg_proxy_1p1d.py       # 简化代理（prefill max_tokens=1 → decode）
│   ├── hccl_p2p_test.py           # 双卡 HCCL P2P 独立验证
│   ├── test_kv_transform.py       # KV 变换单元/算子预检
│   ├── bench_kv_transform.py      # KV 变换微基准
│   ├── bench_kv_crypto.py         # 冷/热 host cache 请求基准
│   └── launch_*.sh (旧)           # LMCache 官方方案脚本（环境受限，未跑通）
├── benchmarks/kv_crypto/          # 基线/三方案/微基准原始测试数据
├── configs/lmcache/               # LMCache yaml 配置（hccl channel）
├── third_party_libs/              # 从 9.1.0 提取的 CANN 依赖库（mooncake 导入用）
└── docs/
    ├── 01_LMCache_PD_Disaggregation.md   # 方案A：自定义 connector 实现与验证
    ├── 02_Mooncake_PD_Disaggregation.md  # Mooncake 调研 + RDMA 缺失根因
    ├── 03_完整复现指南.md                # 从零完整复现（含全部代码与原理）
    └── 06_KV_Cache加密混淆方案与测试记录.md  # 三方案设计、修改与性能测试
```

## 快速开始（方案 A）

```bash
source env.sh
bash scripts/launch_prefill_hccl.sh   # prefill
bash scripts/launch_decode_hccl.sh    # decode（需在 prefill 之后）
bash scripts/launch_proxy_hccl.sh     # 代理
curl -s http://127.0.0.1:9100/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/model/Qwen2.5-7B-Instruct","prompt":"The capital of France is","max_tokens":32}'
```

## KV 加解密/混淆（可选）

```bash
export KV_CRYPTO_MODE=xor          # none | xor | orthogonal | aes_ctr
export KV_CRYPTO_KEY=<hex key>     # 至少 16 字节（32 hex 字符），勿提交真实密钥
bash scripts/launch_prefill_hccl.sh
bash scripts/launch_decode_hccl.sh
```

host cache 在 crypto 模式下保存密文/混淆结果，命中时先逆变换再注入；设计、修改与测试结果见
`docs/06_KV_Cache加密混淆方案与测试记录.md`。

## 组件安装位置

见 `docs/01_LMCache_PD_Disaggregation.md` 第 6 节（vllm/lmcache/mooncake 均为本地 editable，源码在
`/vllm-workspace/`，可自由修改）。
