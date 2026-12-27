# 单机（2× Ascend 910B2）PD 分离实现

在无 RDMA 的云容器环境中，基于 vLLM / vLLM-Ascend 实现 Prefill-Decode（PD）分离。

## 方案状态

| 方案 | 状态 | 说明 |
|---|---|---|
| **自定义 HCCL connector（方案 A）** | ✅ **跑通** | 标准 HCCL P2P 传输 KV，1P1D 验证通过；见 `docs/01_方案架构.md` |
| **CPU DRAM 前缀缓存（producer）** | ✅ **跑通** | 完整 prompt block 的 KV 缓存到 CPU DRAM，命中跳过 prefill 重算；见 `docs/01_方案架构.md` |
| **KV Cache 混淆/加密（connector 层，与 host cache 联动）** | ✅ **跑通** | `xor` / `orthogonal` / `aes_ctr` / `aes_gcm` 四方案均可逆、输出 token 级一致；见 `docs/01_方案架构.md` |
| LMCache-Ascend 官方 hccl 通道 | ❌ 环境限制 | 依赖设备 RoCE，本容器驱动无 RDMA 组件 |
| Mooncake 官方方案（方案 B） | ❌ 环境限制 | 依赖驱动 ADXL / llm_datadist 库，根因见 `docs/01_方案架构.md` |

## 文档导航

| 文档 | 内容 |
|---|---|
| [`docs/01_方案架构.md`](docs/01_方案架构.md) | 技术原理、方案选型与不可行路径、总体架构图与时序、host cache、KV 加解密/混淆四方案设计、按短/长输入拆分的性能表与对应图表（token/s、KV 字节 B/s、阶段吞吐）、问题与扩展方向；图片位于 `docs/figures/kv_crypto/` |
| [`docs/02_工程实现.md`](docs/02_工程实现.md) | 当前环境与软件栈版本、安装/编译方式、代码结构与实现细节、配置启动、验证测试命令、故障排查与历史版本参考 |

## 快速开始

```bash
source /root/pd-disaggregation/env.sh
export PYTHONPATH=/root/pd-disaggregation:$PYTHONPATH
mkdir -p logs

# 清理残留 vLLM / EngineCore / proxy（避免 NPU OOM）
for p in $(ps -eo pid,cmd | awk '/vllm\.entrypoints\.openai\.api_server|EngineCore|multiprocessing\.spawn|disagg_proxy_1p1d\.py/ && !/awk/ {print $1}'); do
  kill -9 "$p" 2>/dev/null || true
done

bash scripts/launch_prefill_hccl.sh   # producer: NPU0, :7100, kv_port 14579
# 等待 logs/prefill.log 出现 [PD-HOSTCACHE] enabled 后再启动 decode
bash scripts/launch_decode_hccl.sh    # consumer: NPU1, :7200, kv_port 14580
bash scripts/launch_proxy_hccl.sh     # 代理 :9100

curl -s http://127.0.0.1:9100/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/root/models/Qwen2.5-7B-Instruct","prompt":"The capital of France is","max_tokens":32}'
```

## KV 加解密/混淆（可选）

```bash
export KV_CRYPTO_MODE=aes_gcm      # none | xor | orthogonal | aes_ctr | aes_gcm
export KV_CRYPTO_KEY=<hex key>     # 至少 16 字节（32 hex 字符），勿提交真实密钥
# export KV_CRYPTO_KEY_ID=<可选 key_id>；不设置时由主密钥派生
bash scripts/launch_prefill_hccl.sh
bash scripts/launch_decode_hccl.sh
```

`aes_gcm` 当前使用 CPU 算子包 `cpu_aes_gcm_operator`（AES-128-GCM，nonce/tag/AAD 元数据经 META 传递并随 host cache 保存），后续可替换为同接口 NPU 算子。

host cache 在 crypto 模式下保存密文/混淆结果，命中时先逆变换再注入；设计、修改与测试结果见 `docs/01_方案架构.md` 与 `docs/02_工程实现.md`。

## 目录结构

```
pd-disaggregation/
├── env.sh
├── AGENTS.md
├── README.md
├── cpu_aes_gcm_operator/          # CPU AES-GCM 算子（后续可替换 NPU 算子）
├── pd_hccl_connector/             # HcclPDConnector / engine / host cache / kv_transform
├── scripts/                       # 启动脚本、代理、测试与基准脚本
├── benchmarks/kv_crypto/          # 基线/四方案原始数据 + metrics/stage_metrics
├── configs/lmcache/               # 历史 LMCache 配置
├── third_party_libs/              # 历史 Mooncake 导入兜底库
└── docs/
    ├── 01_方案架构.md
    ├── 02_工程实现.md
    └── figures/kv_crypto/         # SVG 架构/流程图与性能图表
```

## 环境说明

当前容器为 vLLM 0.19.1 / vLLM-Ascend 0.19.1rc1 / CANN 8.5.1 / Python 3.11.14；模型默认路径为
`/root/models/Qwen2.5-7B-Instruct`。完整环境、版本安装方式、代码结构与排障见 `docs/02_工程实现.md`。
