# 单机（2× Ascend 910B2）PD 分离实现

在无 RDMA 的云容器环境中，基于 vLLM / vLLM-Ascend 实现 Prefill-Decode 分离。

## 最终结果

| 方案 | 状态 | 说明 |
|---|---|---|
| **自定义 HCCL connector（方案 A）** | ✅ **跑通** | 标准 HCCL（HCCS 双卡）传输 KV，1P1D 验证通过，见 `docs/01_LMCache_PD_Disaggregation.md`；完整复现指南见 `docs/03_完整复现指南.md` |
| **vLLM 0.19.1 / CANN 8.5.1 本机复现** | ✅ **通过** | 移植改动、token 级一致性验证、基准数据与踩坑，见 `docs/04_vLLM0.19.1_本机复现记录.md` |
| **host staging 数据面对比（LMCache TCP / shm）** | ✅ **通过** | 两种 host staging（CPU DRAM 中转）均 token 级一致；与 hccl/单实例同条件基准，见 `docs/05_LMCache_host_staging_对比.md` |
| LMCache-Ascend 官方 hccl 通道 | ❌ 环境限制 | 依赖设备 RoCE，本容器驱动无 RDMA 组件 |
| Mooncake 官方方案（方案 B） | ❌ 环境限制 | 依赖驱动 ADXL / llm_datadist 库，已定位根因并尽力补齐，见 `docs/02_Mooncake_PD_Disaggregation.md` |

## 目录结构

```
pd-disaggregation/
├── env.sh                         # 统一环境（LD_LIBRARY_PATH + set_env + Python 3.11）
├── pd_hccl_connector/             # 自定义 HCCL PD connector（方案 A 核心）
│   ├── hccl_pd_engine.py          #   ZMQ 控制面 + HcclSend/Recv 数据面
│   └── hccl_pd_connector.py       #   vLLM V1 KVConnector 实现
├── scripts/
│   ├── launch_prefill_hccl.sh     # prefill (NPU0, :7100, kv_producer) 数据面: HCCL 直传
│   ├── launch_decode_hccl.sh      # decode  (NPU1, :7200, kv_consumer)
│   ├── launch_prefill_shm.sh      # 数据面: host_shm（/dev/shm 中转）
│   ├── launch_decode_shm.sh
│   ├── launch_prefill_lmcache_host.sh  # 数据面: LMCache remote store（TCP + CPU DRAM）
│   ├── launch_decode_lmcache_host.sh
│   ├── launch_proxy_hccl.sh       # 1P1D 代理 (:9100)
│   ├── disagg_proxy_1p1d.py       # 简化代理（prefill max_tokens=1 → decode）
│   ├── hccl_p2p_test.py           # 双卡 HCCL P2P 独立验证
│   ├── hccl_p2p_bw.py             # 双卡 HCCL P2P 带宽测试
│   └── launch_*.sh (旧)           # LMCache 官方方案脚本（环境受限，未跑通）
├── configs/lmcache/               # LMCache yaml 配置（含 host/ 子目录：host staging 用）
├── tools/lmcache-ascend/          # LMCache 0.4.3 + LMCache-Ascend 安装脚本与补丁
├── third_party_libs/              # 从 9.1.0 提取的 CANN 依赖库（mooncake 导入用）
└── docs/
    ├── 01_LMCache_PD_Disaggregation.md   # 方案A：自定义 connector 实现与验证（vLLM 0.11）
    ├── 02_Mooncake_PD_Disaggregation.md  # Mooncake 调研 + RDMA 缺失根因
    ├── 03_完整复现指南.md                # 从零完整复现（含全部代码与原理）
    ├── 04_vLLM0.19.1_本机复现记录.md      # 本机 vLLM 0.19.1/CANN 8.5.1 移植、验证与基准
    └── 05_LMCache_host_staging_对比.md    # host staging（LMCache TCP / shm）实现与四组对比
```

## 快速开始（方案 A）

> 本机当前为 vLLM 0.19.1 / CANN 8.5.1 / Python 3.11.14，与 `docs/01`/`03` 的环境版本不同，
> 请先阅读 `docs/04_vLLM0.19.1_本机复现记录.md` 的移植说明。

```bash
source env.sh
export PYTHONPATH=/workspace/pd-disaggregation:$PYTHONPATH

# 默认模型为 Qwen2.5-7B-Instruct-nodca（1M 版移除 DCA 的短上下文 workaround，见 docs/04 第 5.4 节）
# 可用 MODEL=/path/to/model 覆盖
bash scripts/launch_prefill_hccl.sh   # prefill (NPU0, :7100)
bash scripts/launch_decode_hccl.sh    # decode (NPU1, :7200)，需在 prefill 之后
bash scripts/launch_proxy_hccl.sh     # 代理 (:9100)

curl -s http://127.0.0.1:9100/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/model/Qwen2.5-7B-Instruct-nodca","prompt":"The capital of France is","max_tokens":32}'
```

## host staging 数据面（切换数据面，代理不变）

```bash
# 首次使用先安装 LMCache 0.4.3 + LMCache-Ascend（见 tools/lmcache-ascend/README.md）
bash tools/lmcache-ascend/install.sh

# A. LMCache TCP（KV 经 CPU DRAM + TCP 回环；需先启动 LMCache server）
/workspace/lmcache-venv/bin/python -m lmcache.v1.server 127.0.0.1 6800 cpu &
bash scripts/launch_prefill_lmcache_host.sh
bash scripts/launch_decode_lmcache_host.sh

# B. host_shm（KV 经 /dev/shm 共享内存）
bash scripts/launch_prefill_shm.sh
bash scripts/launch_decode_shm.sh
```

安装步骤、版本兼容性坑与性能对比见 `docs/05_LMCache_host_staging_对比.md`。

## 组件安装位置

见 `docs/01_LMCache_PD_Disaggregation.md` 第 6 节（vllm/lmcache/mooncake 均为本地 editable，源码在
`/vllm-workspace/`，可自由修改）。host staging 用的 lmcache 0.4.3 + LMCache-Ascend 安装在
`/workspace/lmcache-venv`，插件源码归档在 `/workspace/lmcache-ascend-src`。
